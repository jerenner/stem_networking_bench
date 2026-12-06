"""Generate a raw-frame stream with scripted events.

Usage:
    python lookback_py/simulate.py --config configs/small_lmto.json --out RUN_DIR [--frames N] [--workers 8]

Writes into RUN_DIR:
    frames.u16                 raw ADC frames, C order [frames, height, width]
    truth_electrons.u16        detected electrons per raw column [frames, width]
    truth.json                 events, geometry, dose and file metadata
    truth_frames.npz           per-frame state index, energy offset, current factor, x-ray hits
    expected_stitched.npy      expected column probabilities per specimen state (offset 0)
    pedestal_est.f32           dark-frame estimate used by the reduction (512-frame average)
The raw files are plain little-endian arrays so the CUDA benchmark can memory-map them.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.model import Geometry, Scenario, SpectrumModel, load_config  # noqa: E402
from lookback_py.render import FrameRenderer  # noqa: E402

_WORKER: dict = {}


def _init_worker(config_path: str, frames_path: str, shape: tuple, seed: int):
    cfg = load_config(config_path)
    geom = Geometry.from_cfg(cfg)
    _WORKER["renderer"] = FrameRenderer(cfg, geom)
    _WORKER["frames"] = np.memmap(frames_path, dtype=np.uint16, mode="r+", shape=shape)
    _WORKER["seed"] = seed


def _render_chunk(args):
    start, raw_expected = args
    renderer: FrameRenderer = _WORKER["renderer"]
    frames = _WORKER["frames"]
    electrons = np.zeros((raw_expected.shape[0], raw_expected.shape[1]), dtype=np.uint16)
    hits = []
    for i in range(raw_expected.shape[0]):
        frame_index = start + i
        rng = np.random.default_rng([_WORKER["seed"], frame_index])
        frame, per_col, frame_hits = renderer.render(raw_expected[i], rng)
        frames[frame_index] = frame
        electrons[i] = np.minimum(per_col, 65535)
        hits.extend((frame_index,) + h for h in frame_hits)
    frames.flush()
    return start, electrons, hits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=None, help="override the scenario frame count")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--chunk", type=int, default=32)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.frames:
        cfg["frames"] = int(args.frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    geom = Geometry.from_cfg(cfg)
    model = SpectrumModel(cfg)
    scenario = Scenario(cfg)
    n_frames = scenario.frames
    seed = int(cfg["seed"])

    t0 = time.time()
    expected_stitched = np.stack([model.column_probabilities(s) for s in scenario.states])
    raw_expected = np.zeros((n_frames, geom.width), dtype=np.float32)
    for f in range(n_frames):
        p = model.column_probabilities(scenario.states[scenario.state_index[f]], scenario.offset_eV[f])
        raw_expected[f] = geom.stitched_to_raw_expected(
            p * scenario.electrons_per_frame * scenario.current_factor[f])
    print(f"expected spectra for {n_frames} frames ({len(scenario.states)} specimen states) "
          f"in {time.time() - t0:.1f} s; {scenario.electrons_per_frame:.0f} electrons/frame nominal", flush=True)

    shape = (n_frames, geom.height, geom.width)
    frames_path = out / "frames.u16"
    np.memmap(frames_path, dtype=np.uint16, mode="w+", shape=shape).flush()

    electrons = np.zeros((n_frames, geom.width), dtype=np.uint16)
    hits: list[tuple] = []
    chunks = [(s, raw_expected[s:s + args.chunk]) for s in range(0, n_frames, args.chunk)]
    t1 = time.time()
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    with ctx.Pool(args.workers, initializer=_init_worker,
                  initargs=(cfg["_path"], str(frames_path), shape, seed)) as pool:
        done = 0
        for start, elec, chunk_hits in pool.imap_unordered(_render_chunk, chunks):
            electrons[start:start + elec.shape[0]] = elec
            hits.extend(chunk_hits)
            done += elec.shape[0]
            if done % (args.chunk * 16) == 0 or done == n_frames:
                rate = done / (time.time() - t1)
                print(f"  rendered {done}/{n_frames} frames ({rate:.0f} frames/s)", flush=True)
    if args.frames:
        print("note: --frames override; scripted events beyond the end are absent")

    electrons.tofile(out / "truth_electrons.u16")
    hits.sort()
    hit_arr = np.array(hits, dtype=np.float64).reshape(-1, 4)
    np.savez_compressed(out / "truth_frames.npz",
                        state_index=scenario.state_index,
                        offset_eV=scenario.offset_eV,
                        current_factor=scenario.current_factor,
                        thickness_over_lambda=np.array([s["m"] for s in scenario.states])[scenario.state_index],
                        detected_electrons=electrons.sum(axis=1, dtype=np.int64),
                        xray_hits=hit_arr)
    np.save(out / "expected_stitched.npy", expected_stitched)

    # Dark-frame estimate: the true pedestal plus the residual noise of a 512-frame average.
    renderer = FrameRenderer(cfg, geom)
    rng = np.random.default_rng([seed, 777_777])
    ped_est = renderer.ped + renderer.noise * rng.standard_normal(renderer.ped.shape) / np.sqrt(512.0)
    ped_est.astype(np.float32).tofile(out / "pedestal_est.f32")

    truth = {
        "schema": "lookback-sim-v1",
        "config": cfg["_path"],
        "config_name": cfg["name"],
        "frames": n_frames,
        "height": geom.height,
        "width": geom.width,
        "dtype": "uint16",
        "frame_bytes": geom.height * geom.width * 2,
        "frame_period_us": float(cfg["timing"]["frame_period_us"]),
        "beam_current_pA": float(cfg["beam"]["current_pA"]),
        "electrons_per_frame_nominal": scenario.electrons_per_frame,
        "detected_electrons_per_frame_mean": float(electrons.sum(axis=1).mean()),
        "xray_hits": int(len(hits)),
        "states": scenario.states,
        "events": scenario.truth_events(),
        "seed": seed,
        "render_seconds": round(time.time() - t1, 1),
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {frames_path} ({frames_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f} s; "
          f"{len(hits)} x-ray hits; mean detected electrons/frame {truth['detected_electrons_per_frame_mean']:.0f}")


if __name__ == "__main__":
    main()
