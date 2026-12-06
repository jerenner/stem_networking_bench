"""Try a trigger menu against an event schedule without a GPU.

    python lookback_py/menu_sim.py --model MODEL_DIR --events EVENTS --frames N --out OUT [--seed S] [--cpp BIN]

MODEL_DIR is rx_model.py's output (model/ and plan/). EVENTS is a receiver YAML (its
synthetic.spectrum.events) or a JSON/YAML list of events. Every frame's spectrum is drawn as Poisson
counts around the expected spectrum of the schedule (what the receiver's generator does per pixel, here
per column: no read noise, no thresholding), reduced to the plan's features by the NumPy reference, and
fed to the reference trigger engine and logic. Writes OUT/features.f64, OUT/sim.json (signals, triggers,
tunings, captures, the table of what fired at each change point) and prints the table. With --cpp (the
host build of cpp/engine_test.cpp) the C++ engine must give the same result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py import menu_eval  # noqa: E402
from lookback_py.engine_check import compare, run_reference  # noqa: E402
from lookback_py.reduce_ref import Reducer  # noqa: E402


def read_events(path: str) -> list[dict]:
    text = Path(path).read_text()
    if path.endswith(".json"):
        data = json.loads(text)
    else:
        import yaml
        data = yaml.safe_load(text)
    if isinstance(data, dict):
        data = data.get("synthetic", {}).get("spectrum", {}).get("events", data.get("events", []))
    return data or []


def simulate_features(model_dir: Path, events: list[dict], frames: int, seed: int, chunk: int = 512):
    plan = json.loads((model_dir / "plan" / "plan.json").read_text())
    g = plan["geometry"]
    raw = np.fromfile(model_dir / "model" / "scenes.f32", dtype=np.float32).reshape(-1, g["width"]).astype(np.float64)
    scenes = menu_eval.stitched_from_raw(raw, g["zlp_lane_width"], g["zlp_lanes"], g["zlp_width"])
    red = Reducer(plan, np.zeros((g["height"], g["width"]), dtype=np.float32))
    tp = model_dir / "plan" / "templates.f32"
    if tp.exists():
        red.templates = np.fromfile(tp, dtype=np.float32).reshape(-1, red.ncols)
    rng = np.random.default_rng(seed)
    feats = []
    for f0 in range(0, frames, chunk):
        n = min(chunk, frames - f0)
        lam = np.empty((n, red.ncols))
        for i in range(n):
            lam[i] = menu_eval.expected_spectrum(scenes, red.centers, *menu_eval.event_at(events, f0 + i))
        spectra = rng.poisson(lam).astype(np.float32)
        proj, delta = red.project(spectra)
        feats.append(np.concatenate([proj, red.extra_features(spectra, delta)], axis=1))
    scene_names = [line.split()[2] for line in (model_dir / "model" / "model.txt").read_text().splitlines()
                   if line.startswith("scene ")]
    return plan, np.concatenate(feats), scene_names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--attribute-frames", type=int, default=3000)
    ap.add_argument("--cpp", default=None, help="engine_test binary: also run the C++ engine and compare")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events = menu_eval.load_events(read_events(a.events), a.frames)
    plan, feat, scene_names = simulate_features(Path(a.model), events, a.frames, a.seed)
    feat.tofile(out / "features.f64")
    ref = run_reference(plan, feat)
    points = menu_eval.change_points(events, a.frames)
    rows, loose = menu_eval.signal_table(points, ref["signals"], ref["triggers"], plan, scene_names, a.attribute_frames)
    menu_eval.attach_captures(rows, ref["captures"])
    (out / "sim.json").write_text(json.dumps({"frames": a.frames, "seed": a.seed, "events": events, "table": rows,
                                              "unattributed": loose, **ref}, indent=1))
    print(menu_eval.format_table(rows))
    print(f"{a.frames} frames: {len(ref['signals'])} fires, {len(ref['triggers'])} triggers, {len(ref['captures'])} captures; "
          f"unattributed: {len(loose['signals'])} fires, {len(loose['triggers'])} triggers")
    for s in loose["signals"]:
        print(f"  unattributed fire: frame {s['frame']} {s['statistic']} {s['rule']} dir {s['direction']:+d} ({s['disposition']})")
    for t in loose["triggers"]:
        if t["rule"] != "periodic":
            print(f"  unattributed trigger: frame {t['frame']} {t['statistic']} {t['rule']}")
    if a.cpp:
        subprocess.run([a.cpp, str(Path(a.model) / "plan"), str(out / "features.f64"), str(out / "cpp.json")], check=True)
        cpp = json.loads((out / "cpp.json").read_text())
        exact = ("frame", "statistic", "rule", "direction", "onset_estimate")
        bad = compare("signals", ref["signals"], cpp["signals"], exact + ("disposition",),
                      ("z", "g", "baseline", "sigma", "value", "k", "h"))
        bad += compare("triggers", ref["triggers"], cpp["triggers"], exact + ("coincidence",))
        bad += compare("tunings", ref["tunings"], cpp["tunings"], ("frame", "statistic"),
                       ("k", "h", "k_down", "h_down", "mu", "sigma", "ref", "delay_frames"))
        bad += compare("captures", ref["captures"], cpp["captures"], ("index", "start", "end", "triggers"))
        print(f"C++ engine against the Python reference: {bad} differences")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
