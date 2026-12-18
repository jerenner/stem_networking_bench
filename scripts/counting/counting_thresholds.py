#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Counting thresholds for stem_daqiri_rx, derived the way stempy does it.

    low  = mean + 4 sigma of a Gaussian fitted to the histogram of all pixel values (noise peak)
    high = mean + 10 standard deviations of all pixel values (X-rays)

Two differences from stempy: pixels that never change are left out, and the dark frame is subtracted
in floating point (stempy 3.4.2 does it in uint16, which cuts off or wraps everything below the dark).

Do not take `high` blindly. With few electrons per frame the formula puts it inside the electron
signal, and real hits are lost; --spectrum prints the peak heights of all hits to choose it by eye.

Use a burst saved with processing_stage "corrected": those are the values the receiver counts. For a
raw burst, give the dark frame with --dark (baseline correction is then not included, so the noise
and the threshold come out too high if the receiver applies it).

    python counting_thresholds.py corrected_burst.h5 --exclude-edge-rows 32

Prints the YAML lines for the `counting` block, and the events per frame they give on the sampled
frames: check that number on a burst without beam, where every event is a false one.
"""

import argparse

import h5py
import numpy as np


def fit_gaussian(x, y, mean, sigma):
    """Levenberg-Marquardt fit of a*exp(-(x-m)^2/2s^2), started like stempy's."""
    p, damping = np.array([y.max(), mean, sigma], float), 1e-3

    def model(p):
        t = (x - p[1]) / p[2]
        e = np.exp(-0.5 * t * t)
        return p[0] * e - y, np.stack([e, p[0] * e * t / p[2], p[0] * e * t * t / p[2]], axis=1)

    residual, jacobian = model(p)
    for _ in range(500):
        hessian = jacobian.T @ jacobian
        step = np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)), -jacobian.T @ residual)
        trial, trial_jacobian = model(p + step)
        if trial @ trial <= residual @ residual:
            p, residual, jacobian, damping = p + step, trial, trial_jacobian, damping / 10
            if np.all(np.abs(step) <= 1e-9 * np.abs(p) + 1e-12):
                break
        else:
            damping *= 10
            if damping > 1e12:
                break
    return p[1], abs(p[2])


def thresholds(samples, n_low=4.0, n_high=10.0):
    samples = np.asarray(samples, np.float32).ravel()
    mean, std = float(samples.mean(dtype=np.float64)), float(samples.std(dtype=np.float64, ddof=1))
    high = mean + n_high * std
    # stempy clips the histogram at mean +- high*std; its bins are 1 unit wide.
    last = min(int(np.ceil(samples.max())), int(mean + high * std))
    first = max(int(samples.min()), int(mean - high * std))
    if last - first < 4:
        raise ValueError("the pixel values span less than 4 units; nothing to fit")
    index = np.trunc(samples - first).astype(np.int64)
    histogram = np.bincount(index[(index >= 0) & (index < last - first)], minlength=last - first)
    center, sigma = fit_gaussian(np.arange(first, last, dtype=float), histogram.astype(float), mean, std)
    return dict(low=center + n_low * sigma, high=high, mean=mean, std=std, noise_mean=center, noise_sigma=sigma)


def live_pixels(frames):
    """Pixels that fluctuate. Readout blocks without data would put a spike at 0 into the histogram,
    and the fit (stempy's as well) then finds that spike instead of the noise."""
    spread = frames.std(axis=0)
    return spread > 0.2 * np.percentile(spread, 90)


def local_maxima(frame, low, high):
    """stempy's rule: strictly larger than all 8 neighbours after both thresholds."""
    kept = np.where((frame <= low) | (frame >= high), 0, frame)
    padded = np.pad(kept, 1, constant_values=-1)
    hit = kept > 0
    h, w = kept.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                hit &= kept > padded[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
    return hit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("burst")
    parser.add_argument("--dataset", default="/frames")
    parser.add_argument("--dark", help="dark frame HDF5, only for a raw burst")
    parser.add_argument("--dark-dataset", default="/processed")
    parser.add_argument("--samples", type=int, default=20, help="frames used (spread over the burst)")
    parser.add_argument("--low-sigma", type=float, default=4.0)
    parser.add_argument("--high-sigma", type=float, default=10.0)
    parser.add_argument("--spectrum", action="store_true", help="print how high the hits above `low` are")
    parser.add_argument("--exclude-edge-rows", type=int, default=0, help="reference rows at top and bottom")
    args = parser.parse_args()

    with h5py.File(args.burst) as f:
        data = f[args.dataset]
        stage = data.attrs.get("processing_stage", "")
        stage = stage.decode() if isinstance(stage, bytes) else stage
        index = np.unique(np.linspace(0, len(data) - 1, args.samples).astype(int))
        frames = np.stack([data[i] for i in index]).astype(np.float32)
    if args.dark:
        with h5py.File(args.dark) as f:
            frames -= np.squeeze(f[args.dark_dataset][:]).astype(np.float32)
    elif stage == "raw":
        print("# warning: raw burst without --dark; thresholds include the pedestal")
    edge = args.exclude_edge_rows
    frames = frames[:, edge:frames.shape[1] - edge]
    live = live_pixels(frames)
    t = thresholds(frames[:, live], args.low_sigma, args.high_sigma)
    events = [int(local_maxima(f, t["low"], t["high"]).sum()) for f in frames]
    if not live.all():
        print(f"# {1 - live.mean():.0%} of the pixels are silent (no noise) and were left out")
    print(f"# noise {t['noise_mean']:.2f} +- {t['noise_sigma']:.2f}, all pixels {t['mean']:.2f} +- {t['std']:.2f}")
    print(f"# {np.mean(events):.0f} events per frame (min {min(events)}, max {max(events)})")
    peaks = np.concatenate([f[local_maxima(f, t["low"], np.inf)] for f in frames])
    print(f"# {np.mean(peaks >= t['high']):.1%} of the hits above low are cut by high")
    if args.spectrum:
        edges = np.unique(np.round(np.geomspace(max(t["low"], 1), max(peaks.max(), 2) + 1, 16)))
        for a, b, n in zip(edges, edges[1:], np.histogram(peaks, edges)[0]):
            print(f"# {a:6.0f} - {b:6.0f}: {n / len(frames):8.1f} hits per frame")
    print(f"low: {t['low']:.3f}\nhigh: {t['high']:.3f}")
    if edge:
        print(f"excluded_edge_rows: {edge}")


if __name__ == "__main__":
    main()
