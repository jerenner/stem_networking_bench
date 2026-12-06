"""Detection delay and onset error against change size, from a run with many repeated steps.

    python lookback_py/rx_delays.py --eval EVAL_DIR --model MODEL_DIR [--title TEXT]

EVAL_DIR is rx_evaluate.py's output for the run (summary.json). Steps are grouped by the relative change
of the watched statistic; for each group the figure shows every detected step's delay, the fraction
detected, and the delays a CUSUM would give with each step's own tuning (the k, h and baseline in effect
when the step happened, as rx_evaluate.py records them): the mean is Siegmund's approximation averaged over
the group's steps, the 10-90 % bar a Monte Carlo of Gaussian samples pooled over them. The model leaves out
the EWMA baseline, which absorbs a change the CUSUM is slow to catch, so the smallest changes are caught
less often than it predicts, and only the quick catches are left to measure. Writes fig_rx_delays.png and
delays.json in EVAL_DIR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BLUE, ORANGE, GRAY, INK = "#2a6fdb", "#e8833a", "#8a8f98", "#222222"


def simulate_delays(k: float, h: float, delta: float, n: int = 4000, limit: int = 20000, seed: int = 1) -> np.ndarray:
    """Samples until a one-sided CUSUM (start 0, reference k, threshold h) crosses h for a mean shift delta."""
    rng = np.random.default_rng(seed)
    g = np.zeros(n)
    t = np.full(n, limit, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    for i in range(1, limit + 1):
        z = rng.standard_normal(alive.sum()) + delta
        g[alive] = np.maximum(0.0, g[alive] + z - k)
        hit = np.zeros(n, dtype=bool)
        hit[alive] = g[alive] > h
        t[hit] = i
        alive &= ~hit
        if not alive.any():
            break
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--model", required=True, help="the run's rx_model.py output (for the plan)")
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = Path(a.eval)
    s = json.loads((ev / "summary.json").read_text())
    tunings = s["tunings"]
    names = sorted({n for r in s["steps"] for n in r["relative_change"]})
    if len(names) != 1:
        raise SystemExit("rx_delays.py expects one watched statistic")
    name = names[0]
    groups: dict[float, dict] = {}
    for r in s["steps"]:
        rel = r["relative_change"][name]
        if not r["should_trigger"]:
            continue
        key = round(100 * rel, 1)
        g = groups.setdefault(key, {"rel": rel, "kind": r["step"], "n": 0, "delays": [], "onset_errors": [],
                                    "predictions": []})
        g["n"] += 1
        if r.get("prediction") is None:
            raise SystemExit(f"{r['event']} {r['step']}: no prediction in summary.json; rerun rx_evaluate.py")
        g["predictions"].append(r["prediction"])
        if "delay_frames" in r:
            g["delays"].append(r["delay_frames"])
            g["onset_errors"].append(r["onset_error_frames"])
    ks = [u["k"] for u in tunings if u["statistic"] == name]
    hs = [u["h"] for u in tunings if u["statistic"] == name]
    k, h = float(np.median(ks)), float(np.median(hs))
    st = next(x for x in json.loads((Path(a.model) / "plan" / "plan.json").read_text())["statistics"] if x["name"] == name)
    m, plan_change = int(st["frames_per_sample"]), float(st["change"])
    rate = s["receiver"].get("frames_per_s", 1.0)

    out = {"statistic": name, "k_median": k, "h_median": h, "frames_per_sample": m, "change": plan_change,
           "frames_per_s": rate, "groups": []}
    keys = sorted(groups, key=lambda v: (abs(v), v))
    fig, (ax, axo) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for j, key in enumerate(keys):
        g = groups[key]
        preds = g["predictions"]
        sim = np.concatenate([simulate_delays(p["k"], p["h"], p["delta"], n=1000, seed=i) * p["frames_per_sample"]
                              + p["wait_frames"] for i, p in enumerate(preds)])
        mean_pred = float(np.mean([p["frames"] for p in preds]))
        q = np.percentile(sim, [10, 50, 90])
        col = BLUE if g["rel"] > 0 else ORANGE
        xj = j + (np.random.default_rng(j).random(len(g["delays"])) - 0.5) * 0.35
        ax.plot(xj, g["delays"], "o", ms=4, color=col, alpha=0.75, mec="none")
        ax.vlines(j + 0.32, q[0], q[2], color=INK, lw=2)
        ax.plot(j + 0.32, mean_pred, "D", color=INK, ms=5)
        if g["delays"]:
            ax.plot([j - 0.22, j + 0.22], [np.median(g["delays"])] * 2, color=INK, lw=1.5)
        out["groups"].append({"relative_change": g["rel"], "kind": g["kind"], "steps": g["n"],
                              "detected": len(g["delays"]),
                              "delay_median": float(np.median(g["delays"])) if g["delays"] else None,
                              "delay_mean": float(np.mean(g["delays"])) if g["delays"] else None,
                              "predicted_mean": mean_pred, "predicted_p10_p50_p90": [float(v) for v in q],
                              "k_mean": float(np.mean([p["k"] for p in preds])),
                              "h_mean": float(np.mean([p["h"] for p in preds])),
                              "delta_mean": float(np.mean([p["delta"] for p in preds])),
                              "onset_error_median": float(np.median(g["onset_errors"])) if g["onset_errors"] else None,
                              "onset_error_p90_abs": float(np.percentile(np.abs(g["onset_errors"]), 90))
                              if g["onset_errors"] else None})
        if g["onset_errors"]:
            axo.plot(np.full(len(g["onset_errors"]), j) + (np.random.default_rng(100 + j).random(len(g["onset_errors"]))
                                                           - 0.5) * 0.35, g["onset_errors"], "o", ms=4, color=col,
                     alpha=0.75, mec="none")
    labels = [f"{key:+.1f} %" for key in keys]
    ax.set_xticks(range(len(keys)), [f"{lab}\n{len(groups[key]['delays'])}/{groups[key]['n']}"
                                     for lab, key in zip(labels, keys)])
    ax.set_yscale("log")
    ax.set_xlabel(f"change of {name} at the step (blue: rise, orange: fall); below it: steps caught / steps")
    ax.set_ylabel("detection delay (frames)")
    ax.grid(alpha=0.25, which="both", axis="y")
    ax.plot([], [], "o", color=GRAY, ms=4, label="one step")
    ax.plot([], [], color=INK, lw=1.5, label="measured median")
    ax.plot([], [], "D", color=INK, ms=5, label="predicted mean (Siegmund, each step's own k and h)")
    ax.vlines([], 0, 0, color=INK, lw=2, label="predicted 10-90 % (simulated)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title(f"frames from the step to the trigger (k {k:.2f}, h {h:.1f} median; {m} frames per sample)",
                 fontsize=9)
    axo.axhline(0, color=GRAY, lw=1)
    axo.set_xticks(range(len(keys)), labels, fontsize=8)
    axo.set_xlabel("change at the step")
    axo.set_ylabel("onset estimate - true step (frames)")
    axo.grid(alpha=0.25, axis="y")
    axo.set_title("where the CUSUM places the start of the change", fontsize=9)
    fig.suptitle(a.title or f"Detection delay against change size ({rate:.0f} frames/s)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ev / "fig_rx_delays.png", dpi=140)
    plt.close(fig)
    (ev / "delays.json").write_text(json.dumps(out, indent=1))
    for g in out["groups"]:
        print(f"{100 * g['relative_change']:+6.1f} %: {g['detected']}/{g['steps']} detected, median delay "
              f"{g['delay_median']} frames (predicted mean {g['predicted_mean']:.0f}, p10-p90 "
              f"{g['predicted_p10_p50_p90'][0]:.0f}-{g['predicted_p10_p50_p90'][2]:.0f}); onset error median "
              f"{g['onset_error_median']}, |p90| {g['onset_error_p90_abs']}")


if __name__ == "__main__":
    main()
