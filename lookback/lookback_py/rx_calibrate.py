"""False-alarm calibration: replay a quiet run's projections through the trigger at several budgets.

    python lookback_py/rx_calibrate.py --run RUN_DIR --model MODEL_DIR --out OUT_DIR [--budgets 1e3,3e3,...]

RUN_DIR is a receiver run without events (scripts/run_rx_lookback.sh; dump/proj.f64 holds every frame's
projections). The reference engine (trigger_ref.py) fires on exactly the receiver's frames (rx_evaluate.py
checks this on every run), so replaying it offline with other false-alarm budgets measures how well the
threshold h, derived from the budget with Siegmund's approximation, holds the false-alarm rate. With the
budget shared by both directions of all tuned statistics, the expected number of false alarms is
(frames watched) / budget; frames spent learning after each trigger are not watched.

Writes calibration.json and fig_rx_false_alarms.png.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.trigger_ref import RUN, CusumEngine  # noqa: E402

BLUE, ORANGE, GRAY, INK = "#2a6fdb", "#e8833a", "#8a8f98", "#222222"


def poisson_interval(mean: float, level: float = 0.95) -> tuple[int, int]:
    """Central interval of a Poisson count with this mean."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    k, cdf = 0, math.exp(-mean)
    pmf = cdf
    lo = None
    while True:
        if lo is None and cdf >= lo_q:
            lo = k
        if cdf >= hi_q:
            return lo, k
        k += 1
        pmf *= mean / k
        cdf += pmf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets", default="1e3,3e3,1e4,3e4,1e5,3e5,1e6,1e7")
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((Path(a.model) / "plan" / "plan.json").read_text())
    rep = json.loads((run / "lookback_report.json").read_text())
    K = len(plan["projections"])
    proj = np.fromfile(run / "dump" / "proj.f64", dtype=np.float64).reshape(-1, K)
    n = proj.shape[0]
    tuned = [i for i, st in enumerate(plan["statistics"]) if st.get("change", 0) > 0]
    if not tuned:
        raise SystemExit("no statistic with a change: nothing to calibrate")

    rows = []
    for F in [float(b) for b in a.budgets.split(",")]:
        p = copy.deepcopy(plan)
        p["cusum"]["false_alarm_frames"] = F
        eng = CusumEngine(p, trace=True)
        trig = []
        for f in range(n):
            trig += eng.process(f, proj[f])
        watched = sum(sum(1 for r in eng.trace[i] if r[7] == RUN) * eng.params[i].m for i in tuned) / len(tuned)
        expected = watched / F
        lo, hi = poisson_interval(expected)
        row = {"budget_frames": F, "frames": n, "frames_watched": watched, "expected": expected,
               "expected_95": [lo, hi], "false_alarms": len(trig),
               "up": sum(1 for t in trig if t["direction"] > 0), "down": sum(1 for t in trig if t["direction"] < 0),
               "fast_rule": sum(1 for t in trig if t["rule"] == "fast"),
               "frames_per_false_alarm": watched / len(trig) if trig else None,
               "k_median": float(np.median([u["k"] for u in eng.tunings if u["statistic"] in
                                            {plan["statistics"][i]["name"] for i in tuned}])),
               "h_median": float(np.median([u["h"] for u in eng.tunings if u["statistic"] in
                                            {plan["statistics"][i]["name"] for i in tuned}]))}
        rows.append(row)
        print(f"budget {F:8.0e}: {len(trig):4d} false alarms (up {row['up']}, down {row['down']}) in {watched:.0f} "
              f"watched frames; expected {expected:.2f} (95 %: {lo}-{hi}); k {row['k_median']:.3f}, h {row['h_median']:.2f}")
    if rep.get("trigger_list") is not None:
        same = next((r for r in rows if abs(r["budget_frames"] - plan["cusum"]["false_alarm_frames"]) < 0.5), None)
        if same is not None and same["false_alarms"] != len(rep["trigger_list"]):
            print(f"WARNING: the receiver fired {len(rep['trigger_list'])} times, the replay {same['false_alarms']}")
    (out / "calibration.json").write_text(json.dumps({"run": str(run), "frames": n, "rows": rows}, indent=1))

    # Figure: measured against budgeted frames per false alarm.
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    F = np.array([r["budget_frames"] for r in rows])
    w = np.array([r["frames_watched"] for r in rows])
    c = np.array([r["false_alarms"] for r in rows])
    lo = np.array([r["expected_95"][0] for r in rows])
    hi = np.array([r["expected_95"][1] for r in rows])
    grid = np.logspace(np.log10(F.min()) - 0.2, np.log10(F.max()) + 0.2, 50)
    ax.plot(grid, grid, color=GRAY, lw=1, ls="--", label="measured = budget")
    ax.fill_between(F, w / np.maximum(hi, 0.5), np.where(lo > 0, w / np.maximum(lo, 1e-9), grid.max() * 10),
                    color=GRAY, alpha=0.2, lw=0, label="95 % range for a correct budget")
    has = c > 0
    ax.plot(F[has], w[has] / c[has], "o", color=BLUE, ms=7, label="measured (replay of the quiet run)")
    if (~has).any():
        ax.plot(F[~has], w[~has], marker="^", ls="none", color=BLUE, mfc="white", ms=7,
                label="no false alarm: lower bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(grid.min(), grid.max())
    ax.set_ylim(grid.min(), max(grid.max(), w.max() * 2))
    ax.set_xlabel("false-alarm budget (frames per false alarm, set)")
    ax.set_ylabel("measured frames per false alarm")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"{n} frames without events ({w.max() / 1e3:.0f}k watched at the largest budget)", fontsize=9)
    up = np.array([r["up"] for r in rows])
    dn = np.array([r["down"] for r in rows])
    x = np.arange(len(rows))
    axr.bar(x - 0.2, up, width=0.38, color=BLUE, label="rise (g+)")
    axr.bar(x + 0.2, dn, width=0.38, color=ORANGE, label="fall (g-)")
    axr.plot(x, np.array([r["expected"] for r in rows]) / 2, "_", color=INK, ms=16, mew=2,
             label="expected per direction")
    axr.set_xticks(x, [f"{v:.0e}".replace("e+0", "e") for v in F], fontsize=8)
    axr.set_yscale("symlog", linthresh=1)
    axr.set_xlabel("budget (frames)")
    axr.set_ylabel("false alarms")
    axr.legend(fontsize=8, frameon=False)
    axr.grid(alpha=0.25, axis="y")
    fig.suptitle(a.title or "False-alarm calibration of the change-tuned CUSUM", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_rx_false_alarms.png", dpi=140)
    plt.close(fig)
    print(f"wrote {out}/calibration.json, fig_rx_false_alarms.png")


if __name__ == "__main__":
    main()
