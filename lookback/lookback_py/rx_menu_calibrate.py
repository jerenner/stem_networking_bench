"""False alarms of a trigger menu against its budget: replay a quiet run's features at several budgets.

    python lookback_py/rx_menu_calibrate.py --run RUN_DIR --engine-test cpp/engine_test --out OUT_DIR
                                            [--budgets 1e4,3e4,1e5,3e5]

RUN_DIR is a receiver run without events, made with `lookback.dump_extra: true` (dump/proj.f64 and
dump/extra.f64 hold every frame's features), or a menu_sim.py output (features.f64). The run's plan is
replayed by the host engine (cpp/engine_test, the same source as the GPU engine) with every false-alarm
budget in the plan scaled to each of --budgets. The plan's shared budget covers the named statistics
together; a scan has the same budget again for all its bins. Expected fires are frames / budget for each
group; the frames a statistic spends relearning after a fire are not subtracted.

Writes calibration.json and calibration.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.rx_calibrate import poisson_interval  # noqa: E402


def scaled_plan_text(text: str, budget: float) -> tuple[str, float]:
    """plan.txt with the shared budget set to `budget` and every statistic's own budget scaled alike."""
    lines = text.splitlines()
    base = next(float(ln.split()[1]) for ln in lines if ln.startswith("false_alarm_frames "))
    out = []
    for ln in lines:
        tok = ln.split()
        if tok and tok[0] == "false_alarm_frames":
            ln = f"false_alarm_frames {budget!r}"
        elif tok and tok[0] == "statopt" and "fa_frames" in tok:
            i = tok.index("fa_frames") + 1
            tok[i] = repr(float(tok[i]) * budget / base)
            ln = " ".join(tok)
        out.append(ln)
    return "\n".join(out) + "\n", base


def statistic_groups(text: str) -> dict:
    """Statistic name -> 'named' or 'scan' (a statistic with its own budget belongs to a scan)."""
    own = {ln.split()[1] for ln in text.splitlines() if ln.startswith("statopt ") and "fa_frames" in ln.split()}
    names = [ln.split()[1] for ln in text.splitlines() if ln.startswith("statistic ")]
    return {n: ("scan" if n in own else "named") for n in names}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--plan", help="plan directory (default: found from RUN_DIR/metadata.txt, or RUN_DIR/plan)")
    ap.add_argument("--engine-test", required=True, help="cpp/engine_test binary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets", default="1e4,3e4,1e5,3e5")
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plan_dir = Path(a.plan) if a.plan else None
    if plan_dir is None and (run / "metadata.txt").exists():
        for ln in (run / "metadata.txt").read_text().splitlines():
            if ln.startswith("model="):
                plan_dir = Path(ln.split("=", 1)[1]) / "plan"
    if plan_dir is None:
        plan_dir = run / "plan"
    text = (plan_dir / "plan.txt").read_text()
    groups = statistic_groups(text)
    n_feat = sum(1 for ln in text.splitlines() if ln.split()[:1] in (["projection"], ["bin"], ["template"]))

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        if (run / "features.f64").exists():
            features = run / "features.f64"
        else:
            proj = np.fromfile(run / "dump" / "proj.f64", dtype=np.float64)
            extra = np.fromfile(run / "dump" / "extra.f64", dtype=np.float64)
            # proj is [frames][K], extra is [frames][n_feat - K]; K follows from the two sizes.
            frames = (proj.size + extra.size) // n_feat
            feat = np.concatenate([proj.reshape(frames, -1), extra.reshape(frames, -1)], axis=1)
            assert feat.shape[1] == n_feat, (feat.shape, n_feat)
            features = tmp / "features.f64"
            feat.tofile(features)
        frames = os.path.getsize(features) // (8 * n_feat)

        rows = []
        for budget in [float(b) for b in a.budgets.split(",")]:
            pdir = tmp / f"plan_{budget:g}"
            pdir.mkdir()
            new_text, base = scaled_plan_text(text, budget)
            (pdir / "plan.txt").write_text(new_text)
            for f in plan_dir.iterdir():
                if f.name != "plan.txt":
                    os.symlink(f.resolve(), pdir / f.name)
            res = tmp / f"out_{budget:g}.json"
            subprocess.run([a.engine_test, str(pdir), str(features), str(res)], check=True, stdout=subprocess.DEVNULL)
            d = json.loads(res.read_text())
            count = {g: {"up": 0, "down": 0} for g in ("named", "scan")}
            per_stat: dict = {}
            for s in d["signals"]:
                if s["rule"] != "cusum":
                    continue
                g = groups[s["statistic"]]
                way = "up" if s["direction"] > 0 else "down"
                count[g][way] += 1
                if g == "named":
                    per_stat.setdefault(s["statistic"], {"up": 0, "down": 0})[way] += 1
            other = sum(1 for s in d["signals"] if s["rule"] != "cusum")
            expected = frames / budget
            row = {"budget_frames": budget, "expected_per_group": expected, "other_rule_fires": other,
                   "triggers": sum(1 for t in d["triggers"] if t.get("rule") != "periodic"), "named_statistics": per_stat}
            for g in ("named", "scan"):
                if g in groups.values():
                    n = count[g]["up"] + count[g]["down"]
                    lo, hi = poisson_interval(expected)
                    row[g] = {**count[g], "fires": n, "ratio": n / expected, "expected_95": [lo, hi]}
            rows.append(row)

    summary = {"run": str(run), "frames": frames, "plan_budget_frames": base, "budgets": rows,
               "statistics": {g: sum(1 for v in groups.values() if v == g) for g in ("named", "scan")}}
    (out / "calibration.json").write_text(json.dumps(summary, indent=1))
    md = [f"# {a.title or 'False alarms against the budget'}", "",
          f"- {frames:,} quiet frames; {summary['statistics']['named']} named statistics share one budget, "
          f"{summary['statistics']['scan']} scan bins share the same budget again.",
          "- Replayed by the host engine at each budget. Expected fires per group: frames / budget "
          "(95 % Poisson range in brackets).", "",
          "| budget (frames per false alarm) | expected | named: fires (up / down) | ratio | scan: fires (up / down) | ratio |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [f"{r['budget_frames']:,.0f}", f"{r['expected_per_group']:.1f} [{r['named']['expected_95'][0]}-"
                 f"{r['named']['expected_95'][1]}]"]
        for g in ("named", "scan"):
            if g in r:
                cells += [f"{r[g]['fires']} ({r[g]['up']} / {r[g]['down']})", f"{r[g]['ratio']:.2f}"]
            else:
                cells += ["", ""]
        md.append("| " + " | ".join(cells) + " |")
    md += ["", "Named statistics, fires up / down at each budget:", ""]
    names = [n for n, g in groups.items() if g == "named"]
    md += ["| budget | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in rows:
        md.append(f"| {r['budget_frames']:,.0f} | " + " | ".join(
            f"{r['named_statistics'].get(n, {}).get('up', 0)} / {r['named_statistics'].get(n, {}).get('down', 0)}"
            for n in names) + " |")
    (out / "calibration.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
