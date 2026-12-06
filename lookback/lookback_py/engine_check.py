"""Compare the C++ trigger engine (cpp/engine_test, host build of engine_core.h) with the Python reference.

    python lookback_py/engine_check.py --plan PLAN_DIR --features FEATURES.f64 --cpp OUT.json [--report REPORT.json]

FEATURES.f64 is [frames][features] float64. OUT.json is engine_test's output for the same plan and
features. Signals (every fire, with what the logic did with it), triggers, tunings and capture windows
must agree: frames, statistics, rules, directions and onsets exactly, values to 1e-9 relative. With
--report, the triggers must also equal those a receiver run recorded (its lookback_report.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.trigger_ref import CaptureLogic, CusumEngine, TriggerLogic  # noqa: E402


def run_reference(plan: dict, feat: np.ndarray) -> dict:
    engine, logic, captures = CusumEngine(plan), TriggerLogic(plan), CaptureLogic(plan)
    triggers = []
    for f in range(feat.shape[0]):
        new = logic.on_frame(f)
        for e in engine.process(f, feat[f]):
            new += logic.on_fire(e)
        for t in new:
            triggers.append(t)
            captures.on_trigger(t)
        captures.on_frame_done(f)
    caps = [{"index": c.index, "start": c.start, "end": min(c.end, feat.shape[0] - 1), "triggers": len(c.triggers)}
            for c in captures.finish()]
    return {"signals": logic.signals, "triggers": triggers, "tunings": engine.tunings, "captures": caps}


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return a == b or abs(a - b) <= tol * max(abs(a), abs(b), 1e-300)


def compare(what: str, a: list[dict], b: list[dict], exact: tuple, approx: tuple = ()) -> int:
    bad = 0
    if len(a) != len(b):
        print(f"  {what}: {len(a)} against {len(b)}")
        bad += 1
    for i, (x, y) in enumerate(zip(a, b)):
        for key in exact:
            if x.get(key, "") != y.get(key, ""):
                print(f"  {what}[{i}].{key}: {x.get(key)!r} against {y.get(key)!r}")
                bad += 1
        for key in approx:
            if not close(float(x[key]), float(y[key])):
                print(f"  {what}[{i}].{key}: {x[key]!r} against {y[key]!r}")
                bad += 1
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--cpp", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    plan = json.loads((Path(a.plan) / "plan.json").read_text())
    n_feat = len(plan["projections"]) + len(plan.get("features", []))
    feat = np.fromfile(a.features, dtype=np.float64).reshape(-1, n_feat)
    ref = run_reference(plan, feat)
    cpp = json.loads(Path(a.cpp).read_text())
    fire_exact = ("frame", "statistic", "rule", "direction", "onset_estimate")
    fire_approx = ("z", "g", "baseline", "sigma", "value", "k", "h")
    bad = compare("signals", ref["signals"], cpp["signals"], fire_exact + ("disposition",), fire_approx)
    bad += compare("triggers", ref["triggers"], cpp["triggers"], fire_exact + ("coincidence",))
    bad += compare("tunings", ref["tunings"], cpp["tunings"], ("frame", "statistic"),
                   ("k", "h", "k_down", "h_down", "mu", "sigma", "ref", "delay_frames"))
    bad += compare("captures", ref["captures"], cpp["captures"], ("index", "start", "end", "triggers"))
    print(f"{feat.shape[0]} frames, {n_feat} features, {len(plan['statistics'])} statistics: Python and C++ give "
          f"{len(ref['signals'])} signals, {len(ref['triggers'])} triggers, {len(ref['tunings'])} tunings, "
          f"{len(ref['captures'])} captures; {bad} differences")
    if a.report:
        rep = json.loads(Path(a.report).read_text())
        bad_rep = compare("report triggers", ref["triggers"], rep["trigger_list"], fire_exact, ("z", "g", "k", "h"))
        print(f"against the recorded run: {len(rep['trigger_list'])} triggers, {bad_rep} differences")
        bad += bad_rep
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
