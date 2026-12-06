"""Compare two receiver runs with the look-back recorder: counters, triggers, captures, tunings, per-frame dumps."""
import json, os, sys, glob, hashlib

A, B = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
a = json.load(open(A + "/lookback_report.json"))
b = json.load(open(B + "/lookback_report.json"))
out = {"reference": A, "run": B, "counters": {}, "lists": {}, "dumps": {}, "timing_p50_ms": {}}
for k in ["frames", "buckets", "gaps", "triggers", "captures", "capture_frames", "capture_bytes_written", "fires",
          "engine_mismatches", "hot_overflows", "event_overflows", "staging_waits", "statistics"]:
    out["counters"][k] = {"reference": a[k], "run": b[k], "same": a[k] == b[k]}
    print(f"{k:24s} reference {a[k]:>14}  run {b[k]:>14}  {'same' if a[k] == b[k] else 'DIFFERENT'}")
for name in ["trigger_list", "capture_list", "signals", "tunings"]:
    x, y = a[name], b[name]
    r = {"reference": len(x), "run": len(y)}
    if len(x) == len(y):
        r["identical_entries"] = sum(1 for p, q in zip(x, y) if p == q)
        worst, other = 0.0, 0
        for p, q in zip(x, y):
            for k in p:
                if p[k] == q.get(k):
                    continue
                if isinstance(p[k], float) and isinstance(q.get(k), float):
                    worst = max(worst, abs(p[k] - q[k]) / max(abs(p[k]), 1e-300))
                else:
                    other += 1
        r["non_float_fields_differing"], r["largest_relative_float_difference"] = other, worst
    out["lists"][name] = r
    print(f"{name:14s} {r}")
def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()
for f in sorted(glob.glob(B + "/dump/*")):
    g = A + "/dump/" + os.path.basename(f)
    if os.path.exists(g):
        same = os.path.getsize(f) == os.path.getsize(g) and digest(f) == digest(g)
        out["dumps"][os.path.basename(f)] = {"bytes": os.path.getsize(f), "identical": same}
        print(f"dump {os.path.basename(f):22s} {os.path.getsize(f):>12} bytes  {'identical' if same else 'DIFFERENT'}")
    else:
        out["dumps"][os.path.basename(f)] = {"bytes": os.path.getsize(f), "identical": None}
        print(f"dump {os.path.basename(f):22s} no counterpart in the reference run")
for k in ["handoff_to_decision_ms", "bucket_gpu_ms", "ring_copy_ms", "bucket_reduce_ms", "bucket_trigger_ms"]:
    out["timing_p50_ms"][k] = {"reference": a[k]["p50"], "run": b[k]["p50"]}
    print(f"{k:24s} p50 reference {a[k]['p50']:.3f}  run {b[k]['p50']:.3f}   p99 {a[k]['p99']:.3f} / {b[k]['p99']:.3f}")
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w"), indent=1)
