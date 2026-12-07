"""Runs INSIDE the test container (python3 + pyzmq + numpy). Talks to the synthetic test receiver (PUB 5586, control 5587).
Self-checking: the synthetic 'ramp' pattern repeats every 128 frames, so every bucket is identical and
cumulative == buckets * bucket_sum (per receiver). Also tests restart without receiver restart and the include_cumulative toggle."""
import json
import sys
import time

import numpy as np
import zmq

PUB, CTL = "tcp://127.0.0.1:5586", "tcp://127.0.0.1:5587"
ctx = zmq.Context()
sub = ctx.socket(zmq.SUB)
sub.setsockopt(zmq.RCVTIMEO, 2000)
sub.setsockopt_string(zmq.SUBSCRIBE, "stem")
sub.connect(PUB)
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (("  -- " + str(detail)) if detail else ""), flush=True)


def ctl(req):
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, 8000)
    s.setsockopt(zmq.LINGER, 0)
    s.connect(CTL)
    s.send_json(req)
    try:
        return s.recv_json()
    finally:
        s.close()


def find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def collect(seconds):
    out, end = [], time.time() + seconds
    while time.time() < end:
        try:
            parts = sub.recv_multipart()
        except zmq.Again:
            continue
        meta = json.loads(parts[1])
        names = [n for n in meta["parts"] if n != "metadata"]
        arrays = {n: np.frombuffer(p, dtype="<f4").reshape(meta["height"], meta["width"]) for n, p in zip(names, parts[2:])}
        out.append((meta, arrays))
    return out


def ratio_errors(products):
    worst = 0.0
    for meta, a in products:
        if "cumulative" not in a or "sum" not in a:
            continue
        b = meta["accumulation"]["buckets"]
        expect = b * a["sum"].astype(np.float64)
        err = np.max(np.abs(a["cumulative"].astype(np.float64) - expect)) / max(1.0, np.max(np.abs(expect)))
        worst = max(worst, err)
    return worst


print("waiting for products ...", flush=True)
p1 = collect(12)
check("receiving products", len(p1) > 5, f"{len(p1)} products in 12 s")
if not p1:
    print("RESULT: cannot continue"); sys.exit(1)
check("every product carries cumulative + accumulation metadata",
      all("cumulative" in a and "accumulation" in m for m, a in p1))
check("cumulative == buckets * bucket_sum (relative error < 1e-6)", ratio_errors(p1) < 1e-6, f"worst {ratio_errors(p1):.2e}")
recs = sorted({m["receiver_id"] for m, _ in p1})
check("both receivers publish", recs == [0, 1], recs)
for r in recs:
    seq = [m["accumulation"]["buckets"] for m, _ in p1 if m["receiver_id"] == r]
    check(f"rx{r}: bucket counter strictly increasing", all(y > x for x, y in zip(seq, seq[1:])), f"{seq[0]}..{seq[-1]}")
check("epoch constant before restart", len({m["accumulation"]["epoch"] for m, _ in p1}) == 1)
epoch0 = p1[-1][0]["accumulation"]["epoch"]
last_b = {r: [m["accumulation"]["buckets"] for m, _ in p1 if m["receiver_id"] == r][-1] for r in recs}
state = ctl({"command": "get_state"})
check("get_state reports accumulation_epoch", find(state, "accumulation_epoch") == epoch0 or find(state, "accumulation_epoch") is not None,
      f"state {find(state, 'accumulation_epoch')} vs stream {epoch0}")

print("--- restart accumulation (no receiver restart) ---", flush=True)
reply = ctl({"command": "set_runtime", "thinned_stream": {"accumulation": {"action": "restart"}}})
check("restart accepted", reply.get("ok", True) is not False, str(reply)[:120] if reply.get("ok") is False else "")
p2 = collect(10)
new = [(m, a) for m, a in p2 if m["accumulation"]["epoch"] == epoch0 + 1]
check("new epoch appears (epoch+1)", len(new) > 0, f"{len(new)} of {len(p2)} products")
for r in recs:
    first = [m["accumulation"]["buckets"] for m, _ in new if m["receiver_id"] == r][:1]
    check(f"rx{r}: bucket counter restarted (was {last_b[r]})", bool(first) and first[0] < last_b[r], first)
check("after restart cumulative == buckets * bucket_sum", ratio_errors(new) < 1e-6, f"worst {ratio_errors(new):.2e}")
seen_new = {}
ordered = True
for m, _ in p2:
    r = m["receiver_id"]
    if m["accumulation"]["epoch"] == epoch0 + 1:
        seen_new[r] = True
    elif seen_new.get(r):
        ordered = False
check("no old-epoch product after a new-epoch one (same receiver)", ordered)

print("--- include_cumulative off / on ---", flush=True)
ctl({"command": "set_runtime", "thinned_stream": {"include_cumulative": False}})
collect(2)
p3 = collect(4)
check("cumulative part absent when switched off", len(p3) > 0 and all("cumulative" not in a for _, a in p3))
ctl({"command": "set_runtime", "thinned_stream": {"include_cumulative": True}})
collect(2)
p4 = collect(6)
check("cumulative back when switched on", len(p4) > 0 and all("cumulative" in a for _, a in p4))
check("switching on starts a new epoch", p4 and p4[-1][0]["accumulation"]["epoch"] > epoch0 + 1,
      p4[-1][0]["accumulation"]["epoch"] if p4 else "")
bad = ctl({"command": "set_runtime", "thinned_stream": {"accumulation": {"action": "bogus"}}})
check("bad accumulation action rejected", bad.get("ok") is False, str(bad)[:100])
print(f"RESULT: {sum(results)} of {len(results)} checks passed", flush=True)
sys.exit(0 if all(results) else 1)
