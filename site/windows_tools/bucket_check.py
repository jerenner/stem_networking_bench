"""READ-ONLY: subscribe to the receiver live stream (thinned_stream) and report, per receiver, how complete
the 128-frame buckets are. Each product's metadata carries received_packets / expected_packets / complete
for the exact bucket whose sum (and representative frame) the GUI shows. Payload arrays are ignored.

usage: python bucket_check.py [endpoint=tcp://192.168.111.12:5556] [seconds=120]
Sends nothing to the receiver (SUB socket only)."""
import json
import sys
import time
from collections import defaultdict

import zmq

endpoint = sys.argv[1] if len(sys.argv) > 1 else "tcp://192.168.111.12:5556"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0

ctx = zmq.Context.instance()
sub = ctx.socket(zmq.SUB)
sub.setsockopt(zmq.LINGER, 0)
sub.setsockopt(zmq.RCVHWM, 4)
sub.setsockopt(zmq.SUBSCRIBE, b"stem")
sub.connect(endpoint)
poller = zmq.Poller()
poller.register(sub, zmq.POLLIN)

print("endpoint:", endpoint, "listening for", seconds, "s (stream is ~1-10 products/s total)")
rows = defaultdict(list)
stages = set()
t_end = time.monotonic() + seconds
t0 = time.time()
while time.monotonic() < t_end:
    if not poller.poll(1000):
        continue
    parts = sub.recv_multipart()
    if len(parts) < 2:
        continue
    try:
        md = json.loads(parts[1].decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        print("bad metadata:", e)
        continue
    rid = md.get("receiver_id")
    stages.add(md.get("processing_stage"))
    rows[rid].append({
        "t": time.time() - t0,
        "batch": md.get("batch_index"),
        "first_frame": md.get("first_frame"),
        "recv": md.get("received_packets"),
        "exp": md.get("expected_packets"),
        "complete": md.get("complete"),
        "stage": md.get("processing_stage"),
        "parts": md.get("parts"),
        "acc": md.get("accumulation"),
    })

print("processing_stage(s) seen:", sorted(str(s) for s in stages))
if not rows:
    print("NO PRODUCTS RECEIVED (receiver stopped / not publishing / wrong endpoint / acquisition idle)")
    sys.exit(0)

for rid in sorted(rows, key=lambda x: (x is None, x)):
    r = rows[rid]
    n = len(r)
    ncomplete = sum(1 for x in r if x["complete"])
    fracs = [1.0 - x["recv"] / x["exp"] for x in r if x["exp"]]
    missing = [x["exp"] - x["recv"] for x in r if x["exp"]]
    print()
    print(f"=== receiver {rid}: {n} products, {ncomplete} complete, {n - ncomplete} incomplete "
          f"({100.0 * (n - ncomplete) / n:.1f}% incomplete) ===")
    if fracs:
        fs = sorted(fracs)
        print(f"  expected packets per bucket: {r[0]['exp']}")
        print(f"  missing fraction per bucket: mean {100*sum(fs)/len(fs):.4f}%  median {100*fs[len(fs)//2]:.4f}%  "
              f"max {100*fs[-1]:.4f}%")
        print(f"  missing packets per bucket : min {min(missing)}  max {max(missing)}")
        print(f"  (a missing 1 frame = {r[0]['exp'] // 128 if r[0]['exp'] else '?'} packets; "
              f"=> max missing = {max(missing) / (r[0]['exp'] / 128):.2f} frames-equivalent)")
    with_acc = [x for x in r if x.get("acc")]
    if with_acc:
        a0, a1 = with_acc[0]["acc"], with_acc[-1]["acc"]
        print(f"  CUMULATIVE part present in {len(with_acc)}/{n} products; epoch {a0['epoch']}..{a1['epoch']}; "
              f"last: {a1['buckets']} buckets, {a1['frames']} frames, effective {a1['effective_frames']:.1f} "
              f"({100.0 * a1['effective_frames'] / max(a1['frames'], 1):.2f}% of frames), stage {a1.get('stage')}")
    else:
        print("  no cumulative part/accumulation metadata in this receiver's products (old receiver build, or include_cumulative off)")
    first = r[0]["batch"]
    print(f"  batch_index {first} .. {r[-1]['batch']}  first_frame {r[0]['first_frame']} .. {r[-1]['first_frame']}")
    print("  per product (t[s] batch first_frame received/expected complete):")
    for x in r[:60]:
        print(f"   {x['t']:7.1f} {x['batch']!s:>8} {x['first_frame']!s:>10} {x['recv']}/{x['exp']} {x['complete']}")
    if n > 60:
        print(f"   ... {n - 60} more")
