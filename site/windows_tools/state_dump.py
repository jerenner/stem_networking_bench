"""READ-ONLY: ask the receiver supervisor for get_state (same request the GUI polls) and print what matters."""
import json
import sys
import zmq

endpoint = sys.argv[1] if len(sys.argv) > 1 else "tcp://192.168.111.12:5557"
s = zmq.Context.instance().socket(zmq.REQ)
s.setsockopt(zmq.LINGER, 0)
s.setsockopt(zmq.RCVTIMEO, 5000)
s.setsockopt(zmq.SNDTIMEO, 5000)
s.connect(endpoint)
s.send_json({"command": "get_state"})
st = s.recv_json()

def find(d, key, path=""):
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{path}.{k}" if path else k
            if k == key:
                yield p, v
            yield from find(v, key, p)

print("endpoint:", endpoint, "ok:", st.get("ok"))
print("acquisition:", json.dumps(st.get("acquisition"), sort_keys=True))
for key in ("expected_tile_ids", "tile_ids"):
    for p, v in find(st, key):
        v = list(v) if isinstance(v, list) else v
        print(f"{p}: n={len(v) if hasattr(v, '__len__') else v} -> {v}")
print("--- keys with 'tile', 'incomplete', 'drop', 'late', 'packet', 'frames' (values) ---")
def walk(d, path=""):
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{path}.{k}" if path else k
            if any(w in k.lower() for w in ("tile", "incomplete", "drop", "late", "packet", "frames", "missing")) \
               and not isinstance(v, (dict,)):
                text = json.dumps(v)
                print(f"{p}: {text[:300]}")
            walk(v, p)
walk(st)
print("--- full state (passwords removed) ---")
txt = json.dumps(st, indent=1, sort_keys=True)
print("\n".join(l for l in txt.splitlines() if "password" not in l.lower()))
