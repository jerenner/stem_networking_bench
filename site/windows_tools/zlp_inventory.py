"""READ-ONLY: inventory of the burst files of the ZLP sweep (metadata only, no pixel data is read).

usage: python zlp_inventory.py BURSTS_DIR MAX_AGE_MINUTES
Lists every .h5 below BURSTS_DIR changed in the last MAX_AGE_MINUTES (oldest first): size, time (host clock, UTC),
dataset name/shape/dtype and the small attributes (processing stage, first frame, flips, layout version, ...).
"""
import os
import sys
import time

import h5py

root, minutes = sys.argv[1], float(sys.argv[2])
now = time.time()
rows = []
for base, _, names in os.walk(root):
    for name in names:
        if name.endswith(".h5"):
            path = os.path.join(base, name)
            st = os.stat(path)
            if now - st.st_mtime <= minutes * 60:
                rows.append((st.st_mtime, st.st_size, path))
rows.sort()
print(f"{len(rows)} files under {root} changed in the last {minutes:g} min (host clock now {time.strftime('%F %T', time.gmtime(now))} UTC)")
for mtime, size, path in rows:
    print(f"\n{time.strftime('%F %T', time.gmtime(mtime))} UTC  {size / 1e6:8.1f} MB  {os.path.relpath(path, root)}")
    try:
        with h5py.File(path, "r") as f:
            for key in f:
                item = f[key]
                if isinstance(item, h5py.Dataset):
                    attrs = {k: (v if getattr(v, "size", 1) <= 8 else "<array>") for k, v in item.attrs.items()}
                    print(f"    /{key}: shape {item.shape} dtype {item.dtype}")
                    for k, v in attrs.items():
                        print(f"        {k} = {v}")
            for k, v in f.attrs.items():
                print(f"    file attr {k} = {v if getattr(v, 'size', 1) <= 8 else '<array>'}")
    except Exception as error:
        print("    unreadable:", error)
