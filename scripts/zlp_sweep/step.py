import numpy as np, json
from scipy import ndimage as ndi
Z=np.load('/private/tmp/zlp_data.npz'); m=Z['means'].astype(np.float64)       # (20,120,3840) raw counts, receiver frame
# line pixels of burst k in RECEIVER coordinates: where F_k - F_{k-1} (and F_k - F_{k+1}) are both large
def linepix(k):
    prev=m[k-1] if k>0 else m[k+1]; nxt=m[k+1]
    sel=((m[k]-prev)>60)&((m[k]-nxt)>60)
    return sel
print("per-burst mean RAW level (counts) over the pixels lit by burst k, for bursts 0..18")
print("lit by   npx   levels: bursts 0..18 (relative to their own median of all bursts, counts)")
for k in range(1,18):
    sel=linepix(k); n=int(sel.sum())
    if n<200: print(k,n,'too few'); continue
    lv=np.array([m[b][sel].mean() for b in range(19)])
    lv_rel=lv-np.median(lv)
    print(f"{k:3d} {n:6d}  "+" ".join(f"{x:5.0f}" for x in lv_rel))
