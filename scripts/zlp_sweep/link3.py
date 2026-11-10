import numpy as np, pickle
from scipy import ndimage as ndi
exec(open('link2.py').read().split("res=[]")[0])
f=(0,1,1,1,1,1,1,1,1,0)
imgs=build(f)
# per-group line mass and per-column peak across bursts in the fixed arrangement (columns 1328+)
M=np.stack(imgs)                                          # (13,120,160)
print("group (fixed arrangement, display cols) : total thin-line mass / max over bursts of the column-summed line / bursts lighting it")
for g in range(NG):
    a=M[:,:,16*g:16*g+16]; tot=a.sum(); mx=a.sum(axis=1).max(); nb=(a.sum(axis=(1,2))>0.15*a.sum(axis=(1,2)).max()).sum()
    print(f"  {X0+16*g}-{X0+16*g+15}: mass {tot:9.0f}  peak col-sum {mx:7.0f}  bursts {nb}")
print("\nper column peak line response (sum over rows, max over bursts), fixed arrangement, columns 1344-1471:")
cs=M.sum(axis=1).max(axis=0)[16:144]
print(np.round(cs/cs.max(),2).reshape(8,16))
# the same in raw (before arrangement) - rows noise per group in the burst frames: temporal std of per-burst means in quiet bursts
F=np.load('F_h3.npy')                                   # (70,256,3264)
quiet=[i for i,b in enumerate(idx) if b>=45]
top=F[quiet][:,8:128,1328:1488]
print("\nquiet bursts (>=45): per-group std over bursts of column-mean level, and row-to-row noise within a burst:")
for g in range(NG):
    s=top[:,:,16*g:16*g+16]; print(f"  {X0+16*g}-{X0+16*g+15}: std over bursts {s.mean(axis=1).std(axis=0).mean():6.2f}   row noise {np.diff(s,axis=1).std(axis=1).mean():6.2f}   mean level {s.mean():8.1f}")
