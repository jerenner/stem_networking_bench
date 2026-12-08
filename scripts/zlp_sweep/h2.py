import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
Lb=np.load('L_h1b.npy')
def vflip(L,c0,c1):
    o=L.copy(); o[:,:,c0:c1]=L[:,::-1,c0:c1]; return o
def stats(L,k,x0,x1):
    W=ndi.uniform_filter1d(L[k][8:248,x0:x1],3,axis=1); W=np.where(W>12,W,0.0); xs=np.arange(x1-x0)
    m=W.sum(axis=1); ok=m>0.3*np.median(m[m>0]); c=(W@xs)/np.maximum(m,1e-9)
    s=np.sqrt(np.maximum((W@(xs*xs))/np.maximum(m,1e-9)-c*c,0)); dd=np.abs(np.diff(c[ok]))
    return ok.sum(), np.average(s[ok],weights=m[ok]), dd.mean()
windows={0:(3150,3264),1:(3040,3200),2:(2960,3060),3:(2900,3000),4:(2850,2950),5:(2820,2900),6:(2680,2840)}
cands={'H1b':Lb,'V toggle unit 40':vflip(Lb,2752,2816),'V toggle block 0 (2752-3007)':vflip(Lb,2752,3008),'V toggle blocks 0+1 (2752-3263)':vflip(Lb,2752,3264),'V toggle 2752-2943':vflip(Lb,2752,2944)}
print('per burst: rows-with-line / rms width / mean |centroid step| (smaller = smoother)')
for name,L in cands.items():
    print(name)
    print('   '+'  '.join(f"b{k}:{stats(L,k,*windows[k])[0]:3d} {stats(L,k,*windows[k])[1]:4.1f} {stats(L,k,*windows[k])[2]:.2f}" for k in range(7)))
print()
import itertools
rows=[]
for t in itertools.product([0,1],repeat=4):          # toggles for units 40..43 (cols 2752+64j)
    L=Lb.copy()
    for j,tt in enumerate(t):
        if tt: L=vflip(L,2752+64*j,2752+64*j+64)
    st=[stats(L,k,*windows[k]) for k in range(2,7)]
    rows.append((sum(s[1] for s in st), t, st))
rows.sort(key=lambda r:r[0])
print("toggle flags for units 40,41,42,43 | bursts 2..6: rows / width / step")
for tot,t,st in rows[:8]:
    print(t, f"sum width {tot:5.1f} | "+"  ".join(f"b{k}:{s[0]:3d} {s[1]:4.1f} {s[2]:.2f}" for k,s in zip(range(2,7),st)))
print('H1b (0,0,0,0):', [r for r in rows if r[1]==(0,0,0,0)][0][0])
