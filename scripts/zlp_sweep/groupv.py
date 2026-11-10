import numpy as np, itertools
from scipy import ndimage as ndi
Lb=np.load('L_h1b.npy')
def build(groups, toggled, k):
    """image of burst k over the listed 16-col groups (start columns), V-toggled where flagged (binned rows reversed)"""
    cols=[]
    for g,t in zip(groups,toggled):
        a=Lb[k][8:248,g:g+16]
        cols.append(a[::-1] if t else a)
    return np.concatenate(cols,axis=1)
def peakpath(img):
    w=ndi.uniform_filter1d(img,5,axis=1); w=np.where(w>12,w,0.0)
    m=w.sum(axis=1); ok=m>0; pk=np.where(ok,w.argmax(axis=1),np.nan); return pk,ok
def score(img):
    pk,ok=peakpath(img)
    if ok.sum()<30: return 1e9,0,0
    top=pk[:120]; bot=pk[120:]
    # roughness of the peak path over all rows with signal (nan-skipping) + junction jump between last valid top row and first valid bottom row
    idx=np.flatnonzero(ok); d=np.abs(np.diff(pk[idx])); rough=d.mean()
    jt=np.flatnonzero(ok[:120]); jb=np.flatnonzero(ok[120:])
    jump=abs(pk[jt[-1]]-pk[120+jb[0]]) if len(jt) and len(jb) else 0
    both=int(len(jt)>0 and len(jb)>0)
    return rough+0.5*jump - 3*both, ok.sum(), jump
def run(k,start,n,expect_both=True):
    groups=[start+16*i for i in range(n)]; res=[]
    for t in itertools.product([0,1],repeat=n):
        s,rows,jump=score(build(groups,t,k)); res.append((s,t,rows,jump))
    res.sort(key=lambda r:r[0])
    print(f"burst {k}: groups {groups[0]}..{groups[-1]+15}; best:")
    for s,t,rows,jump in res[:4]: print(f"    toggles {t}  score {s:6.2f} rows {rows:3d} junction jump {jump:4.1f}")
    cur=[r for r in res if r[1]==tuple(1 if (g in range(2752,2944)) else 0 for g in groups)][0]
    print(f"    current H2 toggles {cur[1]}  score {cur[0]:6.2f} rows {cur[2]} jump {cur[3]:.1f}")
run(6,2720,6); run(5,2832,4); run(4,2864,4); run(3,2912,6); run(2,2976,6)
