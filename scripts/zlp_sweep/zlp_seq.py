"""What a column map does to a ZLP-line sequence.
usage: python3 zlp_seq.py data.npz out_prefix map1.json [map2.json ...]
data.npz from zlp_extract2.py (means (N,120,3840) raw, 'indices'); maps = receiver-frame JSONs (columns permutation + row_ops.V).
For every map: display frames (4-row bins), difference images within runs of consecutive burst numbers, thin line
L_k = min(F_k - F_{k-1}, F_k - F_{k+1}) (the step a pixel keeps after exposure cancels), per-burst line position (peak of the column
profile), rms width, rows with line (240 = visible in both halves), and the position steps between consecutive bursts."""
import json, sys, numpy as np
from scipy import ndimage as ndi
Z=np.load(sys.argv[1]); out=sys.argv[2]; maps=sys.argv[3:]
means=Z['means'].astype(np.float64); N=len(means); idx=Z['indices'] if 'indices' in Z.files else np.arange(N)
def bin256(m): f=np.zeros((256,3840)); f[8:128]=m; return f
def apply(f,M):
    cols=np.array(M['columns']); V=np.array(M['row_ops']['V'])
    o=f[:,cols].copy(); o[:,V]=o[::-1,V]
    zlp=o[:,:768].reshape(256,4,192).mean(axis=1); return np.concatenate([zlp,o[:,768:]],axis=1)
runs=[]; s=0
for i in range(1,N+1):
    if i==N or idx[i]!=idx[i-1]+1: runs.append((s,i)); s=i
print('runs of consecutive burst numbers:',[(int(idx[a]),int(idx[b-1])) for a,b in runs])
res={}
for mp in maps:
    M=json.load(open(mp)); name=M.get('name',mp)
    F=np.stack([apply(bin256(m),M) for m in means])            # (N,256,3264)
    L=np.zeros_like(F); D=np.zeros_like(F)
    for a,b in runs:
        for k in range(a,b):
            prev=F[k-1] if k>a else (F[k+1] if k+1<b else F[k]); nxt=F[k+1] if k+1<b else (F[k-1] if k>a else F[k])
            D[k]=F[k]-prev if k>a else F[k]-nxt
            L[k]=np.clip(np.minimum(F[k]-prev,F[k]-nxt),0,None)
    S=ndi.uniform_filter1d(L[:,8:248,:],3,axis=2); S=np.where(S>12,S,0.0); x=np.arange(3264)
    prof=ndi.uniform_filter1d(L[:,8:248,:].sum(axis=1),5,axis=1); pos=prof.argmax(axis=1)
    wid=np.zeros(N); rows=np.zeros(N,int); mass=np.zeros(N)
    for k in range(N):
        m=S[k].sum(axis=1); mass[k]=m.sum()
        ok=m>0.3*np.median(m[m>0]) if (m>0).any() else m>0
        if ok.sum()<10: wid[k]=np.nan; continue
        c=(S[k]@x)/np.maximum(m,1e-9); s2=np.sqrt(np.maximum((S[k]@(x*x))/np.maximum(m,1e-9)-c*c,0)); wid[k]=np.average(s2[ok],weights=m[ok]); rows[k]=ok.sum()
    res[name]=dict(pos=pos,wid=wid,rows=rows,mass=mass,L=L,D=D)
    np.save(f'{out}_{name}_pos.npy',pos)
    print(f'\n== {name}'); print(' burst  position  step   rms width  rows')
    for k in range(N):
        st=pos[k]-pos[k-1] if k>0 and idx[k]==idx[k-1]+1 else float('nan')
        print(f' {int(idx[k]):4d}  {pos[k]:7d}  {st:6.0f}  {wid[k]:7.1f}  {rows[k]:4d}')
    d=np.diff(pos)[np.diff(idx)==1]
    print(f' consecutive steps: monotone decreasing {int((d<0).sum())}/{len(d)}; reversals (step>0): {int((d>0).sum())}; median |step| {np.median(np.abs(d)):.0f}; max |step| {np.abs(d).max():.0f}')
np.savez(f'{out}_summary.npz',indices=idx,**{f'{n}_{k}':v for n,r in res.items() for k,v in r.items() if k in('pos','wid','rows','mass')})
import pickle; pickle.dump({n:dict(L=r['L'].astype(np.float32),D=r['D'].astype(np.float32)) for n,r in res.items()},open(f'{out}_stacks.pkl','wb'))
