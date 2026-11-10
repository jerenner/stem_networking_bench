import numpy as np, matplotlib, itertools
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
L=np.load('L_h1.npy'); R0,R1=8,248
def transform(block,kind):                   # block: (rows, 64) columns of one 64-col unit
    g=[block[:,16*i:16*i+16] for i in range(4)]
    if kind=='id': return block
    if kind=='R64': return block[:,::-1]                                   # reverse all 64 columns = reverse group order + flip each group
    if kind=='Ro':  return np.concatenate(g[::-1],axis=1)                  # reverse group order only
    if kind=='Fg':  return np.concatenate([x[:,::-1] for x in g],axis=1)   # flip each group only
def energy(img):
    w=ndi.uniform_filter1d(img,3,axis=1); w=np.where(w>12,w,0.0)
    x=np.arange(w.shape[1]); m=w.sum(axis=1)
    c=np.where(m>0,(w@x)/np.maximum(m,1e-9),0); s2=np.where(m>0,(w@(x*x))/np.maximum(m,1e-9)-c*c,0)
    ok=m>0
    spread=(m*s2).sum()/max(m.sum(),1e-9)                         # mass-weighted mean variance (cols^2)
    d=np.abs(np.diff(c[ok])) if ok.sum()>2 else np.zeros(1)
    return spread, d.mean(), float(np.median(d))
def window(k,units,pad=64):
    x0=192+64*min(units)-pad; x1=192+64*(max(units)+1)+pad
    return x0,x1
cases={6:[40],5:[41],3:[43,44],10:[16,17]}     # unit index u: cols 192+64u .. +63  (u=(col-192)//64)
# fix unit indices from columns: 2752->40, 2816->41, 2880->42, 2944->43, 1216->16, 1280->17
cases={6:[40],5:[41],3:[42,43],10:[16,17]}
kinds=['id','R64','Ro','Fg']
for k,units in cases.items():
    x0,x1=window(k,units)
    res=[]
    for combo in itertools.product(kinds,repeat=len(units)):
        img=L[k][R0:R1,x0:x1].copy()
        for u,kind in zip(units,combo):
            a=192+64*u-x0
            img[:,a:a+64]=transform(img[:,a:a+64],kind)
        res.append((energy(img),combo))
    res.sort(key=lambda t:t[0][0])
    base=[r for r in res if all(c=='id' for c in r[1])][0][0]
    print(f"burst {k} units {units} (cols {x0}-{x1}); identity: spread {base[0]:.1f} col^2, mean |dcentroid| {base[1]:.2f}")
    for (sp,mj,md),combo in res[:5]: print(f"    {combo}: spread {sp:6.1f}  roughness {mj:.2f} (median {md:.2f})")
