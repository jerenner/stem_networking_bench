import numpy as np, pickle, itertools
from scipy import ndimage as ndi
st=pickle.load(open('new_stacks.pkl','rb'))['10c-site1-H3-receiver']; L=st['L']
idx=list(np.load('new_summary.npz')['indices'])
bs=[29,30,31,32,33,34,35,36,37,38,39,40,41]; ks=[idx.index(b) for b in bs]
X0=1328; NG=10                                           # groups G0..G9 = 1328..1487 ; candidates: G1..G8 (the link 1344-1471)
base=[L[k][8:128,X0:X0+16*NG] for k in ks]              # top half rows only (the link is top-type)
def build(flips,perm=None):
    out=[]
    for a in base:
        g=[a[:,16*i:16*i+16] for i in range(NG)]
        if perm is not None: g=[g[p] for p in perm]
        g=[x[:,::-1] if f else x for x,f in zip(g,flips)]
        out.append(np.concatenate(g,axis=1))
    return out
xs=np.arange(16*NG)+X0
def evaluate(imgs):
    pos=[];wid=[]
    for a in imgs:
        w=ndi.uniform_filter1d(a,3,axis=1); w=np.where(w>12,w,0.0); m=w.sum(axis=1); ok=m>0.3*np.median(m[m>0]) if (m>0).any() else m>0
        if ok.sum()<20: pos.append(np.nan); wid.append(np.nan); continue
        c=(w@xs)/np.maximum(m,1e-9); s=np.sqrt(np.maximum((w@(xs*xs))/np.maximum(m,1e-9)-c*c,0))
        pos.append(np.average(c[ok],weights=m[ok])); wid.append(np.average(s[ok],weights=m[ok]))
    return np.array(pos),np.array(wid)
def score(imgs):
    pos,wid=evaluate(imgs); v=~np.isnan(pos)
    d=np.diff(pos[v]); back=(d<=0).sum()
    return float(np.nansum(wid)+25*back), pos, wid
res=[]
for flips in itertools.product([0,1],repeat=NG-2):
    f=(0,)+flips+(0,)
    s,pos,wid=score(build(f)); res.append((s,f,pos,wid))
res.sort(key=lambda r:r[0])
ident=[r for r in res if sum(r[1])==0][0]
print("burst list",bs)
print("identity: score %.1f"%ident[0],"pos",np.round(ident[2]).tolist(),"\n          width",np.round(ident[3],1).tolist())
for s,f,pos,wid in res[:5]:
    print("score %.1f flips(G1..G8 starting 1344)=%s"%(s,f[1:9])); print("    pos",np.round(pos).tolist()); print("    width",np.round(wid,1).tolist())
