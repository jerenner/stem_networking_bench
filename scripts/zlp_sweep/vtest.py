import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
Lb=np.load('L_h1b.npy')                                   # thin line in H1b space (19,256,3264)
def vflip(L,c0,c1):
    o=L.copy(); o[:,:,c0:c1]=L[:,::-1,c0:c1]; return o
cands={'H1b':Lb,'V toggled 2752-2815 (unit 40)':vflip(Lb,2752,2816),'V toggled 2752-3007 (block 0)':vflip(Lb,2752,3008),'V toggled 2752-3263 (blocks 0+1)':vflip(Lb,2752,3264)}
fig,axs=plt.subplots(len(cands),5,figsize=(20,3.1*len(cands)))
for i,(name,L) in enumerate(cands.items()):
    for j,(k,x0,x1) in enumerate([(6,2688,2832),(5,2816,2912),(4,2832,2928),(3,2896,2992),(2,2944,3040)]):
        ax=axs[i,j]; ax.imshow(L[k][8:248,x0:x1],vmin=0,vmax=80,cmap='gray',aspect='auto',interpolation='nearest',extent=[x0,x1,992,32])
        for g in range(x0,x1+1,16): ax.axvline(g,color='r',lw=.3)
        ax.set_title(f'{name} | burst {k}',fontsize=7,loc='left'); ax.tick_params(labelsize=5)
plt.tight_layout(); plt.savefig('vtest.png',dpi=48)
# continuity metric of burst 6 over ALL rows: centroid of the line mass in 2650-2900 per row; roughness (excluding rows with no mass)
def rough(L,k,x0,x1):
    W=ndi.uniform_filter1d(L[k][8:248,x0:x1],3,axis=1); W=np.where(W>12,W,0.0); xs=np.arange(x1-x0)
    m=W.sum(axis=1); ok=m>50; c=(W@xs)/np.maximum(m,1e-9)+x0
    d=np.abs(np.diff(c[ok])); return ok.sum(), float(np.median(d)), float(d.mean()), float(np.sqrt(np.average((W[ok]@(xs*xs)/m[ok]-(c[ok]-x0)**2),weights=m[ok])))
for name,L in cands.items():
    print(name, 'burst6 (rows with line, median|dc|, mean|dc|, rms width):', np.round(rough(L,6,2660,2900),2))
