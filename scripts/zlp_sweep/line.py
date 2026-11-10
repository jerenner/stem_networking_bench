import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
D=np.load('D_h1.npy')                        # (19,256,3264) H1 space; D[k]=F_k-F_{k-1}, D[0]=F_0-F_1
L=np.zeros_like(D)
for k in range(19):
    nxt=-D[k+1] if k<18 else D[k]            # burst k+1 minus... (negative of F_{k+1}-F_k = F_k-F_{k+1})
    L[k]=np.minimum(D[k],nxt) if k>0 else np.minimum(D[0],D[0])
L=np.clip(L,0,None)
np.save('L_h1.npy',L)
cm=ndi.uniform_filter1d(L.sum(axis=1),5,axis=1)     # column profile per burst
fig,axs=plt.subplots(3,7,figsize=(28,13))
for k,ax in enumerate(axs.flat):
    if k>=19: ax.axis('off'); continue
    c=int(np.argmax(cm[k])); x0=max(192 if k<16 else 0,c-110); x0=min(x0,3264-220)
    ax.imshow(L[k][8:248,x0:x0+220],vmin=0,vmax=70,cmap='gray',aspect='auto',interpolation='nearest',extent=[x0,x0+220,992,32])
    for g in range((x0//16)*16,x0+220,16): ax.axvline(g,color='c',lw=.3,alpha=.6)
    ax.axhline(512,color='y',lw=.5); ax.set_title(f'burst {k}',fontsize=10)
plt.tight_layout(); plt.savefig('lines.png',dpi=48)
for k in range(19): print(k,int(np.argmax(cm[k])), round(float(cm[k].max()),0))
