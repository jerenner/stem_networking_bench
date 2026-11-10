import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
d=np.load('disp_exc.npy'); src=np.load('h1_src.npy'); h=d[:,:,src].astype(np.float64)
# F_k - F_{k-1}: static residual cancels; line shows + at X_k and - at X_{k-1}
D=np.zeros((19,)+h.shape[1:])
D[0]=h[0]-h[1]
for k in range(1,19): D[k]=h[k]-h[k-1]
np.save('D_h1.npy',D)
x0,x1=2650,3264
fig,axs=plt.subplots(2,4,figsize=(26,10))
for k,ax in enumerate(axs.flat):
    ax.imshow(D[k][8:248,x0:x1],vmin=-60,vmax=60,cmap='RdBu_r',aspect='auto',interpolation='nearest',extent=[x0,x1,992,32])
    for g in (2752,3008): ax.axvline(g,color='g',lw=.8)
    ax.axhline(512,color='k',lw=.5); ax.set_title(f'F{k} - F{k-1 if k else 1}' + ('  (burst 0: F0-F1)' if k==0 else ''),fontsize=10)
plt.tight_layout(); plt.savefig('diff_right.png',dpi=50)
