import numpy as np
from scipy import ndimage as ndi
L=np.load('L_h1.npy')
W=ndi.uniform_filter1d(L[:,8:248,:],3,axis=2); W=np.where(W>12,W,0.0)
x=np.arange(W.shape[2])
print("burst  rows_with_line  mean_centroid  rms_width(cols, per row)  mass_weighted  centroid_roughness(cols/row-bin)")
for k in range(19):
    m=W[k].sum(axis=1); ok=m>0.5*np.median(m[m>0]) if (m>0).any() else m>0
    c=(W[k]@x)/np.maximum(m,1e-9); s=np.sqrt(np.maximum((W[k]@(x*x))/np.maximum(m,1e-9)-c*c,0))
    r=np.abs(np.diff(c[ok])).mean() if ok.sum()>2 else float('nan')
    print(f"{k:4d}  {int(ok.sum()):6d}   {np.average(c[ok],weights=m[ok]):8.1f}  {np.median(s[ok]):6.1f}  {np.average(s[ok],weights=m[ok]):8.1f}   {r:6.2f}")
