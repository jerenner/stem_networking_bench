import numpy as np
from scipy import ndimage as ndi
L2=np.load('L_h2.npy'); Lb=np.load('L_h1b.npy')
def cen(W,r0,r1,x0,x1):
    w=ndi.uniform_filter1d(W[r0:r1,x0:x1],3,axis=1); w=np.where(w>12,w,0.0); m=w.sum()
    return (w.sum(axis=0)@np.arange(x1-x0))/m+x0 if m>0 else np.nan, m
def junc(L,k,x0,x1):
    # binned rows: top half rows 32..511 = bins 8..127, bottom 512..991 = bins 128..247; compare the last/first 6 bins (24 rows)
    ct,mt=cen(L[k],122,128,x0,x1); cb,mb=cen(L[k],128,134,x0,x1)
    c0t,_=cen(L[k],8,14,x0,x1); c1b,_=cen(L[k],242,248,x0,x1)
    return ct,cb,mt,mb,c0t,c1b
win={0:(3150,3264),1:(3040,3200),2:(2960,3060),3:(2900,3000),4:(2850,2950),5:(2820,2900),6:(2680,2840)}
print("burst | centroid last top rows (480-511) | centroid first bottom rows (512-543) | gap | mass top/bottom | centroid at row 32 / row 991")
for name,L in (('H1b',Lb),('H2',L2)):
    print(name)
    for k in (6,5,4,3,2,1,0):
        ct,cb,mt,mb,c0t,c1b=junc(L,k,*win[k])
        print(f"  b{k}: {ct:8.1f} {cb:8.1f}  gap {abs(ct-cb) if not np.isnan(ct+cb) else float('nan'):6.1f}  mass {mt:6.0f}/{mb:6.0f}  row32 {c0t:7.1f} row991 {c1b:7.1f}")
