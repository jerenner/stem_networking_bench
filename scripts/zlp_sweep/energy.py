import numpy as np
E={2:73,3:75,4:77,5:79,6:81,7:83,8:85,9:87,10:89,11:91,12:93,13:95,14:96,15:111,16:125,17:130,18:148,20:231,21:232,22:235,23:237,24:239,
25:241,26:243,27:245,28:247,29:249,30:252,31:255,32:257,33:259,34:261,35:262,36:264,37:266,38:268,39:270,40:271,41:275,42:336,43:355,44:358,
45:437,46:438,47:439,48:440,49:441,50:443,51:444,52:446,53:448,54:451,55:453,56:456,57:457,58:459,59:461,
91:463,92:466,93:468,94:470,95:473,96:475,97:477,98:479,99:482,100:497,101:500,102:513}
z=np.load('new4_summary.npz'); idx=[int(i) for i in z['indices']]
def table(name):
    pos=z[name+'_pos']; ks=[i for i,b in enumerate(idx) if b in E]
    x=np.array([E[idx[i]] for i in ks],float); y=np.array([pos[i] for i in ks],float)
    w=np.ones(len(x),bool)
    for _ in range(8):                                   # robust line fit with outlier rejection
        A=np.polyfit(x[w],y[w],1); r=y-np.polyval(A,x); s=1.4826*np.median(np.abs(r[w]-np.median(r[w])))+1e-9; w=np.abs(r)<3*max(s,6)
    return ks,x,y,A,r,w
for name in ('10c-site1-H3-receiver','10c-site1-H4-receiver'):
    ks,x,y,A,r,w=table(name)
    print(f"\n{name}: robust fit position = {A[1]:.0f} + {A[0]:.3f} * E  ->  {A[0]:.2f} columns/eV = {1/A[0]:.3f} eV/column; inliers {w.sum()}/{len(w)}; rms residual of inliers {np.sqrt((r[w]**2).mean()):.1f} cols")
ks,x,y,A,r,w=table('10c-site1-H4-receiver')
print("\nH4: burst  E    pos   fit  residual (cols)   (flag |res|>25)")
for k,xx,yy,rr in zip(ks,x,y,r):
    print(f"  {idx[k]:4d} {xx:4.0f} {yy:6.0f} {np.polyval(A,xx):6.0f} {rr:7.0f} {'  <--' if abs(rr)>25 else ''}")
