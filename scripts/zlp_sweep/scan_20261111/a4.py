import numpy as np, json
S=np.load('S_recv.npy'); en=np.load('en.npy'); ks=np.load('ks.npy')
R=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H4_receiver.json'))
P=np.array(R['columns'][:192]); Sd=S[:,P]                       # display order
use=[i for i,e in enumerate(en) if 64<=e<=90]                   # bursts with the line fully inside the block
W=np.clip(Sd[use],0,None); W=W/np.maximum(W.max(axis=1,keepdims=True),1e-9)   # normalise each burst to its peak
E=en[use].astype(float)
# per display column: response-weighted energy, only where some burst responds > 0.35 of its peak
resp=W.max(axis=0); wE=np.where(W>0.15,W,0)
Estar=(wE*E[:,None]).sum(axis=0)/np.maximum(wE.sum(axis=0),1e-9)
x=np.arange(192); ok=resp>0.35
# robust linear model x = a + b*E over the lit columns (b free)
sel=ok.copy()
for _ in range(8):
    A=np.polyfit(Estar[sel],x[sel],1); r=x-np.polyval(A,Estar); s=1.4826*np.median(np.abs(r[sel]-np.median(r[sel]))); sel=ok&(np.abs(r)<3*max(s,2.5))
print(f"model: display column = {A[1]:.1f} + {A[0]:.2f} * E   ({A[0]:.2f} columns/eV)   lit columns {ok.sum()}/192, outliers {ok.sum()-sel.sum()}   rms residual {np.sqrt((r[sel]**2).mean()):.2f} columns")
print("\nper 16-col group: lit columns, median residual (display col - model), local slope dE*/dx sign, outliers")
for g in range(0,192,16):
    sl=slice(g,g+16); m=ok[sl]; res=r[sl][m]
    if m.sum()>=3:
        sgn=np.polyfit(x[sl][m],Estar[sl][m],1)[0]
        print(f"  {g:3d}-{g+15:3d}: lit {m.sum():2d}  median res {np.median(res):+6.1f}  slope dE/dx {sgn:+.3f} eV/col ({'ok' if sgn>0 else 'REVERSED'})  outliers {(np.abs(res)>6).sum()}")
    else: print(f"  {g:3d}-{g+15:3d}: lit {m.sum():2d}  (too few lit columns)")
bad=[(int(i),round(float(r[i]),1)) for i in range(192) if ok[i] and abs(r[i])>6]
print("\ncolumns with |residual| > 6 display columns:",bad)
np.save('Estar_H4.npy',Estar); np.save('ok_H4.npy',ok)
