import numpy as np, json
Z=np.load('d.npz'); en_d={4:63,5:64,6:66,7:67,8:68,9:70,10:71,11:72,12:74,13:76,14:78,15:79,16:81,17:83,18:82,19:84,20:85,21:86,22:87,23:88,24:89,25:90,26:91,27:65,28:69,29:73,30:75,31:77,32:80}
M={k:Z[f'b{k}_mean_raw'].astype(float) for k in range(33)}; ref=np.median(np.stack([M[k] for k in (0,1,3)]),axis=0)
ks=sorted(en_d,key=lambda k:en_d[k]); E=np.array([en_d[k] for k in ks],float); use=(E>=64)&(E<=90); Eu=E[use]
R=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H4_receiver.json'))
P=np.array(R['columns'][:192])
def fl4(b): return np.concatenate([b[i:i+4][::-1] for i in range(0,len(b),4)])
P5=P.copy(); P5[:16]=P[:16][::-1]; P5[64:96]=np.concatenate([fl4(P[64:80]),fl4(P[80:96])])
np.save('P5.npy',P5)
x=np.arange(192)
def stats(S,Pp):
    Sd=S[:,Pp][use]; W=np.clip(Sd,0,None); W=W/np.maximum(W.max(axis=1,keepdims=True),1e-9); wE=np.where(W>0.08,W,0)
    Es=(wE*Eu[:,None]).sum(axis=0)/np.maximum(wE.sum(axis=0),1e-9); lit=W.max(axis=0)>0.2
    A=np.polyfit(Es[lit],x[lit],1); res=x-np.polyval(A,Es); return A[0],np.sqrt(np.mean(res[lit]**2)),np.abs(res[lit]).max(),lit.sum(),res,lit
print("rms residual / max residual of display column vs energy line (columns), by pass and for the 4-pass mean")
for name,sel in (('pass 0',0),('pass 1',1),('pass 2',2),('pass 3',3),('mean of 4',None)):
    if sel is None: S=np.stack([(M[k]-ref).reshape(480,4,192).mean(axis=(0,1)) for k in ks])
    else: S=np.stack([(M[k]-ref).reshape(480,4,192)[:,sel,:].mean(axis=0) for k in ks])
    a=stats(S,P); b=stats(S,P5); print(f"  {name:10s} H4: rms {a[1]:.2f} max {a[2]:5.1f} | H5: rms {b[1]:.2f} max {b[2]:5.1f}   (slope {b[0]:.2f} col/eV, lit {b[3]})")
