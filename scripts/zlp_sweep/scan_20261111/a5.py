import numpy as np, json
Z=np.load('d.npz'); en={4:63,5:64,6:66,7:67,8:68,9:70,10:71,11:72,12:74,13:76,14:78,15:79,16:81,17:83,18:82,19:84,20:85,21:86,22:87,23:88,24:89,25:90,26:91,27:65,28:69,29:73,30:75,31:77,32:80}
M={k:Z[f'b{k}_mean_raw'].astype(float) for k in range(33)}; ref=np.median(np.stack([M[k] for k in (0,1,3)]),axis=0)
R=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H4_receiver.json'))
P=np.array(R['columns'][:192]); Vz=sorted(j for j in R['row_ops']['V'] if j<192)
print('V (row-flip) columns inside the first ZLP pass (display 0..191):',(Vz[0],Vz[-1],len(Vz)) if Vz else None)
# apply the group-0 flip as in the proposed fix
Pn=P.copy(); Pn[:16]=P[:16][::-1]
def disp(m,Pp): return (m-ref).reshape(480,4,192).mean(axis=1)[:,Pp]          # (480 rows, 192 display columns)
# 1) column-level E* with a low threshold: local monotonicity in 4-col pieces
ks=sorted(en,key=lambda k:en[k]); E=np.array([en[k] for k in ks],float)
for name,Pp in (('H4',P),('H4 + group-0 flip',Pn)):
    S=np.stack([disp(M[k],Pp).mean(axis=0) for k in ks if 64<=en[k]<=90]); Eu=E[(E>=64)&(E<=90)]
    W=np.clip(S,0,None); W=W/np.maximum(W.max(axis=1,keepdims=True),1e-9); wE=np.where(W>0.08,W,0)
    Es=(wE*Eu[:,None]).sum(axis=0)/np.maximum(wE.sum(axis=0),1e-9); lit=W.max(axis=0)>0.2
    x=np.arange(192); good=lit
    A=np.polyfit(Es[good],x[good],1); res=x-np.polyval(A,Es)
    bad=[g for g in range(0,192,4) if lit[g:g+4].sum()>=3 and np.polyfit(x[g:g+4][lit[g:g+4]],Es[g:g+4][lit[g:g+4]],1)[0]<=0]
    print(f"\n{name}: slope {A[0]:.2f} col/eV, lit {lit.sum()}/192, rms residual {np.sqrt(np.mean(res[good]**2)):.2f} cols, max |res| {np.abs(res[good]).max():.1f}; 4-col pieces with non-increasing E*: {bad}")
    gm=[round(float(np.median(res[g:g+16][lit[g:g+16]])),1) if lit[g:g+16].sum()>3 else None for g in range(0,192,16)]; print('   median residual per 16-col group:',gm)
# 2) slant of the line along the receiver rows: centroid x(r) in the display columns, per burst, for the V (cols 64..191) and non-V (0..63) parts
print("\nline slant along the 480 receiver rows (display columns per row), by burst: non-V part (display 0-63) | V part (display 64-191)")
for k in ks:
    e=en[k]
    if not 70<=e<=89: continue
    d=disp(M[k],Pn); prof=d.mean(axis=0); c=int(prof.argmax()); lo,hi=max(0,c-10),min(192,c+11)
    w=np.clip(d[:,lo:hi],0,None); xs=np.arange(lo,hi); cen=(w@xs)/np.maximum(w.sum(axis=1),1e-9)
    # average rows in 16 blocks to cut noise
    rb=np.array([cen[i:i+30].mean() for i in range(0,480,30)]); sl=np.polyfit(np.arange(16)*30+15,rb,1)[0]
    tag='V ' if c>=64 else 'nonV'
    print(f"  {e:3d} eV  line at display col {c:3d} ({tag}): slope {sl:+.4f} col/row  (x from {rb[0]:.1f} at row 32 to {rb[-1]:.1f} at row 511)")
