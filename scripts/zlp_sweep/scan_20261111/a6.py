import numpy as np, json
S=np.load('S_recv.npy'); en=np.load('en.npy')
R=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H4_receiver.json'))
P=np.array(R['columns'][:192])
use=(en>=64)&(en<=90); Eu=en[use].astype(float)
def opt(block,kind):                                   # block: array of 16 receiver column indices (in the current display order)
    b=np.array(block)
    if kind=='id':  return b
    if kind=='R16': return b[::-1]
    if kind=='F8':  return np.concatenate([b[:8][::-1],b[8:][::-1]])
    if kind=='F4':  return np.concatenate([b[i:i+4][::-1] for i in range(0,16,4)])
    if kind=='F2':  return np.concatenate([b[i:i+2][::-1] for i in range(0,16,2)])
    if kind=='O8':  return np.concatenate([b[8:],b[:8]])
    if kind=='O4':  return np.concatenate([b[i:i+4] for i in (12,8,4,0)])
kinds=['id','R16','F8','F4','F2','O8','O4']
def estar(Pp):
    Sd=S[:,Pp][use]; W=np.clip(Sd,0,None); W=W/np.maximum(W.max(axis=1,keepdims=True),1e-9); wE=np.where(W>0.08,W,0)
    return (wE*Eu[:,None]).sum(axis=0)/np.maximum(wE.sum(axis=0),1e-9), W.max(axis=0)>0.2
# global model from the groups that fit (16..191 minus V block)
Es,lit=estar(P); x=np.arange(192); good=lit&(x>=16)&((x<64)|(x>=96))
A=np.polyfit(Es[good],x[good],1); print(f"global model from the good groups: x = {A[1]:.1f} + {A[0]:.2f}*E*  (slope {A[0]:.2f} col/eV)")
print("per 16-col group: rms residual (display columns) for each option; best marked *\n group   "+"  ".join(f"{k:>5s}" for k in kinds))
best={}
for g in range(0,192,16):
    row=[]
    for kd in kinds:
        Pp=P.copy(); Pp[g:g+16]=opt(P[g:g+16],kd); Es,lit=estar(Pp); m=lit[g:g+16]
        res=(x[g:g+16]-np.polyval(A,Es[g:g+16]))[m]; row.append(np.sqrt(np.mean(res**2)) if m.sum()>=4 else np.nan)
    j=int(np.nanargmin(row)); best[g]=kinds[j]
    print(f" {g:3d}-{g+15:3d}  "+"  ".join(f"{v:5.2f}"+("*" if i==j else " ") for i,v in enumerate(row)))
print('\nbest option per group:',best)
