import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
Z=np.load('d.npz'); B=[int(b) for b in Z['bursts']]
E={int(k):v for k,v in json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/mac_handoff_20261102/map_exports/zlp_scan_20261111/energy_log.json'))['eV'].items()}
M={k:Z[f'b{k}_mean_raw'].astype(float) for k in B}
ref=np.median(np.stack([M[k] for k in (0,1,3)]),axis=0)
R=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H4_receiver.json'))
cols=np.array(R['columns']); P=cols[:192]                          # display j <- receiver column P[j] (same for the 4 passes)
ks=sorted(E,key=lambda k:E[k]); en=[E[k] for k in ks]
S=np.stack([ (M[k]-ref).reshape(480,4,192).mean(axis=(0,1)) for k in ks])     # (29,192) in receiver order
Sd=S[:,P]                                                                      # display order under H4
np.save('S_recv.npy',S); np.save('en.npy',np.array(en)); np.save('ks.npy',np.array(ks))
fig,axs=plt.subplots(1,2,figsize=(16,7))
for ax,A,t in ((axs[0],S,'receiver column order (no map)'),(axs[1],Sd,'H4 display order (current ZLP arrangement)')):
    A=A/np.maximum(A.sum(axis=1,keepdims=True),1)           # normalise each burst
    ax.imshow(A,aspect='auto',interpolation='nearest',cmap='magma',extent=[0,192,en[-1]+.5,en[0]-.5]); ax.set_title(t); ax.set_xlabel('column in the ZLP block (0..191)'); ax.set_ylabel('spectrometer value (eV)')
    for g in range(0,193,16): ax.axvline(g,color='w',lw=.3,alpha=.5)
plt.tight_layout(); plt.savefig('zlp_energy_vs_column.png',dpi=80)
# centroid per burst in display order
print("eV  centroid(H4 display col)   centroid(receiver col)   width(display, rms)")
for k,e,row,rr in zip(ks,en,Sd,S):
    w=np.clip(row,0,None); x=np.arange(192); c=(w*x).sum()/w.sum(); s=np.sqrt((w*(x-c)**2).sum()/w.sum())
    wr=np.clip(rr,0,None); cr=(wr*x).sum()/wr.sum()
    print(f"{e:3d}  {c:7.1f}   {cr:7.1f}   {s:6.1f}")
