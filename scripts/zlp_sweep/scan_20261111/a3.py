import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
S=np.load('S_recv.npy'); en=np.load('en.npy'); ks=np.load('ks.npy')
R=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H4_receiver.json'))
P=np.array(R['columns'][:192]); Sd=S[:,P]
def norm(A): return A/np.maximum(A.max(axis=1,keepdims=True),1e-9)
fig,axs=plt.subplots(1,2,figsize=(17,8))
for ax,A,t in ((axs[0],S,'receiver column order (no map)'),(axs[1],Sd,'H4 display order (current ZLP arrangement)')):
    ax.imshow(np.clip(norm(A),0,1),aspect='auto',interpolation='nearest',cmap='magma',extent=[0,192,en[-1]+.5,en[0]-.5]); ax.set_title(t); ax.set_xlabel('column in the ZLP block (0..191)'); ax.set_ylabel('spectrometer value (eV)')
    for g in range(0,193,16): ax.axvline(g,color='c',lw=.3,alpha=.6)
    ax.plot([ (e-63.0)*7.38*0+0 for e in en],en,alpha=0)
plt.tight_layout(); plt.savefig('zlp_energy_vs_column.png',dpi=75)
x=np.arange(192)
def cent(row):
    i=int(row.argmax()); m=row[i]; sel=np.zeros(192,bool); lo=max(0,i-12); hi=min(192,i+13); sel[lo:hi]=True; w=np.where(sel&(row>0.2*m),row,0); return (w*x).sum()/w.sum(), np.sqrt((w*(x-(w*x).sum()/w.sum())**2).sum()/w.sum())
print("eV   H4 display: centroid, width | receiver: centroid")
for e,r1,r0 in zip(en,Sd,S):
    c1,s1=cent(r1); c0,s0=cent(r0); print(f"{e:3d}  {c1:6.1f} {s1:5.1f} | {c0:6.1f} {s0:5.1f}")
