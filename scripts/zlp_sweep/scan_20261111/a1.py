import numpy as np, json
Z=np.load('d.npz'); B=[int(b) for b in Z['bursts']]
E={int(k):v for k,v in json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/mac_handoff_20261102/map_exports/zlp_scan_20261111/energy_log.json'))['eV'].items()}
M={k:Z[f'b{k}_mean_raw'].astype(float) for k in B}
ref=np.median(np.stack([M[k] for k in (0,1,3)]),axis=0)           # candidate no-beam baseline
print("burst  eV   max column-profile of (mean - baseline[0,1,3])  (counts/pixel, mean over rows, over the 4 passes)   peak receiver column in pass")
for k in B:
    d=M[k]-ref; prof=d.reshape(480,4,192).mean(axis=(0,1))             # mean over rows and the 4 passes: receiver column in pass (0..191, undisplayed order)
    print(f"{k:4d} {E.get(k,'-'):>4}  {prof.max():8.2f}   {int(prof.argmax()):4d}   min {prof.min():6.2f}")
