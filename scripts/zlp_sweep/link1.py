import numpy as np, pickle, json, itertools
from scipy import ndimage as ndi
Z=np.load('zlp_data_new.npz'); means=Z['means'].astype(float); idx=list(Z['indices'])
R='/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1-H3_receiver.json'
M=json.load(open(R)); cols=np.array(M['columns']); V=np.array(M['row_ops']['V'])
def disp(m):
    f=np.zeros((256,3840)); f[8:128]=m; o=f[:,cols].copy(); o[:,V]=o[::-1,V]
    return np.concatenate([o[:,:768].reshape(256,4,192).mean(axis=1),o[:,768:]],axis=1)
F=np.stack([disp(m) for m in means])                    # (70,256,3264) H3 display, raw counts
np.save('F_h3.npy',F.astype(np.float32))
# --- bad channel hunt in 1328..1487: temporal MAD per column (line excluded by robust stat) and row-wise noise
x0,x1=1312,1504
top=F[:,8:128,x0:x1]                                    # master top rows
colmean=top.mean(axis=1)                                # (70,192)
mad=np.median(np.abs(colmean-np.median(colmean,axis=0)),axis=0)
rown=np.std(np.diff(top[:, :, :],axis=1),axis=1).mean(axis=0)   # row-to-row roughness (noise) averaged over bursts
for g in range(x0,x1,16):
    sl=slice(g-x0,g-x0+16)
    print(f"group {g}-{g+15}: temporal MAD of column means {mad[sl].mean():6.2f}   row-noise {rown[sl].mean():6.2f}   level {np.median(colmean[:,sl]):8.1f}")
