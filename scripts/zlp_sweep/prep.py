import json, numpy as np
Z=np.load('/private/tmp/zlp_data.npz')
means=Z['means'].astype(np.float64)            # (20,120,3840): rows 32..511 binned 4
M=json.load(open('/Users/azrielgoldschmidt/LBNL/Work/detectorsENG/DOEELS_DAQ/DAQ_Software/Josh_GUI/stem_networking_bench/site/maps/sensor_column_map_10c-site1_receiver.json'))
cols=np.array(M['columns']); V=np.array(M['row_ops']['V'])
def to_binned256(m):                           # (120,3840) -> (256,3840) binned frame, rows 8..127 filled
    f=np.zeros((256,3840)); f[8:128]=m; return f
def apply_map(f256):
    out=f256[:,cols].copy()
    out[:,V]=out[::-1,V]                       # flip all rows of those output columns (binned equivalently)
    return out
def display(out):                              # GUI frame: ZLP = mean of 4 passes, CORE as is -> 256 x 3264
    zlp=out[:,:768].reshape(256,4,192).mean(axis=1)
    return np.concatenate([zlp,out[:,768:]],axis=1)
bg=np.median(means[:19],axis=0)               # per-pixel background in receiver frame (line moves)
exc_rcv=means-bg
disp=np.stack([display(apply_map(to_binned256(e))) for e in exc_rcv])   # (20,256,3264)
np.save('/private/tmp/zlp/disp_exc.npy',disp)
print(disp.shape, [round(float(disp[k].max()),1) for k in range(20)])
