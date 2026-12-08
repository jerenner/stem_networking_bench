import numpy as np
from scipy import ndimage as ndi
Lb=np.load('L_h1b.npy')
def top_exp(x): return 7.5e-6*x
def bot_exp(x): return 0.0154+3.14e-5*x
def piece(k,x0,x1):
    W=ndi.uniform_filter1d(Lb[k][8:248,x0:x1],3,axis=1); W=np.where(W>12,W,0.0); xs=np.arange(x1-x0)+x0
    r=np.arange(240)*4+34; out={}
    for name,(a,b) in (('top',(0,120)),('bottom',(120,240))):
        m=W[a:b].sum(axis=1); ok=m>0.25*max(W.sum(axis=1).max(),1)
        if ok.sum()>=40:
            c=(W[a:b]@xs)/np.maximum(m,1e-9); s=np.polyfit(r[a:b][ok],c[ok],1)[0]; out[name]=(float(s),float(c[ok].mean()),int(ok.sum()))
    return out
links={'L19 (2624-2751)':(2624,2752),'L20 (2752-2879)':(2752,2880),'L21 (2880-3007)':(2880,3008),'L22 (3008-3135)':(3008,3136),'L23 (3136-3263)':(3136,3264)}
print("H1b pieces: measured slope in the half where the piece is; the slope it would have after a row-flip toggle (= -slope, other half); expected slope for each half at that x")
for k in range(7):
    for ln,(x0,x1) in links.items():
        p=piece(k,x0,x1)
        for half,(s,xc,n) in p.items():
            if n<40: continue
            now_exp=top_exp(xc) if half=='top' else bot_exp(xc)
            other='bottom' if half=='top' else 'top'
            tog_exp=bot_exp(xc) if half=='top' else top_exp(xc)
            print(f"b{k} {ln:16s} x~{xc:6.0f} in H1b {half:6s}: slope {s:+.3f} (expected for {half}: {now_exp:+.3f}) | toggled -> {other}: slope {-s:+.3f} (expected for {other}: {tog_exp:+.3f})   -> {'KEEP' if abs(s-now_exp)<abs(-s-tog_exp) else 'TOGGLE'}")
