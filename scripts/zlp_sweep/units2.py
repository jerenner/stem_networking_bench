import numpy as np, itertools
from scipy import ndimage as ndi
exec(open('units.py').read().split("cases={6")[0])           # reuse transform/energy/window
def run(k,units,expected,pad=96):
    x0,x1=192+64*min(units)-pad,192+64*(max(units)+1)+pad
    out=[]
    for combo in itertools.product(['id','Fg','Ro','R64'],repeat=len(units)):
        img=L[k][R0:R1,x0:x1].copy()
        for u,kind in zip(units,combo):
            a=192+64*u-x0; img[:,a:a+64]=transform(img[:,a:a+64],kind)
        w=ndi.uniform_filter1d(img,3,axis=1); w=np.where(w>12,w,0.0)
        cx=x0+(w.sum(axis=0)@np.arange(w.shape[1]))/max(w.sum(),1e-9)
        sp,mj,md=energy(img)
        out.append((sp,mj,cx,combo))
    out.sort(key=lambda t:t[0])
    print(f"burst {k}: units {units}, expected centre from E-spacing ~{expected}")
    for sp,mj,cx,combo in out[:6]: print(f"   {combo}  spread {sp:6.1f}  rough {mj:.2f}  centre {cx:7.1f}  (dev from expected {cx-expected:+.0f})")
run(6,[39,40,41],2722)
run(5,[40,41,42],2859)
run(3,[42,43],2946)
run(10,[16,17],1264)
