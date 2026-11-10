import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
O='/private/tmp/zlp/rep/'
E=np.array([520,500,482,474,466,462,444,400,350,300,250,200,150,137,120,109,105,91,82])
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
# --- difference stacks
exc=np.load('disp_exc.npy').astype(float)[:19]                  # current 10c-site1 display
src1=np.load('h1_src.npy'); srcb=np.load('h1b_src.npy')
def diffs(a):
    d=np.zeros_like(a); d[0]=a[0]-a[1]
    for k in range(1,19): d[k]=a[k]-a[k-1]
    return d
def thin(D):
    L=np.zeros_like(D)
    for k in range(19):
        nxt=-D[k+1] if k<18 else D[k]
        L[k]=np.clip(np.minimum(D[k],nxt),0,None)
    return L
Dc=diffs(exc); Lc=thin(Dc)
inv1=np.empty(3264,int); inv1[src1]=np.arange(3264)
L1=Lc[:,:,src1]; Lb=Lc[:,:,srcb]
def colprof(L): return ndi.uniform_filter1d(L[:,8:248,:].sum(axis=1),5,axis=1)
def pos(L): return colprof(L).argmax(axis=1)
pc,p1,pb=pos(Lc),pos(L1),pos(Lb)
# fig1: position vs E
fig,ax=plt.subplots(figsize=(7.2,3.6))
ax.plot(E,pc,'s-',color='#c0392b',label='10c-site1 (current)',ms=4,lw=1)
ax.plot(E,pb,'o-',color='#1f77b4',label='H1b',ms=4,lw=1)
ax.set_xlabel('spectrometer value (handwritten log)'); ax.set_ylabel('line position, display column'); ax.legend(frameon=False)
ax.annotate('bursts 0-5 shown at\ndisplay 190-700',xy=(500,458),xytext=(380,1500),arrowprops=dict(arrowstyle='->',lw=.6),fontsize=8,color='#c0392b')
plt.tight_layout(); plt.savefig(O+'f_pos_vs_E.png',dpi=170); plt.close()
# fig2: composite thin-line trajectories, current vs H1b
cm=plt.get_cmap('jet')
def comp(L):
    S=ndi.uniform_filter1d(L,3,axis=2); best=S.argmax(axis=0); amp=S.max(axis=0)
    thr=np.array([25]*16+[4,4,4]); ok=amp>thr[best]
    img=np.ones(best.shape+(3,))
    for b in range(19): img[ok&(best==b)]=cm(b/18.)[:3]
    return img
fig,axs=plt.subplots(2,1,figsize=(11,5.4))
for ax,L,t in zip(axs,(Lc,Lb),('current map 10c-site1','H1b')):
    ax.imshow(comp(L)[8:248],aspect='auto',interpolation='nearest',extent=[0,3264,992,32]); ax.axhline(512,color='k',lw=.4)
    ax.set_title(t,fontsize=9,loc='left'); ax.set_ylabel('row')
    for b in range(19):
        pk=colprof(L)[b].argmax(); ax.text(pk,20,str(b),color=cm(b/18.),fontsize=7,ha='center',va='bottom',weight='bold')
axs[1].set_xlabel('display column')
plt.tight_layout(); plt.savefig(O+'f_composite.png',dpi=150); plt.close()
# fig3: pixel level step
Z=np.load('/private/tmp/zlp_data.npz'); m=Z['means'].astype(float)
fig,ax=plt.subplots(figsize=(7.2,3.4))
for k,c in zip(range(9,16),plt.get_cmap('viridis')(np.linspace(0,.9,7))):
    sel=((m[k]-m[k-1])>60)&((m[k]-m[k+1])>60)
    lv=np.array([m[b][sel].mean() for b in range(19)]); lv-=np.median(lv[:k]) if k>0 else 0
    ax.plot(range(19),lv,'-o',ms=3,lw=1,color=c,label=f'lit by burst {k}')
ax.axhline(0,color='k',lw=.4); ax.set_ylim(-40,140); ax.set_xlabel('burst'); ax.set_ylabel('raw level of those pixels (counts, relative to before)')
ax.legend(frameon=False,fontsize=7,ncol=2); plt.tight_layout(); plt.savefig(O+'f_step.png',dpi=170); plt.close()
# fig4: width bars
def widths(L):
    W=ndi.uniform_filter1d(L[:,8:248,:],3,axis=2); W=np.where(W>12,W,0.0); x=np.arange(W.shape[2]); o=[]
    for k in range(16):
        mm=W[k].sum(axis=1); ok=mm>0.5*np.median(mm[mm>0]); c=(W[k]@x)/np.maximum(mm,1e-9)
        s=np.sqrt(np.maximum((W[k]@(x*x))/np.maximum(mm,1e-9)-c*c,0)); o.append(np.average(s[ok],weights=mm[ok]))
    return np.array(o)
w1=widths(L1); wb=widths(Lb)
fig,ax=plt.subplots(figsize=(7.2,3.2)); xx=np.arange(16)
ax.bar(xx-.2,w1,.4,color='#999999',label='H1'); ax.bar(xx+.2,wb,.4,color='#1f77b4',label='H1b')
ax.set_xlabel('burst'); ax.set_ylabel('rms line width (columns)'); ax.set_xticks(xx); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(O+'f_width.png',dpi=170); plt.close()
np.save('rep/w1.npy',w1); np.save('rep/wb.npy',wb)
# fig5: broken regions before/after
regs=[(3,2896,2992),(5,2816,2912),(10,1232,1328),(6,2720,2832)]
fig,axs=plt.subplots(2,4,figsize=(11,5.6))
for j,(k,x0,x1) in enumerate(regs):
    for i,(L,t) in enumerate(((L1,'H1'),(Lb,'H1b'))):
        ax=axs[i,j]; ax.imshow(L[k][8:248,x0:x1],vmin=0,vmax=80,cmap='gray',aspect='auto',interpolation='nearest',extent=[x0,x1,992,32])
        for g in range(x0,x1+1,16): ax.axvline(g,color='r',lw=.4)
        ax.set_title(f'burst {k}  {t}',fontsize=8,loc='left'); ax.set_xticks(range(x0,x1+1,32)); ax.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(O+'f_regions.png',dpi=150); plt.close()
# fig6: raw thin-line gallery of three clean bursts (reference)
print('positions current',pc.tolist()); print('positions H1b',pb.tolist()); print('widths H1',np.round(w1,1).tolist()); print('widths H1b',np.round(wb,1).tolist())
