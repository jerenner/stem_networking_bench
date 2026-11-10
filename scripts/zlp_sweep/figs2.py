import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
exec(open('figs.py').read().split("# fig1: position vs E")[0])      # loads Lc, L1, Lb, E, helpers
L2=np.load('L_h2.npy'); O='/private/tmp/zlp/rep/'
pc,p2=pos(Lc),pos(L2)
fig,ax=plt.subplots(figsize=(7.2,3.6))
ax.plot(E,pc,'s-',color='#c0392b',label='10c-site1 (current)',ms=4,lw=1); ax.plot(E,p2,'o-',color='#1f77b4',label='H2',ms=4,lw=1)
ax.set_xlabel('spectrometer value (handwritten log)'); ax.set_ylabel('line position, display column'); ax.legend(frameon=False)
ax.annotate('bursts 0-5 shown at\ndisplay 190-700',xy=(500,458),xytext=(380,1500),arrowprops=dict(arrowstyle='->',lw=.6),fontsize=8,color='#c0392b')
plt.tight_layout(); plt.savefig(O+'f_pos_vs_E.png',dpi=170); plt.close()
cm=plt.get_cmap('jet')
def comp(L):
    S=ndi.uniform_filter1d(L,3,axis=2); best=S.argmax(axis=0); amp=S.max(axis=0)
    thr=np.array([25]*16+[4,4,4]); ok=amp>thr[best]; img=np.ones(best.shape+(3,))
    for b in range(19): img[ok&(best==b)]=cm(b/18.)[:3]
    return img
fig,axs=plt.subplots(2,1,figsize=(11,5.4))
for ax,L,t in zip(axs,(Lc,L2),('current map 10c-site1','H2')):
    ax.imshow(comp(L)[8:248],aspect='auto',interpolation='nearest',extent=[0,3264,992,32]); ax.axhline(512,color='k',lw=.4)
    ax.set_title(t,fontsize=9,loc='left'); ax.set_ylabel('row')
    for b in range(19): ax.text(colprof(L)[b].argmax(),20,str(b),color=cm(b/18.),fontsize=7,ha='center',va='bottom',weight='bold')
axs[1].set_xlabel('display column'); plt.tight_layout(); plt.savefig(O+'f_composite.png',dpi=150); plt.close()
regs=[(6,2688,2832),(3,2896,2992),(5,2816,2912),(2,2944,3040)]
fig,axs=plt.subplots(3,4,figsize=(11,8))
for j,(k,x0,x1) in enumerate(regs):
    for i,(L,t) in enumerate(((L1,'H1'),(Lb,'H1b'),(L2,'H2'))):
        ax=axs[i,j]; ax.imshow(L[k][8:248,x0:x1],vmin=0,vmax=80,cmap='gray',aspect='auto',interpolation='nearest',extent=[x0,x1,992,32])
        for g in range(x0,x1+1,16): ax.axvline(g,color='r',lw=.4)
        ax.set_title(f'burst {k}  {t}',fontsize=8,loc='left'); ax.set_xticks(range(x0,x1+1,32)); ax.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(O+'f_regions.png',dpi=140); plt.close()
w1=np.load(O+'w1.npy'); wb=np.load(O+'wb.npy'); w2=np.load(O+'w2.npy'); xx=np.arange(16)
fig,ax=plt.subplots(figsize=(7.2,3.2))
ax.bar(xx-.27,w1,.27,color='#bbbbbb',label='H1'); ax.bar(xx,wb,.27,color='#8fb8de',label='H1b'); ax.bar(xx+.27,w2,.27,color='#1f77b4',label='H2')
ax.set_xlabel('burst'); ax.set_ylabel('rms line width (columns)'); ax.set_xticks(xx); ax.legend(frameon=False); plt.tight_layout(); plt.savefig(O+'f_width.png',dpi=170); plt.close()
print('ok')
