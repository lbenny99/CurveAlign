from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter
from scipy.special import ndtr

from src.figures.common import paths, combine_components
RESULTS, ROOT = paths()
def read(folder, name, index_col=0):
    return pd.read_csv(RESULTS/folder/name,index_col=index_col)

d = read('fourteen_clone','adjusted_gene_table.csv')
f = read('fourteen_clone','response_types.csv')
ci = read('fourteen_clone','ranked_beta2_90_intervals.csv',None).sort_values('beta2').reset_index(drop=True)
cn = read('fourteen_clone','consensus_cn.csv')
s = read('buffered','buffered_comparison.csv')
sf = read('buffered','response_types.csv')
f, d, groups = combine_components(f,d)
# Keep the five narrow major distributions; diffuse minor families remain grey.
main = f.loc[(f.scale1<.3)&(f.scale2<.3)&(f.weight>=.005)].sort_values('beta1').index.tolist()
dominant = f.weight.idxmax()
colors = dict(zip(main,(__import__('itertools').cycle(['#3974ae','#009a83','#d56724','#8654a6','#ae810c']))))
ind, dep = '#3974ae', '#d56724'
minor = '#8d9197'
q = d.loc[d.family.eq(dominant) & d.dependency.notna()].copy()
q['dependent'] = q.dependency > .5

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.4,
    'axes.titlesize':9,'axes.titleweight':'normal','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'xtick.labelsize':7.5,
    'ytick.labelsize':7.5,'xtick.major.size':2.8,'ytick.major.size':2.8,
    'xtick.major.width':.65,'ytick.major.width':.65,'legend.fontsize':7.3,
    'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white','figure.facecolor':'white','axes.axisbelow':True})
fig = plt.figure(figsize=(7.08,8.85))
def at(x,y,w,h): return fig.add_axes([x/7.08,y/8.85,w/7.08,h/8.85])

def panel(ax, letter, title=None):
    ax.set_title(r'$\mathbf{'+letter+'}$', loc='left', pad=7)

def grid(ax,axis='y'):
    ax.grid(axis=axis,color='#d9dce1',lw=.45,alpha=.7)

def ellipse(ax,r,color):
    for k,ls,lw in [(2,(0,(3,2)),.75),(1,'-',1.25)]:
        ax.add_patch(Ellipse((r.beta1,r.beta2),2*k*r.scale1,2*k*r.scale2,
                             facecolor='none',edgecolor=color,linestyle=ls,linewidth=lw,zorder=4))
    ax.scatter(r.beta1,r.beta2,marker='x',c=color,s=30,lw=1.3,zorder=5)

# A: reproduce the MAP-EM zoom with actual coefficient estimates and Gaussian parameters.
a=at(.63,7.25,2.50,1.16)
a.text(-.073,1.10,'A',transform=a.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=9,clip_on=False)
a.axhline(0,c='#777777',lw=.6,ls=':'); a.axvline(1,c='#777777',lw=.6,ls=':')
for t in ['minor']+main:
    p=d.loc[~d.family.isin(main)] if t=='minor' else d.loc[d.family.eq(t)]
    a.scatter(p.beta1,p.beta2,s=3.4,c=minor if t=='minor' else colors[t],alpha=.32 if t=='minor' else .25,lw=0,rasterized=True,zorder=2)
for t in main: ellipse(a,f.loc[t],colors[t])
a.set(xlim=(-.24,3.10),ylim=(-.23,.23),xlabel=r'$\beta_1$',ylabel=r'$\beta_2$')
a.set_yticks([-.2,-.1,0,.1,.2]); grid(a,'both')
visible=d.beta1.between(*a.get_xlim()) & d.beta2.between(*a.get_ylim())
for t in main:
    r=f.loc[t]; w=r.weight
    a.text(r.beta1,1.055,f'{w:.1%}',transform=a.get_xaxis_transform(),ha='center',va='bottom',fontsize=6.2,color=colors[t],clip_on=False)
a.set_ylim(-.23,.30)
visible=d.beta1.between(*a.get_xlim()) & d.beta2.between(*a.get_ylim())
a.text(.98,.05,f'{visible.sum():,} / {len(d):,} genes',transform=a.transAxes,ha='right',fontsize=6.4,color='#454950')

# B: relative expression at fitted family centres over observed CN range.
b=at(3.74,7.25,1.35,1.16);panel(b,'B','Representative family curves')
c=np.linspace(cn.min().min(),cn.max().max(),200); dx=np.log(c/2)
b.plot(c,c/2,color='#444444',ls='--',lw=.95,label='Proportional')
for t in main:
    r=f.loc[t]; b.plot(c,np.exp(r.beta1*dx+r.beta2*dx**2),c=colors[t],lw=1.45)
    xx=np.unique(cn.to_numpy()); dd=np.log(xx/2); b.scatter(xx,np.exp(r.beta1*dd+r.beta2*dd**2),s=9,color=colors[t],lw=0)
b.set(xlabel='Copy number',ylabel='Relative expression',xticks=[1,3,5],ylim=(0,10));grid(b)
b.legend(loc='upper left',handlelength=1.5,fontsize=7)

# C: all 48 conditional intervals; symlog preserves central detail and full uncertainty.
cax=at(5.70,7.25,1.19,1.16);panel(cax,'C','Curvature in four-state genes')
rank=np.arange(1,len(ci)+1); sig=~ci.includes_zero.astype(bool)
for is_dep,col in [(False,ind),(True,dep)]:
    keep=ci.dependency.gt(.5).eq(is_dep)
    cax.vlines(rank[keep],ci.lower90[keep],ci.upper90[keep],color=col,lw=.75,alpha=.65)
    cax.scatter(rank[keep],ci.beta2[keep],c=col,s=np.where(sig[keep],12,7),lw=0,zorder=3)
cax.axhline(0,c='#383838',lw=.75,ls='--');cax.set_yscale('symlog',linthresh=.5,linscale=.7)
cax.set(ylim=(-15,15),xlim=(0,len(ci)+1),xticks=[1,len(ci)//2,len(ci)],xlabel='Gene rank by '+r'$\beta_2$',ylabel=r'$\beta_2$ (90% interval)')
cax.set_yticks([-10,-1,0,1,10],labels=['−10','−1','0','1','10']);grid(cax)
cax.text(1,1.075,f'{sig.sum()}/{len(ci)} exclude 0',transform=cax.transAxes,ha='right',va='bottom',fontsize=6.4,clip_on=False)

# D: original full and zoomed TreeAlign beta space, with matched genes by CN diversity.
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
all_scored=d.loc[d.dependency.notna()].copy()
print('Matched by CN state:',all_scored.n_states.value_counts().to_dict())
subsets=[all_scored,all_scored[all_scored.n_states>=3],all_scored[all_scored.n_states==4]]
xs=[.63,2.67,4.71]; ws=1.60
for j,(data,label) in enumerate(zip(subsets,['All matched genes','≥3 CN states','4 CN states'])):
    for i,(yl,zoom) in enumerate([(5.46,False),(3.91,True)]):
        ax=at(xs[j],yl,ws,1.04)
        p=data.sample(frac=1,random_state=42)
        ax.scatter(p.beta1,p.beta2,c=p.dependency,cmap='coolwarm',vmin=0,vmax=1,s=5.5 if zoom else 6,alpha=.73,lw=0,rasterized=True)
        ax.axhline(0,c='#888888',lw=.6,ls=':')
        ax.scatter([0,1],[0,0],c='#252525',marker='x',s=19,lw=1.1,zorder=5)
        if zoom:
            ax.set(xlim=(-.2,1.6),ylim=(-.2,.2),xticks=[0,.5,1,1.5],yticks=[-.2,0,.2])
        else:
            ax.set(xlim=(-1.1,5.7),ylim=(-3.45,3.55) if j<2 else (-3.45,.85),xticks=[0,2,4],yticks=[-3,0,3] if j<2 else [-3,-2,-1,0])
        ax.set_xlabel(r'$\beta_1$',labelpad=1)
        if j==0: ax.set_ylabel(r'$\beta_2$',labelpad=1)
        ax.tick_params(labelsize=7,pad=1)
        grid(ax,'both')
        if not zoom: ax.text(.5,1.035,label,transform=ax.transAxes,ha='center',va='bottom',fontsize=7.5)
        else: ax.text(.5,1.045,'Zoom',transform=ax.transAxes,ha='center',va='bottom',fontsize=7.3,color='#454950',clip_on=False)
        if j==0 and not zoom: ax.text(-.12,1.12,'D',transform=ax.transAxes,fontweight='bold',fontsize=9)
cbax=at(6.51,4.10,.095,2.18)
cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='coolwarm'),cax=cbax,ticks=[0,.5,1]); cb.ax.tick_params(labelsize=6.7,length=2,pad=1);cb.outline.set_linewidth(.4)
cb.set_label('TreeAlign dependency',fontsize=7,labelpad=2)

# D: isolate the dominant response family and use continuous published TreeAlign scores.
dax=at(.72,2.29,2.57,.99);panel(dax,'E','TreeAlign scores within type3')
# fixed shuffle to avoid systematically overlaying either score group
p=q.sample(frac=1,random_state=42)
sc=dax.scatter(p.beta1,p.beta2,c=p.dependency,cmap='coolwarm',vmin=0,vmax=1,s=7,lw=0,alpha=.73,rasterized=True)
dax.axhline(0,c='#888888',lw=.6,ls=':');r=f.loc[dominant];dax.scatter(r.beta1,r.beta2,marker='x',c='black',s=32,lw=1.15,zorder=6)
dax.set(xlim=(.60,1.00),ylim=(-.18,.18),xlabel=r'$\beta_1$',ylabel=r'$\beta_2$',xticks=[.6,.7,.8,.9,1.0],yticks=[-.15,0,.15]);grid(dax,'both')
# External horizontal colorbar, in a dedicated band above panel E.
cbar_ax=at(1.55,3.42,1.43,.055); cb=fig.colorbar(sc,cax=cbar_ax,orientation='horizontal',ticks=[0,1]);cb.ax.tick_params(labelsize=6.7,length=1,pad=1);cb.outline.set_linewidth(.4)
cbar_ax.set_title('TreeAlign dependency',fontsize=6.9,pad=3)

# E: expression of scored type5 genes; raw data shown with restrained jitter.
e=at(4.03,2.29,2.84,.99);panel(e,'F','Expression within type3')
vals=[q.loc[~q.dependent,'mu'].values,q.loc[q.dependent,'mu'].values]
rng=np.random.default_rng(123)
for j,(v,col) in enumerate(zip(vals,[ind,dep]),1):
    e.scatter(j+rng.uniform(-.18,.18,len(v)),v,s=3,c=col,alpha=.10,lw=0,rasterized=True,zorder=1)
    bp=e.boxplot(v,positions=[j],widths=.46,showfliers=False,patch_artist=True,whis=1.5,
                 boxprops=dict(facecolor=col,alpha=.32,edgecolor=col,linewidth=1),
                 whiskerprops=dict(color=col,linewidth=.9),capprops=dict(color=col,linewidth=.9),medianprops=dict(color='#242424',linewidth=1.25),zorder=3)
e.set_yscale('log'); e.set_yticks([1e-3,1e-2,1e-1,1,10]); e.set(xlim=(.5,2.5),xticks=[1,2],xticklabels=[f'Independent\n(n={len(vals[0]):,})',f'Dependent\n(n={len(vals[1]):,})'],ylabel=r'Baseline expression ($\mu_g$)')
grid(e);e.text(.98,1.08,f'{np.median(vals[1])/np.median(vals[0]):.0f}× median difference',transform=e.transAxes,ha='right',va='bottom',fontsize=7.2,clip_on=False)

# F: empirical CDFs show both population recovery and shrinkage without binning artifacts.
fa=at(.64,.49,2.65,1.19);panel(fa,'G','Buffered simulation: recovery')
def ecdf(v):
    x=np.sort(np.asarray(v));return np.r_[0,x,1.05],np.r_[0,np.arange(1,len(x)+1)/len(x),1]
for col,key,label in [('#17866d','true_beta1','Planted genes'),('#343434','beta1','CurveAlign genes')]:
    x,y=ecdf(s[key]);fa.step(x,y,where='post',color=col,lw=1.4,label=label)
r=sf.loc[sf.weight.idxmax()];x=np.linspace(.02,1.04,350)
fa.plot(x,(ndtr((x[:,None]-sf.beta1.to_numpy())/sf.scale1.to_numpy())*sf.weight.to_numpy()).sum(axis=1)/sf.weight.sum(),color=colors[dominant],ls='--',lw=1.6,label='CurveAlign family')
fa.set(xlim=(.05,1.02),ylim=(0,1.04),xlabel=r'$\beta_1$',ylabel='Cumulative fraction',yticks=[0,.25,.5,.75,1],xticks=[.2,.4,.6,.8,1.0]);grid(fa)
fa.legend(loc='upper left',fontsize=6.5,handlelength=1.4,labelspacing=.35)

# G: computed expression-stratified classification frequencies, scored genes only.
ga=at(4.03,.49,2.84,1.19);panel(ga,'H','Buffered simulation: TreeAlign split')
ss=s.loc[s.dependency.notna()].copy(); labels=['1–9','10–99','100–999','≥1,000'];ss['bin']=pd.cut(ss.counts,[0,9,99,999,np.inf],labels=labels)
t=ss.groupby('bin',observed=False).dependency.agg(n='size',ind=lambda x:(x<=.5).sum()); frac=100*t.ind/t.n
x=np.arange(len(t));ga.bar(x,frac,color=ind,width=.68,edgecolor='none')
for i,(v,n) in enumerate(zip(frac,t.n)):
    ga.text(i,v+2.1,f'{v:.1f}%',ha='center',va='bottom',fontsize=7.4)
    ga.text(i,3,f'n={n:,}',ha='center',va='bottom',fontsize=6.6,color='white')
ga.set(ylim=(0,83),xticks=x,xticklabels=labels,xlabel='Total gene counts',ylabel='Independent genes (%)',yticks=[0,20,40,60,80]);ga.tick_params(axis='x',labelsize=7.0);grid(ga)
ga.text(.98,1.065,f'{(ss.dependency<=.5).sum():,}/{len(ss):,} independent overall',transform=ga.transAxes,ha='right',va='bottom',fontsize=7.1,clip_on=False)

fig.savefig(ROOT/'figure4.pdf',dpi=450)
fig.savefig(ROOT/'figure4.png',dpi=300)
print('Figure size:',fig.get_size_inches());print('Matched dominant genes:',len(q),'Median values:',[np.median(v) for v in vals]);print(t.assign(percent=frac));print('Visible A:',visible.sum());print('Sim family:',r.to_dict())
