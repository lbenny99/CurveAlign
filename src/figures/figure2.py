"""Plot the complete binary/quinary grids, planted curves, sparsity and ablations."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from src.figures.common import paths
from src.experiments.simulations import RESPONSE_TYPES

results,out=paths(); folder=results/'benchmarks'
plt.rcParams.update({'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.6,'xtick.labelsize':6.5,'ytick.labelsize':6.5})
fig=plt.figure(figsize=(7.08,8.85)); gs=fig.add_gridspec(6,6,left=.09,right=.98,bottom=.075,top=.91,hspace=.95,wspace=1.1,height_ratios=[1,1,1,1,1.25,1.25])
methods=['ours','TreeAlign','CloneAlign']; colors=['#2a78d6','#eb6834','#1baf7a']; grid=np.round(np.arange(11)/10,2)
metrics=[('accuracy','Clone accuracy'),('accuracy_assigned','Accuracy among assigned'),('assign_rate','Assignment coverage'),('curve_rmse','Curve RMSE'),('n_types','Occupied components'),('type_ari','Gene-family ARI')]
for stage,key,file,label in [(1,'p_dependent','stage1_binary','Binary responses'),(2,'p_nonbinary','stage2_nonbinary','Increasing non-binary responses')]:
    df=pd.read_csv(folder/(file+'.csv')); df[key]=df[key].round(2)
    expected={(p,seed,m) for p in grid for seed in (1,2,3) for m in methods}
    if set(zip(df[key],df.seed,df.method))!=expected or len(df)!=99:
        raise ValueError(f'{file}.csv must contain the full 11-fraction, three-seed, three-method grid. Earlier coarse sweeps are not the manuscript data.')
    axs=[]
    for i,(metric,title) in enumerate(metrics):
        ax=fig.add_subplot(gs[2*(stage-1)+i//3,2*(i%3):2*(i%3)+2]); axs.append(ax)
        for j,p in enumerate(grid):
            for k,m in enumerate(methods):
                if metric=='n_types' and m!='ours':continue
                y=df.loc[(df[key]==p)&(df.method==m),metric].dropna().to_numpy()
                if not len(y):continue
                pos=j if metric=='n_types' else j+(-.22,0,.22)[k]
                ax.boxplot([y],positions=[pos],widths=.27 if metric=='n_types' else .17,manage_ticks=False,patch_artist=True,showfliers=False,boxprops=dict(facecolor=colors[k],alpha=.45,edgecolor=colors[k],lw=.65),medianprops=dict(color=colors[k],lw=.8),whiskerprops=dict(color=colors[k],lw=.65),capprops=dict(color=colors[k],lw=.65))
        if metric=='n_types':ax.step(range(11),([1]+[2]*9+[1] if stage==1 else [2]+[5]*9+[3]),where='mid',ls='--',color='.3',lw=.8)
        if metric in ('accuracy','accuracy_assigned','assign_rate'):ax.set_ylim(-.04,1.04)
        ax.set(xlim=(-.6,10.6),xticks=range(0,11,2),xticklabels=range(0,101,20),title=title); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        if i>=3:ax.set_xlabel('CN-dependent genes (%)' if stage==1 else 'Non-binary genes (%)')
    pos=axs[0].get_position(); fig.text(pos.x0,pos.y1+.038,f'{chr(64+stage)}  {label}',weight='bold',fontsize=9)
fig.legend(handles=[Patch(fc=c,alpha=.5,label=m) for c,m in zip(colors,['CurveAlign','TreeAlign','CloneAlign'])]+[Line2D([0],[0],color='.3',ls='--',label='Planted count')],loc='upper center',bbox_to_anchor=(.57,.994),ncol=4,frameon=False,fontsize=7)
ax=fig.add_subplot(gs[4,:2]); cn=np.linspace(1,7,200)
for label,fn in RESPONSE_TYPES.items():ax.plot(cn,fn(cn,2),label=label.capitalize(),lw=1)
ax.set(xlabel='Copy number',ylabel='Log-fold expression'); ax.legend(fontsize=5.6,frameon=False,loc='upper left'); ax.set_title('C  Planted responses',loc='left',weight='bold')
sparse=pd.read_csv(folder/'sparsity_map.csv')
for i,(col,title) in enumerate([('rmse','Curve RMSE'),('type_correct','Correct type fraction')]):
    ax=fig.add_subplot(gs[4,2+2*i:4+2*i]);
    for c,(extra,g) in zip(colors,sparse.groupby('extra_clones')):
        y=g.groupby('n_states')[col].mean(); ax.plot(y.index,y.values,'o-',ms=3,lw=1,color=c,label=f'{extra+3} clones')
    ax.set(xlabel='Distinct CN states',xticks=[2,3,4],xticklabels=['2','3','4+'],title=('D  ' if i==0 else '')+title); ax.grid(axis='y',alpha=.2)
    if i==0:ax.legend(frameon=False,fontsize=6)
abl=pd.read_csv(folder/'ablation.csv'); names=['DP, log-CN basis (minimal NB-EM)','finite GMM, K=5','DP, raw CN basis','DP, no monotonicity','DP, fixed dispersion']; labels=['Full model','Finite GMM (K=5)','Raw CN basis','No monotonicity','Fixed dispersion']
# horizontal bars in the same order as the submitted figure
for i,(metric,label) in enumerate([('type_ari','Gene-family ARI'),('curve_rmse','Curve RMSE')]):
    ax=fig.add_subplot(gs[5,1+2*i:3+2*i]); stat=abl.groupby('variant')[metric].agg(['mean','std']).reindex(names); y=np.arange(len(names)); ax.barh(y,stat['mean'],xerr=stat['std'],color='#5e92be',capsize=2,height=.6); ax.set(yticks=y,yticklabels=labels if i==0 else ['']*5,xlabel=label); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
    if i==0:ax.set_title('E  Model ablations',loc='left',weight='bold')
fig.savefig(out/'figure2.pdf',dpi=300);fig.savefig(out/'figure2.png',dpi=300)
