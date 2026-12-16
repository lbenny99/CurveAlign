from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize

from src.figures.common import paths, combine_components
RESULTS, ROOT = paths()
def read(folder, name, index_col=0):
    return pd.read_csv(RESULTS/folder/name,index_col=index_col)

A = read('three_clone','all_assignments.csv')
g = read('three_clone','gene_coefficients.csv')
f = read('three_clone','response_types.csv')
scores = read('three_clone','stage3_treealign_gene_scores.csv')
sweep = read('fourteen_clone','threshold_sweep.csv',None)
cn14 = read('fourteen_clone','consensus_cn.csv')
g = g.join(scores[['gene_type_score']],validate='one_to_one')
f, g, groups = combine_components(f,g)
methods = ['TreeAlign','CloneAlign','ours (MAP-EM)']
names = ['TreeAlign','CloneAlign','CurveAlign']
clones = ['A','B','C']
A = A[methods].where(A[methods].isin(clones))
composition = np.array([[A[m].eq(c).sum() for c in clones]+[A[m].isna().sum()] for m in methods])
agreement = np.empty((3,3)); shared = np.empty((3,3),int)
for i,m in enumerate(methods):
    for j,n in enumerate(methods):
        both=A[m].notna() & A[n].notna()
        shared[i,j]=both.sum()
        agreement[i,j]=A.loc[both,m].eq(A.loc[both,n]).mean()

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.4,
    'axes.titlesize':9,'axes.titleweight':'normal','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'xtick.labelsize':7.5,
    'ytick.labelsize':7.5,'xtick.major.size':2.8,'ytick.major.size':2.8,
    'xtick.major.width':.65,'ytick.major.width':.65,'legend.fontsize':7.3,
    'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white','figure.facecolor':'white','axes.axisbelow':True})
fig=plt.figure(figsize=(7.08,4.45))
def at(x,y,w,h): return fig.add_axes([x/7.08,y/4.45,w/7.08,h/4.45])
def panel(ax, letter):
    ax.set_title(r'$\mathbf{'+letter+'}$',loc='left',pad=7)
def grid(ax,axis='y'):
    ax.grid(axis=axis,color='#d9dce1',lw=.45,alpha=.7)

# A: composition, including unassigned cells.
a=at(.76,2.80,1.72,1.25);panel(a,'A')
cc=['#4789bc','#e5ad63','#459d80','#c4c7cb']
y=np.arange(3); left=np.zeros(3)
for k,(name,col) in enumerate(zip(['Clone A','Clone B','Clone C','Unassigned'],cc)):
    a.barh(y,composition[:,k],left=left,height=.48,color=col,lw=0,label=name)
    for i,v in enumerate(composition[:,k]):
        if v>=60:
            a.text(left[i]+v/2,i,str(v),ha='center',va='center',fontsize=6.4,color='#20252b' if k in (1,3) else 'white')
    left+=composition[:,k]
a.set(yticks=y,yticklabels=names,xlim=(0,1000),xticks=[0,500,1000],xlabel='RNA cells',ylim=(2.55,-.55));a.tick_params(axis='y',length=0);a.spines['left'].set_visible(False)
a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.26),columnspacing=1.0,handlelength=1.1)

# B: actual concordance, annotated with denominators.
b=at(3.30,2.74,1.25,1.34);panel(b,'B')
cm=LinearSegmentedColormap.from_list('agreement',['#edf3f8','#3974ae'])
b.imshow(agreement,cmap=cm,vmin=.8,vmax=1,aspect='equal')
for i in range(3):
    for j in range(3):
        col='white' if agreement[i,j]>.945 else '#243444'
        b.text(j,i-.10,f'{agreement[i,j]:.1%}',ha='center',va='center',fontsize=7.2,color=col,fontweight='normal')
        b.text(j,i+.17,f'n={shared[i,j]}',ha='center',va='center',fontsize=6.4,color=col)
b.set(xticks=range(3),xticklabels=names,yticks=range(3),yticklabels=names)
b.tick_params(axis='both',length=0,labelsize=7.2);plt.setp(b.get_xticklabels(), rotation=25, ha='right', rotation_mode='anchor')
for spine in b.spines.values():spine.set_visible(False)
b.set_xticks(np.arange(-.5,3,1),minor=True);b.set_yticks(np.arange(-.5,3,1),minor=True);b.grid(which='minor',color='white',lw=1.4);b.tick_params(which='minor',length=0)

# C: comparison of gene coefficients with the matched original TreeAlign scores.
c=at(5.18,2.78,1.69,1.17);panel(c,'C');c.set_title(r'$\mathbf{C}$',loc='left',pad=15);p=g.sample(frac=1,random_state=42)
c.axhline(0,color='#777777',lw=.6,ls=':');c.axvline(1,color='#777777',lw=.6,ls=':')
sc=c.scatter(p.beta1,p.beta2,c=p.gene_type_score,cmap='coolwarm',vmin=0,vmax=1,s=8,lw=0,alpha=.78,rasterized=True)
c.set(xlabel=r'$\beta_1$',ylabel=r'$\beta_2$',xlim=(-.25,3.45),ylim=(-.13,.19),xticks=[0,1,2,3]);grid(c,'both')
c.scatter([0,1],[0,0],marker='+',s=45,lw=1,c='#333333',zorder=5)
cbar=at(5.76,4.13,1.00,.055);cb=fig.colorbar(sc,cax=cbar,orientation='horizontal',ticks=[0,1]);cb.ax.tick_params(labelsize=6.7,length=1,pad=1);cb.outline.set_linewidth(.4);cbar.set_title('TreeAlign dependency',fontsize=6.5,pad=3)
visible=g.beta1.between(*c.get_xlim()) & g.beta2.between(*c.get_ylim())
c.text(.5,-.36,f'{visible.sum()}/{len(g)} in view',transform=c.transAxes,fontsize=6.4,ha='center',va='top',color='#454950')

# D: original phylogenetic resolution sweep, before consolidation.
d=at(.76,.66,2.12,1.25);panel(d,'D')
for (cl,p),col in zip(sweep.groupby('clones',sort=True),['#777777','#3974ae','#d56724','#009a83']):
    p=p.sort_values('threshold');d.plot(p.threshold*100,p.model_ge3,color=col,marker='o',ms=3,lw=1.4,label=f'{cl} groups')
d.axvline(60,color='#808080',ls=':',lw=.8);d.set(xlabel='Minimum CN consensus (%)',ylabel='Genes with ≥3 CN states',xticks=[50,60,70,80],ylim=(-15,680));grid(d)
d.legend(loc='upper right',fontsize=7,handlelength=1.5,labelspacing=.3)
d.text(.5,-.37,f'Final: {(cn14.nunique(axis=1)>=3).sum()} genes ≥3 states; {(cn14.nunique(axis=1)==4).sum()} with 4',transform=d.transAxes,ha='center',va='top',fontsize=7.0,color='#454950')

# E: actual learned Gaussian distributions, same visual convention as Figure 5.
e=at(3.48,.52,2.30,1.35);panel(e,'E');le=at(5.88,.43,1.10,1.57);le.axis('off')
major=f.loc[f.weight>=.0001].sort_values('beta1').index.tolist();colors=dict(zip(major,(__import__('itertools').cycle(['#3974ae','#009a83','#d56724','#8654a6','#ae810c']))))
e.axhline(0,color='#777777',lw=.6,ls=':');e.axvline(1,color='#777777',lw=.6,ls=':')
for t in major:
    p=g[g.family.eq(t)];e.scatter(p.beta1,p.beta2,s=5,c=colors[t],alpha=.36,lw=0,rasterized=True)
    r=f.loc[t]
    for k,ls,lw in [(2,(0,(3,2)),.75),(1,'-',1.25)]:
        e.add_patch(Ellipse((r.beta1,r.beta2),2*k*r.scale1,2*k*r.scale2,facecolor='none',edgecolor=colors[t],linestyle=ls,linewidth=lw,zorder=4))
    e.scatter(r.beta1,r.beta2,marker='x',c=colors[t],s=30,lw=1.3,zorder=5)
e.set(xlim=(-.25,5.05),ylim=(-.23,.31),xlabel=r'$\beta_1$',ylabel=r'$\beta_2$',xticks=[0,1,2,3,4,5],yticks=[-.2,-.1,0,.1,.2,.3]);grid(e,'both')
handles=[]
for t in major:
    w=f.loc[t,'weight'];name=groups[t]
    handles.append(Line2D([0],[0],color=colors[t],marker='x',lw=1.3,label=f'{name}  ({w:.1%})'))
le.legend(handles=handles,loc='upper left',bbox_to_anchor=(-.03,1.02),title='Mixture weight',title_fontsize=8,handlelength=1.3,labelspacing=.55,borderaxespad=0)
le.text(0,.27,f'{len(g)} genes total\nSolid: 1 SD radius\nDashed: 2 SD radius\nOther: <0.01% weight',va='top',fontsize=7.0,color='#454950',linespacing=1.4)

fig.savefig(ROOT/'figure3.pdf',dpi=400)
fig.savefig(ROOT/'figure3.png',dpi=300)
print('Composition:',composition,'Agreement:',agreement,'Jointly assigned:',shared,sep='\n')
print('Visible in C:',visible.sum(),'Final CN counts:',cn14.nunique(axis=1).value_counts().to_dict())
