from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle

from src.figures.common import paths
_,OUT=paths()
W,H=7.08,5.08
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(0,H),aspect='equal');ax.axis('off')
ink='#25282d'; purple='#7951a0'; grey='#dce0e5'; blue='#3974ae'; green='#009a83'; orange='#d56724'
# panel A: graphical model, in local inch coordinates
Y=.34

def txt(x,y,t,**kw):
    ax.text(x,y,t,ha=kw.pop('ha','center'),va=kw.pop('va','center'),color=kw.pop('color',ink),**kw)
def T(x,y,t,**kw): txt(x,y+Y,t,**kw)
def box(x,y,w,h,label):
    ax.add_patch(FancyBboxPatch((x,y+Y),w,h,boxstyle='round,pad=0.014,rounding_size=0.045',fill=False,ec='#646970',lw=.8,zorder=0));T(x+w-.055,y+.065,label,ha='right',va='bottom',fontsize=9)
P={}; R={}
def node(key,x,y,t,r=.158,obs=False,det=False,new=False):
    P[key]=np.array([x,y+Y]);R[key]=r
    col=purple if new else ink
    ax.add_patch(Circle(P[key],r,fc=grey if obs else 'white',ec=col,lw=1.25 if new else .95,zorder=3))
    if det: ax.add_patch(Circle(P[key],r-.032,fill=False,ec=col,lw=.65,zorder=4))
    T(x,y,t,fontsize=11,zorder=5)
def arr(a,b,dash=False):
    p,q=P[a],P[b]; delta=q-p; u=delta/np.linalg.norm(delta)
    ax.add_patch(FancyArrowPatch(p+u*R[a],q-u*(R[b]+.012),arrowstyle='-' if dash else '-|>',mutation_scale=8,lw=.85,color=ink,linestyle='--' if dash else '-',zorder=2))

txt(.14,3.66,'B',fontsize=11,fontweight='bold',ha='left')
# plates: shared response components, genes, clones within genes, RNA cells
box(.18,2.44,2.12,.56,r'$K$');box(.18,.08,2.48,2.02,r'$G$');box(1.12,.97,1.43,.60,r'$C$');box(1.54,.02,2.17,.88,r'$N$')
# fixed hyperparameter and deterministic weights
P['gamma']=np.array([.50,Y+3.13]);R['gamma']=.025
ax.add_patch(Circle(P['gamma'],.025,fc=ink,ec=ink,zorder=3));T(.50,3.25,r'$\gamma$',fontsize=10)
node('v',.50,2.72,r'$v_k$',new=True);node('a',1.17,2.72,r'$\mathbf{a}_k$',new=True);node('sd',1.88,2.72,r'$\mathbf{\sigma}_k$',new=True)
node('h',.50,1.82,r'$h_g$',new=True);node('beta',1.18,1.82,r'$\mathbf{\beta}_g$',new=True);node('mu',2.20,1.82,r'$\mu_g$')
node('C',1.40,1.27,r'$C_{gc}$',obs=True);node('m',2.12,1.27,r'$m_{gc}$',det=True,new=True)
node('phi',.72,.57,r'$\phi_g$');node('X',2.12,.36,r'$X_{ng}$',obs=True)
node('s',2.91,.67,r'$\tilde{s}_n$',obs=True,new=True,r=.15);node('pi',3.37,1.27,r'$\mathbf{\pi}$');node('z',3.37,.36,r'$z_n$')
P['pen']=np.array([.52,Y+1.16]);R['pen']=.04;ax.add_patch(Rectangle(P['pen']-.04,.08,.08,fc=ink,zorder=3));T(.36,1.16,r'$\mathcal{P}_g$',fontsize=10,ha='right')
for a,b in [('gamma','v'),('v','h'),('h','beta'),('a','beta'),('sd','beta'),('beta','m'),('mu','m'),('C','m'),('m','X'),('phi','X'),('s','X'),('pi','z'),('z','X')]: arr(a,b)
arr('beta','pen',True);arr('C','pen',True)
# compact legend below plate diagram
for xx,yy,kind,t in [(.30,.20,'latent','Latent'),(1.45,.20,'observed','Observed / fixed'),(2.88,.20,'det','Deterministic'),(.30,.07,'purple','CurveAlign extension')]:
    ax.add_patch(Circle((xx,yy),.047,fc=grey if kind=='observed' else 'white',ec=purple if kind=='purple' else ink,lw=.9))
    if kind=='det': ax.add_patch(Circle((xx,yy),.030,fill=False,ec=ink,lw=.6))
    txt(xx+.085,yy,t,ha='left',fontsize=6.4)
ax.add_patch(Circle((1.70,.07),.02,fc=ink));txt(1.78,.07,'Fixed hyperparameter',ha='left',fontsize=6.4)
ax.add_patch(Rectangle((3.07,.05),.04,.04,fc=ink));txt(3.15,.07,'Penalty',ha='left',fontsize=6.4)
# panel B: data/outputs schematic
# Workflow top band
shift=3.63
def wt(x,y,t,**kw): txt(x,y+shift,t,**kw)
wt(.14,1.30,'A',ha='left',fontsize=11,fontweight='bold')
# two separate input matrices, with deliberately schematic patterns
rng=np.random.default_rng(17)
def matrix(x,y,vals,palette,dx=.078,dy=.07):
    for i,row in enumerate(vals):
        for j,v in enumerate(row):
            ax.add_patch(Rectangle((x+j*dx,y+shift+(len(vals)-1-i)*dy),dx-.007,dy-.007,fc=palette[int(v)],ec='none'))

wt(1.10,1.29,'Unpaired single-cell data',fontsize=8.4,fontweight='normal')
cn=np.array([[0,0,1,2,2,1],[0,0,1,2,2,1],[1,1,1,0,0,2],[2,2,0,1,1,0]])
matrix(.35,.78,cn,['#cbddec','#759abe','#315b86'],dx=.105,dy=.09)
mat=rng.integers(0,4,size=(4,6));matrix(1.28,.78,mat,['#edf2ed','#c0d9d0','#76af9d','#357d68'],dx=.105,dy=.09)
wt(.65,.65,'scDNA',fontsize=8);wt(.65,.48,r'Consensus $C_{gc}$',fontsize=7.2)
wt(1.58,.65,'scRNA',fontsize=8);wt(1.58,.48,r'Raw $X_{ng}$, offset $\tilde{s}_n$',fontsize=7.2)

def arrow(x1,y,x2): ax.add_patch(FancyArrowPatch((x1,y+shift),(x2,y+shift),arrowstyle='-|>',mutation_scale=10,lw=1.0,color='#646970'))
arrow(2.06,.90,2.44)
ax.add_patch(FancyBboxPatch((2.48,.51+shift),1.52,.68,boxstyle='round,pad=.02,rounding_size=.045',fc='#f3eef7',ec=purple,lw=.8))
wt(3.24,.98,'CurveAlign',fontsize=9.8,fontweight='bold',color=purple);wt(3.24,.77,'Generalized MAP-EM',fontsize=7.6);wt(3.24,.61,'Joint estimation',fontsize=7.2)
arrow(4.05,.90,4.38)
# output schematic assignments and curves
cols=[blue,orange,green]; points=[(.04,.0),(.15,.10),(.20,-.07),(.03,-.15),(.26,.02)]
for j,col in enumerate(cols):
    for u,v in points: ax.add_patch(Circle((4.53+j*.29+u*.70,.96+shift+v*.68),.040,fc=col,ec='white',lw=.25))
wt(4.91,.65,'Clone assignments',fontsize=7.8);wt(4.91,.47,r'$z_n$',fontsize=9.2)
# Schematic response-family output in workflow band.
outax=fig.add_axes([5.72/W,4.18/H,1.12/W,.54/H]); xx=np.linspace(1,6,120); dd=np.log(xx/2)
for b1,b2,col in [(0,0,blue),(.55,0,green),(1,0,orange),(.8,.45,purple)]:outax.plot(xx,np.exp(b1*dd+b2*dd**2),lw=1,color=col)
outax.axis('off');wt(6.25,.47,r'$h_g,\ \beta_g$',fontsize=9);wt(6.25,1.29,'Response families',fontsize=7.8)
ax.plot([.15,6.92],[3.90,3.90],color='#d4d7db',lw=.6)
# C: the central response function and illustrative curves.
txt(3.90,3.66,'C',fontsize=11,fontweight='bold',ha='left');txt(5.50,3.66,'Dosage-response relationships',fontsize=9)
txt(5.52,3.37,r'$m_{gc}=\mu_g\exp(\beta_{g1}d_{gc}+\beta_{g2}d_{gc}^2)$',fontsize=10)
cax=fig.add_axes([4.39/W,.68/H,2.42/W,2.35/H]);
for b1,b2,col,name in [(0,0,blue,'Independent'),(.55,0,green,'Buffered'),(1,0,orange,'Proportional'),(.8,.45,purple,'Nonlinear')]: cax.plot(xx,np.exp(b1*dd+b2*dd**2),lw=1.5,color=col,label=name)
cax.set(xlim=(1,6),ylim=(0,4.5),xlabel='Copy number',ylabel=r'Relative expression ($m_{gc}/\mu_g$)');cax.spines[['top','right']].set_visible(False);cax.legend(frameon=False,loc='upper left',fontsize=7);cax.grid(axis='y',alpha=.15)
txt(5.62,.08,'Illustrative curves',fontsize=7,color='#646970')
fig.savefig(OUT/'figure1.pdf');fig.savefig(OUT/'figure1.png',dpi=300)
