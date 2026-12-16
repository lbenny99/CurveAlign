"""Single buffered population, noise SD 0.6 (Figure 4G,H)."""
import numpy as np
import pandas as pd
from src.experiments.common import parser, fit, run_treealign


def run(root,results):
    import torch, pyro
    torch.set_default_dtype(torch.float64)
    d=results/'fourteen_clone'; out=results/'buffered'
    cn=pd.read_csv(d/'consensus_cn.csv',index_col=0)
    cells=pd.read_csv(d/'rna_cells.csv').cell_id.tolist()
    expr=pd.read_csv(root/'data'/'patient_022'/'SPECTRUM-OV-022_expr.csv',index_col=0)
    X6=expr.loc[~expr.index.duplicated()].loc[cn.index,cells].T
    G,C=cn.shape; N=1000
    baseline=X6.sum(axis=0).to_numpy()+1; baseline=baseline/baseline.sum()
    rng=np.random.default_rng(42)
    z=rng.integers(0,C,size=N); lib=rng.choice(X6.sum(axis=1).to_numpy(),size=N)
    b1=np.clip(rng.normal(.6,.15,G),.1,.95); b2=np.zeros(G)
    d=np.log(cn.to_numpy()/2); r=np.random.default_rng(42)
    eta=np.log(baseline)[None,:]+(b1[:,None]*d+b2[:,None]*d**2).T[z]
    eta+=r.normal(0,.6,size=eta.shape)
    rates=np.exp(eta); rates/=rates.sum(axis=1,keepdims=True)
    X=pd.DataFrame(r.poisson(lib[:,None]*rates),columns=cn.index,index=[f'RNA_{i}' for i in range(N)])
    pyro.clear_param_store(); pyro.set_rng_seed(42)
    _,scores=run_treealign(X,cn.T,repeat=3)
    if scores is None: raise RuntimeError('TreeAlign returned no dependency scores.')
    scores=scores.groupby(level=0).mean().rename('dependency')
    model=fit(X,cn,X.sum(axis=1),out)
    tab=pd.DataFrame({'true_beta1':b1,'true_beta2':b2,'noise':.6,'counts':X.sum(axis=0)},index=cn.index)
    tab=tab.join(scores).join(model.coefficients)
    tab['TA_class']=np.where(tab.dependency.isna(),'Unscored',np.where(tab.dependency>.5,'Dependent','Independent'))
    tab.to_csv(out/'buffered_comparison.csv')


if __name__=='__main__':
    a=parser(__doc__).parse_args(); run(a.treealign,a.results)
