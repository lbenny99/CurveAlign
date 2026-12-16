"""Patient 022 three-clone benchmark, phylogenetic resolution and fourteen-clone fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import Phylo
from scipy.stats import norm, spearmanr
from src.experiments.common import parser, example_data, example_dir, fit_baseline, fit


def profiles(cnv, members):
    p, a = {}, {}
    for label, group in members.groupby('clone_id'):
        sub = cnv.loc[:,group.cell_id.tolist()]
        mode = sub.mode(axis=1)[0]
        p[label] = mode
        a[label] = sub.eq(mode,axis=0).mean(axis=1)
    return pd.DataFrame(p),pd.DataFrame(a)


def exclude_ribo_mito(cn):
    return cn.loc[~cn.index.str.match(r'^(RP[SL]\d|RP[SL]P|MT-|MRP[SL])')]


def three_clone(root,out):
    import pyro, torch
    torch.set_default_dtype(torch.float64)
    expr,cnv,members = example_data(root)
    members = members.loc[members.cell_id.isin(cnv.columns)]
    p,a = profiles(cnv,members)
    cn = p.loc[(a.min(axis=1)>.6)&(p.nunique(axis=1)>1)]
    cn = cn.loc[cn.index.isin(expr.index[expr.mean(axis=1)>0])]
    cn = exclude_ribo_mito(cn.loc[~cn.index.duplicated()]).astype(float)
    X = expr.loc[cn.index].T
    lib = expr.sum(axis=0)
    assert X.shape[1] == cn.shape[0], "RNA and CN gene counts must match."
    assert X.columns.equals(cn.index), "Gene identifiers must be aligned."
    model = fit(X,cn,lib,out,seed=0)
    pyro.clear_param_store(); pyro.set_rng_seed(42)
    ta,scores = fit_baseline(expr,cnv,members,True)
    pyro.clear_param_store(); pyro.set_rng_seed(42)
    ca,_ = fit_baseline(expr,cnv,members,False)
    assign = pd.DataFrame({'TreeAlign':ta,'CloneAlign':ca,'ours (MAP-EM)':model.clone_assignment()})
    assign = assign.where(assign.isin(cn.columns))
    assign.to_csv(out/'all_assignments.csv')
    if scores is None: raise RuntimeError('TreeAlign did not return gene scores.')
    scores = scores.groupby(level=0).mean().rename('gene_type_score')
    scores.to_csv(out/'stage3_treealign_gene_scores.csv')
    model.coefficients.join(scores.rename('dependency')).to_csv(out/'gene_comparison.csv')


def model_cn(p,a,threshold=.6):
    return p.loc[(a>=threshold).all(axis=1)&(p>0).all(axis=1)&(p.nunique(axis=1)>=2)].astype(float)


def merge_identical(members, cn):
    groups = {}
    for label in cn.columns:
        groups.setdefault(tuple(cn[label].to_numpy()), []).append(label)
    mapping = {label:f'clone_{i:02d}' for i,labels in enumerate(groups.values()) for label in labels}
    result=members.copy(); result['clone_id']=result.clone_id.map(mapping)
    return result


def construct_fourteen(root, out, tree_path=None):
    """Reproduce direct-leaf groups, resolution sweep, and identical-profile consolidation."""
    d = root/'data'/'patient_022'
    generated_tree = out.parent/'sitka'/'SPECTRUM-OV-022_cell_tree.newick'
    tree_path = tree_path or (generated_tree if generated_tree.is_file() else d/'SPECTRUM-OV-022_cell_tree.newick')
    if not tree_path.is_file():
        raise FileNotFoundError('Generate the phylogeny with python -m src.experiments.sitka_tree, or provide --tree.')
    tree = Phylo.read(tree_path,'newick')
    expr = pd.read_csv(d/'SPECTRUM-OV-022_expr.csv',index_col=0)
    cnv = pd.read_csv(d/'SPECTRUM-OV-022_gene_cnv.csv',index_col=0)
    cnv.columns=cnv.columns.astype(str)
    rows=[]
    for i,node in enumerate(tree.get_nonterminals(order='preorder')):
        for leaf in node.clades:
            if leaf.is_terminal(): rows.append((leaf.name.removeprefix('cell_'),f'subclone_{i:03d}'))
    members=pd.DataFrame(rows,columns=['cell_id','clone_id'])
    assert members.cell_id.is_unique and set(members.cell_id)==set(cnv.columns), 'Tree and CN cell IDs must match exactly.'
    genes=cnv.index.intersection(expr.index[expr.mean(axis=1)>0]).unique()
    cnv=cnv.loc[~cnv.index.duplicated()].loc[genes]
    assert np.isfinite(cnv.values).all() and (cnv.values==np.floor(cnv.values)).all()
    # The original sweep used the full expressed-gene universe (before ribosomal filtering).
    p,a=profiles(cnv,members)
    sizes=members.clone_id.value_counts()
    baseline=pd.read_csv(example_dir(root)/'example_cell_clone.csv')
    baseline=baseline.loc[baseline.cell_id.astype(str).isin(cnv.columns)&baseline.clone_id.notna()&baseline.clone_id.ne('None'),['cell_id','clone_id']].copy()
    baseline.cell_id=baseline.cell_id.astype(str)
    bp,ba=profiles(cnv,baseline)
    partitions={'baseline':(baseline,bp,ba)}
    for minimum in (30,20,15):
        labels=sizes[sizes>=minimum].index.sort_values()
        partitions[f'min{minimum}']=(members.loc[members.clone_id.isin(labels)],p[labels],a[labels])
    sweep=[]
    for name,(mem,pp,aa) in partitions.items():
        for threshold in (.5,.55,.6,.65,.7,.75,.8):
            usable=(aa>=threshold).all(axis=1)&(pp>0).all(axis=1)
            states=pp.where((aa>=threshold)&(pp>0)).nunique(axis=1)
            sweep.append(dict(resolution=name,threshold=threshold,clones=pp.shape[1],coverage=len(mem)/len(members),
                model_variable=int((usable&(states>=2)).sum()),model_ge3=int((usable&(states>=3)).sum()),model_ge4=int((usable&(states>=4)).sum())))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(sweep).to_csv(out/'threshold_sweep.csv',index=False)
    mem,pp,aa=partitions['min20']
    mem=merge_identical(mem,model_cn(pp,aa))
    expr=expr.loc[~expr.index.duplicated()]
    while True:
        pp,aa=profiles(cnv,mem)
        cn=exclude_ribo_mito(model_cn(pp,aa))
        cn=cn.loc[cn.index.intersection(expr.index)]
        if cn.empty or cn.shape[1]<2: raise ValueError('Insufficient variable genes or distinguishable clones.')
        if not cn.T.duplicated().any(): break
        mem=merge_identical(mem,cn)
    lib=expr.sum(axis=0)
    X=expr.loc[cn.index].T
    X=X.loc[(lib.reindex(X.index)>0)&(X.sum(axis=1)>0)]
    lib=lib.loc[X.index]
    assert cn.shape==(3961,14) and X.shape==(4134,3961) and len(mem)==862, 'Unexpected fourteen-clone cohort; verify original input versions.'
    cn.to_csv(out/'consensus_cn.csv')
    X.index.to_series().to_csv(out/'rna_cells.csv',index=False,header=['cell_id'])
    return X,cn,lib


def curvature_intervals(model,cn,genes):
    r=model.clone_prob.to_numpy(); s=model.fitted_size_factors.to_numpy(); rows=[]
    for g in genes.index[genes.n_states>=4]:
        b=genes.loc[g]; d=np.log(np.maximum(cn.loc[g].to_numpy(float),.5)/2)
        u=np.column_stack([np.ones(len(d)),d,d*d]); m=b.mu*np.exp(b.beta1*d+b.beta2*d*d)
        mng=s[:,None]*m[None,:]; w=(r*(mng*b.phi/(mng+b.phi))).sum(axis=0)
        I=u.T@(w[:,None]*u); cond=np.linalg.cond(I)
        se=np.sqrt(np.linalg.inv(I)[2,2]) if np.isfinite(cond) and cond<1e12 else np.nan
        half=norm.ppf(.95)*se
        rows.append(dict(gene=g,beta1=b.beta1,beta2=b.beta2,mu=b.mu,phi=b.phi,dependency=b.dependency,
            se_beta2=se,lower90=b.beta2-half,upper90=b.beta2+half,condition_number=cond,
            includes_zero=(b.beta2-half<=0<=b.beta2+half) if np.isfinite(se) else np.nan))
    return pd.DataFrame(rows).set_index('gene').sort_values('beta2')


def fourteen_clone(root,out,tree_path=None,scores_path=None):
    X,cn,lib=construct_fourteen(root,out,tree_path)
    model=fit(X,cn,lib,out)
    scores_path=scores_path or root/'data'/'OV2298'/'treealign_data_availability'/'SPECTRUM-OV-022_gene_type_score_tree_total_cn.csv'
    raw=pd.read_csv(scores_path)
    raw['gene_type_score']=pd.to_numeric(raw.gene_type_score,errors='coerce')
    dep=raw.groupby('gene').gene_type_score.mean().dropna()
    genes=model.coefficients.copy(); genes['family_prob']=model.type_prob.max(axis=1); genes['dependency']=dep.reindex(genes.index)
    genes.to_csv(out/'adjusted_gene_table.csv')
    curvature_intervals(model,cn,genes).to_csv(out/'ranked_beta2_90_intervals.csv')
    rows=[]
    for n,g in genes.groupby('n_states'):
        m=g.dropna(subset=['dependency'])
        rows.append(dict(n_states=n,genes=len(g),fraction_abs_beta2_gt_0_5=(g.beta2.abs()>.5).mean(),dependency_abs_beta2_rho=spearmanr(m.beta2.abs(),m.dependency).statistic))
    pd.DataFrame(rows).to_csv(out/'curvature_summary.csv',index=False)


if __name__=='__main__':
    p=parser(__doc__); p.add_argument('--part',choices=['three','fourteen','all'],default='all')
    p.add_argument('--tree',type=Path); p.add_argument('--scores',type=Path)
    a=p.parse_args()
    if a.part in ('three','all'): three_clone(a.treealign,a.results/'three_clone')
    if a.part in ('fourteen','all'): fourteen_clone(a.treealign,a.results/'fourteen_clone',a.tree,a.scores)
