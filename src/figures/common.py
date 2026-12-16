"""Plot from local results; merge numerically redundant components for display only."""
import argparse
from pathlib import Path
import numpy as np


def paths():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=root/'results')
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args(); out=a.output or a.results/'figures'; out.mkdir(parents=True,exist_ok=True)
    return a.results,out


def combine_components(f, genes, atol=1e-3):
    """Use hard-count/weight-max representative of components with near-identical means and scales.

    Preserve gene coefficient values and fitted parameters; sum weights only in display table.
    """
    f=f.copy(); genes=genes.copy(); params=['beta1','beta2','scale1','scale2']; groups={}
    for t in f.index:
        for k in groups:
            if np.allclose(f.loc[t,params].to_numpy(float),f.loc[k,params].to_numpy(float),rtol=0,atol=atol):
                groups[k].append(t); break
        else: groups[t]=[t]
    keep=[]; labels={}; mapping={}
    for group in groups.values():
        rep=f.loc[group].sort_values(['genes_MAP','weight'],ascending=False).index[0]
        keep.append(rep); labels[rep]='–'.join([group[0],group[-1].replace('type','')]) if len(group)>1 else rep
        f.loc[rep,'weight']=f.loc[group,'weight'].sum()
        f.loc[rep,'genes_MAP']=f.loc[group,'genes_MAP'].sum()
        mapping.update({t:rep for t in group})
    genes['family']=genes.family.map(mapping)
    return f.loc[keep],genes,labels
