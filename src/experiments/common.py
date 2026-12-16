"""Shared input paths and TreeAlign wrappers; never copy external data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.curvealign import LibrarySizeNBEM

ROOT = Path(__file__).resolve().parents[2]
MODEL = dict(K=10, gamma=.5, n_restarts=2, max_iter=150, tol=1e-6, degree=2, verbose=True)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--treealign', type=Path, default=ROOT.parent/'TreeAlign', help='Original TreeAlign checkout (with original data)')
    p.add_argument('--results', type=Path, default=ROOT/'results')
    return p


def example_dir(root):
    # Public TreeAlign uses data/; our original experiment checkout used data/example/.
    names = ('example_expr.csv', 'example_gene_cnv.csv', 'example_cell_clone.csv')
    for d in (root/'data'/'example', root/'data'):
        if all((d/name).is_file() for name in names):
            return d
    raise FileNotFoundError(f'Cannot find TreeAlign example CSVs under {root / "data"}. Clone the original repository first.')


def example_data(root):
    d = example_dir(root)
    expr = pd.read_csv(d/'example_expr.csv', index_col=0)
    cnv = pd.read_csv(d/'example_gene_cnv.csv', index_col=0)
    membership = pd.read_csv(d/'example_cell_clone.csv')
    membership = membership.loc[membership.clone_id.notna() & membership.clone_id.ne('None')].reset_index(drop=True)
    return expr, cnv, membership


def fit_baseline(expr, cnv, membership, infer_s_score=True, repeat=3, **kwargs):
    # Reuse original TreeAlign; infer_s_score=False gives its CloneAlign baseline.
    from treealign import CloneAlignClone
    obj = CloneAlignClone(clone=membership.copy(), expr=expr, cnv=cnv, repeat=repeat,
                         infer_s_score=infer_s_score, infer_b_allele=False, **kwargs)
    obj.assign_cells_to_clones()
    assignments, scores, _ = obj.generate_output()
    a = assignments.set_index('cell_id').clone_id.reindex(expr.columns)
    a = a.where(a.notna() & ~a.astype(str).isin(['nan','None','Unassigned','unassigned','']))
    score = scores.set_index('gene').gene_type_score if scores is not None and {'gene','gene_type_score'}.issubset(scores.columns) else None
    return a, score


def run_treealign(X, CN, infer_s_score=True, repeat=3, dna_cells_per_clone=20, **kw):
    clones = list(CN.index)
    cells = [f'{c}__dna{i}' for c in clones for i in range(dna_cells_per_clone)]
    cnv = pd.DataFrame(np.repeat(CN.T.to_numpy(), dna_cells_per_clone, axis=1), index=CN.columns, columns=cells)
    membership = pd.DataFrame({'cell_id':cells, 'clone_id':np.repeat(clones,dna_cells_per_clone)})
    return fit_baseline(X.T.astype(float),cnv,membership,infer_s_score,repeat,**kw)


def fit(X, CN, library_sizes, folder, seed=42):
    """CN is genes x clones here; the model accepts clones x genes."""
    folder.mkdir(parents=True,exist_ok=True)
    model = LibrarySizeNBEM(**MODEL,seed=seed).fit(X,CN.T,library_sizes=library_sizes,offset_bins=32)
    model.save(folder)
    CN.to_csv(folder/'consensus_cn.csv')
    if library_sizes is not None:
        library_sizes.rename('raw_umi_total').to_csv(folder/'library_sizes.csv')
    return model
