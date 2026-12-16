"""CN-state diversity experiment (Figure 2D)."""
import numpy as np
import pandas as pd
from src.experiments.common import parser
from src.experiments.simulations import CFG, make_simulator, type_proportions, evaluate_dataset, centred_curve_rmse, assignment_metrics, adjusted_rand_index

def run_sparsity(SIM):
    rows = []
    for extra in [0,3,6]:
        for seed in CFG["seeds"]:
            d = SIM.simulate(CFG["n_genes"], CFG["n_cells"], type_proportions(0.5), seed=seed, n_extra_clones=extra, **CFG["gen"])
            _, m = evaluate_dataset(d, methods=("ours",))
            fh = pd.DataFrame(m.gene_curve_at_states(), index=d["CN"].index, columns=d["CN"].columns)
            rmse = centred_curve_rmse(fh, d["true_f"], d["CN"])
            gt = m.gene_types()
            majority = pd.crosstab(gt, d["true_type"]).idxmax(1)
            correct = (gt.map(majority) == d["true_type"])
            ns = d["CN"].nunique(0)
            accuracy = assignment_metrics(m.clone_assignment(), d["true_clone"])["accuracy"]
            type_ari = adjusted_rand_index(gt, d["true_type"])
            for g in d["CN"].columns:
                rows.append(dict(extra_clones=extra, seed=seed, gene=g, n_states=min(int(ns[g]), 4),
                                 rmse=rmse.get(g, np.nan), type_correct=bool(correct[g]),
                                 accuracy=accuracy, type_ari=type_ari))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    args = parser(__doc__).parse_args()
    out = args.results/'benchmarks'; out.mkdir(parents=True,exist_ok=True)
    run_sparsity(make_simulator(args.treealign)).to_csv(out/'sparsity_map.csv',index=False)
