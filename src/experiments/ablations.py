"""Model-component ablations (Figure 2E)."""
import pandas as pd
from src.experiments.common import parser
from src.experiments.simulations import CFG, make_simulator, type_proportions, evaluate_dataset

VARIANTS = {
    "DP, log-CN basis (minimal NB-EM)": {},
    "finite GMM, K=5": dict(dp=False, K=5),
    "DP, raw CN basis": dict(basis="cn"),
    "DP, no monotonicity": dict(monotone=False),
    "DP, fixed dispersion": dict(learn_dispersion=False),
}

def run_ablation(SIM):
    rows = []
    for seed in CFG["seeds"]:
        d = SIM.simulate(CFG["n_genes"], CFG["n_cells"], type_proportions(0.5), seed=seed, **CFG["gen"])
        for name, kw in VARIANTS.items():
            r, _ = evaluate_dataset(d, methods=("ours",), model_kw=kw)
            r["variant"], r["seed"] = name, seed
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    args = parser(__doc__).parse_args()
    out = args.results/'benchmarks'; out.mkdir(parents=True,exist_ok=True)
    run_ablation(make_simulator(args.treealign)).to_csv(out/'ablation.csv',index=False)
