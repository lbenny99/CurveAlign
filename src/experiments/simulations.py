"""TreeAlign-calibrated simulations and benchmark metrics from the original MAP-EM experiments."""
import contextlib, io, time
import numpy as np
import pandas as pd
from src.curvealign import LibrarySizeNBEM
from src.experiments.common import MODEL, example_data, run_treealign, parser

CFG = dict(seeds=[1,2,3], ta_repeat=3, n_genes=500, n_cells=1000,
           gen=dict(noise_per_cell=200, psi_scale=.5), model_kw=MODEL, c0=2.)

def _cn(cn):
    return np.maximum(np.asarray(cn, float), 0.5)

RESPONSE_TYPES = {
    "proportional": lambda cn, c0: np.log(_cn(cn) / c0),                          # TreeAlign "dependent"
    "flat":         lambda cn, c0: np.zeros_like(_cn(cn)),                         # TreeAlign "independent"
    "buffered":     lambda cn, c0: 0.5 * np.log(_cn(cn) / c0),                     # partial dosage compensation
    "saturating":   lambda cn, c0: np.log((_cn(cn) / (_cn(cn) + c0)) / 0.5),       # Michaelis-Menten, half-max at c0
    "threshold":    lambda cn, c0: np.log1p(0.5 * np.maximum(_cn(cn) - c0, 0) ** 2),  # nonlinear: only gains matter
}
BINARY_TYPES = ["proportional", "flat"]
NONBINARY_TYPES = ["buffered", "saturating", "threshold"]

def type_proportions(p_nonbinary, p_dependent=0.5):
    """Split genes: (1-p) binary genes (proportional:flat = p_dependent:1-p_dependent),
    p non-binary genes split equally between buffered, saturating and threshold."""
    props = {"proportional": (1 - p_nonbinary) * p_dependent, "flat": (1 - p_nonbinary) * (1 - p_dependent)}
    for t in NONBINARY_TYPES:
        props[t] = p_nonbinary / len(NONBINARY_TYPES)
    return props

# ----------------------------------------------------------------------------- calibration
def calibrate_from_treealign(expr, cnv, clone, min_per_copy=1e-3, max_factor_sd=1.0):
    """Fit TreeAlign (repeat=1, raw integer CN) to real data, exactly as treealign.CloneAlignSimulation
    does, and return the MAP quantities its generator re-uses."""
    import torch
    from treealign import CloneAlignClone
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = CloneAlignClone(clone=clone.copy(), expr=expr, cnv=cnv, repeat=1, record_input_output=True,
                              normalize_cnv=False, infer_b_allele=False)
        obj.assign_cells_to_clones()
    clone_cn = obj.params_dict["input"]["cnv"].copy()            # genes x clones (raw integer CN)
    expr_in = obj.params_dict["input"]["expr"]
    assert (clone_cn.index == expr_in.index).all()
    me = obj.map_estimates
    softplus = torch.nn.Softplus()
    per_copy = softplus(me["expose_per_copy_expr"]).detach().numpy()
    w = me["expose_w"].detach().numpy()
    psi = me["expose_psi"].detach().numpy()
    # Drop genes whose MAP fit is degenerate (vanishing expression or an exploding cell-factor term):
    # left in, a handful of them dominate every simulated cell's multinomial and erase the clone signal.
    keep = (per_copy > min_per_copy) & ((psi @ w.T).std(0) < max_factor_sd)
    return {
        "clone_cn": clone_cn[keep],
        "per_copy_expr": per_copy[keep],
        "w": w[keep],
        "psi": psi,
        "n_dropped": int((~keep).sum()),
        "log": buf.getvalue(),
    }

# ----------------------------------------------------------------------------- generator
class DosageSimulator:
    """TreeAlign's simulation recipe (treealign.CloneAlignSimulation.simulate_individual_data), with the
    binary gene_type_score gate replaced by an arbitrary per-gene dosage curve:

        expected_ng = per_copy_expr_g * c0 * exp(f_g(CN_g,z_n)) * exp(psi_scale * psi_n . w_g)
        x_n ~ Multinomial(total_count, expected_n / sum)  +  Multinomial(noise_per_cell, Dirichlet(1))

    For f = proportional this is exactly TreeAlign's dependent gene (per_copy_expr * CN); for f = flat it is
    TreeAlign's independent gene up to the constant factor c0.
    """

    def __init__(self, calib, c0=2.0):
        self.clone_cn = calib["clone_cn"]
        self.per_copy = calib["per_copy_expr"]
        self.w = calib["w"]
        self.psi = calib["psi"]
        self.c0 = c0

    @staticmethod
    def add_synthetic_clones(clone_cn, n_extra, rng, block=40, n_blocks=6, max_cn=8):
        """Sparsity-map helper: derive extra clones from real ones by shifting contiguous gene blocks by +-1/+2."""
        cn = clone_cn.copy()
        parents = list(clone_cn.columns)
        for j in range(n_extra):
            child = cn[rng.choice(parents)].values.copy()
            for _ in range(n_blocks):
                s = rng.integers(0, len(child) - block)
                child[s:s + block] = np.clip(child[s:s + block] + rng.choice([-1, 1, 2]), 1, max_cn)
            cn[f"S{j + 1}"] = child
        return cn

    def simulate(self, n_genes=500, n_cells=1000, props=None, seed=0, total_count=10000,
                 noise_per_cell=2000, psi_scale=1.0, n_extra_clones=0):
        rng = np.random.default_rng(seed)
        props = props or type_proportions(0.0)
        clone_cn = self.clone_cn
        if n_extra_clones:
            clone_cn = self.add_synthetic_clones(clone_cn, n_extra_clones, rng)
        gi = np.sort(rng.choice(len(clone_cn), size=n_genes, replace=False))
        cn = clone_cn.iloc[gi]                                                 # genes x clones
        genes = cn.index.values
        # planted response types
        names = list(props)
        counts = np.floor(np.array([props[t] for t in names]) * n_genes).astype(int)
        counts[np.argmax(counts)] += n_genes - counts.sum()
        gtype = np.array(sum(([t] * c for t, c in zip(names, counts)), []))
        rng.shuffle(gtype)
        f = np.zeros(cn.shape)                                                 # genes x clones
        for t in names:
            m = gtype == t
            f[m] = RESPONSE_TYPES[t](cn.values[m], self.c0)
        # cells
        z = rng.integers(0, cn.shape[1], size=n_cells)
        psi = self.psi[rng.integers(0, len(self.psi), size=n_cells)]
        expected = (self.per_copy[gi][None, :] * self.c0 * np.exp(f.T[z])) * np.exp(psi_scale * psi @ self.w[gi].T)
        probs = expected / expected.sum(1, keepdims=True)
        X = np.vstack([rng.multinomial(total_count, p) for p in probs])
        if noise_per_cell:
            noise_p = rng.dirichlet(np.ones(n_genes), size=n_cells)
            X = X + np.vstack([rng.multinomial(noise_per_cell, p) for p in noise_p])
        cells = [f"cell{i}" for i in range(n_cells)]
        return {
            "X": pd.DataFrame(X, index=cells, columns=genes),                 # cells x genes
            "CN": cn.T.copy(),                                                 # clones x genes
            "true_clone": pd.Series(cn.columns.values[z], index=cells),
            "true_type": pd.Series(gtype, index=genes),
            "true_f": pd.DataFrame(f.T, index=cn.columns, columns=genes),     # clones x genes
        }

def assignment_metrics(pred, truth):
    pred, truth = pred.reindex(truth.index), truth
    assigned = pred.notna()
    correct = (pred == truth) & assigned
    return {
        "accuracy": correct.mean(),                                         # unassigned counts as wrong
        "accuracy_assigned": correct[assigned].mean() if assigned.any() else np.nan,
        "assign_rate": assigned.mean(),
    }

def adjusted_rand_index(a, b):
    a, b = pd.Series(a).astype(str).values, pd.Series(b).astype(str).values
    tab = pd.crosstab(a, b).values
    comb = lambda x: x * (x - 1) / 2.0
    sum_ij = comb(tab).sum()
    sa, sb = comb(tab.sum(1)).sum(), comb(tab.sum(0)).sum()
    expected = sa * sb / comb(tab.sum())
    maxi = 0.5 * (sa + sb)
    return (sum_ij - expected) / (maxi - expected) if maxi != expected else 1.0

def centred_curve_rmse(f_hat, f_true, CN, min_states=2):
    """RMSE between inferred and true log-fold curves, evaluated at each gene's distinct observed CN states
    and centred over those states (the overall level is absorbed by the baseline mu_g, so only the shape
    is identifiable). Returns a per-gene Series. All inputs are clones x genes."""
    out = {}
    for g in CN.columns:
        states, idx = np.unique(CN[g].values, return_index=True)
        if len(states) < min_states:
            continue
        a, b = f_hat[g].values[idx], f_true[g].values[idx]
        out[g] = np.sqrt(np.mean(((a - a.mean()) - (b - b.mean())) ** 2))
    return pd.Series(out)

def treealign_implied_curve(score, CN):
    """TreeAlign's fitted curve: log(s * CN/minCN + (1 - s)) (its CN normalisation), clones x genes."""
    cnn = CN / CN.where(CN > 0).min(axis=0)
    s = score.reindex(CN.columns).fillna(0.5)
    return np.log(np.clip(cnn * s + (1 - s), 1e-3, None))

def clonealign_implied_curve(CN):
    return np.log(np.clip(CN, 0.5, None))

def label_types(m, grid=np.arange(1, 6)):
    # Name each occupied inferred type after the closest planted curve (centred RMSE on CN 1..5).
    tc = m.type_curve(grid)
    out = {}
    for k in m.occupied_types().index:
        f = tc[int(k[4:])]
        d = {n: np.sqrt(np.mean(((f - f.mean()) - (g - g.mean())) ** 2))
             for n, fn in RESPONSE_TYPES.items() for g in [fn(grid, CFG["c0"])]}
        out[k] = min(d, key=d.get)
    return out

def evaluate_dataset(d, methods=("ours", "TreeAlign", "CloneAlign"), model_kw=None, repeat=None):
    # Fit every method to one simulated dataset; return one metrics row per method plus our fitted model.
    repeat = repeat or CFG["ta_repeat"]
    CN, truth, ftrue, ttrue = d["CN"], d["true_clone"], d["true_f"], d["true_type"]
    rows, fit = [], None
    if "ours" in methods:
        m = LibrarySizeNBEM(**{**CFG["model_kw"], **(model_kw or {})})
        m.fit(d["X"], CN, library_sizes=d["X"].sum(axis=1), offset_bins=32)
        fh = pd.DataFrame(m.gene_curve_at_states(), index=CN.index, columns=CN.columns)
        rows.append(dict(method="ours", **assignment_metrics(m.clone_assignment(), truth),
                         type_ari=adjusted_rand_index(m.gene_types(), ttrue), n_types=len(m.occupied_types()),
                         curve_rmse=centred_curve_rmse(fh, ftrue, CN).mean(), seconds=m.fit_time))
        fit = m
    if "TreeAlign" in methods:
        t = time.time()
        a, s = run_treealign(d["X"], CN, infer_s_score=True, repeat=repeat)
        if s is None:
            s = pd.Series(np.nan, index=CN.columns)
        tt = (s.reindex(CN.columns).fillna(0) > 0.5).map({True: "proportional", False: "flat"})
        rows.append(dict(method="TreeAlign", **assignment_metrics(a, truth),
                         type_ari=adjusted_rand_index(tt, ttrue), n_types=2,
                         curve_rmse=centred_curve_rmse(treealign_implied_curve(s, CN), ftrue, CN).mean(),
                         seconds=time.time() - t))
    if "CloneAlign" in methods:
        t = time.time()
        a, _ = run_treealign(d["X"], CN, infer_s_score=False, repeat=repeat)
        rows.append(dict(method="CloneAlign", **assignment_metrics(a, truth), type_ari=0.0, n_types=1,
                         curve_rmse=centred_curve_rmse(clonealign_implied_curve(CN), ftrue, CN).mean(),
                         seconds=time.time() - t))
    return pd.DataFrame(rows), fit





def make_simulator(root):
    import torch, pyro
    torch.set_default_dtype(torch.float64)
    pyro.clear_param_store()
    pyro.set_rng_seed(42)
    return DosageSimulator(calibrate_from_treealign(*example_data(root)),c0=CFG['c0'])

def run(root, out):
    sim = make_simulator(root)
    out.mkdir(parents=True,exist_ok=True)
    for stage, key, name in [(1,'p_dependent','stage1_binary'),(2,'p_nonbinary','stage2_nonbinary')]:
        path = out/(name+'.csv')
        df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=[key,'seed','method'])
        done = set(zip(df[key].round(2) if len(df) else [],df.seed,df.method))
        for p in np.round(np.arange(11)/10,2):
            for seed in CFG['seeds']:
                props = type_proportions(0.,p_dependent=p) if stage==1 else type_proportions(p)
                d = sim.simulate(CFG['n_genes'],CFG['n_cells'],props,seed=seed,**CFG['gen'])
                for method in ['ours','TreeAlign','CloneAlign']:
                    if (p,seed,method) in done: continue
                    rows,_ = evaluate_dataset(d,methods=(method,))
                    rows[key],rows['seed'] = p,seed
                    df = pd.concat([df,rows],ignore_index=True)
                    df.to_csv(path,index=False)
                    print(stage,p,seed,method,flush=True)

if __name__ == '__main__':
    p = parser(__doc__)
    p.add_argument('--quick', action='store_true', help='One non-binary benchmark, with reduced MAP-EM iterations; not paper results')
    args = p.parse_args()
    if args.quick:
        sim = make_simulator(args.treealign)
        data = sim.simulate(CFG['n_genes'], CFG['n_cells'], type_proportions(.5), seed=42, **CFG['gen'])
        metrics, model = evaluate_dataset(data, repeat=1, model_kw=dict(max_iter=10, n_restarts=1))
        out = args.results/'quick_test'
        out.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(out/'metrics.csv', index=False)
        model.save(out/'model')
        print(metrics.to_string(index=False))
    else:
        run(args.treealign,args.results/'benchmarks')
