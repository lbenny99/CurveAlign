"""Minimal NB2 dosage-response model, generalized MAP-EM (no VI or Adam)."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln, digamma, logsumexp, expit
from scipy.optimize import minimize, nnls

class LibrarySizeNBEM:
    def __init__(self, K=10, gamma=.5, max_iter=150, n_restarts=2,
                 tol=1e-6, seed=42, monotone=True, mono_tau=.05,
                 learn_dispersion=True, phi_init=10., verbose=True, dp=True, basis="logcn", degree=2):
        self.K, self.gamma, self.max_iter, self.n_restarts = K, gamma, max_iter, n_restarts
        self.tol, self.seed, self.monotone, self.mono_tau = tol, seed, monotone, mono_tau
        self.learn_dispersion, self.phi_init, self.verbose = learn_dispersion, phi_init, verbose
        self.dp, self.basis = dp, basis
        self.degree = degree
        if degree not in (1,2): raise ValueError("degree must be 1 or 2")
        if basis not in ("logcn", "cn"):
            raise ValueError("Unknown dosage basis")
        self.eps = 1e-6  # bounded MAP sticks: Beta(1, gamma<1) has a singular boundary

    def fit(self, X, CN, library_sizes=None, offset_bins=None):
        """Fit CurveAlign by generalized MAP-EM and return the fitted model.

        X: raw RNA counts (cells x genes).
        CN: consensus copy numbers (clones x genes).
        library_sizes: total UMI counts per cell, before gene selection.
        offset_bins: number of log-library-size bins, or None for exact offsets.
        """
        start = time.perf_counter()

        # 1. Align inputs and validate dimensions
        if isinstance(X, pd.DataFrame) and isinstance(CN, pd.DataFrame):
            if (
                not X.columns.is_unique
                or not CN.columns.is_unique
                or not X.columns.isin(CN.columns).all()
            ):
                raise ValueError('Gene identifiers must be unique and present in CN.')
            CN = CN.loc[:, X.columns]

        self.cells = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(X))
        self.genes = X.columns if isinstance(X, pd.DataFrame) else pd.RangeIndex(np.shape(X)[1])
        self.clones = CN.index if isinstance(CN, pd.DataFrame) else pd.RangeIndex(len(CN))

        if isinstance(library_sizes, pd.Series):
            if not library_sizes.index.is_unique or not self.cells.isin(library_sizes.index).all():
                raise ValueError('Library sizes must cover all RNA cells with unique IDs.')
            library_sizes = library_sizes.reindex(self.cells).to_numpy()

        X, CN = np.asarray(X, float), np.asarray(CN, float)
        N, G = X.shape
        C = len(CN)
        K = self.K
        P = getattr(self, 'degree', 2)

        if (
            CN.shape != (C, G)
            or not np.isfinite(X).all()
            or not np.isfinite(CN).all()
            or (X < 0).any()
            or (CN < 0).any()
            or not np.allclose(X, np.round(X))
        ):
            raise ValueError('Require nonnegative integer counts and finite aligned CN values.')
        if N < 1 or G < 1 or C < 2 or K < 2 or self.gamma <= 0 or self.phi_init <= 0:
            raise ValueError('Need positive dimensions/dispersion/concentration and >=2 clones and components.')

        # 2. Library-size factors and grouped log offsets
        # Without supplied library sizes, all factors are one (original model).
        if library_sizes is None:
            exposure = np.ones(N)
            self.library_size_reference = None
        else:
            lib = np.asarray(library_sizes, float)
            if lib.shape != (N,) or not np.isfinite(lib).all() or (lib <= 0).any():
                raise ValueError('Library sizes must be positive and finite, one per RNA cell.')
            self.library_size_reference = float(np.median(lib))
            exposure = lib / self.library_size_reference

        raw_log_s = np.log(exposure)
        log_s = raw_log_s.copy()

        # Replace log offsets within each bin by their mean.
        if offset_bins is not None:
            if not isinstance(offset_bins, (int, np.integer)) or offset_bins < 1:
                raise ValueError('offset_bins must be a positive integer or None.')
            if np.ptp(log_s) > 0:
                edges = np.linspace(log_s.min(), log_s.max(), offset_bins + 1)
                labels = np.searchsorted(edges[1:-1], log_s, side='right')
                for group in np.unique(labels):
                    ix = labels == group
                    log_s[ix] = raw_log_s[ix].mean()

        offsets, group_ids = np.unique(log_s, return_inverse=True)
        groups = [np.flatnonzero(group_ids == j) for j in range(len(offsets))]
        self.size_factors = pd.Series(exposure, index=self.cells, name='size_factor')
        self.fitted_size_factors = pd.Series(
            np.exp(log_s), index=self.cells, name='fitted_size_factor'
        )
        self.offset_bins = offset_bins
        self.max_log_offset_error = float(np.max(np.abs(log_s - raw_log_s)))
        if self.verbose:
            print(
                f'Library-size groups: {len(groups)}; '
                f'max |log offset error|: {self.max_log_offset_error:.4g}',
                flush=True,
            )

        # 3. Dosage-response design and priors
        # theta = (log(mu), beta1, beta2), with beta2 omitted for degree 1.
        d = self._coord(CN).T  # genes x clones
        self.CN = CN.copy()
        self.G = G
        gamma = self.gamma if self.dp else 1.0
        A = np.stack([np.ones_like(d), d, d * d][:P + 1], axis=-1)
        order = np.argsort(d, axis=1)
        D = np.diff(np.take_along_axis(A, order[:, :, None], axis=1), axis=1)
        lo, hi = d.min(), d.max()

        # Prior centres and scales (on the log scale where applicable).
        m0 = np.log((X / np.exp(log_s)[:, None]).mean(0) + .05)
        scale0, scale_sd, scale_min = np.log(.2), .5, .08
        logphi0 = np.log(10.)
        logfac = gammaln(X + 1).sum()

        # Cache count histograms: the gamma terms do not depend on clone assignments.
        hist = [np.unique(X[:, g], return_counts=True) for g in range(G)]
        hist_gene = np.repeat(np.arange(G), [len(u) for u, _ in hist])
        hist_x = np.concatenate([u for u, _ in hist])
        hist_n = np.concatenate([n for _, n in hist])

        # 4. Likelihood, responsibilities and MAP objective
        def gamma_terms(phi, gradient=False):
            f = phi[hist_gene]
            val = np.dot(hist_n, gammaln(hist_x + f) - gammaln(f))
            if not gradient:
                return val
            grad = np.bincount(
                hist_gene,
                weights=hist_n * (digamma(hist_x + f) - digamma(f)),
                minlength=G,
            )
            return val, grad

        def stick_weights(v):
            # The final stick is fixed to one.
            return np.r_[v, 1.] * np.r_[1., np.cumprod(1 - v)]

        def family_responsibilities(theta, m, s, v):
            """E-step for gene response families (t_gk)."""
            w = stick_weights(v)
            log_prob = (
                np.log(w)[None, :]
                - np.log(s).sum(1)[None, :]
                - .5 * ((theta[:, None, 1:] - m[None, :, :]) ** 2 / s[None, :, :] ** 2).sum(2)
                - .5 * P * np.log(2 * np.pi)
            )
            lse = logsumexp(log_prob, axis=1)
            return np.exp(log_prob - lse[:, None]), lse.sum()

        def log_mean(theta):
            """Log expected expression at reference library size (genes x clones)."""
            return np.einsum('gci,gi->gc', A, theta)

        def clone_responsibilities(theta, lp, pi):
            """E-step for RNA clone assignments (r_nc)."""
            eta = log_mean(theta)
            phi = np.exp(lp)
            scores = np.empty((N, C))
            for o, ix in zip(offsets, groups):
                e = eta + o
                L = np.logaddexp(e, lp[:, None])
                scores[ix] = (
                    X[ix] @ (e - L)
                    - (phi[:, None] * (L - lp[:, None])).sum(0)[None, :]
                    + np.log(pi)[None, :]
                )
            lse = logsumexp(scores, axis=1)
            return np.exp(scores - lse[:, None]), lse.sum()

        def sufficient_statistics(r):
            """Responsibility-weighted counts and clone sizes within each offset."""
            def generate():
                for o, ix in zip(offsets, groups):
                    rr = r[ix]
                    yield o, X[ix].T @ rr, rr.sum(0)

            # Cache small grouped statistics; otherwise recompute to bound memory.
            if len(groups) * G * C * 8 <= 64 * 1024**2:
                cache = list(generate())
                return lambda: iter(cache)
            return generate

        def monotonicity_penalty(theta):
            if not self.monotone:
                return 0., np.zeros_like(theta)
            drops = np.minimum(np.einsum('gci,gi->gc', D, theta), 0.)
            penalty = .5 * np.sum(drops**2) / self.mono_tau**2
            grad = np.einsum('gc,gci->gi', drops, D) / self.mono_tau**2
            return penalty, grad

        def objective(theta, lp, pi, m, s, v):
            """Observed-data log-posterior, up to parameter-independent constants."""
            _, ll = clone_responsibilities(theta, lp, pi)
            _, lm = family_responsibilities(theta, m, s, v)
            phi = np.exp(lp)
            ll += gamma_terms(phi) - logfac
            return (
                ll + lm
                - .5 * np.sum((theta[:, 0] - m0)**2 / 9)
                - monotonicity_penalty(theta)[0]
                - .5 * np.sum(m * m / 4)
                - np.sum(np.log(s) + .5 * ((np.log(s) - scale0) / scale_sd)**2)
                - .5 * np.sum(((lp - logphi0) / 2)**2)
                + (gamma - 1) * np.log1p(-v).sum()
            )

        # 5. M-step updates
        def minimize_if_improved(fun, x, bounds=None, steps=25):
            """Accept an L-BFGS-B update only if its objective does not worsen."""
            a, grad = fun(x)
            res = minimize(
                fun, x, jac=True, method='L-BFGS-B', bounds=bounds,
                options={'maxiter': steps, 'ftol': 1e-12, 'gtol': 1e-5, 'maxls': 30},
            )
            return res.x if np.isfinite(res.fun) and res.fun <= a + 1e-8 else x

        def update_gene_parameters(theta, lp, stats, t, m, s):
            """Update log baseline expression and dosage-response coefficients."""
            phi = np.exp(lp)
            prec = t @ (1 / s**2)
            u = t @ (m / s**2)

            def fun(flat):
                th = flat.reshape(G, P + 1)
                eta = log_mean(th)
                # Baseline prior and responsibility-weighted Gaussian prior.
                val = (
                    .5 * np.sum((th[:, 0] - m0)**2 / 9)
                    + .5 * np.sum(prec * th[:, 1:]**2 - 2 * u * th[:, 1:])
                )
                eta_grad = np.zeros_like(eta)

                # Negative binomial likelihood and gradient for each offset group.
                for o, S, Nc in stats():
                    e = eta + o
                    L = np.logaddexp(e, lp[:, None])
                    p = expit(e - lp[:, None])
                    B = S + phi[:, None] * Nc[None, :]
                    val += np.sum(B * L - S * e)
                    eta_grad += B * p - S

                grad = np.einsum('gc,gci->gi', eta_grad, A)
                grad[:, 0] += (th[:, 0] - m0) / 9
                grad[:, 1:] += prec * th[:, 1:] - u
                penalty, mg = monotonicity_penalty(th)
                return val + penalty, (grad + mg).ravel()

            return minimize_if_improved(fun, theta.ravel(), steps=35).reshape(G, P + 1)

        def update_dispersion(theta, lp, stats):
            """Update gene-specific log dispersion (lp = log(phi))."""
            eta = log_mean(theta)

            def fun(q):
                phi = np.exp(q)
                gval, ggrad = gamma_terms(phi, gradient=True)
                val = -gval + .5 * np.sum(((q - logphi0) / 2)**2)
                grad = -phi * ggrad + (q - logphi0) / 4

                for o, S, Nc in stats():
                    e = eta + o
                    L = np.logaddexp(e, q[:, None])
                    B = S + phi[:, None] * Nc[None, :]
                    val += np.sum(B * L - phi[:, None] * Nc[None, :] * q[:, None])
                    grad += (
                        phi * (Nc[None, :] * (L - q[:, None] - 1)).sum(1)
                        + (B * expit(q[:, None] - e)).sum(1)
                    )
                return val, grad

            return minimize_if_improved(fun, lp, bounds=[(-7, 12)] * G, steps=8)

        def update_mixture(theta, t, m, s, v):
            """Update family centres, scales and bounded MAP sticks."""
            Nk = t.sum(0)
            b = theta[:, 1:]

            # Gaussian centres: enforce nonnegative endpoint slopes when requested.
            for k in range(K):
                precision = Nk[k] / s[k]**2 + .25
                target = (t[:, k] @ b / s[k]**2) / precision
                if self.monotone and P == 1:
                    m[k] = np.maximum(target, 0.)
                elif self.monotone and hi > lo + 1e-10:
                    T = np.linalg.inv(np.array([[1, 2 * lo], [1, 2 * hi]]))
                    q, _ = nnls(np.sqrt(precision)[:, None] * T, np.sqrt(precision) * target)
                    m[k] = T @ q
                else:
                    m[k] = target

            # Gaussian scales: optimize log standard deviations under the log-normal prior.
            err = np.einsum('gk,gki->ki', t, (b[:, None, :] - m[None, :, :])**2)

            def fun(q):
                q = q.reshape(K, P)
                inv = np.exp(-2 * q)
                val = np.sum((Nk[:, None] + 1) * q + .5 * err * inv + .5 * ((q - scale0) / scale_sd)**2)
                grad = Nk[:, None] + 1 - err * inv + (q - scale0) / scale_sd**2
                return val, grad.ravel()

            s = np.exp(
                minimize_if_improved(
                    fun, np.log(s).ravel(),
                    bounds=[(np.log(scale_min), 10)] * (P * K), steps=25,
                ).reshape(K, P)
            )

            # Bounded MAP stick update: check both endpoints and any interior mode.
            for k in range(K - 1):
                a = Nk[k]
                btail = Nk[k + 1:].sum() + gamma - 1
                cand = [self.eps, 1 - self.eps]
                if a > 0 and btail > 0:
                    cand.append(np.clip(a / (a + btail), self.eps, 1 - self.eps))
                v[k] = max(cand, key=lambda x: a * np.log(x) + btail * np.log1p(-x))
            return m, s, v

        # 6. Initialize and run generalized MAP-EM
        best = None
        rng = np.random.default_rng(self.seed)

        # Correlation-based initialization uses standardized log counts only here.
        logX = np.log1p(X / np.exp(log_s)[:, None])
        xc = logX - logX.mean(0)
        dc = d - d.mean(1, keepdims=True)
        xc /= np.maximum(xc.std(0), 1e-6)
        anchor = (xc @ dc) / np.maximum(np.linalg.norm(dc, axis=0), 1e-6)

        for restart in range(self.n_restarts):
            # First restart is anchored; later restarts use randomized initial values.
            theta = np.c_[
                m0, np.ones(G) if restart == 0 else rng.uniform(.1, 1.2, G), np.zeros(G)
            ][:, :P + 1]
            lp = np.full(G, np.log(self.phi_init))
            pi = np.full(C, 1 / C)
            m = np.c_[np.linspace(.05, 1.5, K), np.zeros(K)][:, :P]
            s = np.full((K, P), .25)
            if restart:
                m[:, 0] = rng.uniform(0, 1.5, K)

            # Equal initial mixture weights.
            v = 1 / np.arange(K, 1, -1, dtype=float)
            init = anchor.argmax(1) if restart == 0 else rng.integers(C, size=N)
            r = .9 * np.eye(C)[init] + .1 / C

            # One anchored initialization update before the regular EM iterations.
            t, _ = family_responsibilities(theta, m, s, v)
            theta = update_gene_parameters(theta, lp, sufficient_statistics(r), t, m, s)
            pi = r.mean(0)
            trace = [objective(theta, lp, pi, m, s, v)]

            for it in range(self.max_iter):
                # E-step: infer clone and response-family responsibilities.
                r, _ = clone_responsibilities(theta, lp, pi)
                t, _ = family_responsibilities(theta, m, s, v)

                # M-step: update clone proportions, gene parameters and mixture.
                stats = sufficient_statistics(r)
                Nc = r.sum(0)
                pi = np.maximum(Nc, 1e-12)
                pi /= pi.sum()

                theta = update_gene_parameters(theta, lp, stats, t, m, s)
                if self.learn_dispersion:
                    lp = update_dispersion(theta, lp, stats)
                m, s, v = update_mixture(theta, t, m, s, v)

                # Check posterior improvement and convergence.
                obj = objective(theta, lp, pi, m, s, v)
                trace.append(obj)
                if not np.isfinite(obj):
                    raise RuntimeError('Non-finite objective')
                if obj < trace[-2] - 1e-5:
                    raise RuntimeError(f'MAP objective decreased: {obj - trace[-2]:.6g}')
                if self.verbose and (it == 0 or (it + 1) % 20 == 0):
                    print(f'Restart {restart + 1}, iteration {it + 1}: MAP objective {obj:.3f}', flush=True)
                if abs(obj - trace[-2]) <= self.tol * (1 + abs(obj)) and it >= 9:
                    break

            # Retain the restart with the highest log-posterior.
            if best is None or obj > best[0]:
                best = (
                    obj, theta.copy(), lp.copy(), pi.copy(),
                    m.copy(), s.copy(), v.copy(), np.array(trace),
                )

        # 7. Store fitted parameters and responsibilities
        _, theta, lp, pi, m, s, v, self.trace = best
        self.beta = np.pad(theta[:, 1:], ((0, 0), (0, 2 - P)))
        self.mu = np.exp(theta[:, 0])
        self.phi = np.exp(lp)
        self.pi = pi
        self.type_loc = np.pad(m, ((0, 0), (0, 2 - P)))
        self.type_scale = np.pad(s, ((0, 0), (0, 2 - P)))
        self.type_weights = stick_weights(v)

        r, _ = clone_responsibilities(theta, lp, pi)
        t, _ = family_responsibilities(theta, m, s, v)
        self.clone_prob = pd.DataFrame(r, index=self.cells, columns=self.clones)
        self.type_prob = pd.DataFrame(t, index=self.genes, columns=[f'type{k}' for k in range(K)])
        self.coefficients = pd.DataFrame(
            {
                'beta1': self.beta[:, 0],
                'beta2': self.beta[:, 1],
                'mu': self.mu,
                'phi': self.phi,
                'family': self.type_prob.idxmax(1),
                'n_states': pd.DataFrame(CN).nunique().values,
            },
            index=self.genes,
        )
        self.fit_time = time.perf_counter() - start
        return self

    def clone_assignment(self, threshold=.8):
        return self.clone_prob.idxmax(1).where(self.clone_prob.max(1)>=threshold)


    def _coord(self, cn):
        cn = np.asarray(cn, float)
        return np.log(np.maximum(cn, .5)/2) if self.basis == "logcn" else cn-2

    def gene_types(self):
        return self.type_prob.idxmax(axis=1)

    def occupied_types(self, min_frac=.05, min_genes=2):
        n = self.gene_types().value_counts()
        return n[n >= max(min_genes, min_frac*self.G)].sort_values(ascending=False)

    def curve(self, cn_grid, genes=None):
        # Point estimates only (G x T), no credible bands.
        d = self._coord(cn_grid)
        B = np.stack([d, d*d], axis=-1)
        idx = np.arange(self.G) if genes is None else self.genes.get_indexer(genes)
        if np.any(idx < 0): raise KeyError("Unknown gene")
        return self.beta[idx] @ B.T

    def type_curve(self, cn_grid):
        d = self._coord(cn_grid)
        return self.type_loc @ np.stack([d, d*d], axis=-1).T

    def gene_curve_at_states(self):
        d = self._coord(self.CN)
        return d*self.beta[None,:,0] + d*d*self.beta[None,:,1]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.coefficients.to_csv(folder / "gene_coefficients.csv")
        pd.concat([self.size_factors,self.fitted_size_factors],axis=1).to_csv(folder / "library_size_factors.csv")
        self.clone_prob.to_csv(folder / "clone_probabilities.csv")
        self.type_prob.to_csv(folder / "gene_type_probabilities.csv")
        self.clone_assignment().rename("clone_id").to_csv(folder / "clone_assignments.csv")
        pd.DataFrame({"weight":self.type_weights,"beta1":self.type_loc[:,0],"beta2":self.type_loc[:,1],
                      "scale1":self.type_scale[:,0],"scale2":self.type_scale[:,1],
                      "genes_MAP":self.gene_types().value_counts().reindex(self.type_prob.columns,fill_value=0)},
                     index=self.type_prob.columns).to_csv(folder / "response_types.csv")
        pd.Series(self.trace, name="MAP_objective").to_csv(folder / "objective_trace.csv", index_label="iteration")
