"""LiNGAM — non-Gaussian linear acyclic models (Direct, ICA, VAR).

Chapter:   21-causality
Companion: lingam.md
Tier 3 · 4 variants: direct_lingam, ica_lingam, parsimonious, var_lingam
"""

from __future__ import annotations

import itertools

import numpy as np

VARIANTS = ("direct_lingam", "ica_lingam", "parsimonious", "var_lingam")


def _check(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("x must be a 2-D array (n_samples, n_variables)")
    if arr.shape[0] < 50 or arr.shape[1] < 2 or arr.shape[1] > 8:
        raise ValueError("need n >= 50 and 2 <= d <= 8 variables")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    if np.any(arr.std(axis=0) == 0.0):
        raise ValueError("every column must have positive variance")
    centred = arr - arr.mean(axis=0)
    if np.linalg.matrix_rank(centred) < arr.shape[1]:
        raise ValueError("columns are collinear; the model is singular")
    return arr


def _corr_abs(u: np.ndarray, v: np.ndarray) -> float:
    u_c = u - u.mean()
    v_c = v - v.mean()
    denom = float(np.sqrt((u_c @ u_c) * (v_c @ v_c)))
    if denom <= 0:
        return 0.0
    return float(abs(u_c @ v_c) / denom)


def _dependence(a: np.ndarray, b: np.ndarray) -> float:
    """Nonlinear dependence score between a candidate and a residual.

    Linear correlation is zero by construction after regressing on the
    candidate, so this sums absolute correlations with squares, cubes
    and tanh transforms — a cheap mutual-information style measure.
    """
    return (
        _corr_abs(a, b**2)
        + _corr_abs(a**2, b)
        + _corr_abs(a, np.tanh(b))
        + _corr_abs(np.tanh(a), b)
        + _corr_abs(a**3, b)
        + _corr_abs(a, b**3)
    )


def _regress_on(x_col: np.ndarray, y_col: np.ndarray) -> tuple[float, np.ndarray]:
    denom = float(np.var(x_col))
    if denom <= 0:
        raise ValueError("regressor has zero variance")
    beta = float(np.cov(y_col, x_col)[0, 1] / denom)
    return beta, y_col - beta * x_col


def _direct_order(x: np.ndarray) -> list[int]:
    """DirectLiNGAM causal order on (possibly residualised) data."""
    data = x.copy()
    remaining = list(range(x.shape[1]))
    order: list[int] = []
    while remaining:
        scores = {}
        for j in remaining:
            total = 0.0
            for i in remaining:
                if i == j:
                    continue
                _beta, resid = _regress_on(data[:, j], data[:, i])
                total += _dependence(data[:, j], resid)
            scores[j] = total
        chosen = min(scores, key=scores.get)
        order.append(chosen)
        remaining.remove(chosen)
        for i in remaining:
            _beta, resid = _regress_on(data[:, chosen], data[:, i])
            data[:, i] = resid
    return order


def _standardise(x: np.ndarray):
    centre = x.mean(axis=0)
    scale = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
    return (x - centre) / scale, centre, scale


def _regress_rows(z: np.ndarray, order, prune: float,
                  parsimonious: bool) -> np.ndarray:
    """Coefficient matrix B (x_i on predecessors) in original indexing."""
    d = z.shape[1]
    coef = np.zeros((d, d))
    n = len(z)
    for position, node in enumerate(order):
        preds = order[:position]
        if not preds:
            continue
        if parsimonious:
            best_subset: tuple[int, ...] = ()
            best_bic = np.inf
            for size in range(len(preds) + 1):
                for subset in itertools.combinations(preds, size):
                    design = np.column_stack(
                        [np.ones(n)] + [z[:, p] for p in subset])
                    beta, *_ = np.linalg.lstsq(design, z[:, node],
                                                rcond=None)
                    rss = float(np.sum((z[:, node] - design @ beta) ** 2))
                    bic = n * np.log(max(rss, 1e-300) / n) \
                        + (len(subset) + 1) * np.log(n)
                    if bic < best_bic:
                        best_bic, best_subset = bic, subset
            chosen = best_subset
        else:
            chosen = tuple(preds)
        design = np.column_stack([np.ones(n)] + [z[:, p] for p in chosen])
        beta, *_ = np.linalg.lstsq(design, z[:, node], rcond=None)
        for p, value in zip(chosen, beta[1:], strict=True):
            if abs(value) >= prune:
                coef[node, p] = float(value)
    return coef


def _fastica(z: np.ndarray, seed: int) -> np.ndarray:
    """Deflationary FastICA (tanh) on whitened data; returns unmixing rows."""
    rng = np.random.default_rng(seed)
    _n, d = z.shape
    components = []
    for _ in range(d):
        w = rng.normal(size=d)
        w /= np.linalg.norm(w)
        for _step in range(300):
            projected = z @ w
            g = np.tanh(projected)
            gp = 1.0 - g**2
            updated = (z * g[:, None]).mean(axis=0) - gp.mean() * w
            for comp in components:
                updated -= float(updated @ comp) * comp
            norm = float(np.linalg.norm(updated))
            if norm < 1e-12:
                break
            updated /= norm
            if abs(abs(float(updated @ w)) - 1.0) < 1e-8:
                w = updated
                break
            w = updated
        components.append(w)
    return np.array(components)


class LiNGAM:
    """Linear non-Gaussian acyclic model estimation.

    Parameters
    ----------
    variant : one of VARIANTS
        `direct_lingam` finds the causal order by repeatedly choosing
        the variable most independent of the residuals of the others
        regressed on it, then regresses each variable on predecessors.
        `ica_lingam` runs deflationary FastICA, permutes the mixing
        matrix to (near) lower-triangular form, and converts back.
        `parsimonious` uses the DirectLiNGAM order with per-node BIC
        subset selection over predecessors. `var_lingam` treats rows as
        a time series: a VAR(1) reduced form, DirectLiNGAM on its
        residuals for the contemporaneous structure, structural lag
        coefficients recovered as (I - B) Pi.
    prune : float, default 0.15
        Standardised-coefficient threshold for Direct/ICA pruning.
    seed : int, default 0
        Seed for FastICA initialisation.

    Notes
    -----
    `fit(x)` takes (n, d) (for `var_lingam`, rows must be time-ordered).
    Attributes: `coef_` B with B[i, j] the effect j -> i in
    standardised units, `order_` causal order list, `adjacency_` (0/1
    from nonzero entries), `lag_coef_` (var_lingam only, else None).
    Requires non-Gaussian (in practice super- or sub-Gaussian) errors;
    with Gaussian errors the model is unidentifiable.
    """

    def __init__(self, variant: str = "direct_lingam", *, prune: float = 0.15,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not np.isfinite(float(prune)) or float(prune) < 0:
            raise ValueError("prune must be a non-negative number")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.prune = float(prune)
        self.seed = int(seed)
        self.coef_: np.ndarray | None = None
        self.order_: list[int] | None = None
        self.adjacency_: np.ndarray | None = None
        self.lag_coef_: np.ndarray | None = None

    def _ica_fit(self, z: np.ndarray) -> tuple[list[int], np.ndarray]:
        centred = z - z.mean(axis=0)
        cov = np.cov(centred.T)
        values, vectors = np.linalg.eigh(cov)
        if np.any(values <= 0):
            raise ValueError("covariance is singular; ICA is undefined")
        whiten = vectors @ np.diag(values**-0.5)
        whitened = centred @ whiten
        unmixing = _fastica(whitened, self.seed)
        mixing = (unmixing @ np.linalg.inv(whiten)).T
        d = z.shape[1]
        best_cost, best_pair = np.inf, None
        for rows in itertools.permutations(range(d)):
            for cols in itertools.permutations(range(d)):
                permuted = mixing[np.ix_(rows, cols)]
                cost = float(np.sum(np.triu(permuted, 1) ** 2))
                if cost < best_cost:
                    best_cost, best_pair = cost, (rows, cols)
        rows, cols = best_pair
        permuted = mixing[np.ix_(rows, cols)]
        if np.any(np.abs(np.diag(permuted)) < 1e-12):
            raise ValueError("ICA mixing matrix has a zero diagonal entry")
        scaled = permuted @ np.diag(1.0 / np.diag(permuted))
        b_perm = np.eye(d) - np.linalg.inv(scaled)
        coef = np.zeros((d, d))
        for a in range(d):
            for b_ in range(d):
                if a != b_ and abs(b_perm[a, b_]) >= self.prune:
                    # Position b_ in the causal order is variable rows[b_];
                    # cols[b_] only names its independent component.
                    coef[rows[a], rows[b_]] = float(b_perm[a, b_])
        return list(rows), coef

    def fit(self, x) -> LiNGAM:
        """Estimate order and coefficients. x: (n, d) -> self."""
        arr = _check(x)
        z, _centre, _scale = _standardise(arr)
        self.lag_coef_ = None
        if self.variant == "ica_lingam":
            order, coef = self._ica_fit(z)
        elif self.variant == "var_lingam":
            order, coef = self._var_fit(arr)
        else:
            order = _direct_order(z)
            coef = _regress_rows(
                z, order, self.prune,
                parsimonious=self.variant == "parsimonious")
        self.order_ = list(order)
        self.coef_ = coef
        np.fill_diagonal(self.coef_, 0.0)
        self.adjacency_ = (np.abs(self.coef_) > 0).astype(int)
        return self

    def _var_fit(self, x: np.ndarray):
        z, _c, _s = _standardise(x)
        lagged = z[:-1]
        current = z[1:]
        design = np.column_stack([np.ones(len(lagged)), lagged])
        pi, *_ = np.linalg.lstsq(design, current, rcond=None)
        resid = current - design @ pi
        order = _direct_order(resid)
        coef = _regress_rows(resid, order, self.prune, parsimonious=False)
        reduced = pi[1:].T  # Pi[i, j]: lag j -> current i.
        self.lag_coef_ = (np.eye(len(order)) - coef) @ reduced
        return order, coef


def main() -> None:
    rng = np.random.default_rng(43)
    n = 4000
    errors = rng.exponential(size=(n, 4)) - 1.0
    x = np.empty((n, 4))
    x[:, 0] = errors[:, 0]
    x[:, 1] = 1.2 * x[:, 0] + errors[:, 1]
    x[:, 2] = 0.9 * x[:, 1] + errors[:, 2]
    x[:, 3] = 1.1 * x[:, 2] - 0.7 * x[:, 0] + errors[:, 3]
    true_adj = {(1, 0), (2, 1), (3, 2), (3, 0)}  # (child, parent)
    print("== LiNGAM: true order 0,1,2,3; edges 0->1, 1->2, 2->3, 0->3 ==")

    results = {}
    for variant in ("direct_lingam", "ica_lingam", "parsimonious"):
        model = LiNGAM(variant=variant).fit(x)
        found = {(int(i), int(j)) for i in range(4) for j in range(4)
                 if model.adjacency_[i, j]}
        results[variant] = model
        print(f"  {variant:15s} order {model.order_} "
              f"edges(child,parent) {sorted(found)}")
        assert model.order_ == [0, 1, 2, 3], variant
        assert len(found & true_adj) >= 3, variant
    direct = results["direct_lingam"]
    print(f"  direct coefficients: 1<-0 {direct.coef_[1, 0]:.2f} "
          f"(std-scale), 2<-1 {direct.coef_[2, 1]:.2f}, "
          f"3<-2 {direct.coef_[3, 2]:.2f}, 3<-0 {direct.coef_[3, 0]:.2f}")
    assert direct.coef_[1, 0] > 0.4 and direct.coef_[2, 1] > 0.3

    print("== VAR-LiNGAM: contemporaneous 0->1->2, lag effects ==")
    steps = 3000
    innov = rng.exponential(size=(steps, 3)) - 1.0
    lag_true = np.array([[0.5, 0.0, 0.0], [0.2, 0.4, 0.0], [0.0, 0.3, 0.3]])
    b0 = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 0.9, 0]])
    series = np.zeros((steps, 3))
    for s_idx in range(1, steps):
        rhs = lag_true @ series[s_idx - 1] + innov[s_idx]
        series[s_idx] = np.linalg.solve(np.eye(3) - b0, rhs)
    var_model = LiNGAM(variant="var_lingam").fit(series[200:])
    print(f"  var_lingam order {var_model.order_}, contemporaneous "
          f"B[1,0]={var_model.coef_[1, 0]:.2f} B[2,1]={var_model.coef_[2, 1]:.2f}")
    print(f"  lag_coef diag {np.round(np.diag(var_model.lag_coef_), 2)} "
          f"(true 0.5/0.4/0.3)")
    assert var_model.order_ == [0, 1, 2]
    assert var_model.coef_[1, 0] > 0.4
    assert abs(var_model.lag_coef_[0, 0] - 0.5) < 0.25

    refused = 0
    bad_calls = [
        lambda: LiNGAM(variant="pc"),
        lambda: LiNGAM(prune=-0.1),
        lambda: LiNGAM(seed=-1),
        lambda: LiNGAM().fit(x[:20]),
        lambda: LiNGAM().fit(x[:, :1]),
        lambda: LiNGAM().fit(np.column_stack([x, x[:, 0]])),
        lambda: LiNGAM().fit(np.column_stack([x, np.ones(n)])),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("lingam demo passed")


if __name__ == "__main__":
    main()
