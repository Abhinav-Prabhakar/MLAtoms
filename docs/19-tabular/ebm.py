"""Explainable boosting machine — GAMs plus pairwise interactions.

Chapter:   19-tabular
Companion: ebm.md
Tier 2 · 4 variants: ebm, pairwise_interactions, round_robin,
monotone_constraints
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ebm", "pairwise_interactions", "round_robin", "monotone_constraints")


def _pos_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _unit(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0 or number > 1.0:
        raise ValueError(f"{name} must lie in (0, 1]")
    return number


def _seed_int(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _isotonic(values: np.ndarray, weights: np.ndarray, increasing: bool):
    """Weighted pool-adjacent-violators projection onto monotone sequences."""
    vals = values.astype(float).copy()
    wts = weights.astype(float).copy()
    if not increasing:
        vals = -vals
    blocks = [[float(v), float(w), 1] for v, w in zip(vals, wts, strict=True)]
    merged = []
    for block in blocks:
        merged.append(list(block))
        while len(merged) >= 2 and merged[-2][0] > merged[-1][0]:
            top = merged.pop()
            prev = merged.pop()
            weight = prev[1] + top[1]
            value = (prev[0] * prev[1] + top[0] * top[1]) / weight
            merged.append([value, weight, prev[2] + top[2]])
    out = np.empty_like(vals)
    pos = 0
    for value, _weight, count in merged:
        out[pos:pos + count] = value
        pos += count
    return out if increasing else -out


class EBM:
    """A GA2M fitted by cyclic (round-robin) binned boosting, for regression.

    The model is an intercept plus one binned shape function per feature,
    plus optional binned pairwise tables:

        f(x) = b + sum_j f_j(bin_j(x_j)) + sum_{j<k} f_{jk}(bin_j, bin_k)

    Parameters
    ----------
    variant : one of VARIANTS
        `ebm` fits main effects, updating each feature several times in a
        row. `round_robin` updates every feature once per cycle with a
        small step. `pairwise_interactions` adds pairwise tables on a
        coarse grid after the main effects. `monotone_constraints`
        projects constrained shape functions onto monotone sequences
        (isotonic regression) after every update.
    n_bins : int, default 16
        Quantile bins per feature for main effects.
    pair_bins : int, default 6
        Bins per axis for pairwise tables.
    learning_rate : float, default 0.3
        Shrinkage applied to each binned residual-mean update.
    cycles : int, default 12
        Full passes over the features. For `ebm`, each feature is updated
        `inner` times per pass.
    inner : int, default 4
        Consecutive updates per feature for the `ebm` variant.
    pair_cycles : int, default 6
        Passes over the pairwise tables.
    ridge : float, default 1.0
        Pseudo-count shrinking bin means toward zero.
    monotone : tuple of int, default ()
        Per-feature constraint in {-1, 0, 1} (decreasing, free,
        increasing). Only used by `monotone_constraints`; length must
        equal the number of features at fit time.
    seed : int, default 0
        The fit is deterministic; kept for API uniformity.

    Notes
    -----
    `fit(X, y)` takes `X` of shape (n, d) and `y` of shape (n,). Shape
    functions live in `scores_` (list of arrays, one per feature, length
    `n_bins_j` after fitting) and `pair_scores_` (dict keyed by (j, k)).
    """

    def __init__(
        self,
        variant: str = "ebm",
        *,
        n_bins: int = 16,
        pair_bins: int = 6,
        learning_rate: float = 0.3,
        cycles: int = 12,
        inner: int = 4,
        pair_cycles: int = 6,
        ridge: float = 1.0,
        monotone: tuple[int, ...] = (),
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_bins = _pos_int(n_bins, "n_bins")
        self.pair_bins = _pos_int(pair_bins, "pair_bins")
        if self.pair_bins < 2:
            raise ValueError("pair_bins must be at least 2")
        self.learning_rate = _unit(learning_rate, "learning_rate")
        self.cycles = _pos_int(cycles, "cycles")
        self.inner = _pos_int(inner, "inner")
        self.pair_cycles = _pos_int(pair_cycles, "pair_cycles")
        if isinstance(ridge, bool):
            raise ValueError("ridge must be a number")
        ridge_value = float(ridge)
        if not np.isfinite(ridge_value) or ridge_value < 0.0:
            raise ValueError("ridge must be non-negative")
        self.ridge = ridge_value
        if not isinstance(monotone, tuple):
            raise ValueError("monotone must be a tuple of -1, 0 and 1")
        for value in monotone:
            if value not in (-1, 0, 1) or isinstance(value, bool):
                raise ValueError("monotone entries must be -1, 0 or 1")
        self.monotone = tuple(int(v) for v in monotone)
        self.seed = _seed_int(seed)
        self._fitted = False

    # -- checks ------------------------------------------------------------ #
    def _check_xy(self, x, y):
        arr = np.asarray(x, dtype=float)
        lab = np.asarray(y, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if lab.ndim != 1 or lab.size != arr.shape[0]:
            raise ValueError("y must be one-dimensional with one entry per row")
        if arr.shape[0] < 10:
            raise ValueError("need at least ten rows")
        if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(lab)):
            raise ValueError("x and y must be finite")
        if self._fitted and arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have {self.n_features_in_} columns")
        return arr, lab

    def _check_x(self, x) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must be finite")
        if self._fitted and arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have {self.n_features_in_} columns")
        return arr

    # -- binning ----------------------------------------------------------- #
    def _make_edges(self, arr: np.ndarray, nbins: int):
        edges = []
        grid = np.linspace(0.0, 1.0, nbins + 1)[1:-1]
        for j in range(arr.shape[1]):
            qs = np.quantile(arr[:, j], grid)
            edges.append(np.unique(qs))
        return edges

    @staticmethod
    def _bin_index(arr: np.ndarray, edges) -> np.ndarray:
        out = np.empty(arr.shape, dtype=int)
        for j, edge in enumerate(edges):
            out[:, j] = np.searchsorted(edge, arr[:, j])
        return out

    # -- one update -------------------------------------------------------- #
    def _update_feature(self, bins_j, residual, scores_j):
        counts = np.bincount(bins_j, minlength=len(scores_j)).astype(float)
        sums = np.bincount(bins_j, weights=residual, minlength=len(scores_j))
        step = sums / (counts + self.ridge)
        return scores_j + self.learning_rate * step, counts

    # -- fit --------------------------------------------------------------- #
    def fit(self, x, y) -> EBM:
        """Fit the shape functions to `y` given `x` of shape (n, d)."""
        arr, lab = self._check_xy(x, y)
        n, d = arr.shape
        if self.variant == "monotone_constraints" and len(self.monotone) != d:
            raise ValueError("monotone must have one entry per feature")
        self.n_features_in_ = d
        self.edges_ = self._make_edges(arr, self.n_bins)
        self.pair_edges_ = self._make_edges(arr, self.pair_bins)
        bins = self._bin_index(arr, self.edges_)
        pair_bins_idx = self._bin_index(arr, self.pair_edges_)
        self.counts_ = [
            np.bincount(bins[:, j], minlength=len(self.edges_[j]) + 1).astype(float)
            for j in range(d)
        ]
        self.intercept_ = float(lab.mean())
        self.scores_ = [np.zeros(len(e) + 1) for e in self.edges_]
        self.pair_scores_: dict[tuple[int, int], np.ndarray] = {}
        pred = np.full(n, self.intercept_)

        def refresh_main():
            total = np.full(n, self.intercept_)
            for j in range(d):
                total = total + self.scores_[j][bins[:, j]]
            return total

        repeats = self.inner if self.variant == "ebm" else 1
        for _cycle in range(self.cycles):
            for j in range(d):
                for _rep in range(repeats):
                    pred = refresh_main()
                    residual = lab - pred
                    new_scores, counts = self._update_feature(
                        bins[:, j], residual, self.scores_[j])
                    if self.variant == "monotone_constraints":
                        sign = self.monotone[j]
                        if sign != 0:
                            new_scores = _isotonic(new_scores, counts +
                                                   self.ridge, sign > 0)
                    self.scores_[j] = new_scores
        if self.variant == "pairwise_interactions":
            pb = self.pair_bins
            self.pairs_ = [(j, k) for j in range(d) for k in range(j + 1, d)]
            for j, k in self.pairs_:
                self.pair_scores_[(j, k)] = np.zeros((pb, pb))
            for _cycle in range(self.pair_cycles):
                for j, k in self.pairs_:
                    pred = refresh_main() + self._pair_pred(pair_bins_idx)
                    residual = lab - pred
                    table = self.pair_scores_[(j, k)]
                    flat = pair_bins_idx[:, j] * pb + pair_bins_idx[:, k]
                    counts = np.bincount(flat, minlength=pb * pb).reshape(pb, pb)
                    sums = np.bincount(flat, weights=residual,
                                       minlength=pb * pb).reshape(pb, pb)
                    step = sums / (counts + self.ridge)
                    self.pair_scores_[(j, k)] = table + self.learning_rate * step
        else:
            self.pairs_ = []
        self._fitted = True
        self.train_pred_ = self.predict(arr)
        return self

    def _pair_pred(self, pair_bins_idx: np.ndarray) -> np.ndarray:
        n = pair_bins_idx.shape[0]
        total = np.zeros(n)
        for (j, k), table in self.pair_scores_.items():
            total = total + table[pair_bins_idx[:, j], pair_bins_idx[:, k]]
        return total

    # -- predict ----------------------------------------------------------- #
    def predict(self, x) -> np.ndarray:
        """Predict shape (n,) for `x` of shape (n, d)."""
        if not self._fitted:
            raise RuntimeError("call fit before predict")
        arr = self._check_x(x)
        bins = self._bin_index(arr, self.edges_)
        out = np.full(arr.shape[0], self.intercept_)
        for j in range(arr.shape[1]):
            out = out + self.scores_[j][bins[:, j]]
        if self.pair_scores_:
            pair_idx = self._bin_index(arr, self.pair_edges_)
            out = out + self._pair_pred(pair_idx)
        return out

    def shape_functions(self) -> list[np.ndarray]:
        """Per-feature shape tables, one array per feature (copies)."""
        if not self._fitted:
            raise RuntimeError("call fit before reading shape functions")
        return [s.copy() for s in self.scores_]


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _ridge_mse(x_tr, y_tr, x_te, y_te) -> float:
    mean = x_tr.mean(axis=0)
    scale = np.where(x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0)
    design_tr = np.hstack([(x_tr - mean) / scale, np.ones((len(x_tr), 1))])
    design_te = np.hstack([(x_te - mean) / scale, np.ones((len(x_te), 1))])
    pen = np.eye(design_tr.shape[1])
    pen[-1, -1] = 0.0
    coef = np.linalg.solve(design_tr.T @ design_tr + pen, design_tr.T @ y_tr)
    return float(np.mean((design_te @ coef - y_te) ** 2))


def main() -> None:
    rng = np.random.default_rng(0)
    n = 1400
    x0 = rng.uniform(-1.5, 1.5, size=n)
    x1 = rng.uniform(-1.5, 1.5, size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 1.6 * x0 + 1.1 * np.sin(2.0 * x1) + 1.3 * x0 * x1 + rng.normal(0, 0.4, n)
    x = np.column_stack([x0, x1, x2, x3])
    split = 1000
    x_tr, y_tr, x_te, y_te = x[:split], y[:split], x[split:], y[split:]
    mean_mse = float(np.mean((y_te - y_tr.mean()) ** 2))
    ridge_mse = _ridge_mse(x_tr, y_tr, x_te, y_te)
    print("ebm. n=1000 train, 400 test; signal 1.6*x0 + 1.1*sin(2*x1) "
          "+ 1.3*x0*x1")
    print(f"  mean predictor MSE {mean_mse:.3f}   linear ridge MSE {ridge_mse:.3f}")

    models = {}
    for variant in VARIANTS:
        kw = {}
        if variant == "monotone_constraints":
            kw["monotone"] = (1, 0, 0, 0)
        model = EBM(variant, **kw).fit(x_tr, y_tr)
        mse = float(np.mean((model.predict(x_te) - y_te) ** 2))
        models[variant] = model
        print(f"  {variant:22s} MSE {mse:.3f}")

    pair_mse = float(np.mean((models["pairwise_interactions"].predict(x_te)
                              - y_te) ** 2))
    main_mse = float(np.mean((models["ebm"].predict(x_te) - y_te) ** 2))
    assert all(float(np.mean((m.predict(x_te) - y_te) ** 2)) < mean_mse
               for m in models.values())
    assert pair_mse < main_mse, (pair_mse, main_mse)
    assert pair_mse < ridge_mse
    print("  pairwise tables beat main effects alone on the interaction: True")

    mono = models["monotone_constraints"]
    diffs = np.diff(mono.scores_[0])
    assert np.all(diffs >= -1e-9), diffs.min()
    print(f"  monotone score for x0 non-decreasing (min diff {diffs.min():.4f}):"
          " True")
    rr = models["round_robin"]
    assert float(np.mean((rr.predict(x_te) - y_te) ** 2)) < main_mse + 0.25

    shape0 = mono.shape_functions()[0]
    assert np.allclose(shape0, mono.scores_[0])
    print(f"  shape-function width for x0: {len(shape0)} bins")

    refused = 0
    bad_calls = [
        lambda: EBM("gam"),
        lambda: EBM(n_bins=0),
        lambda: EBM(pair_bins=1),
        lambda: EBM(learning_rate=0.0),
        lambda: EBM(learning_rate=1.5),
        lambda: EBM(cycles=0),
        lambda: EBM(ridge=-1.0),
        lambda: EBM(monotone=(2,)),
        lambda: EBM("monotone_constraints").fit(x_tr, y_tr),
        lambda: EBM("monotone_constraints", monotone=(1, 0)).fit(x_tr, y_tr),
        lambda: EBM().fit(x_tr[0], y_tr),
        lambda: EBM().fit(x_tr, y_tr[:-1]),
        lambda: EBM().fit(np.full_like(x_tr, np.nan), y_tr),
        lambda: EBM().fit(x_tr[:9], y_tr[:9]),
        lambda: EBM().predict(x_te),
        lambda: mono.predict(x_te[:, :2]),
        lambda: mono.predict(np.full_like(x_te, np.inf)),
        lambda: EBM().shape_functions(),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("ebm demo passed")


if __name__ == "__main__":
    main()
