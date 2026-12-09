"""Feature engineering — encodings and interactions for tabular rows.

Chapter:   19-tabular
Companion: feature_engineering.md
Tier 1 · 6 variants: target_encoding, count_encoding, hashing,
missing_indicator, binning, interactions
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "target_encoding",
    "count_encoding",
    "hashing",
    "interactions",
    "missing_indicator",
    "binning",
)


def _pos_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _nonneg_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _seed_int(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _hash_index(value: float, width: int) -> int:
    """Deterministic multiplicative hash of a category code into [0, width)."""
    code = int(round(float(value))) % (2**31)
    mixed = (code * 2654435761 + 40503) % (2**32)
    return mixed % width


class FeatureEngineering:
    """Encode a mixed numeric/categorical matrix `X` of shape (n, d).

    Categorical columns are integer codes listed in `categorical`; all other
    columns are treated as numeric. `fit(X, y)` learns medians, category
    statistics and bin edges from the training rows only, so `transform`
    never leaks test information through the encoder.

    Parameters
    ----------
    variant : one of VARIANTS
        `target_encoding` replaces each category by a smoothed mean target.
        `count_encoding` replaces it by its training count. `hashing`
        expands it into a hashed one-hot block. `interactions` appends all
        pairwise products of numeric columns. `missing_indicator` appends
        a 0/1 column per input column marking NaN entries. `binning`
        replaces numeric columns by quantile-bin indices.
    categorical : tuple of int
        Indices of categorical columns. May be empty.
    n_bins : int, default 8
        Bins for the `binning` variant.
    hash_dim : int, default 8
        Width of each hashed block for the `hashing` variant.
    smoothing : float, default 10.0
        Pseudo-count pulling target encodings toward the global mean.
    seed : int, default 0
        Unused by the deterministic encodings; kept for API uniformity.

    Notes
    -----
    Output width (`n_output_features_`): `target_encoding` and
    `count_encoding` keep width `d` (categorical columns replaced in
    place); `hashing` gives `(d - len(categorical)) +
    len(categorical) * hash_dim`; `interactions` adds one column per
    numeric pair; `missing_indicator` gives `2 * d`; `binning` keeps
    width `d`. Numeric columns are median-imputed and otherwise passed
    through raw, except under `binning`.
    """

    def __init__(
        self,
        variant: str = "target_encoding",
        *,
        categorical: tuple[int, ...] = (),
        n_bins: int = 8,
        hash_dim: int = 8,
        smoothing: float = 10.0,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(categorical, tuple):
            raise ValueError("categorical must be a tuple of column indices")
        seen = set()
        for index in categorical:
            if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
                raise ValueError("categorical indices must be integers")
            if int(index) < 0:
                raise ValueError("categorical indices must be non-negative")
            if int(index) in seen:
                raise ValueError("categorical indices must be unique")
            seen.add(int(index))
        self.variant = variant
        self.categorical = tuple(int(i) for i in categorical)
        self.n_bins = _pos_int(n_bins, "n_bins")
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        self.hash_dim = _pos_int(hash_dim, "hash_dim")
        self.smoothing = _nonneg_float(smoothing, "smoothing")
        self.seed = _seed_int(seed)
        self._fitted = False

    # -- checks ------------------------------------------------------------ #
    def _check_x(self, x) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if arr.shape[0] < 1:
            raise ValueError("x must have at least one row")
        if self._fitted and arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have {self.n_features_in_} columns")
        if np.any(np.isinf(arr)):
            raise ValueError("x must not contain infinities")
        for index in self.categorical:
            if index >= arr.shape[1]:
                raise ValueError("categorical index out of range")
        cats = arr[:, list(self.categorical)] if self.categorical else None
        if cats is not None and np.any(cats != np.round(cats)):
            raise ValueError("categorical columns must hold integer codes")
        return arr

    def _numeric_cols(self, d: int) -> list[int]:
        cat = set(self.categorical)
        return [j for j in range(d) if j not in cat]

    # -- fit --------------------------------------------------------------- #
    def fit(self, x, y=None) -> FeatureEngineering:
        """Learn medians, category tables and bin edges from `x` (and `y`)."""
        arr = self._check_x(x)
        n, d = arr.shape
        for index in self.categorical:
            if index >= d:
                raise ValueError("categorical index out of range")
        if y is not None:
            labels = np.asarray(y, dtype=float)
            if labels.ndim != 1 or labels.size != n:
                raise ValueError("y must be one-dimensional with one entry per row")
            if not np.all(np.isfinite(labels)):
                raise ValueError("y must be finite")
        if self.variant == "target_encoding" and y is None:
            raise ValueError("target_encoding needs y at fit time")
        medians = np.zeros(d)
        for j in range(d):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            medians[j] = float(np.median(finite)) if finite.size else 0.0
        self.medians_ = medians
        self.n_features_in_ = d
        self.global_mean_ = 0.0
        self.target_tables_: dict[int, dict[int, float]] = {}
        self.count_tables_: dict[int, dict[int, int]] = {}
        if y is not None and self.variant == "target_encoding":
            labels = np.asarray(y, dtype=float)
            self.global_mean_ = float(labels.mean())
            for j in self.categorical:
                table = {}
                for level in np.unique(arr[:, j]):
                    mask = arr[:, j] == level
                    count = int(mask.sum())
                    mean = float(labels[mask].mean())
                    smoothed = (count * mean + self.smoothing * self.global_mean_)
                    smoothed /= count + self.smoothing
                    table[int(level)] = float(smoothed)
                self.target_tables_[j] = table
        for j in self.categorical:
            table = {}
            levels, counts = np.unique(arr[:, j], return_counts=True)
            for level, count in zip(levels, counts, strict=True):
                table[int(level)] = int(count)
            self.count_tables_[j] = table
        self.bin_edges_: dict[int, np.ndarray] = {}
        if self.variant == "binning":
            edges_grid = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
            for j in self._numeric_cols(d):
                col = arr[:, j]
                finite = col[np.isfinite(col)]
                qs = np.quantile(finite, edges_grid) if finite.size else edges_grid
                self.bin_edges_[j] = np.unique(qs)
        num = self._numeric_cols(d)
        if self.variant == "hashing":
            width = len(num) + len(self.categorical) * self.hash_dim
        elif self.variant == "interactions":
            width = d + len(num) * (len(num) - 1) // 2
        elif self.variant == "missing_indicator":
            width = 2 * d
        else:
            width = d
        self.n_output_features_ = int(width)
        self._fitted = True
        return self

    # -- transform --------------------------------------------------------- #
    def transform(self, x) -> np.ndarray:
        """Encode `x` of shape (n, d) into shape (n, n_output_features_)."""
        if not self._fitted:
            raise RuntimeError("call fit before transform")
        arr = self._check_x(x)
        n, d = arr.shape
        num_cols = self._numeric_cols(d)
        imputed = arr.copy()
        if self.variant != "missing_indicator":
            for j in num_cols:
                bad = ~np.isfinite(imputed[:, j])
                imputed[bad, j] = self.medians_[j]
        if self.variant == "missing_indicator":
            indicators = (~np.isfinite(arr)).astype(float)
            filled = np.where(np.isfinite(arr), arr, self.medians_[None, :])
            return np.hstack([filled, indicators])
        if self.variant == "interactions":
            blocks = [imputed]
            if len(num_cols) >= 2:
                pairs = []
                for a_pos in range(len(num_cols)):
                    for b_pos in range(a_pos + 1, len(num_cols)):
                        ja, jb = num_cols[a_pos], num_cols[b_pos]
                        pairs.append((imputed[:, ja] * imputed[:, jb])[:, None])
                blocks.append(np.hstack(pairs))
            return np.hstack(blocks)
        if self.variant == "hashing":
            blocks = [imputed[:, num_cols]] if num_cols else []
            for j in self.categorical:
                block = np.zeros((n, self.hash_dim))
                for row in range(n):
                    block[row, _hash_index(imputed[row, j], self.hash_dim)] = 1.0
                blocks.append(block)
            return np.hstack(blocks) if blocks else np.zeros((n, 0))
        out = imputed.copy()
        if self.variant == "binning":
            for j in num_cols:
                edges = self.bin_edges_[j]
                out[:, j] = np.searchsorted(edges, imputed[:, j]).astype(float)
            for j in self.categorical:
                out[:, j] = imputed[:, j]
            return out
        for j in self.categorical:
            if self.variant == "target_encoding":
                table = self.target_tables_[j]
                out[:, j] = [table.get(int(v), self.global_mean_)
                             for v in imputed[:, j]]
            else:  # count_encoding
                table = self.count_tables_[j]
                out[:, j] = [float(table.get(int(v), 0)) for v in imputed[:, j]]
        return out

    def fit_transform(self, x, y=None) -> np.ndarray:
        """Fit on `x` and return its encoding. Shape (n, n_output_features_)."""
        return self.fit(x, y).transform(x)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _ridge_fit(x: np.ndarray, y: np.ndarray, lam: float = 1.0):
    med = np.array([np.median(c[np.isfinite(c)]) if np.any(np.isfinite(c))
                    else 0.0 for c in x.T])
    x = np.where(np.isfinite(x), x, med[None, :])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    xs = (x - mean) / scale
    design = np.hstack([xs, np.ones((len(xs), 1))])
    penalty = lam * np.eye(design.shape[1])
    penalty[-1, -1] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, coef


def _ridge_predict(model, x: np.ndarray) -> np.ndarray:
    mean, scale, coef = model
    x = np.where(np.isfinite(x), x, mean[None, :])
    xs = (x - mean) / scale
    design = np.hstack([xs, np.ones((len(xs), 1))])
    return design @ coef


def _make_data(n: int, rng: np.random.Generator, missing_bonus: bool = True):
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.integers(0, 4, size=n).astype(float)
    cat_effect = np.array([-1.0, 1.2, -0.4, 0.9])
    step = np.where(x2 > 0.0, 0.8, -0.6)
    y = 1.5 * x0 + 0.9 * x0 * x1 + cat_effect[cat.astype(int)] + step
    missing = rng.random(n) < 0.15
    if missing_bonus:
        y = y + np.where(missing, 1.4, 0.0)
    y = y + rng.normal(0.0, 0.5, size=n)
    x = np.column_stack([x0, x1, x2, cat])
    x_obs = x.copy()
    x_obs[missing, 2] = np.nan
    return x_obs, y, missing


def main() -> None:
    rng = np.random.default_rng(0)
    x, y, missing = _make_data(1200, rng)
    split = 800
    x_tr, y_tr = x[:split], y[:split]
    x_te, y_te = x[split:], y[split:]
    raw = _ridge_fit(x_tr, y_tr)
    raw_mse = float(np.mean((_ridge_predict(raw, x_te) - y_te) ** 2))
    mean_mse = float(np.mean((y_te - y_tr.mean()) ** 2))
    print("feature_engineering. n=800 train, 400 test, 3 numeric + 1 cat")
    print(f"  mean predictor MSE {mean_mse:.3f}   raw-feature ridge MSE {raw_mse:.3f}")

    results = {}
    for variant in VARIANTS:
        eng = FeatureEngineering(variant, categorical=(3,))
        z_tr = eng.fit_transform(x_tr, y_tr)
        z_te = eng.transform(x_te)
        ridge = _ridge_fit(z_tr, y_tr)
        mse = float(np.mean((_ridge_predict(ridge, z_te) - y_te) ** 2))
        results[variant] = (eng, mse, z_te.shape[1])
        print(f"  {variant:18s} width {z_te.shape[1]:2d}  ridge MSE {mse:.3f}")

    assert results["target_encoding"][1] < mean_mse
    assert results["interactions"][1] < raw_mse
    assert results["binning"][1] < mean_mse
    assert results["missing_indicator"][1] < mean_mse

    te_eng = results["target_encoding"][0]
    probe = np.array([[0.5, 0.5, 0.5, 99.0]])
    unseen = te_eng.transform(probe)
    assert abs(float(unseen[0, 3]) - te_eng.global_mean_) < 1e-12
    ce_eng = results["count_encoding"][0]
    assert float(ce_eng.transform(probe)[0, 3]) == 0.0
    print("  unseen category: target -> global mean, count -> 0: True")

    hash_eng, _, _ = results["hashing"]
    batch = hash_eng.transform(x_te[:20])
    block_sums = batch[:, 3:].reshape(20, 1, hash_eng.hash_dim).sum(axis=2)
    assert np.allclose(block_sums, 1.0)
    print(f"  hashing block rows sum to 1: {bool(np.allclose(block_sums, 1))}")

    bin_eng = results["binning"][0]
    binned = bin_eng.transform(x_te)
    assert binned.min() >= 0.0 and binned.max() <= bin_eng.n_bins - 1
    mi_eng, _, _ = results["missing_indicator"]
    mi_out = mi_eng.transform(x_te)
    assert mi_out.shape[1] == 8
    assert np.array_equal(mi_out[:, 4:], (~np.isfinite(x_te)).astype(float))
    print("  binning range and missing-indicator columns exact: True")

    again = FeatureEngineering("binning", categorical=(3,)).fit(x_tr, y_tr)
    assert np.array_equal(again.transform(x_te), binned)
    print("  deterministic refit reproduces the encoding: True")

    refused = 0
    bad_calls = [
        lambda: FeatureEngineering("onehot"),
        lambda: FeatureEngineering(categorical=[3]),
        lambda: FeatureEngineering(categorical=(3, 3)),
        lambda: FeatureEngineering(n_bins=1),
        lambda: FeatureEngineering(hash_dim=0),
        lambda: FeatureEngineering(smoothing=-1.0),
        lambda: FeatureEngineering(seed=-1),
        lambda: FeatureEngineering("binning").transform(x_te),
        lambda: FeatureEngineering("target_encoding", categorical=(3,)).fit(x_tr),
        lambda: FeatureEngineering("binning", categorical=(3,)).fit(x_tr[0], y_tr),
        lambda: FeatureEngineering("binning", categorical=(3,)).fit(
            np.full_like(x_tr, np.inf), y_tr),
        lambda: FeatureEngineering("binning", categorical=(3,)).fit(x_tr, y_tr[:-1]),
        lambda: FeatureEngineering("binning", categorical=(9,)).fit(x_tr, y_tr),
        lambda: mi_eng.transform(np.array([[1.0, 2.0]])),
        lambda: FeatureEngineering("target_encoding", categorical=(3,)).fit(
            x_tr, y_tr).transform(np.array([[0.0, 0.0, 0.0, 1.5]])),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("feature_engineering demo passed")


if __name__ == "__main__":
    main()
