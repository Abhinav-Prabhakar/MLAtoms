"""CatBoost — oblivious trees over ordered categorical statistics.

Chapter:   04-trees-and-ensembles
Companion: catboost.md
Tier 2 · 5 variants: ordered_target_stats, plain, ctr_variants, langevin,
monotone
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ordered_target_stats", "plain", "ctr_variants", "langevin",
            "monotone")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _nonnegative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _pav(values, weights):
    """Weighted pool-adjacent-violators isotonic fit (non-decreasing)."""
    vals = list(values)
    wts = list(weights)
    i = 0
    block_vals = list(vals)
    block_wts = list(wts)
    block_counts = [1] * len(vals)
    while i < len(block_vals) - 1:
        if block_vals[i] > block_vals[i + 1] + 1e-12:
            total_w = block_wts[i] + block_wts[i + 1]
            merged = (block_vals[i] * block_wts[i]
                      + block_vals[i + 1] * block_wts[i + 1]) / total_w
            block_vals[i] = merged
            block_wts[i] = total_w
            block_counts[i] += block_counts[i + 1]
            del block_vals[i + 1], block_wts[i + 1], block_counts[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(vals))
    pos = 0
    for value, count in zip(block_vals, block_counts, strict=True):
        out[pos:pos + count] = value
        pos += count
    return out


class _ObliviousTree:
    """One symmetric tree: the same split at every node of a level."""

    def __init__(self, splits, leaf_values):
        self.splits = splits            # list of (feature, threshold)
        self.leaf_values = leaf_values  # shape (2 ** depth,)

    def leaf_index(self, X):
        idx = np.zeros(X.shape[0], dtype=int)
        for feature, thr in self.splits:
            idx = idx * 2 + (X[:, feature] > thr).astype(int)
        return idx

    def predict(self, X):
        return self.leaf_values[self.leaf_index(X)]


class CatBoost:
    """Gradient boosting of oblivious trees with target-statistics CTRs.

    Categorical columns are replaced before boosting by counter/target
    statistics (CTRs) computed from the target; numeric columns pass
    through. The encoded width is exposed as `n_encoded_features_`.

    Parameters
    ----------
    variant : one of VARIANTS
        `ordered_target_stats` computes each training row's categorical
        mean from earlier rows in a seeded permutation only (the ordered
        CTR that prevents self-leakage); prediction uses full-data stats.
        `plain` uses full-data means everywhere, including training rows
        (leaky, kept as the ablation CatBoost's ordered mode fixes).
        `ctr_variants` emits three ordered CTRs per categorical column:
        smoothed mean, log-count of preceding rows, and preceding target
        standard deviation. `langevin` is ordered boosting plus a Langevin
        (ULA) step sampling each leaf value from its Laplace posterior
        instead of taking the Newton point estimate. `monotone` is ordered
        boosting with `monotone_constraints` enforced by isotonic (PAV)
        projection of leaf values along the constrained feature's chains.
    task : 'classification' (binary) or 'regression'
        Classification optimises log-loss on coded 0/1 targets.
    categorical_features : tuple of int
        Column indices treated as categories (values are matched exactly).
    n_iter : int, default 200
        Boosting rounds.
    depth : int, default 6
        Oblivious tree depth (2 ** depth leaves).
    learning_rate : float, default 0.1
        Shrinkage per round.
    l2_leaf : float, default 3.0
        Leaf denominator regulariser (sum of hessians + l2_leaf).
    ctr_alpha : float, default 10.0
        Prior weight in smoothed CTRs: (sum + alpha * prior) / (count + alpha).
    monotone_constraints : dict {int: int} or None
        Original numeric column -> +1/-1. Only meaningful for `monotone`;
        other variants ignore it (with a warning-free fit).
    seed : int, default 0
        Seed for the CTR permutation and Langevin noise.
    """

    def __init__(
        self,
        variant: str = "ordered_target_stats",
        *,
        task: str = "classification",
        categorical_features: tuple = (),
        n_iter: int = 200,
        depth: int = 6,
        learning_rate: float = 0.1,
        l2_leaf: float = 3.0,
        ctr_alpha: float = 10.0,
        monotone_constraints=None,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        if monotone_constraints is not None:
            if not isinstance(monotone_constraints, dict):
                raise ValueError("monotone_constraints must be a dict "
                                 "{feature: +1/-1} or None")
            for key, val in monotone_constraints.items():
                if not isinstance(key, (int, np.integer)) or isinstance(key, bool):
                    raise ValueError("monotone_constraints keys must be ints")
                if val not in (1, -1):
                    raise ValueError("monotone_constraints values must be +1 or -1")
        self.variant = variant
        self.task = task
        self.categorical_features = tuple(categorical_features)
        for j in self.categorical_features:
            if not isinstance(j, (int, np.integer)) or isinstance(j, bool):
                raise ValueError("categorical_features must be integers")
        self.n_iter = _positive_int(n_iter, "n_iter")
        self.depth = _positive_int(depth, "depth")
        if self.depth > 12:
            raise ValueError("depth must be at most 12")
        self.learning_rate = _positive_float(learning_rate, "learning_rate")
        self.l2_leaf = _nonnegative_float(l2_leaf, "l2_leaf")
        self.ctr_alpha = _positive_float(ctr_alpha, "ctr_alpha")
        self.monotone_constraints = monotone_constraints
        self.seed = _seed(seed)
        self.trees_: list[_ObliviousTree] = []
        self.classes_: np.ndarray | None = None
        self.init_: float = 0.0
        self.n_features_: int | None = None
        self.n_encoded_features_: int | None = None
        self.train_encoding_: np.ndarray | None = None
        self._cat_maps = None
        self._full_stats = None
        self._enc_of_original = None
        self._widths = None

    # -- encoding ----------------------------------------------------------- #
    def _encode_fit(self, X, target, rng):
        n, d = X.shape
        self._cat_maps = []
        self._full_stats = []
        self._enc_of_original = {}
        self._widths = {}
        prior = float(np.mean(target))
        order = rng.permutation(n)
        position = np.empty(n, dtype=int)
        position[order] = np.arange(n)
        n_ctr = 3 if self.variant == "ctr_variants" else 1
        blocks = []
        col = 0
        for j in range(d):
            self._enc_of_original[j] = col
            if j not in self.categorical_features:
                blocks.append(X[:, [j]])
                self._widths[j] = 1
                col += 1
                continue
            values, codes = np.unique(X[:, j], return_inverse=True)
            self._cat_maps.append((j, values, codes))
            counts = np.bincount(codes).astype(float)
            sums = np.bincount(codes, weights=target)
            sums_sq = np.bincount(codes, weights=target * target)
            mean_full = (sums + self.ctr_alpha * prior) / (counts + self.ctr_alpha)
            self._full_stats.append((mean_full, counts, sums, sums_sq, prior))
            encoded = np.zeros((n, n_ctr))
            if self.variant == "plain":
                encoded[:, 0] = mean_full[codes]
                if n_ctr > 1:
                    encoded[:, 1] = np.log1p(counts[codes])
                    safe_counts = np.maximum(counts, 1)
                    var_full = np.maximum(
                        sums_sq / safe_counts - (sums / safe_counts) ** 2, 0.0)
                    encoded[:, 2] = np.sqrt(var_full)[codes]
            else:
                # Ordered: cumulative stats over preceding permutation rows.
                run_count = np.zeros(values.size)
                run_sum = np.zeros(values.size)
                run_sq = np.zeros(values.size)
                for idx in order:
                    code = codes[idx]
                    cnt = run_count[code]
                    encoded[idx, 0] = (run_sum[code] + self.ctr_alpha * prior) / (
                        cnt + self.ctr_alpha)
                    if n_ctr > 1:
                        encoded[idx, 1] = np.log1p(cnt)
                        mean_run = run_sum[code] / cnt if cnt > 0 else prior
                        var_run = (run_sq[code] / cnt - mean_run ** 2
                                   if cnt > 0 else 0.0)
                        encoded[idx, 2] = float(np.sqrt(max(var_run, 0.0)))
                    run_count[code] += 1.0
                    run_sum[code] += target[idx]
                    run_sq[code] += target[idx] ** 2
            blocks.append(encoded)
            self._widths[j] = n_ctr
            col += n_ctr
        self.n_encoded_features_ = col
        return np.hstack(blocks) if blocks else np.zeros((n, 0))

    def _encode_predict(self, X):
        n, d = X.shape
        blocks = []
        stats_iter = iter(self._full_stats)
        for j in range(d):
            if j not in self.categorical_features:
                blocks.append(X[:, [j]])
                continue
            _col, values, _codes = next(
                pair for pair in self._cat_maps if pair[0] == j)
            mean_full, counts, sums, sums_sq, prior = next(stats_iter)
            pos = np.searchsorted(values, X[:, j])
            pos_clip = np.clip(pos, 0, values.size - 1)
            known = (pos < values.size) & (values[pos_clip] == X[:, j])
            n_ctr = self._widths[j]
            encoded = np.zeros((n, n_ctr))
            encoded[:, 0] = np.where(known, mean_full[pos_clip], prior)
            if n_ctr > 1:
                cnt = np.where(known, counts[pos_clip], 0.0)
                encoded[:, 1] = np.log1p(cnt)
                cat_mean = np.where(known, sums[pos_clip] / np.maximum(cnt, 1), prior)
                cat_var = np.where(
                    known,
                    np.maximum(sums_sq[pos_clip] / np.maximum(cnt, 1)
                               - cat_mean ** 2, 0.0), 0.0)
                encoded[:, 2] = np.sqrt(cat_var)
            blocks.append(encoded)
        return np.hstack(blocks) if blocks else np.zeros((n, 0))

    # -- oblivious boosting --------------------------------------------------- #
    def _fit_tree(self, Z, grad, hess):
        n, width = Z.shape
        leaf_id = np.zeros(n, dtype=int)
        splits = []
        thresholds_per_feature = []
        for feature in range(width):
            qs = np.quantile(Z[:, feature], np.linspace(0.02, 0.98, 25))
            thresholds_per_feature.append(np.unique(qs))
        lam = self.l2_leaf
        for _level in range(self.depth):
            g_by_cell = np.bincount(leaf_id, weights=grad)
            h_by_cell = np.bincount(leaf_id, weights=hess)
            current = float(np.sum(g_by_cell ** 2 / (h_by_cell + lam)))
            best_gain, best_split = 0.0, None
            n_cells = leaf_id.max() + 1 if n else 1
            for feature in range(width):
                col = Z[:, feature]
                for thr in thresholds_per_feature[feature]:
                    side = (col > thr).astype(int)
                    new_id = leaf_id * 2 + side
                    g_new = np.bincount(new_id, weights=grad,
                                        minlength=2 * n_cells)
                    h_new = np.bincount(new_id, weights=hess,
                                        minlength=2 * n_cells)
                    gain = float(np.sum(g_new ** 2 / (h_new + lam))) - current
                    if gain > best_gain:
                        best_gain, best_split = gain, (feature, float(thr))
            if best_split is None:
                break
            feature, thr = best_split
            splits.append(best_split)
            leaf_id = leaf_id * 2 + (Z[:, feature] > thr).astype(int)
        n_leaves = 2 ** len(splits)
        g_leaf = np.bincount(leaf_id, weights=grad, minlength=n_leaves)
        h_leaf = np.bincount(leaf_id, weights=hess, minlength=n_leaves)
        counts = np.bincount(leaf_id, minlength=n_leaves).astype(float)
        values = -g_leaf / (h_leaf + lam)
        if self.variant == "langevin":
            values = self._langevin_values(values, -g_leaf, h_leaf, counts)
        if self.variant == "monotone" and self.monotone_constraints:
            values = self._project_monotone(values, splits, counts)
        return _ObliviousTree(splits, values)

    def _langevin_values(self, values, grad_sums, hess_sums, counts):
        """ULA sampling of leaf values from their Laplace posterior."""
        rng = self._rng_langevin
        kappa = hess_sums + self.l2_leaf
        kappa = np.maximum(kappa, 1e-9)
        mu = values.copy()
        noise_sd = np.sqrt(0.3 / kappa)
        v = mu + noise_sd * rng.normal(size=kappa.shape)
        for _step in range(5):
            drift = 0.5 * (0.3 / kappa) * kappa * (mu - v)
            v = v + drift + np.sqrt(0.3 / kappa) * rng.normal(size=kappa.shape)
        return v

    def _project_monotone(self, values, splits, counts):
        out = values.copy()
        for original, sign in self.monotone_constraints.items():
            enc = self._enc_of_original.get(original)
            if enc is None:
                continue
            levels = [i for i, (f, _t) in enumerate(splits) if f == enc]
            if not levels:
                continue
            depth = len(splits)
            n_leaves = 2 ** depth
            # Chains: leaves sharing every non-constrained level's bit.
            free_bits = [i for i in range(depth) if i not in levels]
            chains = {}
            for leaf in range(n_leaves):
                bits = [(leaf >> (depth - 1 - i)) & 1 for i in range(depth)]
                key = tuple(bits[i] for i in free_bits)
                lower = -np.inf
                upper = np.inf
                for lv in levels:
                    thr = splits[lv][1]
                    if bits[lv] == 0:
                        upper = min(upper, thr)
                    else:
                        lower = max(lower, thr)
                chains.setdefault(key, []).append(((lower, upper), leaf))
            adjusted = out.copy()
            for chain in chains.values():
                chain.sort(key=lambda item: item[0])
                idxs = [leaf for _bounds, leaf in chain]
                chain_vals = out[idxs] * sign
                chain_w = np.maximum(counts[idxs], 1e-9)
                chain_vals = _pav(chain_vals, chain_w)
                adjusted[idxs] = chain_vals * sign
            out = adjusted
        return out

    # -- fit / predict -------------------------------------------------------- #
    def fit(self, X, y):
        """Fit on X (n, d) finite; y (n,) binary labels or floats."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 1:
            raise ValueError("need at least one training sample")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite; encode NaNs as a category first")
        for j in self.categorical_features:
            if j < 0 or j >= X.shape[1]:
                raise ValueError("categorical_features index out of range")
        if self.monotone_constraints:
            for j in self.monotone_constraints:
                if j in self.categorical_features:
                    raise ValueError(
                        "monotone constraints apply to numeric features; "
                        f"column {j} is categorical")
                if j < 0 or j >= X.shape[1]:
                    raise ValueError("monotone_constraints index out of range")
        self.n_features_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self._rng_langevin = np.random.default_rng(self.seed + 7919)
        if self.task == "classification":
            self.classes_, y_code = np.unique(y, return_inverse=True)
            if self.classes_.size != 2:
                raise ValueError("classification is binary in this atom")
            target = y_code.astype(float)
            p = float(np.clip(target.mean(), 1e-6, 1 - 1e-6))
            self.init_ = float(np.log(p / (1.0 - p)))
        else:
            self.classes_ = None
            target = y.astype(float)
            self.init_ = float(target.mean())
        Z = self._encode_fit(X, target, rng)
        self.train_encoding_ = Z
        scores = np.full(X.shape[0], self.init_)
        self.trees_ = []
        for _round in range(self.n_iter):
            if self.task == "classification":
                probs = _sigmoid(scores)
                grad = probs - target
                hess = np.maximum(probs * (1.0 - probs), 1e-9)
            else:
                grad = scores - target
                hess = np.ones_like(target)
            tree = self._fit_tree(Z, grad, hess)
            scores += self.learning_rate * tree.predict(Z)
            self.trees_.append(tree)
        return self

    def _check_fitted(self):
        if self.n_features_ is None:
            raise RuntimeError("call fit before predicting")

    def _raw_scores(self, X):
        X = self._check_X(X)
        Z = self._encode_predict(X)
        scores = np.full(X.shape[0], self.init_)
        for tree in self.trees_:
            scores += self.learning_rate * tree.predict(Z)
        return scores

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        return X

    def predict_proba(self, X):
        """Positive-class probabilities (classification only), shape (n, 2)."""
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        p1 = _sigmoid(self._raw_scores(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        """Predicted labels (classification) or values (regression)."""
        scores = self._raw_scores(X)
        if self.task == "classification":
            return np.where(scores >= 0.0, self.classes_[1], self.classes_[0])
        return scores

    def score(self, X, y):
        """Accuracy (classification) or R^2 (regression)."""
        y = np.asarray(y)
        pred = self.predict(X)
        if self.task == "classification":
            return float(np.mean(pred == y))
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / max(ss_tot, 1e-12)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n = 300

    # --- categorical regression: category means plus a numeric slope ---
    cat_means = np.array([-1.5, -0.5, 0.0, 0.8, 2.0])
    cat = rng.integers(0, 5, size=n)
    x_num = rng.normal(size=n)
    X = np.column_stack([cat.astype(float), x_num])
    y = cat_means[cat] + 0.5 * x_num + rng.normal(0.0, 0.3, size=n)
    Xt_cat = rng.integers(0, 5, size=500)
    Xt_num = rng.normal(size=500)
    Xt = np.column_stack([Xt_cat.astype(float), Xt_num])
    yt = cat_means[Xt_cat] + 0.5 * Xt_num + rng.normal(0.0, 0.3, size=500)

    ordered = CatBoost("ordered_target_stats", task="regression",
                       categorical_features=(0,), n_iter=60, depth=4,
                       learning_rate=0.3, seed=1).fit(X, y)
    plain = CatBoost("plain", task="regression", categorical_features=(0,),
                     n_iter=60, depth=4, learning_rate=0.3, seed=1).fit(X, y)
    r2_o = ordered.score(Xt, yt)
    r2_p = plain.score(Xt, yt)
    print(f"catboost: ordered CTR test R^2 {r2_o:.3f} vs plain {r2_p:.3f}")
    assert r2_o > 0.7 and r2_p > 0.5, (r2_o, r2_p)
    # Plain training encodings are exactly the full category means (leaky):
    cat0 = cat == 2
    smoothed = (y[cat0].sum() + 10.0 * y.mean()) / (cat0.sum() + 10.0)
    plain_enc = plain.train_encoding_[cat0, 0]
    assert np.allclose(plain_enc, smoothed), (plain_enc[:3], smoothed)
    ordered_enc = ordered.train_encoding_[cat0, 0]
    assert not np.allclose(ordered_enc, smoothed)
    assert ordered_enc.std() > 0.01  # ordered values vary within a category
    print(f"catboost: plain CTR == full category mean {smoothed:.3f} for every "
          f"row; ordered CTR within-category sd {ordered_enc.std():.3f}")

    # --- ctr_variants emits three statistics per categorical column ---
    ctrv = CatBoost("ctr_variants", task="regression",
                    categorical_features=(0,), n_iter=60, depth=4,
                    learning_rate=0.3, seed=1).fit(X, y)
    assert ctrv.n_encoded_features_ == 4  # 3 CTRs + 1 numeric
    assert ctrv.train_encoding_.shape == (n, 4)
    r2_c = ctrv.score(Xt, yt)
    print(f"catboost: ctr_variants test R^2 {r2_c:.3f} "
          f"(encoded width {ctrv.n_encoded_features_})")
    assert r2_c > 0.7, r2_c

    # --- langevin: seeded noise in the leaf values ---
    lang1 = CatBoost("langevin", task="regression", categorical_features=(0,),
                     n_iter=60, depth=4, learning_rate=0.3, seed=5).fit(X, y)
    lang2 = CatBoost("langevin", task="regression", categorical_features=(0,),
                     n_iter=60, depth=4, learning_rate=0.3, seed=6).fit(X, y)
    lang1b = CatBoost("langevin", task="regression", categorical_features=(0,),
                      n_iter=60, depth=4, learning_rate=0.3, seed=5).fit(X, y)
    r2_l = lang1.score(Xt, yt)
    print(f"catboost: langevin test R^2 {r2_l:.3f}")
    assert r2_l > 0.5, r2_l
    assert np.allclose(lang1.predict(Xt), lang1b.predict(Xt))
    assert not np.allclose(lang1.predict(Xt), lang2.predict(Xt))
    print("catboost: langevin same-seed identical, different-seed differs: True")

    # --- monotone: predictions non-decreasing in x0 on a grid ---
    Xm = rng.uniform(-2.0, 2.0, size=(n, 3))
    ym = 1.5 * Xm[:, 0] + np.sin(Xm[:, 1]) + 0.3 * Xm[:, 2] ** 2
    ym = ym + rng.normal(0.0, 0.15, size=n)
    mono = CatBoost("monotone", task="regression", n_iter=80, depth=4,
                    learning_rate=0.3, monotone_constraints={0: 1},
                    seed=3).fit(Xm, ym)
    grid = np.linspace(-2.0, 2.0, 25)
    base = np.tile(np.array([0.0, 0.4, -0.7]), (grid.size, 1))
    base[:, 0] = grid
    grid_pred = mono.predict(base)
    diffs = np.diff(grid_pred)
    print(f"catboost: monotone grid min step {diffs.min():.2e} "
          f"(x0 sweep at x1=0.4, x2=-0.7)")
    assert diffs.min() >= -1e-9, diffs.min()
    r2_m = mono.score(Xm, ym)
    assert r2_m > 0.8, r2_m
    print(f"catboost: monotone train R^2 {r2_m:.3f}")

    # --- classification smoke test ---
    yc = (cat_means[cat] + x_num > 0).astype(int)
    yct = (cat_means[Xt_cat] + Xt_num > 0).astype(int)
    clf = CatBoost("ordered_target_stats", task="classification",
                   categorical_features=(0,), n_iter=80, depth=4,
                   learning_rate=0.3, seed=4).fit(X, yc)
    acc = float(np.mean(clf.predict(Xt) == yct))
    print(f"catboost: classification test acc {acc:.3f}")
    assert acc > 0.8, acc

    refused = 0
    bad_calls = [
        lambda: CatBoost("ordered"),
        lambda: CatBoost(task="ranking"),
        lambda: CatBoost(n_iter=0),
        lambda: CatBoost(depth=0),
        lambda: CatBoost(depth=13),
        lambda: CatBoost(learning_rate=0.0),
        lambda: CatBoost(l2_leaf=-1.0),
        lambda: CatBoost(ctr_alpha=0.0),
        lambda: CatBoost(monotone_constraints={0: 2}),
        lambda: CatBoost(monotone_constraints={"0": 1}),
        lambda: CatBoost(categorical_features=("a",)),
        lambda: CatBoost(seed=-1),
        lambda: CatBoost().fit(X, y[:4]),
        lambda: CatBoost(categorical_features=(9,)).fit(X, y),
        lambda: CatBoost("monotone", task="regression",
                         categorical_features=(0,),
                         monotone_constraints={0: 1}).fit(X, y),
        lambda: CatBoost().fit(X, np.zeros(n, dtype=int)),
        lambda: CatBoost().predict(X),
        lambda: ordered.predict_proba(X),
        lambda: clf.predict(Xt[:, :1]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"catboost: malformed calls refused {refused}/{len(bad_calls)}")
    print("catboost demo passed")


if __name__ == "__main__":
    main()
