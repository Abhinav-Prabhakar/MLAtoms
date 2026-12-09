"""C4.5 — information gain, gain ratio, fractional missing values, pruning.

Chapter:   04-trees-and-ensembles
Companion: c45.md
Tier 2 · 5 variants: entropy, gain_ratio, missing_values, pruning,
continuous_splits
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("entropy", "gain_ratio", "missing_values", "pruning",
            "continuous_splits")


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


def _unit_interval(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
    return number


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _entropy_from_counts(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0.0:
        return 0.0
    p = counts[counts > 0.0] / total
    return float(-(p * np.log2(p)).sum())


class C45:
    """A C4.5 decision tree for classification.

    Discrete features (at most `max_discrete` distinct observed values) split
    multiway under every variant except `continuous_splits`, which treats all
    features as numeric and splits binary. Continuous features always split
    binary at the midpoint threshold with the best weighted entropy.

    Parameters
    ----------
    variant : one of VARIANTS
        `entropy` maximises information gain. `gain_ratio` maximises gain
        divided by split information. `missing_values` distributes samples
        with a missing split feature fractionally across children in
        proportion to the observed counts (and blends predictions the same
        way); the other variants drop such samples while training the split
        and route a missing value to the largest child at prediction time.
        `pruning` applies C4.5 pessimistic pruning after growth.
        `continuous_splits` restricts every split to a binary threshold.
    max_depth : int or None, default None
        Maximum depth (root is depth 0); None grows until the stopping rules.
    min_samples_split : float, default 2.0
        Minimum weighted samples in a node to consider a split. Weighted
        because the `missing_values` variant creates fractional samples.
    min_samples_leaf : float, default 1.0
        Minimum weighted samples per child.
    max_discrete : int, default 10
        Features with at most this many distinct values split multiway.
    confidence : float, default 0.25
        Pessimistic-pruning confidence factor in (0, 1); the z-score behind
        it is Phi^{-1}(1 - confidence) clipped to [0, 1].
    max_thresholds : int, default 64
        Candidate thresholds per continuous feature; larger sets are
        thinned to evenly spaced midpoints.
    seed : int, default 0
        Stored for interface parity; growth here is deterministic.
    """

    def __init__(
        self,
        variant: str = "entropy",
        *,
        max_depth: int | None = None,
        min_samples_split: float = 2.0,
        min_samples_leaf: float = 1.0,
        max_discrete: int = 10,
        confidence: float = 0.25,
        max_thresholds: int = 64,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        if max_depth is not None:
            max_depth = _positive_int(max_depth, "max_depth")
        self.max_depth = max_depth
        self.min_samples_split = _positive_float(
            min_samples_split, "min_samples_split")
        self.min_samples_leaf = _positive_float(
            min_samples_leaf, "min_samples_leaf")
        self.max_discrete = _positive_int(max_discrete, "max_discrete")
        self.confidence = _unit_interval(confidence, "confidence")
        self.max_thresholds = _positive_int(max_thresholds, "max_thresholds")
        self.seed = _seed(seed)
        self.root_: dict | None = None
        self.classes_: np.ndarray | None = None

    # -- split scoring ---------------------------------------------------- #
    def _score(self, parent_counts, child_counts, n_known, n_total):
        """(entropy gain, gain ratio); missing variant scales the gain."""
        parent = _entropy_from_counts(parent_counts)
        weighted = 0.0
        split_info = 0.0
        for counts in child_counts:
            total = counts.sum()
            if total <= 0.0:
                continue
            frac = total / n_known
            weighted += frac * _entropy_from_counts(counts)
            split_info -= frac * np.log2(frac)
        gain = parent - weighted
        if self.variant == "missing_values":
            gain *= n_known / n_total
        ratio = gain / split_info if split_info > 1e-12 else -np.inf
        return gain, ratio

    def _best_binary(self, col, y, w, known, j):
        values = col[known]
        order = np.argsort(values, kind="mergesort")
        values = values[order]
        y_sorted = y[known][order]
        w_sorted = w[known][order]
        cut = np.nonzero(values[1:] > values[:-1])[0]
        if cut.size == 0:
            return None
        if cut.size > self.max_thresholds:
            pick = np.linspace(0, cut.size - 1, self.max_thresholds)
            cut = cut[np.unique(np.round(pick).astype(int))]
        counts = np.zeros((y_sorted.size, self.n_classes_))
        counts[np.arange(y_sorted.size), y_sorted] = w_sorted
        cum = np.cumsum(counts, axis=0)
        left_counts = cum[cut]
        left_w = left_counts.sum(axis=1)
        right_counts = cum[-1][None, :] - left_counts
        right_w = right_counts.sum(axis=1)
        ok = (left_w >= self.min_samples_leaf) & (right_w >= self.min_samples_leaf)
        if not ok.any():
            return None
        parent_counts = cum[-1]
        scored = []
        for k in np.nonzero(ok)[0]:
            gain, ratio = self._score(
                parent_counts, [left_counts[k], right_counts[k]],
                float(w[known].sum()), float(w.sum()))
            scored.append({"feature": j, "gain": float(gain),
                           "ratio": float(ratio), "k": int(k)})
        if not scored:
            return None
        if self.variant == "gain_ratio":
            gains = np.array([c["gain"] for c in scored])
            eligible = [c for c in scored if c["gain"] >= gains.mean()]
            cand = max(eligible or scored, key=lambda c: c["ratio"])
        else:
            cand = max(scored, key=lambda c: c["gain"])
        threshold = 0.5 * (values[cut[cand["k"]]] + values[cut[cand["k"]] + 1])
        return {"feature": j, "threshold": float(threshold),
                "gain": cand["gain"], "ratio": cand["ratio"],
                "values": None}

    def _best_multiway(self, col, y, w, known, j):
        values = np.unique(col[known])
        if values.size < 2:
            return None
        child_counts = []
        for value in values:
            mask = known & (col == value)
            if w[mask].sum() < self.min_samples_leaf:
                return None
            counts = np.bincount(y[mask], weights=w[mask],
                                 minlength=self.n_classes_)
            child_counts.append(counts)
        parent_counts = sum(child_counts)
        gain, ratio = self._score(parent_counts, child_counts,
                                  float(w[known].sum()), float(w.sum()))
        return {"feature": j, "threshold": None, "gain": float(gain),
                "ratio": float(ratio), "values": values}

    def _best_split(self, X, y, w):
        candidates = []
        for j in range(X.shape[1]):
            col = X[:, j]
            known = ~np.isnan(col)
            if w[known].sum() < 2.0 * self.min_samples_leaf:
                continue
            n_discrete = np.unique(col[known]).size
            if self.variant == "continuous_splits" or n_discrete > self.max_discrete:
                cand = self._best_binary(col, y, w, known, j)
            else:
                cand = self._best_multiway(col, y, w, known, j)
            if cand is not None:
                candidates.append(cand)
        if not candidates:
            return None
        if self.variant == "gain_ratio":
            # Quinlan's guard: ratio only among above-average-gain splits,
            # else peeling off one sample wins on a near-zero split info.
            gains = np.array([c["gain"] for c in candidates])
            eligible = [c for c in candidates if c["gain"] >= gains.mean()]
            pool = eligible if eligible else candidates
            return max(pool, key=lambda c: c["ratio"])
        return max(candidates, key=lambda c: c["gain"])

    # -- growth ----------------------------------------------------------- #
    def _leaf(self, y, w):
        counts = np.bincount(y, weights=w, minlength=self.n_classes_)
        total = counts.sum()
        proba = counts / total if total > 0 else counts
        return {"leaf": True, "n": float(total), "counts": counts,
                "proba": proba, "value": int(np.argmax(counts))}

    def _grow(self, X, y, w, depth):
        node = self._leaf(y, w)
        if (node["n"] < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)
                or node["proba"].max() >= 1.0 - 1e-12):
            return node
        split = self._best_split(X, y, w)
        if split is None or split["gain"] <= 1e-12:
            return node
        j = split["feature"]
        col = X[:, j]
        known = ~np.isnan(col)
        node.update({"leaf": False, "feature": j,
                     "threshold": split["threshold"],
                     "values": split["values"], "gain": split["gain"],
                     "children": []})
        if split["threshold"] is not None:
            groups = [known & (col <= split["threshold"]),
                      known & (col > split["threshold"])]
        else:
            groups = [known & (col == v) for v in split["values"]]
        missing_idx = np.nonzero(~known)[0]
        observed_w = [float(w[g].sum()) for g in groups]
        total_known = sum(observed_w)
        for group, obs_w in zip(groups, observed_w, strict=True):
            idx = list(np.nonzero(group)[0])
            weights = list(w[group])
            if self.variant == "missing_values" and missing_idx.size and total_known:
                frac = obs_w / total_known
                idx.extend(missing_idx.tolist())
                weights.extend((w[missing_idx] * frac).tolist())
            idx = np.asarray(idx, dtype=int)
            weights = np.asarray(weights, dtype=float)
            child = self._grow(X[idx], y[idx], weights, depth + 1)
            node["children"].append(child)
        return node

    # -- pessimistic pruning ---------------------------------------------- #
    def _z_score(self) -> float:
        # z for confidence factor c: Phi^{-1}(1 - c), crude rational approx.
        c = 1.0 - self.confidence
        if c <= 0.5:
            return 0.0
        t = float(np.sqrt(-2.0 * np.log(1.0 - c)))
        z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (
            1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t ** 3)
        return float(min(max(z, 0.0), 3.0))

    def _est_errors(self, node) -> float:
        """Pessimistic error estimate of a leaf (C4.5, Quinlan 1993)."""
        n = max(node["n"], 1e-9)
        f = 1.0 - node["proba"].max()
        z = self._z_score()
        z2 = z * z
        inner = f / n - f * f / n + z2 / (4.0 * n * n)
        upper = f + z2 / (2.0 * n) + z * float(np.sqrt(max(inner, 0.0)))
        return float(n * upper / (1.0 + z2 / n))

    def _subtree_errors(self, node) -> float:
        if node["leaf"]:
            return self._est_errors(node)
        return sum(self._subtree_errors(c) for c in node["children"])

    def _prune(self, node):
        if node["leaf"]:
            return node
        node["children"] = [self._prune(c) for c in node["children"]]
        if self._est_errors(node) <= self._subtree_errors(node):
            return {"leaf": True, "n": node["n"], "counts": node["counts"],
                    "proba": node["proba"], "value": node["value"]}
        return node

    # -- fit / predict ---------------------------------------------------- #
    def fit(self, X, y):
        """Fit on X (n, d) float with NaN for missing, y (n,) class labels."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 1:
            raise ValueError("need at least one training sample")
        self.classes_, y_code = np.unique(y, return_inverse=True)
        self.n_classes_ = int(self.classes_.size)
        if self.n_classes_ < 2:
            raise ValueError("C4.5 needs at least two classes")
        self.n_features_ = X.shape[1]
        w = np.ones(X.shape[0])
        self.root_ = self._grow(X, y_code, w, 0)
        if self.variant == "pruning":
            self.root_ = self._prune(self.root_)
        return self

    def _check_fitted(self):
        if self.root_ is None:
            raise RuntimeError("call fit before predicting")

    def _proba_one(self, node, x):
        if node["leaf"]:
            return node["proba"]
        value = x[node["feature"]]
        if np.isnan(value):
            if self.variant == "missing_values":
                total = sum(c["n"] for c in node["children"])
                out = np.zeros(self.n_classes_)
                for child in node["children"]:
                    out += (child["n"] / total) * self._proba_one(child, x)
                return out
            biggest = max(node["children"], key=lambda c: c["n"])
            return self._proba_one(biggest, x)
        if node["threshold"] is not None:
            side = 0 if value <= node["threshold"] else 1
            return self._proba_one(node["children"][side], x)
        for child, split_value in zip(node["children"], node["values"],
                                     strict=True):
            if value == split_value:
                return self._proba_one(child, x)
        biggest = max(node["children"], key=lambda c: c["n"])
        return self._proba_one(biggest, x)

    def predict_proba(self, X):
        """Class probabilities, shape (n, n_classes)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        return np.array([self._proba_one(self.root_, row) for row in X])

    def predict(self, X):
        """Predicted class labels, shape (n,)."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def n_leaves_(self) -> int:
        def count(node):
            if node["leaf"]:
                return 1
            return sum(count(c) for c in node["children"])
        self._check_fitted()
        return count(self.root_)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n = 400

    # --- XOR: every criterion must recover all four quadrants ---
    X = rng.normal(size=(n, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    for variant in ("entropy", "gain_ratio", "continuous_splits"):
        tree = C45(variant).fit(X, y)
        acc = float(np.mean(tree.predict(X) == y))
        assert acc > 0.97, (variant, acc)
        print(f"c45: XOR {variant:18s} train acc {acc:.3f} "
              f"({tree.n_leaves_} leaves)")

    # --- discrete multiway vs binary thresholds on the same data ---
    cat = rng.integers(0, 4, size=n).astype(float)
    yd = np.isin(cat, [1, 3]).astype(int)
    yd[rng.random(n) < 0.05] ^= 1
    Xd = np.column_stack([cat, rng.normal(size=n)])
    multi = C45("entropy").fit(Xd, yd)
    binary = C45("continuous_splits").fit(Xd, yd)
    assert multi.root_["values"] is not None and multi.root_["threshold"] is None
    assert len(multi.root_["children"]) == 4
    assert binary.root_["threshold"] is not None
    assert len(binary.root_["children"]) == 2
    acc_m = float(np.mean(multi.predict(Xd) == yd))
    acc_b = float(np.mean(binary.predict(Xd) == yd))
    assert acc_m > 0.9 and acc_b > 0.85, (acc_m, acc_b)
    print(f"c45: discrete root has {len(multi.root_['children'])} children "
          f"(acc {acc_m:.3f}) vs binary root (acc {acc_b:.3f})")

    # --- missing values: fractional routing beats dropping ---
    Xm = X.copy()
    mask = rng.random(n) < 0.25
    Xm[mask, 0] = np.nan
    frac = C45("missing_values", max_depth=5).fit(Xm, y)
    drop = C45("entropy", max_depth=5).fit(Xm, y)
    acc_f = float(np.mean(frac.predict(Xm) == y))
    acc_d = float(np.mean(drop.predict(Xm) == y))
    assert acc_f > 0.85, acc_f
    assert acc_f >= acc_d, (acc_f, acc_d)
    X_test_missing = X.copy()
    X_test_missing[:, 0] = np.nan
    test_f = float(np.mean(frac.predict(X_test_missing) == y))
    print(f"c45: 25% missing x0 train acc fractional {acc_f:.3f} vs "
          f"dropped {acc_d:.3f}; all-missing acc {test_f:.3f}")

    # --- pessimistic pruning removes noise leaves ---
    Xn = rng.normal(size=(n, 3))
    yn = (Xn[:, 0] > 0).astype(int)
    yn[rng.random(n) < 0.25] ^= 1
    Xt = rng.normal(size=(1000, 3))
    yt = (Xt[:, 0] > 0).astype(int)
    full = C45("entropy", max_depth=8).fit(Xn, yn)
    pruned = C45("pruning", max_depth=8).fit(Xn, yn)
    assert pruned.n_leaves_ < full.n_leaves_, (pruned.n_leaves_, full.n_leaves_)
    err_full = 1.0 - float(np.mean(full.predict(Xt) == yt))
    err_pruned = 1.0 - float(np.mean(pruned.predict(Xt) == yt))
    assert err_pruned <= err_full + 0.01, (err_full, err_pruned)
    print(f"c45: pruning leaves {full.n_leaves_} -> {pruned.n_leaves_}, "
          f"test error {err_full:.3f} -> {err_pruned:.3f}")

    # --- determinism + validation ---
    again = C45("entropy").fit(X, y)
    refit = C45("entropy").fit(X, y)
    assert np.array_equal(again.predict_proba(X), refit.predict_proba(X))
    refused = 0
    bad_calls = [
        lambda: C45("id3"),
        lambda: C45(max_depth=0),
        lambda: C45(min_samples_split=0.0),
        lambda: C45(min_samples_leaf=-1.0),
        lambda: C45(max_discrete=0),
        lambda: C45(confidence=1.0),
        lambda: C45(confidence=0.0),
        lambda: C45(max_thresholds=0),
        lambda: C45(seed=-1),
        lambda: C45().fit(X, y[:10]),
        lambda: C45().fit(X, np.zeros(n, dtype=int)),
        lambda: C45().predict(X),
        lambda: C45("entropy").fit(X, y).predict(X[:, :1]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"c45: malformed calls refused {refused}/{len(bad_calls)}")
    print("c45 demo passed")


if __name__ == "__main__":
    main()
