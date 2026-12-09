"""ExtraTrees — randomised thresholds, averaged over many trees.

Chapter:   04-trees-and-ensembles
Companion: extra_trees.md
Tier 2 · 4 variants: classification, regression, max_features,
random_threshold
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = ("classification", "regression", "max_features",
            "random_threshold")
TASKS = ("classification", "regression")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _nonnegative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _resolve_max_features(value, d: int, default) -> int:
    if value is None:
        value = default
    if isinstance(value, str):
        if value == "sqrt":
            return max(1, int(math.sqrt(d)))
        if value == "log2":
            return max(1, int(math.log2(d)) if d > 1 else 1)
        raise ValueError("max_features string must be 'sqrt' or 'log2'")
    if isinstance(value, bool):
        raise ValueError("max_features must be an int, float in (0, 1], "
                         "'sqrt', 'log2' or None")
    if isinstance(value, (int, np.integer)):
        if value < 1:
            raise ValueError("max_features int must be positive")
        return min(int(value), d)
    if isinstance(value, float):
        if not np.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("float max_features must lie in (0, 1]")
        return max(1, int(round(value * d)))
    raise ValueError("max_features must be an int, float in (0, 1], "
                     "'sqrt', 'log2' or None")


class _RandomTree:
    """One extremely randomised tree: random features, random thresholds."""

    def __init__(self, task, criterion, max_depth, min_samples_leaf,
                 n_candidates, rng, first_valid):
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_candidates = n_candidates
        self.rng = rng
        self.first_valid = first_valid

    def _impurity(self, y):
        if self.task == "classification":
            p = np.bincount(y, minlength=self.n_classes) / y.size
            if self.criterion == "entropy":
                p = p[p > 0]
                return float(-(p * np.log2(p)).sum())
            return float(1.0 - (p * p).sum())
        return float(np.var(y))

    def _leaf(self, y):
        node = {"leaf": True, "n": int(y.size)}
        if self.task == "classification":
            counts = np.bincount(y, minlength=self.n_classes).astype(float)
            node["proba"] = counts / counts.sum()
            node["value"] = int(np.argmax(counts))
            node["impurity"] = self._impurity(y)
        else:
            node["value"] = float(np.mean(y))
            node["impurity"] = float(np.var(y))
        return node

    def _candidate(self, X, y, parent_imp):
        d = X.shape[1]
        features = self.rng.choice(d, size=self.n_candidates, replace=False)
        best = None
        for j in features:
            col = X[:, j]
            lo, hi = float(col.min()), float(col.max())
            if hi <= lo:
                continue
            for _attempt in range(4):
                thr = float(self.rng.uniform(lo, hi))
                left = col <= thr
                n_left = int(left.sum())
                n_right = y.size - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                imp = (n_left * self._impurity(y[left])
                       + n_right * self._impurity(y[~left])) / y.size
                gain = parent_imp - imp
                if self.first_valid:
                    return {"feature": int(j), "threshold": thr, "gain": gain}
                if best is None or gain > best["gain"]:
                    best = {"feature": int(j), "threshold": thr, "gain": gain}
                break
        return best

    def _grow(self, X, y, depth):
        node = self._leaf(y)
        if (y.size < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)
                or node["impurity"] <= 1e-12):
            return node
        cand = self._candidate(X, y, node["impurity"])
        if cand is None or cand["gain"] <= 1e-12:
            return node
        j, thr = cand["feature"], cand["threshold"]
        left = X[:, j] <= thr
        node.update({"leaf": False, "feature": j, "threshold": thr,
                     "gain": cand["gain"],
                     "left": self._grow(X[left], y[left], depth + 1),
                     "right": self._grow(X[~left], y[~left], depth + 1)})
        return node

    def fit(self, X, y):
        self.root = self._grow(X, y, 0)
        return self

    def _walk(self, x):
        node = self.root
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] \
                else node["right"]
        return node

    def predict_one(self, x):
        return self._walk(x)["value"]

    def predict_proba_one(self, x):
        return self._walk(x)["proba"]


class ExtraTrees:
    """An extremely randomised trees ensemble (Geurts et al. 2006).

    Parameters
    ----------
    variant : one of VARIANTS
        `classification` uses Gini splits and per-node candidate count
        sqrt(d) by default. `regression` uses variance splits and all
        features by default. `max_features` makes the per-node candidate
        count explicit (sqrt(d) when `max_features` is None). All three
        score K randomly drawn (feature, threshold) splits and keep the
        best. `random_threshold` instead takes the first valid random
        split at each node — no best-of-K scoring — which is the pure
        random end of the spectrum.
    n_estimators : int, default 100
        Number of trees.
    max_depth : int or None, default None
        Tree depth cap; None grows until pure or too small.
    min_samples_leaf : int, default 1
        Minimum samples per leaf; a random split that violates it is
        resampled up to four times before the candidate is abandoned.
    max_features : int, float, 'sqrt', 'log2' or None
        Candidates per node. None resolves per variant as above.
    bootstrap : bool, default False
        ExtraTrees famously trains on the full sample; set True to grow
        each tree on a bootstrap resample.
    seed : int, default 0
        Seed for tree construction and feature draws.
    """

    def __init__(
        self,
        variant: str = "classification",
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features=None,
        bootstrap: bool = False,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.task = "regression" if variant == "regression" else "classification"
        self.criterion = "variance" if self.task == "regression" else "gini"
        self.n_estimators = _positive_int(n_estimators, "n_estimators")
        if max_depth is not None:
            max_depth = _positive_int(max_depth, "max_depth")
        self.max_depth = max_depth
        self.min_samples_leaf = _positive_int(
            min_samples_leaf, "min_samples_leaf")
        if max_features is not None:
            _resolve_max_features(max_features, 2, None)
        self.max_features = max_features
        if not isinstance(bootstrap, (bool, np.bool_)):
            raise ValueError("bootstrap must be a bool")
        self.bootstrap = bool(bootstrap)
        self.seed = _seed(seed)
        self.trees_: list[_RandomTree] = []
        self.classes_: np.ndarray | None = None
        self.max_features_: int | None = None

    def fit(self, X, y):
        """Fit on X (n, d); y (n,) labels, or floats for regression."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 1:
            raise ValueError("need at least one training sample")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite; impute NaNs before fitting")
        n, d = X.shape
        if self.task == "classification":
            self.classes_, y_code = np.unique(y, return_inverse=True)
            if self.classes_.size < 2:
                raise ValueError("classification needs at least two classes")
        else:
            y_code = y.astype(float)
        default = "sqrt" if (self.task == "classification"
                             or self.variant == "max_features") else 1.0
        self.max_features_ = _resolve_max_features(
            self.max_features, d, default)
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for _ in range(self.n_estimators):
            tree_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            tree = _RandomTree(
                self.task, self.criterion, self.max_depth,
                self.min_samples_leaf, self.max_features_, tree_rng,
                first_valid=(self.variant == "random_threshold"))
            tree.n_classes = int(self.classes_.size) if self.classes_ is not None else 0
            if self.bootstrap:
                idx = rng.integers(0, n, size=n)
                tree.fit(X[idx], y_code[idx])
            else:
                tree.fit(X, y_code)
            self.trees_.append(tree)
        self.n_features_ = d
        return self

    def _check_fitted(self):
        if not self.trees_:
            raise RuntimeError("call fit before predicting")

    def predict_proba(self, X):
        """Mean leaf class probabilities, shape (n, n_classes)."""
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        out = np.zeros((X.shape[0], self.classes_.size))
        for tree in self.trees_:
            for i, row in enumerate(X):
                out[i] += tree.predict_proba_one(row)
        return out / len(self.trees_)

    def predict(self, X):
        """Predicted labels (classification) or values (regression)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        if self.task == "regression":
            preds = np.array([[tree.predict_one(row) for row in X]
                              for tree in self.trees_], dtype=float)
            return preds.mean(axis=0)
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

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

    # --- classification: a noisy circle ---
    X = rng.uniform(-1.5, 1.5, size=(n, 4))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 1.0).astype(int)
    y[rng.random(n) < 0.08] ^= 1
    Xt = rng.uniform(-1.5, 1.5, size=(500, 4))
    yt = ((Xt[:, 0] ** 2 + Xt[:, 1] ** 2) > 1.0).astype(int)
    clf = ExtraTrees("classification", n_estimators=80, seed=1).fit(X, y)
    acc = float(np.mean(clf.predict(Xt) == yt))
    assert acc > 0.9, acc
    assert clf.max_features_ == 2, clf.max_features_  # sqrt(4)
    print(f"extra_trees: classification test acc {acc:.3f} "
          f"(K={clf.max_features_} candidates per node)")

    # --- regression: sin + quadratic ---
    def f(values):
        return np.sin(1.5 * values[:, 0]) + 0.5 * values[:, 1] ** 2

    Xr = rng.uniform(-2.0, 2.0, size=(n, 4))
    yr = f(Xr) + rng.normal(0.0, 0.15, size=n)
    Xrt = rng.uniform(-2.0, 2.0, size=(500, 4))
    yrt = f(Xrt) + rng.normal(0.0, 0.15, size=500)
    reg = ExtraTrees("regression", n_estimators=80, seed=2).fit(Xr, yr)
    r2 = reg.score(Xrt, yrt)
    assert r2 > 0.8, r2
    assert reg.max_features_ == 4, reg.max_features_  # all features
    print(f"extra_trees: regression test R^2 {r2:.3f} "
          f"(K={reg.max_features_} candidates per node)")

    # --- max_features: fewer candidates, different (worse) forest ---
    few = ExtraTrees("max_features", n_estimators=80, max_features=1,
                     seed=3).fit(X, y)
    many = ExtraTrees("max_features", n_estimators=80, max_features=4,
                      seed=3).fit(X, y)
    assert few.max_features_ == 1 and many.max_features_ == 4
    acc_few = float(np.mean(few.predict(Xt) == yt))
    acc_many = float(np.mean(many.predict(Xt) == yt))
    assert acc_many > 0.88 and acc_few > 0.8, (acc_few, acc_many)
    assert not np.allclose(few.predict_proba(Xt), many.predict_proba(Xt))
    print(f"extra_trees: max_features=1 acc {acc_few:.3f} vs "
          f"max_features=4 acc {acc_many:.3f}")

    # --- random_threshold: first valid split, no best-of-K scoring ---
    pure = ExtraTrees("random_threshold", n_estimators=120, seed=4).fit(X, y)
    acc_pure = float(np.mean(pure.predict(Xt) == yt))
    assert acc_pure > 0.85, acc_pure
    print(f"extra_trees: random_threshold (first-valid) test acc {acc_pure:.3f}")

    # --- determinism + validation ---
    again = ExtraTrees("classification", n_estimators=10, seed=1).fit(X, y)
    refit = ExtraTrees("classification", n_estimators=10, seed=1).fit(X, y)
    assert np.array_equal(again.predict(Xt), refit.predict(Xt))
    refused = 0
    bad_calls = [
        lambda: ExtraTrees("gini"),
        lambda: ExtraTrees(n_estimators=0),
        lambda: ExtraTrees(max_depth=0),
        lambda: ExtraTrees(min_samples_leaf=0),
        lambda: ExtraTrees(max_features=0),
        lambda: ExtraTrees(max_features=1.5),
        lambda: ExtraTrees(max_features="bogus"),
        lambda: ExtraTrees(bootstrap="yes"),
        lambda: ExtraTrees(seed=-1),
        lambda: ExtraTrees().fit(X, y[:5]),
        lambda: ExtraTrees().fit(np.full_like(X, np.nan), y),
        lambda: ExtraTrees().predict(X),
        lambda: reg.predict_proba(Xr),
        lambda: clf.predict(Xt[:, :2]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"extra_trees: malformed calls refused {refused}/{len(bad_calls)}")
    print("extra_trees demo passed")


if __name__ == "__main__":
    main()
