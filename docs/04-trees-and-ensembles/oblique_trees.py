"""Oblique trees — splits along learned linear combinations.

Chapter:   04-trees-and-ensembles
Companion: oblique_trees.md
Tier 3 · 4 variants: random_projection, linear_split, svm_split, pca_split
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("random_projection", "linear_split", "svm_split", "pca_split")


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


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


class ObliqueTree:
    """A single oblique decision tree: every split is ``w . x <= t``.

    Parameters
    ----------
    variant : one of VARIANTS
        `random_projection` tries `n_projections` random unit directions
        per node and keeps the best. `linear_split` uses linear discriminant
        directions (class-vs-rest for classification, ridge coefficients for
        regression). `svm_split` fits a linear SVM (Pegasos subgradient,
        class-vs-rest) per node; classification only. `pca_split` tries the
        node's first two principal components and their two combinations.
        In every case the threshold along the chosen projection is the
        midpoint that maximises impurity decrease, exactly as in CART.
    task : 'classification' or 'regression'
        Defaults to classification.
    max_depth : int or None, default None
        Depth cap (root is depth 0).
    min_samples_split : int, default 2
        Minimum samples in a node to attempt a split.
    min_samples_leaf : int, default 1
        Minimum samples per child for a candidate threshold.
    n_projections : int, default 16
        Random directions per node (`random_projection` only).
    reg : float, default 1e-3
        Ridge added to covariance / SVM systems for stability.
    svm_epochs : int, default 200
        Pegasos passes per node (`svm_split` only).
    seed : int, default 0
        Seed for random projections and SVM shuffling.
    """

    def __init__(
        self,
        variant: str = "linear_split",
        *,
        task: str = "classification",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        n_projections: int = 16,
        reg: float = 1e-3,
        svm_epochs: int = 200,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        if variant == "svm_split" and task != "classification":
            raise ValueError("svm_split is classification only")
        self.variant = variant
        self.task = task
        if max_depth is not None:
            max_depth = _positive_int(max_depth, "max_depth")
        self.max_depth = max_depth
        self.min_samples_split = _positive_int(
            min_samples_split, "min_samples_split")
        self.min_samples_leaf = _positive_int(
            min_samples_leaf, "min_samples_leaf")
        self.n_projections = _positive_int(n_projections, "n_projections")
        self.reg = _positive_float(reg, "reg")
        self.svm_epochs = _positive_int(svm_epochs, "svm_epochs")
        self.seed = _seed(seed)
        self.root_: dict | None = None
        self.classes_: np.ndarray | None = None
        self.n_features_: int | None = None

    # -- impurity and threshold search along one projection --------------- #
    def _impurity(self, y):
        if self.task == "classification":
            p = np.bincount(y, minlength=self.n_classes_) / y.size
            return float(1.0 - (p * p).sum())
        return float(np.var(y))

    def _best_on_projection(self, proj, y):
        order = np.argsort(proj, kind="mergesort")
        sorted_proj = proj[order]
        sorted_y = y[order]
        cut = np.nonzero(sorted_proj[1:] > sorted_proj[:-1])[0]
        if cut.size == 0:
            return None
        parent = self._impurity(y)
        best_gain, best_k = -np.inf, -1
        n = y.size
        for k in cut:
            n_l = k + 1
            n_r = n - n_l
            if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                continue
            gain = parent - (n_l * self._impurity(sorted_y[:k + 1])
                             + n_r * self._impurity(sorted_y[k + 1:])) / n
            if gain > best_gain:
                best_gain, best_k = float(gain), int(k)
        if best_k < 0:
            return None
        thr = 0.5 * (sorted_proj[best_k] + sorted_proj[best_k + 1])
        return float(thr), best_gain

    # -- candidate directions per variant --------------------------------- #
    def _lda_directions(self, X, y):
        directions = []
        d = X.shape[1]
        if self.task == "classification":
            for c in range(self.n_classes_):
                pos = X[y == c]
                neg = X[y != c]
                if pos.shape[0] < 1 or neg.shape[0] < 1:
                    continue
                mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
                centred = np.vstack([pos - pos.mean(axis=0),
                                     neg - neg.mean(axis=0)])
                cov = centred.T @ centred / max(X.shape[0] - 1, 1)
                cov.flat[:: d + 1] += self.reg
                try:
                    direction = np.linalg.solve(cov, mean_diff)
                except np.linalg.LinAlgError:
                    continue
                norm = np.linalg.norm(direction)
                if norm > 0:
                    directions.append(direction / norm)
        else:
            centred_y = y - y.mean()
            cov = (X - X.mean(axis=0)).T @ (X - X.mean(axis=0)) / max(len(y) - 1, 1)
            cov.flat[:: d + 1] += self.reg
            try:
                direction = np.linalg.solve(cov, (X - X.mean(axis=0)).T @ centred_y)
            except np.linalg.LinAlgError:
                return directions
            norm = np.linalg.norm(direction)
            if norm > 0:
                directions.append(direction / norm)
        return directions

    def _svm_direction(self, X, y, positive, rng):
        labels = np.where(y == positive, 1.0, -1.0)
        n, d = X.shape
        w = np.zeros(d)
        step = 0
        for _epoch in range(self.svm_epochs):
            order = rng.permutation(n)
            for i in order:
                step += 1
                # Pegasos schedule eta_t = 1/(lambda t), rescaled to a
                # stable decay when lambda (self.reg) is tiny.
                eta = 0.5 / (1.0 + 0.01 * step) ** 0.5
                margin = labels[i] * float(X[i] @ w)
                w *= (1.0 - eta * self.reg)
                if margin < 1.0:
                    w += eta * labels[i] * X[i]
        norm = np.linalg.norm(w)
        return w / norm if norm > 0 else None

    def _directions(self, X, y, rng):
        d = X.shape[1]
        if self.variant == "random_projection":
            dirs = [rng.normal(size=d) for _ in range(self.n_projections)]
            return [v / np.linalg.norm(v) for v in dirs if np.linalg.norm(v) > 0]
        if self.variant == "linear_split":
            return self._lda_directions(X, y)
        if self.variant == "svm_split":
            dirs = []
            for c in range(self.n_classes_):
                direction = self._svm_direction(X, y, c, rng)
                if direction is not None:
                    dirs.append(direction)
            return dirs
        # pca_split: first two principal components and their combinations.
        centred = X - X.mean(axis=0)
        cov = centred.T @ centred / max(X.shape[0] - 1, 1)
        cov.flat[:: d + 1] += self.reg
        _vals, vecs = np.linalg.eigh(cov)
        pc1 = vecs[:, -1]
        dirs = [pc1, -pc1]
        if d >= 2:
            pc2 = vecs[:, -2]
            combo = pc1 + pc2
            combo2 = pc1 - pc2
            dirs.extend([pc2, -pc2, combo / np.linalg.norm(combo),
                         combo2 / np.linalg.norm(combo2)])
        return dirs

    # -- growth ----------------------------------------------------------- #
    def _leaf(self, y):
        node = {"leaf": True, "n": int(y.size),
                "impurity": self._impurity(y)}
        if self.task == "classification":
            counts = np.bincount(y, minlength=self.n_classes_).astype(float)
            node["proba"] = counts / counts.sum()
            node["value"] = int(np.argmax(counts))
        else:
            node["value"] = float(np.mean(y))
        return node

    def _grow(self, X, y, depth, rng):
        node = self._leaf(y)
        if (y.size < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)
                or node["impurity"] <= 1e-12):
            return node
        best = None
        for direction in self._directions(X, y, rng):
            found = self._best_on_projection(X @ direction, y)
            if found is None:
                continue
            thr, gain = found
            if best is None or gain > best[0]:
                best = (gain, direction, thr)
        if best is None or best[0] <= 1e-12:
            return node
        gain, direction, thr = best
        left = (X @ direction) <= thr
        if left.sum() < self.min_samples_leaf or (~left).sum() < self.min_samples_leaf:
            return node
        node.update({"leaf": False, "w": direction, "threshold": thr,
                     "gain": gain,
                     "left": self._grow(X[left], y[left], depth + 1, rng),
                     "right": self._grow(X[~left], y[~left], depth + 1, rng)})
        return node

    # -- fit / predict ---------------------------------------------------- #
    def fit(self, X, y):
        """Fit on X (n, d) finite floats, y (n,) labels or values."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 1:
            raise ValueError("need at least one training sample")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite; oblique splits need every entry")
        self.n_features_ = X.shape[1]
        if self.task == "classification":
            self.classes_, y_code = np.unique(y, return_inverse=True)
            if self.classes_.size < 2:
                raise ValueError("classification needs at least two classes")
            self.n_classes_ = int(self.classes_.size)
        else:
            y_code = y.astype(float)
        rng = np.random.default_rng(self.seed)
        self.root_ = self._grow(X, y_code, 0, rng)
        return self

    def _check_fitted(self):
        if self.root_ is None:
            raise RuntimeError("call fit before predicting")

    def _leaf_of(self, x):
        node = self.root_
        while not node["leaf"]:
            node = node["left"] if float(x @ node["w"]) <= node["threshold"] \
                else node["right"]
        return node

    def predict(self, X):
        """Predicted labels (classification) or values (regression)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        out = np.array([self._leaf_of(row)["value"] for row in X])
        if self.task == "classification":
            return self.classes_[out.astype(int)]
        return out

    def predict_proba(self, X):
        """Leaf class probabilities (classification only), shape (n, C)."""
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        return np.array([self._leaf_of(row)["proba"] for row in X])

    @property
    def n_leaves_(self) -> int:
        def count(node):
            if node["leaf"]:
                return 1
            return count(node["left"]) + count(node["right"])
        self._check_fitted()
        return count(self.root_)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n = 300

    # --- diagonal boundary: one oblique split does what stairs cannot ---
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    Xt = rng.normal(size=(600, 2))
    yt = (Xt[:, 0] + Xt[:, 1] > 0).astype(int)
    for variant in VARIANTS:
        tree = ObliqueTree(variant, seed=1).fit(X, y)
        acc = float(np.mean(tree.predict(Xt) == yt))
        train = float(np.mean(tree.predict(X) == y))
        root_w = tree.root_.get("w")
        angle = (float(np.degrees(np.arctan2(root_w[1], root_w[0])))
                 if root_w is not None else float("nan"))
        print(f"oblique: {variant:19s} depth-1-style root w angle {angle:6.1f} deg, "
              f"leaves {tree.n_leaves_}, train {train:.3f}, test {acc:.3f}")
        assert acc > 0.9, (variant, acc)
    lin = ObliqueTree("linear_split", seed=1).fit(X, y)
    assert lin.n_leaves_ <= 6, lin.n_leaves_
    assert lin.root_["w"] is not None
    # root direction should be near (1, 1)/sqrt(2): angle near 45 degrees.
    w = lin.root_["w"]
    cos45 = abs(float(w @ np.array([1.0, 1.0]) / np.sqrt(2.0)))
    assert cos45 > 0.9, cos45

    # --- elongated clusters: PC1 of each node is the separating axis ---
    direction = np.array([1.0, 1.0]) / np.sqrt(2.0)
    perp = np.array([1.0, -1.0]) / np.sqrt(2.0)
    along = rng.normal(0.0, 1.5, size=n)
    across = rng.normal(0.0, 0.3, size=n)
    signs = np.where(along > 0, 1.0, -1.0)
    Xp = (0.8 * signs[:, None] * direction[None, :]
          + along[:, None] * direction[None, :]
          + across[:, None] * perp[None, :])
    yp = (along > 0).astype(int)
    pca_tree = ObliqueTree("pca_split", seed=2).fit(Xp, yp)
    acc_p = float(np.mean(pca_tree.predict(Xp) == yp))
    assert acc_p > 0.9, acc_p
    print(f"oblique: pca_split elongated clusters train acc {acc_p:.3f}")

    # --- regression: y = x0 + x1 is one oblique split ---
    yr = X[:, 0] + X[:, 1] + rng.normal(0.0, 0.05, size=n)
    reg = ObliqueTree("linear_split", task="regression",
                      min_samples_leaf=20, seed=3).fit(X, yr)
    pred = reg.predict(X)
    rmse = float(np.sqrt(np.mean((pred - yr) ** 2)))
    assert rmse < 0.35, rmse
    assert reg.n_leaves_ <= 16, reg.n_leaves_
    print(f"oblique: regression y=x0+x1 RMSE {rmse:.3f} ({reg.n_leaves_} leaves)")

    # --- determinism for the stochastic variants ---
    r1 = ObliqueTree("random_projection", seed=5).fit(X, y)
    r2 = ObliqueTree("random_projection", seed=5).fit(X, y)
    assert np.array_equal(r1.predict(Xt), r2.predict(Xt))

    refused = 0
    bad_calls = [
        lambda: ObliqueTree("oblique"),
        lambda: ObliqueTree(task="clustering"),
        lambda: ObliqueTree("svm_split", task="regression"),
        lambda: ObliqueTree(max_depth=0),
        lambda: ObliqueTree(min_samples_split=0),
        lambda: ObliqueTree(min_samples_leaf=0),
        lambda: ObliqueTree(n_projections=0),
        lambda: ObliqueTree(reg=0.0),
        lambda: ObliqueTree(svm_epochs=0),
        lambda: ObliqueTree(seed=-1),
        lambda: ObliqueTree().fit(X, y[:4]),
        lambda: ObliqueTree().fit(np.full_like(X, np.nan), y),
        lambda: ObliqueTree().predict(X),
        lambda: reg.predict_proba(X),
        lambda: lin.predict(X[:, :1]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"oblique: malformed calls refused {refused}/{len(bad_calls)}")
    print("oblique_trees demo passed")


if __name__ == "__main__":
    main()
