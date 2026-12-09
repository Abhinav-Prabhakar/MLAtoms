"""Causal forest — honest trees, GRF-style forests and policy trees.

Chapter:   21-causality
Companion: causal_forest.md
Tier 3 · 4 variants: grf, honest_splitting, causal_tree, policy_tree
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("grf", "honest_splitting", "causal_tree", "policy_tree")


def _check(x, t, y):
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or t_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x must be 2-D, treatment and outcome 1-D")
    if not (len(x_arr) == len(t_arr) == len(y_arr)) or len(t_arr) < 100:
        raise ValueError("x, treatment, outcome must align, n >= 100")
    for arr in (x_arr, t_arr, y_arr):
        if not np.all(np.isfinite(arr)):
            raise ValueError("inputs must contain only finite values")
    if not np.all(np.isin(t_arr, (0.0, 1.0))):
        raise ValueError("treatment must contain only 0 and 1")
    if (t_arr == 1.0).sum() < 20 or (t_arr == 0.0).sum() < 20:
        raise ValueError("each arm needs at least 20 units")
    return x_arr, t_arr, y_arr


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    pos = values >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-values[pos]))
    expv = np.exp(values[~pos])
    out[~pos] = expv / (1.0 + expv)
    return out


def _basis(x, centre, scale) -> np.ndarray:
    z = (x - centre) / scale
    return np.column_stack([np.ones(len(z)), z, np.clip(z**2, 0.0, 25.0)])


def _ridge(design, target, lam: float = 1.0) -> np.ndarray:
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def _dr_pseudo(x, t, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centre = x.mean(axis=0)
    scale = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
    phi = _basis(x, centre, scale)
    coef = np.zeros(phi.shape[1])
    for _ in range(250):
        grad = phi.T @ (_sigmoid(phi @ coef) - t) / len(t)
        grad[1:] += 1e-4 * coef[1:]
        coef -= 0.5 * grad
    e = np.clip(_sigmoid(phi @ coef), 0.02, 0.98)
    mu1 = phi @ _ridge(phi[t == 1.0], y[t == 1.0])
    mu0 = phi @ _ridge(phi[t == 0.0], y[t == 0.0])
    score1 = mu1 + t * (y - mu1) / e
    score0 = mu0 + (1.0 - t) * (y - mu0) / (1.0 - e)
    return score1 - score0, score1, score0


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, value: float) -> None:
        self.feature = -1
        self.threshold = 0.0
        self.left: _Node | None = None
        self.right: _Node | None = None
        self.value = value


def _best_split(x, pseudo, idx, features, min_leaf: int):
    best_gain, best = -np.inf, None
    parent_vals = pseudo[idx]
    parent_sse = float(np.sum((parent_vals - parent_vals.mean()) ** 2))
    for feature in features:
        order = idx[np.argsort(x[idx, feature], kind="stable")]
        sorted_x = x[order, feature]
        sorted_p = pseudo[order]
        cum = np.cumsum(sorted_p)
        cum2 = np.cumsum(sorted_p**2)
        total, total2, m = cum[-1], cum2[-1], len(order)
        positions = np.arange(min_leaf, m - min_leaf + 1)
        valid = sorted_x[positions - 1] < sorted_x[positions]
        positions = positions[valid]
        if len(positions) == 0:
            continue
        left_sum = cum[positions - 1]
        left_sq = cum2[positions - 1]
        right_sum, right_sq = total - left_sum, total2 - left_sq
        sse = (left_sq - left_sum**2 / positions
               + right_sq - right_sum**2 / (m - positions))
        gain = parent_sse - sse
        k = int(np.argmax(gain))
        if gain[k] > best_gain:
            threshold = 0.5 * (sorted_x[positions[k] - 1]
                               + sorted_x[positions[k]])
            best_gain = float(gain[k])
            best = (int(feature), float(threshold))
    return best_gain, best


class _HonestTree:
    """One honest causal tree: split on one subsample, value on another."""

    def __init__(self, max_depth=3, min_leaf=20, honest=True, mtry=None):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.honest = honest
        self.mtry = mtry
        self.root: _Node | None = None

    def fit(self, x, pseudo, rng) -> _HonestTree:
        n = len(pseudo)
        if self.honest:
            perm = rng.permutation(n)
            split_idx = np.sort(perm[: n // 2])
            est_idx = np.sort(perm[n // 2:])
        else:
            split_idx = np.arange(n)
            est_idx = np.arange(n)
        self.root = self._build(x, pseudo, split_idx, est_idx, 0, rng)
        return self

    def _leaf_value(self, pseudo, idx) -> float:
        return float(pseudo[idx].mean()) if len(idx) else 0.0

    def _build(self, x, pseudo, split_idx, est_idx, depth, rng) -> _Node:
        node = _Node(self._leaf_value(pseudo, est_idx))
        if depth >= self.max_depth or len(split_idx) < 2 * self.min_leaf:
            return node
        d = x.shape[1]
        if self.mtry is not None and self.mtry < d:
            features = rng.choice(d, size=self.mtry, replace=False)
        else:
            features = np.arange(d)
        gain, best = _best_split(x, pseudo, split_idx, features,
                                 self.min_leaf)
        if best is None or gain <= 0:
            return node
        feature, threshold = best
        left_split = split_idx[x[split_idx, feature] <= threshold]
        right_split = split_idx[x[split_idx, feature] > threshold]
        left_est = est_idx[x[est_idx, feature] <= threshold]
        right_est = est_idx[x[est_idx, feature] > threshold]
        if (len(left_split) < self.min_leaf
                or len(right_split) < self.min_leaf):
            return node
        node.feature, node.threshold = feature, threshold
        node.left = self._build(x, pseudo, left_split, left_est,
                                depth + 1, rng)
        node.right = self._build(x, pseudo, right_split, right_est,
                                 depth + 1, rng)
        if node.left.value == node.value and node.right.value == node.value:
            node.left = node.right = None
            node.feature = -1
        return node

    def predict(self, x) -> np.ndarray:
        out = np.empty(len(x))
        self._fill(self.root, x, np.ones(len(x), dtype=bool), out)
        return out

    def _fill(self, node, x, mask, out) -> None:
        if node is None or node.feature < 0 or node.left is None:
            out[mask] = node.value if node is not None else 0.0
            return
        left_mask = mask & (x[:, node.feature] <= node.threshold)
        right_mask = mask & (x[:, node.feature] > node.threshold)
        self._fill(node.left, x, left_mask, out)
        self._fill(node.right, x, right_mask, out)


class CausalForest:
    """Honest causal trees and forests for CATE estimation.

    Parameters
    ----------
    variant : one of VARIANTS
        `causal_tree` is a single tree that splits and values on the same
        data (dishonest). `honest_splitting` splits on one half and
        estimates leaf effects on the other half. `grf` averages honest
        trees over subsamples with random feature subsets per node,
        using doubly robust pseudo-outcomes as leaf targets.
        `policy_tree` keeps an honest tree for CATE and learns a depth-2
        treatment-assignment tree maximising the DR policy value.
    n_trees : int, default 40
        Trees in the `grf` forest.
    max_depth : int, default 3
        Tree depth.
    min_leaf : int, default 20
        Minimum splitting-sample size per child.
    seed : int, default 0
        Seed for subsampling, honesty splits and feature subsets.

    Notes
    -----
    `fit(x, treatment, outcome)` takes (n, d), (n,), (n,).
    `predict_cate(x)` returns (m,). `predict_action(x)` returns 0/1
    assignments and is defined for `policy_tree` (for other variants it
    treats when the predicted CATE is positive). `effect_` is the mean
    predicted CATE on the training sample.
    """

    def __init__(
        self,
        variant: str = "grf",
        *,
        n_trees: int = 40,
        max_depth: int = 3,
        min_leaf: int = 20,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(n_trees, (int, np.integer)) or n_trees < 1:
            raise ValueError("n_trees must be a positive integer")
        if not isinstance(max_depth, (int, np.integer)) or max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer")
        if not isinstance(min_leaf, (int, np.integer)) or min_leaf < 5:
            raise ValueError("min_leaf must be an integer of at least 5")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.seed = int(seed)
        self.effect_: float | None = None
        self._trees: list[_HonestTree] = []
        self._policy: dict | None = None
        self._d: int = 0

    def fit(self, x, treatment, outcome) -> CausalForest:
        """Fit trees on DR pseudo-outcomes. (n, d), (n,), (n,)."""
        x_arr, t, y = _check(x, treatment, outcome)
        self._d = x_arr.shape[1]
        pseudo, score1, score0 = _dr_pseudo(x_arr, t, y)
        rng = np.random.default_rng(self.seed)
        self._trees = []
        self._policy = None
        if self.variant == "grf":
            mtry = max(1, int(round(np.sqrt(self._d))))
            n = len(t)
            for _ in range(self.n_trees):
                sub = np.sort(rng.choice(n, size=n // 2, replace=False))
                tree = _HonestTree(self.max_depth, self.min_leaf,
                                   honest=True, mtry=mtry)
                tree.fit(x_arr[sub], pseudo[sub], rng)
                self._trees.append(tree)
        elif self.variant == "causal_tree":
            tree = _HonestTree(self.max_depth, self.min_leaf, honest=False)
            tree.fit(x_arr, pseudo, rng)
            self._trees = [tree]
        elif self.variant == "honest_splitting":
            tree = _HonestTree(self.max_depth, self.min_leaf, honest=True)
            tree.fit(x_arr, pseudo, rng)
            self._trees = [tree]
        else:  # policy_tree
            tree = _HonestTree(2, self.min_leaf, honest=True)
            tree.fit(x_arr, pseudo, rng)
            self._trees = [tree]
            self._policy = self._learn_policy(x_arr, pseudo, score1, score0)
        self.effect_ = float(self.predict_cate(x_arr).mean())
        return self

    def _learn_policy(self, x, pseudo, score1, score0) -> dict:
        """Depth-2 policy tree by exhaustive search over quantile splits."""
        d = x.shape[1]
        thresholds = {}
        for j in range(d):
            thresholds[j] = np.quantile(x[:, j], [0.25, 0.5, 0.75])

        def leaf_action(mask) -> tuple[int, float]:
            if mask.sum() == 0:
                return 0, 0.0
            gain_treat = float((score1[mask] - score0[mask]).mean())
            action = 1 if gain_treat > 0 else 0
            value = float(np.where(action == 1, score1[mask],
                                   score0[mask]).mean())
            return action, value

        def search(mask, depth):
            action, value = leaf_action(mask)
            best_value, best_tree = value, {"leaf": int(action)}
            if depth == 0 or mask.sum() < 2 * self.min_leaf:
                return best_value, best_tree
            for j in range(d):
                for thr in thresholds[j]:
                    left = mask & (x[:, j] <= thr)
                    right = mask & (x[:, j] > thr)
                    if left.sum() < self.min_leaf or right.sum() < self.min_leaf:
                        continue
                    lv, ltree = search(left, depth - 1)
                    rv, rtree = search(right, depth - 1)
                    total = (lv * left.sum() + rv * right.sum()) / mask.sum()
                    if total > best_value:
                        best_value = float(total)
                        best_tree = {
                            "feature": int(j),
                            "threshold": float(thr),
                            "left": ltree,
                            "right": rtree,
                        }
            return best_value, best_tree

        _, tree = search(np.ones(len(x), dtype=bool), 2)
        return tree

    def predict_cate(self, x) -> np.ndarray:
        """Predicted CATE. (m, d) -> (m,)."""
        if not self._trees:
            raise RuntimeError("call fit before predict_cate")
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] != self._d:
            raise ValueError("x has the wrong number of columns")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must contain only finite values")
        preds = np.column_stack([tree.predict(arr) for tree in self._trees])
        return preds.mean(axis=1)

    def predict_action(self, x) -> np.ndarray:
        """Treatment assignment 0/1. For `policy_tree`, the learned tree."""
        cate = self.predict_cate(x)
        if self.variant != "policy_tree" or self._policy is None:
            return (cate > 0).astype(int)
        arr = np.asarray(x, dtype=float)
        out = np.empty(len(arr), dtype=int)

        def walk(node, mask):
            if "leaf" in node:
                out[mask] = node["leaf"]
                return
            left = mask & (arr[:, node["feature"]] <= node["threshold"])
            walk(node["left"], left)
            walk(node["right"], mask & ~left)

        walk(self._policy, np.ones(len(arr), dtype=bool))
        return out

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(23)
    n = 4000
    x = rng.normal(size=(n, 4))
    tau_true = np.where(x[:, 0] > 0, 3.0, -1.0)
    logit = 0.4 * x[:, 1]
    prob = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.random(n) < prob).astype(float)
    y = x[:, 1] + 0.5 * x[:, 2] + t * tau_true + rng.normal(scale=0.8, size=n)
    print("== causal forest: CATE = 3 if x1 > 0 else -1, ATE ~ 1.000 ==")
    probe = np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0],
                      [0.2, 0.5, 0, 0], [-0.2, 0, 0, 0]])
    results = {}
    for variant in VARIANTS:
        model = CausalForest(variant=variant).fit(x, t, y)
        cate = model.predict_cate(probe)
        results[variant] = model
        print(f"  {variant:17s} ATE {model.effect_:.3f} "
              f"CATE(+x1) {cate[0]:.2f} CATE(-x1) {cate[1]:.2f}")
    for variant in VARIANTS:
        cate = results[variant].predict_cate(probe)
        assert cate[0] > 1.5 and cate[1] < 0.5, variant
        assert cate[0] - cate[1] > 2.0, variant
    policy = results["policy_tree"]
    actions = policy.predict_action(probe)
    print(f"  policy_tree actions at probes: {actions} (expect 1 0 1 0)")
    assert actions[0] == 1 and actions[1] == 0
    assert actions[2] == 1 and actions[3] == 0
    train_actions = policy.predict_action(x)
    agree = float(np.mean(train_actions == (tau_true > 0)))
    print(f"  policy agreement with sign(true CATE): {agree:.3f}")
    assert agree > 0.80
    repeat = CausalForest(variant="grf").fit(x, t, y)
    assert repeat.effect_ == results["grf"].effect_

    refused = 0
    bad_calls = [
        lambda: CausalForest(variant="random_forest"),
        lambda: CausalForest(n_trees=0),
        lambda: CausalForest(max_depth=-1),
        lambda: CausalForest(min_leaf=2),
        lambda: CausalForest(seed=-1),
        lambda: CausalForest().fit(x[:50], t[:50], y[:50]),
        lambda: CausalForest().fit(x, t[:10], y),
        lambda: CausalForest().fit(x, np.full(n, 2.0), y),
        lambda: CausalForest().predict_cate(probe),
        lambda: CausalForest().fit(x, t, y).predict_cate(x[:, :2]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("causal_forest demo passed")


if __name__ == "__main__":
    main()
