"""BART — Bayesian additive regression trees by MCMC backfitting.

Chapter:   04-trees-and-ensembles
Companion: bart.md
Tier 3 · 5 variants: bart, pbart, lbart, xbart, sparse_bart
"""

from __future__ import annotations

import copy
import math

import numpy as np

VARIANTS = ("bart", "pbart", "lbart", "xbart", "sparse_bart")
CLASSIFICATION = ("pbart", "lbart")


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


def _norm_cdf(z):
    erf_vec = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf_vec(np.asarray(z, dtype=float) / math.sqrt(2.0)))


def _log_marginal_leaf(resid, sigma2, tau2):
    """Log marginal likelihood of one leaf with N(0, tau2) leaf prior."""
    n = resid.size
    if n == 0:
        return 0.0
    s1 = float(resid.sum())
    s2 = float((resid * resid).sum())
    quad = s2 / sigma2 - tau2 * s1 * s1 / (sigma2 * (sigma2 + n * tau2))
    return -0.5 * (n * math.log(2.0 * math.pi * sigma2)
                   + math.log1p(n * tau2 / sigma2) + quad)


class BART:
    """Bayesian additive regression trees (Chipman, George & McCulloch).

    The fit is f(x) = sum of `n_trees` trees, sampled by Bayesian
    backfitting: each tree is updated against the partial residual with
    grow/prune/change Metropolis steps on its structure (leaf values
    integrated out of the acceptance ratio, then drawn from their
    posterior), and sigma is Gibbs-updated from an inverse-gamma prior.

    Parameters
    ----------
    variant : one of VARIANTS
        `bart` is Gaussian regression BART on standardised y.
        `pbart` is probit BART for binary y: latent z ~ N(f(x), 1)
        truncated by the class, sigma fixed at 1 (Albert & Chib style).
        `lbart` is logit BART: latent z = f(x) + logistic noise sampled
        by inverse CDF, sigma fixed at pi/sqrt(3).
        `xbart` replaces the Metropolis structure steps with a greedy
        grow-from-the-root rebuild scored by integrated likelihood
        (Lin & Carvalho's acceleration, core form).
        `sparse_bart` is BART with a Dirichlet prior over per-variable
        inclusion probabilities, updated from split counts each sweep
        (sparsity-inducing variable selection, SBART-style).
    n_trees : int, default 50
        Number of trees m in the sum.
    burn_in : int, default 100
        MCMC iterations discarded before collection.
    n_keep : int, default 200
        Posterior samples kept. Short chains under-mix: this demo-scale
        setting is for teaching, not production.
    prior_alpha : float, default 0.95
        Tree prior split probability at the root: alpha (1 + depth)^-beta.
    prior_beta : float, default 2.0
        Tree prior depth decay exponent.
    leaf_sd : float or None, default None
        Leaf prior sd sigma_mu; None calibrates 0.5 / (2 sqrt(m)) for
        regression variants, 1/sqrt(m) for pbart, 1.5/sqrt(m) for lbart.
    sigma_df : float, default 3.0
        Inverse-gamma degrees of freedom nu for sigma^2 in regression.
    min_leaf : int, default 2
        Minimum samples per leaf for a proposed split.
    max_depth : int or None, default None
        Hard depth cap on top of the prior.
    xbart_max_leaves : int, default 8
        Leaf cap for the greedy XBART rebuild.
    seed : int, default 0
        Seed for all MCMC randomness.
    """

    def __init__(
        self,
        variant: str = "bart",
        *,
        n_trees: int = 50,
        burn_in: int = 100,
        n_keep: int = 200,
        prior_alpha: float = 0.95,
        prior_beta: float = 2.0,
        leaf_sd: float | None = None,
        sigma_df: float = 3.0,
        min_leaf: int = 2,
        max_depth: int | None = None,
        xbart_max_leaves: int = 8,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.task = "classification" if variant in CLASSIFICATION else "regression"
        self.n_trees = _positive_int(n_trees, "n_trees")
        self.burn_in = _positive_int(burn_in, "burn_in") if burn_in else 0
        if isinstance(burn_in, bool) or not isinstance(burn_in, (int, np.integer)):
            raise ValueError("burn_in must be an integer")
        if burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        self.burn_in = int(burn_in)
        self.n_keep = _positive_int(n_keep, "n_keep")
        self.prior_alpha = _positive_float(prior_alpha, "prior_alpha")
        if self.prior_alpha >= 1.0:
            raise ValueError("prior_alpha must lie in (0, 1)")
        self.prior_beta = _nonnegative_float(prior_beta, "prior_beta")
        if leaf_sd is not None:
            leaf_sd = _positive_float(leaf_sd, "leaf_sd")
        self.leaf_sd = leaf_sd
        self.sigma_df = _positive_float(sigma_df, "sigma_df")
        self.min_leaf = _positive_int(min_leaf, "min_leaf")
        if max_depth is not None:
            max_depth = _positive_int(max_depth, "max_depth")
        self.max_depth = max_depth
        self.xbart_max_leaves = _positive_int(xbart_max_leaves, "xbart_max_leaves")
        self.seed = _seed(seed)
        self.snapshots_: list[list[dict]] = []
        self.classes_: np.ndarray | None = None
        self.n_features_: int | None = None
        self.y_mean_: float = 0.0
        self.y_sd_: float = 1.0
        self.sigma_: float | None = None
        self.inclusion_probs_: np.ndarray | None = None
        self.f_train_samples_: np.ndarray | None = None

    # -- tree plumbing ------------------------------------------------------ #
    @staticmethod
    def _stump():
        return {"leaf": True, "value": 0.0}

    def _predict_tree(self, tree, X):
        out = np.empty(X.shape[0])
        stack = [(tree, np.ones(X.shape[0], dtype=bool))]
        while stack:
            node, mask = stack.pop()
            if node["leaf"]:
                out[mask] = node["value"]
            else:
                left = mask & (X[:, node["feature"]] <= node["threshold"])
                right = mask & ~left
                stack.append((node["left"], left))
                stack.append((node["right"], right))
        return out

    def _leaf_nodes(self, tree, X):
        """List of (node, mask, depth) for every leaf."""
        leaves = []
        stack = [(tree, np.ones(X.shape[0], dtype=bool), 0)]
        while stack:
            node, mask, depth = stack.pop()
            if node["leaf"]:
                leaves.append((node, mask, depth))
            else:
                left = mask & (X[:, node["feature"]] <= node["threshold"])
                stack.append((node["left"], left, depth + 1))
                stack.append((node["right"], mask & ~left, depth + 1))
        return leaves

    def _internal_nodes(self, tree, X):
        """List of (node, mask, depth) for internal nodes."""
        nodes = []
        stack = [(tree, np.ones(X.shape[0], dtype=bool), 0)]
        while stack:
            node, mask, depth = stack.pop()
            if not node["leaf"]:
                nodes.append((node, mask, depth))
                left = mask & (X[:, node["feature"]] <= node["threshold"])
                stack.append((node["left"], left, depth + 1))
                stack.append((node["right"], mask & ~left, depth + 1))
        return nodes

    def _split_prob(self, depth):
        return self.prior_alpha * (1.0 + depth) ** (-self.prior_beta)

    def _log_prior(self, tree):
        total = 0.0
        stack = [(tree, 0)]
        while stack:
            node, depth = stack.pop()
            p_split = min(self._split_prob(depth), 1.0 - 1e-12)
            if node["leaf"]:
                total += math.log(1.0 - p_split)
            else:
                total += math.log(p_split)
                stack.append((node["left"], depth + 1))
                stack.append((node["right"], depth + 1))
        return total

    def _log_marginal(self, tree, X, resid, sigma2):
        tau2 = self._tau2
        return sum(_log_marginal_leaf(resid[mask], sigma2, tau2)
                   for _node, mask, _d in self._leaf_nodes(tree, X))

    def _draw_leaf_values(self, tree, X, resid, sigma2, rng):
        tau2 = self._tau2
        for node, mask, _depth in self._leaf_nodes(tree, X):
            r = resid[mask]
            n = r.size
            post_var = 1.0 / (n / sigma2 + 1.0 / tau2)
            post_mean = post_var * float(r.sum()) / sigma2
            node["value"] = float(rng.normal(post_mean, math.sqrt(post_var)))
        return tree

    def _split_options(self, X, mask, feature):
        values = np.unique(X[mask, feature])
        if values.size < 2:
            return None
        return values

    def _valid_thresholds(self, X, mask, feature):
        values = self._split_options(X, mask, feature)
        if values is None:
            return None
        col = X[mask, feature]
        thr_all = 0.5 * (values[:-1] + values[1:])
        n_left = np.array([int((col <= t).sum()) for t in thr_all])
        ok = (n_left >= self.min_leaf) & ((col.size - n_left) >= self.min_leaf)
        if not ok.any():
            return None
        return thr_all[ok]

    # -- Metropolis structure step ------------------------------------------- #
    def _mh_step(self, tree, X, resid, sigma2, rng):
        leaves = self._leaf_nodes(tree, X)
        internals = self._internal_nodes(tree, X)
        prunable = [(node, mask, depth) for node, mask, depth in internals
                    if node["left"]["leaf"] and node["right"]["leaf"]]
        is_stump = tree["leaf"]
        moves = []
        if not is_stump and prunable:
            moves += ["grow"] * 4 + ["prune"] * 4 + ["change"] * 2
        elif not is_stump:
            moves += ["grow"] * 4 + ["change"] * 2
        else:
            moves = ["grow"] * 10
        # Depth cap: only grow leaves below it.
        growable = [item for item in leaves
                    if self.max_depth is None or item[2] < self.max_depth]
        if not growable and not prunable:
            return tree
        if not growable:
            moves = ["prune"] * 5 + ["change"] * 5 if prunable else moves
            moves = [m for m in moves if m != "grow"] or ["prune", "change"]
        move = moves[int(rng.integers(len(moves)))]
        p_move_old = moves.count(move) / len(moves)
        proposal = copy.deepcopy(tree)
        info = {}
        if move == "grow":
            pick = int(rng.integers(len(growable)))
            parent_node, mask, depth = growable[pick]
            node_ref = self._counterpart(proposal, tree, parent_node)
            feature = int(rng.choice(X.shape[1], p=self._feature_probs))
            thresholds = self._valid_thresholds(X, mask, feature)
            if thresholds is None:
                return tree
            thr = float(thresholds[int(rng.integers(thresholds.size))])
            node_ref.clear()
            node_ref.update({"leaf": False, "feature": feature,
                             "threshold": thr, "left": self._stump(),
                             "right": self._stump()})
            info = {"kind": "grow", "leaf_index": pick, "feature": feature,
                    "p_move": p_move_old, "n_leaves": len(leaves),
                    "n_thresholds": int(thresholds.size),
                    "feature_prob": float(self._feature_probs[feature]),
                    "node_mask": mask, "depth": depth}
        elif move == "prune":
            pick = int(rng.integers(len(prunable)))
            parent_node, mask, depth = prunable[pick]
            node_ref = self._counterpart(proposal, tree, parent_node)
            old_feature = node_ref["feature"]
            old_thresholds = self._valid_thresholds(X, mask, old_feature)
            n_old = (int(old_thresholds.size)
                     if old_thresholds is not None else 1)
            info = {"kind": "prune", "feature": old_feature,
                    "p_move": p_move_old, "n_prunable": len(prunable),
                    "n_thresholds": n_old,
                    "feature_prob": float(self._feature_probs[old_feature]),
                    "node_mask": mask, "depth": depth}
            node_ref.clear()
            node_ref.update(self._stump())
        else:  # change
            pick = int(rng.integers(len(internals)))
            parent_node, mask, depth = internals[pick]
            node_ref = self._counterpart(proposal, tree, parent_node)
            old_feature = node_ref["feature"]
            feature = int(rng.choice(X.shape[1], p=self._feature_probs))
            thresholds = self._valid_thresholds(X, mask, feature)
            if thresholds is None:
                return tree
            old_thresholds = self._valid_thresholds(X, mask, old_feature)
            n_old = (int(old_thresholds.size)
                     if old_thresholds is not None else 1)
            info = {"kind": "change", "feature": old_feature,
                    "new_feature": feature, "p_move": p_move_old,
                    "n_internal": len(internals),
                    "n_thresholds_old": n_old,
                    "n_thresholds_new": int(thresholds.size),
                    "feature_prob_old": float(self._feature_probs[old_feature]),
                    "feature_prob_new": float(self._feature_probs[feature])}
            node_ref["feature"] = feature
            node_ref["threshold"] = float(
                thresholds[int(rng.integers(thresholds.size))])
        log_alpha = (self._log_marginal(proposal, X, resid, sigma2)
                     - self._log_marginal(tree, X, resid, sigma2)
                     + self._log_prior(proposal) - self._log_prior(tree)
                     + self._log_reverse_q(info, proposal, X, p_move_old))
        if math.log(rng.random()) < log_alpha:
            return proposal
        return tree

    def _log_reverse_q(self, info, proposal, X, p_move_old):
        kind = info["kind"]
        if kind == "grow":
            # Reverse is a prune of the new internal node.
            internals = self._internal_nodes(proposal, X)
            prunable = [it for it in internals
                        if it[0]["left"]["leaf"] and it[0]["right"]["leaf"]]
            p_prune_new = 0.4 if prunable else 0.0
            q_rev = p_prune_new * (1.0 / max(len(prunable), 1))
            q_fwd = info["p_move"] * (1.0 / info["n_leaves"]) * \
                info["feature_prob"] * (1.0 / info["n_thresholds"])
            return math.log(q_rev / q_fwd) if q_rev > 0 else -1e18
        if kind == "prune":
            leaves_new = self._leaf_nodes(proposal, X)
            growable_new = [it for it in leaves_new
                            if self.max_depth is None or it[2] < self.max_depth]
            target = None
            for node, mask, _d in growable_new:
                if np.array_equal(mask, info["node_mask"]):
                    target = node
                    break
            if target is None:
                return -1e18
            p_grow_new = 0.4 if growable_new else 0.0
            q_rev = p_grow_new * (1.0 / max(len(growable_new), 1)) * \
                info["feature_prob"] * (1.0 / info["n_thresholds"])
            q_fwd = info["p_move"] * (1.0 / info["n_prunable"])
            return math.log(q_rev / q_fwd) if q_rev > 0 else -1e18
        # change: symmetric node choice cancels; ratio of feature/threshold draws.
        q_ratio = (info["feature_prob_old"] / info["n_thresholds_old"]) / (
            info["feature_prob_new"] / info["n_thresholds_new"])
        return math.log(q_ratio)

    def _counterpart(self, proposal, original, target):
        """Node in the deepcopy `proposal` at `target`'s position.

        Records the left/right path to `target` in `original` (by identity)
        and replays it in `proposal`, which has identical structure.
        """

        def search(node, path):
            if node is target:
                return path
            if node["leaf"]:
                return None
            found = search(node["left"], path + ["left"])
            return found if found is not None else search(
                node["right"], path + ["right"])

        path = search(original, [])
        if path is None:
            raise RuntimeError("proposal bookkeeping failed to locate node")
        node = proposal
        for step in path:
            node = node[step]
        return node

    # -- XBART greedy rebuild -------------------------------------------------- #
    def _log_marginal_sums(self, n, s1, s2, sigma2):
        tau2 = self._tau2
        if n == 0:
            return 0.0
        quad = s2 / sigma2 - tau2 * s1 * s1 / (sigma2 * (sigma2 + n * tau2))
        return -0.5 * (n * math.log(2 * math.pi * sigma2)
                       + math.log1p(n * tau2 / sigma2) + quad)

    def _greedy_tree(self, X, resid, sigma2, rng):
        tree = self._stump()
        while True:
            leaves = self._leaf_nodes(tree, X)
            if len(leaves) >= self.xbart_max_leaves:
                break
            best = None
            for node, mask, depth in leaves:
                if self.max_depth is not None and depth >= self.max_depth:
                    continue
                r_leaf = resid[mask]
                base = self._log_marginal_sums(
                    r_leaf.size, float(r_leaf.sum()),
                    float((r_leaf ** 2).sum()), sigma2)
                idx = np.nonzero(mask)[0]
                for feature in range(X.shape[1]):
                    if self._feature_probs is not None and \
                            rng.random() < 0.0:
                        pass
                    col = X[idx, feature]
                    order = np.argsort(col, kind="mergesort")
                    sorted_col = col[order]
                    sorted_r = resid[idx][order]
                    cut = np.nonzero(sorted_col[1:] > sorted_col[:-1])[0]
                    if cut.size == 0:
                        continue
                    if cut.size > 24:
                        picks = np.unique(np.round(
                            np.linspace(0, cut.size - 1, 24)).astype(int))
                        cut = cut[picks]
                    cs1 = np.cumsum(sorted_r)
                    cs2 = np.cumsum(sorted_r ** 2)
                    total1, total2 = cs1[-1], cs2[-1]
                    n_left = (cut + 1).astype(float)
                    n_right = r_leaf.size - n_left
                    ok = (n_left >= self.min_leaf) & (n_right >= self.min_leaf)
                    if not ok.any():
                        continue
                    l1, l2 = cs1[cut], cs2[cut]
                    gain = (self._log_marginal_sums_vec(n_left, l1, l2, sigma2)
                            + self._log_marginal_sums_vec(
                                n_right, total1 - l1, total2 - l2, sigma2) - base)
                    gain = np.where(ok, gain, -np.inf)
                    k = int(np.argmax(gain))
                    if best is None or gain[k] > best[0]:
                        thr = 0.5 * (sorted_col[cut[k]] + sorted_col[cut[k] + 1])
                        best = (float(gain[k]), node, feature, float(thr))
            if best is None or best[0] <= 0.0:
                break
            _gain, node, feature, thr = best
            node.clear()
            node.update({"leaf": False, "feature": feature, "threshold": thr,
                         "left": self._stump(), "right": self._stump()})
        return tree

    def _log_marginal_sums_vec(self, n, s1, s2, sigma2):
        tau2 = self._tau2
        quad = s2 / sigma2 - tau2 * s1 ** 2 / (sigma2 * (sigma2 + n * tau2))
        return -0.5 * (n * math.log(2 * math.pi * sigma2)
                       + np.log1p(n * tau2 / sigma2) + quad)

    # -- latent draws ---------------------------------------------------------- #
    def _draw_latent_probit(self, f, y_code, rng):
        z = f + rng.normal(size=f.shape)
        for _round in range(60):
            bad = ((y_code == 1) & (z <= 0.0)) | ((y_code == 0) & (z > 0.0))
            if not bad.any():
                break
            z[bad] = f[bad] + rng.normal(size=int(bad.sum()))
        z = np.where((y_code == 1) & (z <= 0.0), 1e-3, z)
        z = np.where((y_code == 0) & (z > 0.0), -1e-3, z)
        return z

    def _draw_latent_logit(self, f, y_code, rng):
        p_below_zero = 1.0 / (1.0 + np.exp(np.clip(f, -35, 35)))
        u = rng.random(f.shape)
        lower = np.where(y_code == 1, p_below_zero, 0.0)
        upper = np.where(y_code == 1, 1.0, p_below_zero)
        uu = lower + u * (upper - lower)
        uu = np.clip(uu, 1e-12, 1.0 - 1e-12)
        return f + np.log(uu / (1.0 - uu))

    # -- fit ------------------------------------------------------------------- #
    def fit(self, X, y):
        """Fit on X (n, d) finite; y (n,) continuous or binary (pbart/lbart)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 4:
            raise ValueError("BART needs at least four training samples")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite; impute NaNs before fitting")
        self.n_features_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self._feature_probs = np.full(X.shape[1], 1.0 / X.shape[1])
        m = self.n_trees
        if self.leaf_sd is not None:
            self._tau2 = float(self.leaf_sd) ** 2
        elif self.variant == "pbart":
            self._tau2 = (1.0 / math.sqrt(m)) ** 2
        elif self.variant == "lbart":
            self._tau2 = (1.5 / math.sqrt(m)) ** 2
        else:
            self._tau2 = (0.5 / (2.0 * math.sqrt(m))) ** 2
        if self.task == "classification":
            self.classes_, y_code = np.unique(y, return_inverse=True)
            if self.classes_.size != 2:
                raise ValueError("pbart/lbart need binary y")
            target = y_code.astype(float)
            self.y_mean_, self.y_sd_ = 0.0, 1.0
            sigma2 = 1.0 if self.variant == "pbart" else (math.pi ** 2) / 3.0
        else:
            y_float = y.astype(float)
            self.y_mean_ = float(y_float.mean())
            self.y_sd_ = float(y_float.std()) or 1.0
            target = (y_float - self.y_mean_) / self.y_sd_
            y_code = None
            # Pilot scale for the sigma prior: ridge residual variance.
            gram = X.T @ X + np.eye(X.shape[1])
            try:
                coef = np.linalg.solve(gram, X.T @ (target - target.mean()))
                resid0 = target - target.mean() - (X - X.mean(axis=0)) @ coef
            except np.linalg.LinAlgError:
                resid0 = target - target.mean()
            sigma_hat2 = max(float(np.var(resid0)), 1e-4)
            sigma2 = sigma_hat2
        trees = [self._stump() for _ in range(m)]
        f = np.zeros(X.shape[0])
        self.snapshots_ = []
        f_samples = []
        nu = self.sigma_df
        for iteration in range(self.burn_in + self.n_keep):
            if self.variant == "pbart":
                target = self._draw_latent_probit(f, y_code, rng)
            elif self.variant == "lbart":
                target = self._draw_latent_logit(f, y_code, rng)
            for j in range(m):
                pred_j = self._predict_tree(trees[j], X)
                partial = target - (f - pred_j)
                if self.variant == "xbart":
                    new_tree = self._greedy_tree(X, partial, sigma2, rng)
                else:
                    new_tree = self._mh_step(trees[j], X, partial, sigma2, rng)
                new_tree = self._draw_leaf_values(new_tree, X, partial, sigma2, rng)
                trees[j] = new_tree
                f = f - pred_j + self._predict_tree(new_tree, X)
            if self.task == "regression":
                resid = target - f
                shape = nu / 2.0 + X.shape[0] / 2.0
                scale = nu * sigma_hat2 / 2.0 + float((resid ** 2).sum()) / 2.0
                sigma2 = 1.0 / float(rng.gamma(shape, 1.0 / scale))
            if self.variant == "sparse_bart":
                counts = np.zeros(X.shape[1])
                for tree in trees:
                    for node, _mask, _d in self._internal_nodes(tree, X):
                        counts[node["feature"]] += 1.0
                self._feature_probs = rng.dirichlet(1.0 + counts)
                self.inclusion_probs_ = self._feature_probs.copy()
            if iteration >= self.burn_in:
                self.snapshots_.append(copy.deepcopy(trees))
                f_samples.append(f.copy())
        self.f_train_samples_ = np.array(f_samples)
        self.sigma_ = float(math.sqrt(sigma2))
        if self.variant == "sparse_bart" and self.inclusion_probs_ is None:
            self.inclusion_probs_ = self._feature_probs.copy()
        return self

    def _check_fitted(self):
        if not self.snapshots_:
            raise RuntimeError("call fit before predicting")

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        return X

    def _forest_snapshots(self, X):
        """f values under every kept snapshot: shape (n_keep, n)."""
        out = np.empty((len(self.snapshots_), X.shape[0]))
        for s_idx, trees in enumerate(self.snapshots_):
            total = np.zeros(X.shape[0])
            for tree in trees:
                total += self._predict_tree(tree, X)
            out[s_idx] = total
        return out

    def predict(self, X):
        """Posterior-mean predictions (labels for binary variants)."""
        self._check_fitted()
        X = self._check_X(X)
        f_mean = self._forest_snapshots(X).mean(axis=0)
        if self.task == "classification":
            return np.where(f_mean >= 0.0, self.classes_[1], self.classes_[0])
        return f_mean * self.y_sd_ + self.y_mean_

    def predict_proba(self, X):
        """Posterior-mean class probabilities (pbart/lbart only), shape (n, 2)."""
        if self.task != "classification":
            raise ValueError("predict_proba is pbart/lbart only")
        self._check_fitted()
        X = self._check_X(X)
        samples = self._forest_snapshots(X)
        if self.variant == "pbart":
            p1 = _norm_cdf(samples).mean(axis=0)
        else:
            p1 = (1.0 / (1.0 + np.exp(-np.clip(samples, -35, 35)))).mean(axis=0)
        return np.column_stack([1.0 - p1, p1])

    def score(self, X, y):
        """Accuracy (binary variants) or R^2 (regression variants)."""
        y = np.asarray(y)
        pred = self.predict(X)
        if self.task == "classification":
            return float(np.mean(pred == y))
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / max(ss_tot, 1e-12)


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


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n = 200

    def truth(values):
        return np.sin(1.5 * values[:, 0]) + 0.5 * values[:, 1] ** 2 - values[:, 2]

    X = rng.uniform(-2.0, 2.0, size=(n, 5))
    f_true = truth(X)
    y = f_true + rng.normal(0.0, 0.3, size=n)
    Xt = rng.uniform(-2.0, 2.0, size=(300, 5))
    ft = truth(Xt)
    yt = ft + rng.normal(0.0, 0.3, size=300)

    common = dict(n_trees=20, burn_in=60, n_keep=90, seed=1)
    results = {}
    for variant, extra in (("bart", {}), ("sparse_bart", {}),
                           ("xbart", dict(burn_in=15, n_keep=35, n_trees=12))):
        kw = {**common, **extra}
        model = BART(variant, **kw).fit(X, y)
        pred = model.predict(Xt)
        rmse_true = float(np.sqrt(np.mean((pred - ft) ** 2)))
        rmse_zero = float(np.sqrt(np.mean(ft ** 2)))
        r2 = model.score(Xt, yt)
        results[variant] = (model, rmse_true, r2)
        print(f"bart: {variant:12s} RMSE vs truth {rmse_true:.3f} "
              f"(zero baseline {rmse_zero:.3f}), test R^2 {r2:.3f}")
        assert rmse_true < 0.6 * rmse_zero, (variant, rmse_true, rmse_zero)
        assert r2 > 0.6, (variant, r2)

    sparse = results["sparse_bart"][0]
    probs = sparse.inclusion_probs_
    print(f"bart: sparse inclusion probs signal {np.round(probs[:3], 3)} "
          f"noise {np.round(probs[3:], 3)}")
    assert probs[:3].mean() > probs[3:].mean()

    # --- binary variants on a probit/logit ground truth ---
    xb = rng.uniform(-2.0, 2.0, size=(n, 5))
    fb = truth(xb)
    yb = (rng.random(n) < 1.0 / (1.0 + np.exp(-fb))).astype(int)
    xbt = rng.uniform(-2.0, 2.0, size=(300, 5))
    ftb = truth(xbt)
    ybt = (rng.random(300) < 1.0 / (1.0 + np.exp(-ftb))).astype(int)
    # Latent-variable chains mix more slowly, so run them longer.
    common_bin = dict(n_trees=20, burn_in=120, n_keep=180, seed=1)
    for variant in ("pbart", "lbart"):
        model = BART(variant, **common_bin).fit(xb, yb)
        acc = float(np.mean(model.predict(xbt) == ybt))
        proba = model.predict_proba(xbt)
        assert proba.shape == (300, 2) and np.allclose(proba.sum(axis=1), 1.0)
        print(f"bart: {variant:12s} binary test acc {acc:.3f}")
        assert acc > 0.75, (variant, acc)

    # --- determinism on a short chain ---
    short = dict(n_trees=5, burn_in=3, n_keep=4, seed=7)
    a1 = BART("bart", **short).fit(X, y)
    a2 = BART("bart", **short).fit(X, y)
    assert np.allclose(a1.predict(Xt), a2.predict(Xt))

    refused = 0
    bad_calls = [
        lambda: BART("DART"),
        lambda: BART(n_trees=0),
        lambda: BART(burn_in=-1),
        lambda: BART(burn_in=1.5),
        lambda: BART(n_keep=0),
        lambda: BART(prior_alpha=0.0),
        lambda: BART(prior_alpha=1.0),
        lambda: BART(prior_beta=-1.0),
        lambda: BART(leaf_sd=0.0),
        lambda: BART(sigma_df=0.0),
        lambda: BART(min_leaf=0),
        lambda: BART(max_depth=0),
        lambda: BART(xbart_max_leaves=0),
        lambda: BART(seed=-1),
        lambda: BART().fit(X, y[:3]),
        lambda: BART("pbart").fit(X, y),
        lambda: BART().predict(X),
        lambda: results["bart"][0].predict_proba(X),
        lambda: results["bart"][0].predict(Xt[:, :2]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"bart: malformed calls refused {refused}/{len(bad_calls)}")
    print("bart demo passed (short MCMC chains: burn 60 + keep 90; "
          "binary burn 120 + keep 180)")


if __name__ == "__main__":
    main()
