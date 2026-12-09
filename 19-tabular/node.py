"""NODE — neural oblivious decision ensembles.

Chapter:   19-tabular
Companion: node.md
Tier 3 · 3 variants: node, oblivious_decision, ensemble
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("node", "oblivious_decision", "ensemble")


def _pos_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _pos_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _seed_int(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _sparsemax(logits: np.ndarray) -> np.ndarray:
    """Row-wise sparsemax over the last axis (entmax with alpha = 2)."""
    sorted_logits = np.sort(logits, axis=-1)[..., ::-1]
    cssv = np.cumsum(sorted_logits, axis=-1)
    dims = np.arange(1, logits.shape[-1] + 1)
    support = 1.0 + dims * sorted_logits > cssv
    k = np.sum(support, axis=-1, keepdims=True)
    tau = (np.take_along_axis(cssv, k - 1, axis=-1) - 1.0) / k
    return np.maximum(logits - tau, 0.0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


class _Adam:
    """Adam over a dict of parameter arrays, updated in place."""

    def __init__(self, params: dict[str, np.ndarray], lr: float) -> None:
        self.lr = lr
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray],
             grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for key, value in params.items():
            grad = grads[key]
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad**2
            first = self.m[key] / (1.0 - 0.9**self.t)
            second = self.v[key] / (1.0 - 0.999**self.t)
            value -= self.lr * first / (np.sqrt(second) + 1e-8)


class NODE:
    """Ensemble of oblivious trees trained by gradient descent.

    In an oblivious tree every node at the same depth splits on the
    same feature with the same threshold, so a depth-`D` tree is fully
    described by `D` feature choices, `D` thresholds and `2**D` leaf
    values. NODE makes the choices differentiable: level `l` mixes
    features with sparsemax weights `alpha_l` (or softmax, for the
    `oblivious_decision` ablation), splits softly at a learned
    threshold, and each leaf value is weighted by the product of the
    soft routing probabilities along its path.

    Parameters
    ----------
    variant : one of VARIANTS
        `node` trains `n_trees` sparsemax trees jointly. 
        `oblivious_decision` is a single softmax-routed tree.
        `ensemble` trains sparsemax trees sequentially, each on the
        residuals left by the trees before it (boosting style).
    n_trees : int, default 12
        Trees in the ensemble (forced to 1 for `oblivious_decision`).
    depth : int, default 4
        Levels per tree, hence `2**depth` leaves.
    tau : float, default 0.5
        Temperature of the soft split sigmoid.
    epochs : int, default 350
        Full-batch epochs for joint training.
    epochs_per_tree : int, default 90
        Epochs per tree under the sequential `ensemble` schedule.
    lr : float, default 0.02
        Adam step size.
    seed : int, default 0
        Seeds initialisation.

    Notes
    -----
    `fit(X, y)` standardises both. After fitting, `tree_features_`
    has shape (n_trees_effective, depth) and gives the argmax feature
    chosen at each level — one feature per level per tree, the
    oblivious invariant. `predict(X)` returns shape (n,).
    """

    def __init__(
        self,
        variant: str = "node",
        *,
        n_trees: int = 12,
        depth: int = 4,
        tau: float = 0.5,
        epochs: int = 350,
        epochs_per_tree: int = 90,
        lr: float = 0.02,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_trees = _pos_int(n_trees, "n_trees")
        self.depth = _pos_int(depth, "depth")
        self.tau = _pos_float(tau, "tau")
        self.epochs = _pos_int(epochs, "epochs")
        self.epochs_per_tree = _pos_int(epochs_per_tree, "epochs_per_tree")
        self.lr = _pos_float(lr, "lr")
        self.seed = _seed_int(seed)
        self._fitted = False

    @property
    def eff_trees(self) -> int:
        return 1 if self.variant == "oblivious_decision" else self.n_trees

    @property
    def use_softmax(self) -> bool:
        return self.variant == "oblivious_decision"

    # -- forward ----------------------------------------------------------- #
    def _route_probs(self, logits: np.ndarray) -> np.ndarray:
        return _softmax(logits) if self.use_softmax else _sparsemax(logits)

    def _forward(self, xs: np.ndarray):
        p = self.params_
        alpha = self._route_probs(p["A"])                # (T, D, d)
        u = np.einsum("tdj,nj->ntd", alpha, xs)          # (n, T, D)
        s = _sigmoid((u - p["thr"][None, :, :]) / self.tau)
        probs = np.ones((xs.shape[0], self.eff_trees, 1))
        for level in range(self.depth):
            s_l = s[:, :, level][:, :, None]
            probs = np.concatenate([probs * (1.0 - s_l), probs * s_l], axis=-1)
        tree_out = np.einsum("ntl,tl->nt", probs, p["leaf"])
        pred = p["bias"][0] + tree_out.sum(axis=1)
        cache = (alpha, s, probs)
        return pred, tree_out, cache

    def _backward(self, dout: np.ndarray, xs: np.ndarray, cache):
        alpha, s, probs = cache
        p = self.params_
        grads = {key: np.zeros_like(value) for key, value in p.items()}
        grads["bias"] = np.array([dout.sum()])
        dout_tree = np.broadcast_to(dout[:, None], (len(dout), self.eff_trees))
        grads["leaf"] = np.einsum("nt,ntl->tl", dout_tree, probs)
        d_probs = dout_tree[:, :, None] * p["leaf"][None, :, :]
        eps = 1e-6
        s_clip = np.clip(s, eps, 1.0 - eps)
        grad_u = np.empty_like(s)
        leaves = probs.shape[-1]
        for level in range(self.depth):
            bit = ((np.arange(leaves) >> (self.depth - 1 - level)) & 1)
            coeff = np.where(bit[None, None, :] == 1,
                             1.0 / s_clip[:, :, level][:, :, None],
                             -1.0 / (1.0 - s_clip[:, :, level][:, :, None]))
            grad_s = np.sum(d_probs * probs * coeff, axis=-1)
            grad_u[:, :, level] = grad_s * s[:, :, level] * (
                1.0 - s[:, :, level]) / self.tau
        grads["thr"] = -np.sum(grad_u, axis=0)
        grad_alpha = np.einsum("ntd,nj->tdj", grad_u, xs)
        if self.use_softmax:
            inner = np.sum(alpha * grad_alpha, axis=-1, keepdims=True)
            grads["A"] = alpha * (grad_alpha - inner)
        else:
            support = alpha > 0.0
            counts = np.maximum(support.sum(axis=-1, keepdims=True), 1)
            mean_support = np.sum(grad_alpha * support, axis=-1,
                                  keepdims=True) / counts
            grads["A"] = support * (grad_alpha - mean_support)
        return grads

    # -- checks ------------------------------------------------------------ #
    def _check_xy(self, x, y):
        arr = np.asarray(x, dtype=float)
        lab = np.asarray(y, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if lab.ndim != 1 or lab.size != arr.shape[0]:
            raise ValueError("y must be one-dimensional with one entry per row")
        if arr.shape[0] < 40:
            raise ValueError("need at least 40 rows")
        if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(lab)):
            raise ValueError("x and y must be finite")
        if np.all(lab == lab[0]):
            raise ValueError("y must not be constant")
        return arr, lab

    def _check_x(self, x) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit before predicting")
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have shape (n, {self.n_features_in_})")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must be finite")
        return (arr - self.mean_[None, :]) / self.scale_[None, :]

    # -- fit --------------------------------------------------------------- #
    def _build(self, d: int):
        rng = np.random.default_rng(self.seed)
        t, depth = self.eff_trees, self.depth
        self.params_ = {
            "A": rng.normal(0.0, 1.0, (t, depth, d)),
            "thr": np.zeros((t, depth)),
            "leaf": rng.normal(0.0, 0.1, (t, 2**depth)),
            "bias": np.zeros(1),
        }
        self.n_params_ = int(sum(v.size for v in self.params_.values()))

    def _train_epochs(self, xs, ys, steps: int, opt, keys=None) -> float:
        loss = np.inf
        for _ in range(steps):
            pred, _tree_out, cache = self._forward(xs)
            resid = pred - ys
            loss = float(np.mean(resid**2))
            dout = 2.0 * resid / resid.size
            grads = self._backward(dout, xs, cache)
            if keys is None:
                opt.step(self.params_, grads)
            else:
                opt.step(keys[0], keys[1](grads))
            self.losses_.append(loss)
        return loss

    def fit(self, x, y) -> NODE:
        """Train the oblivious ensemble on `x` of shape (n, d)."""
        arr, lab = self._check_xy(x, y)
        self.n_features_in_ = arr.shape[1]
        self.mean_ = arr.mean(axis=0)
        spread = arr.std(axis=0)
        self.scale_ = np.where(spread > 1e-12, spread, 1.0)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        self.y_mean_ = float(lab.mean())
        self.y_scale_ = float(lab.std()) or 1.0
        ys = (lab - self.y_mean_) / self.y_scale_
        self._build(arr.shape[1])
        self.losses_ = []
        if self.variant == "ensemble":
            for tree in range(self.eff_trees):
                view = {
                    "A": self.params_["A"][tree],
                    "thr": self.params_["thr"][tree],
                    "leaf": self.params_["leaf"][tree],
                }
                if tree == 0:
                    bias_view = {"bias": self.params_["bias"]}
                    all_view = {**view, **bias_view}
                else:
                    all_view = view

                def slice_grads(full, view=all_view, tree=tree):
                    out = {}
                    for key in view:
                        if key == "bias":
                            out[key] = full[key]
                        else:
                            out[key] = full[key][tree]
                    return out

                opt = _Adam(all_view, self.lr)
                self._train_epochs(xs, ys, self.epochs_per_tree, opt,
                                   keys=(all_view, slice_grads))
        else:
            opt = _Adam(self.params_, self.lr)
            self._train_epochs(xs, ys, self.epochs, opt)
        alpha = self._route_probs(self.params_["A"])
        self.alpha_ = alpha
        self.tree_features_ = np.argmax(alpha, axis=-1)
        self._fitted = True
        return self

    def predict(self, x) -> np.ndarray:
        """Predict shape (n,) for `x` of shape (n, d)."""
        xs = self._check_x(x)
        pred, _tree_out, _cache = self._forward(xs)
        return pred * self.y_scale_ + self.y_mean_


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _ridge_mse(x_tr, y_tr, x_te, y_te) -> float:
    mean = x_tr.mean(axis=0)
    scale = np.where(x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0)
    d_tr = np.hstack([(x_tr - mean) / scale, np.ones((len(x_tr), 1))])
    d_te = np.hstack([(x_te - mean) / scale, np.ones((len(x_te), 1))])
    pen = np.eye(d_tr.shape[1])
    pen[-1, -1] = 0.0
    coef = np.linalg.solve(d_tr.T @ d_tr + pen, d_tr.T @ y_tr)
    return float(np.mean((d_te @ coef - y_te) ** 2))


def main() -> None:
    rng = np.random.default_rng(0)
    n = 900
    x = rng.normal(size=(n, 5))
    y = (1.8 * np.sin(x[:, 0]) + 1.2 * x[:, 1] * x[:, 2]
         - 0.8 * x[:, 3] ** 2 + rng.normal(0.0, 0.4, size=n))
    split = 600
    x_tr, y_tr, x_te, y_te = x[:split], y[:split], x[split:], y[split:]
    mean_mse = float(np.mean((y_te - y_tr.mean()) ** 2))
    ridge_mse = _ridge_mse(x_tr, y_tr, x_te, y_te)
    print("node. n=600 train, 300 test, depth-4 oblivious trees")
    print(f"  mean predictor MSE {mean_mse:.3f}   linear ridge MSE {ridge_mse:.3f}")

    models, mses = {}, {}
    for variant in VARIANTS:
        model = NODE(variant).fit(x_tr, y_tr)
        models[variant] = model
        mse = float(np.mean((model.predict(x_te) - y_te) ** 2))
        mses[variant] = mse
        print(f"  {variant:22s} MSE {mse:.3f}  trees {model.eff_trees}  "
              f"params {model.n_params_}")
    assert all(v < mean_mse for v in mses.values()), mses
    assert mses["ensemble"] <= mses["oblivious_decision"] + 0.05, mses
    print("  sequential ensemble no worse than the single tree: True")

    for variant, model in models.items():
        feats = model.tree_features_
        assert feats.shape == (model.eff_trees, model.depth), variant
        assert np.all((feats >= 0) & (feats < x.shape[1]))
    print("  one argmax feature per level per tree (oblivious): True")

    node_model = models["node"]
    zero_frac = float(np.mean(node_model.alpha_ == 0.0))
    print(f"  sparsemax routing zeros {zero_frac:.3f} of feature weights")
    assert zero_frac > 0.0
    single = models["oblivious_decision"]
    assert float(np.mean(single.alpha_ == 0.0)) == 0.0
    print("  softmax single tree routing is dense: True")

    assert node_model.losses_[-1] < node_model.losses_[0]
    print(f"  node train loss {node_model.losses_[0]:.3f} -> "
          f"{node_model.losses_[-1]:.3f}")

    refused = 0
    bad_calls = [
        lambda: NODE("oblivious"),
        lambda: NODE(n_trees=0),
        lambda: NODE(depth=0),
        lambda: NODE(tau=0.0),
        lambda: NODE(epochs=0),
        lambda: NODE(epochs_per_tree=0),
        lambda: NODE(lr=0.0),
        lambda: NODE(seed=-1),
        lambda: NODE().fit(x_tr[0], y_tr),
        lambda: NODE().fit(x_tr, y_tr[:-1]),
        lambda: NODE().fit(np.full_like(x_tr, np.nan), y_tr),
        lambda: NODE().fit(x_tr[:30], y_tr[:30]),
        lambda: NODE().fit(x_tr, np.full_like(y_tr, 1.0)),
        lambda: NODE().predict(x_te),
        lambda: node_model.predict(x_te[:, :2]),
        lambda: node_model.predict(np.full_like(x_te, np.inf)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("node demo passed")


if __name__ == "__main__":
    main()
