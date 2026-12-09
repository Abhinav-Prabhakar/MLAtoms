"""TabNet — sequential attention with sparse feature masks.

Chapter:   19-tabular
Companion: tabnet.md
Tier 3 · 4 variants: tabnet, attentive_transformer, sparse_mask,
pretraining
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("tabnet", "attentive_transformer", "sparse_mask", "pretraining")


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


def _nonneg_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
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
    """Row-wise sparsemax over the last axis."""
    sorted_logits = np.sort(logits, axis=-1)[..., ::-1]
    cssv = np.cumsum(sorted_logits, axis=-1)
    dims = np.arange(1, logits.shape[-1] + 1)
    support = 1.0 + dims * sorted_logits > cssv
    k = np.sum(support, axis=-1, keepdims=True)
    tau = (np.take_along_axis(cssv, k - 1, axis=-1) - 1.0) / k
    return np.maximum(logits - tau, 0.0)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels > 0.5
    n_pos = float(pos.sum())
    n_neg = float(len(labels) - n_pos)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0)
                 / (n_pos * n_neg))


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


class TabNet:
    """Sequential decision steps, each selecting features by sparsemax.

    Step `s` feeds the attention state `a_s` through a small affine map,
    multiplies by a decaying feature prior, and normalises with
    sparsemax to get mask `M_s` (rows sum to 1, typically sparse). The
    masked row `x * M_s` enters a one-hidden-layer feature transformer;
    its output splits into a scalar decision contribution and the next
    attention state `a_{s+1}`. The prior is multiplied by
    `(reuse - M_s)` after each step so features are not re-selected
    indefinitely. The logit is the sum of step contributions.

    Parameters
    ----------
    variant : one of VARIANTS
        `tabnet` runs `n_steps` steps. `attentive_transformer` isolates
        the attentive mechanism with a single step. `sparse_mask`
        multiplies the mask-entropy penalty by 20. `pretraining` first
        trains step 0's encoder to reconstruct randomly masked features,
        then fine-tunes supervised (decoder discarded).
    n_steps : int, default 3
        Decision steps (forced to 1 for `attentive_transformer`).
    hidden : int, default 24
        Width of each step's feature transformer.
    reuse : float, default 1.3
        Prior decay factor gamma in `(gamma - M)`; must exceed 1.
    sparsity_coeff : float, default 0.05
        Weight on the mask entropy penalty.
    pretrain_epochs : int, default 80
        Masked-reconstruction epochs for the `pretraining` variant.
    epochs : int, default 250
        Supervised full-batch Adam epochs.
    lr : float, default 0.01
        Adam step size.
    seed : int, default 0
        Seeds initialisation and pretraining masks.

    Notes
    -----
    `fit(X, y)` takes `X` of shape (n, d), binary `y` of shape (n,).
    `masks(X)` returns shape (n_steps_effective, n, d) with rows
    summing to 1. The feature prior is treated as a constant in the
    backward pass (stop-gradient); see the companion notes.
    """

    def __init__(
        self,
        variant: str = "tabnet",
        *,
        n_steps: int = 3,
        hidden: int = 24,
        reuse: float = 1.3,
        sparsity_coeff: float = 0.05,
        pretrain_epochs: int = 80,
        epochs: int = 250,
        lr: float = 0.01,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_steps = _pos_int(n_steps, "n_steps")
        self.hidden = _pos_int(hidden, "hidden")
        reuse_value = _pos_float(reuse, "reuse")
        if reuse_value <= 1.0:
            raise ValueError("reuse must exceed 1 so (reuse - M) stays positive")
        self.reuse = reuse_value
        self.sparsity_coeff = _nonneg_float(sparsity_coeff, "sparsity_coeff")
        self.pretrain_epochs = _pos_int(pretrain_epochs, "pretrain_epochs")
        self.epochs = _pos_int(epochs, "epochs")
        self.lr = _pos_float(lr, "lr")
        self.seed = _seed_int(seed)
        self._fitted = False

    @property
    def eff_steps(self) -> int:
        return 1 if self.variant == "attentive_transformer" else self.n_steps

    @property
    def eff_sparsity(self) -> float:
        if self.variant == "sparse_mask":
            return 20.0 * self.sparsity_coeff
        return self.sparsity_coeff

    # -- build ------------------------------------------------------------- #
    def _build(self, d: int):
        rng = np.random.default_rng(self.seed)
        h = self.hidden
        p: dict[str, np.ndarray] = {"bias": np.zeros(1)}
        for s in range(self.eff_steps):
            p[f"s{s}.Wa"] = rng.normal(0.0, 0.3, (d, d))
            p[f"s{s}.ba"] = np.zeros(d)
            p[f"s{s}.W1"] = rng.normal(0.0, np.sqrt(2.0 / d), (d, h))
            p[f"s{s}.b1"] = np.zeros(h)
            p[f"s{s}.v"] = rng.normal(0.0, 1.0 / np.sqrt(h), h)
            p[f"s{s}.U"] = rng.normal(0.0, 0.3, (h, d))
        self.params_ = p
        self.n_params_ = int(sum(v.size for v in p.values()))
        return rng

    # -- forward ----------------------------------------------------------- #
    def _forward(self, xs: np.ndarray):
        p = self.params_
        n, d = xs.shape
        a = np.ones((n, d))
        prior = np.ones((n, d))
        logit = np.full(n, p["bias"][0])
        caches = []
        masks = []
        for s in range(self.eff_steps):
            logits = a @ p[f"s{s}.Wa"] + p[f"s{s}.ba"][None, :]
            mask = _sparsemax(logits * prior)
            xm = xs * mask
            pre = xm @ p[f"s{s}.W1"] + p[f"s{s}.b1"][None, :]
            hidden = np.maximum(pre, 0.0)
            contrib = hidden @ p[f"s{s}.v"]
            a_next = hidden @ p[f"s{s}.U"]
            caches.append((a, prior.copy(), mask, xm, pre, hidden))
            masks.append(mask)
            logit = logit + contrib
            prior = prior * (self.reuse - mask)
            a = a_next
        return logit, caches, np.array(masks)

    def _backward(self, d_logit: np.ndarray, xs: np.ndarray, caches):
        p = self.params_
        grads = {key: np.zeros_like(value) for key, value in p.items()}
        grads["bias"] = np.array([d_logit.sum()])
        d_a_next = np.zeros_like(xs)
        steps = len(caches)
        for s in reversed(range(steps)):
            a_in, prior, mask, xm, pre, hidden = caches[s]
            grads[f"s{s}.v"] = hidden.T @ d_logit
            grads[f"s{s}.U"] = hidden.T @ d_a_next
            d_hidden = d_logit[:, None] * p[f"s{s}.v"][None, :] \
                + d_a_next @ p[f"s{s}.U"].T
            d_pre = d_hidden * (pre > 0.0)
            grads[f"s{s}.W1"] = xm.T @ d_pre
            grads[f"s{s}.b1"] = d_pre.sum(axis=0)
            d_mask = (d_pre @ p[f"s{s}.W1"].T) * xs
            if self.eff_sparsity > 0.0:
                d_mask = d_mask + self.eff_sparsity * (
                    -(np.log(mask + 1e-9) + 1.0)) / (xs.shape[0] * steps)
            support = mask > 0.0
            counts = np.maximum(support.sum(axis=1, keepdims=True), 1)
            mean_support = np.sum(d_mask * support, axis=1,
                                  keepdims=True) / counts
            d_masked_logits = support * (d_mask - mean_support)
            d_logits = d_masked_logits * prior
            grads[f"s{s}.Wa"] = a_in.T @ d_logits
            grads[f"s{s}.ba"] = d_logits.sum(axis=0)
            d_a_next = d_logits @ p[f"s{s}.Wa"].T
        return grads

    # -- pretraining ------------------------------------------------------- #
    def _pretrain(self, xs: np.ndarray, rng: np.random.Generator) -> None:
        p = self.params_
        h, d = self.hidden, xs.shape[1]
        decoder = {
            "Wdec": rng.normal(0.0, np.sqrt(2.0 / h), (h, d)),
            "bdec": np.zeros(d),
        }
        tracked = {**{k: p[k] for k in ("s0.W1", "s0.b1")}, **decoder}
        opt = _Adam(tracked, self.lr)
        losses = []
        for _ in range(self.pretrain_epochs):
            keep = (rng.random(xs.shape) < 0.7).astype(float)
            dropped = 1.0 - keep
            xm = xs * keep
            pre = xm @ p["s0.W1"] + p["s0.b1"][None, :]
            hidden = np.maximum(pre, 0.0)
            recon = hidden @ decoder["Wdec"] + decoder["bdec"][None, :]
            count = max(float(dropped.sum()), 1.0)
            losses.append(float(np.sum(dropped * (recon - xs) ** 2) / count))
            d_recon = 2.0 * dropped * (recon - xs) / count
            grads = {
                "Wdec": hidden.T @ d_recon,
                "bdec": d_recon.sum(axis=0),
            }
            d_hidden = d_recon @ decoder["Wdec"].T
            d_pre = d_hidden * (pre > 0.0)
            grads["s0.W1"] = xm.T @ d_pre
            grads["s0.b1"] = d_pre.sum(axis=0)
            merged = {**{k: p[k] for k in ("s0.W1", "s0.b1")}, **decoder}
            opt.step(merged, grads)
        self.pretrain_losses_ = losses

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
        if not np.all(np.isin(lab, (0.0, 1.0))):
            raise ValueError("y must be binary 0/1")
        if lab.sum() < 2 or lab.sum() > lab.size - 2:
            raise ValueError("y needs both classes at least twice")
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

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, x, y) -> TabNet:
        """Train on `x` of shape (n, d) with binary `y` of shape (n,)."""
        arr, lab = self._check_xy(x, y)
        self.n_features_in_ = arr.shape[1]
        self.mean_ = arr.mean(axis=0)
        spread = arr.std(axis=0)
        self.scale_ = np.where(spread > 1e-12, spread, 1.0)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        rng = self._build(arr.shape[1])
        self.pretrain_losses_ = []
        if self.variant == "pretraining":
            self._pretrain(xs, rng)
        opt = _Adam(self.params_, self.lr)
        self.losses_ = []
        for _epoch in range(self.epochs):
            logit, caches, _masks = self._forward(xs)
            probs = _sigmoid(logit)
            eps = 1e-12
            loss = float(-np.mean(lab * np.log(probs + eps)
                                  + (1.0 - lab) * np.log(1.0 - probs + eps)))
            grads = self._backward((probs - lab) / lab.size, xs, caches)
            opt.step(self.params_, grads)
            self.losses_.append(loss)
        self._fitted = True
        return self

    def masks(self, x) -> np.ndarray:
        """Attention masks, shape (n_steps_effective, n, d); rows sum to 1."""
        xs = self._check_x(x)
        _logit, _caches, masks = self._forward(xs)
        return masks

    def predict_proba(self, x) -> np.ndarray:
        """Class-1 probabilities, shape (n,)."""
        xs = self._check_x(x)
        logit, _caches, _masks = self._forward(xs)
        return _sigmoid(logit)

    def predict(self, x) -> np.ndarray:
        """Binary labels 0/1, shape (n,)."""
        return (self.predict_proba(x) >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _logistic_auc(x_tr, y_tr, x_te, y_te) -> float:
    mean = x_tr.mean(axis=0)
    scale = np.where(x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0)
    d_tr = (x_tr - mean) / scale
    d_te = (x_te - mean) / scale
    w = np.zeros(d_tr.shape[1])
    b = 0.0
    for _ in range(400):
        probs = _sigmoid(d_tr @ w + b)
        err = probs - y_tr
        w -= 0.1 * (d_tr.T @ err / len(y_tr) + 0.01 * w)
        b -= 0.1 * float(err.mean())
    return _auc(_sigmoid(d_te @ w + b), y_te)


def main() -> None:
    rng = np.random.default_rng(0)
    n = 1100
    x = rng.normal(size=(n, 6))
    logit_true = (1.4 * x[:, 0] - 1.0 * x[:, 1] + 1.1 * x[:, 0] * x[:, 3]
                  + 0.8 * x[:, 5])
    y = (rng.random(n) < _sigmoid(logit_true)).astype(float)
    split = 700
    x_tr, y_tr, x_te, y_te = x[:split], y[:split], x[split:], y[split:]
    base_auc = _logistic_auc(x_tr, y_tr, x_te, y_te)
    print("tabnet. n=700 train, 400 test, signal in x0, x1, x3, x5")
    print(f"  linear logistic baseline AUC {base_auc:.3f}")

    models, aucs, sparsities = {}, {}, {}
    for variant in VARIANTS:
        model = TabNet(variant).fit(x_tr, y_tr)
        models[variant] = model
        aucs[variant] = _auc(model.predict_proba(x_te), y_te)
        m = model.masks(x_te)
        sparsities[variant] = float(np.mean(m == 0.0))
        print(f"  {variant:22s} AUC {aucs[variant]:.3f}  mask sparsity "
              f"{sparsities[variant]:.3f}  params {model.n_params_}")
    assert all(v > 0.60 for v in aucs.values()), aucs

    tab = models["tabnet"]
    m = tab.masks(x_te)
    assert m.shape == (tab.eff_steps, len(x_te), x.shape[1])
    assert np.allclose(m.sum(axis=-1), 1.0)
    print("  mask rows sum to 1 at every step: True")
    assert sparsities["tabnet"] > 0.05
    assert sparsities["sparse_mask"] >= sparsities["tabnet"] - 1e-9, sparsities
    print("  sparse_mask is at least as sparse as tabnet: True")

    pre = models["pretraining"]
    assert pre.pretrain_losses_[-1] < pre.pretrain_losses_[0]
    print(f"  pretraining reconstruction {pre.pretrain_losses_[0]:.3f} -> "
          f"{pre.pretrain_losses_[-1]:.3f}; supervised AUC "
          f"{aucs['pretraining']:.3f}")

    att = models["attentive_transformer"]
    assert att.masks(x_te).shape == (1, len(x_te), x.shape[1])
    print("  attentive_transformer is the single-step ablation: True")

    refused = 0
    bad_calls = [
        lambda: TabNet("tabnet_v2"),
        lambda: TabNet(n_steps=0),
        lambda: TabNet(hidden=0),
        lambda: TabNet(reuse=0.9),
        lambda: TabNet(sparsity_coeff=-1.0),
        lambda: TabNet(pretrain_epochs=0),
        lambda: TabNet(epochs=0),
        lambda: TabNet(lr=0.0),
        lambda: TabNet(seed=-1),
        lambda: TabNet().fit(x_tr[0], y_tr),
        lambda: TabNet().fit(x_tr, y_tr[:-1]),
        lambda: TabNet().fit(np.full_like(x_tr, np.nan), y_tr),
        lambda: TabNet().fit(x_tr[:30], y_tr[:30]),
        lambda: TabNet().fit(x_tr, np.full_like(y_tr, 0.5)),
        lambda: TabNet().fit(x_tr, np.zeros_like(y_tr)),
        lambda: TabNet().predict_proba(x_te),
        lambda: TabNet().masks(x_te),
        lambda: tab.predict_proba(x_te[:, :2]),
        lambda: tab.predict_proba(np.full_like(x_te, np.inf)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("tabnet demo passed")


if __name__ == "__main__":
    main()
