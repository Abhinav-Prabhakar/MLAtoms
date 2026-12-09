"""TabM — parameter-efficient MLP ensembling in one packed model.

Chapter:   19-tabular
Companion: tabm.md
Tier 3 · 4 variants: tabm, tabm_mini, tabm_packed, parameter_efficient
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("tabm", "tabm_mini", "tabm_packed", "parameter_efficient")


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


def _frac(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in [0, 1)")
    return number


def _seed_int(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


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


class TabM:
    """One shared MLP backbone hosting `n_members` implicit members.

    Each hidden layer is BatchEnsemble-style: a shared weight `W` with
    per-member input/output scaling vectors `r`, `s`, so member `k`
    computes `act(s_k * (W (r_k * x_k)) + b_k)` on its own packed copy
    of the batch. Members also get independent dropout masks during
    training. The prediction is the mean over members.

    Parameters
    ----------
    variant : one of VARIANTS
        `tabm` uses per-member biases and per-member linear heads.
        `tabm_packed` shares the layer biases (members differ only
        through `r`, `s`, dropout and heads) — all members live in one
        packed (K, n, h) tensor. `parameter_efficient` additionally
        shares a single head across members. `tabm_mini` shrinks the
        backbone to one hidden layer of half width.
    n_members : int, default 16
        Ensemble size hosted in the packed tensor.
    width : int, default 32
        Hidden width (halved for `tabm_mini`).
    depth : int, default 2
        Hidden layers (forced to 1 for `tabm_mini`).
    dropout : float, default 0.1
        Per-member dropout rate on hidden activations.
    epochs : int, default 250
        Full-batch Adam epochs.
    lr : float, default 0.01
        Adam step size.
    seed : int, default 0
        Seeds initialisation and dropout masks.

    Notes
    -----
    `fit(X, y)` takes `X` of shape (n, d), `y` of shape (n,), and
    standardises `X`. `predict_members(X)` returns shape
    (n_members, n); `predict(X)` returns the member mean, shape (n,).
    `n_params_` counts every stored array, shared or per-member.
    """

    def __init__(
        self,
        variant: str = "tabm",
        *,
        n_members: int = 16,
        width: int = 32,
        depth: int = 2,
        dropout: float = 0.1,
        epochs: int = 250,
        lr: float = 0.01,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_members = _pos_int(n_members, "n_members")
        self.width = _pos_int(width, "width")
        self.depth = _pos_int(depth, "depth")
        self.dropout = _frac(dropout, "dropout")
        self.epochs = _pos_int(epochs, "epochs")
        self.lr = _pos_float(lr, "lr")
        self.seed = _seed_int(seed)
        self._per_member_bias = variant in ("tabm", "tabm_mini")
        self._per_member_head = variant != "parameter_efficient"
        self._fitted = False

    # -- architecture ------------------------------------------------------ #
    @property
    def eff_width(self) -> int:
        return max(8, self.width // 2) if self.variant == "tabm_mini" else self.width

    @property
    def eff_depth(self) -> int:
        return 1 if self.variant == "tabm_mini" else self.depth

    def _build(self, d_in: int):
        rng = np.random.default_rng(self.seed)
        k = self.n_members
        params: dict[str, np.ndarray] = {}
        dims = [d_in] + [self.eff_width] * self.eff_depth
        for layer in range(self.eff_depth):
            fan_in, fan_out = dims[layer], dims[layer + 1]
            scale = np.sqrt(2.0 / fan_in)
            params[f"l{layer}.W"] = rng.normal(0.0, scale, (fan_in, fan_out))
            params[f"l{layer}.r"] = np.ones((k, fan_in))
            params[f"l{layer}.s"] = np.ones((k, fan_out))
            if self._per_member_bias:
                params[f"l{layer}.b"] = np.zeros((k, fan_out))
            else:
                params[f"l{layer}.b"] = np.zeros(fan_out)
        width = self.eff_width
        if self._per_member_head:
            params["head.W"] = rng.normal(0.0, 1.0 / np.sqrt(width), (k, width))
            params["head.b"] = np.zeros(k)
        else:
            params["head.W"] = rng.normal(0.0, 1.0 / np.sqrt(width), width)
            params["head.b"] = np.zeros(1)
        self.params_ = params
        self.n_params_ = int(sum(v.size for v in params.values()))
        return rng

    # -- forward ----------------------------------------------------------- #
    def _forward(self, xs: np.ndarray, training: bool,
                 rng: np.random.Generator):
        p = self.params_
        act = np.broadcast_to(xs[None, :, :],
                              (self.n_members, xs.shape[0], xs.shape[1])).copy()
        caches = []
        for layer in range(self.eff_depth):
            r = p[f"l{layer}.r"]
            s = p[f"l{layer}.s"]
            w = p[f"l{layer}.W"]
            scaled_in = act * r[:, None, :]
            pre = np.matmul(scaled_in, w) * s[:, None, :]
            bias = p[f"l{layer}.b"]
            pre = pre + (bias[:, None, :] if bias.ndim == 2 else bias[None, None, :])
            act_next = np.maximum(pre, 0.0)
            mask = None
            if training and self.dropout > 0.0:
                keep = 1.0 - self.dropout
                mask = (rng.random(act_next.shape) < keep).astype(float) / keep
                act_next = act_next * mask
            caches.append((act, scaled_in, pre, mask))
            act = act_next
        if self._per_member_head:
            out = np.einsum("knh,kh->kn", act, p["head.W"]) + p["head.b"][:, None]
        else:
            out = act @ p["head.W"] + p["head.b"][0]
        return out, (caches, act)

    def _zero_grads(self) -> dict[str, np.ndarray]:
        return {key: np.zeros_like(value) for key, value in self.params_.items()}

    def _backward(self, dout: np.ndarray, cache) -> dict[str, np.ndarray]:
        caches, final_act = cache
        p = self.params_
        grads = self._zero_grads()
        if self._per_member_head:
            grads["head.W"] = np.einsum("kn,knh->kh", dout, final_act)
            grads["head.b"] = dout.sum(axis=1)
            d_act = dout[:, :, None] * p["head.W"][:, None, :]
        else:
            grads["head.W"] = np.einsum("kn,knh->h", dout, final_act)
            grads["head.b"] = np.array([dout.sum()])
            d_act = dout[:, :, None] * p["head.W"][None, None, :]
        for layer in reversed(range(self.eff_depth)):
            act_in, scaled_in, pre, mask = caches[layer]
            if mask is not None:
                d_act = d_act * mask
            d_pre = d_act * (pre > 0.0)
            s = p[f"l{layer}.s"]
            w = p[f"l{layer}.W"]
            r = p[f"l{layer}.r"]
            grads[f"l{layer}.s"] = np.sum(d_pre * (np.matmul(scaled_in, w)),
                                          axis=1)
            d_shared = d_pre * s[:, None, :]
            bias = p[f"l{layer}.b"]
            if bias.ndim == 2:
                grads[f"l{layer}.b"] = d_pre.sum(axis=1)
            else:
                grads[f"l{layer}.b"] = d_pre.sum(axis=(0, 1))
            grads[f"l{layer}.W"] = np.einsum("kni,kno->io", scaled_in, d_shared)
            d_scaled = np.matmul(d_shared, w.T)
            grads[f"l{layer}.r"] = np.sum(d_scaled * act_in, axis=1)
            d_act = d_scaled * r[:, None, :]
        return grads

    # -- checks ------------------------------------------------------------ #
    def _check_xy(self, x, y):
        arr = np.asarray(x, dtype=float)
        lab = np.asarray(y, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if lab.ndim != 1 or lab.size != arr.shape[0]:
            raise ValueError("y must be one-dimensional with one entry per row")
        if arr.shape[0] < 20:
            raise ValueError("need at least 20 rows")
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

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, x, y) -> TabM:
        """Train all packed members jointly on `x` of shape (n, d)."""
        arr, lab = self._check_xy(x, y)
        self.n_features_in_ = arr.shape[1]
        self.mean_ = arr.mean(axis=0)
        spread = arr.std(axis=0)
        self.scale_ = np.where(spread > 1e-12, spread, 1.0)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        rng = self._build(arr.shape[1])
        opt = _Adam(self.params_, self.lr)
        self.losses_ = []
        for _epoch in range(self.epochs):
            out, cache = self._forward(xs, True, rng)
            resid = out - lab[None, :]
            loss = float(np.mean(resid**2))
            dout = 2.0 * resid / resid.size
            grads = self._backward(dout, cache)
            opt.step(self.params_, grads)
            self.losses_.append(loss)
        self._fitted = True
        return self

    def predict_members(self, x) -> np.ndarray:
        """Per-member predictions, shape (n_members, n)."""
        xs = self._check_x(x)
        out, _cache = self._forward(xs, False, np.random.default_rng(self.seed))
        return out

    def predict(self, x) -> np.ndarray:
        """Mean-over-members prediction, shape (n,)."""
        return self.predict_members(x).mean(axis=0)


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
    n = 1000
    x = rng.normal(size=(n, 6))
    y = (np.sin(x[:, 0]) + 1.2 * x[:, 1] * x[:, 2] + 0.7 * x[:, 3] ** 2
         - 0.5 * x[:, 4] + rng.normal(0.0, 0.4, size=n))
    split = 700
    x_tr, y_tr, x_te, y_te = x[:split], y[:split], x[split:], y[split:]
    mean_mse = float(np.mean((y_te - y_tr.mean()) ** 2))
    ridge_mse = _ridge_mse(x_tr, y_tr, x_te, y_te)
    print("tabm. n=700 train, 300 test, regression on 6 numeric features")
    print(f"  mean predictor MSE {mean_mse:.3f}   linear ridge MSE {ridge_mse:.3f}")

    models, mses = {}, {}
    for variant in VARIANTS:
        model = TabM(variant).fit(x_tr, y_tr)
        models[variant] = model
        mse = float(np.mean((model.predict(x_te) - y_te) ** 2))
        mses[variant] = mse
        print(f"  {variant:22s} MSE {mse:.3f}  params {model.n_params_}")
    assert all(v < mean_mse for v in mses.values())
    assert all(v < ridge_mse for v in mses.values()), mses

    params = {name: m.n_params_ for name, m in models.items()}
    assert params["tabm_mini"] < params["tabm"]
    assert params["parameter_efficient"] < params["tabm_packed"] < params["tabm"]
    print("  parameter counts: mini < packed < full, efficient shares head: True")

    model = models["tabm"]
    members = model.predict_members(x_te)
    assert members.shape == (model.n_members, len(x_te))
    member_mses = np.mean((members - y_te[None, :]) ** 2, axis=1)
    ens_mse = float(np.mean((members.mean(axis=0) - y_te) ** 2))
    assert ens_mse <= float(member_mses.mean()) + 1e-9
    diversity = float(np.mean(np.std(members, axis=0)))
    print(f"  ensemble MSE {ens_mse:.3f} <= mean member MSE "
          f"{float(member_mses.mean()):.3f}; member spread {diversity:.3f}")
    assert diversity > 1e-3

    losses = model.losses_
    assert losses[-1] < losses[0]
    print(f"  train loss {losses[0]:.3f} -> {losses[-1]:.3f}")

    refused = 0
    bad_calls = [
        lambda: TabM("mlp_ens"),
        lambda: TabM(n_members=0),
        lambda: TabM(width=0),
        lambda: TabM(depth=0),
        lambda: TabM(dropout=1.0),
        lambda: TabM(dropout=-0.1),
        lambda: TabM(epochs=0),
        lambda: TabM(lr=0.0),
        lambda: TabM(seed=-1),
        lambda: TabM().fit(x_tr[0], y_tr),
        lambda: TabM().fit(x_tr, y_tr[:-1]),
        lambda: TabM().fit(np.full_like(x_tr, np.nan), y_tr),
        lambda: TabM().fit(x_tr[:15], y_tr[:15]),
        lambda: TabM().fit(x_tr, np.full_like(y_tr, 2.0)),
        lambda: TabM().predict(x_te),
        lambda: model.predict(x_te[:, :2]),
        lambda: model.predict(np.full_like(x_te, np.inf)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("tabm demo passed")


if __name__ == "__main__":
    main()
