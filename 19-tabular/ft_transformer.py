"""FT-Transformer — feature tokeniser plus transformer encoder for rows.

Chapter:   19-tabular
Companion: ft_transformer.md
Tier 2 · 4 variants: ft_transformer, feature_tokenizer,
numerical_embedding, cls_token
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ft_transformer", "feature_tokenizer", "numerical_embedding",
            "cls_token")
PLR_KNOTS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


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


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


def _layer_norm(x: np.ndarray):
    centred = x - x.mean(axis=-1, keepdims=True)
    inverse = 1.0 / np.sqrt((centred**2).mean(axis=-1, keepdims=True) + 1e-5)
    return centred * inverse, (centred, inverse)


def _layer_norm_backward(gradient: np.ndarray, cache) -> np.ndarray:
    centred, inverse = cache
    width = gradient.shape[-1]
    scaled = (gradient * centred).sum(axis=-1, keepdims=True)
    total = gradient.sum(axis=-1, keepdims=True)
    return (inverse / width) * (
        width * gradient - total - centred * inverse**2 * scaled)


def _affine(name: str, inputs: int, outputs: int, rng: np.random.Generator):
    scale = np.sqrt(2.0 / inputs)
    return {f"{name}.W": rng.normal(0.0, scale, (inputs, outputs)),
            f"{name}.b": np.zeros(outputs)}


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


class _Attention:
    """Multi-head self-attention over feature tokens, shape (n, L, dim)."""

    def __init__(self, name: str, dim: int, heads: int,
                 rng: np.random.Generator):
        if dim % heads:
            raise ValueError("d_model must divide evenly into heads")
        self.name = name
        self.dim = dim
        self.heads = heads
        self.depth = dim // heads
        self.scale = 1.0 / np.sqrt(self.depth)
        self.parameters = {}
        for tag in ("q", "k", "v", "o"):
            self.parameters.update(_affine(f"{name}.{tag}", dim, dim, rng))
        self.gradients = {key: np.zeros_like(value)
                          for key, value in self.parameters.items()}

    def forward(self, x: np.ndarray):
        batch, length, dim = x.shape
        p = self.parameters
        heads, depth = self.heads, self.depth
        q = (x @ p[f"{self.name}.q.W"] + p[f"{self.name}.q.b"]).reshape(
            batch, length, heads, depth).transpose(0, 2, 1, 3)
        k = (x @ p[f"{self.name}.k.W"] + p[f"{self.name}.k.b"]).reshape(
            batch, length, heads, depth).transpose(0, 2, 1, 3)
        v = (x @ p[f"{self.name}.v.W"] + p[f"{self.name}.v.b"]).reshape(
            batch, length, heads, depth).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        weights = _softmax(scores)
        context = weights @ v
        merged = context.transpose(0, 2, 1, 3).reshape(batch, length, dim)
        out = merged @ p[f"{self.name}.o.W"] + p[f"{self.name}.o.b"]
        cache = (x, q, k, v, weights, merged, batch, length)
        return out, cache

    def backward(self, gradient: np.ndarray, cache) -> np.ndarray:
        x, q, k, v, weights, merged, batch, length = cache
        p, g = self.parameters, self.gradients
        dim = self.dim
        g[f"{self.name}.o.W"][...] = merged.reshape(-1, dim).T @ gradient.reshape(
            -1, dim)
        g[f"{self.name}.o.b"][...] = gradient.sum(axis=(0, 1))
        d_merged = gradient @ p[f"{self.name}.o.W"].T
        d_context = d_merged.reshape(batch, length, self.heads,
                                     self.depth).transpose(0, 2, 1, 3)
        d_weights = d_context @ v.transpose(0, 1, 3, 2)
        d_v = weights.transpose(0, 1, 3, 2) @ d_context
        d_scores = weights * (d_weights - np.sum(d_weights * weights,
                                                 axis=-1, keepdims=True))
        d_scores = d_scores * self.scale
        d_q = d_scores @ k
        d_k = d_scores.transpose(0, 1, 3, 2) @ q
        dq = d_q.transpose(0, 2, 1, 3).reshape(batch * length, dim)
        dk = d_k.transpose(0, 2, 1, 3).reshape(batch * length, dim)
        dv = d_v.transpose(0, 2, 1, 3).reshape(batch * length, dim)
        flat_x = x.reshape(batch * length, dim)
        for tag, delta in (("q", dq), ("k", dk), ("v", dv)):
            g[f"{self.name}.{tag}.W"][...] = flat_x.T @ delta
            g[f"{self.name}.{tag}.b"][...] = delta.sum(axis=0)
        dx = (dq @ p[f"{self.name}.q.W"].T + dk @ p[f"{self.name}.k.W"].T
              + dv @ p[f"{self.name}.v.W"].T)
        return dx.reshape(batch, length, dim)


class _FeedForward:
    """Two affine maps with a ReLU between them."""

    def __init__(self, name: str, dim: int, hidden: int,
                 rng: np.random.Generator):
        self.name = name
        self.parameters = {**_affine(f"{name}.first", dim, hidden, rng),
                           **_affine(f"{name}.second", hidden, dim, rng)}
        self.gradients = {key: np.zeros_like(value)
                          for key, value in self.parameters.items()}

    def forward(self, x: np.ndarray):
        p = self.parameters
        pre = x @ p[f"{self.name}.first.W"] + p[f"{self.name}.first.b"]
        hidden = np.maximum(pre, 0.0)
        out = hidden @ p[f"{self.name}.second.W"] + p[f"{self.name}.second.b"]
        return out, (x, pre, hidden)

    def backward(self, gradient: np.ndarray, cache) -> np.ndarray:
        x, pre, hidden = cache
        p, g = self.parameters, self.gradients
        g[f"{self.name}.second.W"][...] = hidden.reshape(-1, hidden.shape[-1]).T \
            @ gradient.reshape(-1, gradient.shape[-1])
        g[f"{self.name}.second.b"][...] = gradient.sum(axis=(0, 1))
        d_hidden = gradient @ p[f"{self.name}.second.W"].T
        d_pre = d_hidden * (pre > 0.0)
        g[f"{self.name}.first.W"][...] = x.reshape(-1, x.shape[-1]).T \
            @ d_pre.reshape(-1, d_pre.shape[-1])
        g[f"{self.name}.first.b"][...] = d_pre.sum(axis=(0, 1))
        return d_pre @ p[f"{self.name}.first.W"].T


class FTTransformer:
    """Feature tokeniser plus one transformer encoder layer, binary labels.

    Numeric columns become tokens `x_j * w_j + b_j` (or piecewise-linear
    `relu` basis tokens under `numerical_embedding`); categorical
    columns become embedding-table tokens. Tokens are optionally
    prepended with a learned CLS token, optionally passed through one
    pre-norm transformer encoder layer, then pooled (CLS token or mean)
    into a binary head trained with cross-entropy.

    Parameters
    ----------
    variant : one of VARIANTS
        `ft_transformer`: linear numeric tokens, encoder, mean pool.
        `feature_tokenizer`: linear numeric tokens, mean pool, no
        encoder and no CLS token (tokeniser ablation).
        `numerical_embedding`: piecewise-linear numeric tokens,
        encoder, CLS pool.
        `cls_token`: linear numeric tokens, encoder, CLS pool.
    d_model : int, default 24
        Token width.
    heads : int, default 2
        Attention heads (must divide `d_model`).
    epochs : int, default 250
        Full-batch Adam epochs.
    lr : float, default 0.01
        Adam step size.
    seed : int, default 0
        Seeds initialisation.

    Notes
    -----
    `fit(X, C, y)` takes numeric `X` of shape (n, d_num), integer-coded
    categoricals `C` of shape (n, d_cat) (or None), binary `y` of shape
    (n,). `tokenize(X, C)` returns shape (n, n_tokens, d_model).
    `predict_proba(X, C)` returns shape (n,).
    """

    def __init__(
        self,
        variant: str = "ft_transformer",
        *,
        d_model: int = 24,
        heads: int = 2,
        epochs: int = 250,
        lr: float = 0.01,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.d_model = _pos_int(d_model, "d_model")
        self.heads = _pos_int(heads, "heads")
        if self.d_model % self.heads:
            raise ValueError("d_model must divide evenly into heads")
        self.epochs = _pos_int(epochs, "epochs")
        self.lr = _pos_float(lr, "lr")
        self.seed = _seed_int(seed)
        self.use_transformer = variant != "feature_tokenizer"
        self.use_cls = variant in ("numerical_embedding", "cls_token")
        self.use_plr = variant == "numerical_embedding"
        self._fitted = False

    # -- checks ------------------------------------------------------------ #
    def _check_parts(self, x, c, fitting: bool):
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must be finite")
        n = arr.shape[0]
        if c is None:
            cats = np.zeros((n, 0), dtype=int)
        else:
            raw = np.asarray(c)
            if raw.ndim != 2 or raw.shape[0] != n:
                raise ValueError("categorical matrix must share the row count")
            values = raw.astype(float)
            if not np.all(np.isfinite(values)):
                raise ValueError("categorical codes must be finite")
            if np.any(values != np.round(values)) or np.any(values < 0):
                raise ValueError("categorical codes must be non-negative integers")
            cats = values.astype(int)
        if fitting:
            if arr.shape[1] < 1:
                raise ValueError("need at least one numeric column")
        elif arr.shape[1] != self.n_numeric_ or cats.shape[1] != self.n_cat_:
            raise ValueError("x and categorical widths changed since fit")
        if not fitting and cats.size:
            for j, levels in enumerate(self.cat_levels_):
                if int(cats[:, j].max()) >= levels:
                    raise ValueError("unseen categorical level at predict time")
        return arr, cats

    def _check_y(self, y, n: int) -> np.ndarray:
        lab = np.asarray(y, dtype=float)
        if lab.ndim != 1 or lab.size != n:
            raise ValueError("y must be one-dimensional with one entry per row")
        if not np.all(np.isin(lab, (0.0, 1.0))):
            raise ValueError("y must be binary 0/1")
        if lab.sum() < 2 or lab.sum() > lab.size - 2:
            raise ValueError("y needs both classes at least twice")
        return lab

    # -- build ------------------------------------------------------------- #
    def _build(self, d_num: int, cat_levels: list[int]):
        rng = np.random.default_rng(self.seed)
        dm = self.d_model
        p: dict[str, np.ndarray] = {}
        if self.use_plr:
            basis = len(PLR_KNOTS) + 1
            p["num.W"] = rng.normal(0.0, 0.5 / np.sqrt(basis), (d_num, basis, dm))
        else:
            p["num.W"] = rng.normal(0.0, 1.0, (d_num, dm))
        p["num.b"] = np.zeros((d_num, dm))
        for j, levels in enumerate(cat_levels):
            p[f"cat{j}"] = rng.normal(0.0, 0.5, (levels, dm))
        if self.use_cls:
            p["cls"] = rng.normal(0.0, 0.5, (1, dm))
        self.attn = _Attention("attn", dm, self.heads, rng) \
            if self.use_transformer else None
        self.ffn = _FeedForward("ffn", dm, 2 * dm, rng) \
            if self.use_transformer else None
        p["head.W"] = rng.normal(0.0, 1.0 / np.sqrt(dm), (dm, 1))
        p["head.b"] = np.zeros(1)
        if self.use_transformer:
            p.update(self.attn.parameters)
            p.update(self.ffn.parameters)
        self.params_ = p
        self.gradients_ = {key: np.zeros_like(value) for key, value in p.items()}
        if self.use_transformer:
            self.gradients_.update(self.attn.gradients)
            self.gradients_.update(self.ffn.gradients)
        self.n_params_ = int(sum(v.size for v in p.values()))

    # -- tokeniser --------------------------------------------------------- #
    def _numeric_basis(self, xs: np.ndarray) -> np.ndarray:
        relus = np.maximum(xs[:, :, None] - PLR_KNOTS[None, None, :], 0.0)
        return np.concatenate([xs[:, :, None], relus], axis=2)

    def _tokenise(self, xs: np.ndarray, cats: np.ndarray):
        p = self.params_
        if self.use_plr:
            phi = self._numeric_basis(xs)
            num_tok = np.einsum("ndb,dbm->ndm", phi, p["num.W"]) + p["num.b"][None]
        else:
            phi = xs[:, :, None]
            num_tok = xs[:, :, None] * p["num.W"][None] + p["num.b"][None]
        parts = [num_tok]
        for j in range(cats.shape[1]):
            parts.append(p[f"cat{j}"][cats[:, j]][:, None, :])
        tokens = np.concatenate(parts, axis=1) if len(parts) > 1 else num_tok
        if self.use_cls:
            cls_tok = np.broadcast_to(p["cls"][None], (xs.shape[0], 1, self.d_model))
            tokens = np.concatenate([cls_tok, tokens], axis=1)
        return tokens, phi

    def tokenize(self, x, c=None) -> np.ndarray:
        """Feature tokens for `x`, shape (n, n_tokens, d_model)."""
        if not self._fitted:
            raise RuntimeError("call fit before tokenize")
        arr, cats = self._check_parts(x, c, fitting=False)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        tokens, _phi = self._tokenise(xs, cats)
        return tokens.copy()

    # -- forward / backward ------------------------------------------------ #
    def _forward(self, xs: np.ndarray, cats: np.ndarray):
        tokens, phi = self._tokenise(xs, cats)
        caches = []
        hidden = tokens
        if self.use_transformer:
            normed, ln1 = _layer_norm(hidden)
            att_out, att_cache = self.attn.forward(normed)
            mid = hidden + att_out
            normed2, ln2 = _layer_norm(mid)
            ff_out, ff_cache = self.ffn.forward(normed2)
            hidden = mid + ff_out
            caches = (ln1, att_cache, ln2, ff_cache)
        pooled = hidden.mean(axis=1)
        if self.use_cls:
            pooled = hidden[:, 0, :]
        logit = pooled @ self.params_["head.W"] + self.params_["head.b"]
        return logit[:, 0], (phi, caches, pooled, hidden.shape)

    def _backward(self, d_logit: np.ndarray, xs: np.ndarray,
                  cats: np.ndarray, cache) -> None:
        phi, caches, pooled, hidden_shape = cache
        p, g = self.params_, self.gradients_
        d_logit = d_logit[:, None]
        g["head.W"][...] = pooled.T @ d_logit
        g["head.b"][...] = d_logit.sum(axis=0)
        d_pooled = d_logit @ p["head.W"].T
        n, length, dm = hidden_shape
        if self.use_cls:
            d_hidden = np.zeros((n, length, dm))
            d_hidden[:, 0, :] = d_pooled
        else:
            d_hidden = np.broadcast_to(
                d_pooled[:, None, :] / length, (n, length, dm)).copy()
        if self.use_transformer:
            ln1, att_cache, ln2, ff_cache = caches
            d_normed2 = self.ffn.backward(d_hidden, ff_cache)
            d_mid = d_hidden + _layer_norm_backward(d_normed2, ln2)
            d_normed = self.attn.backward(d_mid, att_cache)
            d_hidden = d_mid + _layer_norm_backward(d_normed, ln1)
        if self.use_cls:
            g["cls"][...] = d_hidden[:, 0, :].sum(axis=0, keepdims=True)
            d_tokens = d_hidden[:, 1:, :]
        else:
            d_tokens = d_hidden
        d_num = d_tokens[:, :xs.shape[1], :]
        if self.use_plr:
            g["num.W"][...] = np.einsum("njm,njb->jbm", d_num, phi)
        else:
            g["num.W"][...] = np.einsum("njm,nj->jm", d_num, xs)
        g["num.b"][...] = d_num.sum(axis=0)
        pos = xs.shape[1]
        for j in range(cats.shape[1]):
            grad_table = np.zeros_like(g[f"cat{j}"])
            np.add.at(grad_table, cats[:, j], d_tokens[:, pos + j, :])
            g[f"cat{j}"][...] = grad_table

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, x, c, y) -> FTTransformer:
        """Train on numeric `x`, categorical codes `c`, binary labels `y`."""
        arr, cats = self._check_parts(x, c, fitting=True)
        lab = self._check_y(y, arr.shape[0])
        self.n_numeric_ = arr.shape[1]
        self.n_cat_ = cats.shape[1]
        self.cat_levels_ = [int(cats[:, j].max()) + 1 if cats.shape[0]
                            else 0 for j in range(cats.shape[1])]
        self.mean_ = arr.mean(axis=0)
        spread = arr.std(axis=0)
        self.scale_ = np.where(spread > 1e-12, spread, 1.0)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        self._build(self.n_numeric_, self.cat_levels_)
        opt = _Adam(self.params_, self.lr)
        self.losses_ = []
        for _epoch in range(self.epochs):
            logit, cache = self._forward(xs, cats)
            probs = _sigmoid(logit)
            eps = 1e-12
            loss = float(-np.mean(lab * np.log(probs + eps)
                                  + (1.0 - lab) * np.log(1.0 - probs + eps)))
            self._zero_grads()
            self._backward((probs - lab) / lab.size, xs, cats, cache)
            # blocks write into their own gradient dicts; sync before stepping
            if self.use_transformer:
                for source in (self.attn.gradients, self.ffn.gradients):
                    for key, value in source.items():
                        self.gradients_[key][...] = value
            opt.step(self.params_, self.gradients_)
            self.losses_.append(loss)
        self._fitted = True
        return self

    def _zero_grads(self) -> None:
        for value in self.gradients_.values():
            value[...] = 0.0
        if self.use_transformer:
            for source in (self.attn.gradients, self.ffn.gradients):
                for value in source.values():
                    value[...] = 0.0

    def predict_proba(self, x, c=None) -> np.ndarray:
        """Class-1 probabilities, shape (n,)."""
        if not self._fitted:
            raise RuntimeError("call fit before predicting")
        arr, cats = self._check_parts(x, c, fitting=False)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        logit, _cache = self._forward(xs, cats)
        return _sigmoid(logit)

    def predict(self, x, c=None) -> np.ndarray:
        """Binary labels 0/1, shape (n,)."""
        return (self.predict_proba(x, c) >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels > 0.5
    n_pos = float(pos.sum())
    n_neg = float(len(labels) - n_pos)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0)
                 / (n_pos * n_neg))


def _logistic_auc(x_tr, c_tr, y_tr, x_te, c_te, y_te) -> float:
    def design(x, c):
        xs = (x - x_tr.mean(axis=0)) / np.where(
            x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0)
        blocks = [xs]
        for j in range(c.shape[1]):
            levels = int(c_tr[:, j].max()) + 1
            onehot = np.zeros((len(x), levels))
            onehot[np.arange(len(x)), c[:, j]] = 1.0
            blocks.append(onehot)
        return np.hstack(blocks)

    d_tr, d_te = design(x_tr, c_tr), design(x_te, c_te)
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
    x = rng.normal(size=(n, 4))
    c0 = rng.integers(0, 4, size=n)
    c1 = rng.integers(0, 2, size=n)
    cat_effect = np.array([-1.2, 0.3, 1.0, -0.4])
    logit_true = (1.2 * x[:, 0] - 0.9 * x[:, 1] + 1.0 * x[:, 0] * x[:, 2]
                  + cat_effect[c0] + 0.8 * c1)
    y = (rng.random(n) < _sigmoid(logit_true)).astype(float)
    cats = np.column_stack([c0, c1])
    split = 700
    x_tr, c_tr, y_tr = x[:split], cats[:split], y[:split]
    x_te, c_te, y_te = x[split:], cats[split:], y[split:]
    base_auc = _logistic_auc(x_tr, c_tr, y_tr, x_te, c_te, y_te)
    print("ft_transformer. n=700 train, 400 test, 4 numeric + 2 categorical")
    print(f"  linear logistic baseline AUC {base_auc:.3f}")

    models, aucs = {}, {}
    for variant in VARIANTS:
        model = FTTransformer(variant, epochs=250).fit(x_tr, c_tr, y_tr)
        models[variant] = model
        aucs[variant] = _auc(model.predict_proba(x_te, c_te), y_te)
        ntok = model.tokenize(x_te[:2], c_te[:2]).shape
        print(f"  {variant:22s} AUC {aucs[variant]:.3f}  "
              f"params {model.n_params_}  tokens {ntok}")
    assert all(v > 0.60 for v in aucs.values()), aucs
    print("  all four ablations beat the 0.500 chance level: True")

    cls_model = models["cls_token"]
    tok = cls_model.tokenize(x_te[:5], c_te[:5])
    assert tok.shape == (5, 7, cls_model.d_model)
    plain_tok = models["feature_tokenizer"].tokenize(x_te[:5], c_te[:5])
    assert plain_tok.shape == (5, 6, cls_model.d_model)
    print("  CLS variant carries 7 tokens (6 features + CLS), "
          "tokeniser-only carries 6: True")

    ft_model = models["ft_transformer"]
    assert ft_model.losses_[-1] < ft_model.losses_[0]
    print(f"  ft_transformer train loss {ft_model.losses_[0]:.3f} -> "
          f"{ft_model.losses_[-1]:.3f}")

    refused = 0
    bad_calls = [
        lambda: FTTransformer("ftt"),
        lambda: FTTransformer(d_model=0),
        lambda: FTTransformer(heads=0),
        lambda: FTTransformer(d_model=10, heads=3),
        lambda: FTTransformer(epochs=0),
        lambda: FTTransformer(lr=0.0),
        lambda: FTTransformer(seed=-1),
        lambda: FTTransformer().fit(x_tr[0], c_tr, y_tr),
        lambda: FTTransformer().fit(x_tr, c_tr, y_tr[:-1]),
        lambda: FTTransformer().fit(np.full_like(x_tr, np.nan), c_tr, y_tr),
        lambda: FTTransformer().fit(x_tr, c_tr.astype(float) + 0.5, y_tr),
        lambda: FTTransformer().fit(x_tr, -c_tr - 1, y_tr),
        lambda: FTTransformer().fit(x_tr, c_tr, np.full_like(y_tr, 0.5)),
        lambda: FTTransformer().fit(x_tr, c_tr, np.zeros_like(y_tr)),
        lambda: FTTransformer().predict_proba(x_te, c_te),
        lambda: FTTransformer().tokenize(x_te, c_te),
        lambda: ft_model.predict_proba(x_te[:, :2], c_te),
        lambda: ft_model.predict_proba(np.full_like(x_te, np.inf), c_te),
        lambda: ft_model.predict_proba(x_te, np.full_like(c_te, 99)),
        lambda: ft_model.tokenize(x_te, c_te[:, :1]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("ft_transformer demo passed")


if __name__ == "__main__":
    main()
