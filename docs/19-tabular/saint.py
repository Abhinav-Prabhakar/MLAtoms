"""SAINT — self-attention plus intersample attention for tabular rows.

Chapter:   19-tabular
Companion: saint.md
Tier 3 · 3 variants: saint, intersample_attention, contrastive_pretrain
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("saint", "intersample_attention", "contrastive_pretrain")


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
    """Multi-head self-attention over axis 1 of an (batch, seq, dim) tensor."""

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
        pre = x.reshape(-1, x.shape[-1]) @ p[f"{self.name}.first.W"] \
            + p[f"{self.name}.first.b"]
        hidden = np.maximum(pre, 0.0)
        out = (hidden @ p[f"{self.name}.second.W"]
               + p[f"{self.name}.second.b"]).reshape(x.shape)
        return out, (x, pre, hidden)

    def backward(self, gradient: np.ndarray, cache) -> np.ndarray:
        x, pre, hidden = cache
        p, g = self.parameters, self.gradients
        flat_x = x.reshape(-1, x.shape[-1])
        flat_g = gradient.reshape(-1, gradient.shape[-1])
        g[f"{self.name}.second.W"][...] = hidden.T @ flat_g
        g[f"{self.name}.second.b"][...] = flat_g.sum(axis=0)
        d_pre = (flat_g @ p[f"{self.name}.second.W"].T) * (pre > 0.0)
        g[f"{self.name}.first.W"][...] = flat_x.T @ d_pre
        g[f"{self.name}.first.b"][...] = d_pre.sum(axis=0)
        return (d_pre @ p[f"{self.name}.first.W"].T).reshape(x.shape)


class SAINT:
    """Feature tokens, intra-sample attention, intersample attention.

    Each row becomes tokens (linear numeric tokens plus categorical
    embeddings). One pre-norm block attends over features within each
    row (intra-sample/self-attention); a second block transposes the
    tensor and attends over rows within the batch for each feature
    token (intersample attention). Mean pooling over tokens feeds a
    binary head.

    Parameters
    ----------
    variant : one of VARIANTS
        `saint` is the full model. `intersample_attention` drops the
        intra-sample block, isolating intersample attention.
        `contrastive_pretrain` runs NT-Xent pretraining on two
        augmented views per row before supervised fine-tuning.
    d_model : int, default 16
        Token width.
    heads : int, default 2
        Attention heads (must divide `d_model`).
    batch_size : int, default 64
        Training minibatch; intersample attention acts within it, and
        within the whole input array at predict time.
    epochs : int, default 120
        Supervised epochs over the training rows.
    pretrain_epochs : int, default 40
        Contrastive epochs for the `contrastive_pretrain` variant.
    lr : float, default 0.01
        Adam step size.
    seed : int, default 0
        Seeds initialisation, shuffling and augmentations.

    Notes
    -----
    `fit(X, C, y)` takes numeric `X` (n, d_num), categorical codes
    `C` (n, d_cat) or None, binary `y` (n,). `encode(X, C)` returns
    final tokens of shape (n, n_tokens, d_model);
    `predict_proba(X, C)` returns shape (n,). Because intersample
    attention mixes rows, a row's prediction depends on the other
    rows passed alongside it.
    """

    def __init__(
        self,
        variant: str = "saint",
        *,
        d_model: int = 16,
        heads: int = 2,
        batch_size: int = 64,
        epochs: int = 120,
        pretrain_epochs: int = 40,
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
        self.batch_size = _pos_int(batch_size, "batch_size")
        self.epochs = _pos_int(epochs, "epochs")
        self.pretrain_epochs = _pos_int(pretrain_epochs, "pretrain_epochs")
        self.lr = _pos_float(lr, "lr")
        self.seed = _seed_int(seed)
        self.use_intra = variant != "intersample_attention"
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
            if n < 40:
                raise ValueError("need at least 40 rows")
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
        p: dict[str, np.ndarray] = {
            "num.W": rng.normal(0.0, 1.0, (d_num, dm)),
            "num.b": np.zeros((d_num, dm)),
        }
        for j, levels in enumerate(cat_levels):
            p[f"cat{j}"] = rng.normal(0.0, 0.5, (levels, dm))
        self.blocks: dict[str, object] = {}
        if self.use_intra:
            self.blocks["attn_in"] = _Attention("attn_in", dm, self.heads, rng)
            self.blocks["ffn_in"] = _FeedForward("ffn_in", dm, 2 * dm, rng)
        self.blocks["attn_out"] = _Attention("attn_out", dm, self.heads, rng)
        self.blocks["ffn_out"] = _FeedForward("ffn_out", dm, 2 * dm, rng)
        for block in self.blocks.values():
            p.update(block.parameters)
        p["head.W"] = rng.normal(0.0, 1.0 / np.sqrt(dm), (dm, 1))
        p["head.b"] = np.zeros(1)
        self.params_ = p
        self.gradients_ = {key: np.zeros_like(value) for key, value in p.items()}
        for block in self.blocks.values():
            self.gradients_.update(block.gradients)
        self.n_params_ = int(sum(v.size for v in p.values()))
        return rng

    def _zero_grads(self) -> None:
        for value in self.gradients_.values():
            value[...] = 0.0
        for block in self.blocks.values():
            for value in block.gradients.values():
                value[...] = 0.0

    # -- encoder ----------------------------------------------------------- #
    def _tokenise(self, xs: np.ndarray, cats: np.ndarray) -> np.ndarray:
        p = self.params_
        parts = [xs[:, :, None] * p["num.W"][None] + p["num.b"][None]]
        for j in range(cats.shape[1]):
            parts.append(p[f"cat{j}"][cats[:, j]][:, None, :])
        return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

    def _encode(self, xs: np.ndarray, cats: np.ndarray):
        h = self._tokenise(xs, cats)
        caches: dict[str, object] = {}
        if self.use_intra:
            normed, ln1 = _layer_norm(h)
            att_out, c_att = self.blocks["attn_in"].forward(normed)
            h1 = h + att_out
            normed2, ln2 = _layer_norm(h1)
            ff_out, c_ff = self.blocks["ffn_in"].forward(normed2)
            h = h1 + ff_out
            caches["intra"] = (ln1, c_att, ln2, c_ff)
        ht = h.transpose(1, 0, 2)
        normed3, ln3 = _layer_norm(ht)
        att2, c_att2 = self.blocks["attn_out"].forward(normed3)
        ht1 = ht + att2
        normed4, ln4 = _layer_norm(ht1)
        ff2, c_ff2 = self.blocks["ffn_out"].forward(normed4)
        ht2 = ht1 + ff2
        caches["inter"] = (ln3, c_att2, ln4, c_ff2)
        out = ht2.transpose(1, 0, 2)
        return out, caches

    def _encode_backward(self, d_out: np.ndarray, xs: np.ndarray,
                         cats: np.ndarray, caches) -> None:
        g = self.gradients_
        ln3, c_att2, ln4, c_ff2 = caches["inter"]
        d_ht2 = d_out.transpose(1, 0, 2)
        d_normed4 = self.blocks["ffn_out"].backward(d_ht2, c_ff2)
        d_ht1 = d_ht2 + _layer_norm_backward(d_normed4, ln4)
        d_normed3 = self.blocks["attn_out"].backward(d_ht1, c_att2)
        d_ht = d_ht1 + _layer_norm_backward(d_normed3, ln3)
        d_h = d_ht.transpose(1, 0, 2)
        if self.use_intra:
            ln1, c_att, ln2, c_ff = caches["intra"]
            d_normed2 = self.blocks["ffn_in"].backward(d_h, c_ff)
            d_h1 = d_h + _layer_norm_backward(d_normed2, ln2)
            d_normed = self.blocks["attn_in"].backward(d_h1, c_att)
            d_h = d_h1 + _layer_norm_backward(d_normed, ln1)
        d_num = d_h[:, :xs.shape[1], :]
        g["num.W"][...] = np.einsum("njm,nj->jm", d_num, xs)
        g["num.b"][...] = d_num.sum(axis=0)
        pos = xs.shape[1]
        for j in range(cats.shape[1]):
            grad_table = np.zeros_like(g[f"cat{j}"])
            np.add.at(grad_table, cats[:, j], d_h[:, pos + j, :])
            g[f"cat{j}"][...] = grad_table

    def encode(self, x, c=None) -> np.ndarray:
        """Final tokens for `x`, shape (n, n_tokens, d_model)."""
        if not self._fitted:
            raise RuntimeError("call fit before encode")
        arr, cats = self._check_parts(x, c, fitting=False)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        tokens, _caches = self._encode(xs, cats)
        return tokens.copy()

    # -- losses ------------------------------------------------------------ #
    def _supervised_step(self, xs, cats, y_batch, opt) -> float:
        tokens, caches = self._encode(xs, cats)
        pooled = tokens.mean(axis=1)
        logit = (pooled @ self.params_["head.W"]
                 + self.params_["head.b"])[:, 0]
        probs = _sigmoid(logit)
        loss = float(-np.mean(y_batch * np.log(probs + 1e-12)
                              + (1.0 - y_batch) * np.log(1.0 - probs + 1e-12)))
        self._zero_grads()
        d_logit = ((probs - y_batch) / y_batch.size)[:, None]
        self.gradients_["head.W"][...] = pooled.T @ d_logit
        self.gradients_["head.b"][...] = d_logit.sum(axis=0)
        d_pooled = d_logit @ self.params_["head.W"].T
        d_tokens = np.broadcast_to(
            d_pooled[:, None, :] / tokens.shape[1], tokens.shape).copy()
        self._encode_backward(d_tokens, xs, cats, caches)
        opt.step(self.params_, self.gradients_)
        return loss

    def _augment(self, xs: np.ndarray, cats: np.ndarray,
                 rng: np.random.Generator):
        xs_aug = xs + rng.normal(0.0, 0.1, size=xs.shape)
        drop = rng.random(xs.shape) < 0.15
        xs_aug = np.where(drop, 0.0, xs_aug)
        cats_aug = cats.copy()
        for j, levels in enumerate(self.cat_levels_):
            flip = rng.random(cats.shape[0]) < 0.15
            cats_aug[flip, j] = rng.integers(0, levels, size=int(flip.sum()))
        return xs_aug, cats_aug

    def _contrastive_step(self, xs, cats, rng, opt) -> float:
        xs1, c1 = self._augment(xs, cats, rng)
        xs2, c2 = self._augment(xs, cats, rng)
        xs_all = np.concatenate([xs1, xs2], axis=0)
        cats_all = np.concatenate([c1, c2], axis=0)
        tokens, caches = self._encode(xs_all, cats_all)
        reps = tokens.mean(axis=1)
        bsz = xs.shape[0]
        norms = np.maximum(np.linalg.norm(reps, axis=1, keepdims=True), 1e-12)
        unit = reps / norms
        tau = 0.5
        sims = (unit @ unit.T) / tau
        np.fill_diagonal(sims, -1e9)
        probs = _softmax(sims)
        partner = np.array([i + bsz if i < bsz else i - bsz
                            for i in range(2 * bsz)])
        rows = np.arange(2 * bsz)
        loss = float(-np.mean(sims[rows, partner]
                              - np.log(np.sum(np.exp(
                                  sims - sims.max(axis=1, keepdims=True)),
                                  axis=1)
                                  + 1e-12) - sims.max(axis=1)))
        d_sims = probs.copy()
        d_sims[rows, partner] -= 1.0
        d_sims = d_sims / (2 * bsz)
        np.fill_diagonal(d_sims, 0.0)
        d_unit = ((d_sims + d_sims.T) / tau) @ unit
        d_reps = (d_unit - unit * np.sum(d_unit * unit, axis=1,
                                         keepdims=True)) / norms
        self._zero_grads()
        d_tokens = np.broadcast_to(
            d_reps[:, None, :] / tokens.shape[1], tokens.shape).copy()
        self._encode_backward(d_tokens, xs_all, cats_all, caches)
        opt.step(self.params_, self.gradients_)
        return loss

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, x, c, y) -> SAINT:
        """Train on numeric `x`, categorical codes `c`, binary `y`."""
        arr, cats = self._check_parts(x, c, fitting=True)
        lab = self._check_y(y, arr.shape[0])
        self.n_numeric_ = arr.shape[1]
        self.n_cat_ = cats.shape[1]
        self.cat_levels_ = [int(cats[:, j].max()) + 1
                            for j in range(cats.shape[1])]
        self.mean_ = arr.mean(axis=0)
        spread = arr.std(axis=0)
        self.scale_ = np.where(spread > 1e-12, spread, 1.0)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        rng = self._build(self.n_numeric_, self.cat_levels_)
        n = xs.shape[0]
        self.pretrain_losses_ = []
        if self.variant == "contrastive_pretrain":
            opt = _Adam(self.params_, self.lr)
            for _epoch in range(self.pretrain_epochs):
                order = rng.permutation(n)
                epoch_loss = 0.0
                for start in range(0, n, 32):
                    idx = order[start:start + 32]
                    if idx.size < 4:
                        continue
                    epoch_loss += self._contrastive_step(
                        xs[idx], cats[idx], rng, opt) * idx.size
                self.pretrain_losses_.append(epoch_loss / n)
        opt = _Adam(self.params_, self.lr)
        self.losses_ = []
        for _epoch in range(self.epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                total += self._supervised_step(
                    xs[idx], cats[idx], lab[idx], opt) * idx.size
            self.losses_.append(total / n)
        self._fitted = True
        return self

    def predict_proba(self, x, c=None) -> np.ndarray:
        """Class-1 probabilities, shape (n,). Intersample context is `x`."""
        if not self._fitted:
            raise RuntimeError("call fit before predicting")
        arr, cats = self._check_parts(x, c, fitting=False)
        xs = (arr - self.mean_[None, :]) / self.scale_[None, :]
        tokens, _caches = self._encode(xs, cats)
        pooled = tokens.mean(axis=1)
        logit = (pooled @ self.params_["head.W"]
                 + self.params_["head.b"])[:, 0]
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
    print("saint. n=700 train, 400 test, 4 numeric + 2 categorical")
    print("  chance AUC 0.500")

    models, aucs = {}, {}
    for variant in VARIANTS:
        model = SAINT(variant).fit(x_tr, c_tr, y_tr)
        models[variant] = model
        aucs[variant] = _auc(model.predict_proba(x_te, c_te), y_te)
        print(f"  {variant:24s} AUC {aucs[variant]:.3f}  "
              f"params {model.n_params_}")
    assert all(v > 0.60 for v in aucs.values()), aucs
    print("  all variants beat the 0.500 chance level: True")

    pre = models["contrastive_pretrain"]
    assert pre.pretrain_losses_[-1] < pre.pretrain_losses_[0]
    print(f"  contrastive loss {pre.pretrain_losses_[0]:.3f} -> "
          f"{pre.pretrain_losses_[-1]:.3f}; supervised AUC "
          f"{aucs['contrastive_pretrain']:.3f} vs plain {aucs['saint']:.3f}")
    assert aucs["contrastive_pretrain"] >= aucs["saint"] - 0.10

    saint = models["saint"]
    enc = saint.encode(x_te[:8], c_te[:8])
    assert enc.shape == (8, 6, saint.d_model)
    print(f"  encoded token shape {enc.shape}: True")

    solo = saint.predict_proba(x_te[:1], c_te[:1])
    in_batch = saint.predict_proba(x_te[:1], c_te[:1])
    batched = saint.predict_proba(x_te, c_te)[:1]
    print(f"  row 0 probability alone {float(solo[0]):.4f}, in the full "
          f"batch {float(batched[0]):.4f} (batch {float(in_batch[0]):.4f})")
    assert abs(float(solo[0]) - float(batched[0])) > 1e-6

    refused = 0
    bad_calls = [
        lambda: SAINT("saint_v2"),
        lambda: SAINT(d_model=0),
        lambda: SAINT(heads=0),
        lambda: SAINT(d_model=10, heads=3),
        lambda: SAINT(batch_size=0),
        lambda: SAINT(epochs=0),
        lambda: SAINT(pretrain_epochs=0),
        lambda: SAINT(lr=0.0),
        lambda: SAINT(seed=-1),
        lambda: SAINT().fit(x_tr[0], c_tr, y_tr),
        lambda: SAINT().fit(x_tr, c_tr, y_tr[:-1]),
        lambda: SAINT().fit(np.full_like(x_tr, np.nan), c_tr, y_tr),
        lambda: SAINT().fit(x_tr[:30], c_tr[:30], y_tr[:30]),
        lambda: SAINT().fit(x_tr, c_tr.astype(float) + 0.5, y_tr),
        lambda: SAINT().fit(x_tr, c_tr, np.full_like(y_tr, 0.5)),
        lambda: SAINT().fit(x_tr, c_tr, np.zeros_like(y_tr)),
        lambda: SAINT().predict_proba(x_te, c_te),
        lambda: SAINT().encode(x_te, c_te),
        lambda: saint.predict_proba(x_te[:, :2], c_te),
        lambda: saint.predict_proba(np.full_like(x_te, np.inf), c_te),
        lambda: saint.predict_proba(x_te, np.full_like(c_te, 99)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("saint demo passed")


if __name__ == "__main__":
    main()
