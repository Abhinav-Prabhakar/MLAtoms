"""Autoregressive generation — factorise a distribution pixel by pixel.

Chapter:   14-generative
Companion: autoregressive_gen.md
Tier 3 · 4 variants: pixelcnn, gated_pixelcnn, pixelcnn_pp, masked_attention
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("pixelcnn", "gated_pixelcnn", "pixelcnn_pp", "masked_attention")

SIZE = 4
LENGTH = 2
CHANNELS = 16
D_MODEL = 32
BATCH = 64
STEPS = 3000
LR = 2e-3
N_TRAIN = 4096
N_TEST = 1024
N_SAMPLES = 512
START = 2

# The four variants differ only in the block that turns context into features.
CONFIG = {
    "pixelcnn": {"block": "conv", "gated": 0, "vertical": 0, "layers": 3},
    "gated_pixelcnn": {"block": "conv", "gated": 1, "vertical": 0, "layers": 3},
    "pixelcnn_pp": {"block": "conv", "gated": 0, "vertical": 1, "layers": 5},
    "masked_attention": {"block": "attention", "gated": 0, "vertical": 0,
                         "layers": 2},
}


# --------------------------------------------------------------------------- #
# Data: one bar per image, uniform over position and orientation
# --------------------------------------------------------------------------- #
def make_bars(seed: int, n: int, size: int = SIZE,
              length: int = LENGTH) -> np.ndarray:
    """Return (n, size, size, 1) binary images, each one bar of `length`."""
    if length > size:
        raise ValueError("length must not exceed size")
    rng = np.random.default_rng(seed)
    x = np.zeros((n, size, size, 1))
    horizontal = rng.random(n) < 0.5
    line = rng.integers(0, size, n)
    start = rng.integers(0, size - length + 1, n)
    for i in range(n):
        if horizontal[i]:
            x[i, line[i], start[i]:start[i] + length, 0] = 1.0
        else:
            x[i, start[i]:start[i] + length, line[i], 0] = 1.0
    return x


def is_bar(image: np.ndarray, length: int = LENGTH) -> bool:
    """True when the on-pixels are one contiguous horizontal or vertical run."""
    bits = np.asarray(image)[..., 0]
    ys, xs = np.nonzero(bits)
    if len(ys) != length:
        return False
    horizontal = len(set(ys.tolist())) == 1 and xs.max() - xs.min() == length - 1
    vertical = len(set(xs.tolist())) == 1 and ys.max() - ys.min() == length - 1
    return bool(horizontal or vertical)


def valid_fraction(samples: np.ndarray, length: int = LENGTH) -> float:
    return float(np.mean([is_bar(s, length) for s in samples]))


def count_configs(size: int = SIZE, length: int = LENGTH) -> int:
    """How many images `make_bars` can produce."""
    return 2 * size * (size - length + 1)


def exact_nll(images: np.ndarray, test: np.ndarray) -> float:
    """Negative log-likelihood of `test` under the uniform bar distribution.

    Enumerates the finite support, so this is the entropy of the data's own
    distribution -- the best any model of this data can do.
    """
    seqs = np.asarray(images)[..., 0].reshape(len(images), -1)
    bits = np.asarray(test)[..., 0].reshape(len(test), -1)
    logp = np.zeros(len(bits))
    active = np.ones((len(bits), len(seqs)), dtype=bool)
    for p in range(seqs.shape[1]):
        prior = active / active.sum(axis=1, keepdims=True)
        p1 = np.clip((prior * seqs[None, :, p]).sum(axis=1), 1e-12, 1.0 - 1e-12)
        b = bits[:, p]
        logp += b * np.log(p1) + (1.0 - b) * np.log1p(-p1)
        active &= seqs[None, :, p] == b[:, None]
    return float(-logp.mean())


def prefix_table(images: np.ndarray) -> tuple:
    """Every prefix in the support, with the exact next-pixel probability.

    The right answer is a count, not a fit: among the images that share the
    prefix, what fraction has the next pixel on. Ambiguous prefixes (the first
    pixel of a bar) get 0.5; forced ones get 0 or 1.
    """
    seqs = np.asarray(images)[..., 0].reshape(len(images), -1)
    seen: dict = {}
    for row in seqs:
        for p in range(len(row)):
            seen.setdefault(tuple(row[:p].tolist()), p)
    x = np.zeros((len(seen), *np.asarray(images).shape[1:]))
    pos = np.zeros(len(seen), dtype=int)
    want = np.zeros(len(seen))
    for i, (key, p) in enumerate(seen.items()):
        x[i, ..., 0].reshape(-1)[:p] = key
        pos[i] = p
        want[i] = seqs[(seqs[:, :p] == np.array(key)).all(axis=1), p].mean()
    return x, pos, want


# --------------------------------------------------------------------------- #
# Masked convolutions
# --------------------------------------------------------------------------- #
def _im2col(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Gather every kh-by-kw patch; returns (n, H, W, kh*kw*C)."""
    n, h, w, c = x.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    cols = [xp[:, dy:dy + h, dx:dx + w, :]
            for dy in range(kh) for dx in range(kw)]
    return np.stack(cols, axis=3).reshape(n, h, w, kh * kw * c)


def _col2im(dcols: np.ndarray, shape: tuple, kh: int, kw: int) -> np.ndarray:
    """Adjoint of `_im2col`: scatter-add patch gradients back to pixels."""
    n, h, w, c = shape
    ph, pw = kh // 2, kw // 2
    out = np.zeros((n, h + 2 * ph, w + 2 * pw, c))
    idx = 0
    for dy in range(kh):
        for dx in range(kw):
            out[:, dy:dy + h, dx:dx + w, :] += dcols[..., idx * c:(idx + 1) * c]
            idx += 1
    return out[:, ph:ph + h, pw:pw + w, :]


def _mask(kh: int, kw: int, c: int, kind: str) -> np.ndarray:
    """(kh*kw*c, 1) 0/1 mask over patch taps.

    Type "A" sees pixels strictly before the centre in raster order, "B" also
    sees the centre (used only on hidden layers, never on the input), and the
    "vertical"/"horizontal" masks are the two halves of a 3x3 type-A mask.
    """
    ph, pw = kh // 2, kw // 2
    rows = []
    for dy in range(kh):
        for dx in range(kw):
            if kind == "vertical":
                ok = dy < ph
            elif kind == "horizontal":
                ok = dy == ph and dx < pw
            elif dy < ph:
                ok = True
            elif dy > ph:
                ok = False
            else:
                ok = dx < pw or (kind == "B" and dx == pw)
            rows.append(np.full(c, 1.0 if ok else 0.0))
    return np.concatenate(rows)[:, None]


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, m: np.ndarray,
          kh: int, kw: int) -> tuple:
    cols = _im2col(x, kh, kw)
    z = cols.reshape(-1, w.shape[0]) @ (w * m) + b
    n, h, wd, _ = x.shape
    return z.reshape(n, h, wd, -1), (cols, x.shape, w, m, kh, kw)


def _conv_back(cache: tuple, dz: np.ndarray) -> tuple:
    cols, shape, w, m, kh, kw = cache
    flat = dz.reshape(-1, dz.shape[-1])
    dw = cols.reshape(-1, w.shape[0]).T @ flat * m
    db = flat.sum(axis=0)
    dcols = (flat @ (w * m).T).reshape(cols.shape)
    return _col2im(dcols, shape, kh, kw), dw, db


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


class _Adam:
    def __init__(self, params: dict, lr: float = LR) -> None:
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        c1 = 1.0 - 0.9 ** self.t
        c2 = 1.0 - 0.999 ** self.t
        for key in params:
            self.m[key] = 0.9 * self.m[key] + 0.1 * grads[key]
            self.v[key] = 0.999 * self.v[key] + 0.001 * grads[key] ** 2
            params[key] -= self.lr * (self.m[key] / c1) / (
                np.sqrt(self.v[key] / c2) + 1e-8)


def _check_images(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 4 or x.shape[-1] != 1:
        raise ValueError("x must have shape (n, h, w, 1)")
    if x.shape[1] != x.shape[2] or x.shape[1] < 2:
        raise ValueError("images must be square and at least 2x2")
    if not np.all((x == 0.0) | (x == 1.0)):
        raise ValueError("images must be binary")
    return x


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class Autoregressive:
    """A causal pixel model: one binary logit per position, raster order."""

    def __init__(self, variant: str = "pixelcnn", *, size: int = SIZE,
                 channels: int = CHANNELS, layers: int | None = None,
                 d_model: int = D_MODEL, batch: int = BATCH,
                 train_steps: int = STEPS, lr: float = LR, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if layers is None:
            layers = CONFIG[variant]["layers"]
        for name, value in (("size", size), ("channels", channels),
                            ("layers", layers), ("d_model", d_model),
                            ("batch", batch), ("train_steps", train_steps)):
            if not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        self.variant = variant
        self.size = int(size)
        self.channels = int(channels)
        self.layers = int(layers)
        self.d_model = int(d_model)
        self.batch = int(batch)
        self.train_steps = int(train_steps)
        self.lr = float(lr)
        self.seed = seed
        self.params: dict = {}
        self.fitted = False

    # -- initialisation ------------------------------------------------------- #
    def _init(self, rng: np.random.Generator) -> dict:
        cfg = CONFIG[self.variant]
        p: dict = {}
        if cfg["block"] == "attention":
            p["E"] = rng.normal(0.0, 0.1, (START + 1, self.d_model))
            p["P"] = rng.normal(0.0, 0.01, (self.size ** 2, self.d_model))
            for key in ("Wq", "Wk", "Wv"):
                p[key] = rng.normal(0.0, 1.0 / np.sqrt(self.d_model),
                                    (self.d_model, self.d_model))
            p["W1"] = rng.normal(0.0, 1.0 / np.sqrt(self.d_model),
                                 (self.d_model, self.d_model))
            p["b1"] = np.full(self.d_model, 0.1)
            p["W2"] = rng.normal(0.0, 1.0 / np.sqrt(self.d_model),
                                 (self.d_model, 1))
            p["b2"] = np.zeros(1)
            return p
        c = self.channels
        if cfg["vertical"]:
            for j in range(self.layers):
                tag = "" if j == 0 else str(j)
                cin = 1 if j == 0 else c
                p[f"Wv{tag}"] = rng.normal(0.0, np.sqrt(2.0 / (3 * cin)),
                                           (3 * cin, c))
                p[f"bv{tag}"] = np.full(c, 0.1)
                p[f"Wh{tag}"] = rng.normal(0.0, np.sqrt(2.0 / (3 * cin)),
                                           (3 * cin, c))
                p[f"bh{tag}"] = np.full(c, 0.1)
                if j > 0:
                    p[f"Wc{tag}"] = rng.normal(0.0, np.sqrt(2.0 / c), (c, c))
                    p[f"bc{tag}"] = np.full(c, 0.1)
        else:
            p["W_in"] = rng.normal(0.0, np.sqrt(2.0 / 9.0), (9, c))
            p["b_in"] = np.full(c, 0.1)
            for j in range(1, self.layers):
                p[f"W{j}"] = rng.normal(0.0, np.sqrt(2.0 / (9.0 * c)), (9 * c, c))
                p[f"b{j}"] = np.full(c, 0.1)
                if cfg["gated"]:
                    p[f"V{j}"] = rng.normal(0.0, np.sqrt(2.0 / (9.0 * c)),
                                            (9 * c, c))
                    p[f"c{j}"] = np.full(c, 0.1)
        p["Wo"] = rng.normal(0.0, 1.0 / np.sqrt(c), (c, 1))
        p["bo"] = np.zeros(1)
        return p

    # -- forward -------------------------------------------------------------- #
    def _forward(self, x: np.ndarray) -> tuple:
        cfg = CONFIG[self.variant]
        if cfg["block"] == "attention":
            return self._attention(x)
        p = self.params
        caches = []
        if cfg["vertical"]:
            hidden = x
            for j in range(self.layers):
                tag = "" if j == 0 else str(j)
                cin = hidden.shape[-1]
                mv = _mask(3, 1, cin, "vertical")
                mh = _mask(1, 3, cin, "horizontal")
                zv, cv = _conv(hidden, p[f"Wv{tag}"], p[f"bv{tag}"], mv, 3, 1)
                zh, ch = _conv(hidden, p[f"Wh{tag}"], p[f"bh{tag}"], mh, 1, 3)
                z = zv + zh
                cc = None
                if j > 0:
                    zc, cc = _conv(hidden, p[f"Wc{tag}"], p[f"bc{tag}"],
                                   np.ones((self.channels, 1)), 1, 1)
                    z = z + zc
                hidden = np.maximum(z, 0.0)
                caches.append(("vh", tag, z, cc, cv, ch))
        else:
            z, cc = _conv(x, p["W_in"], p["b_in"], _mask(3, 3, 1, "A"), 3, 3)
            hidden = np.maximum(z, 0.0)
            caches.append(("relu", "", z, cc))
            m = _mask(3, 3, self.channels, "B")
            for j in range(1, self.layers):
                if cfg["gated"]:
                    za, ca = _conv(hidden, p[f"W{j}"], p[f"b{j}"], m, 3, 3)
                    zb, cb = _conv(hidden, p[f"V{j}"], p[f"c{j}"], m, 3, 3)
                    hidden = np.tanh(za) * _sigmoid(zb)
                    caches.append(("gate", str(j), za, zb, ca, cb))
                else:
                    z, cc = _conv(hidden, p[f"W{j}"], p[f"b{j}"], m, 3, 3)
                    hidden = np.maximum(z, 0.0)
                    caches.append(("relu", str(j), z, cc))
        logits, out_cache = _conv(hidden, p["Wo"], p["bo"],
                                  np.ones((self.channels, 1)), 1, 1)
        return logits[..., 0], (caches, out_cache)

    def _attention(self, x: np.ndarray) -> tuple:
        p = self.params
        n, h, w, _ = x.shape
        bits = x[..., 0].reshape(n, h * w)
        seq = np.concatenate([np.full((n, 1), START), bits[:, :-1]],
                             axis=1).astype(int)
        tokens = p["E"][seq] + p["P"][None]
        q = tokens @ p["Wq"]
        k = tokens @ p["Wk"]
        v = tokens @ p["Wv"]
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.d_model)
        future = np.triu(np.ones((h * w, h * w)), k=1).astype(bool)
        scores = np.where(future[None], -1e30, scores)
        scores = scores - scores.max(axis=2, keepdims=True)
        attn = np.exp(scores)
        attn = attn / attn.sum(axis=2, keepdims=True)
        out = attn @ v
        pre = out @ p["W1"] + p["b1"]
        mid = np.maximum(pre, 0.0)
        logits = (mid @ p["W2"] + p["b2"])[..., 0]
        return logits.reshape(n, h, w), (seq, tokens, q, k, v, attn, out,
                                         pre, mid)

    # -- backward ------------------------------------------------------------- #
    def _backward(self, cache: tuple, dlogits: np.ndarray) -> dict:
        if CONFIG[self.variant]["block"] == "attention":
            return self._attention_back(cache, dlogits)
        caches, out_cache = cache
        grads = {}
        dh, grads["Wo"], grads["bo"] = _conv_back(out_cache,
                                                  dlogits[..., None])
        for item in reversed(caches):
            kind, tag = item[0], item[1]
            if kind == "relu":
                z, cc = item[2], item[3]
                dh, dw, db = _conv_back(cc, dh * (z > 0.0))
                grads["W_in" if tag == "" else f"W{tag}"] = dw
                grads["b_in" if tag == "" else f"b{tag}"] = db
            elif kind == "gate":
                za, zb, ca, cb = item[2:]
                sig = _sigmoid(zb)
                dza = dh * (1.0 - np.tanh(za) ** 2) * sig
                dzb = dh * np.tanh(za) * sig * (1.0 - sig)
                dha, dwa, dba = _conv_back(ca, dza)
                dhb, dwb, dbb = _conv_back(cb, dzb)
                dh = dha + dhb
                grads[f"W{tag}"], grads[f"b{tag}"] = dwa, dba
                grads[f"V{tag}"], grads[f"c{tag}"] = dwb, dbb
            else:
                z, cc, cv, ch = item[2:]
                dz = dh * (z > 0.0)
                dhv, dwv, dbv = _conv_back(cv, dz)
                dhh, dwh, dbh = _conv_back(ch, dz)
                dh = dhv + dhh
                grads[f"Wv{tag}"], grads[f"bv{tag}"] = dwv, dbv
                grads[f"Wh{tag}"], grads[f"bh{tag}"] = dwh, dbh
                if cc is not None:
                    dhc, dwc, dbc = _conv_back(cc, dz)
                    dh = dh + dhc
                    grads[f"Wc{tag}"], grads[f"bc{tag}"] = dwc, dbc
        return grads

    def _attention_back(self, cache: tuple, dlogits: np.ndarray) -> dict:
        p = self.params
        seq, tokens, q, k, v, attn, out, pre, mid = cache
        dlogits = dlogits.reshape(seq.shape)
        d = self.d_model
        grads = {}
        grads["W2"] = mid.reshape(-1, d).T @ dlogits.reshape(-1, 1)
        grads["b2"] = dlogits.sum(axis=(0, 1))[None]
        dpre = (dlogits[..., None] * p["W2"][None, None, :, 0]) * (pre > 0.0)
        grads["W1"] = out.reshape(-1, d).T @ dpre.reshape(-1, d)
        grads["b1"] = dpre.sum(axis=(0, 1))
        do = dpre @ p["W1"].T
        da = do @ v.transpose(0, 2, 1)
        dv = attn.transpose(0, 2, 1) @ do
        ds = attn * (da - (da * attn).sum(axis=2, keepdims=True))
        dq = ds @ k / np.sqrt(d)
        dk = ds.transpose(0, 2, 1) @ q / np.sqrt(d)
        grads["Wq"] = tokens.reshape(-1, d).T @ dq.reshape(-1, d)
        grads["Wk"] = tokens.reshape(-1, d).T @ dk.reshape(-1, d)
        grads["Wv"] = tokens.reshape(-1, d).T @ dv.reshape(-1, d)
        dtok = dq @ p["Wq"].T + dk @ p["Wk"].T + dv @ p["Wv"].T
        grads["E"] = np.zeros_like(p["E"])
        np.add.at(grads["E"], seq.reshape(-1), dtok.reshape(-1, d))
        grads["P"] = dtok.sum(axis=0)
        return grads

    # -- training and queries ------------------------------------------------- #
    def fit(self, x: np.ndarray) -> Autoregressive:
        x = _check_images(x)
        if x.shape[1] != self.size:
            raise ValueError(f"x must be {self.size}x{self.size}")
        rng = np.random.default_rng(self.seed)
        self.params = self._init(rng)
        opt = _Adam(self.params, self.lr)
        pixels = self.size * self.size
        for _ in range(self.train_steps):
            xb = x[rng.integers(0, len(x), self.batch)]
            logits, cache = self._forward(xb)
            dlogits = (_sigmoid(logits) - xb[..., 0]) / (len(xb) * pixels)
            opt.step(self.params, self._backward(cache, dlogits))
        self.fitted = True
        return self

    def logits(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        x = _check_images(x)
        if x.shape[1] != self.size:
            raise ValueError(f"x must be {self.size}x{self.size}")
        return self._forward(x)[0]

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Sum of the per-pixel Bernoulli log-probabilities, (n,)."""
        bits = _check_images(x)[..., 0]
        z = self.logits(x)
        return -np.sum(bits * _softplus(-z) + (1.0 - bits) * _softplus(z),
                       axis=(1, 2))

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        rng = np.random.default_rng(seed)
        x = np.zeros((n, self.size, self.size, 1))
        flat = x.reshape(n, -1)
        for p in range(self.size * self.size):
            logit = self._forward(x)[0].reshape(n, -1)[:, p]
            flat[:, p] = (rng.random(n) < _sigmoid(logit)).astype(float)
        return x

    def dependencies(self, image: np.ndarray, r: int, c: int) -> int:
        """How many input pixels the logit at (r, c) actually depends on."""
        if not self.fitted:
            raise RuntimeError("call fit first")
        x = _check_images(image)
        if x.shape[1] != self.size:
            raise ValueError(f"x must be {self.size}x{self.size}")
        base = self._forward(x)[0][0, r, c]
        count = 0
        for q in range(self.size * self.size):
            rr, cc = divmod(q, self.size)
            y = x.copy()
            y[0, rr, cc, 0] = 1.0 - y[0, rr, cc, 0]
            if abs(self._forward(y)[0][0, r, c] - base) > 1e-9:
                count += 1
        return count

    def n_params(self) -> int:
        if not self.fitted:
            raise RuntimeError("call fit first")
        return int(sum(v.size for v in self.params.values()))


def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def demo() -> None:
    train = make_bars(0, N_TRAIN)
    test = make_bars(1, N_TEST)
    configs = count_configs()
    ent = float(np.log(configs))
    print(f"data: {len(train)} train + {len(test)} test, {SIZE}x{SIZE} binary, "
          f"one bar of {LENGTH} pixels")
    print(f"support: {configs} images, so the best possible nll is log {configs}"
          f" = {ent:.3f}")

    print("\nthe masks decide what a pixel may know")
    for kind, note in (("A", "input layer"), ("B", "hidden layers")):
        m = _mask(3, 3, 1, kind).reshape(3, 3)
        rows = ["".join("#" if v else "." for v in row) for row in m]
        print(f"  type {kind} ({note}): " + " / ".join(rows))
    a = _mask(3, 3, 1, "A")
    b = _mask(3, 3, 1, "B")
    assert a[4, 0] == 0.0 and b[4, 0] == 1.0 and a.sum() == 4.0
    assert _mask(3, 1, 1, "vertical").sum() == 1.0
    assert _mask(1, 3, 1, "horizontal").sum() == 1.0

    print("\nthe data's own entropy, by enumerating its 24 images")
    pool = make_bars(11, 4096)
    images = np.stack(list({im.tobytes(): im for im in pool}.values()))
    exact = exact_nll(images, test)
    print(f"  average nll of the true distribution {exact:.4f}   "
          f"entropy {ent:.4f}")
    assert len(images) == configs
    assert abs(exact - ent) < 1e-9

    print(f"\nfit  ({STEPS} steps, batch {BATCH}, one network per row)")
    print("  variant            params    nll    gap   valid    on")
    models = {}
    for name in VARIANTS:
        m = Autoregressive(name).fit(train)
        nll = float(-m.log_prob(test).mean())
        s = m.sample(N_SAMPLES, seed=3)
        models[name] = m
        print(f"  {name:17s} {m.n_params():7d} {nll:6.3f} {nll - ent:6.3f} "
              f"{valid_fraction(s):7.3f} {s.sum(axis=(1, 2, 3)).mean():5.2f}")
    print("  gap is nll above the entropy; on is the mean number of on-pixels")
    p_on = float(train.mean())
    blind = count_configs() * p_on ** LENGTH * (1.0 - p_on) ** (
        SIZE * SIZE - LENGTH)
    print(f"  independent pixels at the same marginal are a valid bar "
          f"{blind:.3f} of the time")
    for name in ("pixelcnn", "masked_attention"):
        s = models[name].sample(N_SAMPLES, seed=4)
        assert valid_fraction(s) > 4.0 * blind
    assert valid_fraction(models["pixelcnn_pp"].sample(N_SAMPLES, seed=4)) > blind

    print("\nthe learned conditional, against counting the support")
    ctx, pos, want = prefix_table(images)
    idx = np.arange(len(ctx))
    print(f"  {len(ctx)} distinct prefixes, mean absolute error in P(on)")
    print("  variant              mean      worst")
    for name, m in models.items():
        got = _sigmoid(m.logits(ctx).reshape(len(ctx), -1)[idx, pos])
        err = np.abs(got - want)
        worst = int(err.argmax())
        print(f"  {name:17s} {err.mean():7.3f} {err.max():10.3f}   "
              f"wanted {want[worst]:.2f}, got {got[worst]:.2f}")
        if name == "pixelcnn_pp":
            assert err.mean() < 0.10
        else:
            assert err.mean() < 0.05

    print("\ncausality: flip one pixel and watch every logit already decided")
    probe = make_bars(7, 8)
    print("  variant            worst change")
    for name, m in models.items():
        base = m.logits(probe).reshape(len(probe), -1)
        worst = 0.0
        for q in range(SIZE * SIZE):
            rr, cc = divmod(q, SIZE)
            y = probe.copy()
            y[:, rr, cc, 0] = 1.0 - y[:, rr, cc, 0]
            new = m.logits(y).reshape(len(probe), -1)
            worst = max(worst, float(np.abs(new[:, :q + 1]
                                            - base[:, :q + 1]).max()))
        print(f"  {name:17s} {worst:.1e}")
        assert worst == 0.0

    print("\nhow many input pixels the last logit can see, by depth")
    print("  depth  pixelcnn  pixelcnn_pp  masked_attention")
    one = make_bars(5, 1)
    for depth in (2, 3, 4, 5):
        seen = []
        for name in ("pixelcnn", "pixelcnn_pp"):
            m = Autoregressive(name, layers=depth, train_steps=2)
            m.params = m._init(np.random.default_rng(0))
            m.fitted = True
            seen.append(m.dependencies(one, SIZE - 1, SIZE - 1))
        att = Autoregressive("masked_attention", train_steps=2)
        att.params = att._init(np.random.default_rng(0))
        att.fitted = True
        print(f"  {depth:5d} {seen[0]:10d} {seen[1]:12d} "
              f"{att.dependencies(one, SIZE - 1, SIZE - 1):17d}")
    print("  there are only 15 pixels before the last one in raster order")

    print("\nthe two-stream block against its own depth")
    print("  layers  params    nll   valid")
    for depth in (3, 6):
        m = Autoregressive("pixelcnn_pp", layers=depth).fit(train)
        s = m.sample(N_SAMPLES, seed=3)
        print(f"  {depth:6d} {m.n_params():7d} "
              f"{float(-m.log_prob(test).mean()):6.3f} "
              f"{valid_fraction(s):7.3f}")
    print("  more depth buys reach (see the table above), not accuracy: the "
          "block saturates")

    print("\nsamples (top row first, '#' is on)")
    shown = models["pixelcnn"].sample(6, seed=1)
    for image in shown:
        for row in image[:, :, 0]:
            print("  " + "".join("#" if v else "." for v in row))
        print()
    hits = sum(is_bar(image) for image in shown)
    print(f"  {hits} of {len(shown)} shown are bars")
    assert hits >= len(shown) - 1

    print("the same call twice")
    first = Autoregressive("gated_pixelcnn", train_steps=150).fit(train)
    second = Autoregressive("gated_pixelcnn", train_steps=150).fit(train)
    same = np.array_equal(first.logits(probe), second.logits(probe))
    print(f"  identical logits: {same}")
    assert same

    cases = [
        lambda: Autoregressive("nope"),
        lambda: Autoregressive("pixelcnn", size=1),
        lambda: Autoregressive("pixelcnn", size=4.0),
        lambda: Autoregressive("pixelcnn", channels=1),
        lambda: Autoregressive("pixelcnn", layers=1),
        lambda: Autoregressive("pixelcnn", batch=1),
        lambda: Autoregressive("pixelcnn", train_steps=0),
        lambda: Autoregressive("pixelcnn", lr=0.0),
        lambda: Autoregressive("pixelcnn", lr=float("nan")),
        lambda: Autoregressive("pixelcnn").logits(train[:4]),
        lambda: Autoregressive("pixelcnn").sample(4),
        lambda: Autoregressive("pixelcnn").n_params(),
        lambda: Autoregressive("pixelcnn").dependencies(one, 0, 0),
        lambda: models["pixelcnn"].sample(0),
        lambda: models["pixelcnn"].sample(2.5),
        lambda: models["pixelcnn"].logits(train[:4, :, :, 0]),
        lambda: models["pixelcnn"].logits(train[:4, :3, :3]),
        lambda: models["pixelcnn"].logits(train[:4] * 0.5),
        lambda: models["pixelcnn"].fit(np.zeros((4, 5, 5, 1))),
        lambda: models["pixelcnn"].fit(np.zeros((0, SIZE, SIZE, 1))),
        lambda: make_bars(0, 4, 2, 3),
        lambda: make_bars(0, 4, SIZE, SIZE + 1),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"\n{refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\nautoregressive_gen demo passed")


if __name__ == "__main__":
    demo()
