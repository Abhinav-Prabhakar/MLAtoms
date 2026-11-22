"""Flow matching — regress a velocity field along a path from noise to data.

Chapter:   14-generative
Companion: flow_matching.md
Tier 3 · 4 variants: flow_matching, rectified_flow, stochastic_interpolant,
optimal_transport
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("flow_matching", "rectified_flow", "stochastic_interpolant",
            "optimal_transport")

DIM = 2
MODES = 8
RADIUS = 2.0
SPREAD = 0.08
PER_MODE = 256
HID = 128
WAVES = 3
BATCH = 256
LR = 2e-3
SAMPLE_STEPS = 100
NOISE = 1.0
NOISE_CUTOFF = 0.9

# `steps` is the training budget; `passes` is 2 for reflow (train, sample, train).
CONFIG = {
    "flow_matching": {"path": "linear", "couple": "independent", "steps": 6000,
                      "passes": 1, "noise": 0.0},
    "rectified_flow": {"path": "linear", "couple": "independent", "steps": 6000,
                       "passes": 2, "noise": 0.0},
    "stochastic_interpolant": {"path": "trig", "couple": "independent",
                               "steps": 6000, "passes": 1, "noise": NOISE},
    "optimal_transport": {"path": "linear", "couple": "sorted", "steps": 12000,
                          "passes": 1, "noise": 0.0},
}


# --------------------------------------------------------------------------- #
# Data: eight Gaussians on a ring, the chapter's standing target
# --------------------------------------------------------------------------- #
def centres() -> np.ndarray:
    """The eight mode centres, (8, 2)."""
    angle = 2.0 * np.pi * np.arange(MODES) / MODES
    return RADIUS * np.stack([np.cos(angle), np.sin(angle)], axis=1)


def make_data(seed: int, per_mode: int = PER_MODE) -> tuple:
    """Return (x, y): points (n, 2) and their mode labels (n,)."""
    rng = np.random.default_rng(seed)
    x = np.vstack([c + rng.normal(0.0, SPREAD, (per_mode, DIM))
                   for c in centres()])
    y = np.repeat(np.arange(MODES), per_mode)
    order = rng.permutation(len(y))
    return x[order], y[order]


def mode_stats(samples: np.ndarray) -> tuple:
    """(modes covered, largest share, mean distance to the nearest centre)."""
    s = np.asarray(samples, dtype=float)
    d = np.linalg.norm(s[:, None, :] - centres()[None], axis=2)
    share = np.bincount(d.argmin(axis=1), minlength=MODES) / len(s)
    return int(np.sum(share > 0.03)), float(share.max()), float(d.min(1).mean())


# --------------------------------------------------------------------------- #
# The two paths and their velocities
# --------------------------------------------------------------------------- #
def path(kind: str, x0: np.ndarray, x1: np.ndarray,
         t: np.ndarray) -> tuple:
    """Return (x_t, u_t): the interpolant at t and its time derivative.

    `linear` is x_t = (1-t) x0 + t x1, so u = x1 - x0.
    `trig` is x_t = cos(pi t/2) x0 + sin(pi t/2) x1, a variance-preserving
    interpolant; both hit the endpoints exactly and the path is curved.
    """
    t = np.asarray(t, dtype=float)[:, None]
    if kind == "linear":
        return (1.0 - t) * x0 + t * x1, x1 - x0
    if kind == "trig":
        a, b = np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)
        u = (-0.5 * np.pi * b * x0 + 0.5 * np.pi * a * x1)
        return a * x0 + b * x1, u
    raise ValueError(f"unknown path {kind!r}")


def couple(x0: np.ndarray, x1: np.ndarray, kind: str) -> np.ndarray:
    """Reorder x1 to pair cheaply with x0; `sorted` is a 1-D OT relaxation.

    Projecting both clouds on one direction and pairing by rank solves the
    optimal transport problem exactly when the cost is that projection, and is
    the standard surrogate when the full assignment is too expensive.
    """
    if kind == "independent":
        return x1
    if kind != "sorted":
        raise ValueError(f"unknown coupling {kind!r}")
    direction = np.ones(x0.shape[1]) / np.sqrt(x0.shape[1])
    a = np.argsort(x0 @ direction, kind="stable")
    b = np.argsort(x1 @ direction, kind="stable")
    out = np.empty_like(x1)
    out[a] = x1[b]
    return out


def _coeffs(kind: str, t: float) -> tuple:
    """Coefficients (a, b, da, db) of x_t = a x0 + b x1."""
    if kind == "linear":
        return 1.0 - t, t, -1.0, 1.0
    if kind == "trig":
        a, b = np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)
        return a, b, -0.5 * np.pi * b, 0.5 * np.pi * a
    raise ValueError(f"unknown path {kind!r}")


def mixture_moments(x: np.ndarray, t: float, kind: str) -> tuple:
    """Exact (velocity, score) at (x, t) for the known data distribution.

    With x0 ~ N(0, I) and x1 an equal mixture of eight Gaussians, the marginal
    p_t is the same mixture convolved with N(0, a^2 I), so the posterior
    responsibilities are closed form and so are E[x0 | x_t] and E[x1 | x_t].
    This is the reference the learned fields are graded against; it assumes an
    independent coupling.
    """
    a, b, da, db = _coeffs(kind, t)
    if a < 1e-6:
        raise ValueError("mixture_moments needs t well below 1")
    mu = centres()
    var = a * a + b * b * SPREAD ** 2
    d = np.asarray(x, dtype=float)[:, None, :] - b * mu[None]
    log_r = -0.5 * (d ** 2).sum(axis=2) / var
    log_r = log_r - log_r.max(axis=1, keepdims=True)
    r = np.exp(log_r)
    r = r / r.sum(axis=1, keepdims=True)
    ex1 = (r[:, :, None] * (mu[None] + (b * SPREAD ** 2 / var) * d)).sum(axis=1)
    ex0 = (np.asarray(x, dtype=float) - b * ex1) / a
    return da * ex0 + db * ex1, -ex0 / a


def score_from_velocity(x: np.ndarray, t: float,
                        v: np.ndarray) -> np.ndarray:
    """The trig path's score, recovered from its velocity.

    For x_t = cos(pi t/2) x0 + sin(pi t/2) x1 with x0 ~ N(0, I),
    grad log p_t = -E[x0 | x_t] / cos(pi t/2), and E[x0 | x_t] follows from v.
    """
    a = np.cos(0.5 * np.pi * t)
    b = np.sin(0.5 * np.pi * t)
    if a < 1e-6:
        raise ValueError("score_from_velocity needs t well below 1")
    return -x + (2.0 * b / (np.pi * a)) * v


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
def _sig(x: np.ndarray) -> np.ndarray:
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def _dsig(x: np.ndarray) -> np.ndarray:
    s = 0.5 * (1.0 + np.tanh(0.5 * x))
    return s + x * s * (1.0 - s)


def _features(t: np.ndarray) -> np.ndarray:
    """[t, sin, cos] at WAVES octaves over [0, 1]."""
    t = np.asarray(t, dtype=float)[:, None]
    freq = np.pi * (2.0 ** np.arange(WAVES))[None, :] * t
    return np.concatenate([t, np.sin(freq), np.cos(freq)], axis=1)


def _init_net(rng: np.random.Generator, sizes: list) -> list:
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
        last = i == len(sizes) - 2
        scale = 0.0 if last else np.sqrt(2.0 / a)
        layers.append({"W": rng.normal(0.0, scale, (a, b)), "b": np.zeros(b)})
    return layers


def _forward(params: list, x: np.ndarray, feats: np.ndarray) -> tuple:
    h = np.concatenate([x, feats], axis=1)
    cache = []
    last = len(params) - 1
    for i, layer in enumerate(params):
        pre = h @ layer["W"] + layer["b"]
        out = pre if i == last else _sig(pre)
        cache.append((h, pre))
        h = out
    return h, cache


def _backward(params: list, cache: list, dout: np.ndarray) -> list:
    grads = [None] * len(params)
    d = dout
    last = len(params) - 1
    for i in range(last, -1, -1):
        h, pre = cache[i]
        if i != last:
            d = d * _dsig(pre)
        grads[i] = {"W": h.T @ d, "b": d.sum(axis=0)}
        if i:
            d = d @ params[i]["W"].T
    return grads


class _Adam:
    def __init__(self, params: list, lr: float = LR) -> None:
        self.lr = lr
        self.t = 0
        self.m = [{k: np.zeros_like(v) for k, v in L.items()} for L in params]
        self.v = [{k: np.zeros_like(v) for k, v in L.items()} for L in params]

    def step(self, params: list, grads: list) -> None:
        self.t += 1
        c1 = 1.0 - 0.9 ** self.t
        c2 = 1.0 - 0.999 ** self.t
        for L, g, m, v in zip(params, grads, self.m, self.v, strict=True):
            for key in L:
                m[key] = 0.9 * m[key] + 0.1 * g[key]
                v[key] = 0.999 * v[key] + 0.001 * g[key] ** 2
                L[key] -= self.lr * (m[key] / c1) / (np.sqrt(v[key] / c2) + 1e-8)


def _check_data(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != DIM:
        raise ValueError(f"x must have shape (n, {DIM})")
    if len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("x must be finite and have at least two rows")
    return x


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def euler(velocity, x: np.ndarray, steps: int) -> np.ndarray:
    """Integrate dx/dt = v(x, t) from t=0 to t=1 with a forward Euler step."""
    dt = 1.0 / steps
    for i in range(steps):
        x = x + dt * velocity(x, np.full(len(x), i * dt))
    return x


def si_sample(velocity, x: np.ndarray, steps: int, eps: float,
              rng: np.random.Generator) -> np.ndarray:
    """Stochastic-interpolant sampler: ODE drift plus annealed Langevin noise.

    Adding (eps/2) grad log p_t to the drift and sqrt(eps) dw to the path leaves
    the marginals unchanged for any eps(t). The noise is switched off near t=1,
    where the score recovered from v divides by cos(pi t/2) -> 0.
    """
    h = 1.0 / steps
    for i in range(steps):
        t = i * h
        v = velocity(x, np.full(len(x), t))
        score = score_from_velocity(x, t, v)
        local = eps * max(0.0, 1.0 - t / NOISE_CUTOFF) ** 2
        x = (x + h * (v + 0.5 * local * score)
             + np.sqrt(local * h) * rng.normal(size=x.shape))
    return x


def straightness(velocity, x0: np.ndarray, steps: int = 100) -> float:
    """Path length divided by endpoint displacement; 1.0 means a straight line."""
    x = x0.copy()
    length = np.zeros(len(x))
    dt = 1.0 / steps
    for i in range(steps):
        nxt = x + dt * velocity(x, np.full(len(x), i * dt))
        length += np.linalg.norm(nxt - x, axis=1)
        x = nxt
    return float(np.mean(length) / np.mean(np.linalg.norm(x - x0, axis=1)))


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class FlowModel:
    """A velocity network trained to match one interpolant's conditional field."""

    def __init__(self, variant: str = "flow_matching", *, hidden: int = HID,
                 batch: int = BATCH, train_steps: int | None = None,
                 lr: float = LR, sample_steps: int = SAMPLE_STEPS,
                 seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        for name, value in (("hidden", hidden), ("batch", batch),
                            ("sample_steps", sample_steps)):
            if not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        steps = CONFIG[variant]["steps"] if train_steps is None else train_steps
        if not isinstance(steps, (int, np.integer)) or steps < 2:
            raise ValueError("train_steps must be an integer >= 2")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        self.variant = variant
        self.hidden = int(hidden)
        self.batch = int(batch)
        self.train_steps = int(steps)
        self.lr = float(lr)
        self.sample_steps = int(sample_steps)
        self.seed = seed
        self.net: list = []
        self.pairs: tuple = ()
        self.fitted = False

    # -- training ------------------------------------------------------------- #
    def _train(self, rng: np.random.Generator, x1_pool: np.ndarray,
               pairs: tuple | None = None) -> list:
        cfg = CONFIG[self.variant]
        net = _init_net(rng, [DIM + 1 + 2 * WAVES, self.hidden,
                              self.hidden, DIM])
        opt = _Adam(net, self.lr)
        for _ in range(self.train_steps):
            if pairs is None:
                x1 = x1_pool[rng.integers(0, len(x1_pool), self.batch)]
                x0 = rng.normal(0.0, 1.0, x1.shape)
                x1 = couple(x0, x1, cfg["couple"])
            else:
                pick = rng.integers(0, len(pairs[0]), self.batch)
                x0, x1 = pairs[0][pick], pairs[1][pick]
            t = rng.uniform(0.0, 1.0, self.batch)
            xt, u = path(cfg["path"], x0, x1, t)
            out, cache = _forward(net, xt, _features(t))
            dout = 2.0 * (out - u) / self.batch
            opt.step(net, _backward(net, cache, dout))
        return net

    def fit(self, x: np.ndarray) -> FlowModel:
        """Train on the path's conditional velocity; `passes=2` then reflows."""
        x = _check_data(x)
        rng = np.random.default_rng(self.seed)
        self.net = self._train(rng, x)
        if CONFIG[self.variant]["passes"] > 1:
            self.fitted = True
            start = rng.normal(0.0, 1.0, (len(x), DIM))
            end = euler(self.velocity, start, self.sample_steps)
            self.pairs = (start, end)
            self.net = self._train(rng, end, pairs=self.pairs)
        self.fitted = True
        return self

    # -- queries -------------------------------------------------------------- #
    def velocity(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """v(x, t), shape (n, 2); t is one time per row."""
        if not self.fitted:
            raise RuntimeError("call fit first")
        x = _check_data(x)
        t = np.asarray(t, dtype=float)
        if t.shape != (len(x),):
            raise ValueError("t must have one value per row of x")
        if not np.all(np.isfinite(t)) or np.any(t < 0.0) or np.any(t > 1.0):
            raise ValueError("t must lie in [0, 1]")
        return _forward(self.net, x, _features(t))[0]

    def sample(self, n: int, seed: int = 0, steps: int | None = None,
               noise: float | None = None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        steps = self.sample_steps if steps is None else steps
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        noise = CONFIG[self.variant]["noise"] if noise is None else noise
        if not np.isfinite(noise) or noise < 0.0:
            raise ValueError("noise must be non-negative and finite")
        if noise > 0.0 and CONFIG[self.variant]["path"] != "trig":
            raise ValueError("stochastic sampling needs the trig path")
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, 1.0, (n, DIM))
        if noise > 0.0:
            return si_sample(self.velocity, x, steps, float(noise), rng)
        return euler(self.velocity, x, steps)

    def n_params(self) -> int:
        if not self.fitted:
            raise RuntimeError("call fit first")
        return int(sum(p["W"].size + p["b"].size for p in self.net))


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def _log_mixture(x: np.ndarray, t: float, kind: str) -> float:
    """log of the exact marginal density at the rows of x, summed."""
    a, b, _, _ = _coeffs(kind, t)
    mu = centres()
    var = a * a + b * b * SPREAD ** 2
    d = x[:, None, :] - b * mu[None]
    lw = -0.5 * (d ** 2).sum(axis=2) / var
    m = lw.max(axis=1, keepdims=True)
    return float((m[:, 0] + np.log(np.exp(lw - m).sum(axis=1))).sum())


def _field_error(velocity, data: np.ndarray, kind: str,
                 seed: int = 21) -> tuple:
    """(pooled relative L2, cosine at t=0.1, cosine at t=0.9).

    The test points are drawn from p_t itself, x_t = a x0 + b x1, so the model
    is graded where it is trained and used rather than on the data manifold.
    """
    rng = np.random.default_rng(seed)
    top = bottom = 0.0
    cosines = {}
    for t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        x1 = data[rng.integers(0, len(data), 512)]
        x0 = rng.normal(0.0, 1.0, x1.shape)
        a, b = _coeffs(kind, t)[:2]
        q = a * x0 + b * x1
        want = mixture_moments(q, t, kind)[0]
        got = velocity(q, np.full(len(q), t))
        top += float(((got - want) ** 2).sum())
        bottom += float((want ** 2).sum())
        cosines[t] = float(np.sum(got * want)
                           / (np.linalg.norm(got) * np.linalg.norm(want)))
    return float(np.sqrt(top / bottom)), cosines[0.1], cosines[0.9]


def demo() -> None:
    x, _ = make_data(0)
    xt, _ = make_data(1)
    floor = SPREAD * np.sqrt(0.5 * np.pi)
    print(f"data: {len(x)} train + {len(xt)} test, {MODES} modes on a ring of "
          f"radius {RADIUS}, spread {SPREAD}")
    print(f"paths: linear a=1-t, b=t; trig a=cos(pi t/2), b=sin(pi t/2); "
          f"{SAMPLE_STEPS} Euler steps")
    print(f"floor: a generator that lands exactly on a centre leaves the "
          f"data's own spread, {floor:.3f}")

    print("\nthe paths hit their endpoints, and their derivatives are right")
    rng = np.random.default_rng(4)
    x0 = rng.normal(0.0, 1.0, (32, DIM))
    x1 = x[:32]
    for kind in ("linear", "trig"):
        start = path(kind, x0, x1, np.zeros(len(x0)))[0]
        end = path(kind, x0, x1, np.ones(len(x0)))[0]
        h = 1e-6
        t = np.full(len(x0), 0.37)
        _, exact = path(kind, x0, x1, t)
        higher = path(kind, x0, x1, t + h)[0]
        lower = path(kind, x0, x1, t - h)[0]
        fd = (higher - lower) / (2.0 * h)
        gap = float(np.abs(fd - exact).max())
        edge = max(float(np.abs(start - x0).max()),
                   float(np.abs(end - x1).max()))
        print(f"  {kind:6s} endpoint error {edge:.1e}   "
              f"du/dt error {gap:.1e}")
        assert edge < 1e-12 and gap < 1e-5

    print("\nthe coupling on 2048 fresh pairs")
    a0 = rng.normal(0.0, 1.0, (2048, DIM))
    a1 = x[rng.integers(0, len(x), 2048)]
    independent = float(((a1 - a0) ** 2).sum(axis=1).mean())
    paired = couple(a0, a1, "sorted")
    sorted_cost = float(((paired - a0) ** 2).sum(axis=1).mean())
    print(f"  independent  mean squared displacement {independent:6.3f}")
    print(f"  sorted       mean squared displacement {sorted_cost:6.3f}  "
          f"({sorted_cost / independent:.2f}x)")
    print("  one projection is a relaxation: the full assignment is not solved")
    assert sorted_cost < 0.7 * independent

    print("\nvariant comparison  (2048 samples each, one trained net per row)")
    print("  variant               covered  share   dist  straight  params")
    table = {}
    for name in VARIANTS:
        model = FlowModel(name).fit(x)
        s = model.sample(2048, seed=3)
        cov, share, dist = mode_stats(s)
        start = np.random.default_rng(3).normal(0.0, 1.0, (512, DIM))
        straight = straightness(model.velocity, start, SAMPLE_STEPS)
        table[name] = (model, cov, share, dist, straight)
        print(f"  {name:22s} {cov:7d} {share:8.3f} {dist:6.3f} "
              f"{straight:8.3f} {model.n_params():7d}")
    print("  straightness 1.0 = a straight line; share is the largest mode's "
          "fraction")
    for name, (_, cov, share, dist, _) in table.items():
        assert cov == MODES and share < 0.20 and dist < 0.20, name
    assert table["rectified_flow"][4] < 1.05
    assert table["optimal_transport"][4] < 1.25
    assert table["flow_matching"][4] > 1.30

    print("\nlearned field against the exact marginal velocity, on p_t points")
    print("  variant               pooled rel   cos t=.1   cos t=.9")
    fm_rel, fm_lo, fm_hi = _field_error(table["flow_matching"][0].velocity,
                                        xt, "linear")
    si_rel, si_lo, si_hi = _field_error(
        table["stochastic_interpolant"][0].velocity, xt, "trig")
    print(f"  {'flow_matching':20s} {fm_rel:10.3f} {fm_lo:10.3f} {fm_hi:11.3f}")
    print(f"  {'stochastic_interpolant':22s} {si_rel:10.3f} {si_lo:10.3f} "
          f"{si_hi:11.3f}")
    print("  graded on x_t = a x0 + b x1, not on the data: off-distribution")
    print("  points make the small mid-time field look worse than it is")
    assert fm_rel < 0.18 and si_rel < 0.25
    assert min(fm_lo, fm_hi, si_lo, si_hi) > 0.93

    print("\nEuler steps against mean distance to the nearest mode")
    print("  variant                 2      5     10     25    100")
    low = {}
    for name in VARIANTS:
        model = table[name][0]
        row = []
        for steps in (2, 5, 10, 25, 100):
            s = model.sample(2048, seed=3, steps=steps, noise=0.0)
            row.append(mode_stats(s)[2])
        low[name] = row
        print(f"  {name:22s} " + " ".join(f"{v:6.3f}" for v in row))
    print("  reflow is flat: straight trajectories make Euler accurate at once")
    assert low["flow_matching"][0] > 0.5
    assert low["rectified_flow"][0] < 0.25
    assert low["optimal_transport"][0] < 0.5
    assert low["rectified_flow"][2] < 0.20

    print("\nstochastic interpolant: the same velocity plus annealed noise")
    print("  noise  steps      dist")
    si = table["stochastic_interpolant"][0]
    for noise in (0.5, 1.0, 2.0):
        for steps in (10, 100):
            s = si.sample(2048, seed=3, steps=steps, noise=noise)
            print(f"  {noise:5.1f} {steps:6d} {mode_stats(s)[2]:9.3f}")
    clean = mode_stats(si.sample(2048, seed=3, noise=0.0))[2]
    noisy = mode_stats(si.sample(2048, seed=3, noise=1.0))[2]
    print(f"  deterministic {clean:.3f} versus noise 1.0 {noisy:.3f}")
    assert abs(clean - noisy) < 0.02

    print("\nintegrity")
    worst = 0.0
    for kind in ("linear", "trig"):
        for t in (0.1, 0.5, 0.9):
            _, score = mixture_moments(x[:8], t, kind)
            fd = np.zeros_like(x[:8])
            for i in range(8):
                for k in range(DIM):
                    bump = np.zeros_like(x[:8])
                    bump[i, k] = 1e-6
                    fd[i, k] = (_log_mixture(x[:8] + bump, t, kind)
                                - _log_mixture(x[:8] - bump, t, kind)) / 2e-6
            worst = max(worst, float(np.abs(fd - score).max()))
    print(f"  the mixture score against finite differences of log p  "
          f"{worst:.1e}")
    assert worst < 1e-6

    gap = 0.0
    for t in (0.1, 0.4, 0.7, 0.9):
        v, score = mixture_moments(xt[:64], t, "trig")
        gap = max(gap, float(np.abs(score_from_velocity(xt[:64], t, v)
                                    - score).max()))
    print(f"  the score recovered from the trig velocity              "
          f"{gap:.1e}")
    assert gap < 1e-12

    first = table["flow_matching"][0].sample(64, seed=9, noise=0.0)
    second = table["flow_matching"][0].sample(64, seed=9, noise=0.0)
    print(f"  Euler sampling is repeatable                            "
          f"{np.array_equal(first, second)}")
    assert np.array_equal(first, second)

    cases = [
        lambda: FlowModel("nope"),
        lambda: FlowModel("flow_matching", hidden=0),
        lambda: FlowModel("flow_matching", batch=1),
        lambda: FlowModel("flow_matching", sample_steps=1),
        lambda: FlowModel("flow_matching", train_steps=0),
        lambda: FlowModel("flow_matching", lr=0.0),
        lambda: FlowModel("flow_matching", lr=float("nan")),
        lambda: table["flow_matching"][0].sample(0),
        lambda: table["flow_matching"][0].sample(2.5),
        lambda: table["flow_matching"][0].sample(8, steps=0),
        lambda: table["flow_matching"][0].sample(8, noise=-1.0),
        lambda: table["flow_matching"][0].sample(8, noise=1.0),
        lambda: FlowModel("flow_matching").sample(8),
        lambda: FlowModel("flow_matching").velocity(x, np.zeros(len(x))),
        lambda: FlowModel("flow_matching").n_params(),
        lambda: table["flow_matching"][0].velocity(x, np.zeros(3)),
        lambda: table["flow_matching"][0].velocity(x, np.full(len(x), 1.5)),
        lambda: table["flow_matching"][0].velocity(x, np.full(len(x), np.nan)),
        lambda: table["flow_matching"][0].velocity(np.zeros((4, 3)),
                                                   np.zeros(4)),
        lambda: table["flow_matching"][0].velocity(np.full((4, DIM), np.nan),
                                                   np.zeros(4)),
        lambda: FlowModel("flow_matching").fit(np.zeros((4, 3))),
        lambda: FlowModel("flow_matching").fit(np.zeros((1, DIM))),
        lambda: FlowModel("flow_matching").fit(np.full((4, DIM), np.inf)),
        lambda: couple(x0, x1, "nope"),
        lambda: path("nope", x0, x1, np.zeros(len(x0))),
        lambda: mixture_moments(x[:4], 1.0, "linear"),
        lambda: score_from_velocity(x[:4], 1.0, np.zeros((4, DIM))),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\nflow_matching demo passed")


if __name__ == "__main__":
    demo()
