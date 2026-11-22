"""Score-based generative models — learn the gradient of the log density.

Chapter:   14-generative
Companion: score_sde.md
Tier 3 · 5 variants: score_matching, denoising_score, predictor_corrector,
ode_solver, annealed_langevin
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("score_matching", "denoising_score", "predictor_corrector",
            "ode_solver", "annealed_langevin")

DIM = 2
MODES = 8
RADIUS = 2.0
SPREAD = 0.08
PER_MODE = 256
HID = 128
WAVES = 4
BATCH = 256
TRAIN_STEPS = 4000
LR = 2e-3
SIGMA_MIN = 0.06
SIGMA_MAX = 6.0
LEVELS = 10
SAMPLE_STEPS = 200
CORRECTOR = 1
CORRECTOR_R = 0.2
LOG2PI = np.log(2.0 * np.pi)

# `weighted` selects the sigma^2 reweighting; `guide` adds a Langevin corrector.
CONFIG = {
    "score_matching": {"weighted": 0, "guide": 0},
    "denoising_score": {"weighted": 1, "guide": 0},
    "predictor_corrector": {"weighted": 1, "guide": 1},
    "ode_solver": {"weighted": 1, "guide": 0},
    "annealed_langevin": {"weighted": 1, "guide": 0},
}


# --------------------------------------------------------------------------- #
# Data: eight Gaussians on a ring, in two dimensions so the score is exact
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
    """(modes covered, largest share, mean distance to the nearest centre).

    A mode counts as covered when it wins more than 3% of the samples.
    """
    s = np.asarray(samples, dtype=float)
    d = np.linalg.norm(s[:, None, :] - centres()[None], axis=2)
    share = np.bincount(d.argmin(axis=1), minlength=MODES) / len(s)
    return int(np.sum(share > 0.03)), float(share.max()), float(d.min(1).mean())


# --------------------------------------------------------------------------- #
# Scores without a model: the smoothed empirical density, and a Gaussian
# --------------------------------------------------------------------------- #
def exact_score(x: np.ndarray, data: np.ndarray, sigma: float) -> np.ndarray:
    """Score of (1/m) sum_i N(x; data_i, sigma^2 I) at each row of x, (n, 2).

    The convolution of a finite sample with a Gaussian is a finite mixture, so
    the score is a responsibility-weighted average of the self-scores
    -(x - data_i)/sigma^2. No model is involved.
    """
    x = np.asarray(x, dtype=float)
    diff = x[:, None, :] - np.asarray(data, dtype=float)[None, :, :]
    log_w = -0.5 * (diff ** 2).sum(axis=2) / sigma ** 2
    log_w = log_w - log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    w = w / w.sum(axis=1, keepdims=True)
    return (w[:, :, None] * (-diff / sigma ** 2)).sum(axis=1)


def gaussian_score(x: np.ndarray, var: float, sigma: float) -> np.ndarray:
    """Score of N(0, (var + sigma^2) I) at x, (n, 2)."""
    return -np.asarray(x, dtype=float) / (var + sigma ** 2)


def score_error(model: ScoreModel, x: np.ndarray, data: np.ndarray,
                sigma: float) -> tuple:
    """(relative L2 error, cosine) of the model's score against `exact_score`."""
    want = exact_score(x, data, sigma)
    got = model.score(x, sigma)
    rel = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    cos = float(np.sum(got * want) / (np.linalg.norm(got) * np.linalg.norm(want)))
    return rel, cos


# --------------------------------------------------------------------------- #
# Network: MLP over [x, Fourier features of log sigma]
# --------------------------------------------------------------------------- #
def _sig(x: np.ndarray) -> np.ndarray:
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def _dsig(x: np.ndarray) -> np.ndarray:
    s = 0.5 * (1.0 + np.tanh(0.5 * x))
    return s + x * s * (1.0 - s)


def _features(u: np.ndarray) -> np.ndarray:
    """WAVES octaves of sin and cos over the normalised log-noise u in [0, 1]."""
    u = np.asarray(u, dtype=float)[:, None]
    freq = np.pi * (2.0 ** np.arange(WAVES))[None, :] * u
    return np.concatenate([np.sin(freq), np.cos(freq)], axis=1)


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


# --------------------------------------------------------------------------- #
# The noise schedule and the three samplers
# --------------------------------------------------------------------------- #
def sigma_at(u: float, sigma_min: float, sigma_max: float) -> float:
    """The noise level at normalised log-time u (0 = noisiest, 1 = cleanest)."""
    return float(sigma_max * (sigma_min / sigma_max) ** u)


def alpha(sigma_min: float, sigma_max: float) -> float:
    """d log sigma / du; constant because the schedule is geometric."""
    return float(np.log(sigma_max / sigma_min))


def reverse_sde(score, x: np.ndarray, sigma_min: float, sigma_max: float,
                steps: int, rng: np.random.Generator,
                corrector: int = 0) -> np.ndarray:
    """Euler-Maruyama on the reverse SDE, from sigma_max down to sigma_min.

    VE-SDE: dx = g dw with g^2 = dsigma^2/dt. Reversing time and stepping
    u from 0 to 1 gives drift 2 a sigma^2 s and diffusion sqrt(2 a sigma^2 du).
    """
    a = alpha(sigma_min, sigma_max)
    grid = np.linspace(0.0, 1.0, steps + 1)
    for i in range(steps):
        sd = sigma_at(float(grid[i]), sigma_min, sigma_max)
        tau = float(grid[i + 1] - grid[i])
        drift = 2.0 * a * sd ** 2 * score(x, sd) * tau
        x = x + drift + sd * np.sqrt(2.0 * a * tau) * rng.normal(size=x.shape)
        for _ in range(corrector):
            step = CORRECTOR_R * sd ** 2
            x = x + step * score(x, sd) + np.sqrt(2.0 * step) * rng.normal(
                size=x.shape)
    return x


def probability_flow(score, x: np.ndarray, sigma_min: float,
                     sigma_max: float, steps: int, forward: bool = True,
                     ) -> np.ndarray:
    """Heun integration of dx/du = a sigma^2 s, the probability-flow ODE.

    `forward` goes from sigma_max to sigma_min; `forward=False` retraces it,
    which is the invertibility check in the demo.
    """
    a = alpha(sigma_min, sigma_max)
    grid = np.linspace(0.0, 1.0, steps + 1)
    if not forward:
        grid = grid[::-1]
    for i in range(steps):
        u0, u1 = float(grid[i]), float(grid[i + 1])
        s0, s1 = (sigma_at(u0, sigma_min, sigma_max),
                  sigma_at(u1, sigma_min, sigma_max))
        h = u1 - u0
        f0 = a * s0 ** 2 * score(x, s0)
        guess = x + h * f0
        f1 = a * s1 ** 2 * score(guess, s1)
        x = x + 0.5 * h * (f0 + f1)
    return x


def annealed_langevin(score, x: np.ndarray, sigma_min: float,
                      sigma_max: float, levels: int, steps: int,
                      rng: np.random.Generator) -> np.ndarray:
    """NCSN sampling: Langevin dynamics at one temperature per noise level."""
    total = np.geomspace(sigma_max, sigma_min, levels)
    per_level = max(1, steps // levels)
    for sd in total:
        step = 0.2 * sd ** 2
        for _ in range(per_level):
            x = (x + step * score(x, float(sd))
                 + np.sqrt(2.0 * step) * rng.normal(size=x.shape))
    return x


def _check_data(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != DIM:
        raise ValueError(f"x must have shape (n, {DIM})")
    if len(x) < 2:
        raise ValueError("need at least two points")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must be finite")
    return x


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class ScoreModel:
    """A time-dependent score network trained by denoising score matching."""

    def __init__(self, variant: str = "denoising_score", *,
                 hidden: int = HID, batch: int = BATCH,
                 train_steps: int = TRAIN_STEPS, lr: float = LR,
                 sigma_min: float = SIGMA_MIN, sigma_max: float = SIGMA_MAX,
                 levels: int = LEVELS, sample_steps: int = SAMPLE_STEPS,
                 corrector: int = CORRECTOR, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        for name, value in (("hidden", hidden), ("batch", batch),
                            ("train_steps", train_steps), ("levels", levels),
                            ("sample_steps", sample_steps)):
            if not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if not isinstance(corrector, (int, np.integer)) or corrector < 0:
            raise ValueError("corrector must be a non-negative integer")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not (np.isfinite(sigma_min) and sigma_min > 0.0):
            raise ValueError("sigma_min must be positive and finite")
        if not (np.isfinite(sigma_max) and sigma_max > sigma_min):
            raise ValueError("sigma_max must exceed sigma_min")
        self.variant = variant
        self.hidden = int(hidden)
        self.batch = int(batch)
        self.train_steps = int(train_steps)
        self.lr = float(lr)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.levels = int(levels)
        self.sample_steps = int(sample_steps)
        self.corrector = int(corrector)
        self.seed = seed
        self.net: list = []
        self.fitted = False

    # -- training ------------------------------------------------------------- #
    def fit(self, x: np.ndarray) -> ScoreModel:
        """Denoising score matching on the noise level drawn for each point."""
        x = _check_data(x)
        rng = np.random.default_rng(self.seed)
        self.net = _init_net(rng, [DIM + 2 * WAVES, self.hidden, self.hidden, DIM])
        opt = _Adam(self.net, self.lr)
        weighted = CONFIG[self.variant]["weighted"]
        for _ in range(self.train_steps):
            x0 = x[rng.integers(0, len(x), self.batch)]
            u = rng.uniform(0.0, 1.0, self.batch)
            sd = self.sigma_max * (self.sigma_min / self.sigma_max) ** u
            eps = rng.normal(0.0, 1.0, x0.shape)
            out, cache = _forward(self.net, x0 + sd[:, None] * eps, _features(u))
            scale = np.ones(self.batch) if weighted else 1.0 / sd ** 2
            dout = 2.0 * scale[:, None] * (out + eps) / self.batch
            opt.step(self.net, _backward(self.net, cache, dout))
        self.fitted = True
        return self

    # -- the score ------------------------------------------------------------ #
    def score(self, x: np.ndarray, sigma: float) -> np.ndarray:
        """s(x, sigma) = net(x, sigma) / sigma, shape (n, 2).

        The network regresses -eps; dividing by sigma turns that into the score.
        """
        if not self.fitted:
            raise RuntimeError("call fit first")
        x = _check_data(x)
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be positive and finite")
        u = np.log(self.sigma_max / sigma) / np.log(self.sigma_max / self.sigma_min)
        u = np.full(len(x), float(np.clip(u, 0.0, 1.0)))
        return _forward(self.net, x, _features(u))[0] / sigma

    # -- sampling ------------------------------------------------------------- #
    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, self.sigma_max, (n, DIM))
        if self.variant == "annealed_langevin":
            return annealed_langevin(self.score, x, self.sigma_min,
                                     self.sigma_max, self.levels,
                                     self.sample_steps, rng)
        if self.variant == "ode_solver":
            return probability_flow(self.score, x, self.sigma_min,
                                    self.sigma_max, self.sample_steps)
        guide = CONFIG[self.variant]["guide"]
        return reverse_sde(self.score, x, self.sigma_min, self.sigma_max,
                           self.sample_steps, rng,
                           self.corrector if guide else 0)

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


def demo() -> None:
    x, _ = make_data(0)
    xt, _ = make_data(1)
    floor = np.sqrt(SPREAD ** 2 + SIGMA_MIN ** 2) * np.sqrt(np.pi / 2.0)
    print(f"data: {len(x)} train + {len(xt)} test, {MODES} modes on a ring of "
          f"radius {RADIUS}, spread {SPREAD}")
    print(f"noise: sigma {SIGMA_MIN} to {SIGMA_MAX} geometric, {SAMPLE_STEPS} "
          f"steps, {LEVELS} Langevin levels")
    print(f"floor: a perfect sampler still leaves sigma_min of noise, so the "
          f"distance to a mode is {floor:.3f}")

    print("\nthe score against the exact smoothed empirical score")
    print("  sigma   matching rel   cos    denoising rel   cos")
    match = ScoreModel("score_matching").fit(x)
    den = ScoreModel("denoising_score").fit(x)
    seen = {}
    for sd in (0.3, 1.0, 3.0, 6.0):
        a = score_error(match, xt[:256], x, sd)
        b = score_error(den, xt[:256], x, sd)
        seen[sd] = (a, b)
        print(f"  {sd:5.2f}   {a[0]:10.3f} {a[1]:6.3f}   {b[0]:11.3f} {b[1]:6.3f}")
    print("  both networks train by denoising; only the per-level weight differs")
    assert seen[3.0][1][1] > 0.98
    assert seen[6.0][1][1] > 0.90
    assert seen[6.0][0][1] < 0.30
    assert seen[0.3][0][1] > seen[1.0][0][1] > seen[3.0][0][1]

    print("\nvariant comparison  (2000 samples each, one trained net per row)")
    print("  variant              covered  largest   dist  params")
    table = {}
    for name in VARIANTS:
        if name == "score_matching":
            model = match
        elif name == "denoising_score":
            model = den
        else:
            model = ScoreModel(name).fit(x)
        s = model.sample(2000, seed=3)
        cov, share, dist = mode_stats(s)
        table[name] = (model, cov, share, dist)
        print(f"  {name:20s} {cov:7d} {share:8.3f} {dist:6.3f} "
              f"{model.n_params():7d}")
    print("  covered counts modes with more than 3% of the samples")
    for name, (_, cov, _, dist) in table.items():
        assert cov >= 7 and dist < 0.35, name

    print("\nsamplers on a Gaussian whose score is known")
    var = 1.0
    rng = np.random.default_rng(0)
    start = rng.normal(0.0, np.sqrt(var + SIGMA_MAX ** 2), (4000, DIM))

    def known(z, sd):
        return gaussian_score(z, var, sd)

    out_sde = reverse_sde(known, start.copy(), SIGMA_MIN, SIGMA_MAX, 200, rng)
    out_ode = probability_flow(known, start.copy(), SIGMA_MIN, SIGMA_MAX, 200)
    want = var + SIGMA_MIN ** 2
    print(f"  start at variance {var + SIGMA_MAX ** 2:.1f}, target {want:.4f}")
    for label, z in (("reverse SDE", out_sde), ("flow ODE", out_ode)):
        print(f"  {label:12s} mean {np.abs(z.mean(axis=0)).max():.4f}   "
              f"variance {z.var(axis=0).mean():.4f}")
        assert abs(z.var(axis=0).mean() - want) < 0.02
        assert np.abs(z.mean(axis=0)).max() < 0.06

    back = probability_flow(known, out_ode.copy(), SIGMA_MIN, SIGMA_MAX, 200,
                            forward=False)
    err = float(np.abs(back - start).max())
    print(f"  the ODE is invertible: 200 steps forward and back, "
          f"max error {err:.2e}")
    assert err < 1e-3

    print("\nthe score at sigma=6 against the data-blind -x/(2+sigma^2)")
    ring_var = RADIUS ** 2 / 2.0
    got = den.score(xt[:512], SIGMA_MAX)
    blind = -xt[:512] / (ring_var + SIGMA_MAX ** 2)
    cos = float(np.sum(got * blind) / np.linalg.norm(got)
                / np.linalg.norm(blind))
    ratio = float(np.linalg.norm(got) / np.linalg.norm(blind))
    print(f"  cosine {cos:.4f}   norm ratio {ratio:.3f}   "
          f"(the ring is {RADIUS / SIGMA_MAX:.2f} of a noise length)")
    assert cos > 0.90 and 0.9 < ratio < 1.2

    print("\nintegrity")
    xs = x[:16]

    def logp(p, sd):
        diff = p[:, None, :] - x[None]
        lw = -0.5 * (diff ** 2).sum(axis=2) / sd ** 2
        m = lw.max(axis=1, keepdims=True)
        return float((m[:, 0] + np.log(np.exp(lw - m).sum(axis=1))).sum())

    worst = 0.0
    for sd in (0.3, 1.0, 3.0):
        g = exact_score(xs, x, sd)
        fd = np.zeros_like(xs)
        for i in range(4):
            for k in range(DIM):
                bump = np.zeros_like(xs)
                bump[i, k] = 1e-6
                fd[i, k] = (logp(xs + bump, sd) - logp(xs - bump, sd)) / 2e-6
        worst = max(worst, float(np.abs(fd[:4] - g[:4]).max()))
    print(f"  exact_score against finite differences of log p_sigma  {worst:.2e}")
    assert worst < 1e-6

    gauss = np.random.default_rng(5).normal(0.0, 2.0, (4000, DIM))
    gap = float(np.abs(exact_score(xs, gauss, 1.5)
                       - gaussian_score(xs, 4.0, 1.5)).max())
    print(f"  exact_score on Gaussian data against the closed form     {gap:.2e}")
    assert gap < 0.05

    draws = x[:1024] + 0.5 * np.random.default_rng(6).normal(0.0, 1.0, (1024, 2))
    mean_score = float(np.abs(exact_score(draws, x, 0.5).mean(axis=0)).max())
    print(f"  E[s(x)] over the smoothed density (should be 0)          "
          f"{mean_score:.3f}")
    assert mean_score < 0.2

    ode = table["ode_solver"][0]
    first = ode.sample(64, seed=9)
    second = ode.sample(64, seed=9)
    print(f"  the ODE sampler is deterministic                         "
          f"{np.array_equal(first, second)}")
    assert np.array_equal(first, second)

    cases = [
        lambda: ScoreModel("nope"),
        lambda: ScoreModel("denoising_score", hidden=0),
        lambda: ScoreModel("denoising_score", batch=1),
        lambda: ScoreModel("denoising_score", train_steps=0),
        lambda: ScoreModel("denoising_score", levels=1),
        lambda: ScoreModel("denoising_score", sample_steps=1),
        lambda: ScoreModel("denoising_score", corrector=-1),
        lambda: ScoreModel("denoising_score", lr=0.0),
        lambda: ScoreModel("denoising_score", lr=float("nan")),
        lambda: ScoreModel("denoising_score", sigma_min=0.0),
        lambda: ScoreModel("denoising_score", sigma_min=-1.0),
        lambda: ScoreModel("denoising_score", sigma_max=0.01),
        lambda: ScoreModel("denoising_score", sigma_max=float("inf")),
        lambda: den.sample(0),
        lambda: den.sample(2.5),
        lambda: den.score(xt, 0.0),
        lambda: den.score(xt, -1.0),
        lambda: den.score(xt, float("nan")),
        lambda: den.score(np.zeros((4, 3)), 1.0),
        lambda: den.score(np.full((4, 2), np.nan), 1.0),
        lambda: ScoreModel("denoising_score").score(xt, 1.0),
        lambda: ScoreModel("denoising_score").sample(4),
        lambda: ScoreModel("denoising_score").n_params(),
        lambda: ScoreModel("denoising_score").fit(np.zeros((4, 3))),
        lambda: ScoreModel("denoising_score").fit(np.zeros((1, 2))),
        lambda: ScoreModel("denoising_score").fit(np.full((4, 2), np.inf)),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"\n{refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\nscore_sde demo passed")


if __name__ == "__main__":
    demo()
