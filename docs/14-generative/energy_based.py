"""Energy-based models — learn a landscape, sample it with Langevin.

Chapter:   14-generative
Companion: energy_based.md
Tier 3 · 5 variants: ebm, contrastive_divergence, langevin, jem,
noise_contrastive
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ebm", "contrastive_divergence", "langevin", "jem",
            "noise_contrastive")

MODES = 8
RADIUS = 2.0
SPREAD = 0.12
DIM = 2
HIDDEN = 64
BATCH = 256
CHAINS = 256
TRAIN_STEPS = 2500
LR = 1e-3
EPS = 0.01
CHAIN_STEPS = 25
REINIT = 0.05
NOISE_SD = 3.0
SAMPLE_STEPS = 400
WIDTH = 3.0

# neg: how negative particles are produced. anneal: fade a temperature of 4
# down to 1 over training and over sampling. classify: jem's extra head.
CONFIG = {
    "ebm": {"neg": "persistent", "anneal": 0, "classify": 0},
    "contrastive_divergence": {"neg": "cd", "anneal": 0, "classify": 0},
    "langevin": {"neg": "persistent", "anneal": 1, "classify": 0},
    "jem": {"neg": "persistent", "anneal": 0, "classify": 1},
    "noise_contrastive": {"neg": "nce", "anneal": 0, "classify": 0},
}


# --------------------------------------------------------------------------- #
# Data: a ring of tight modes, and its exact energy and score
# --------------------------------------------------------------------------- #
def centres() -> np.ndarray:
    """(MODES, DIM) mode centres, equally spaced on a circle."""
    a = 2.0 * np.pi * np.arange(MODES) / MODES
    return np.stack([RADIUS * np.cos(a), RADIUS * np.sin(a)], axis=1)


def make_modes(seed: int, n: int, spread: float = SPREAD) -> tuple:
    """Return (n, DIM) points and their (n,) mode labels."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, MODES, n)
    x = centres()[y] + rng.normal(0.0, spread, (n, DIM))
    return x, y


def exact_energy(x: np.ndarray, spread: float = SPREAD) -> np.ndarray:
    """-log of the equal-weight Gaussian mixture, up to a shared constant."""
    d2 = ((x[:, None, :] - centres()[None]) ** 2).sum(axis=2)
    return -np.log(np.exp(-0.5 * d2 / spread ** 2).mean(axis=1))


def exact_score(x: np.ndarray, spread: float = SPREAD) -> np.ndarray:
    """Gradient of the exact log density, (n, DIM)."""
    d2 = ((x[:, None, :] - centres()[None]) ** 2).sum(axis=2)
    w = np.exp(-0.5 * d2 / spread ** 2)
    r = w / w.sum(axis=1, keepdims=True)
    return (r[:, :, None] * (centres()[None] - x[:, None, :])).sum(1) / spread ** 2


def mode_stats(samples: np.ndarray, spread: float = SPREAD) -> tuple:
    """(covered modes, largest share, mean distance) relative to the centres."""
    d = np.linalg.norm(samples[:, None, :] - centres()[None], axis=2)
    near = d.argmin(axis=1)
    close = d.min(axis=1) < 4.0 * spread
    share = np.bincount(near[close], minlength=MODES) / max(close.sum(), 1)
    covered = int(np.sum(share > 0.03))
    return covered, float(share.max()), float(d.min(axis=1).mean())


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _check_points(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != DIM:
        raise ValueError(f"x must have shape (n, {DIM})")
    if len(x) == 0:
        raise ValueError("x must hold at least one point")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must be finite")
    return x


class _Adam:
    def __init__(self, params: dict, lr: float = LR) -> None:
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict, grads: dict, clip: float = 5.0) -> None:
        self.t += 1
        c1 = 1.0 - 0.9 ** self.t
        c2 = 1.0 - 0.999 ** self.t
        for key in params:
            g = np.clip(grads[key], -clip, clip)
            self.m[key] = 0.9 * self.m[key] + 0.1 * g
            self.v[key] = 0.999 * self.v[key] + 0.001 * g ** 2
            params[key] -= self.lr * (self.m[key] / c1) / (
                np.sqrt(self.v[key] / c2) + 1e-8)


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class EnergyModel:
    """A coercive energy: a quadratic floor plus tanh bumps.

    E(x) = 0.5 * ||L^T x||^2 + b^T x + v^T tanh(W^T x + c)

    The quadratic term is positive definite, so E grows at infinity and the
    Boltzmann density is normalisable. The tanh terms carve the wells. The jem
    variant adds a classifier head and reads the energy as the quadratic floor
    minus the log-sum-exp of the class logits.
    """

    def __init__(self, variant: str = "ebm", *, hidden: int = HIDDEN,
                 train_steps: int = TRAIN_STEPS, lr: float = LR,
                 batch: int = BATCH, chains: int = CHAINS,
                 chain_steps: int = CHAIN_STEPS, eps: float = EPS,
                 reinit: float = REINIT, noise_sd: float = NOISE_SD,
                 seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        for name, value in (("hidden", hidden), ("train_steps", train_steps),
                            ("batch", batch), ("chains", chains),
                            ("chain_steps", chain_steps)):
            if not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be positive and finite")
        if not 0.0 <= reinit <= 1.0:
            raise ValueError("reinit must lie in [0, 1]")
        if not np.isfinite(noise_sd) or noise_sd <= 0.0:
            raise ValueError("noise_sd must be positive and finite")
        self.variant = variant
        self.hidden = int(hidden)
        self.train_steps = int(train_steps)
        self.lr = float(lr)
        self.batch = int(batch)
        self.chains = int(chains)
        self.chain_steps = int(chain_steps)
        self.eps = float(eps)
        self.reinit = float(reinit)
        self.noise_sd = float(noise_sd)
        self.seed = seed
        self.params: dict = {}
        self.fitted = False

    # -- parameterisation ----------------------------------------------------- #
    def _init(self, rng: np.random.Generator) -> dict:
        p = {"L": np.eye(DIM) * 0.5, "b": np.zeros(DIM),
             "W": rng.normal(0.0, 1.0, (DIM, self.hidden)),
             "c": rng.normal(0.0, 0.5, self.hidden)}
        if CONFIG[self.variant]["classify"]:
            p["Wy"] = rng.normal(0.0, 0.1, (self.hidden, MODES))
            p["by"] = np.zeros(MODES)
        else:
            p["v"] = rng.normal(0.0, 0.02, self.hidden)
        if CONFIG[self.variant]["neg"] == "nce":
            p["bias"] = np.zeros(1)
        return p

    def _features(self, x: np.ndarray) -> tuple:
        p = self.params
        return x @ p["L"], np.tanh(x @ p["W"] + p["c"])

    def _logits(self, h: np.ndarray) -> np.ndarray:
        p = self.params
        return h @ p["Wy"] + p["by"]

    def energy(self, x: np.ndarray) -> np.ndarray:
        """(n, DIM) -> (n,) unnormalised log-density, negated."""
        if not self.fitted:
            raise RuntimeError("call fit first")
        x = _check_points(x)
        q, h = self._features(x)
        base = 0.5 * (q ** 2).sum(axis=1) + x @ self.params["b"]
        if "Wy" not in self.params:
            return base + h @ self.params["v"]
        f = self._logits(h)
        top = f.max(axis=1)
        return base - (top + np.log(np.exp(f - top[:, None]).sum(axis=1)))

    def score(self, x: np.ndarray) -> np.ndarray:
        """-grad E, the model's estimate of grad log p, (n, DIM)."""
        if not self.fitted:
            raise RuntimeError("call fit first")
        return -self._grad(_check_points(x))

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Class-conditional energies, (n, MODES); jem only."""
        if "Wy" not in self.params:
            raise RuntimeError("logits need the jem variant")
        _, h = self._features(_check_points(x))
        return self._logits(h)

    def _grad(self, x: np.ndarray, label: int | None = None) -> np.ndarray:
        p = self.params
        q, h = self._features(x)
        g = q @ p["L"].T + p["b"]
        if "Wy" not in p:
            return g + ((1.0 - h ** 2) * p["v"]) @ p["W"].T
        if label is None:
            f = self._logits(h)
            soft = np.exp(f - f.max(axis=1, keepdims=True))
            mix = soft / soft.sum(axis=1, keepdims=True)
            back = -((mix @ p["Wy"].T) * (1.0 - h ** 2)) @ p["W"].T
            return g + back
        # Class-conditional: E(x | y) = base(x) - f_y(x), so grad E loses the
        # soft mixture and keeps only column `label` of the head.
        back = -(p["Wy"][:, label] * (1.0 - h ** 2)) @ p["W"].T
        return g + back

    # -- one gradient of E with respect to its parameters --------------------- #
    def _param_grads(self, x: np.ndarray, w: np.ndarray) -> dict:
        p = self.params
        q, h = self._features(x)
        w = w[:, None]
        grads = {"L": x.T @ (w * q), "b": (w * x).sum(axis=0)}
        if "Wy" not in p:
            coef = w * (1.0 - h ** 2) * p["v"]
            grads["W"] = x.T @ coef
            grads["c"] = coef.sum(axis=0)
            grads["v"] = (w * h).sum(axis=0)
            if "bias" in p:
                grads["bias"] = np.zeros(1)
            return grads
        f = self._logits(h)
        soft = np.exp(f - f.max(axis=1, keepdims=True))
        soft = soft / soft.sum(axis=1, keepdims=True)
        coef = -(w * soft) @ p["Wy"].T * (1.0 - h ** 2)
        grads["W"] = x.T @ coef
        grads["c"] = coef.sum(axis=0)
        grads["Wy"] = h.T @ (-(w * soft))
        grads["by"] = -(w * soft).sum(axis=0)
        if "bias" in p:
            grads["bias"] = np.zeros(1)
        return grads

    # -- Langevin ------------------------------------------------------------- #
    def _langevin(self, x: np.ndarray, steps: int, eps: float,
                  rng: np.random.Generator, temp: float = 1.0,
                  label: int | None = None) -> np.ndarray:
        for _ in range(steps):
            g = np.clip(self._grad(x, label), -50.0, 50.0)
            x = x - (eps / temp) * g
            x = x + np.sqrt(2.0 * eps) * rng.normal(size=x.shape)
            x = np.clip(x, -8.0, 8.0)
        return x

    def sample(self, n: int, seed: int = 0, steps: int = SAMPLE_STEPS,
               eps: float = EPS, width: float = WIDTH,
               label: int | None = None, anneal: bool | None = None
               ) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be positive and finite")
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError("width must be positive and finite")
        if label is not None:
            if "Wy" not in self.params:
                raise ValueError("label needs the jem variant")
            if not isinstance(label, (int, np.integer)) or not 0 <= label < MODES:
                raise ValueError(f"label must be an integer in [0, {MODES})")
        if anneal is None:
            anneal = bool(CONFIG[self.variant]["anneal"])
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, width, (int(n), DIM))
        if anneal:
            half = max(steps // 2, 1)
            for i in range(steps):
                temp = 4.0 - 3.0 * min(i / half, 1.0)
                x = self._langevin(x, 1, eps, rng, temp, label)
            return x
        return self._langevin(x, steps, eps, rng, 1.0, label)

    # -- training ------------------------------------------------------------- #
    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> EnergyModel:
        x = _check_points(x)
        if y is not None and len(y) != len(x):
            raise ValueError("y must have one label per point")
        rng = np.random.default_rng(self.seed)
        self.params = self._init(rng)
        self.fitted = True
        opt = _Adam(self.params, self.lr)
        chains = rng.normal(0.0, WIDTH, (self.chains, DIM))
        for step in range(self.train_steps):
            idx = rng.integers(0, len(x), self.batch)
            xb = x[idx]
            cfg = CONFIG[self.variant]
            if cfg["neg"] == "nce":
                self._nce_step(opt, xb, rng)
                continue
            if cfg["neg"] == "cd":
                neg = xb + rng.normal(0.0, self.eps, xb.shape)
                neg = self._langevin(neg, self.chain_steps, self.eps, rng)
            else:
                temp = 1.0
                if cfg["anneal"]:
                    temp = 4.0 - 3.0 * step / max(self.train_steps - 1, 1)
                neg = self._langevin(chains, self.chain_steps, self.eps, rng,
                                     temp)
                keep = rng.random(len(neg)) >= self.reinit
                fresh = rng.normal(0.0, WIDTH, neg.shape)
                neg = np.where(keep[:, None], neg, fresh)
                chains = neg.copy()
            grads = self._param_grads(xb, np.full(len(xb), 1.0 / len(xb)))
            more = self._param_grads(neg, np.full(len(neg), -1.0 / len(neg)))
            for key in grads:
                grads[key] += more[key]
            if cfg["classify"]:
                self._add_classifier(grads, xb, None if y is None else y[idx])
            opt.step(self.params, grads)
        return self

    def _add_classifier(self, grads: dict, xb: np.ndarray,
                        yb: np.ndarray | None) -> None:
        """Cross-entropy on labels, added to the energy gradient."""
        f = self.logits(xb)
        soft = np.exp(f - f.max(axis=1, keepdims=True))
        soft = soft / soft.sum(axis=1, keepdims=True)
        target = np.zeros_like(soft)
        if yb is None:
            target[:, 0] = 1.0
        else:
            target[np.arange(len(xb)), yb] = 1.0
        d = (soft - target) / len(xb)
        _, h = self._features(xb)
        grads["Wy"] += h.T @ d
        grads["by"] += d.sum(axis=0)

    def _nce_step(self, opt: _Adam, xb: np.ndarray,
                  rng: np.random.Generator) -> None:
        z = rng.normal(0.0, self.noise_sd, xb.shape)
        # logit = -E(x) - log q(x) + b, the textbook NCE classifier. With this
        # sign exp(-E) is a density, not a density ratio, so sample() is
        # consistent with the objective.
        pos = -self.energy(xb) - _log_noise(xb, self.noise_sd)
        neg = -self.energy(z) - _log_noise(z, self.noise_sd)
        pos = pos + self.params["bias"]
        neg = neg + self.params["bias"]
        d_pos = _sigmoid(pos) - 1.0
        d_neg = _sigmoid(neg)
        grads = self._param_grads(xb, -d_pos / len(xb))
        more = self._param_grads(z, -d_neg / len(z))
        for key in grads:
            grads[key] += more[key]
        grads["bias"] = np.array([(d_pos.sum() + d_neg.sum())
                                  / (len(xb) + len(z))])
        opt.step(self.params, grads)

    def n_params(self) -> int:
        if not self.fitted:
            raise RuntimeError("call fit first")
        return int(sum(v.size for v in self.params.values()))


def _log_noise(x: np.ndarray, sd: float) -> np.ndarray:
    """Log density of N(0, sd^2 I) in DIM dimensions, up to nothing."""
    base = -DIM * (np.log(sd) + 0.5 * np.log(2 * np.pi))
    return -0.5 * (x ** 2).sum(axis=1) / sd ** 2 + base


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def _metrics(model: EnergyModel, x: np.ndarray,
             y: np.ndarray | None = None) -> dict:
    s, t = model.score(x), exact_score(x)
    cos = float((s * t).sum() / (np.linalg.norm(s) * np.linalg.norm(t)))
    e = model.energy(x)
    corr = float(np.corrcoef(e, exact_energy(x))[0, 1])
    origin = float(model.energy(np.zeros((1, DIM)))[0])
    gap = origin - float(model.energy(centres()[:1])[0])
    covered, share, dist = mode_stats(model.sample(512, seed=3))
    out = {"cos": cos, "corr": corr, "modes": covered, "share": share,
           "dist": dist, "gap": gap}
    if y is not None and "Wy" in model.params:
        out["acc"] = float(np.mean(model.logits(x).argmax(axis=1) == y))
    return out


def _ring(radius: float, theta: np.ndarray) -> np.ndarray:
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)


def _panel(points: np.ndarray, width: int = 15, height: int = 9,
           lim: float = 2.7, tol: float = 0.30) -> list:
    c = centres()
    rows = []
    for j in range(height):
        y = lim - 2.0 * lim * j / (height - 1)
        line = []
        for i in range(width):
            x = -lim + 2.0 * lim * i / (width - 1)
            d = np.linalg.norm(c - np.array([x, y]), axis=1)
            line.append(str(int(d.argmin())) if d.min() < tol else ".")
        rows.append("".join(line))
    return rows


def demo() -> None:
    x, y = make_modes(0, 4096)
    xt, yt = make_modes(1, 512)
    c = centres()
    print(f"data: {len(x)} train + {len(xt)} test, {MODES} Gaussian modes on a "
          f"ring of radius {RADIUS}, spread {SPREAD}")
    print(f"one fit: {TRAIN_STEPS} steps x ({BATCH} data + {CHAINS} chains x "
          f"{CHAIN_STEPS} Langevin steps) gradient evaluations")

    print("\n== exact reference ==")
    at_mode = float(exact_energy(c[:1])[0])
    at_origin = float(exact_energy(np.zeros((1, DIM)))[0])
    print(f"  energy at a mode centre {at_mode:.6f} = log {MODES}")
    print(f"  energy at the origin    {at_origin:.3f}")
    print(f"  the gap every model below tries to learn: "
          f"{at_origin - at_mode:.3f}")
    assert abs(at_mode - np.log(MODES)) < 1e-9
    assert at_origin > 100.0
    centre_score = exact_score(c[:1])
    assert np.abs(centre_score).max() < 1e-9
    near = c[:1] + np.array([[0.05, 0.0]])
    inward = exact_score(near) / np.linalg.norm(exact_score(near))
    radial = float(-inward[0, 0])
    print(f"  score at the centre {np.abs(centre_score).max():.1e}; just "
          f"outside it, cosine with the inward radius {radial:.6f}")
    assert radial > 0.999
    covered, share, dist = mode_stats(x[:512])
    print(f"  true samples: {covered} modes, largest share {share:.3f}, "
          f"mean radius {dist:.3f}")
    assert covered == MODES and 0.10 < share < 0.15

    print("\n== gradient check (central differences, h = 1e-5) ==")
    rng = np.random.default_rng(0)
    xb = xt[rng.integers(0, len(xt), 16)]
    w = rng.normal(size=len(xb))
    for v in VARIANTS:
        probe = EnergyModel(v, train_steps=5).fit(x, y)
        grads = probe._param_grads(xb, w)
        worst = 0.0
        for key, val in probe.params.items():
            for _ in range(6):
                idx = tuple(int(rng.integers(0, s)) for s in val.shape)
                old = val[idx]
                val[idx] = old + 1e-5
                plus = float((probe.energy(xb) * w).sum())
                val[idx] = old - 1e-5
                minus = float((probe.energy(xb) * w).sum())
                val[idx] = old
                num = (plus - minus) / 2e-5
                den = max(abs(num), abs(grads[key][idx]), 1e-6)
                worst = max(worst, abs(num - grads[key][idx]) / den)
        assert worst < 1e-5, (v, worst)
        print(f"  {v:22s} worst relative error over params {worst:.1e}")
        fit = probe.score(xt[:8])
        num = np.zeros_like(fit)
        for d in range(DIM):
            plus, minus = xt[:8].copy(), xt[:8].copy()
            plus[:, d] += 1e-5
            minus[:, d] -= 1e-5
            num[:, d] = -(probe.energy(plus) - probe.energy(minus)) / 2e-5
        err = float(np.abs(num - fit).max())
        assert err < 1e-8
        print(f"  {'':22s} score vs -dE/dx, max abs error {err:.1e}")

    print("\n== fit ==")
    print(f"  {'variant':22s} {'params':>6s} {'cos':>6s} {'corr':>6s} "
          f"{'modes':>5s} {'share':>6s} {'dist':>6s} {'gap':>7s}")
    models, table = {}, {}
    for v in VARIANTS:
        model = EnergyModel(v).fit(x, y)
        models[v] = model
        m = _metrics(model, xt, yt)
        table[v] = m
        print(f"  {v:22s} {model.n_params():6d} {m['cos']:6.3f} "
              f"{m['corr']:6.3f} {m['modes']:5d} {m['share']:6.3f} "
              f"{m['dist']:6.3f} {m['gap']:7.2f}")
    print(f"  jem classifier accuracy on test data {table['jem']['acc']:.3f}")
    for v in VARIANTS:
        m = table[v]
        assert m["cos"] > 0.65, (v, m["cos"])
        assert m["modes"] == MODES, (v, m["modes"])
        assert m["share"] < 0.25, (v, m["share"])
        assert m["gap"] > 5.0, (v, m["gap"])
    assert table["jem"]["acc"] > 0.95
    assert table["noise_contrastive"]["corr"] > table["ebm"]["corr"]
    assert (table["contrastive_divergence"]["dist"]
            < table["noise_contrastive"]["dist"])

    print("\n== where the score is right ==")
    theta = np.random.default_rng(5).uniform(0.0, 2.0 * np.pi, 256)
    radii = (0.5, 1.0, 1.5, 2.0, 2.6)
    print("  cosine with the exact score on rings of each radius")
    print(f"  {'variant':22s}" + "".join(f" {r:5.1f}" for r in radii))
    for v in VARIANTS:
        line = f"  {v:22s}"
        for r in radii:
            s = models[v].score(_ring(r, theta))
            t = exact_score(_ring(r, theta))
            line += f" {(s * t).sum() / np.linalg.norm(s) / np.linalg.norm(t):5.3f}"
        print(line)
    rim = float(np.median([
        (models[v].score(_ring(1.5, theta)) * exact_score(_ring(1.5, theta))
         ).sum() / np.linalg.norm(models[v].score(_ring(1.5, theta)))
        / np.linalg.norm(exact_score(_ring(1.5, theta))) for v in VARIANTS]))
    print(f"  median at the rim (r = 1.5, where no chain visits) {rim:.3f}")
    assert rim < 0.75

    print("\n== the score's radial profile (ebm) ==")
    print(f"  {'r':>4s} {'true':>8s} {'model':>8s} {'|true|':>8s} "
          f"{'|model|':>8s}")
    profile = {}
    for r in (0.5, 1.0, 1.5, 2.0, 2.6):
        pts = _ring(r, theta)
        unit = pts / r
        st, sm = exact_score(pts), models["ebm"].score(pts)
        row = (float((st * unit).sum(axis=1).mean()),
               float((sm * unit).sum(axis=1).mean()),
               float(np.linalg.norm(st, axis=1).mean()),
               float(np.linalg.norm(sm, axis=1).mean()))
        profile[r] = row
        print(f"  {r:4.1f} {row[0]:8.2f} {row[1]:8.2f} {row[2]:8.2f} "
              f"{row[3]:8.2f}")
    assert profile[0.5][0] > 0.0 and profile[2.6][0] < 0.0
    assert profile[0.5][1] > 0.0 and profile[2.6][1] < 0.0
    assert profile[1.5][2] / profile[1.5][3] > 3.0
    print("  the sign agrees inside and outside; the magnitude at the rim "
          "does not")

    print("\n== class-conditional sampling (jem) ==")
    print(f"  {'label':>5s} {'purity':>7s} {'mean dist':>10s}")
    jem = models["jem"]
    for k in range(MODES):
        xs = jem.sample(64, seed=10 + k, steps=200, label=k)
        d = np.linalg.norm(xs[:, None, :] - c[None], axis=2)
        purity = float(np.mean(d.argmin(axis=1) == k))
        print(f"  {k:5d} {purity:7.3f} {np.linalg.norm(xs - c[k], axis=1).mean():10.3f}")
        assert purity > 0.9, (k, purity)

    print("\n== landscape (256 points, digit = nearest mode, . = none) ==")
    print(f"  {'data':15s}   {'ebm samples':15s}")
    lefts = _panel(x[:256])
    rights = _panel(models["ebm"].sample(256, 3))
    for left, right in zip(lefts, rights, strict=True):
        print(f"  {left}   {right}")

    print("\n== persistence: what the chains remember (1200 steps each) ==")
    print(f"  {'reinit':>6s} {'cos':>6s} {'modes':>5s} {'dist':>6s}")
    sweep = {}
    for r in (0.0, 0.05, 0.5, 1.0):
        m = _metrics(EnergyModel("ebm", reinit=r, train_steps=1200).fit(x), xt)
        sweep[r] = m
        print(f"  {r:6.2f} {m['cos']:6.3f} {m['modes']:5d} {m['dist']:6.3f}")
    assert sweep[0.0]["cos"] > 0.5
    assert sweep[1.0]["cos"] < 0.3
    assert sweep[1.0]["modes"] < MODES
    assert sweep[0.0]["cos"] > sweep[0.5]["cos"] > sweep[1.0]["cos"]

    print("\n== determinism ==")
    a = EnergyModel("ebm", train_steps=60).fit(x)
    b = EnergyModel("ebm", train_steps=60).fit(x)
    d = EnergyModel("ebm", train_steps=60, seed=1).fit(x)
    assert np.array_equal(a.energy(xt), b.energy(xt))
    assert np.abs(a.energy(xt) - d.energy(xt)).max() > 1e-6
    print("  two fits with seed 0 agree bit for bit; seed 1 differs")

    print("\n== refusals ==")
    short = EnergyModel("ebm", train_steps=3)
    cases = [
        lambda: EnergyModel("nope"),
        lambda: EnergyModel("ebm", hidden=1),
        lambda: EnergyModel("ebm", train_steps=0),
        lambda: EnergyModel("ebm", batch=1),
        lambda: EnergyModel("ebm", chains=1),
        lambda: EnergyModel("ebm", chain_steps=-3),
        lambda: EnergyModel("ebm", lr=0.0),
        lambda: EnergyModel("ebm", lr=np.inf),
        lambda: EnergyModel("ebm", eps=0.0),
        lambda: EnergyModel("ebm", eps=-0.1),
        lambda: EnergyModel("ebm", reinit=-0.01),
        lambda: EnergyModel("ebm", reinit=1.5),
        lambda: EnergyModel("ebm", noise_sd=0.0),
        lambda: EnergyModel("noise_contrastive", noise_sd=np.nan),
        lambda: short.energy(x[:4]),
        lambda: short.score(x[:4]),
        lambda: short.sample(4),
        lambda: short.n_params(),
        lambda: short.fit(x[:, 0]),
        lambda: short.fit(np.zeros((4, DIM + 1))),
        lambda: short.fit(np.full((4, DIM), np.nan)),
        lambda: short.fit(x[:4], np.zeros(3, dtype=int)),
        lambda: short.energy(x[:4, 0]),
        lambda: short.score(np.zeros((4, DIM + 1))),
    ]
    good = EnergyModel("ebm", train_steps=3).fit(x)
    cases += [
        lambda: good.sample(0),
        lambda: good.sample(4, steps=0),
        lambda: good.sample(4, label=1),
        lambda: good.logits(x[:4]),
        lambda: good.sample(4, eps=-0.1),
    ]
    jem_short = EnergyModel("jem", train_steps=3).fit(x, y)
    cases += [
        lambda: jem_short.sample(4, label=MODES),
        lambda: jem_short.sample(4, label=-1),
        lambda: jem_short.energy(np.zeros((0, DIM))),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\nenergy_based demo passed")


if __name__ == "__main__":
    demo()
