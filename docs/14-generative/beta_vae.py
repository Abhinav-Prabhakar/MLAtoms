"""β-VAE and the three refinements that pull the β knob apart.

Chapter:   14-generative
Companion: beta_vae.md
Tier 3 · 4 variants: beta, beta_tc, factor_vae, dip_vae
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("beta", "beta_tc", "factor_vae", "dip_vae")

DIM = 3
LATENT = 6
LEVELS = 4
NOISE = 0.06
SPACING = 0.9
PER_LEVEL = 128
HIDDEN = 64
DISCRIM_HIDDEN = 32
BATCH = 256
STEPS = 3000
LR = 2e-3
DISCRIM_LR = 2e-3
DISCRIM_STEPS = 3
WARMUP = 500
LOG2PI = np.log(2.0 * np.pi)

CONFIG = {
    "beta": {"beta": 8.0, "alpha": 1.0, "gamma": 1.0, "lam": 0.0, "tc": 0.0},
    "beta_tc": {"beta": 1.0, "alpha": 1.0, "gamma": 1.0, "lam": 0.0, "tc": 8.0},
    "factor_vae": {"beta": 1.0, "alpha": 1.0, "gamma": 1.0, "lam": 0.0,
                   "tc": 3.0},
    "dip_vae": {"beta": 0.2, "alpha": 1.0, "gamma": 1.0, "lam": 5.0, "tc": 0.0},
}


# --------------------------------------------------------------------------- #
# Data: three independent factors, four levels each
# --------------------------------------------------------------------------- #
def make_data(seed: int, per_level: int = PER_LEVEL) -> tuple:
    """Return (x, f): observations and their integer factor assignments."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(LEVELS)] * DIM, indexing="ij"),
                    axis=-1).reshape(-1, DIM)
    f = np.repeat(grid, per_level, axis=0)
    f = f[rng.permutation(len(f))]
    x = (f - (LEVELS - 1) / 2.0) * SPACING + rng.normal(0.0, NOISE, f.shape)
    return x, f


def factor_scores(z: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Correlation ratio eta^2 of each latent dim against each factor.

    eta^2 = 1 - E[Var(z_j | f_k)] / Var(z_j), in [0, 1]; it is the fraction of
    a latent dimension's variance explained by a factor's level.
    """
    z = np.asarray(z, dtype=float)
    f = np.asarray(f)
    out = np.zeros((z.shape[1], f.shape[1]))
    for j in range(z.shape[1]):
        total = z[:, j].var()
        if total < 1e-12:
            continue
        for k in range(f.shape[1]):
            within = [z[f[:, k] == v, j].var() for v in range(LEVELS)
                      if (f[:, k] == v).sum() > 1]
            out[j, k] = 1.0 - float(np.mean(within)) / total
    return out


def score_summary(s: np.ndarray) -> tuple:
    """(best eta^2 per factor, gap to the second best, factors sharing a dim)."""
    best = s.max(axis=0)
    second = np.sort(s, axis=0)[-2]
    top = s.argmax(axis=0)
    return best, best - second, len(top) - len(set(top.tolist()))


# --------------------------------------------------------------------------- #
# MLP, optimiser, Gaussian helpers
# --------------------------------------------------------------------------- #
def _silu(x: np.ndarray) -> np.ndarray:
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def _dsilu(x: np.ndarray) -> np.ndarray:
    s = 0.5 * (1.0 + np.tanh(0.5 * x))
    return s + x * s * (1.0 - s)


def _mlp_init(rng: np.random.Generator, sizes: list) -> list:
    out = []
    for a, b in zip(sizes, sizes[1:], strict=False):
        out += [rng.normal(0.0, np.sqrt(2.0 / a), (a, b)), np.zeros(b)]
    return out


def _mlp_forward(P: list, h: np.ndarray) -> tuple:
    h1 = h @ P[0] + P[1]
    a1 = _silu(h1)
    h2 = a1 @ P[2] + P[3]
    a2 = _silu(h2)
    return a2 @ P[4] + P[5], (h, h1, a1, h2, a2)


def _mlp_backward(P: list, cache: tuple, d: np.ndarray) -> tuple:
    h, h1, a1, h2, a2 = cache
    gW3, gb3 = a2.T @ d, d.sum(axis=0)
    d = (d @ P[4].T) * _dsilu(h2)
    gW2, gb2 = a1.T @ d, d.sum(axis=0)
    d = (d @ P[2].T) * _dsilu(h1)
    gW1, gb1 = h.T @ d, d.sum(axis=0)
    return d @ P[0].T, [gW1, gb1, gW2, gb2, gW3, gb3]


class _Adam:
    def __init__(self, params: list, lr: float) -> None:
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params: list, grads: list) -> None:
        self.t += 1
        c1 = 1.0 - 0.9 ** self.t
        c2 = 1.0 - 0.999 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v, strict=True):
            m[...] = 0.9 * m + 0.1 * g
            v[...] = 0.999 * v + 0.001 * g ** 2
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)


def _log_gauss(z: np.ndarray, mu: np.ndarray, lv: np.ndarray) -> np.ndarray:
    """log N(z; mu, exp(lv)) summed over the last axis, broadcast over rows."""
    return -0.5 * (((z - mu) ** 2) * np.exp(-lv) + lv + LOG2PI).sum(axis=-1)


def _logsumexp(a: np.ndarray) -> np.ndarray:
    m = a.max(axis=1, keepdims=True)
    return m + np.log(np.exp(a - m).sum(axis=1, keepdims=True))


def _responsibilities(z: np.ndarray, mu: np.ndarray,
                      lv: np.ndarray) -> np.ndarray:
    """Weights of each mixture component at each sample, shape (n, n)."""
    logc = _log_gauss(z[:, None, :], mu[None, :, :], lv[None, :, :])
    return np.exp(logc - _logsumexp(logc))


def _check(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != DIM:
        raise ValueError(f"x must have shape (n, {DIM})")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must be finite")
    return x


# --------------------------------------------------------------------------- #
# KL estimator: the three terms of the decomposition
# --------------------------------------------------------------------------- #
def kl_terms(mu: np.ndarray, lv: np.ndarray, z: np.ndarray) -> dict:
    """Minibatch estimate of the KL decomposition (Chen et al., eq. 9).

    Every term is estimated at the sampled `z` with the aggregate posterior
    approximated by the batch itself. `analytic` is the closed-form mean KL,
    which the three estimates must sum to.
    """
    n = len(z)
    logc = _log_gauss(z[:, None, :], mu[None, :, :], lv[None, :, :])
    own = logc[np.arange(n), np.arange(n)]
    logq = _logsumexp(logc)[:, 0] - np.log(n)
    marg = np.zeros(n)
    for j in range(z.shape[1]):
        d = z[:, j][:, None] - mu[None, :, j]
        logc = -0.5 * (d ** 2 * np.exp(-lv[:, j])[None] + lv[None, :, j] + LOG2PI)
        marg = marg + _logsumexp(logc)[:, 0] - np.log(n)
    index_code = float(np.mean(own - logq))
    total_corr = float(np.mean(logq - marg))
    width = z.shape[1]
    dim_kl = float(np.mean(marg + 0.5 * (z ** 2).sum(axis=1) + 0.5 * width * LOG2PI))
    analytic = float(0.5 * (mu ** 2 + np.exp(lv) - lv - 1.0).sum(axis=1).mean())
    return {"index_code": index_code, "total_corr": total_corr,
            "dim_kl": dim_kl, "analytic": analytic}


def gaussian_kl(mu: np.ndarray, var: np.ndarray) -> float:
    """KL(N(mu, diag var) || N(0, I)) in closed form."""
    mu = np.asarray(mu, dtype=float)
    var = np.asarray(var, dtype=float)
    return float(0.5 * (mu ** 2 + var - np.log(var) - 1.0).sum())


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class BetaVAE:
    """A diagonal-Gaussian VAE with four ways of weighting its KL term."""

    def __init__(self, variant: str = "beta", *, beta: float | None = None,
                 alpha: float | None = None, gamma: float | None = None,
                 lam: float | None = None, tc: float | None = None,
                 latent: int = LATENT, hidden: int = HIDDEN,
                 train_steps: int = STEPS, batch: int = BATCH,
                 lr: float = LR, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        for name, value in (("latent", latent), ("hidden", hidden),
                            ("batch", batch), ("train_steps", train_steps)):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (("beta", beta), ("alpha", alpha), ("gamma", gamma),
                            ("lam", lam), ("tc", tc)):
            if value is not None and (not np.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        cfg = CONFIG[variant]
        self.variant = variant
        self.beta = float(cfg["beta"] if beta is None else beta)
        self.alpha = float(cfg["alpha"] if alpha is None else alpha)
        self.gamma = float(cfg["gamma"] if gamma is None else gamma)
        self.lam = float(cfg["lam"] if lam is None else lam)
        self.tc = float(cfg["tc"] if tc is None else tc)
        self.latent = int(latent)
        self.hidden = int(hidden)
        self.train_steps = int(train_steps)
        self.batch = int(batch)
        self.lr = float(lr)
        self.seed = seed
        self.enc: list = []
        self.dec: list = []
        self.disc: list = []
        self.fitted = False

    # -- training ------------------------------------------------------------- #
    def fit(self, x: np.ndarray) -> BetaVAE:
        x = _check(x)
        rng = np.random.default_rng(self.seed)
        self.enc = _mlp_init(rng, [DIM, self.hidden, self.hidden, 2 * self.latent])
        self.dec = _mlp_init(rng, [self.latent, self.hidden, self.hidden, DIM])
        self.disc = _mlp_init(rng, [self.latent, DISCRIM_HIDDEN, DISCRIM_HIDDEN, 1])
        opt_e = _Adam(self.enc, self.lr)
        opt_d = _Adam(self.dec, self.lr)
        opt_c = _Adam(self.disc, DISCRIM_LR)

        for step in range(self.train_steps):
            xb = x[rng.integers(0, len(x), self.batch)]
            n = len(xb)
            h, cache_e = _mlp_forward(self.enc, xb)
            mu, lv = h[:, :self.latent], h[:, self.latent:]
            sd = np.exp(0.5 * lv)
            eps = rng.normal(0.0, 1.0, mu.shape)
            z = mu + sd * eps
            xh, cache_d = _mlp_forward(self.dec, z)

            dz, gd = _mlp_backward(self.dec, cache_d,
                                   (xh - xb) / (n * NOISE ** 2))
            if self.variant == "beta_tc":
                alpha, weight, gamma = self.alpha, self.tc, self.gamma
                dz = dz + (weight - alpha) * self.logq_grad(z, mu, lv) / n
                dz = dz + (gamma - weight) * self.marginal_grad(z, mu, lv) / n
            elif self.variant == "factor_vae" and step >= WARMUP:
                dz = dz + self.tc * self.discriminator_grad(z)
            elif self.variant == "dip_vae":
                dz = dz + self.dip_grad(z) * self.lam
            if self.variant == "beta_tc":
                w_mu, w_lv = self.alpha, self.gamma
            else:
                w_mu = w_lv = self.beta
            dmu = dz + w_mu * mu / n
            dlv = dz * eps * 0.5 * sd + w_lv * 0.5 * (np.exp(lv) - 1.0) / n

            _, ge = _mlp_backward(self.enc, cache_e, np.hstack([dmu, dlv]))
            opt_e.step(self.enc, ge)
            opt_d.step(self.dec, gd)
            if self.variant == "factor_vae":
                for _ in range(DISCRIM_STEPS):
                    self._discriminator_step(z, rng, opt_c)
        self.fitted = True
        return self

    def logq_grad(self, z: np.ndarray, mu: np.ndarray,
                   lv: np.ndarray) -> np.ndarray:
        """d/dz of log of the aggregate mixture at each row."""
        w = _responsibilities(z, mu, lv)
        score = -(z[:, None, :] - mu[None, :, :]) * np.exp(-lv)[None, :, :]
        return (w[:, :, None] * score).sum(axis=1)

    def marginal_grad(self, z: np.ndarray, mu: np.ndarray,
                       lv: np.ndarray) -> np.ndarray:
        """d/dz of sum_j log q_j(z_j)."""
        out = np.zeros_like(z)
        for j in range(self.latent):
            d = z[:, j][:, None] - mu[None, :, j]
            logc = -0.5 * (d ** 2 * np.exp(-lv[:, j])[None]
                           + lv[None, :, j] + LOG2PI)
            w = np.exp(logc - _logsumexp(logc))
            out[:, j] = (w * -d * np.exp(-lv[:, j])[None]).sum(axis=1)
        return out

    def discriminator_grad(self, z: np.ndarray) -> np.ndarray:
        """d/dz of the log-odds of the discriminator at the real samples."""
        _, cache = _mlp_forward(self.disc, z)
        d = np.ones((len(z), 1)) / len(z)
        return _mlp_backward(self.disc, cache, d)[0]

    def _discriminator_step(self, z: np.ndarray, rng: np.random.Generator,
                            opt: _Adam) -> None:
        shuffled = np.stack([z[rng.permutation(len(z)), j]
                             for j in range(self.latent)], axis=1)
        real, cache_r = _mlp_forward(self.disc, z)
        fake, cache_f = _mlp_forward(self.disc, shuffled)
        n = len(z)
        g_r = -np.exp(-real - np.logaddexp(0.0, -real)) / n
        g_f = np.exp(fake - np.logaddexp(0.0, fake)) / n
        _, gr = _mlp_backward(self.disc, cache_r, g_r)
        _, gf = _mlp_backward(self.disc, cache_f, g_f)
        opt.step(self.disc, [a + b for a, b in zip(gr, gf, strict=True)])

    def dip_grad(self, z: np.ndarray) -> np.ndarray:
        """d/dz of ||Cov(z) - I||_F^2."""
        centred = z - z.mean(axis=0)
        cov = centred.T @ centred / len(z)
        a = cov - np.eye(self.latent)
        return (4.0 / len(z)) * centred @ a

    # -- outputs -------------------------------------------------------------- #
    def encode(self, x: np.ndarray) -> tuple:
        if not self.fitted:
            raise RuntimeError("call fit first")
        h, _ = _mlp_forward(self.enc, _check(x))
        return h[:, :self.latent], h[:, self.latent:]

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        mu, _ = self.encode(x)
        return _mlp_forward(self.dec, mu)[0]

    def sample(self, n: int = 1024, *, seed: int = 0) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit first")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        rng = np.random.default_rng(seed)
        return _mlp_forward(self.dec, rng.normal(0.0, 1.0, (n, self.latent)))[0]

    def aggregate_cov(self, x: np.ndarray) -> np.ndarray:
        mu, _ = self.encode(x)
        centred = mu - mu.mean(axis=0)
        return centred.T @ centred / len(mu)

    def n_params(self) -> int:
        if not self.fitted:
            raise RuntimeError("call fit first")
        return int(sum(p.size for p in self.enc + self.dec + self.disc))


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(((a - b) ** 2).sum(axis=1).mean())


def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def _fd(fn, z: np.ndarray, rows: int = 8, step: float = 1e-6) -> np.ndarray:
    """Central differences of a scalar function, one coordinate at a time."""
    out = np.zeros((rows, z.shape[1]))
    for i in range(rows):
        for k in range(z.shape[1]):
            bump = np.zeros_like(z)
            bump[i, k] = step
            out[i, k] = (fn(z + bump) - fn(z - bump)) / (2.0 * step)
    return out


def _kl_full(cov: np.ndarray) -> float:
    """KL(N(0, cov) || N(0, I)) for a full covariance matrix."""
    return float(0.5 * (np.trace(cov) - np.linalg.slogdet(cov)[1] - len(cov)))


def _numbers(model: BetaVAE, x: np.ndarray,
             f: np.ndarray) -> tuple:
    mu, lv = model.encode(x)
    rec = _mse(x, model.reconstruct(x))
    best, gap, shared = score_summary(factor_scores(mu, f))
    return rec, best, gap, shared


def _terms(model: BetaVAE, x: np.ndarray, seed: int = 0,
           n: int = 1024) -> dict:
    """The three KL terms on a subsample: the estimator holds an n x n table."""
    mu, lv = model.encode(x[:n])
    rng = np.random.default_rng(seed)
    z = mu + np.exp(0.5 * lv) * rng.normal(0.0, 1.0, mu.shape)
    return kl_terms(mu, lv, z)


def _vec(v: np.ndarray) -> str:
    return " ".join(f"{u:4.2f}" for u in v)


def demo() -> None:
    x, f = make_data(0)
    xt, ft = make_data(1)
    floor = DIM * NOISE ** 2
    print(f"data: {len(x)} train + {len(xt)} test, {LEVELS}^{DIM} = "
          f"{LEVELS ** DIM} cells, spacing {SPACING}, sd {NOISE}")
    print(f"floor {floor:.4f} = {DIM} x {NOISE}^2: what a decoder that knows "
          f"the cell cannot remove")

    print("\nbeta sweep  (variant 'beta', everything else fixed)")
    print("  beta    recon  /floor   eta^2 per factor       gap per factor"
          "       TC")
    rows = {}
    for beta in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0):
        model = BetaVAE("beta", beta=beta).fit(x)
        rec, best, gap, shared = _numbers(model, xt, ft)
        terms = _terms(model, xt)
        rows[beta] = (model, rec, best, gap, shared, terms)
        print(f"  {beta:4.1f} {rec:8.5f} {rec / floor:7.2f}   "
              f"{_vec(best)}    {_vec(gap)}    {terms['total_corr']:5.2f}")
    small = rows[1.0][3].copy()
    large = rows[8.0][3]
    print("  gap is eta^2 of the best latent dim for a factor minus the second"
          " best")
    assert large.mean() > small.mean()

    print("\nvariant comparison  (same steps, same architecture)")
    print("  variant       recon  /floor   gap per factor    TC    SKL   "
          "params")
    table = {}
    for name in VARIANTS:
        model = BetaVAE(name).fit(x)
        rec, best, gap, shared = _numbers(model, xt, ft)
        terms = _terms(model, xt)
        table[name] = (model, rec, gap, shared, terms)
        print(f"  {name:11s} {rec:8.5f} {rec / floor:7.2f}   {_vec(gap)}   "
              f"{terms['total_corr']:5.2f} {terms['dim_kl']:6.2f}   "
              f"{model.n_params():6d}")
    print("  shared: how many factors pick the same latent dimension as best")
    for name, (_, _, _, shared, _) in table.items():
        print(f"    {name:11s} {shared}")

    def null_tc(model: BetaVAE, n: int = 1024, seed: int = 1) -> float:
        """TC of the same marginals with the columns made independent."""
        mu0, lv0 = model.encode(xt[:n])
        r2 = np.random.default_rng(seed)
        z0 = mu0 + np.exp(0.5 * lv0) * r2.normal(0.0, 1.0, mu0.shape)
        order = [r2.permutation(n) for _ in range(LATENT)]

        def mix(a):
            return np.stack([a[order[j], j] for j in range(LATENT)], axis=1)

        return kl_terms(mix(mu0), mix(lv0), mix(z0))["total_corr"]

    def disc_accuracy(model: BetaVAE, steps: int = 1500, seed: int = 2,
                      n: int = 2048) -> float:
        """Accuracy of a fresh discriminator trained on fixed latents."""
        mu0, lv0 = model.encode(xt[:n])
        r2 = np.random.default_rng(seed)
        z0 = mu0 + np.exp(0.5 * lv0) * r2.normal(0.0, 1.0, mu0.shape)
        scratch = BetaVAE("factor_vae")
        scratch.disc = _mlp_init(r2, [LATENT, DISCRIM_HIDDEN, DISCRIM_HIDDEN, 1])
        opt = _Adam(scratch.disc, DISCRIM_LR)
        for _ in range(steps):
            idx = r2.integers(0, n, BATCH)
            scratch._discriminator_step(z0[idx], r2, opt)
        real, _ = _mlp_forward(scratch.disc, z0)
        mixed = np.stack([z0[r2.permutation(n), j] for j in range(LATENT)], axis=1)
        fake, _ = _mlp_forward(scratch.disc, mixed)
        return float(0.5 * (np.mean(real > 0) + np.mean(fake < 0)))

    print("\nthe TC estimate has a floor; the discriminator has a ceiling")
    print("  latents       TC    null   disc acc")
    seen = [("beta=1", rows[1.0][0], rows[1.0][5]["total_corr"])]
    for name in ("beta", "beta_tc"):
        seen.append((name, table[name][0], table[name][4]["total_corr"]))
    acc = {}
    for label, model, tc in seen:
        floor_tc = null_tc(model)
        acc[label] = disc_accuracy(model)
        print(f"  {label:9s} {tc:7.3f} {floor_tc:7.3f} {acc[label]:10.3f}")
    print("  null = the same marginals with independent columns, i.e. the bias")
    print("  disc acc = one trained on these latents; 0.5 cannot tell them apart")
    assert acc["beta=1"] > acc["beta_tc"] + 0.03

    print("\nKL decomposition  I + TC + SKL against the closed form")
    print("  variant            I      TC     SKL      sum   closed    rel")
    for name, (_, _, _, _, terms) in table.items():
        total = terms["index_code"] + terms["total_corr"] + terms["dim_kl"]
        rel = abs(total - terms["analytic"]) / terms["analytic"]
        print(f"  {name:11s} {terms['index_code']:8.3f} "
              f"{terms['total_corr']:7.3f} {terms['dim_kl']:8.3f} "
              f"{total:8.3f} {terms['analytic']:8.3f} {rel:6.3f}")
        assert rel < 0.05

    print("\npenalty gradients against central differences")
    plain = rows[1.0][0]
    mu, lv = plain.encode(xt[:64])
    rng = np.random.default_rng(0)
    z = mu + np.exp(0.5 * lv) * rng.normal(0.0, 1.0, mu.shape)
    rows_shown = 8

    def logq_sum(point):
        lc = _log_gauss(point[:, None, :], mu[None], lv[None])
        return float(_logsumexp(lc)[:, 0].sum())

    def marginal_sum(point):
        acc = 0.0
        for j in range(LATENT):
            d = point[:, j][:, None] - mu[None, :, j]
            lc = -0.5 * (d ** 2 * np.exp(-lv[:, j])[None] + lv[None, :, j]
                         + LOG2PI)
            acc += float(_logsumexp(lc)[:, 0].sum())
        return acc

    checks = [("log q(z)", logq_sum, plain.logq_grad(z, mu, lv), 1.0),
              ("sum_j log q_j", marginal_sum,
               plain.marginal_grad(z, mu, lv), 1.0)]

    disc = table["factor_vae"][0]

    def logit_mean(point):
        out, _ = _mlp_forward(disc.disc, point)
        return float(out.mean())

    checks.append(("discriminator", logit_mean,
                   disc.discriminator_grad(z), 1.0))

    dip = table["dip_vae"][0]

    def cov_penalty(point):
        centred = point - point.mean(axis=0)
        cov = centred.T @ centred / len(point)
        return float(np.sum((cov - np.eye(LATENT)) ** 2))

    checks.append(("covariance", cov_penalty, dip.dip_grad(z), 1.0))

    for label, fn, grad, scale in checks:
        err = float(np.abs(scale * _fd(fn, z, rows_shown)
                           - grad[:rows_shown]).max())
        print(f"  {label:15s} per-coordinate {err:.2e}")
        assert err < 1e-5

    print("\nwhy the KL prefers a factorised posterior")
    base = np.array([[1.0, 0.0], [0.0, 1.0]])
    tilt = np.array([[1.4, 0.6], [0.6, 0.6]])
    print(f"  KL at the identity covariance          {_kl_full(base):8.5f}")
    print(f"  KL at a correlated one, same trace     {_kl_full(tilt):8.5f}")
    assert abs(_kl_full(base)) < 1e-12
    assert _kl_full(tilt) > 0.0

    print("\ndecorrelating is not decorrelating")
    ref = BetaVAE("beta", beta=CONFIG["dip_vae"]["beta"]).fit(x)
    print("  model        off-diagonal   TC of the same aggregate")
    offs = {}
    for label, model in (("beta 0.2", ref), ("dip_vae", table["dip_vae"][0])):
        cov = model.aggregate_cov(xt[:1024])
        offs[label] = float(np.sqrt(np.sum(
            (cov - np.diag(np.diag(cov))) ** 2)))
        print(f"  {label:11s} {offs[label]:12.3f}   {_terms(model, xt)['total_corr']:14.2f}")
    print("  the penalty drives second moments apart and total correlation up")
    assert offs["dip_vae"] < 0.5 * offs["beta 0.2"]

    print("\nGaussian KL: closed form against Monte Carlo")
    mu0 = np.array([0.7, -0.4, 1.1])
    var0 = np.array([0.5, 2.0, 0.25])
    exact = gaussian_kl(mu0, var0)
    rng = np.random.default_rng(4)
    draws = mu0 + np.sqrt(var0) * rng.normal(0.0, 1.0, (400_000, 3))
    logq = -0.5 * (((draws - mu0) ** 2) / var0 + np.log(var0) + LOG2PI).sum(1)
    logp = -0.5 * (draws ** 2 + LOG2PI).sum(1)
    mc = float(np.mean(logq - logp))
    print(f"  closed form {exact:8.5f}   Monte Carlo {mc:8.5f}")
    assert abs(exact - mc) < 0.02

    print("\nintegrity")
    model = rows[4.0][0]
    mu, lv = model.encode(xt[:512])

    def kl_of(m_, v_):
        return float(0.5 * (m_ ** 2 + np.exp(v_) - v_ - 1.0).sum(axis=1).mean())

    eps = np.zeros_like(mu)
    eps[:, 0] = 1e-6
    fd_mu = (kl_of(mu + eps, lv) - kl_of(mu - eps, lv)) / 2e-6
    fd_lv = (kl_of(mu, lv + eps) - kl_of(mu, lv - eps)) / 2e-6
    want_mu = float(mu[:, 0].mean())
    want_lv = float((0.5 * (np.exp(lv[:, 0]) - 1.0)).mean())
    print(f"  {'KL grad in mu':22s} {abs(fd_mu - want_mu):.2e}")
    print(f"  {'KL grad in logvar':22s} {abs(fd_lv - want_lv):.2e}")
    assert abs(fd_mu - want_mu) < 1e-6
    assert abs(fd_lv - want_lv) < 1e-6

    first = model.sample(128, seed=5)
    second = model.sample(128, seed=5)
    print(f"  {'sampling':22s} repeatable {np.array_equal(first, second)}")
    assert np.array_equal(first, second)
    assert np.allclose(model.reconstruct(xt[:8]), model.reconstruct(xt[:8]))

    cases = [
        lambda: BetaVAE("nope"),
        lambda: BetaVAE("beta", latent=0),
        lambda: BetaVAE("beta", hidden=0),
        lambda: BetaVAE("beta", batch=0),
        lambda: BetaVAE("beta", train_steps=0),
        lambda: BetaVAE("beta", lr=0.0),
        lambda: BetaVAE("beta", lr=float("inf")),
        lambda: BetaVAE("beta", beta=-1.0),
        lambda: BetaVAE("beta", alpha=float("nan")),
        lambda: BetaVAE("beta_tc", gamma=-0.5),
        lambda: BetaVAE("dip_vae", lam=-2.0),
        lambda: BetaVAE("factor_vae", tc=float("nan")),
        lambda: BetaVAE("beta").sample(4),
        lambda: BetaVAE("beta").encode(xt),
        lambda: BetaVAE("beta").reconstruct(xt),
        lambda: BetaVAE("beta").n_params(),
        lambda: BetaVAE("beta").aggregate_cov(xt),
        lambda: model.sample(0),
        lambda: model.sample(3.5),
        lambda: model.encode(np.zeros((4, 2))),
        lambda: model.encode(np.array([[0.0, 1.0, np.nan]])),
        lambda: BetaVAE("beta").fit(np.zeros((4, 2))),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"\n{refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\nbeta_vae demo passed")


if __name__ == "__main__":
    demo()
