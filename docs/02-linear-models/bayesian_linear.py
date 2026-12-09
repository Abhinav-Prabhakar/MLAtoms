"""Bayesian linear regression — conjugate, ARD, spike-slab, horseshoe.

Chapter:   02-linear-models
Companion: bayesian_linear.md
Tier 2 · 7 variants: conjugate, bayesian_ridge, ards, empirical_bayes,
predictive, spike_slab, horseshoe
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = (
    "conjugate",
    "bayesian_ridge",
    "ards",
    "empirical_bayes",
    "predictive",
    "spike_slab",
    "horseshoe",
)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _check_xy(X, y):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n, d)")
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X and y must be matching (n, d) and (n,)")
    if X.shape[0] < 5:
        raise ValueError("need at least 5 samples")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite")
    return X, y


class BayesianLinear:
    """Bayesian linear regression, y = b + X w + eps, eps ~ N(0, sigma2 I).

    The intercept is handled by centring X and y, so priors act on the
    slopes only. `conjugate` uses the given prior precision alpha and
    noise sd sigma in closed form. `bayesian_ridge` estimates both by
    MacKay evidence updates. `empirical_bayes` maximises the marginal
    likelihood over (alpha, sigma2) by a shrinking grid search.
    `ards` gives every slope its own precision, estimated the same
    way. `predictive` is the conjugate fit read through
    predictive_distribution. `spike_slab` enumerates all 2^d models
    exactly (d <= 16). `horseshoe` samples the global-local prior by
    Gibbs sampling at the given sigma.

    Parameters
    ----------
    variant : one of VARIANTS
    alpha : float, default 1.0
        Prior precision (conjugate/predictive) or initial value
        (bayesian_ridge/ards).
    sigma : float, default 1.0
        Noise sd where treated as known; initial value otherwise.
    slab_var : float, default 9.0
        Variance of the slab component in `spike_slab`.
    inclusion_prob : float, default 0.5
        Prior inclusion probability per slope in `spike_slab`.
    n_samples, burn_in : int, default 2000, 500
        Gibbs draws for `horseshoe`.
    max_iter : int, default 300
        Evidence-update iterations.
    tol : float, default 1e-8
        Evidence-update convergence tolerance.
    seed : int, default 0
        Seed for the horseshoe Gibbs sampler.
    """

    def __init__(
        self,
        variant: str = "conjugate",
        *,
        alpha: float = 1.0,
        sigma: float = 1.0,
        slab_var: float = 9.0,
        inclusion_prob: float = 0.5,
        n_samples: int = 2000,
        burn_in: int = 500,
        max_iter: int = 300,
        tol: float = 1e-8,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.alpha = _positive_float(alpha, "alpha")
        self.sigma = _positive_float(sigma, "sigma")
        self.slab_var = _positive_float(slab_var, "slab_var")
        incl = _positive_float(inclusion_prob, "inclusion_prob")
        if incl >= 1.0:
            raise ValueError("inclusion_prob must lie in (0, 1)")
        self.inclusion_prob = incl
        self.n_samples = _positive_int(n_samples, "n_samples")
        self.burn_in = _positive_int(burn_in, "burn_in")
        if self.burn_in >= self.n_samples:
            raise ValueError("burn_in must be below n_samples")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.tol = _positive_float(tol, "tol")
        self.seed = _seed(seed)
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.cov_: np.ndarray | None = None
        self.alpha_: float | np.ndarray | None = None
        self.sigma2_: float | None = None
        self.inclusion_probs_: np.ndarray | None = None
        self.local_scales_: np.ndarray | None = None
        self.global_scale_: float | None = None
        self.coef_samples_: np.ndarray | None = None
        self.n_iter_: int = 0

    # -- shared Gaussian posterior ---------------------------------------- #
    @staticmethod
    def _posterior(Xc, yc, prec, sigma2):
        A = (Xc.T @ Xc) / sigma2 + np.diag(np.asarray(prec, dtype=float))
        cov = np.linalg.inv(A)
        mean = cov @ (Xc.T @ yc) / sigma2
        return mean, 0.5 * (cov + cov.T)

    def _fit_bayesian_ridge(self, Xc, yc):
        n, d = Xc.shape
        alpha = self.alpha
        sigma2 = self.sigma**2
        mean = cov = None
        it = 0
        while it < self.max_iter:
            it += 1
            mean, cov = self._posterior(Xc, yc, np.full(d, alpha), sigma2)
            gamma = float(np.sum(1.0 - alpha * np.diag(cov)))
            gamma = float(np.clip(gamma, 0.0, n))
            denom = float(mean @ mean)
            alpha_new = gamma / denom if denom > 0 else 1e12
            resid = yc - Xc @ mean
            dof = max(n - gamma, 1e-6)
            sigma2_new = float((resid @ resid) / dof)
            alpha_new = float(np.clip(alpha_new, 1e-10, 1e12))
            sigma2_new = float(np.clip(sigma2_new, 1e-12, 1e12))
            done = (
                abs(np.log(alpha_new / alpha)) < self.tol
                and abs(np.log(sigma2_new / sigma2)) < self.tol
            )
            alpha, sigma2 = alpha_new, sigma2_new
            if done:
                break
        assert mean is not None and cov is not None
        mean, cov = self._posterior(Xc, yc, np.full(d, alpha), sigma2)
        return mean, cov, alpha, sigma2, it

    def _fit_ards(self, Xc, yc):
        n, d = Xc.shape
        alpha_vec = np.full(d, self.alpha)
        sigma2 = self.sigma**2
        mean = cov = None
        it = 0
        while it < self.max_iter:
            it += 1
            mean, cov = self._posterior(Xc, yc, alpha_vec, sigma2)
            gamma = np.clip(1.0 - alpha_vec * np.diag(cov), 0.0, 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                new = np.where(
                    mean**2 > 0, gamma / np.maximum(mean**2, 1e-300), 1e12
                )
            new = np.clip(new, 1e-10, 1e12)
            resid = yc - Xc @ mean
            dof = max(n - float(gamma.sum()), 1e-6)
            sigma2_new = float(np.clip((resid @ resid) / dof, 1e-12, 1e12))
            done = np.max(np.abs(np.log(new / alpha_vec))) < self.tol
            alpha_vec = new
            sigma2 = sigma2_new
            if done:
                break
        assert mean is not None
        mean, cov = self._posterior(Xc, yc, alpha_vec, sigma2)
        return mean, cov, alpha_vec, sigma2, it

    def _fit_empirical_bayes(self, Xc, yc):
        n, d = Xc.shape
        evals, evecs = np.linalg.eigh(Xc.T @ Xc)
        evals = np.maximum(evals, 0.0)
        z = evecs.T @ (Xc.T @ yc)
        yy = float(yc @ yc)
        pos = evals > 1e-12

        def log_evidence(log_alpha, log_sigma2):
            alpha = math_exp(log_alpha)
            sigma2 = math_exp(log_sigma2)
            logdet = n * log_sigma2 + float(
                np.sum(np.log1p(evals / (alpha * sigma2)))
            )
            proj = float(np.sum(z[pos] ** 2 / evals[pos]))
            quad = (yy - proj) / sigma2 + float(
                np.sum((z[pos] ** 2 / evals[pos])
                       / (sigma2 + evals[pos] / alpha))
            )
            return -0.5 * (n * np.log(2 * np.pi) + logdet + quad)

        var_y = max(float(np.var(yc)), 1e-8)
        lo = np.array([np.log(1e-4), np.log(var_y * 1e-4)])
        hi = np.array([np.log(1e6), np.log(var_y * 1e2)])
        best = 0.5 * (lo + hi)
        best_val = -np.inf
        for _round in range(7):
            grid0 = np.linspace(lo[0], hi[0], 21)
            grid1 = np.linspace(lo[1], hi[1], 21)
            for a in grid0:
                for b in grid1:
                    val = log_evidence(a, b)
                    if val > best_val:
                        best_val, best = val, np.array([a, b])
            span = (hi - lo) / 20.0
            lo = np.maximum(best - span, np.array([-30.0, -30.0]))
            hi = np.minimum(best + span, np.array([30.0, 30.0]))
        alpha = float(math_exp(best[0]))
        sigma2 = float(math_exp(best[1]))
        mean, cov = self._posterior(Xc, yc, np.full(d, alpha), sigma2)
        return mean, cov, alpha, sigma2, 7 * 21 * 21

    def _fit_spike_slab(self, Xc, yc):
        n, d = Xc.shape
        if d > 16:
            raise ValueError(
                "exact spike-slab enumeration needs d <= 16; "
                "use a Gibbs sampler for wider designs"
            )
        sigma2 = self.sigma**2
        tau2 = self.slab_var
        pi = self.inclusion_prob
        log_posts = np.full(1 << d, -np.inf)
        means = np.zeros((1 << d, d))
        covs = np.zeros((1 << d, d, d))
        for mask in range(1 << d):
            idx = [j for j in range(d) if mask >> j & 1]
            k = len(idx)
            log_prior = k * np.log(pi) + (d - k) * np.log1p(-pi)
            if k == 0:
                log_marg = -0.5 * (
                    n * np.log(2 * np.pi * sigma2)
                    + float(yc @ yc) / sigma2
                )
            else:
                Xm = Xc[:, idx]
                A = (Xm.T @ Xm) / sigma2 + np.eye(k) / tau2
                cov_m = np.linalg.inv(A)
                mean_m = cov_m @ (Xm.T @ yc) / sigma2
                sign, logdet = np.linalg.slogdet(
                    np.eye(k) + (tau2 / sigma2) * (Xm.T @ Xm)
                )
                if sign <= 0:
                    continue
                resid = yc - Xm @ mean_m
                quad = float(resid @ resid) / sigma2 \
                    + float(mean_m @ mean_m) / tau2
                log_marg = -0.5 * (
                    n * np.log(2 * np.pi * sigma2) + logdet + quad
                )
                full_mean = np.zeros(d)
                full_mean[idx] = mean_m
                full_cov = np.zeros((d, d))
                full_cov[np.ix_(idx, idx)] = cov_m
                means[mask], covs[mask] = full_mean, full_cov
            log_posts[mask] = log_prior + log_marg
        top = float(np.max(log_posts))
        weights = np.exp(log_posts - top)
        weights = weights / weights.sum()
        self.model_probs_ = weights
        mean = weights @ means
        second = np.tensordot(weights, covs + means[:, :, None]
                              * means[:, None, :], axes=1)
        cov = second - np.outer(mean, mean)
        pip = np.zeros(d)
        for mask in range(1 << d):
            if weights[mask] > 0:
                for j in range(d):
                    if mask >> j & 1:
                        pip[j] += weights[mask]
        self.inclusion_probs_ = pip
        return mean, 0.5 * (cov + cov.T), None, sigma2, 1 << d

    def _fit_horseshoe(self, Xc, yc):
        rng = np.random.default_rng(self.seed)
        n, d = Xc.shape
        sigma2 = self.sigma**2
        XtX = Xc.T @ Xc
        Xty = Xc.T @ yc
        beta_ridge = np.linalg.solve(XtX + sigma2 * np.eye(d), Xty)
        w = beta_ridge.copy()
        lam2 = np.ones(d)
        nu = np.ones(d)
        tau2 = 1.0
        xi = 1.0
        draws = []
        lam_draws = []
        tau_draws = []
        kept = 0
        for sweep in range(self.n_samples):
            prec = 1.0 / np.maximum(tau2 * lam2, 1e-300)
            A = XtX / sigma2 + np.diag(prec)
            cov = np.linalg.inv(A)
            mean = cov @ Xty / sigma2
            L = np.linalg.cholesky(0.5 * (cov + cov.T)
                                    + 1e-12 * np.eye(d))
            w = mean + L @ rng.normal(size=d)
            scale_lam = 1.0 / nu + w**2 / (2.0 * tau2)
            lam2 = scale_lam / rng.gamma(1.0, size=d)
            lam2 = np.clip(lam2, 1e-12, 1e12)
            nu = (1.0 + 1.0 / lam2) / rng.gamma(1.0, size=d)
            nu = np.clip(nu, 1e-12, 1e12)
            scale_tau = 1.0 / xi + float(np.sum(w**2 / (2.0 * lam2)))
            tau2 = float(np.clip(
                scale_tau / rng.gamma(0.5 * (d + 1)), 1e-12, 1e12
            ))
            xi = float(np.clip((1.0 + 1.0 / tau2) / rng.gamma(1.0),
                               1e-12, 1e12))
            if sweep >= self.burn_in:
                draws.append(w.copy())
                lam_draws.append(np.sqrt(lam2))
                tau_draws.append(math.sqrt(tau2))
                kept += 1
        samples = np.array(draws)
        mean = samples.mean(axis=0)
        cov = np.cov(samples.T) if kept > 1 else np.zeros((d, d))
        self.coef_samples_ = samples
        self.local_scales_ = np.array(lam_draws).mean(axis=0)
        self.global_scale_ = float(np.mean(tau_draws))
        return mean, cov, None, sigma2, self.n_samples

    def fit(self, X, y) -> BayesianLinear:
        """Fit; X is (n, d), y is (n,). Stores coef_ (d,), intercept_."""
        X, y = _check_xy(X, y)
        n, d = X.shape
        self.x_mean_ = X.mean(axis=0)
        self.y_mean_ = float(y.mean())
        Xc = X - self.x_mean_
        yc = y - self.y_mean_
        if self.variant in ("conjugate", "predictive"):
            prec = np.full(d, self.alpha)
            mean, cov = self._posterior(Xc, yc, prec, self.sigma**2)
            self.alpha_ = float(self.alpha)
            self.sigma2_ = float(self.sigma**2)
            self.n_iter_ = 1
        elif self.variant == "bayesian_ridge":
            mean, cov, a, s2, it = self._fit_bayesian_ridge(Xc, yc)
            self.alpha_, self.sigma2_, self.n_iter_ = float(a), float(s2), it
        elif self.variant == "ards":
            mean, cov, a, s2, it = self._fit_ards(Xc, yc)
            self.alpha_, self.sigma2_, self.n_iter_ = a, float(s2), it
        elif self.variant == "empirical_bayes":
            mean, cov, a, s2, it = self._fit_empirical_bayes(Xc, yc)
            self.alpha_, self.sigma2_, self.n_iter_ = float(a), float(s2), it
        elif self.variant == "spike_slab":
            mean, cov, _a, s2, it = self._fit_spike_slab(Xc, yc)
            self.alpha_ = None
            self.sigma2_ = float(s2)
            self.n_iter_ = int(it)
        else:  # horseshoe
            mean, cov, _a, s2, it = self._fit_horseshoe(Xc, yc)
            self.alpha_ = None
            self.sigma2_ = float(s2)
            self.n_iter_ = int(it)
        self.coef_ = np.asarray(mean, dtype=float)
        self.cov_ = np.asarray(cov, dtype=float)
        self.intercept_ = float(self.y_mean_ - self.x_mean_ @ self.coef_)
        return self

    def predictive_distribution(self, X):
        """Posterior predictive (mean, sd), each shape (n,).

        The sd combines posterior uncertainty in the mean with the
        observation noise sigma; for `horseshoe` it is the sample sd
        of the Gibbs predictions, for `spike_slab` the Gaussian
        approximation from the mixture covariance.
        """
        if self.coef_ is None or self.cov_ is None or self.sigma2_ is None:
            raise RuntimeError("call fit before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[0]:
            raise ValueError("X must have shape (n, d) with d fitted columns")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        mean = X @ self.coef_ + float(self.intercept_)
        Xc = X - self.x_mean_
        if self.coef_samples_ is not None:
            preds = self.y_mean_ + Xc @ self.coef_samples_.T
            var_mean = np.var(preds, axis=1)
        else:
            var_mean = np.sum((Xc @ self.cov_) * Xc, axis=1)
        sd = np.sqrt(np.maximum(var_mean, 0.0) + self.sigma2_)
        return mean, sd

    def predict(self, X, return_std: bool = False):
        """Predict the posterior mean; optionally also the predictive sd.

        With return_std=True, returns (mean, sd) as in
        predictive_distribution.
        """
        if not isinstance(return_std, bool):
            raise ValueError("return_std must be a boolean")
        mean, sd = self.predictive_distribution(X)
        return (mean, sd) if return_std else mean


def math_exp(value: float) -> float:
    return float(np.exp(np.clip(value, -700, 700)))


def main() -> None:
    rng = np.random.default_rng(2)
    n, d = 200, 6
    X = rng.normal(size=(n, d))
    beta_true = np.array([3.0, -2.0, 0.0, 0.0, 1.0, 0.0])
    intercept_true = 2.0
    sigma_true = 0.5
    y = intercept_true + X @ beta_true + rng.normal(0, sigma_true, size=n)
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()

    # Conjugate posterior mean is exactly the ridge solution.
    alpha_c, sigma_c = 4.0, 0.5
    lam = sigma_c**2 * alpha_c
    conj = BayesianLinear(
        "conjugate", alpha=alpha_c, sigma=sigma_c
    ).fit(X, y)
    ridge_coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    diff = float(np.abs(conj.coef_ - ridge_coef).max())
    print(f"conjugate posterior mean vs ridge (lam={lam}): max diff {diff:.2e}")
    assert diff < 1e-9, diff

    # Evidence-based variants recover coefs and hyper-parameters.
    for variant in ("bayesian_ridge", "empirical_bayes"):
        model = BayesianLinear(variant, alpha=1.0, sigma=1.0).fit(X, y)
        err = float(np.abs(model.coef_ - beta_true).max())
        print(
            f"{variant:16s} max coef err {err:.3f}, alpha "
            f"{float(np.asarray(model.alpha_)):.3f}, sigma "
            f"{np.sqrt(model.sigma2_):.3f} (truth 0.5)"
        )
        assert err < 0.25, (variant, err)
        assert abs(np.sqrt(model.sigma2_) - sigma_true) < 0.12, variant

    # ARD: irrelevant slopes get much larger precisions.
    ard = BayesianLinear("ards", alpha=1.0, sigma=1.0).fit(X, y)
    a = np.asarray(ard.alpha_, dtype=float)
    zero_idx = [2, 3, 5]
    nz_idx = [0, 1, 4]
    print(
        f"ards alpha zero coefs {np.round(a[zero_idx], 2)} vs "
        f"nonzero {np.round(a[nz_idx], 3)}; "
        f"max coef err {np.abs(ard.coef_ - beta_true).max():.3f}"
    )
    assert np.min(a[zero_idx]) > 5.0 * np.max(a[nz_idx]), a
    assert float(np.abs(ard.coef_ - beta_true).max()) < 0.25

    # Predictive intervals cover fresh data at the nominal rate.
    rng_t = np.random.default_rng(1)
    Xt = rng_t.normal(size=(2000, d))
    yt = intercept_true + Xt @ beta_true \
        + rng_t.normal(0, sigma_true, size=2000)
    pred_model = BayesianLinear(
        "predictive", alpha=alpha_c, sigma=sigma_c
    ).fit(X, y)
    mean_p, sd_p = pred_model.predictive_distribution(Xt)
    cover90 = float(np.mean(np.abs(yt - mean_p) <= 1.645 * sd_p))
    print(
        f"predictive 90% interval coverage {cover90:.3f} on 2000 "
        f"fresh points; mean sd {sd_p.mean():.3f} (sigma 0.5)"
    )
    assert 0.86 <= cover90 <= 0.94, cover90
    assert float(sd_p.mean()) > sigma_true

    # Spike-slab: inclusion probabilities separate signal from noise.
    spike = BayesianLinear(
        "spike_slab", sigma=sigma_true, slab_var=9.0, inclusion_prob=0.5
    ).fit(X, y)
    pip = spike.inclusion_probs_
    err_s = float(np.abs(spike.coef_ - beta_true).max())
    print(
        f"spike_slab PIPs {np.round(pip, 3)}; "
        f"max coef err {err_s:.3f}"
    )
    assert np.all(pip[nz_idx] > 0.7), pip
    assert np.all(pip[zero_idx] < 0.5), pip
    assert err_s < 0.3, err_s

    # Horseshoe: large signals kept, noise slopes shrunk hard.
    horse = BayesianLinear(
        "horseshoe", sigma=sigma_true, n_samples=2500, burn_in=500,
        seed=0,
    ).fit(X, y)
    err_h = float(np.abs(horse.coef_ - beta_true).max())
    print(
        f"horseshoe coefs {np.round(horse.coef_, 3)}; "
        f"max err {err_h:.3f}; global scale {horse.global_scale_:.3f}"
    )
    assert abs(horse.coef_[0] - 3.0) < 0.6, horse.coef_
    assert abs(horse.coef_[1] + 2.0) < 0.6, horse.coef_
    assert float(np.abs(horse.coef_[zero_idx]).max()) < 0.3, horse.coef_

    refused = 0
    bad_calls = [
        lambda: BayesianLinear(variant="lasso"),
        lambda: BayesianLinear(alpha=0.0),
        lambda: BayesianLinear(sigma=-1.0),
        lambda: BayesianLinear(slab_var=0.0),
        lambda: BayesianLinear(inclusion_prob=0.0),
        lambda: BayesianLinear(inclusion_prob=1.0),
        lambda: BayesianLinear(n_samples=100, burn_in=100),
        lambda: BayesianLinear(max_iter=0),
        lambda: BayesianLinear(seed=-1),
        lambda: BayesianLinear().fit(X, y[:-1]),
        lambda: BayesianLinear().predict(X),
        lambda: conj.predict(np.ones((3, 4))),
        lambda: BayesianLinear("spike_slab").fit(
            rng.normal(size=(30, 17)), rng.normal(size=30)
        ),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("bayesian_linear demo passed")


if __name__ == "__main__":
    main()
