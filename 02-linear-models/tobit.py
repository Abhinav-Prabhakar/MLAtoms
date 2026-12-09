"""Tobit regression — censored-normal maximum likelihood, two limits, IV.

Chapter:   02-linear-models
Companion: tobit.md
Tier 3 · 3 variants: tobit, two_limit, iv_tobit
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = ("tobit", "two_limit", "iv_tobit")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _finite_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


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
    if X.shape[0] < 10:
        raise ValueError("need at least 10 samples")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite")
    return X, y


def normal_log_cdf(z) -> np.ndarray:
    """log Phi(z) for an array z, stable in the far left tail."""
    arr = np.asarray(z, dtype=float)
    flat = arr.ravel()
    out = np.empty_like(flat)
    root2 = math.sqrt(2.0)
    for i, zi in enumerate(flat):
        if zi < -10.0:
            inv = 1.0 / zi
            inv2 = inv * inv
            series = 1.0 - inv2 + 3.0 * inv2**2 - 15.0 * inv2**3
            out[i] = (
                -0.5 * zi**2
                - 0.5 * math.log(2.0 * math.pi)
                - math.log(-zi)
                + math.log(max(series, 1e-300))
            )
        else:
            out[i] = math.log(max(0.5 * math.erfc(-zi / root2), 1e-300))
    return out.reshape(arr.shape)


def _logpdf(z: np.ndarray) -> np.ndarray:
    return -0.5 * z**2 - 0.5 * math.log(2.0 * math.pi)


def tobit_loglik(X, y, beta_aug, sigma, upper=None, lower=None) -> float:
    """Full censored-normal log-likelihood at the given parameters.

    X is (n, d) without intercept; beta_aug is (d + 1,) including the
    intercept first. Observations at `upper` count as right-censored
    and observations at `lower` as left-censored.
    """
    X, y = _check_xy(X, y)
    beta = np.asarray(beta_aug, dtype=float).ravel()
    if beta.shape != (X.shape[1] + 1,):
        raise ValueError("beta_aug must have length d + 1")
    sigma = _finite_float(sigma, "sigma")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    Xa = np.column_stack([np.ones(len(y)), X])
    mu = Xa @ beta
    ll = 0.0
    right = np.zeros(len(y), dtype=bool)
    left = np.zeros(len(y), dtype=bool)
    if upper is not None:
        right = np.isclose(y, float(upper))
    if lower is not None:
        left = np.isclose(y, float(lower))
    unc = ~(right | left)
    z = (y[unc] - mu[unc]) / sigma
    ll += float(np.sum(_logpdf(z) - math.log(sigma)))
    if np.any(right):
        ll += float(np.sum(normal_log_cdf((mu[right] - upper) / sigma)))
    if np.any(left):
        ll += float(np.sum(normal_log_cdf((lower - mu[left]) / sigma)))
    return ll


class TobitRegression:
    """Censored regression by maximum likelihood (own BFGS optimiser).

    The latent model is y* = b + X beta + eps, eps ~ N(0, sigma^2).
    The `tobit` variant right-censors at `upper`; `two_limit` also
    left-censors at `lower` and needs both limits supplied. For the
    one-sided variants a missing `upper` is inferred as the maximum
    observed y, sensible only when a mass of observations sits there.
    `iv_tobit` is the
    control-function IV version: the endogenous column (index
    `endogenous_index`) is regressed on the remaining columns of X
    plus `instruments` in fit, and the stage-1 residual enters the
    Tobit as an extra regressor whose coefficient absorbs the
    endogeneity. Its sigma_ is the conditional (stage-2) scale.

    Parameters
    ----------
    variant : one of VARIANTS
    upper, lower : float or None
        Censoring limits in units of y.
    endogenous_index : int, default -1
        Column of X treated as endogenous by `iv_tobit`; negative
        indices count from the right.
    max_iter : int, default 300
        BFGS iterations.
    tol : float, default 1e-7
        Gradient infinity-norm stopping tolerance for the negative
        log-likelihood (per observation scaling handled internally).
    """

    def __init__(
        self,
        variant: str = "tobit",
        *,
        upper: float | None = None,
        lower: float | None = None,
        endogenous_index: int = -1,
        max_iter: int = 300,
        tol: float = 1e-7,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.upper = None if upper is None else _finite_float(upper, "upper")
        self.lower = None if lower is None else _finite_float(lower, "lower")
        if variant in ("tobit", "iv_tobit") and self.lower is not None:
            raise ValueError(
                "lower censoring needs the two_limit variant"
            )
        if (
            self.upper is not None
            and self.lower is not None
            and not self.lower < self.upper
        ):
            raise ValueError("lower must be below upper")
        if not isinstance(endogenous_index, (int, np.integer)) or \
                isinstance(endogenous_index, bool):
            raise ValueError("endogenous_index must be an integer")
        self.endogenous_index = int(endogenous_index)
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.tol = _finite_float(tol, "tol")
        if self.tol <= 0:
            raise ValueError("tol must be positive")
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.sigma_: float | None = None
        self.cf_coef_: float | None = None
        self.loglik_: float | None = None
        self.upper_: float | None = None
        self.lower_: float | None = None
        self.n_censored_: int = 0
        self.n_iter_: int = 0

    # -- likelihood, gradient, BFGS --------------------------------------- #
    @staticmethod
    def _negll_grad(theta, Xa, y, left, right, upper, lower):
        beta = theta[:-1]
        logsig = float(theta[-1])
        sigma = math.exp(logsig)
        mu = Xa @ beta
        unc = ~(left | right)
        g_mu = np.zeros_like(mu)
        g_s = np.zeros_like(mu)
        ll_parts = 0.0
        if np.any(unc):
            r = (y[unc] - mu[unc]) / sigma
            ll_parts += float(np.sum(_logpdf(r) - logsig))
            g_mu[unc] = r / sigma
            g_s[unc] = r**2 - 1.0
        if np.any(right):
            a = (upper - mu[right]) / sigma
            log_surv = normal_log_cdf(-a)
            ll_parts += float(np.sum(log_surv))
            mills = np.exp(np.clip(_logpdf(a) - log_surv, -50, 50))
            g_mu[right] = mills / sigma
            g_s[right] = a * mills
        if np.any(left):
            a = (lower - mu[left]) / sigma
            log_cdf = normal_log_cdf(a)
            ll_parts += float(np.sum(log_cdf))
            mills = np.exp(np.clip(_logpdf(a) - log_cdf, -50, 50))
            g_mu[left] = -mills / sigma
            g_s[left] = -a * mills
        grad_ll = np.concatenate([Xa.T @ g_mu, [float(np.sum(g_s))]])
        return -ll_parts, -grad_ll

    def _optimise(self, Xa, y, left, right, upper, lower):
        beta0, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        resid = y - Xa @ beta0
        scale0 = float(np.std(resid[~(left | right)])) \
            if np.any(~(left | right)) else float(np.std(resid))
        theta = np.concatenate([beta0, [math.log(max(scale0, 1e-3))]])
        f, g = self._negll_grad(theta, Xa, y, left, right, upper, lower)
        n = len(y)
        H = np.eye(len(theta))
        it = 0
        while it < self.max_iter:
            it += 1
            if np.linalg.norm(g, ord=np.inf) / n < self.tol:
                break
            direction = -H @ g
            if float(direction @ g) >= 0:
                H = np.eye(len(theta))
                direction = -g
            slope = float(direction @ g)
            step = 1.0
            accepted = False
            for _ in range(60):
                cand = theta + step * direction
                if not np.all(np.isfinite(cand)) or cand[-1] > 20:
                    step *= 0.5
                    continue
                f_new, g_new = self._negll_grad(
                    cand, Xa, y, left, right, upper, lower
                )
                if np.isfinite(f_new) and f_new <= f + 1e-4 * step * slope:
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            s_vec = step * direction
            y_vec = g_new - g
            ys = float(y_vec @ s_vec)
            if ys > 1e-12:
                rho = 1.0 / ys
                eye = np.eye(len(theta))
                H = (eye - rho * np.outer(s_vec, y_vec)) @ H @ \
                    (eye - rho * np.outer(y_vec, s_vec)) \
                    + rho * np.outer(s_vec, s_vec)
            theta, f, g = cand, f_new, g_new
            if np.linalg.norm(s_vec, ord=np.inf) < 1e-12:
                break
        return theta, -f, it

    def fit(self, X, y, instruments=None) -> TobitRegression:
        """Fit; X is (n, d), y is (n,).

        `instruments` is (n, q) and required only for `iv_tobit`.
        Stores coef_ (d,), intercept_, sigma_, loglik_ (stage-2
        log-likelihood for iv_tobit), resolved limits and cf_coef_
        for iv_tobit (None otherwise).
        """
        X, y = _check_xy(X, y)
        n, d = X.shape
        if self.variant == "iv_tobit" and instruments is None:
            raise ValueError("iv_tobit needs instruments in fit")
        if self.variant != "iv_tobit" and instruments is not None:
            raise ValueError("instruments are only for iv_tobit")
        upper = self.upper
        lower = self.lower
        if self.variant in ("tobit", "iv_tobit") and upper is None:
            upper = float(np.max(y))
        if self.variant == "two_limit" and (upper is None or lower is None):
            raise ValueError("two_limit needs both upper and lower limits")
        if lower is not None and upper is not None and not lower < upper:
            raise ValueError("lower must be below upper")
        right = np.isclose(y, upper) if upper is not None \
            else np.zeros(n, dtype=bool)
        left = np.isclose(y, lower) if lower is not None \
            else np.zeros(n, dtype=bool)
        if self.variant in ("tobit", "iv_tobit") and not np.any(right):
            raise ValueError(
                "no observations at the upper censoring limit"
            )
        if self.variant == "two_limit" and not (
            np.any(left) and np.any(right)
        ):
            raise ValueError(
                "two_limit needs mass at both limits; use tobit for one"
            )
        if np.all(left | right):
            raise ValueError("all observations are censored")
        self.upper_, self.lower_ = upper, lower
        self.n_censored_ = int(np.sum(left | right))
        Xa = np.column_stack([np.ones(n), X])
        self.cf_coef_ = None
        if self.variant == "iv_tobit":
            Z = np.asarray(instruments, dtype=float)
            if Z.ndim == 1:
                Z = Z.reshape(-1, 1)
            if Z.ndim != 2 or Z.shape[0] != n or Z.shape[1] < 1:
                raise ValueError("instruments must have shape (n, q)")
            if not np.all(np.isfinite(Z)):
                raise ValueError("instruments must be finite")
            idx = self.endogenous_index
            if idx < 0:
                idx += d
            if idx < 0 or idx >= d:
                raise ValueError("endogenous_index out of range")
            keep = [j for j in range(d) if j != idx]
            Z1 = np.column_stack(
                [np.ones(n), X[:, keep], Z]
            ) if keep else np.column_stack([np.ones(n), Z])
            gamma, *_ = np.linalg.lstsq(Z1, X[:, idx], rcond=None)
            v = X[:, idx] - Z1 @ gamma
            ss_tot = float(np.sum((X[:, idx] - X[:, idx].mean()) ** 2))
            r2 = 1.0 - float(v @ v) / ss_tot if ss_tot > 0 else 0.0
            if r2 < 1e-6:
                raise RuntimeError(
                    "instruments do not predict the endogenous column"
                )
            self.stage1_r2_ = float(r2)
            Xa = np.column_stack([Xa, v])
        theta, ll, it = self._optimise(
            Xa, y, left, right, upper, lower
        )
        beta = theta[:-1]
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:d + 1].copy()
        if self.variant == "iv_tobit":
            self.cf_coef_ = float(beta[-1])
        self.sigma_ = float(math.exp(theta[-1]))
        self.loglik_ = float(ll)
        self.n_iter_ = int(it)
        return self

    def predict(self, X) -> np.ndarray:
        """Latent mean prediction; X is (n, d), returns (n,)."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("call fit before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[0]:
            raise ValueError("X must have shape (n, d) with d fitted columns")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        return X @ self.coef_ + self.intercept_


def main() -> None:
    # Stable log Phi at hand values.
    assert abs(float(normal_log_cdf(np.array([0.0]))[0])
               + math.log(2.0)) < 1e-12
    assert float(normal_log_cdf(np.array([-20.0]))[0]) < -200.0
    print("normal_log_cdf: log Phi(0) = -log 2, far tail finite")

    rng = np.random.default_rng(0)
    n, d = 800, 2
    X = rng.normal(size=(n, d))
    beta_true = np.array([1.5, -1.0])
    intercept_true = 0.5
    sigma_true = 0.8

    # One limit (right censoring at 2.0).
    latent = intercept_true + X @ beta_true \
        + rng.normal(0, sigma_true, size=n)
    y = np.minimum(latent, 2.0)
    frac = float(np.mean(y == 2.0))
    model = TobitRegression("tobit", upper=2.0).fit(X, y)
    err = max(float(np.abs(model.coef_ - beta_true).max()),
              abs(model.intercept_ - intercept_true))
    ols, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(n), X]), y, rcond=None
    )
    ols_err = max(float(np.abs(ols[1:] - beta_true).max()),
                  abs(ols[0] - intercept_true))
    ll_true = tobit_loglik(
        X, y,
        np.concatenate([[intercept_true], beta_true]),
        sigma_true, upper=2.0,
    )
    print(
        f"tobit: {frac:.1%} right-censored, max coef error {err:.3f} "
        f"(OLS {ols_err:.3f}), sigma {model.sigma_:.3f} (truth 0.8)"
    )
    assert err < 0.15 and err < ols_err, (err, ols_err)
    assert abs(model.sigma_ - sigma_true) < 0.12, model.sigma_
    assert model.loglik_ >= ll_true - 1e-6, (model.loglik_, ll_true)

    # Two limits.
    y2 = np.clip(latent, -1.0, 2.0)
    model2 = TobitRegression(
        "two_limit", upper=2.0, lower=-1.0
    ).fit(X, y2)
    err2 = max(float(np.abs(model2.coef_ - beta_true).max()),
               abs(model2.intercept_ - intercept_true))
    frac2 = float(np.mean((y2 == -1.0) | (y2 == 2.0)))
    print(
        f"two_limit: {frac2:.1%} censored in total, "
        f"max coef error {err2:.3f}, sigma {model2.sigma_:.3f}"
    )
    assert err2 < 0.15, err2
    assert abs(model2.sigma_ - sigma_true) < 0.12, model2.sigma_

    # IV Tobit by control function: endogenous x2 correlated with error.
    rng_iv = np.random.default_rng(4)
    niv = 1000
    x1 = rng_iv.normal(size=niv)
    z = rng_iv.normal(size=niv)
    v = rng_iv.normal(size=niv)
    x2 = 0.7 * z + 0.4 * x1 + v
    rho_iv = 0.7
    eta = rng_iv.normal(size=niv)
    eps_iv = sigma_true * (rho_iv * v + math.sqrt(1 - rho_iv**2) * eta)
    Xiv = np.column_stack([x1, x2])
    latent_iv = 0.5 + 1.0 * x1 + 1.5 * x2 + eps_iv
    yiv = np.minimum(latent_iv, 2.5)
    plain = TobitRegression("tobit", upper=2.5).fit(Xiv, yiv)
    iv = TobitRegression(
        "iv_tobit", upper=2.5, endogenous_index=1
    ).fit(Xiv, yiv, instruments=z.reshape(-1, 1))
    iv_true = np.array([1.0, 1.5])
    err_iv = float(np.abs(iv.coef_ - iv_true).max())
    err_plain = float(np.abs(plain.coef_ - iv_true).max())
    print(
        f"iv_tobit coefs {np.round(iv.coef_, 3)} (truth [1, 1.5]), "
        f"max err {err_iv:.3f} vs plain tobit {err_plain:.3f}; "
        f"stage-1 R2 {iv.stage1_r2_:.3f}, cf coef {iv.cf_coef_:.3f} "
        f"(expect near {rho_iv * sigma_true:.2f})"
    )
    assert err_iv < 0.25, err_iv
    assert err_iv < err_plain, (err_iv, err_plain)
    assert 0.2 < iv.cf_coef_ < 0.9, iv.cf_coef_

    refused = 0
    bad_calls = [
        lambda: TobitRegression(variant="heckit"),
        lambda: TobitRegression("tobit", lower=-1.0),
        lambda: TobitRegression("two_limit", upper=1.0, lower=2.0),
        lambda: TobitRegression(max_iter=0),
        lambda: TobitRegression(tol=0.0),
        lambda: TobitRegression(upper=100.0).fit(X, y),
        lambda: TobitRegression("iv_tobit", upper=2.5).fit(Xiv, yiv),
        lambda: TobitRegression("tobit", upper=2.0).fit(
            X, y, instruments=np.ones((n, 1))
        ),
        lambda: TobitRegression(
            "iv_tobit", upper=2.5, endogenous_index=9
        ).fit(Xiv, yiv, instruments=z.reshape(-1, 1)),
        lambda: TobitRegression("two_limit", upper=2.0).fit(X, y),
        lambda: TobitRegression("tobit", upper=2.0).fit(
            X, np.full(n, 2.0)
        ),
        lambda: TobitRegression().fit(X, y[:-1]),
        lambda: TobitRegression().predict(X),
        lambda: model.predict(np.ones((3, 4))),
        lambda: tobit_loglik(X, y, np.ones(2), sigma_true, upper=2.0),
        lambda: tobit_loglik(X, y, np.ones(3), -1.0, upper=2.0),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("tobit demo passed")


if __name__ == "__main__":
    main()
