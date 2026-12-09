"""Generalised least squares — weighted, feasible and sandwich fits.

Chapter:   02-linear-models
Companion: gls.md
Tier 2 · 5 variants: wls, fgls, gls_cholesky, ar1_correlation,
robust_sandwich
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "wls",
    "fgls",
    "gls_cholesky",
    "ar1_correlation",
    "robust_sandwich",
)


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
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
    if X.shape[0] <= X.shape[1] + 1:
        raise ValueError("need n > d + 1 samples")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite")
    return X, y


def _augment(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(X.shape[0]), X])


def _solve_weighted(Xa, y, w):
    XtW = Xa.T * w
    A = XtW @ Xa
    beta = np.linalg.solve(A, XtW @ y)
    resid = y - Xa @ beta
    dof = max(len(y) - Xa.shape[1], 1)
    sigma2 = float(np.sum(w * resid**2) / dof)
    cov = sigma2 * np.linalg.inv(A)
    return beta, cov, sigma2


def sandwich_covariance(Xa, y, beta, hc: str = "HC3") -> np.ndarray:
    """HC sandwich covariance for the augmented design Xa.

    Xa is (n, p) including any intercept column; beta is (p,). The
    result is (p, p). HC3 divides squared residuals by (1 - h_ii)^2,
    where h_ii is the leverage from the QR factorisation of Xa.
    """
    if hc not in ("HC0", "HC1", "HC2", "HC3"):
        raise ValueError("hc must be one of HC0, HC1, HC2, HC3")
    Xa = np.asarray(Xa, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta = np.asarray(beta, dtype=float).ravel()
    n, p = Xa.shape
    if n <= p:
        raise ValueError("sandwich covariance needs n > p")
    resid = y - Xa @ beta
    Q, _ = np.linalg.qr(Xa)
    h = np.sum(Q**2, axis=1)
    if np.any(h >= 1.0):
        raise RuntimeError("leverage 1 leaves no residual to rescale")
    if hc == "HC0":
        adj = np.ones(n)
    elif hc == "HC1":
        adj = np.full(n, n / (n - p))
    elif hc == "HC2":
        adj = 1.0 / (1.0 - h)
    else:
        adj = 1.0 / (1.0 - h) ** 2
    bread = np.linalg.inv(Xa.T @ Xa)
    meat = (Xa.T * (adj * resid**2)) @ Xa
    cov = bread @ meat @ bread
    return 0.5 * (cov + cov.T)


class GLS:
    """Generalised least squares with structured error covariance.

    Parameters
    ----------
    variant : one of VARIANTS
        `wls` needs `weights` in fit. `gls_cholesky` needs a full
        `covariance` matrix in fit and whitens by its Cholesky factor.
        `fgls` estimates a log-variance model from squared residuals
        and refits by WLS. `ar1_correlation` assumes row order is time
        order and Cov(i, j) proportional to rho^|i-j|, estimating rho
        from lag-1 residual autocorrelation unless `rho` is given.
        `robust_sandwich` keeps the OLS point estimate and reports
        HC3 sandwich standard errors.
    rho : float or None, default None
        Fixed AR(1) correlation in (-1, 1) for `ar1_correlation`.
    max_iter : int, default 3
        Feasible refits for `fgls` and `ar1_correlation`.
    """

    def __init__(
        self,
        variant: str = "wls",
        *,
        rho: float | None = None,
        max_iter: int = 3,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        if rho is None:
            self.rho = None
        else:
            if isinstance(rho, bool):
                raise ValueError("rho must be a number in (-1, 1)")
            value = float(rho)
            if not np.isfinite(value) or not -1.0 < value < 1.0:
                raise ValueError("rho must lie in (-1, 1)")
            self.rho = value
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.cov_: np.ndarray | None = None
        self.se_: np.ndarray | None = None
        self.sigma2_: float | None = None
        self.weights_: np.ndarray | None = None
        self.rho_: float | None = None
        self.variance_gamma_: np.ndarray | None = None

    def _store(self, beta, cov, sigma2, weights=None) -> None:
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:].copy()
        self.cov_ = 0.5 * (cov + cov.T)
        self.se_ = np.sqrt(np.maximum(np.diag(self.cov_)[1:], 0.0))
        self.sigma2_ = float(sigma2)
        self.weights_ = None if weights is None else np.asarray(weights)

    def fit(self, X, y, weights=None, covariance=None) -> GLS:
        """Fit; X is (n, d), y is (n,).

        `weights` (n,) is required for `wls` and forbidden for
        `robust_sandwich`; `covariance` (n, n) is required for
        `gls_cholesky`. cov_ includes the intercept row and column.
        """
        X, y = _check_xy(X, y)
        n, d = X.shape
        Xa = _augment(X)
        p = Xa.shape[1]
        if self.variant == "wls":
            if weights is None:
                raise ValueError("wls needs weights in fit")
            w = np.asarray(weights, dtype=float).ravel()
            if w.shape != (n,) or np.any(w <= 0) or \
                    not np.all(np.isfinite(w)):
                raise ValueError("weights must be positive with shape (n,)")
            beta, cov, sigma2 = _solve_weighted(Xa, y, w)
            self._store(beta, cov, sigma2, w)
        elif self.variant == "gls_cholesky":
            if covariance is None:
                raise ValueError("gls_cholesky needs covariance in fit")
            Om = np.asarray(covariance, dtype=float)
            if Om.shape != (n, n):
                raise ValueError("covariance must have shape (n, n)")
            if not np.allclose(Om, Om.T, atol=1e-8):
                raise ValueError("covariance must be symmetric")
            try:
                L = np.linalg.cholesky(Om)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "covariance must be positive definite"
                ) from error
            Xw = np.linalg.solve(L, Xa)
            yw = np.linalg.solve(L, y)
            beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            resid_w = yw - Xw @ beta
            sigma2 = float(resid_w @ resid_w / max(n - p, 1))
            cov = sigma2 * np.linalg.inv(Xw.T @ Xw)
            self._store(beta, cov, sigma2)
        elif self.variant == "fgls":
            if covariance is not None:
                raise ValueError("fgls estimates its own covariance")
            w = np.ones(n)
            beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            gamma = np.zeros(p)
            for _ in range(self.max_iter):
                resid = y - Xa @ beta
                floor = np.maximum(np.median(resid**2) * 1e-6, 1e-12)
                log_r2 = np.log(np.maximum(resid**2, floor))
                gamma, *_ = np.linalg.lstsq(Xa, log_r2, rcond=None)
                log_var = np.clip(Xa @ gamma, -12.0, 12.0)
                var = np.exp(log_var)
                var = var / var.mean()
                w = 1.0 / var
                w = w / w.mean()
                beta, *_ = np.linalg.lstsq(
                    Xa * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None
                )
            _, cov, sigma2 = _solve_weighted(Xa, y, w)
            self.variance_gamma_ = gamma
            self._store(beta, cov, sigma2, w)
        elif self.variant == "ar1_correlation":
            if weights is not None or covariance is not None:
                raise ValueError("ar1_correlation estimates rho itself")
            rho = self.rho
            beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            dist = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
            cov = np.eye(p)
            sigma2 = 1.0
            for _ in range(self.max_iter):
                resid = y - Xa @ beta
                if rho is None:
                    a = resid[:-1] - resid[:-1].mean()
                    b = resid[1:] - resid[1:].mean()
                    denom = float(np.sqrt((a @ a) * (b @ b)))
                    est = 0.0 if denom <= 0 else float((a @ b) / denom)
                    rho = float(np.clip(est, -0.95, 0.95))
                Om = rho ** dist
                L = np.linalg.cholesky(Om)
                Xw = np.linalg.solve(L, Xa)
                yw = np.linalg.solve(L, y)
                beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
                resid_w = yw - Xw @ beta
                sigma2 = float(resid_w @ resid_w / max(n - p, 1))
                cov = sigma2 * np.linalg.inv(Xw.T @ Xw)
            self.rho_ = float(rho)
            self._store(beta, cov, sigma2)
        else:  # robust_sandwich
            if weights is not None or covariance is not None:
                raise ValueError(
                    "robust_sandwich fits OLS; use wls for weighted fits"
                )
            beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            cov = sandwich_covariance(Xa, y, beta, hc="HC3")
            resid = y - Xa @ beta
            sigma2 = float(resid @ resid / max(n - p, 1))
            self._store(beta, cov, sigma2)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict; X is (n, d) or (d,), returns (n,)."""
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
    rng = np.random.default_rng(0)
    beta_true = np.array([2.0, -1.0])
    intercept_true = 1.0

    # WLS and Cholesky GLS match their direct dense formulas.
    n, d = 120, 2
    X = rng.normal(size=(n, d))
    w_true = np.exp(rng.normal(0, 0.7, size=n))
    y = intercept_true + X @ beta_true + rng.normal(size=n) / np.sqrt(w_true)
    wls = GLS("wls").fit(X, y, weights=w_true)
    Xa = _augment(X)
    manual = np.linalg.solve(
        Xa.T @ (Xa * w_true[:, None]), Xa.T @ (w_true * y)
    )
    assert np.allclose(wls.coef_, manual[1:], atol=1e-10)
    A = rng.normal(size=(n, n))
    Om = (A @ A.T) / n + np.eye(n)
    chol = GLS("gls_cholesky").fit(X, y, covariance=Om)
    direct = np.linalg.solve(Xa.T @ np.linalg.inv(Om) @ Xa,
                              Xa.T @ np.linalg.inv(Om) @ y)
    assert np.allclose(chol.coef_, direct[1:], atol=1e-8)
    print("wls and gls_cholesky match direct dense solves")

    # FGLS: log-variance is linear in x1; repeated fits beat OLS on x1.
    n_f = 400
    Xf = rng.normal(size=(n_f, 2))
    sd_f = np.exp(0.6 * Xf[:, 0])
    yf = intercept_true + Xf @ beta_true + rng.normal(size=n_f) * sd_f
    fgls = GLS("fgls").fit(Xf, yf)
    err_f = float(np.abs(fgls.coef_ - beta_true).max())
    print(
        f"fgls max coef error {err_f:.3f}; log-variance slope "
        f"{fgls.variance_gamma_[1]:.3f} (truth 1.2)"
    )
    assert err_f < 0.35, err_f
    assert abs(fgls.variance_gamma_[1] - 1.2) < 0.45, fgls.variance_gamma_
    ols_errs, fgls_errs = [], []
    rng_f = np.random.default_rng(10)
    for _rep in range(60):
        Xr = rng_f.normal(size=(n_f, 2))
        sdr = np.exp(0.6 * Xr[:, 0])
        yr = intercept_true + Xr @ beta_true + rng_f.normal(size=n_f) * sdr
        ols_b, *_ = np.linalg.lstsq(_augment(Xr), yr, rcond=None)
        fg_b = GLS("fgls").fit(Xr, yr).coef_
        ols_errs.append((ols_b[1] - beta_true[0]) ** 2)
        fgls_errs.append((fg_b[0] - beta_true[0]) ** 2)
    print(
        f"fgls slope MSE {np.mean(fgls_errs):.4f} vs OLS "
        f"{np.mean(ols_errs):.4f} over 60 draws"
    )
    assert np.mean(fgls_errs) < np.mean(ols_errs), (
        np.mean(fgls_errs), np.mean(ols_errs))

    # AR(1) errors: GLS with estimated rho beats OLS in repeated draws.
    n_a = 240
    rho_true = 0.7

    def ar1_errors(rng_a, size):
        innov = rng_a.normal(size=size)
        eps = np.empty(size)
        eps[0] = innov[0]
        for t in range(1, size):
            eps[t] = rho_true * eps[t - 1] + np.sqrt(1 - rho_true**2) \
                * innov[t]
        return 0.5 * eps

    Xa_data = rng.normal(size=(n_a, 2))
    ya = intercept_true + Xa_data @ beta_true + ar1_errors(rng, n_a)
    ar_model = GLS("ar1_correlation").fit(Xa_data, ya)
    err_a = float(np.abs(ar_model.coef_ - beta_true).max())
    print(
        f"ar1_correlation rho hat {ar_model.rho_:.3f} (truth 0.7), "
        f"max coef error {err_a:.3f}"
    )
    assert err_a < 0.3, err_a
    assert abs(ar_model.rho_ - 0.7) < 0.2, ar_model.rho_
    ols_e, ar_e = [], []
    rng_a = np.random.default_rng(11)
    for _rep in range(40):
        Xr = rng_a.normal(size=(n_a, 2))
        yr = intercept_true + Xr @ beta_true + ar1_errors(rng_a, n_a)
        ols_b, *_ = np.linalg.lstsq(_augment(Xr), yr, rcond=None)
        ar_b = GLS("ar1_correlation").fit(Xr, yr).coef_
        ols_e.append(np.sum((ols_b[1:] - beta_true) ** 2))
        ar_e.append(np.sum((ar_b - beta_true) ** 2))
    print(
        f"ar1 total coef MSE {np.mean(ar_e):.4f} vs OLS "
        f"{np.mean(ols_e):.4f} over 40 draws"
    )
    assert np.mean(ar_e) < np.mean(ols_e), (np.mean(ar_e), np.mean(ols_e))

    # Sandwich coverage under heteroscedasticity vs classical SEs.
    rng_s = np.random.default_rng(12)
    reps = 300
    hit_sand, hit_class = 0, 0
    for _rep in range(reps):
        Xr = rng_s.normal(size=(150, 2))
        sdr = np.exp(0.7 * Xr[:, 0])
        yr = intercept_true + Xr @ beta_true + rng_s.normal(size=150) * sdr
        robust = GLS("robust_sandwich").fit(Xr, yr)
        classical = GLS("wls").fit(Xr, yr, weights=np.ones(150))
        est = robust.coef_[0]
        if abs(est - beta_true[0]) <= 1.96 * robust.se_[0]:
            hit_sand += 1
        if abs(classical.coef_[0] - beta_true[0]) <= \
                1.96 * classical.se_[0]:
            hit_class += 1
    cov_sand = hit_sand / reps
    cov_class = hit_class / reps
    print(
        f"95% CI coverage for slope 1: sandwich {cov_sand:.3f}, "
        f"classical {cov_class:.3f} over {reps} draws"
    )
    assert 0.88 <= cov_sand <= 0.995, cov_sand
    assert cov_class < cov_sand, (cov_class, cov_sand)

    refused = 0
    bad_calls = [
        lambda: GLS(variant="feasible"),
        lambda: GLS(rho=1.0),
        lambda: GLS(rho=-1.5),
        lambda: GLS(max_iter=0),
        lambda: GLS("wls").fit(X, y),
        lambda: GLS("wls").fit(X, y, weights=np.ones(n - 1)),
        lambda: GLS("wls").fit(X, y, weights=-np.ones(n)),
        lambda: GLS("gls_cholesky").fit(X, y),
        lambda: GLS("gls_cholesky").fit(
            X, y, covariance=np.eye(n - 1)
        ),
        lambda: GLS("gls_cholesky").fit(
            X, y, covariance=np.full((n, n), np.nan)
        ),
        lambda: GLS("ar1_correlation").fit(X, y, weights=np.ones(n)),
        lambda: GLS("robust_sandwich").fit(X, y, weights=np.ones(n)),
        lambda: GLS("fgls").fit(X, y, covariance=np.eye(n)),
        lambda: GLS().fit(X, y[:-1]),
        lambda: GLS().predict(X),
        lambda: wls.predict(np.ones((3, 5))),
        lambda: sandwich_covariance(Xa, y, manual, hc="HC9"),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("gls demo passed")


if __name__ == "__main__":
    main()
