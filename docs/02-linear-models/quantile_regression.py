"""Quantile regression — pinball loss, LP, IRLS and non-crossing fits.

Chapter:   02-linear-models
Companion: quantile_regression.md
Tier 2 · 6 variants: pinball, linear_programming, irwls,
multiple_quantiles, noncrossing, penalized
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "pinball",
    "linear_programming",
    "irwls",
    "multiple_quantiles",
    "noncrossing",
    "penalized",
)
_MULTI = ("multiple_quantiles", "noncrossing")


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


def _nonnegative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _open_unit(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or not 0.0 < number < 1.0:
        raise ValueError(f"{name} must lie in the open interval (0, 1)")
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
    if X.shape[0] < 5:
        raise ValueError("need at least 5 samples")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite")
    return X, y


def pinball_loss(y, y_pred, tau: float) -> float:
    """Mean pinball (check) loss at level tau; both inputs shape (n,)."""
    tau = _open_unit(tau, "tau")
    resid = np.asarray(y, dtype=float).ravel() - np.asarray(
        y_pred, dtype=float
    ).ravel()
    if resid.shape[0] == 0:
        raise ValueError("y and y_pred must be non-empty")
    return float(np.mean(np.where(resid >= 0, tau * resid,
                                   (tau - 1.0) * resid)))


def laplace_quantile(tau: float, scale: float = 1.0) -> float:
    """Quantile of a centred Laplace distribution with the given scale."""
    tau = _open_unit(tau, "tau")
    scale = _positive_float(scale, "scale")
    if tau < 0.5:
        return float(scale * np.log(2.0 * tau))
    if tau > 0.5:
        return float(-scale * np.log(2.0 * (1.0 - tau)))
    return 0.0


class QuantileRegression:
    """Conditional quantile regression, Q_tau(y | x) = b_tau + x beta_tau.

    Parameters
    ----------
    variant : one of VARIANTS
        `pinball` optimises a smoothed pinball loss by IRLS. `irwls` is
        Koenker's classic iteratively reweighted least squares.
        `linear_programming` anneals the IRLS smoothing toward zero, an
        approximation to the exact LP optimum (no simplex is run; see
        the companion document). `multiple_quantiles` fits several
        levels independently. `noncrossing` fits them jointly with a
        quadratic penalty on violations of ordering, plus sorting of
        predictions as a guarantee. `penalized` adds a ridge penalty
        on the slopes (never the intercept).
    quantile : float, default 0.5
        Level tau for the single-quantile variants, in (0, 1).
    quantiles : sequence or None
        Levels for the multi-quantile variants, strictly increasing.
        Defaults to (0.25, 0.5, 0.75).
    lam : float, default 1.0
        Ridge penalty strength for the `penalized` variant, scaled by
        the median IRLS weight at each step so that it is roughly
        unit-free; the demo uses lam=20 at n=600.
    smoothing : float, default 0.05
        Smoothing band of the pinball variant, in units of y.
    cross_lam : float, default 10.0
        Penalty on ordering violations for `noncrossing`.
    max_iter : int, default 200
        IRLS iterations per fit.
    tol : float, default 1e-9
        Convergence tolerance on the coefficient change.
    """

    def __init__(
        self,
        variant: str = "pinball",
        quantile: float = 0.5,
        quantiles=None,
        *,
        lam: float = 1.0,
        smoothing: float = 0.05,
        cross_lam: float = 10.0,
        max_iter: int = 200,
        tol: float = 1e-9,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.quantile = _open_unit(quantile, "quantile")
        if variant in _MULTI:
            raw = (0.25, 0.5, 0.75) if quantiles is None else quantiles
            taus = tuple(_open_unit(t, "quantiles entry") for t in raw)
            if len(taus) < 2:
                raise ValueError("quantiles needs at least two levels")
            if any(b <= a for a, b in zip(taus, taus[1:], strict=False)):
                raise ValueError("quantiles must be strictly increasing")
            self.quantiles = taus
        else:
            if quantiles is not None:
                raise ValueError(
                    "quantiles is only for multiple/non-crossing variants; "
                    "pass quantile instead"
                )
            self.quantiles = (self.quantile,)
        self.lam = _positive_float(lam, "lam") if variant == "penalized" \
            else _nonnegative_float(lam, "lam")
        self.smoothing = _positive_float(smoothing, "smoothing")
        self.cross_lam = _positive_float(cross_lam, "cross_lam")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.tol = _positive_float(tol, "tol")
        self.coef_: np.ndarray | None = None
        self.intercept_: float | np.ndarray | None = None
        self.n_iter_: int = 0

    # -- single-quantile solvers ------------------------------------------ #
    def _solve_wls(self, Xa, y, w, penalty):
        XtW = Xa.T * w
        pen = np.diag(penalty) * float(np.median(w)) if np.any(penalty) \
            else np.diag(penalty)
        A = XtW @ Xa + pen + 1e-10 * np.eye(Xa.shape[1])
        try:
            return np.linalg.solve(A, XtW @ y)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(A) @ (XtW @ y)

    def _smooth_loss(self, resid, tau) -> float:
        eps = self.smoothing
        quad = (
            -eps / 4.0
            + (tau - 1.0) * resid
            + (resid + eps) ** 2 / (4.0 * eps)
        )
        rho = np.where(
            resid > eps,
            tau * resid - eps / 4.0,
            np.where(resid < -eps, (tau - 1.0) * resid - eps / 4.0, quad),
        )
        return float(np.mean(rho))

    def _fit_pinball(self, Xa, y, tau):
        """Damped Newton on the smoothed pinball loss."""
        beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        eps = self.smoothing
        it = 0
        while it < self.max_iter:
            it += 1
            resid = y - Xa @ beta
            psi = np.where(
                resid < -eps,
                tau - 1.0,
                np.where(
                    resid > eps,
                    tau,
                    tau - 1.0 + (resid + eps) / (2.0 * eps),
                ),
            )
            grad = -(Xa.T @ psi) / len(y)
            curv = np.where(np.abs(resid) <= eps, 1.0 / (2.0 * eps), 0.0)
            hess = (Xa.T * curv) @ Xa / len(y)
            hess[np.diag_indices_from(hess)] += 1e-8
            try:
                step = np.linalg.solve(hess, -grad)
            except np.linalg.LinAlgError:
                step = np.linalg.pinv(hess) @ (-grad)
            base = self._smooth_loss(resid, tau)
            scale = 1.0
            new = beta + step
            for _ in range(40):
                cand = beta + scale * step
                if self._smooth_loss(y - Xa @ cand, tau) <= base + 1e-12:
                    new = cand
                    break
                scale *= 0.5
            else:
                new = beta + scale * step
            change = np.linalg.norm(new - beta) / (1.0 + np.linalg.norm(beta))
            beta = new
            if change < self.tol:
                break
        return beta, it

    def _fit_one(self, Xa, y, tau, penalty):
        if self.variant == "pinball":
            return self._fit_pinball(Xa, y, tau)
        beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        it = 0
        for it in range(1, self.max_iter + 1):
            resid = y - Xa @ beta
            if self.variant == "linear_programming":
                eps = max(1e-7, 0.05 * 0.92**it)
                w = np.abs(tau - (resid < 0)) / np.maximum(np.abs(resid), eps)
            else:
                eps = 1e-4 * (1.0 + np.median(np.abs(resid)))
                w = np.abs(tau - (resid < 0)) / np.maximum(np.abs(resid), eps)
            new = self._solve_wls(Xa, y, w, penalty)
            change = np.linalg.norm(new - beta) / (1.0 + np.linalg.norm(beta))
            beta = new
            if change < self.tol:
                break
        return beta, it

    def _fit_noncrossing(self, Xa, y, penalty):
        n, p = Xa.shape
        k = len(self.quantiles)
        B = np.zeros((k, p))
        for j, tau in enumerate(self.quantiles):
            B[j], _ = self._fit_one(Xa, y, tau, penalty)
        it = 0
        while it < 40:
            it += 1
            pred = Xa @ B.T
            dim = k * p
            A = 1e-10 * np.eye(dim)
            rhs = np.zeros(dim)
            for j, tau in enumerate(self.quantiles):
                resid = y - pred[:, j]
                w = np.abs(tau - (resid < 0)) / np.maximum(np.abs(resid), 1e-6)
                sl = slice(j * p, (j + 1) * p)
                XtW = Xa.T * w
                A[sl, sl] += XtW @ Xa + np.diag(penalty)
                rhs[sl] += XtW @ y
            for j in range(k - 1):
                viol = pred[:, j] - pred[:, j + 1] > 0
                for i in np.flatnonzero(viol):
                    vec = np.zeros(dim)
                    vec[j * p:(j + 1) * p] = Xa[i]
                    vec[(j + 1) * p:(j + 2) * p] = -Xa[i]
                    A += self.cross_lam * np.outer(vec, vec)
            new = np.linalg.solve(A, rhs).reshape(k, p)
            change = np.linalg.norm(new - B) / (1.0 + np.linalg.norm(B))
            B = new
            if change < 1e-7:
                break
        return B, it

    def fit(self, X, y) -> QuantileRegression:
        """Fit; X is (n, d), y is (n,).

        coef_ is (d,) for single-quantile variants and (k, d) for the
        multi-quantile variants; intercept_ matches that convention
        (float versus (k,)).
        """
        X, y = _check_xy(X, y)
        n, d = X.shape
        Xa = np.column_stack([np.ones(n), X])
        penalty = np.zeros(d + 1)
        if self.variant == "penalized":
            penalty[1:] = self.lam
        if self.variant == "noncrossing":
            B, it = self._fit_noncrossing(Xa, y, penalty)
            self.coef_ = B[:, 1:].copy()
            self.intercept_ = B[:, 0].copy()
            self.n_iter_ = int(it)
        elif self.variant == "multiple_quantiles":
            betas = []
            total = 0
            for tau in self.quantiles:
                beta, it = self._fit_one(Xa, y, tau, penalty)
                betas.append(beta)
                total = max(total, it)
            B = np.array(betas)
            self.coef_ = B[:, 1:].copy()
            self.intercept_ = B[:, 0].copy()
            self.n_iter_ = int(total)
        else:
            beta, it = self._fit_one(Xa, y, self.quantile, penalty)
            self.coef_ = beta[1:].copy()
            self.intercept_ = float(beta[0])
            self.n_iter_ = int(it)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict quantiles; X is (n, d).

        Returns (n,) for single-quantile variants and (n, k) for the
        multi-quantile variants, columns ordered by increasing tau.
        Non-crossing predictions are sorted row-wise, so they never
        cross by construction.
        """
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("call fit before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1) if self.coef_.ndim == 1 else X.reshape(1, -1)
            if self.coef_.ndim == 2 and X.shape[0] != 1:
                raise ValueError("pass X with shape (n, d)")
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n, d)")
        d = self.coef_.shape[-1]
        if X.shape[1] != d:
            raise ValueError("X must have shape (n, d) with d fitted columns")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        if self.coef_.ndim == 1:
            return X @ self.coef_ + float(self.intercept_)  # type: ignore[arg-type]
        out = X @ self.coef_.T + np.asarray(self.intercept_)[None, :]
        if self.variant == "noncrossing":
            out = np.sort(out, axis=1)
        return out


def _raw_crossing_fraction(model: QuantileRegression, X) -> float:
    pred = X @ model.coef_.T + np.asarray(model.intercept_)[None, :]
    return float(np.mean(np.any(np.diff(pred, axis=1) < 0, axis=1)))


def main() -> None:
    rng = np.random.default_rng(0)
    n, d = 2500, 2
    X = rng.normal(size=(n, d))
    beta_true = np.array([2.0, -1.0])
    intercept_true = 0.5
    scale_true = 0.6
    y = (
        intercept_true
        + X @ beta_true
        + rng.laplace(0.0, scale_true, size=n)
    )

    # Every single-quantile solver recovers slope and tau-shifted level.
    test_rng = np.random.default_rng(1)
    n_test = 6000
    X_test = test_rng.normal(size=(n_test, d))
    y_test = (
        intercept_true
        + X_test @ beta_true
        + test_rng.laplace(0.0, scale_true, size=n_test)
    )
    for variant in ("pinball", "linear_programming", "irwls"):
        for tau in (0.25, 0.5, 0.75):
            model = QuantileRegression(variant=variant, quantile=tau).fit(X, y)
            shift = laplace_quantile(tau, scale_true)
            slope_err = float(np.abs(model.coef_ - beta_true).max())
            level_err = abs(float(model.intercept_) - intercept_true - shift)
            cover = float(np.mean(y_test <= model.predict(X_test)))
            print(
                f"{variant:18s} tau={tau:.2f} slope err {slope_err:.3f} "
                f"level err {level_err:.3f} coverage {cover:.3f}"
            )
            assert slope_err < 0.15, (variant, tau, slope_err)
            assert level_err < 0.2, (variant, tau, level_err)
            assert abs(cover - tau) < 0.03, (variant, tau, cover)

    # Solvers for the same LP objective agree with each other.
    pin = QuantileRegression("pinball", quantile=0.75).fit(X, y)
    lp = QuantileRegression("linear_programming", quantile=0.75).fit(X, y)
    agree = float(np.abs(pin.coef_ - lp.coef_).max())
    print(f"pinball vs linear_programming (tau=0.75) max diff: {agree:.4f}")
    assert agree < 0.05, agree

    # Multiple quantiles: coverage per level, ordered predictions mostly.
    multi = QuantileRegression("multiple_quantiles").fit(X, y)
    pred_test = multi.predict(X_test)
    for j, tau in enumerate(multi.quantiles):
        cover = float(np.mean(y_test <= pred_test[:, j]))
        print(f"multiple_quantiles tau={tau:.2f} coverage {cover:.3f}")
        assert abs(cover - tau) < 0.035, (tau, cover)
    multi_cross = _raw_crossing_fraction(multi, X_test)
    print(f"multiple_quantiles raw crossing rows: {multi_cross:.3f}")

    # Non-crossing: joint penalty reduces raw crossings; predict sorts.
    noncross = QuantileRegression("noncrossing").fit(X, y)
    pred_nc = noncross.predict(X_test)
    assert np.all(np.diff(pred_nc, axis=1) >= 0)
    nc_cross = _raw_crossing_fraction(noncross, X_test)
    for j, tau in enumerate(noncross.quantiles):
        cover = float(np.mean(y_test <= pred_nc[:, j]))
        assert abs(cover - tau) < 0.04, (tau, cover)
    print(
        f"noncrossing raw crossing rows: {nc_cross:.3f} "
        f"(predictions sorted, never cross)"
    )
    assert nc_cross <= multi_cross + 0.02, (nc_cross, multi_cross)

    # Penalized: noise features are shrunk toward zero in aggregate.
    rng_p = np.random.default_rng(3)
    Xp = rng_p.normal(size=(600, 6))
    yp = 0.0 + 2.0 * Xp[:, 0] + rng_p.laplace(0.0, 0.5, size=600)
    plain = QuantileRegression("irwls", quantile=0.5).fit(Xp, yp)
    pen = QuantileRegression(
        "penalized", quantile=0.5, lam=20.0
    ).fit(Xp, yp)
    noise_plain = float(np.linalg.norm(plain.coef_[1:]))
    noise_pen = float(np.linalg.norm(pen.coef_[1:]))
    print(
        f"penalized noise norm {noise_pen:.3f} vs unpenalised "
        f"{noise_plain:.3f}; strong coef {pen.coef_[0]:.3f} (truth 2)"
    )
    assert noise_pen < noise_plain, (pen.coef_, plain.coef_)
    assert abs(pen.coef_[0] - 2.0) < 0.3, pen.coef_

    # Hand checks for the loss and Laplace quantiles.
    assert pinball_loss(np.array([1.0]), np.array([0.0]), 0.5) == 0.5
    assert abs(laplace_quantile(0.25, 0.6) - 0.6 * np.log(0.5)) < 1e-12
    assert laplace_quantile(0.5, 2.0) == 0.0
    print("pinball_loss and laplace_quantile hand values ok")

    refused = 0
    bad_calls = [
        lambda: QuantileRegression(variant="simplex"),
        lambda: QuantileRegression(quantile=0.0),
        lambda: QuantileRegression(quantile=1.0),
        lambda: QuantileRegression(quantile=1.5),
        lambda: QuantileRegression(quantiles=(0.5, 0.75)),
        lambda: QuantileRegression(
            "multiple_quantiles", quantiles=(0.5,)
        ),
        lambda: QuantileRegression(
            "multiple_quantiles", quantiles=(0.75, 0.25)
        ),
        lambda: QuantileRegression(lam=-1.0),
        lambda: QuantileRegression(smoothing=0.0),
        lambda: QuantileRegression(cross_lam=0.0),
        lambda: QuantileRegression(max_iter=0),
        lambda: QuantileRegression(tol=0.0),
        lambda: QuantileRegression().fit(np.ones((6, 2)), np.ones(5)),
        lambda: QuantileRegression().predict(X),
        lambda: pin.predict(np.ones((3, 4))),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("quantile_regression demo passed")


if __name__ == "__main__":
    main()
