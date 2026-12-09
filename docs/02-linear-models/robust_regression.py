"""Robust regression — Huber, IRLS, RANSAC, Theil-Sen, LAD and Tukey.

Chapter:   02-linear-models
Companion: robust_regression.md
Tier 2 · 6 variants: huber, irls_huber, ransac, theil_sen, lad,
tukey_biweight
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "huber",
    "irls_huber",
    "ransac",
    "theil_sen",
    "lad",
    "tukey_biweight",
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
    if y.ndim != 1:
        raise ValueError("y must be a 1D array of shape (n,)")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    if X.shape[0] < 3:
        raise ValueError("need at least 3 samples")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite")
    return X, y


def mad_scale(resid: np.ndarray) -> float:
    """Robust scale: 1.4826 * median absolute deviation from the median."""
    centre = np.median(resid)
    return float(1.4826 * np.median(np.abs(resid - centre)))


def huber_weights(resid, scale: float, delta: float) -> np.ndarray:
    """Huber IRLS weights for residuals, shape (n,)."""
    u = np.abs(resid) / max(scale, 1e-12)
    return np.where(u <= delta, 1.0, delta / np.maximum(u, 1e-12))


def tukey_weights(resid, scale: float, c: float) -> np.ndarray:
    """Tukey biweight weights for residuals, shape (n,)."""
    u = resid / (max(scale, 1e-12) * c)
    return np.where(np.abs(u) < 1.0, (1.0 - u**2) ** 2, 0.0)


def _wls(Xa: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    root = np.sqrt(np.maximum(w, 0.0))
    beta, *_ = np.linalg.lstsq(Xa * root[:, None], y * root, rcond=None)
    return beta


class RobustRegression:
    """Outlier-resistant linear regression, y = b + X beta + error.

    Parameters
    ----------
    variant : one of VARIANTS
        `huber` is IRLS for the Huber loss with the MAD scale re-estimated
        each iteration. `irls_huber` is the same objective with the scale
        fixed once from the OLS residuals. `lad` minimises the sum of
        absolute residuals by smoothed IRLS. `tukey_biweight` uses the
        redescending Tukey loss, started from the Huber fit. `ransac`
        samples minimal subsets and refits on the inliers. `theil_sen`
        is the pairwise-slope median for one feature and Siegel's
        repeated median for several.
    delta : float, default 1.345
        Huber threshold in units of the robust scale.
    tukey_c : float, default 4.685
        Tukey biweight tuning constant in units of the robust scale.
    threshold : float or None, default None
        RANSAC inlier threshold in units of y. None uses 2.5 times the
        MAD scale of the OLS residuals.
    max_iter : int, default 100
        IRLS iterations.
    tol : float, default 1e-8
        Convergence tolerance on the coefficient change.
    n_trials : int, default 300
        RANSAC minimal-subset trials.
    seed : int, default 0
        Seed for RANSAC sampling.
    """

    def __init__(
        self,
        variant: str = "huber",
        *,
        delta: float = 1.345,
        tukey_c: float = 4.685,
        threshold: float | None = None,
        max_iter: int = 100,
        tol: float = 1e-8,
        n_trials: int = 300,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.delta = _positive_float(delta, "delta")
        self.tukey_c = _positive_float(tukey_c, "tukey_c")
        self.threshold = (
            None
            if threshold is None
            else _positive_float(threshold, "threshold")
        )
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.tol = _positive_float(tol, "tol")
        self.n_trials = _positive_int(n_trials, "n_trials")
        self.seed = _seed(seed)
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.weights_: np.ndarray | None = None
        self.inlier_mask_: np.ndarray | None = None
        self.scale_: float | None = None
        self.n_iter_: int = 0

    def _irls(self, Xa, y, fixed_scale=None, start=None):
        beta, *_ = (
            np.linalg.lstsq(Xa, y, rcond=None)
            if start is None
            else (start,)
        )
        scale = fixed_scale
        weights = np.ones(len(y))
        it = 0
        while it < self.max_iter:
            it += 1
            resid = y - Xa @ beta
            if scale is None:
                scale = mad_scale(resid)
            if scale <= 1e-12:
                break
            if self.variant == "tukey_biweight":
                weights = tukey_weights(resid, scale, self.tukey_c)
            elif self.variant == "lad":
                eps = max(1e-3 * scale, 1e-8)
                weights = 1.0 / np.sqrt(resid**2 + eps**2)
                weights = weights / weights.max()
            else:
                weights = huber_weights(resid, scale, self.delta)
            new = _wls(Xa, y, weights)
            change = np.linalg.norm(new - beta) / (1.0 + np.linalg.norm(beta))
            beta = new
            if self.variant != "irls_huber":
                scale = mad_scale(y - Xa @ beta)
            if change < self.tol:
                break
        return beta, weights, float(scale or 0.0), it

    def _fit_ransac(self, Xa, y) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        n, p = Xa.shape
        if n < p:
            raise ValueError("RANSAC needs at least d + 1 samples")
        if self.threshold is None:
            beta0, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            thresh = 2.5 * max(mad_scale(y - Xa @ beta0), 1e-12)
        else:
            thresh = self.threshold
        best_beta, best_score, best_mask = None, np.inf, None
        for _ in range(self.n_trials):
            idx = rng.choice(n, size=p, replace=False)
            try:
                cand, *_ = np.linalg.lstsq(Xa[idx], y[idx], rcond=None)
            except np.linalg.LinAlgError:
                continue
            resid = y - Xa @ cand
            score = float(np.sum(np.minimum(resid**2, thresh**2)))
            if score < best_score:
                best_beta = cand
                best_score = score
                best_mask = np.abs(resid) <= thresh
        if best_beta is None or best_mask is None:
            raise RuntimeError("RANSAC found no candidate fit")
        if int(best_mask.sum()) < p:
            raise RuntimeError(
                "too few RANSAC inliers; increase threshold or n_trials"
            )
        beta, *_ = np.linalg.lstsq(Xa[best_mask], y[best_mask], rcond=None)
        mask = np.abs(y - Xa @ beta) <= thresh
        if int(mask.sum()) >= p:
            beta, *_ = np.linalg.lstsq(Xa[mask], y[mask], rcond=None)
            mask = np.abs(y - Xa @ beta) <= thresh
        return beta, mask.astype(bool)

    @staticmethod
    def _fit_theil_sen(X, y, seed: int) -> tuple[np.ndarray, float]:
        n, d = X.shape
        if d == 1:
            x = X[:, 0]
            slopes = []
            if n <= 350:
                pairs = [
                    (i, j)
                    for i in range(n)
                    for j in range(i + 1, n)
                    if x[j] != x[i]
                ]
            else:
                rng = np.random.default_rng(seed)
                pairs = []
                for _ in range(20000):
                    i, j = rng.integers(0, n, 2)
                    if i != j and x[j] != x[i]:
                        pairs.append((int(i), int(j)))
            slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in pairs]
            if not slopes:
                raise ValueError("Theil-Sen needs at least two distinct x")
            slope = float(np.median(slopes))
            return np.array([slope]), float(np.median(y - slope * x))
        slopes = np.zeros(d)
        for j in range(d):
            medians = []
            for i in range(n):
                dx = X[:, j] - X[i, j]
                ok = np.abs(dx) > 1e-12
                if ok.sum() < 2:
                    continue
                ratios = (y[ok] - y[i]) / dx[ok]
                medians.append(float(np.median(ratios)))
            if not medians:
                raise ValueError("Theil-Sen needs variation in every column")
            slopes[j] = float(np.median(medians))
        intercept = float(np.median(y - X @ slopes))
        return slopes, intercept

    def fit(self, X, y) -> RobustRegression:
        """Fit; X is (n, d), y is (n,). Stores coef_ (d,), intercept_."""
        X, y = _check_xy(X, y)
        n, d = X.shape
        Xa = np.column_stack([np.ones(n), X])
        if Xa.shape[1] > n and self.variant != "ransac":
            pass  # lstsq handles the wide case; RANSAC below refuses it
        if self.variant == "ransac":
            beta, mask = self._fit_ransac(Xa, y)
            self.inlier_mask_ = mask
            self.weights_ = mask.astype(float)
            self.scale_ = mad_scale(y - Xa @ beta)
            self.n_iter_ = self.n_trials
        elif self.variant == "theil_sen":
            coef, intercept = self._fit_theil_sen(X, y, self.seed)
            beta = np.concatenate([[intercept], coef])
            resid = y - Xa @ beta
            self.scale_ = mad_scale(resid)
            self.weights_ = huber_weights(resid, self.scale_, self.delta)
            self.inlier_mask_ = self.weights_ > 0.1
            self.n_iter_ = 1
        elif self.variant == "tukey_biweight":
            huber = RobustRegression(
                "huber",
                delta=self.delta,
                max_iter=self.max_iter,
                tol=self.tol,
            )
            start, _, _, _ = huber._irls(Xa, y)
            beta, weights, scale, it = self._irls(Xa, y, start=start)
            self._store_irls(beta, weights, scale, it, Xa, y)
        elif self.variant == "irls_huber":
            beta0, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            scale0 = max(mad_scale(y - Xa @ beta0), 1e-12)
            beta, weights, scale, it = self._irls(
                Xa, y, fixed_scale=scale0
            )
            self._store_irls(beta, weights, scale, it, Xa, y)
        else:
            beta, weights, scale, it = self._irls(Xa, y)
            self._store_irls(beta, weights, scale, it, Xa, y)
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:].copy()
        return self

    def _store_irls(self, beta, weights, scale, it, Xa, y) -> None:
        self.weights_ = np.asarray(weights, dtype=float)
        self.scale_ = float(scale)
        self.n_iter_ = int(it)
        self.inlier_mask_ = self.weights_ > 0.1

    def predict(self, X) -> np.ndarray:
        """Predict; X is (n, d) or (d,), returns (n,) or scalar-shaped."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("call fit before predicting")
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[0]:
            raise ValueError("X must have shape (n, d) with d fitted columns")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        out = X @ self.coef_ + self.intercept_
        return out

    def score(self, X, y) -> float:
        """Median absolute error on (X, y); small is robustly good."""
        resid = np.asarray(y, dtype=float).ravel() - self.predict(X)
        return float(np.median(np.abs(resid)))


def main() -> None:
    rng = np.random.default_rng(0)
    n, d = 160, 3
    X = rng.normal(size=(n, d))
    beta_true = np.array([2.0, -1.5, 0.5])
    intercept_true = 1.0
    y = intercept_true + X @ beta_true + rng.normal(0, 0.3, size=n)
    out_idx = rng.choice(n, size=25, replace=False)
    y[out_idx] += rng.choice([-1.0, 1.0], size=len(out_idx)) * rng.uniform(
        6.0, 10.0, size=len(out_idx)
    )
    ols, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(n), X]), y, rcond=None
    )
    ols_err = max(
        float(np.abs(ols[1:] - beta_true).max()), abs(ols[0] - intercept_true)
    )
    print(f"OLS max coefficient error under 25 outliers: {ols_err:.3f}")
    assert ols_err > 0.3, ols_err

    errors = {}
    for variant in VARIANTS:
        kw = {}
        if variant == "ransac":
            kw = {"threshold": 1.5, "n_trials": 400}
        model = RobustRegression(variant=variant, **kw).fit(X, y)
        err = max(
            float(np.abs(model.coef_ - beta_true).max()),
            abs(model.intercept_ - intercept_true),
        )
        errors[variant] = err
        print(
            f"{variant:15s} max coeff error {err:.3f} "
            f"scale {model.scale_:.3f} iters {model.n_iter_}"
        )
    for variant in ("huber", "irls_huber", "lad", "tukey_biweight"):
        assert errors[variant] < 0.25, (variant, errors[variant])
    assert errors["ransac"] < 0.35, errors["ransac"]
    assert errors["theil_sen"] < 0.4, errors["theil_sen"]

    huber = RobustRegression("huber").fit(X, y)
    irls = RobustRegression("irls_huber").fit(X, y)
    agree = float(np.abs(huber.coef_ - irls.coef_).max())
    print(f"huber vs irls_huber max coefficient difference: {agree:.4f}")
    assert agree < 0.1, agree

    # Exact 1D Theil-Sen on hand-checkable data with one gross outlier.
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ys = 1.0 + 2.0 * xs
    ys[3] += 20.0
    ts = RobustRegression("theil_sen").fit(xs.reshape(-1, 1), ys)
    assert abs(ts.coef_[0] - 2.0) < 1e-12, ts.coef_
    assert abs(ts.intercept_ - 1.0) < 1e-12, ts.intercept_
    print("1D Theil-Sen recovers slope 2, intercept 1 exactly")

    # LAD on clean data agrees with OLS up to sampling error.
    clean = RobustRegression("lad").fit(X, intercept_true + X @ beta_true)
    assert np.allclose(clean.coef_, beta_true, atol=1e-6)
    # Weight helpers at hand-computed points.
    resid = np.array([0.0, 1.345, 2.69])
    w = huber_weights(resid, scale=1.0, delta=1.345)
    assert np.allclose(w, [1.0, 1.0, 0.5])
    w = tukey_weights(np.array([0.0, 4.685]), scale=1.0, c=4.685)
    assert np.allclose(w, [1.0, 0.0])
    print("huber/tukey weight helpers match hand values")

    # Determinism of the seeded variant.
    again = RobustRegression(
        "ransac", threshold=1.5, n_trials=400, seed=0
    ).fit(X, y)
    first = RobustRegression(
        "ransac", threshold=1.5, n_trials=400, seed=0
    ).fit(X, y)
    assert np.array_equal(again.coef_, first.coef_)

    refused = 0
    bad_calls = [
        lambda: RobustRegression(variant="bisquare"),
        lambda: RobustRegression(delta=0.0),
        lambda: RobustRegression(tukey_c=-1.0),
        lambda: RobustRegression(threshold=0.0),
        lambda: RobustRegression(max_iter=0),
        lambda: RobustRegression(n_trials=0),
        lambda: RobustRegression(seed=-1),
        lambda: RobustRegression().fit(np.ones((4, 2)), np.ones(3)),
        lambda: RobustRegression().fit(
            np.full((6, 2), np.nan), np.ones(6)
        ),
        lambda: RobustRegression().predict(X),
        lambda: huber.predict(np.ones((3, 5))),
        lambda: RobustRegression("ransac").fit(np.ones((3, 3)), np.ones(3)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("robust_regression demo passed")


if __name__ == "__main__":
    main()
