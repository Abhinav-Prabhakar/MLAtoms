"""Conformal prediction — distribution-free intervals with coverage.

Chapter:   20-evaluation
Companion: conformal.md
Tier 2 · 7 variants: split, full, jackknife_plus, cv_plus, mondrian,
adaptive, conformalized_quantile

Every variant wraps a point predictor and returns an interval whose coverage
on exchangeable test data is at least the nominal level, without any
distributional assumption about the noise:

    split                    fit on half, calibrate |residual| on the rest
    full                     refit including each candidate test label
    jackknife_plus           leave-one-out models, worst-case quantiles
    cv_plus                  K-fold version of jackknife+
    mondrian                 a separate calibration score per group
    adaptive                 residuals normalised by a scale model sigma(x)
    conformalized_quantile   quantile regressors plus a conformal correction

The base learner here is ridge regression (closed form); the conformal
machinery is learner-agnostic and wraps any fit/predict pair of that shape.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "split",
    "full",
    "jackknife_plus",
    "cv_plus",
    "mondrian",
    "adaptive",
    "conformalized_quantile",
)


# --------------------------------------------------------------------------- #
# Validation and small numeric helpers
# --------------------------------------------------------------------------- #
def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _check_xy(X, y) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n, d)")
    if y.ndim != 1:
        raise ValueError("y must be a 1-D array of shape (n,)")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    if X.shape[0] < 10:
        raise ValueError("conformal calibration needs at least 10 rows")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    return X, y


def _check_X(X, d: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != d:
        raise ValueError(f"X must have shape (n_test, {d})")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must be finite")
    return X


def _augment(X: np.ndarray) -> np.ndarray:
    return np.column_stack([X, np.ones(X.shape[0])])


def _ridge_fit(X: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge with an unpenalised intercept; returns weights incl. intercept."""
    A = _augment(X)
    pen = ridge * np.eye(A.shape[1])
    pen[-1, -1] = 0.0
    return np.linalg.solve(A.T @ A + pen, A.T @ y)


def _ridge_predict(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return _augment(X) @ coef


def _conformal_level(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1-alpha) quantile of calibration scores."""
    n = scores.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(scores)[k - 1])


def _indexed_quantile(values: np.ndarray, level: float, axis: int) -> np.ndarray:
    """Empirical quantile at `level` with the (n+1) conformal correction."""
    n = values.shape[axis]
    k = int(np.ceil((n + 1) * level)) if level > 0.5 else int(
        np.floor((n + 1) * level)
    )
    k = min(max(k, 1), n)
    return np.sort(values, axis=axis).take(
        [k - 1], axis=axis
    ).squeeze(axis=axis)


def _pinball(y: np.ndarray, pred: np.ndarray, tau: float) -> float:
    resid = y - pred
    loss = np.where(resid >= 0.0, tau * resid, (tau - 1.0) * resid)
    return float(np.mean(loss))


def _nelder_mead(fun, x0: np.ndarray, step: float = 0.25,
                iters: int = 1200) -> np.ndarray:
    """Small Nelder-Mead simplex; robust on the nonsmooth pinball loss."""
    n = x0.size
    simplex = [x0.copy()]
    for i in range(n):
        point = x0.copy()
        point[i] += step if x0[i] == 0.0 else 0.25 * abs(x0[i]) + step
        simplex.append(point)
    vals = np.array([fun(p) for p in simplex])
    for _ in range(iters):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = vals[order]
        if np.max(np.abs(vals[1:] - vals[0])) < 1e-10:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        f_ref = fun(reflected)
        if f_ref < vals[0]:
            expanded = centroid + 2.0 * (centroid - simplex[-1])
            f_exp = fun(expanded)
            if f_exp < f_ref:
                simplex[-1], vals[-1] = expanded, f_exp
            else:
                simplex[-1], vals[-1] = reflected, f_ref
        elif f_ref < vals[-2]:
            simplex[-1], vals[-1] = reflected, f_ref
        else:
            contracted = centroid + 0.5 * (simplex[-1] - centroid)
            f_con = fun(contracted)
            if f_con < vals[-1]:
                simplex[-1], vals[-1] = contracted, f_con
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = fun(simplex[i])
    return simplex[int(np.argmin(vals))]


def _quantile_fit(
    X: np.ndarray, y: np.ndarray, tau: float, iters: int = 900
) -> np.ndarray:
    """Linear quantile regression: ridge start, Nelder-Mead on pinball."""
    A = _augment(X)
    start = _ridge_fit(X, y, 1e-6)
    resid = y - _ridge_predict(X, start)
    start = start.copy()
    start[-1] += float(np.quantile(resid, tau))

    def loss(w: np.ndarray) -> float:
        return _pinball(y, A @ w, tau) + 1e-5 * float(np.sum(w[:-1] ** 2))

    return _nelder_mead(loss, start, iters=iters)


def _fold_ids(n: int, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=int)
    folds[perm] = np.arange(n) % n_folds
    return folds


# --------------------------------------------------------------------------- #
# Conformal predictor
# --------------------------------------------------------------------------- #
class Conformal:
    """Conformalised ridge regression under one of seven constructions.

    Parameters
    ----------
    variant : one of VARIANTS
    alpha : float, default 0.1
        Miscoverage level; intervals target coverage ``1 - alpha``.
    seed : int, default 0
        Seed for calibration splits and fold assignments.
    n_folds : int, default 5
        Folds for `cv_plus` (and for the adaptive scale model).
    cal_fraction : float, default 0.4
        Fraction of rows held out for calibration in split-style variants.
    ridge : float, default 1e-6
        Ridge penalty of the base learner.
    full_grid : int, default 81
        Candidate-label grid size for `full`.

    Notes
    -----
    `fit(X, y, groups=None)` takes `X` of shape `(n, d)`, `y` of shape
    `(n,)`, and (for `mondrian` only) `groups` of shape `(n,)`.
    `predict_interval(X)` returns `(lower, upper)`, each of shape
    `(n_test,)`. `predict(X)` returns point predictions of shape `(n_test,)`.
    All variants need exchangeable (or, for `mondrian`, group-exchangeable)
    rows: calibration rows must be drawn the same way as test rows.
    """

    def __init__(
        self,
        variant: str = "split",
        alpha: float = 0.1,
        *,
        seed: int = 0,
        n_folds: int = 5,
        cal_fraction: float = 0.4,
        ridge: float = 1e-6,
        full_grid: int = 81,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(alpha, bool):
            raise ValueError("alpha must be a number in (0, 1)")
        alpha_value = float(alpha)
        if not np.isfinite(alpha_value) or not 0.0 < alpha_value < 0.5:
            raise ValueError("alpha must lie in (0, 0.5)")
        if not 0.0 < cal_fraction < 1.0:
            raise ValueError("cal_fraction must lie in (0, 1)")
        if not np.isfinite(ridge) or ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        self.variant = variant
        self.alpha = alpha_value
        self.seed = _seed(seed)
        self.n_folds = _positive_int(n_folds, "n_folds")
        if variant == "cv_plus" and self.n_folds < 2:
            raise ValueError("cv_plus needs n_folds >= 2")
        self.cal_fraction = float(cal_fraction)
        self.ridge = float(ridge)
        self.full_grid = _positive_int(full_grid, "full_grid")
        self.coef_: np.ndarray | None = None
        self.qhat_: float | None = None

    # -- split plumbing ---------------------------------------------------- #
    def _split(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        perm = rng.permutation(n)
        n_cal = max(5, int(round(self.cal_fraction * n)))
        return perm[n_cal:], perm[:n_cal]

    def _group_split(
        self, groups: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        train_parts, cal_parts = [], []
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            if idx.size < 5:
                raise ValueError("mondrian needs at least 5 rows per group")
            idx = idx[rng.permutation(idx.size)]
            n_cal = max(2, int(round(self.cal_fraction * idx.size)))
            cal_parts.append(idx[:n_cal])
            train_parts.append(idx[n_cal:])
        return np.concatenate(train_parts), np.concatenate(cal_parts)

    # -- fits -------------------------------------------------------------- #
    def fit(
        self, X, y, groups=None
    ) -> Conformal:
        """Fit the base learner and the calibration scores."""
        X, y = _check_xy(X, y)
        n, d = X.shape
        self.n_features_in_ = d
        if self.variant == "mondrian":
            if groups is None:
                raise ValueError("mondrian needs a groups array in fit")
            groups = np.asarray(groups)
            if groups.shape != (n,):
                raise ValueError("groups must have shape (n,)")
        rng = np.random.default_rng(self.seed)
        alpha = self.alpha
        if self.variant == "split":
            tr, cal = self._split(n, rng)
            self.coef_ = _ridge_fit(X[tr], y[tr], self.ridge)
            resid = np.abs(y[cal] - _ridge_predict(X[cal], self.coef_))
            self.qhat_ = _conformal_level(resid, alpha)
        elif self.variant == "full":
            self.X_train_, self.y_train_ = X.copy(), y.copy()
            self.coef_ = _ridge_fit(X, y, self.ridge)
        elif self.variant == "jackknife_plus":
            self._fit_jackknife(X, y)
        elif self.variant == "cv_plus":
            self._fit_cv_plus(X, y, rng)
        elif self.variant == "mondrian":
            self._fit_mondrian(X, y, groups, rng)
        elif self.variant == "adaptive":
            self._fit_adaptive(X, y, rng)
        else:  # conformalized_quantile
            tr, cal = self._split(n, rng)
            self.qlo_coef_ = _quantile_fit(X[tr], y[tr], alpha / 2.0, 400)
            self.qhi_coef_ = _quantile_fit(X[tr], y[tr], 1.0 - alpha / 2.0, 400)
            self.qmed_coef_ = _quantile_fit(X[tr], y[tr], 0.5, 400)
            lo = _ridge_predict(X[cal], self.qlo_coef_)
            hi = _ridge_predict(X[cal], self.qhi_coef_)
            scores = np.maximum(lo - y[cal], y[cal] - hi)
            self.qhat_ = _conformal_level(scores, alpha)
        return self

    def _fit_jackknife(self, X: np.ndarray, y: np.ndarray) -> None:
        n = X.shape[0]
        coefs = np.empty((n, X.shape[1] + 1))
        for i in range(n):
            keep = np.arange(n) != i
            coefs[i] = _ridge_fit(X[keep], y[keep], self.ridge)
        self.loo_coefs_ = coefs
        self.coef_ = coefs.mean(axis=0)
        loo_pred = np.diag(_augment(X) @ coefs.T)
        self.resid_loo_ = np.abs(y - loo_pred)

    def _fit_cv_plus(
        self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        n = X.shape[0]
        if self.n_folds > n:
            raise ValueError("n_folds must not exceed n")
        folds = _fold_ids(n, self.n_folds, rng)
        self.fold_id_ = folds
        self.fold_coefs_ = np.empty((self.n_folds, X.shape[1] + 1))
        oof = np.empty(n)
        for k in range(self.n_folds):
            tr = folds != k
            self.fold_coefs_[k] = _ridge_fit(X[tr], y[tr], self.ridge)
            oof[folds == k] = _ridge_predict(
                X[folds == k], self.fold_coefs_[k]
            )
        self.coef_ = self.fold_coefs_.mean(axis=0)
        self.resid_oof_ = np.abs(y - oof)

    def _fit_mondrian(self, X, y, groups, rng) -> None:
        tr, cal = self._group_split(groups, rng)
        self.coef_ = _ridge_fit(X[tr], y[tr], self.ridge)
        resid = np.abs(y[cal] - _ridge_predict(X[cal], self.coef_))
        scores_by_group = {
            g: resid[groups[cal] == g] for g in np.unique(groups)
        }
        self.qhat_by_group_ = {
            g: _conformal_level(s, self.alpha)
            for g, s in scores_by_group.items()
        }
        self.qhat_ = _conformal_level(resid, self.alpha)

    def _fit_adaptive(self, X, y, rng) -> None:
        tr, cal = self._split(X.shape[0], rng)
        self.coef_ = _ridge_fit(X[tr], y[tr], self.ridge)
        # Scale model on out-of-fold |residuals| inside the proper train set.
        folds = _fold_ids(tr.size, min(self.n_folds, 5), rng)
        oof_resid = np.empty(tr.size)
        for k in np.unique(folds):
            inner_tr = tr[folds != k]
            inner_te = tr[folds == k]
            coef = _ridge_fit(X[inner_tr], y[inner_tr], self.ridge)
            oof_resid[folds == k] = np.abs(
                y[inner_te] - _ridge_predict(X[inner_te], coef)
            )
        log_scale = np.log(np.maximum(oof_resid, 1e-6))
        self.sigma_coef_ = _ridge_fit(X[tr], log_scale, self.ridge)
        sigma_cal = self._sigma(X[cal])
        resid = np.abs(y[cal] - _ridge_predict(X[cal], self.coef_))
        self.qhat_ = _conformal_level(resid / sigma_cal, self.alpha)

    def _sigma(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(np.exp(_ridge_predict(X, self.sigma_coef_)), 1e-3)

    # -- prediction -------------------------------------------------------- #
    def _check_fitted(self) -> None:
        if self.coef_ is None and self.variant != "conformalized_quantile":
            raise RuntimeError("call fit before predicting")

    def predict(self, X) -> np.ndarray:
        """Point predictions, shape `(n_test,)`."""
        self._check_fitted()
        X = _check_X(X, self.n_features_in_)
        if self.variant == "conformalized_quantile":
            return _ridge_predict(X, self.qmed_coef_)
        return _ridge_predict(X, self.coef_)

    def predict_interval(self, X, groups=None) -> tuple[np.ndarray, np.ndarray]:
        """Conformal intervals `(lower, upper)`, each shape `(n_test,)`."""
        self._check_fitted()
        X = _check_X(X, self.n_features_in_)
        alpha = self.alpha
        if self.variant == "split":
            centre = self.predict(X)
            return centre - self.qhat_, centre + self.qhat_
        if self.variant == "mondrian":
            return self._mondrian_interval(X, groups)
        if self.variant == "adaptive":
            centre = self.predict(X)
            half = self.qhat_ * self._sigma(X)
            return centre - half, centre + half
        if self.variant == "conformalized_quantile":
            lo = _ridge_predict(X, self.qlo_coef_) - self.qhat_
            hi = _ridge_predict(X, self.qhi_coef_) + self.qhat_
            return np.minimum(lo, hi), np.maximum(lo, hi)
        if self.variant == "jackknife_plus":
            preds = _augment(X) @ self.loo_coefs_.T        # (n_test, n)
            lo_vals = preds - self.resid_loo_[None, :]
            hi_vals = preds + self.resid_loo_[None, :]
            lo = _indexed_quantile(lo_vals.T, alpha, axis=0)
            hi = _indexed_quantile(hi_vals.T, 1.0 - alpha, axis=0)
            return np.asarray(lo), np.asarray(hi)
        if self.variant == "cv_plus":
            fold_preds = _augment(X) @ self.fold_coefs_.T  # (n_test, K)
            preds = fold_preds[:, self.fold_id_].T         # (n, n_test)
            lo = _indexed_quantile(
                preds - self.resid_oof_[:, None], alpha, axis=0
            )
            hi = _indexed_quantile(
                preds + self.resid_oof_[:, None], 1.0 - alpha, axis=0
            )
            return np.asarray(lo), np.asarray(hi)
        return self._full_interval(X)  # variant == "full"

    def _mondrian_interval(self, X, groups):
        if groups is None:
            raise ValueError("mondrian needs a groups array in predict_interval")
        groups = np.asarray(groups)
        if groups.shape != (X.shape[0],):
            raise ValueError("groups must have shape (n_test,)")
        centre = self.predict(X)
        half = np.array(
            [self.qhat_by_group_.get(g, self.qhat_) for g in groups]
        )
        return centre - half, centre + half

    def _full_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xtr, ytr = self.X_train_, self.y_train_
        n = Xtr.shape[0]
        k = min(max(int(np.ceil((n + 1) * (1.0 - self.alpha))), 1), n + 1)
        span = float(ytr.max() - ytr.min()) or 1.0
        grid = np.linspace(
            ytr.min() - 0.5 * span, ytr.max() + 0.5 * span, self.full_grid
        )
        lower = np.empty(X.shape[0])
        upper = np.empty(X.shape[0])
        centre = self.predict(X)
        for j in range(X.shape[0]):
            accepted = []
            for cand in grid:
                Xa = np.vstack([Xtr, X[j]])
                ya = np.concatenate([ytr, [cand]])
                coef = _ridge_fit(Xa, ya, self.ridge)
                scores = np.abs(ya - _ridge_predict(Xa, coef))
                thresh = np.sort(scores)[k - 1]
                if scores[-1] <= thresh:
                    accepted.append(cand)
            if accepted:
                lower[j], upper[j] = accepted[0], accepted[-1]
            else:
                lower[j], upper[j] = centre[j] - span, centre[j] + span
        return lower, upper


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _gen(
    rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rng.uniform(0.0, 3.0, size=n)
    group = (x > 1.5).astype(int)
    sigma = 0.25 + 0.25 * x + 0.5 * group
    y = 1.0 + 2.0 * x + sigma * rng.normal(size=n)
    return x.reshape(-1, 1), y, group


def _coverage(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def main() -> None:
    alpha = 0.1

    # --- split conformal: marginal coverage over repeated trials ---
    trials, tot, hit = 200, 0, 0
    for t in range(trials):
        rng = np.random.default_rng(1000 + t)
        X, y, _g = _gen(rng, 200)
        model = Conformal("split", alpha, seed=t).fit(X, y)
        Xte, yte, _ = _gen(np.random.default_rng(5000 + t), 200)
        lo, hi = model.predict_interval(Xte)
        hit += int(np.sum((yte >= lo) & (yte <= hi)))
        tot += yte.size
    cov_split = hit / tot
    assert abs(cov_split - 0.9) <= 0.03, cov_split
    print(f"conformal: split coverage {cov_split:.3f} over {trials} trials "
          f"(nominal 0.900)")

    # --- mondrian: per-group coverage where pooled split fails ---
    trials_m, hits_m, tots_m = 100, {0: 0, 1: 0}, {0: 0, 1: 0}
    hits_s, tots_s = {0: 0, 1: 0}, {0: 0, 1: 0}
    for t in range(trials_m):
        rng = np.random.default_rng(2000 + t)
        X, y, g = _gen(rng, 300)
        test_rng = np.random.default_rng(6000 + t)
        Xte, yte, gte = _gen(test_rng, 300)
        mond = Conformal("mondrian", alpha, seed=t).fit(X, y, g)
        lo, hi = mond.predict_interval(Xte, gte)
        plain = Conformal("split", alpha, seed=t).fit(X, y)
        lo_s, hi_s = plain.predict_interval(Xte)
        for gv in (0, 1):
            m = gte == gv
            hits_m[gv] += int(np.sum((yte[m] >= lo[m]) & (yte[m] <= hi[m])))
            tots_m[gv] += int(m.sum())
            hits_s[gv] += int(np.sum((yte[m] >= lo_s[m]) & (yte[m] <= hi_s[m])))
            tots_s[gv] += int(m.sum())
    cov_m = {g: hits_m[g] / tots_m[g] for g in (0, 1)}
    cov_s = {g: hits_s[g] / tots_s[g] for g in (0, 1)}
    for gv in (0, 1):
        assert abs(cov_m[gv] - 0.9) <= 0.04, (gv, cov_m[gv])
    print(f"conformal: mondrian coverage g0 {cov_m[0]:.3f} g1 {cov_m[1]:.3f} "
          f"vs pooled split g0 {cov_s[0]:.3f} g1 {cov_s[1]:.3f}")

    # --- one large fit: every variant's interval on the same test set ---
    rng = np.random.default_rng(0)
    X, y, g = _gen(rng, 400)
    Xte, yte, gte = _gen(np.random.default_rng(7), 1000)
    widths: dict[str, float] = {}
    for variant in VARIANTS:
        model = Conformal(variant, alpha, seed=0)
        if variant == "mondrian":
            model.fit(X, y, g)
            lo, hi = model.predict_interval(Xte, gte)
        elif variant == "full":
            model = Conformal(variant, alpha, seed=0, full_grid=61)
            model.fit(X, y)
            lo, hi = model.predict_interval(Xte[:16])
            widths[variant] = float(np.mean(hi - lo))
            print(f"conformal: {variant:24s} width {widths[variant]:.3f} "
                  f"coverage(16 pts) {_coverage(lo, hi, yte[:16]):.3f}")
            continue
        else:
            model.fit(X, y)
            lo, hi = model.predict_interval(Xte)
        widths[variant] = float(np.mean(hi - lo))
        cov = _coverage(lo, hi, yte)
        print(f"conformal: {variant:24s} width {widths[variant]:.3f} "
              f"coverage {cov:.3f}")
        if variant in ("split", "adaptive", "conformalized_quantile",
                       "mondrian"):
            assert abs(cov - 0.9) <= 0.05, (variant, cov)
        if variant in ("jackknife_plus", "cv_plus"):
            assert 0.78 <= cov <= 0.99, (variant, cov)
    base = widths["split"]
    for variant in ("jackknife_plus", "cv_plus", "adaptive",
                    "conformalized_quantile", "mondrian", "full"):
        ratio = widths[variant] / base
        assert 0.6 <= ratio <= 1.8, (variant, ratio)

    # --- adaptive widths grow with the noise scale sigma(x) ---
    model = Conformal("adaptive", alpha, seed=0).fit(X, y)
    grid = np.array([[0.1], [2.9]])
    lo, hi = model.predict_interval(grid)
    ratio_adapt = float((hi[1] - lo[1]) / (hi[0] - lo[0]))
    assert ratio_adapt > 1.8, ratio_adapt
    print(f"conformal: adaptive width ratio x=2.9 vs x=0.1 is {ratio_adapt:.2f}")

    # --- cqr widths grow with sigma(x) too ---
    probe = np.array([[0.1], [2.9]])
    cqr = Conformal("conformalized_quantile", alpha, seed=0).fit(X, y)
    lo, hi = cqr.predict_interval(probe)
    ratio_cqr = float((hi[1] - lo[1]) / (hi[0] - lo[0]))
    assert ratio_cqr > 1.5 and np.all(hi >= lo), ratio_cqr
    print(f"conformal: cqr width ratio x=2.9 vs x=0.1 is {ratio_cqr:.2f}")

    # --- jackknife+ refits: interval contains the point prediction ---
    jk = Conformal("jackknife_plus", alpha, seed=0).fit(X, y)
    lo, hi = jk.predict_interval(Xte[:50])
    centre = jk.predict(Xte[:50])
    assert np.all(hi >= lo)
    frac_centre = float(np.mean((centre >= lo) & (centre <= hi)))
    assert frac_centre >= 0.9, frac_centre
    print(f"conformal: jackknife+ contains point prediction for "
          f"{frac_centre:.2f} of 50 test points")

    # --- determinism and validation ---
    again = Conformal("split", alpha, seed=3).fit(X, y)
    lo1, hi1 = again.predict_interval(Xte[:10])
    third = Conformal("split", alpha, seed=3).fit(X, y)
    lo2, hi2 = third.predict_interval(Xte[:10])
    assert np.array_equal(lo1, lo2) and np.array_equal(hi1, hi2)
    refused = 0
    bad_calls = [
        lambda: Conformal(variant="unknown"),
        lambda: Conformal(alpha=0.0),
        lambda: Conformal(alpha=0.6),
        lambda: Conformal(seed=-1),
        lambda: Conformal(cal_fraction=1.5),
        lambda: Conformal("split").fit(X[:5], y[:5]),
        lambda: Conformal("split").fit(X, y[:-1]),
        lambda: Conformal("split").fit(X.ravel(), y),
        lambda: Conformal("mondrian").fit(X, y),
        lambda: Conformal("mondrian", n_folds=1).fit(X, y, g),
        lambda: Conformal("split").predict(Xte),
        lambda: jk.predict_interval(Xte[:, :1].repeat(2, axis=1)),
    ]
    # mondrian with n_folds=1 is legal (n_folds only guards cv_plus) so drop it
    bad_calls[9] = lambda: Conformal("cv_plus", n_folds=1).fit(X, y)
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"conformal: deterministic refit and {refused}/{len(bad_calls)} "
          f"malformed calls refused")

    print("conformal demo passed")


if __name__ == "__main__":
    main()
