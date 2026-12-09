"""Doubly robust estimation — AIPW, TMLE and cross-fitted DML.

Chapter:   21-causality
Companion: doubly_robust.md
Tier 2 · 5 variants: aipw, tmle, dml, cross_fitting, orthogonal_scores
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("aipw", "tmle", "dml", "cross_fitting", "orthogonal_scores")


def _check(x, t, y):
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or t_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x must be 2-D, treatment and outcome 1-D")
    if not (len(x_arr) == len(t_arr) == len(y_arr)) or len(t_arr) < 50:
        raise ValueError("x, treatment, outcome must align, n >= 50")
    for arr in (x_arr, t_arr, y_arr):
        if not np.all(np.isfinite(arr)):
            raise ValueError("inputs must contain only finite values")
    if not np.all(np.isin(t_arr, (0.0, 1.0))):
        raise ValueError("treatment must contain only 0 and 1")
    if (t_arr == 1.0).sum() < 10 or (t_arr == 0.0).sum() < 10:
        raise ValueError("each arm needs at least 10 units")
    return x_arr, t_arr, y_arr


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    pos = values >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-values[pos]))
    expv = np.exp(values[~pos])
    out[~pos] = expv / (1.0 + expv)
    return out


def _basis(x: np.ndarray, centre: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = (x - centre) / scale
    return np.column_stack([np.ones(len(z)), z, np.clip(z**2, 0.0, 25.0)])


def _ridge(design: np.ndarray, target: np.ndarray, lam: float = 1.0) -> np.ndarray:
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def _fit_logistic(design, target, steps: int = 250, lr: float = 0.5):
    coef = np.zeros(design.shape[1])
    for _ in range(steps):
        grad = design.T @ (_sigmoid(design @ coef) - target) / len(target)
        grad[1:] += 1e-4 * coef[1:]
        coef -= lr * grad
    return coef


def _fit_nuisances(x, t, y):
    centre = x.mean(axis=0)
    scale = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
    phi = _basis(x, centre, scale)
    ps_coef = _fit_logistic(phi, t)
    mu1 = _ridge(phi[t == 1.0], y[t == 1.0])
    mu0 = _ridge(phi[t == 0.0], y[t == 0.0])
    return centre, scale, ps_coef, mu1, mu0


def _predict_nuisances(model, x):
    centre, scale, ps_coef, mu1_coef, mu0_coef = model
    phi = _basis(x, centre, scale)
    e = np.clip(_sigmoid(phi @ ps_coef), 0.02, 0.98)
    return e, phi @ mu1_coef, phi @ mu0_coef


def _aipw_scores(t, y, e, mu1, mu0) -> np.ndarray:
    score1 = mu1 + t * (y - mu1) / e
    score0 = mu0 + (1.0 - t) * (y - mu0) / (1.0 - e)
    return score1 - score0


def _tmle_effect(t, y, e, mu1, mu0) -> float:
    """One-step targeted update of scaled outcome regressions."""
    lo, hi = float(y.min()), float(y.max())
    span = max(hi - lo, 1e-12)
    y_scaled = (y - lo) / span
    q_obs = np.where(t == 1.0, mu1, mu0)
    q_obs = np.clip((q_obs - lo) / span, 1e-4, 1.0 - 1e-4)
    clever = t / e - (1.0 - t) / (1.0 - e)
    logit_q = np.log(q_obs / (1.0 - q_obs))
    eps = 0.0
    for _ in range(20):
        q_eps = _sigmoid(logit_q + eps * clever)
        grad = float(np.sum(clever * (y_scaled - q_eps)))
        hess = float(-np.sum(clever**2 * q_eps * (1.0 - q_eps)))
        if abs(hess) < 1e-12:
            break
        step = float(np.clip(-grad / hess, -1.0, 1.0))
        eps += step
        if abs(step) < 1e-8:
            break
    q1 = np.clip((mu1 - lo) / span, 1e-4, 1.0 - 1e-4)
    q0 = np.clip((mu0 - lo) / span, 1e-4, 1.0 - 1e-4)
    star1 = _sigmoid(np.log(q1 / (1 - q1)) + eps / e)
    star0 = _sigmoid(np.log(q0 / (1 - q0)) - eps / (1.0 - e))
    return float((star1.mean() - star0.mean()) * span)


class DoublyRobust:
    """Doubly robust ATE estimation with ridge/logistic nuisances.

    Parameters
    ----------
    variant : one of VARIANTS
        `aipw` fits nuisances once on all data. `tmle` adds the targeted
        fluctuation step. `dml` is cross-fitted AIPW with K folds.
        `cross_fitting` exposes the fold assignments and cross-fitted
        scores for the same estimator. `orthogonal_scores` returns the
        Neyman-orthogonal AIPW scores (cross-fitted) whose mean is the
        estimate; its standard error is their empirical scale.
    n_folds : int, default 5
        Folds for `dml`, `cross_fitting` and `orthogonal_scores`.
    seed : int, default 0
        Seed for the fold permutation; fitting is otherwise exact.

    Notes
    -----
    `fit(x, treatment, outcome)` takes (n, d), (n,), (n,). Nuisances use
    the basis [1, x, x^2] on standardised covariates: logistic for the
    propensity, per-arm ridge for the outcome regressions. Attributes:
    `effect_`, `standard_error_`, `scores_`, `propensity_`, `mu1_`,
    `mu0_`, `fold_id_` (cross-fitted variants only, else None).
    """

    def __init__(self, variant: str = "aipw", *, n_folds: int = 5, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(n_folds, (int, np.integer)) or n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.n_folds = int(n_folds)
        self.seed = int(seed)
        self.effect_: float | None = None
        self.standard_error_: float | None = None
        self.scores_: np.ndarray | None = None
        self.propensity_: np.ndarray | None = None
        self.mu1_: np.ndarray | None = None
        self.mu0_: np.ndarray | None = None
        self.fold_id_: np.ndarray | None = None

    def _cross_fitted(self, x, t, y):
        n = len(t)
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(n)
        fold_id = np.empty(n, dtype=int)
        fold_id[order] = np.arange(n) % self.n_folds
        self.fold_id_ = fold_id
        e_all = np.empty(n)
        mu1_all = np.empty(n)
        mu0_all = np.empty(n)
        for fold in range(self.n_folds):
            test = fold_id == fold
            train = ~test
            model = _fit_nuisances(x[train], t[train], y[train])
            e, mu1, mu0 = _predict_nuisances(model, x[test])
            e_all[test], mu1_all[test], mu0_all[test] = e, mu1, mu0
        return e_all, mu1_all, mu0_all

    def fit(self, x, treatment, outcome) -> DoublyRobust:
        """Fit nuisances and the chosen estimator. (n, d), (n,), (n,)."""
        x_arr, t, y = _check(x, treatment, outcome)
        self.fold_id_ = None
        if self.variant in ("dml", "cross_fitting", "orthogonal_scores"):
            e, mu1, mu0 = self._cross_fitted(x_arr, t, y)
        else:
            model = _fit_nuisances(x_arr, t, y)
            e, mu1, mu0 = _predict_nuisances(model, x_arr)
        self.propensity_, self.mu1_, self.mu0_ = e, mu1, mu0
        self.scores_ = _aipw_scores(t, y, e, mu1, mu0)
        if self.variant == "tmle":
            self.effect_ = _tmle_effect(t, y, e, mu1, mu0)
        else:
            self.effect_ = float(self.scores_.mean())
        centred = self.scores_ - self.scores_.mean()
        self.standard_error_ = float(centred.std(ddof=1) / np.sqrt(len(t)))
        return self

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(9)
    n = 6000
    x = rng.normal(size=(n, 3))
    logit = -0.2 + 0.8 * x[:, 0] - 0.5 * x[:, 1]
    prob = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.random(n) < prob).astype(float)
    mu0_true = 1.0 + x[:, 0] + 0.7 * x[:, 1] ** 2 - 0.5 * x[:, 2]
    y = mu0_true + 2.0 * t + rng.normal(scale=0.8, size=n)
    naive = float(y[t == 1.0].mean() - y[t == 0.0].mean())
    print("== doubly robust: true ATE 2.000 ==")
    print(f"  naive difference in means: {naive:.3f}")
    results = {}
    for variant in VARIANTS:
        model = DoublyRobust(variant=variant).fit(x, t, y)
        results[variant] = model
        print(f"  {variant:19s} effect {model.effect_:.3f} "
              f"(SE {model.standard_error_:.3f})")
    for variant in VARIANTS:
        assert abs(results[variant].effect_ - 2.0) < 0.20, variant
    assert results["dml"].fold_id_ is not None
    assert results["cross_fitting"].scores_.shape == (n,)
    assert abs(results["orthogonal_scores"].effect_
               - float(results["orthogonal_scores"].scores_.mean())) < 1e-12
    repeat = DoublyRobust(variant="dml").fit(x, t, y)
    assert repeat.effect_ == results["dml"].effect_
    other_seed = DoublyRobust(variant="dml", seed=1).fit(x, t, y)
    assert other_seed.effect_ != results["dml"].effect_

    refused = 0
    bad_calls = [
        lambda: DoublyRobust(variant="ipw"),
        lambda: DoublyRobust(n_folds=1),
        lambda: DoublyRobust(seed=-1),
        lambda: DoublyRobust().fit(x[:20], t[:20], y[:20]),
        lambda: DoublyRobust().fit(x, t[:10], y),
        lambda: DoublyRobust().fit(x, np.full(n, 3.0), y),
        lambda: DoublyRobust().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("doubly_robust demo passed")


if __name__ == "__main__":
    main()
