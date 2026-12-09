"""Meta-learners — S, T, X, R and DR learners for heterogeneous effects.

Chapter:   21-causality
Companion: meta_learners.md
Tier 2 · 6 variants: s_learner, t_learner, x_learner, r_learner,
dr_learner, causal_ml
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "s_learner",
    "t_learner",
    "x_learner",
    "r_learner",
    "dr_learner",
    "causal_ml",
)


def _check(x, t, y):
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or t_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x must be 2-D, treatment and outcome 1-D")
    if not (len(x_arr) == len(t_arr) == len(y_arr)) or len(t_arr) < 40:
        raise ValueError("x, treatment, outcome must align, n >= 40")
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


def _basis(x, centre, scale) -> np.ndarray:
    z = (x - centre) / scale
    return np.column_stack([np.ones(len(z)), z, np.clip(z**2, 0.0, 25.0)])


def _ridge(design, target, lam: float = 1.0) -> np.ndarray:
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def _fit_logistic(design, target, steps: int = 250) -> np.ndarray:
    coef = np.zeros(design.shape[1])
    for _ in range(steps):
        grad = design.T @ (_sigmoid(design @ coef) - target) / len(target)
        grad[1:] += 1e-4 * coef[1:]
        coef -= 0.5 * grad
    return coef


class MetaLearner:
    """Meta-learners for the conditional average treatment effect.

    Parameters
    ----------
    variant : one of VARIANTS
        `s_learner` fits one outcome model in (x, t) and contrasts arms.
        `t_learner` fits a model per arm. `x_learner` imputes pseudo
        effects per arm, regresses each, and blends by the propensity.
        `r_learner` minimises the Robinson residual loss directly.
        `dr_learner` regresses cross-fitted doubly robust pseudo-outcomes
        on x. `causal_ml` is the same cross-fitted DR pipeline with the
        fold count and nuisance refitting exposed as the general recipe.
    n_folds : int, default 5
        Folds for cross-fitted variants (`dr_learner`, `causal_ml`).
    seed : int, default 0
        Seed for fold permutations.

    Notes
    -----
    Base learners are ridge regressions (and a logistic propensity) on
    the basis [1, x, x^2] of standardised covariates. `fit(x, t, y)`
    takes (n, d), (n,), (n,). `predict_cate(x)` returns (m,);
    `effect_` is the mean CATE over the training sample.
    """

    def __init__(self, variant: str = "t_learner", *, n_folds: int = 5, seed: int = 0):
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
        self._centre: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._tau_coef: np.ndarray | None = None
        self._mode: str | None = None
        self._models: dict[str, np.ndarray] = {}
        self._tau1: np.ndarray | None = None
        self._tau0: np.ndarray | None = None
        self._e_coef: np.ndarray | None = None

    # -- nuisance helpers -------------------------------------------------- #
    def _phi(self, x) -> np.ndarray:
        return _basis(x, self._centre, self._scale)

    def _propensity(self, x) -> np.ndarray:
        if self._e_coef is None:
            raise RuntimeError("propensity model is not fitted")
        return np.clip(_sigmoid(self._phi(x) @ self._e_coef), 0.02, 0.98)

    def _arm_models(self, phi, t, y):
        mu1 = _ridge(phi[t == 1.0], y[t == 1.0])
        mu0 = _ridge(phi[t == 0.0], y[t == 0.0])
        return mu1, mu0

    # -- variant fits ------------------------------------------------------ #
    def fit(self, x, treatment, outcome) -> MetaLearner:
        """Fit the meta-learner. Shapes: x (n, d), treatment (n,), y (n,)."""
        x_arr, t, y = _check(x, treatment, outcome)
        self._centre = x_arr.mean(axis=0)
        raw_scale = x_arr.std(axis=0)
        self._scale = np.where(raw_scale > 0, raw_scale, 1.0)
        phi = self._phi(x_arr)
        self._models = {}
        self._tau_coef = self._tau1 = self._tau0 = self._e_coef = None

        if self.variant == "s_learner":
            design = np.column_stack([phi, t, phi[:, 1:] * t[:, None]])
            coef = _ridge(design, y)
            self._models["s"] = coef
            self._mode = "s"
        elif self.variant == "t_learner":
            mu1, mu0 = self._arm_models(phi, t, y)
            self._models["mu1"], self._models["mu0"] = mu1, mu0
            self._mode = "t"
        elif self.variant == "x_learner":
            mu1, mu0 = self._arm_models(phi, t, y)
            self._models["mu1"], self._models["mu0"] = mu1, mu0
            self._e_coef = _fit_logistic(phi, t)
            e = self._propensity(x_arr)
            pseudo1 = y[t == 1.0] - phi[t == 1.0] @ mu0
            pseudo0 = phi[t == 0.0] @ mu1 - y[t == 0.0]
            self._tau1 = _ridge(phi[t == 1.0], pseudo1)
            self._tau0 = _ridge(phi[t == 0.0], pseudo0)
            self._mode = "x"
            _ = e
        elif self.variant == "r_learner":
            self._e_coef = _fit_logistic(phi, t)
            e = self._propensity(x_arr)
            m_coef = _ridge(phi, y)
            y_tilde = y - phi @ m_coef
            w_tilde = t - e
            design = phi * w_tilde[:, None]
            self._tau_coef = _ridge(design, y_tilde)
            self._mode = "tau"
        else:  # dr_learner, causal_ml: cross-fitted DR pseudo-outcomes
            pseudo = self._cross_fitted_pseudo(x_arr, t, y)
            self._tau_coef = _ridge(phi, pseudo)
            self._mode = "tau"
        self.effect_ = float(self.predict_cate(x_arr).mean())
        return self

    def _cross_fitted_pseudo(self, x, t, y) -> np.ndarray:
        n = len(t)
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(n)
        fold_id = np.empty(n, dtype=int)
        fold_id[order] = np.arange(n) % self.n_folds
        pseudo = np.empty(n)
        for fold in range(self.n_folds):
            test = fold_id == fold
            train = ~test
            centre = x[train].mean(axis=0)
            scale_raw = x[train].std(axis=0)
            scale = np.where(scale_raw > 0, scale_raw, 1.0)
            phi_tr = _basis(x[train], centre, scale)
            phi_te = _basis(x[test], centre, scale)
            e_coef = _fit_logistic(phi_tr, t[train])
            e = np.clip(_sigmoid(phi_te @ e_coef), 0.02, 0.98)
            mu1 = _ridge(phi_tr[t[train] == 1.0], y[train][t[train] == 1.0])
            mu0 = _ridge(phi_tr[t[train] == 0.0], y[train][t[train] == 0.0])
            score1 = phi_te @ mu1 + t[test] * (y[test] - phi_te @ mu1) / e
            score0 = phi_te @ mu0
            score0 = score0 + (1.0 - t[test]) * (y[test] - phi_te @ mu0) / (1 - e)
            pseudo[test] = score1 - score0
        return pseudo

    def predict_cate(self, x) -> np.ndarray:
        """CATE at new covariates. (m, d) -> (m,)."""
        if self._centre is None or self._mode is None:
            raise RuntimeError("call fit before predict_cate")
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] != len(self._centre):
            raise ValueError("x has the wrong number of columns")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must contain only finite values")
        phi = self._phi(arr)
        if self._mode == "tau":
            return phi @ self._tau_coef
        if self._mode == "t":
            return phi @ (self._models["mu1"] - self._models["mu0"])
        if self._mode == "x":
            e = self._propensity(arr)
            tau1 = phi @ self._tau1
            tau0 = phi @ self._tau0
            return e * tau0 + (1.0 - e) * tau1
        # s_learner: contrast the t=1 and t=0 designs.
        coef = self._models["s"]
        base = np.column_stack([phi, np.zeros(len(phi)),
                                np.zeros((len(phi), phi.shape[1] - 1))])
        treated = np.column_stack([phi, np.ones(len(phi)), phi[:, 1:]])
        return treated @ coef - base @ coef

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(13)
    n = 8000
    x = rng.normal(size=(n, 3))
    tau_true = 1.0 + 2.0 * x[:, 0]
    logit = -0.2 + 0.6 * x[:, 0] + 0.3 * x[:, 1]
    prob = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.random(n) < prob).astype(float)
    y0 = 0.5 + x[:, 0] - x[:, 1] + 0.5 * x[:, 2] ** 2
    y = y0 + t * tau_true + rng.normal(scale=0.7, size=n)
    print("== meta-learners: CATE(x) = 1 + 2 x1, ATE 1.000 ==")
    probe = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    results = {}
    for variant in VARIANTS:
        model = MetaLearner(variant=variant).fit(x, t, y)
        cate = model.predict_cate(probe)
        results[variant] = model
        print(f"  {variant:12s} ATE {model.effect_:.3f}  "
              f"CATE(0) {cate[0]:.3f}  CATE(1) {cate[1]:.3f}  "
              f"CATE(-1) {cate[2]:.3f}  (true 1.000 / 3.000 / -1.000)")
    for variant in ("t_learner", "x_learner", "r_learner",
                    "dr_learner", "causal_ml"):
        assert abs(results[variant].effect_ - 1.0) < 0.25, variant
        cate = results[variant].predict_cate(probe)
        assert abs(cate[0] - 1.0) < 0.35, variant
        assert abs(cate[1] - 3.0) < 0.55, variant
    s_cate = results["s_learner"].predict_cate(probe)
    assert abs(s_cate[0] - 1.0) < 0.45
    assert s_cate[1] > s_cate[0] > s_cate[2]
    repeat = MetaLearner(variant="dr_learner").fit(x, t, y)
    assert repeat.effect_ == results["dr_learner"].effect_

    refused = 0
    bad_calls = [
        lambda: MetaLearner(variant="u_learner"),
        lambda: MetaLearner(n_folds=1),
        lambda: MetaLearner(seed=-2),
        lambda: MetaLearner().fit(x[:20], t[:20], y[:20]),
        lambda: MetaLearner().fit(x, t[:5], y),
        lambda: MetaLearner().fit(x, np.full(n, 7.0), y),
        lambda: MetaLearner().predict_cate(probe),
        lambda: results["t_learner"].predict_cate(x[:, :2]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("meta_learners demo passed")


if __name__ == "__main__":
    main()
