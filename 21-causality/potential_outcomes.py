"""Potential outcomes — ATE, ATT, CATE and the designs that identify them.

Chapter:   21-causality
Companion: potential_outcomes.md
Tier 1 · 6 variants: ate, att, cate, sate, randomized, observational
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ate", "att", "cate", "sate", "randomized", "observational")


def _as_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size < 4:
        raise ValueError(f"{name} needs at least 4 observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_2d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _ridge_fit(design: np.ndarray, target: np.ndarray, lam: float) -> np.ndarray:
    """Ridge with an unpenalised intercept column at position 0."""
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    system = design.T @ design + penalty
    return np.linalg.solve(system, design.T @ target)


def _design(covariates: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(covariates)), covariates])


def diff_in_means(treatment: np.ndarray, outcome: np.ndarray) -> float:
    """Difference in sample means between arms. Shapes: (n,), (n,) -> float."""
    treated = outcome[treatment == 1.0]
    control = outcome[treatment == 0.0]
    return float(treated.mean() - control.mean())


class PotentialOutcomes:
    """Estimate an average effect from potential-outcomes data.

    Parameters
    ----------
    variant : one of VARIANTS
        `ate`, `att` and `cate` use per-arm linear outcome regression
        (g-computation); they differ only in the population averaged over.
        `sate` needs both potential outcomes per unit (`y0`, `y1`) and
        averages their realised difference. `randomized` is the
        difference in means with the Neyman standard error; no covariates
        are needed or used. `observational` is the treatment coefficient
        in a linear regression of outcome on treatment and covariates.
    ridge : float, default 1e-6
        Ridge penalty for the outcome regressions (intercept unpenalised).

    Notes
    -----
    `fit(treatment, outcome, covariates=None, y0=None, y1=None)` takes
    `treatment`, `outcome` of shape (n,) and `covariates` of shape (n, d)
    or (n,). After fitting, `effect_` holds the scalar estimate and
    `predict_cate(covariates)` returns shape (m,) for new covariates.
    """

    def __init__(self, variant: str = "ate", *, ridge: float = 1e-6) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(ridge, bool) or not np.isfinite(float(ridge)) or ridge < 0:
            raise ValueError("ridge must be a non-negative number")
        self.variant = variant
        self.ridge = float(ridge)
        self.effect_: float | None = None
        self.standard_error_: float | None = None
        self._coef1: np.ndarray | None = None
        self._coef0: np.ndarray | None = None
        self._ols_coef: np.ndarray | None = None
        self._individual: np.ndarray | None = None

    def fit(
        self,
        treatment,
        outcome,
        covariates=None,
        y0=None,
        y1=None,
    ) -> PotentialOutcomes:
        """Fit on (n,) treatment/outcome and optional (n, d) covariates."""
        t = _as_1d(treatment, "treatment")
        y = _as_1d(outcome, "outcome")
        if len(t) != len(y):
            raise ValueError("treatment and outcome must have the same length")
        if not np.all(np.isin(t, (0.0, 1.0))):
            raise ValueError("treatment must contain only 0 and 1")
        n_treated = int((t == 1.0).sum())
        n_control = int((t == 0.0).sum())
        if n_treated < 2 or n_control < 2:
            raise ValueError("both treatment arms need at least 2 units")
        x = None if covariates is None else _as_2d(covariates, "covariates")
        if x is not None and len(x) != len(t):
            raise ValueError("covariates must have one row per observation")
        self._coef1 = self._coef0 = self._ols_coef = self._individual = None

        if self.variant == "sate":
            if y0 is None or y1 is None:
                raise ValueError("sate needs both potential outcomes y0 and y1")
            pot0 = _as_1d(y0, "y0")
            pot1 = _as_1d(y1, "y1")
            if len(pot0) != len(t) or len(pot1) != len(t):
                raise ValueError("y0 and y1 must match treatment in length")
            self._individual = pot1 - pot0
            self.effect_ = float(self._individual.mean())
            self.standard_error_ = float(
                self._individual.std(ddof=1) / np.sqrt(len(t))
            )
            return self

        if (y0 is None) != (y1 is None):
            raise ValueError("y0 and y1 must be supplied together")

        if self.variant == "randomized":
            self.effect_ = diff_in_means(t, y)
            var1 = y[t == 1.0].var(ddof=1)
            var0 = y[t == 0.0].var(ddof=1)
            self.standard_error_ = float(
                np.sqrt(var1 / n_treated + var0 / n_control)
            )
            return self

        if self.variant == "observational":
            if x is None:
                raise ValueError("observational needs covariates to adjust for")
            design = np.column_stack([np.ones(len(t)), t, x])
            self._ols_coef = _ridge_fit(design, y, self.ridge)
            self.effect_ = float(self._ols_coef[1])
            resid = y - design @ self._ols_coef
            dof = max(len(t) - design.shape[1], 1)
            sigma2 = float(resid @ resid / dof)
            gram_inv = np.linalg.inv(design.T @ design)
            self.standard_error_ = float(np.sqrt(sigma2 * gram_inv[1, 1]))
            return self

        # ate / att / cate: g-computation with per-arm outcome regressions.
        if x is None:
            if self.variant in ("att", "cate") and self.variant == "cate":
                raise ValueError("cate needs covariates")
            self.effect_ = diff_in_means(t, y)
            if self.variant == "att":
                self.effect_ = float(y[t == 1.0].mean() - y[t == 0.0].mean())
            self.standard_error_ = float(
                np.sqrt(
                    y[t == 1.0].var(ddof=1) / n_treated
                    + y[t == 0.0].var(ddof=1) / n_control
                )
            )
            return self
        full = _design(x)
        self._coef1 = _ridge_fit(full[t == 1.0], y[t == 1.0], self.ridge)
        self._coef0 = _ridge_fit(full[t == 0.0], y[t == 0.0], self.ridge)
        cate = self._cate_from_models(x)
        if self.variant == "att":
            self.effect_ = float(cate[t == 1.0].mean())
        else:
            self.effect_ = float(cate.mean())
        self.standard_error_ = float(cate.std(ddof=1) / np.sqrt(len(t)))
        return self

    def _cate_from_models(self, x: np.ndarray) -> np.ndarray:
        design = _design(x)
        return design @ (self._coef1 - self._coef0)

    def predict_cate(self, covariates) -> np.ndarray:
        """Conditional average treatment effect. (m, d) -> (m,)."""
        if self._individual is not None:
            raise ValueError("sate effects are unit-specific, not a model")
        if self._coef1 is None or self._coef0 is None:
            if self._ols_coef is not None:
                raise ValueError(
                    "observational fit has no cate model; refit with cate"
                )
            raise RuntimeError("call fit before predict_cate")
        x = _as_2d(covariates, "covariates")
        return self._cate_from_models(x)

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(11)
    n = 6000
    x = rng.normal(size=(n, 2))
    tau = 1.0 + 1.5 * x[:, 0]
    y0 = 0.5 + x[:, 0] - 0.5 * x[:, 1] + rng.normal(scale=0.7, size=n)
    y1 = y0 + tau

    print("== potential outcomes: true ATE 1.000, CATE(x) = 1 + 1.5 x1 ==")
    logit = -0.2 + 0.8 * x[:, 0] - 0.5 * x[:, 1]
    prob = 1.0 / (1.0 + np.exp(-logit))
    t_obs = (rng.random(n) < prob).astype(float)
    y_obs = np.where(t_obs == 1.0, y1, y0)
    naive = diff_in_means(t_obs, y_obs)
    print(f"  confounded sample: naive difference in means {naive:.3f}")

    models = {}
    for variant in ("ate", "att", "cate", "observational"):
        model = PotentialOutcomes(variant=variant).fit(t_obs, y_obs, x)
        models[variant] = model
        label = "true ATE" if variant != "att" else "sample ATT target"
        print(f"  {variant:15s} effect {model.effect_:.3f} ({label})")
    true_att = float(tau[t_obs == 1.0].mean())
    print(f"  sample ATT (known potentials, treated units): {true_att:.3f}")
    assert abs(models["ate"].effect_ - 1.0) < 0.12
    assert abs(models["observational"].effect_ - 1.0) < 0.12
    assert abs(models["att"].effect_ - true_att) < 0.15
    cate_model = models["cate"]
    at_zero = float(cate_model.predict_cate(np.array([[0.0, 0.0]]))[0])
    at_one = float(cate_model.predict_cate(np.array([[1.0, 0.0]]))[0])
    print(f"  cate at x=(0,0): {at_zero:.3f} (true 1.000); "
          f"at x=(1,0): {at_one:.3f} (true 2.500)")
    assert abs(at_zero - 1.0) < 0.18 and abs(at_one - 2.5) < 0.22

    t_rct = (rng.random(n) < 0.5).astype(float)
    y_rct = np.where(t_rct == 1.0, y1, y0)
    rct = PotentialOutcomes(variant="randomized").fit(t_rct, y_rct)
    print(f"  randomized: effect {rct.effect_:.3f}, "
          f"Neyman SE {rct.standard_error_:.3f}")
    assert abs(rct.effect_ - 1.0) < 0.12
    assert 0.01 < rct.standard_error_ < 0.08

    sate = PotentialOutcomes(variant="sate").fit(t_obs, y_obs, x, y0=y0, y1=y1)
    print(f"  sate (both potentials known): {sate.effect_:.3f} "
          f"(sample truth {tau.mean():.3f})")
    assert abs(sate.effect_ - float(tau.mean())) < 1e-9

    again = PotentialOutcomes(variant="ate").fit(t_obs, y_obs, x)
    assert again.effect_ == models["ate"].effect_

    refused = 0
    bad_calls = [
        lambda: PotentialOutcomes(variant="l ate"),
        lambda: PotentialOutcomes(ridge=-1.0),
        lambda: PotentialOutcomes().fit(t_obs[:10], y_obs[:9]),
        lambda: PotentialOutcomes().fit(
            np.array([0.0, 2.0, 1.0, 0.0]), y_obs[:4]
        ),
        lambda: PotentialOutcomes(variant="sate").fit(t_obs, y_obs, x),
        lambda: PotentialOutcomes(variant="observational").fit(t_obs, y_obs),
        lambda: PotentialOutcomes(variant="cate").fit(t_obs, y_obs),
        lambda: PotentialOutcomes().fit(t_obs, y_obs, x, y0=y0),
        lambda: PotentialOutcomes().predict_cate(x),
        lambda: sate.predict_cate(x),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("potential_outcomes demo passed")


if __name__ == "__main__":
    main()
