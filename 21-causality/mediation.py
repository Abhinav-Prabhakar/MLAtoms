"""Mediation analysis — natural, interventional and mediated effects.

Chapter:   21-causality
Companion: mediation.md
Tier 3 · 4 variants: natural_effects, mediation_formula,
interventional_effects, sensitivity
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "natural_effects",
    "mediation_formula",
    "interventional_effects",
    "sensitivity",
)


def _check(treatment, mediator, outcome, covariates):
    t = np.asarray(treatment, dtype=float)
    m = np.asarray(mediator, dtype=float)
    y = np.asarray(outcome, dtype=float)
    for name, arr in (("treatment", t), ("mediator", m), ("outcome", y)):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")
    if not (len(t) == len(m) == len(y)) or len(t) < 30:
        raise ValueError("treatment, mediator, outcome must align, n >= 30")
    if not np.all(np.isin(t, (0.0, 1.0))):
        raise ValueError("treatment must contain only 0 and 1")
    if (t == 1.0).sum() < 5 or (t == 0.0).sum() < 5:
        raise ValueError("each treatment arm needs at least 5 units")
    if covariates is None:
        x = np.empty((len(t), 0))
    else:
        x = np.asarray(covariates, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2 or len(x) != len(t):
            raise ValueError("covariates must be (n, k) aligned with treatment")
        if not np.all(np.isfinite(x)):
            raise ValueError("covariates must contain only finite values")
    return t, m, y, x


def _design(*blocks: np.ndarray) -> np.ndarray:
    parts = [np.ones(len(blocks[0]))]
    for block in blocks:
        if block.ndim == 1:
            parts.append(block.reshape(-1, 1))
        elif block.shape[1]:
            parts.append(block)
    return np.column_stack(parts)


def _ols(design, target):
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    return coef, resid


class Mediation:
    """Linear mediation analysis with a binary treatment.

    Parameters
    ----------
    variant : one of VARIANTS
        `natural_effects` is the product-of-coefficients decomposition
        (NDE = direct coefficient, NIE = a*b). `mediation_formula`
        evaluates Pearl's mediation functional by empirical averaging
        over shifted mediator residuals. `interventional_effects`
        independently re-draws mediator residuals across units (seeded
        permutation) for the randomised interventional analogue.
        `sensitivity` reports how the indirect effect moves with the
        mediator-outcome residual correlation rho, and the rho at which
        it vanishes.
    seed : int, default 0
        Seed for the interventional residual permutation.

    Notes
    -----
    `fit(treatment, mediator, outcome, covariates=None)` takes (n,), (n,),
    (n,) and optional (n, k); models are linear with no treatment-mediator
    interaction. Attributes: `nde_`, `nie_`, `total_`, `effect_` (total),
    `a_coef_`, `b_coef_`, `direct_coef_`, `rho_crit_`, `sensitivity_curve_`
    (dict rho -> NIE, sensitivity variant only).
    """

    def __init__(self, variant: str = "natural_effects", *, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.seed = int(seed)
        self.nde_: float | None = None
        self.nie_: float | None = None
        self.total_: float | None = None
        self.a_coef_: float | None = None
        self.b_coef_: float | None = None
        self.direct_coef_: float | None = None
        self.rho_crit_: float | None = None
        self.sensitivity_curve_: dict[float, float] | None = None
        self._m_coef: np.ndarray | None = None

    def fit(self, treatment, mediator, outcome, covariates=None):
        """Fit mediator and outcome regressions. (n,), (n,), (n,)."""
        t, m, y, x = _check(treatment, mediator, outcome, covariates)
        m_design = _design(t, x)
        m_coef, m_resid = _ols(m_design, m)
        y_design = _design(t, m, x)
        y_coef, y_resid = _ols(y_design, y)
        self._m_coef = m_coef
        self.a_coef_ = float(m_coef[1])
        self.direct_coef_ = float(y_coef[1])
        self.b_coef_ = float(y_coef[2])
        self.nde_ = self.direct_coef_
        self.nie_ = float(self.a_coef_ * self.b_coef_)
        self.total_ = float(self.nde_ + self.nie_)

        if self.variant == "mediation_formula":
            self._mediation_formula(t, m, y, x, m_resid, y_coef)
        elif self.variant == "interventional_effects":
            self._interventional(t, m, y, x, m_resid, y_coef)
        elif self.variant == "sensitivity":
            self._sensitivity(m_resid, y_resid)
        return self

    # -- shared prediction helpers ---------------------------------------- #
    @staticmethod
    def _outcome_mean(y_coef, t_value, mediator_values, x) -> float:
        design = _design(np.full(len(mediator_values), t_value),
                         mediator_values, x)
        return float((design @ y_coef).mean())

    def _mediation_formula(self, t, m, y, x, m_resid, y_coef) -> None:
        # E[Y_{a, M_{a'}}]: counterfactual mediator for unit i under a'
        # keeps its own residual; the outcome model then predicts Y.
        means = {}
        for a in (0.0, 1.0):
            for a_prime in (0.0, 1.0):
                design_m = _design(np.full(len(t), a_prime), x)
                m_cf = design_m @ self._m_coef + m_resid
                means[(a, a_prime)] = self._outcome_mean(
                    y_coef, a, m_cf, x)
        _ = m, y
        self.nde_ = float(means[(1.0, 0.0)] - means[(0.0, 0.0)])
        self.nie_ = float(means[(1.0, 1.0)] - means[(1.0, 0.0)])
        self.total_ = float(means[(1.0, 1.0)] - means[(0.0, 0.0)])

    def _interventional(self, t, m, y, x, m_resid, y_coef) -> None:
        # Randomised interventional analogue: mediator residuals are
        # permuted across units, breaking the cross-world dependence.
        rng = np.random.default_rng(self.seed)
        permuted = m_resid[rng.permutation(len(t))]
        means = {}
        for a in (0.0, 1.0):
            for a_prime in (0.0, 1.0):
                design_m = _design(np.full(len(t), a_prime), x)
                m_draw = design_m @ self._m_coef + permuted
                means[(a, a_prime)] = self._outcome_mean(
                    y_coef, a, m_draw, x)
        _ = m, y
        self.nde_ = float(means[(1.0, 0.0)] - means[(0.0, 0.0)])
        self.nie_ = float(means[(1.0, 1.0)] - means[(1.0, 0.0)])
        self.total_ = float(means[(1.0, 1.0)] - means[(0.0, 0.0)])

    def _sensitivity(self, m_resid, y_resid) -> None:
        # Linear sensitivity (Imai-style): if the mediator and outcome
        # errors correlate at rho, the b path is biased by roughly
        # rho * sd(e_y) / sd(e_m); the indirect effect a*b(rho) follows.
        sd_m = float(m_resid.std(ddof=1))
        sd_y = float(y_resid.std(ddof=1))
        if sd_m <= 0 or sd_y <= 0:
            raise ValueError("mediator/outcome residuals have zero variance")
        assert self.b_coef_ is not None and self.a_coef_ is not None
        self.rho_crit_ = float(self.b_coef_ * sd_m / sd_y)
        curve = {}
        for rho in (-0.6, -0.3, 0.0, 0.3, 0.6):
            b_rho = self.b_coef_ - rho * sd_y / sd_m
            curve[float(rho)] = float(self.a_coef_ * b_rho)
        self.sensitivity_curve_ = curve

    @property
    def effect(self) -> float:
        if self.total_ is None:
            raise RuntimeError("call fit before reading the effects")
        return self.total_


def main() -> None:
    rng = np.random.default_rng(37)
    n = 8000
    t = (rng.random(n) < 0.5).astype(float)
    x = rng.normal(size=(n, 1))
    m = 0.8 * t + 0.5 * x[:, 0] + rng.normal(scale=0.7, size=n)
    y = 1.0 * t + 1.5 * m + 0.3 * x[:, 0] + rng.normal(scale=0.8, size=n)
    print("== mediation: direct 1.000, indirect 1.200, total 2.200 ==")
    results = {}
    for variant in VARIANTS:
        model = Mediation(variant=variant).fit(t, m, y, x)
        results[variant] = model
        print(f"  {variant:22s} NDE {model.nde_:.3f} NIE {model.nie_:.3f} "
              f"total {model.total_:.3f}")
    for variant in ("natural_effects", "mediation_formula",
                    "interventional_effects"):
        model = results[variant]
        assert abs(model.nde_ - 1.0) < 0.15, variant
        assert abs(model.nie_ - 1.2) < 0.15, variant
        assert abs(model.total_ - 2.2) < 0.18, variant
    sens = results["sensitivity"]
    print(f"  sensitivity rho_crit {sens.rho_crit_:.3f}; curve "
          + ", ".join(f"{k:+.1f}:{v:.2f}"
                      for k, v in sens.sensitivity_curve_.items()))
    assert sens.rho_crit_ is not None and sens.rho_crit_ > 0.9
    assert abs(sens.sensitivity_curve_[0.0] - sens.nie_) < 1e-9
    assert sens.sensitivity_curve_[-0.6] > sens.nie_
    natural = results["natural_effects"]
    assert abs(natural.a_coef_ - 0.8) < 0.08
    assert abs(natural.b_coef_ - 1.5) < 0.08

    refused = 0
    bad_calls = [
        lambda: Mediation(variant="frontdoor"),
        lambda: Mediation(seed=-1),
        lambda: Mediation().fit(t[:10], m[:10], y[:10]),
        lambda: Mediation().fit(t, m[:10], y),
        lambda: Mediation().fit(np.full(n, 2.0), m, y),
        lambda: Mediation().fit(t, m, y, x[:5]),
        lambda: Mediation().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("mediation demo passed")


if __name__ == "__main__":
    main()
