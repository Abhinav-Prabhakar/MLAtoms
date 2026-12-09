"""Sensitivity analysis — how much hidden bias would change the answer?

Chapter:   21-causality
Companion: sensitivity.md
Tier 3 · 4 variants: e_value, rosenbaum, omitted_variable_bounds,
negative_control
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = (
    "e_value",
    "rosenbaum",
    "omitted_variable_bounds",
    "negative_control",
)
SCALES = ("risk_ratio", "standardized_mean_difference")


def _as_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size < 30:
        raise ValueError(f"{name} needs at least 30 observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_2d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _check_data(treatment, outcome, covariates):
    t = _as_1d(treatment, "treatment")
    y = _as_1d(outcome, "outcome")
    if len(t) != len(y):
        raise ValueError("treatment and outcome must have the same length")
    if not np.all(np.isin(t, (0.0, 1.0))):
        raise ValueError("treatment must contain only 0 and 1")
    if (t == 1.0).sum() < 5 or (t == 0.0).sum() < 5:
        raise ValueError("each treatment arm needs at least 5 units")
    if covariates is None:
        x = np.empty((len(t), 0))
    else:
        x = _as_2d(covariates, "covariates")
        if len(x) != len(t):
            raise ValueError("covariates must have one row per observation")
    return t, y, x


def _ols(design: np.ndarray, target: np.ndarray):
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    dof = max(len(target) - design.shape[1], 1)
    sigma2 = float(resid @ resid / dof)
    gram_inv = np.linalg.pinv(design.T @ design)
    se = np.sqrt(np.maximum(np.diag(gram_inv) * sigma2, 0.0))
    return coef, resid, se, dof


def _design(treatment: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    parts = [np.ones(len(treatment)), treatment]
    if covariates.shape[1]:
        parts.append(covariates)
    return np.column_stack(parts)


def _evalue_from_rr(rr: float) -> float:
    if rr <= 0:
        raise ValueError("risk ratio must be positive")
    if rr < 1.0:
        rr = 1.0 / rr
    if rr == 1.0:
        return 1.0
    return float(rr + math.sqrt(rr * (rr - 1.0)))


def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Bin(n, p); exact for n <= 2000, else normal."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if n > 2000:
        z = (k - 0.5 - n * p) / math.sqrt(max(n * p * (1.0 - p), 1e-300))
        return float(0.5 * math.erfc(z / math.sqrt(2.0)))
    log_terms = []
    for j in range(k, n + 1):
        log_comb = (math.lgamma(n + 1) - math.lgamma(j + 1)
                    - math.lgamma(n - j + 1))
        log_terms.append(log_comb + j * math.log(p)
                         + (n - j) * math.log1p(-p))
    peak = max(log_terms)
    total = math.exp(peak) * sum(math.exp(v - peak) for v in log_terms)
    return float(min(max(total, 0.0), 1.0))


def _rv_from_f2(f2: float) -> float:
    """Robustness value: partial R2 solving r^2 / (1 - r) = f^2."""
    if f2 <= 0:
        return 0.0
    return float((-f2 + math.sqrt(f2 * f2 + 4.0 * f2)) / 2.0)


class SensitivityAnalysis:
    """How strongly hidden bias must act before the conclusion changes.

    Parameters
    ----------
    variant : one of VARIANTS
        `e_value` converts an effect estimate (with optional interval)
        into the minimum joint confounder strength needed to explain it
        away. `rosenbaum` bounds a matched-pairs sign test at hidden
        bias Gamma. `omitted_variable_bounds` reports Cinelli-Hazlett
        style partial-R2 bounds and robustness values for a linear
        regression coefficient. `negative_control` calibrates the
        treatment coefficient by subtracting the coefficient of a
        negative-control outcome known not to respond to treatment.
    alpha : float, default 0.05
        Level for the Rosenbaum critical Gamma and the OVB
        significance robustness value.
    scale : str, default "risk_ratio"
        For `e_value`: "risk_ratio" or "standardized_mean_difference".
    gamma_max : float, default 5.0
        Largest Rosenbaum Gamma searched.
    benchmark_r2 : float, default 0.1
        Equal partial R2 benchmark for the OVB conservative effect.
    seed : int, default 0
        Accepted for consistency; all calculations are deterministic.

    Notes
    -----
    One `fit` entry point dispatches by variant. `e_value` takes scalars
    `estimate=`, `lower=`, `upper=`; `rosenbaum` takes `pairs=` of shape
    (n_pairs, 2) holding binary (treated, control) outcomes;
    `omitted_variable_bounds` and `negative_control` take
    `fit(treatment, outcome, covariates)` (the latter also needs
    `negative_outcome=`). After fitting, `effect_` is the variant's
    headline number: the E-value, the critical Gamma, the conservative
    OVB effect at `benchmark_r2`, or the calibrated effect.
    """

    def __init__(
        self,
        variant: str = "e_value",
        *,
        alpha: float = 0.05,
        scale: str = "risk_ratio",
        gamma_max: float = 5.0,
        benchmark_r2: float = 0.1,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(alpha, bool) or not np.isfinite(float(alpha)) \
                or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")
        if isinstance(gamma_max, bool) or not np.isfinite(float(gamma_max)) \
                or float(gamma_max) < 1.0:
            raise ValueError("gamma_max must be at least 1")
        if isinstance(benchmark_r2, bool) \
                or not np.isfinite(float(benchmark_r2)) \
                or not 0.0 <= float(benchmark_r2) < 1.0:
            raise ValueError("benchmark_r2 must lie in [0, 1)")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.alpha = float(alpha)
        self.scale = scale
        self.gamma_max = float(gamma_max)
        self.benchmark_r2 = float(benchmark_r2)
        self.seed = int(seed)
        self.effect_: float | None = None
        self.estimate_: float | None = None
        self.standard_error_: float | None = None
        self.e_value_: float | None = None
        self.e_value_ci_: float | None = None
        self.estimate_rr_: float | None = None
        self.gamma_crit_: float | None = None
        self.p_value_: float | None = None
        self.bounds_: dict | None = None
        self.robustness_value_: float | None = None
        self.robustness_value_alpha_: float | None = None
        self.nco_effect_: float | None = None
        self.nco_standard_error_: float | None = None
        self.bias_estimate_: float | None = None

    # -- entry point ------------------------------------------------------- #
    def fit(self, treatment=None, outcome=None, covariates=None, *,
            estimate=None, lower=None, upper=None, pairs=None,
            negative_outcome=None):
        """Run the variant's sensitivity calculation. See class notes."""
        self.effect_ = self.estimate_ = self.standard_error_ = None
        self.e_value_ = self.e_value_ci_ = self.estimate_rr_ = None
        self.gamma_crit_ = self.p_value_ = self.bounds_ = None
        self.robustness_value_ = self.robustness_value_alpha_ = None
        self.nco_effect_ = self.nco_standard_error_ = None
        self.bias_estimate_ = None
        if self.variant == "e_value":
            self._fit_evalue(estimate, lower, upper)
        elif self.variant == "rosenbaum":
            self._fit_rosenbaum(pairs)
        elif self.variant == "omitted_variable_bounds":
            self._fit_bounds(treatment, outcome, covariates)
        else:
            self._fit_negative_control(treatment, outcome, covariates,
                                       negative_outcome)
        return self

    # -- E-value ----------------------------------------------------------- #
    def _fit_evalue(self, estimate, lower, upper) -> None:
        if estimate is None:
            raise ValueError("e_value needs a scalar estimate=")
        est = float(estimate)
        if not np.isfinite(est):
            raise ValueError("estimate must be finite")
        if (lower is None) != (upper is None):
            raise ValueError("lower and upper must be supplied together")
        lo = hi = None
        if lower is not None:
            lo, hi = float(lower), float(upper)
            if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
                raise ValueError("need finite lower <= upper")
            if not lo <= est <= hi:
                raise ValueError("estimate must lie inside [lower, upper]")
        if self.scale == "risk_ratio":
            if est <= 0 or (lo is not None and lo <= 0):
                raise ValueError("risk ratios must be positive")
            rr, rr_lo, rr_hi = est, lo, hi
        else:
            rr = math.exp(0.91 * est)
            rr_lo = None if lo is None else math.exp(0.91 * lo)
            rr_hi = None if hi is None else math.exp(0.91 * hi)
        self.estimate_ = est
        self.estimate_rr_ = float(rr)
        self.e_value_ = _evalue_from_rr(rr)
        self.effect_ = self.e_value_
        if rr_lo is None:
            return
        assert rr_hi is not None
        if rr_lo <= 1.0 <= rr_hi:
            self.e_value_ci_ = 1.0
        elif rr >= 1.0:
            self.e_value_ci_ = _evalue_from_rr(rr_lo)
        else:
            self.e_value_ci_ = _evalue_from_rr(rr_hi)

    # -- Rosenbaum bounds -------------------------------------------------- #
    def _fit_rosenbaum(self, pairs) -> None:
        if pairs is None:
            raise ValueError("rosenbaum needs pairs= of shape (n_pairs, 2)")
        arr = np.asarray(pairs, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 10:
            raise ValueError("pairs must be (n_pairs >= 10, 2)")
        if not np.all(np.isfinite(arr)) or not np.all(np.isin(arr, (0., 1.))):
            raise ValueError("pair outcomes must be binary 0/1")
        treated, control = arr[:, 0], arr[:, 1]
        b_count = int(np.sum((treated == 1.0) & (control == 0.0)))
        c_count = int(np.sum((control == 1.0) & (treated == 0.0)))
        n_disc = b_count + c_count
        if n_disc < 1:
            raise ValueError("no discordant pairs; the sign test is empty")
        extreme = max(b_count, c_count)
        self.estimate_ = float(extreme - min(b_count, c_count))

        def p_at(gamma: float) -> float:
            prob = gamma / (1.0 + gamma)
            return _binom_sf(extreme, n_disc, prob)

        self.p_value_ = p_at(1.0)
        grid = [1.0] + [round(1.0 + 0.01 * k, 2)
                        for k in range(1, int((self.gamma_max - 1.0) * 100) + 1)]
        crit = 1.0
        for gamma in grid:
            if p_at(gamma) <= self.alpha:
                crit = gamma
            elif gamma > 1.0:
                break
        self.gamma_crit_ = float(crit)
        self.effect_ = self.gamma_crit_
        self.bounds_ = {g: p_at(g) for g in (1.0, 1.25, 1.5, 2.0, 3.0)
                        if g <= self.gamma_max}
        self.standard_error_ = float(np.sqrt(n_disc))

    # -- omitted-variable bounds ------------------------------------------- #
    def _fit_bounds(self, treatment, outcome, covariates) -> None:
        if covariates is None:
            raise ValueError("omitted_variable_bounds needs covariates")
        t, y, x = _check_data(treatment, outcome, covariates)
        design = _design(t, x)
        coef, resid, se, dof = _ols(design, y)
        beta, beta_se = float(coef[1]), float(se[1])
        if beta_se <= 0:
            raise ValueError("treatment coefficient has zero standard error")
        self.estimate_ = beta
        self.standard_error_ = beta_se
        t_stat = beta / beta_se
        f2 = t_stat**2 / dof
        self.robustness_value_ = _rv_from_f2(f2)
        crit = 1.959964
        f2_alpha = ((abs(t_stat) - crit) ** 2 / dof
                    if abs(t_stat) > crit else 0.0)
        self.robustness_value_alpha_ = _rv_from_f2(f2_alpha)
        x_design = np.column_stack([np.ones(len(t)), x]) if x.shape[1] \
            else np.ones((len(t), 1))
        _bc, d_resid, _se, _df = _ols(x_design, t)
        sd_y = float(np.sqrt(resid @ resid / dof))
        sd_d = float(np.sqrt(d_resid @ d_resid / len(t)))
        if sd_d <= 0:
            raise ValueError("treatment has no residual variation given X")

        def bias_at(r2: float) -> float:
            return float(math.sqrt(r2 * r2 / max(1.0 - r2, 1e-12))
                         * sd_y / sd_d)

        curve = {}
        for r2 in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            bias = bias_at(r2)
            curve[r2] = (beta - bias, beta + bias)
        self.bounds_ = curve
        sign = 1.0 if beta >= 0 else -1.0
        self.effect_ = float(beta - sign * bias_at(self.benchmark_r2))
        self.bias_estimate_ = float(bias_at(self.benchmark_r2))

    # -- negative control -------------------------------------------------- #
    def _fit_negative_control(self, treatment, outcome, covariates,
                              negative_outcome) -> None:
        if negative_outcome is None:
            raise ValueError("negative_control needs negative_outcome=")
        t, y, x = _check_data(treatment, outcome, covariates)
        nco = _as_1d(negative_outcome, "negative_outcome")
        if len(nco) != len(t):
            raise ValueError("negative_outcome must align with treatment")
        design = _design(t, x)
        coef_y, _ry, se_y, _dy = _ols(design, y)
        coef_n, _rn, se_n, _dn = _ols(design, nco)
        self.estimate_ = float(coef_y[1])
        self.nco_effect_ = float(coef_n[1])
        self.nco_standard_error_ = float(se_n[1])
        self.bias_estimate_ = self.nco_effect_
        self.effect_ = float(coef_y[1] - coef_n[1])
        self.standard_error_ = float(np.sqrt(se_y[1] ** 2 + se_n[1] ** 2))

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    print("== sensitivity: E-value, Rosenbaum, OVB bounds, negative control ==")
    e_mod = SensitivityAnalysis(variant="e_value").fit(
        estimate=2.0, lower=1.6, upper=2.5)
    exact_e = 2.0 + math.sqrt(2.0)
    exact_ci = 1.6 + math.sqrt(1.6 * 0.6)
    print(f"  e_value RR 2.0 (1.6, 2.5): E {e_mod.e_value_:.3f}, "
          f"CI E {e_mod.e_value_ci_:.3f}")
    assert abs(e_mod.e_value_ - exact_e) < 1e-12
    assert e_mod.e_value_ci_ is not None
    assert abs(e_mod.e_value_ci_ - exact_ci) < 1e-12
    prot = SensitivityAnalysis(variant="e_value").fit(estimate=0.5)
    assert abs(prot.e_value_ - exact_e) < 1e-12
    smd = SensitivityAnalysis(
        variant="e_value", scale="standardized_mean_difference"
    ).fit(estimate=0.8, lower=0.5, upper=1.1)
    assert smd.e_value_ is not None and smd.e_value_ > 2.5

    rng = np.random.default_rng(67)
    n_rct = 8000
    t_rct = (rng.random(n_rct) < 0.5).astype(float)
    risk = np.where(t_rct == 1.0, 0.36, 0.18)
    y_bin = (rng.random(n_rct) < risk).astype(float)
    rr_sample = float(y_bin[t_rct == 1].mean() / y_bin[t_rct == 0].mean())
    e_rct = SensitivityAnalysis(variant="e_value").fit(estimate=rr_sample)
    print(f"  e_value sample RR {rr_sample:.3f} (true 2.000): "
          f"E {e_rct.e_value_:.3f}")
    assert abs(rr_sample - 2.0) < 0.2
    assert e_rct.e_value_ is not None and e_rct.e_value_ > 3.0

    n_pairs = 600
    base = rng.uniform(0.15, 0.55, size=n_pairs)
    ctrl = (rng.random(n_pairs) < base).astype(float)
    trt = (rng.random(n_pairs) < np.minimum(base + 0.35, 0.95)).astype(float)
    pairs = np.column_stack([trt, ctrl])
    ros = SensitivityAnalysis(variant="rosenbaum").fit(pairs=pairs)
    print(f"  rosenbaum: p(Gamma=1) {ros.p_value_:.2e}, "
          f"critical Gamma {ros.gamma_crit_:.2f}")
    assert ros.p_value_ is not None and ros.p_value_ < 1e-6
    assert ros.gamma_crit_ is not None and ros.gamma_crit_ > 1.4
    assert ros.bounds_ is not None and ros.bounds_[1.0] < ros.bounds_[2.0]

    n = 8000
    x = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    logit = -0.2 + 0.7 * x[:, 0] - 0.4 * x[:, 1] + 0.9 * u
    prob = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.random(n) < prob).astype(float)
    y = 1.0 * t + 0.8 * x[:, 0] - 0.5 * x[:, 1] + 1.5 * u \
        + rng.normal(scale=0.8, size=n)
    nco = 0.3 * x[:, 0] + 0.2 * x[:, 1] + 1.5 * u + rng.normal(scale=0.8, size=n)

    ovb = SensitivityAnalysis(variant="omitted_variable_bounds").fit(t, y, x)
    print(f"  omitted_variable_bounds: adjusted beta {ovb.estimate_:.3f} "
          f"(biased, true 1.000), RV {ovb.robustness_value_:.3f}, "
          f"RV(alpha) {ovb.robustness_value_alpha_:.3f}")
    assert ovb.estimate_ is not None and ovb.estimate_ > 1.2
    assert ovb.robustness_value_ is not None and ovb.robustness_value_ > 0.15
    assert ovb.bounds_ is not None and ovb.bounds_[0.1][0] > 0.0
    assert ovb.bounds_[0.4][0] < ovb.effect_

    neg = SensitivityAnalysis(variant="negative_control").fit(
        t, y, x, negative_outcome=nco)
    print(f"  negative_control: beta_y {neg.estimate_:.3f}, "
          f"NCO beta {neg.nco_effect_:.3f}, calibrated {neg.effect_:.3f} "
          f"(true 1.000)")
    assert neg.nco_effect_ is not None and neg.nco_effect_ > 0.25
    assert neg.effect_ is not None and abs(neg.effect_ - 1.0) < 0.2

    refused = 0
    bad_calls = [
        lambda: SensitivityAnalysis(variant="evalue"),
        lambda: SensitivityAnalysis(alpha=0.0),
        lambda: SensitivityAnalysis(alpha=1.0),
        lambda: SensitivityAnalysis(scale="odds_ratio"),
        lambda: SensitivityAnalysis(gamma_max=0.5),
        lambda: SensitivityAnalysis(benchmark_r2=1.0),
        lambda: SensitivityAnalysis(seed=-1),
        lambda: SensitivityAnalysis().fit(),
        lambda: SensitivityAnalysis().fit(estimate=-2.0),
        lambda: SensitivityAnalysis().fit(estimate=2.0, lower=2.5, upper=3.0),
        lambda: SensitivityAnalysis().fit(estimate=2.0, lower=1.5),
        lambda: SensitivityAnalysis(variant="rosenbaum").fit(pairs=pairs[:5]),
        lambda: SensitivityAnalysis(variant="rosenbaum").fit(
            pairs=np.column_stack([np.ones(20), np.ones(20)])),
        lambda: SensitivityAnalysis(
            variant="omitted_variable_bounds").fit(t, y),
        lambda: SensitivityAnalysis(variant="negative_control").fit(t, y, x),
        lambda: SensitivityAnalysis().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("sensitivity demo passed")


if __name__ == "__main__":
    main()
