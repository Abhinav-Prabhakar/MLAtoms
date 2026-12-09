"""Instrumental variables — 2SLS, control function, GMM and LATE.

Chapter:   21-causality
Companion: instrumental_variables.md
Tier 2 · 5 variants: 2sls, control_function, weak_instruments, late, gmm_iv
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("2sls", "control_function", "weak_instruments", "late", "gmm_iv")


def _check(z, d, y, x):
    z_arr = np.asarray(z, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    for name, arr in (("instrument", z_arr), ("endogenous", d_arr),
                      ("outcome", y_arr)):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")
    if not (len(z_arr) == len(d_arr) == len(y_arr)) or len(z_arr) < 30:
        raise ValueError("instrument, endogenous and outcome must align, n >= 30")
    if len(np.unique(z_arr)) < 2:
        raise ValueError("instrument needs at least two distinct values")
    if x is None:
        x_arr = np.empty((len(z_arr), 0))
    else:
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        if x_arr.ndim != 2 or len(x_arr) != len(z_arr):
            raise ValueError("covariates must be (n, k) aligned with outcome")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("covariates must contain only finite values")
    return z_arr, d_arr, y_arr, x_arr


def _with_const(*blocks: np.ndarray) -> np.ndarray:
    parts = [np.ones(len(blocks[0]))]
    for block in blocks:
        if block.ndim == 1:
            parts.append(block.reshape(-1, 1))
        elif block.shape[1] > 0:
            parts.append(block)
    return np.column_stack(parts)


def _ols(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coef


def _first_stage(z, d, x):
    design = _with_const(z.reshape(-1, 1), x)
    coef = _ols(design, d)
    fitted = design @ coef
    resid = d - fitted
    n, k = design.shape
    sigma2 = float(resid @ resid / max(n - k, 1))
    gram_inv = np.linalg.pinv(design.T @ design)
    se = float(np.sqrt(max(sigma2 * gram_inv[1, 1], 0.0)))
    base = _with_const(x) if x.shape[1] else np.ones((n, 1))
    base_coef = _ols(base, d)
    rss_r = float(np.sum((d - base @ base_coef) ** 2))
    rss_u = float(resid @ resid)
    df1, df2 = 1, n - k
    partial_r2 = 1.0 - rss_u / rss_r if rss_r > 0 else 0.0
    f_stat = (np.inf if partial_r2 >= 1.0 else
              (partial_r2 / df1) / ((1.0 - partial_r2) / df2))
    return coef, fitted, resid, se, float(f_stat), float(partial_r2)


class InstrumentalVariables:
    """Estimate a causal effect with an instrument.

    Parameters
    ----------
    variant : one of VARIANTS
        `2sls` is two-stage least squares. `control_function` includes
        the first-stage residual in the outcome equation. `weak_instruments`
        reports the first-stage F statistic and partial R^2 (2SLS point
        estimate, flagged when F < 10). `late` is the Wald ratio of
        reduced-form to first-stage contrasts. `gmm_iv` is two-step GMM
        with a heteroskedasticity-robust weighting matrix.
    seed : int, default 0
        Accepted for interface consistency; all variants are closed-form.

    Notes
    -----
    `fit(instrument, endogenous, outcome, covariates=None)` takes (n,),
    (n,), (n,) and optional (n, k). The exogenous covariates enter every
    equation. Attributes: `effect_`, `standard_error_`,
    `first_stage_f_`, `first_stage_partial_r2_`, `is_weak_`, `coef_`.
    """

    def __init__(self, variant: str = "2sls", *, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.seed = int(seed)
        self.effect_: float | None = None
        self.standard_error_: float | None = None
        self.first_stage_f_: float | None = None
        self.first_stage_partial_r2_: float | None = None
        self.is_weak_: bool | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, instrument, endogenous, outcome, covariates=None):
        """Fit the chosen IV estimator. (n,), (n,), (n,), optional (n, k)."""
        z, d, y, x = _check(instrument, endogenous, outcome, covariates)
        n = len(y)
        _, d_hat, d_resid, _, f_stat, partial_r2 = _first_stage(z, d, x)
        self.first_stage_f_ = f_stat
        self.first_stage_partial_r2_ = partial_r2
        self.is_weak_ = bool(f_stat < 10.0)
        endog = _with_const(d.reshape(-1, 1), x)

        if self.variant == "late":
            z_design = _with_const(z.reshape(-1, 1), x)
            reduced = _ols(z_design, y)[1]
            first = _ols(z_design, d)[1]
            if first == 0.0:
                raise ValueError("first stage is exactly zero; Wald ratio undefined")
            self.effect_ = float(reduced / first)
            self.coef_ = np.array([np.nan, self.effect_])
            self.standard_error_ = float(
                abs(self.effect_) * np.sqrt(1.0 / max(f_stat, 1e-12))
            )
            return self

        if self.variant == "control_function":
            design = np.column_stack([endog, d_resid])
            coef = _ols(design, y)
            self.coef_ = coef
            self.effect_ = float(coef[1])
            resid = y - design @ coef
            self.standard_error_ = self._ols_se(design, resid, 1)
            return self

        if self.variant == "gmm_iv":
            self.effect_, self.standard_error_, self.coef_ = self._gmm(z, d, y, x)
            return self

        # 2sls (and weak_instruments, which adds diagnostics).
        second = _with_const(d_hat.reshape(-1, 1), x)
        coef = _ols(second, y)
        self.coef_ = coef
        self.effect_ = float(coef[1])
        resid = y - endog @ coef
        dof = max(n - endog.shape[1], 1)
        sigma2 = float(resid @ resid / dof)
        proj = _with_const(z.reshape(-1, 1), x)
        bread = np.linalg.pinv(endog.T @ proj @ np.linalg.pinv(proj.T @ proj)
                               @ proj.T @ endog)
        self.standard_error_ = float(np.sqrt(max(sigma2 * bread[1, 1], 0.0)))
        return self

    @staticmethod
    def _ols_se(design, resid, index) -> float:
        dof = max(len(resid) - design.shape[1], 1)
        sigma2 = float(resid @ resid / dof)
        gram_inv = np.linalg.pinv(design.T @ design)
        return float(np.sqrt(max(sigma2 * gram_inv[index, index], 0.0)))

    def _gmm(self, z, d, y, x):
        instruments = _with_const(z.reshape(-1, 1), x)
        endog = _with_const(d.reshape(-1, 1), x)
        weight1 = np.linalg.pinv(instruments.T @ instruments)
        step1 = self._gmm_solve(endog, instruments, y, weight1)
        resid1 = y - endog @ step1
        meat = (instruments * resid1[:, None]).T @ (instruments * resid1[:, None])
        weight2 = np.linalg.pinv(meat)
        coef = self._gmm_solve(endog, instruments, y, weight2)
        effect = float(coef[1])
        bread = np.linalg.pinv(endog.T @ instruments @ weight2
                               @ instruments.T @ endog)
        se = float(np.sqrt(max(bread[1, 1], 0.0)))
        return effect, se, coef

    @staticmethod
    def _gmm_solve(endog, instruments, y, weight):
        middle = endog.T @ instruments @ weight @ instruments.T @ endog
        rhs = endog.T @ instruments @ weight @ instruments.T @ y
        return np.linalg.pinv(middle) @ rhs

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(17)
    n = 8000
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    x = rng.normal(size=(n, 1))
    d = 1.0 * z + 1.5 * u + 0.5 * x[:, 0] + rng.normal(scale=0.7, size=n)
    y = 2.0 * d + 2.0 * u + x[:, 0] + rng.normal(scale=0.8, size=n)
    ols_design = _with_const(d.reshape(-1, 1), x)
    ols = float(_ols(ols_design, y)[1])
    print("== instrumental variables: true effect 2.000 ==")
    print(f"  OLS (confounded): {ols:.3f}")
    results = {}
    for variant in VARIANTS:
        model = InstrumentalVariables(variant=variant).fit(z, d, y, x)
        results[variant] = model
        print(f"  {variant:18s} effect {model.effect_:.3f} "
              f"first-stage F {model.first_stage_f_:.1f} weak: {model.is_weak_}")
    for variant in VARIANTS:
        assert abs(results[variant].effect_ - 2.0) < 0.18, variant
    assert results["weak_instruments"].first_stage_f_ > 100.0
    assert not results["weak_instruments"].is_weak_

    z_weak = rng.normal(scale=0.05, size=n)
    weak = InstrumentalVariables(variant="weak_instruments").fit(z_weak, d, y, x)
    print(f"  weak-instrument data: F {weak.first_stage_f_:.2f} "
          f"flagged weak: {weak.is_weak_}")
    assert weak.is_weak_ and weak.first_stage_f_ < 10.0

    z_bin = (rng.random(n) < 0.5).astype(float)
    p_bin = 1.0 / (1.0 + np.exp(-(-1.0 + 1.5 * z_bin + u)))
    d_bin = (rng.random(n) < p_bin).astype(float)
    y_bin = 1.5 * d_bin + u + rng.normal(scale=0.8, size=n)
    late = InstrumentalVariables(variant="late").fit(z_bin, d_bin, y_bin)
    wald_truth = float(
        (y_bin[z_bin == 1].mean() - y_bin[z_bin == 0].mean())
        / (d_bin[z_bin == 1].mean() - d_bin[z_bin == 0].mean())
    )
    print(f"  binary Wald/LATE: {late.effect_:.3f} (sample ratio {wald_truth:.3f})")
    assert abs(late.effect_ - wald_truth) < 1e-9

    refused = 0
    bad_calls = [
        lambda: InstrumentalVariables(variant="ols"),
        lambda: InstrumentalVariables(seed=-1),
        lambda: InstrumentalVariables().fit(z[:10], d[:10], y[:10]),
        lambda: InstrumentalVariables().fit(z, d[:10], y),
        lambda: InstrumentalVariables().fit(np.ones(n), d, y),
        lambda: InstrumentalVariables().fit(z, d, y, x[:10]),
        lambda: InstrumentalVariables().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("instrumental_variables demo passed")


if __name__ == "__main__":
    main()
