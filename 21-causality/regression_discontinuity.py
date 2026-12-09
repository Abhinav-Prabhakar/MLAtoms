"""Regression discontinuity — local-linear jumps and bandwidth choice.

Chapter:   21-causality
Companion: regression_discontinuity.md
Tier 3 · 5 variants: sharp, fuzzy, local_linear, bandwidth_selection,
bias_corrected
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "sharp",
    "fuzzy",
    "local_linear",
    "bandwidth_selection",
    "bias_corrected",
)


def _check(score, outcome, treatment):
    x = np.asarray(score, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 50:
        raise ValueError("score and outcome must be aligned 1-D, n >= 50")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("score and outcome must contain only finite values")
    if x.std() == 0.0:
        raise ValueError("score must have positive variance")
    d = None
    if treatment is not None:
        d = np.asarray(treatment, dtype=float)
        if d.ndim != 1 or len(d) != len(x):
            raise ValueError("treatment must be 1-D and align with score")
        if not np.all(np.isfinite(d)):
            raise ValueError("treatment must contain only finite values")
    return x, y, d


def _side_fit(x, y, cutoff: float, bandwidth: float, right: bool, degree: int):
    """Weighted local polynomial on one side; returns dict of estimates."""
    rel = x - cutoff
    mask = (rel >= 0) if right else (rel < 0)
    mask &= np.abs(rel) <= bandwidth
    if mask.sum() < degree + 3:
        raise ValueError(
            "bandwidth leaves too few points on one side of the cutoff; "
            "widen the bandwidth"
        )
    u = rel[mask] / bandwidth
    weights = np.maximum(1.0 - np.abs(u), 0.0)
    cols = [np.ones(mask.sum()), u]
    if degree >= 2:
        cols.append(u**2)
    design = np.column_stack(cols)
    root_w = np.sqrt(weights)
    coef, *_ = np.linalg.lstsq(design * root_w[:, None],
                                y[mask] * root_w, rcond=None)
    resid = y[mask] - design @ coef
    dof = max(int(mask.sum()) - design.shape[1], 1)
    gram = design.T @ (design * weights[:, None])
    gram_inv = np.linalg.pinv(gram)
    sigma2 = float(np.sum(weights * resid**2) / dof)
    cov = sigma2 * gram_inv
    # Intercept bias factor of the local-LINEAR fit (first two columns),
    # even when this call fits a quadratic for curvature:
    # h^2 * m''/2 * e0'(X'WX)^-1 X'W u^2 with X = [1, u].
    lin = design[:, :2]
    gram_lin = lin.T @ (lin * weights[:, None])
    cross = lin.T @ (weights * u**2)
    bias_factor = float((np.linalg.pinv(gram_lin) @ cross)[0])
    return {
        "intercept": float(coef[0]),
        "slope_per_unit": float(coef[1] / bandwidth),
        "coef": coef,
        "cov": cov,
        "n": int(mask.sum()),
        "bias_factor": bias_factor,
        "resid_var": sigma2,
    }


def _pilot_bandwidth(x: np.ndarray) -> float:
    # Curvature pilots need a wider window than the final bandwidth:
    # n^{-1/9} rather than n^{-1/5} scaling.
    return float(1.5 * x.std() * len(x) ** (-1.0 / 9.0))


def _mse_bandwidth(x, y, cutoff: float) -> float:
    """Plug-in MSE-optimal bandwidth (IK/CCT-style heuristic)."""
    n = len(x)
    h_pilot = _pilot_bandwidth(x)
    span = max(np.quantile(x, 0.98) - np.quantile(x, 0.02), 1e-9)
    h_pilot = min(h_pilot, span / 2.0)
    curv = []
    variances = []
    for right in (False, True):
        fit = _side_fit(x, y, cutoff, h_pilot, right, degree=2)
        curv.append(2.0 * float(fit["coef"][2]) / h_pilot**2)
        variances.append(fit["resid_var"])
    delta = 0.05 * span
    density = float(np.mean(np.abs(x - cutoff) <= delta)) / (2.0 * delta)
    density = max(density, 1e-9)
    curvature_term = (curv[1] - curv[0]) ** 2 + 1e-6
    variance_term = max(np.mean(variances), 1e-12)
    const = 3.44
    h = const * (variance_term / (density * curvature_term)) ** 0.2 * n ** (-0.2)
    return float(np.clip(h, span * 0.02, span * 0.75))


class RegressionDiscontinuity:
    """RD estimation at a cutoff.

    Parameters
    ----------
    variant : one of VARIANTS
        `sharp` estimates the outcome jump at assignment. `local_linear`
        is the same jump with side slopes reported. `fuzzy` ratios the
        outcome jump by the treatment-received jump. 
        `bandwidth_selection` reports a plug-in MSE-optimal bandwidth
        and the estimate at it. `bias_corrected` subtracts the estimated
        curvature bias of the local-linear intercepts.
    cutoff : float, default 0.0
        Running-variable threshold.
    bandwidth : float or None, default None
        Local window half-width; None selects the plug-in bandwidth.

    Notes
    -----
    `fit(score, outcome, treatment=None)` takes (n,) arrays; `treatment`
    (the received treatment) is required only for `fuzzy`. Attributes:
    `effect_`, `standard_error_`, `bandwidth_`, `left_intercept_`,
    `right_intercept_`, `left_slope_`, `right_slope_`,
    `bias_estimate_` (0 unless bias-corrected).
    """

    def __init__(
        self, variant: str = "sharp", *, cutoff: float = 0.0,
        bandwidth: float | None = None,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not np.isfinite(float(cutoff)):
            raise ValueError("cutoff must be finite")
        if bandwidth is not None:
            if isinstance(bandwidth, bool) or not np.isfinite(float(bandwidth)):
                raise ValueError("bandwidth must be positive or None")
            if float(bandwidth) <= 0:
                raise ValueError("bandwidth must be positive")
        self.variant = variant
        self.cutoff = float(cutoff)
        self.bandwidth = None if bandwidth is None else float(bandwidth)
        self.effect_: float | None = None
        self.standard_error_: float | None = None
        self.bandwidth_: float | None = None
        self.left_intercept_: float | None = None
        self.right_intercept_: float | None = None
        self.left_slope_: float | None = None
        self.right_slope_: float | None = None
        self.bias_estimate_: float = 0.0

    def _jump(self, x, values, bandwidth, degree=1):
        left = _side_fit(x, values, self.cutoff, bandwidth, False, degree)
        right = _side_fit(x, values, self.cutoff, bandwidth, True, degree)
        jump = right["intercept"] - left["intercept"]
        var = right["cov"][0, 0] + left["cov"][0, 0]
        return float(jump), float(np.sqrt(max(var, 0.0))), left, right

    def fit(self, score, outcome, treatment=None):
        """Estimate the discontinuity. score/outcome: (n,) arrays."""
        x, y, d = _check(score, outcome, treatment)
        if self.variant == "fuzzy" and d is None:
            raise ValueError("fuzzy RD needs the received treatment array")
        if (x >= self.cutoff).sum() < 10 or (x < self.cutoff).sum() < 10:
            raise ValueError("need at least 10 observations each side")
        bandwidth = self.bandwidth
        if bandwidth is None:
            bandwidth = _mse_bandwidth(x, y, self.cutoff)
        self.bandwidth_ = float(bandwidth)
        jump, se, left, right = self._jump(x, y, bandwidth)
        self.left_intercept_ = left["intercept"]
        self.right_intercept_ = right["intercept"]
        self.left_slope_ = left["slope_per_unit"]
        self.right_slope_ = right["slope_per_unit"]
        self.bias_estimate_ = 0.0

        if self.variant == "fuzzy":
            d_jump, d_se, _, _ = self._jump(x, d, bandwidth)
            if abs(d_jump) < 1e-8:
                raise ValueError("treatment jump at the cutoff is zero")
            self.effect_ = float(jump / d_jump)
            self.standard_error_ = float(abs(self.effect_)
                                         * np.sqrt((se / jump) ** 2
                                                   + (d_se / d_jump) ** 2)
                                         ) if jump != 0 else float(se / abs(d_jump))
            return self

        self.effect_ = jump
        self.standard_error_ = se
        if self.variant == "bias_corrected":
            curv = []
            factors = []
            for is_right in (False, True):
                quad = _side_fit(x, y, self.cutoff, bandwidth, is_right,
                                 degree=2)
                curv.append(2.0 * float(quad["coef"][2]) / bandwidth**2)
                factors.append(quad["bias_factor"])
            bias = float(bandwidth**2 * 0.5
                         * (factors[1] * curv[1] - factors[0] * curv[0]))
            self.bias_estimate_ = bias
            self.effect_ = float(jump - bias)
        return self

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(31)
    n = 8000
    x = rng.uniform(-1.0, 1.0, size=n)
    right = x >= 0
    base = np.where(right, 2.0 + x + 1.0 * x**2, x - 0.5 * x**2)
    y = base + rng.normal(scale=0.5, size=n)
    print("== regression discontinuity: true jump 2.000 at cutoff 0 ==")
    results = {}
    for variant in ("sharp", "local_linear", "bandwidth_selection",
                    "bias_corrected"):
        model = RegressionDiscontinuity(variant=variant).fit(x, y)
        results[variant] = model
        print(f"  {variant:20s} effect {model.effect_:.3f} "
              f"h {model.bandwidth_:.3f} bias {model.bias_estimate_:.3f}")
    for variant in ("sharp", "local_linear", "bandwidth_selection",
                    "bias_corrected"):
        assert abs(results[variant].effect_ - 2.0) < 0.35, variant
    ll = results["local_linear"]
    print(f"  local_linear slopes: left {ll.left_slope_:.3f} "
          f"right {ll.right_slope_:.3f}")
    assert abs(ll.left_slope_ - 1.0) < 0.6
    assert abs(ll.right_slope_ - 1.0) < 0.6

    print("== fuzzy RD: compliance jump 0.6, true LATE 3.000 ==")
    p_treat = np.where(right, 0.8, 0.2)
    received = (rng.random(n) < p_treat).astype(float)
    y_fuzzy = 3.0 * received + x - 0.5 * x**2 + rng.normal(scale=0.5, size=n)
    fuzzy = RegressionDiscontinuity(variant="fuzzy").fit(x, y_fuzzy, received)
    print(f"  fuzzy effect {fuzzy.effect_:.3f} (SE {fuzzy.standard_error_:.3f})")
    assert abs(fuzzy.effect_ - 3.0) < 0.45

    fixed = RegressionDiscontinuity(variant="sharp", bandwidth=0.4).fit(x, y)
    print(f"  sharp at fixed h=0.400: {fixed.effect_:.3f}")
    assert abs(fixed.effect_ - 2.0) < 0.35

    refused = 0
    bad_calls = [
        lambda: RegressionDiscontinuity(variant="instrumental"),
        lambda: RegressionDiscontinuity(bandwidth=0.0),
        lambda: RegressionDiscontinuity(bandwidth=-1.0),
        lambda: RegressionDiscontinuity().fit(x[:20], y[:20]),
        lambda: RegressionDiscontinuity().fit(x, y[:10]),
        lambda: RegressionDiscontinuity(variant="fuzzy").fit(x, y),
        lambda: RegressionDiscontinuity(cutoff=5.0).fit(x, y),
        lambda: RegressionDiscontinuity().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("regression_discontinuity demo passed")


if __name__ == "__main__":
    main()
