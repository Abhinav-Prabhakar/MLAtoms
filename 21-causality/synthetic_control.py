"""Synthetic control — donor weights, placebo and conformal inference.

Chapter:   21-causality
Companion: synthetic_control.md
Tier 3 · 4 variants: synthetic_control, synthetic_did, placebo,
conformal_inference
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "synthetic_control",
    "synthetic_did",
    "placebo",
    "conformal_inference",
)


def _project_simplex(vector: np.ndarray) -> np.ndarray:
    sorted_v = np.sort(vector)[::-1]
    cumulative = np.cumsum(sorted_v) - 1.0
    indices = np.arange(1, len(vector) + 1)
    theta = np.max(np.flatnonzero(sorted_v - cumulative / indices > 0))
    threshold = cumulative[theta] / float(theta + 1)
    return np.maximum(vector - threshold, 0.0)


def _simplex_weights(
    target: np.ndarray, features: np.ndarray, steps: int
) -> np.ndarray:
    """Simplex weights minimising ||target - w @ features||^2, projected GD."""
    gram = features @ features.T
    lipschitz = 2.0 * float(np.linalg.eigvalsh(gram).max()) + 1e-12
    weights = np.full(features.shape[0], 1.0 / features.shape[0])
    rhs = features @ target
    for _ in range(steps):
        grad = 2.0 * (gram @ weights - rhs)
        weights = _project_simplex(weights - grad / lipschitz)
    return weights


class SyntheticControl:
    """Synthetic control for one treated unit with a donor pool.

    Parameters
    ----------
    variant : one of VARIANTS
        `synthetic_control` fits simplex donor weights on the pre period
        and reports the mean post-period gap. `synthetic_did` adds
        simplex time weights and uses the two-way weighted contrast.
        `placebo` re-runs the method on every donor and ranks the treated
        unit's post/pre RMSPE ratio. `conformal_inference` builds a
        placebo-gap quantile interval and rank p-value around the
        synthetic-control effect.
    steps : int, default 800
        Projected-gradient iterations for each simplex problem.
    seed : int, default 0
        Accepted for consistency; optimisation is deterministic.

    Notes
    -----
    `fit(outcomes, treated_index=0, n_pre=None)` takes `outcomes` of
    shape (n_periods, n_units) with the treated unit as one column; the
    first `n_pre` rows are pre-treatment (default half the periods).
    Attributes: `effect_`, `weights_` (full length, zero on treated),
    `time_weights_`, `pre_rmspe_`, `post_rmspe_`, `placebo_p_`, `ci_`.
    """

    def __init__(self, variant: str = "synthetic_control", *, steps: int = 800,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.steps = int(steps)
        self.seed = int(seed)
        self.effect_: float | None = None
        self.weights_: np.ndarray | None = None
        self.time_weights_: np.ndarray | None = None
        self.pre_rmspe_: float | None = None
        self.post_rmspe_: float | None = None
        self.placebo_p_: float | None = None
        self.ci_: tuple[float, float] | None = None
        self._gap: np.ndarray | None = None

    @staticmethod
    def _prepare(outcomes, treated_index, n_pre):
        arr = np.asarray(outcomes, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 3:
            raise ValueError("outcomes must be (periods >= 4, units >= 3)")
        if not np.all(np.isfinite(arr)):
            raise ValueError("outcomes must contain only finite values")
        if isinstance(treated_index, bool) or not isinstance(
            treated_index, (int, np.integer)
        ):
            raise ValueError("treated_index must be an integer column index")
        if not 0 <= int(treated_index) < arr.shape[1]:
            raise ValueError("treated_index out of range")
        periods = arr.shape[0]
        pre = periods // 2 if n_pre is None else int(n_pre)
        if not 2 <= pre <= periods - 1:
            raise ValueError("n_pre must leave >=2 pre and >=1 post periods")
        return arr, int(treated_index), pre

    def _sc_weights(self, treated_series, donor_series, n_pre) -> np.ndarray:
        return _simplex_weights(
            treated_series[:n_pre], donor_series[:n_pre].T, self.steps
        )

    def _fit_one(self, arr, treated_index, n_pre):
        donors = [j for j in range(arr.shape[1]) if j != treated_index]
        donor_matrix = arr[:, donors]  # (T, J-1): rows are periods.
        weights = self._sc_weights(arr[:, treated_index], donor_matrix, n_pre)
        synthetic = donor_matrix @ weights
        gap = arr[:, treated_index] - synthetic
        full = np.zeros(arr.shape[1])
        full[donors] = weights
        return full, gap

    def fit(self, outcomes, treated_index: int = 0, n_pre=None):
        """Fit weights and the variant's effect. outcomes: (T, J)."""
        arr, treated_index, pre = self._prepare(outcomes, treated_index, n_pre)
        self.time_weights_ = None
        self.placebo_p_ = None
        self.ci_ = None
        if self.variant == "synthetic_did":
            self._fit_sdid(arr, treated_index, pre)
            return self
        full, gap = self._fit_one(arr, treated_index, pre)
        self.weights_ = full
        self._gap = gap
        self.pre_rmspe_ = float(np.sqrt(np.mean(gap[:pre] ** 2)))
        self.post_rmspe_ = float(np.sqrt(np.mean(gap[pre:] ** 2)))
        self.effect_ = float(gap[pre:].mean())
        if self.variant in ("placebo", "conformal_inference"):
            self._placebo_inference(arr, treated_index, pre)
        return self

    def _fit_sdid(self, arr, treated_index, pre) -> None:
        donors = [j for j in range(arr.shape[1]) if j != treated_index]
        donor_matrix = arr[:, donors]  # (T, J-1)
        treated = arr[:, treated_index]
        unit_w = _simplex_weights(treated[:pre], donor_matrix[:pre].T,
                                  self.steps)
        time_w = _simplex_weights(donor_matrix[pre:].mean(axis=0),
                                  donor_matrix[:pre], self.steps)
        donor_path = donor_matrix @ unit_w
        self.effect_ = float(
            (treated[pre:].mean() - time_w @ treated[:pre])
            - (donor_path[pre:].mean() - time_w @ donor_path[:pre])
        )
        full = np.zeros(arr.shape[1])
        full[donors] = unit_w
        self.weights_ = full
        self.time_weights_ = time_w
        synthetic = donor_path
        gap = treated - synthetic
        self._gap = gap
        self.pre_rmspe_ = float(np.sqrt(np.mean(gap[:pre] ** 2)))
        self.post_rmspe_ = float(np.sqrt(np.mean(gap[pre:] ** 2)))

    def _placebo_inference(self, arr, treated_index, pre) -> None:
        ratios = []
        treated_ratio = self.post_rmspe_ / max(self.pre_rmspe_, 1e-12)
        placebo_gaps = []
        for j in range(arr.shape[1]):
            if j == treated_index:
                continue
            _, gap = self._fit_one(arr, j, pre)
            pre_r = float(np.sqrt(np.mean(gap[:pre] ** 2)))
            post_r = float(np.sqrt(np.mean(gap[pre:] ** 2)))
            ratios.append(post_r / max(pre_r, 1e-12))
            placebo_gaps.append(float(gap[pre:].mean()))
        ratios_arr = np.array(ratios)
        self.placebo_p_ = float(
            (1.0 + np.sum(ratios_arr >= treated_ratio))
            / (1.0 + len(ratios_arr))
        )
        if self.variant == "conformal_inference":
            gaps = np.array(placebo_gaps)
            low_q, high_q = np.quantile(gaps, [0.05, 0.95])
            assert self.effect_ is not None
            self.ci_ = (float(self.effect_ - high_q),
                        float(self.effect_ - low_q))

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(29)
    periods, n_donors, pre = 24, 12, 12
    factors = rng.normal(size=(periods, 2))
    factors[:, 1] = np.cumsum(rng.normal(scale=0.4, size=periods))
    loadings = rng.normal(size=(n_donors + 1, 2))
    noise_all = rng.normal(scale=0.4, size=(periods, n_donors + 1))
    outcomes = factors @ loadings.T + noise_all
    true_w = np.zeros(n_donors)
    true_w[[0, 1, 2]] = [0.5, 0.3, 0.2]
    donors = outcomes[:, 1:]
    outcomes[:pre, 0] = donors[:pre] @ true_w + rng.normal(scale=0.15, size=pre)
    outcomes[pre:, 0] = donors[pre:] @ true_w + 5.0 + rng.normal(scale=0.15,
                                                                size=periods - pre)
    print("== synthetic control: true post effect 5.000, 12 donors ==")
    results = {}
    for variant in VARIANTS:
        model = SyntheticControl(variant=variant).fit(outcomes, 0, pre)
        results[variant] = model
        extra = ""
        if variant == "placebo":
            extra = f", placebo p {model.placebo_p_:.3f}"
        if variant == "conformal_inference":
            extra = f", 90% interval {model.ci_}, p {model.placebo_p_:.3f}"
        print(f"  {variant:20s} effect {model.effect_:.3f} "
              f"pre-RMSPE {model.pre_rmspe_:.3f}{extra}")
    for variant in VARIANTS:
        assert abs(results[variant].effect_ - 5.0) < 1.25, variant
    sc = results["synthetic_control"]
    donor_w = sc.weights_[1:]
    print(f"  top donor weights: {np.round(np.sort(donor_w)[::-1][:4], 3)} "
          f"(true top donors 0.5/0.3/0.2)")
    assert sc.weights_.sum() > 0.999 and sc.weights_[0] == 0.0
    assert results["placebo"].placebo_p_ <= 0.15
    ci = results["conformal_inference"].ci_
    assert ci is not None and ci[0] > 0.0 and ci[0] < 5.0 < ci[1]
    sdid = results["synthetic_did"]
    assert sdid.time_weights_ is not None
    assert abs(sdid.time_weights_.sum() - 1.0) < 1e-9
    assert abs(sdid.weights_.sum() - 1.0) < 1e-9

    refused = 0
    bad_calls = [
        lambda: SyntheticControl(variant="scm"),
        lambda: SyntheticControl(steps=0),
        lambda: SyntheticControl(seed=-1),
        lambda: SyntheticControl().fit(outcomes[:3]),
        lambda: SyntheticControl().fit(outcomes, treated_index=99),
        lambda: SyntheticControl().fit(outcomes, 0, 1),
        lambda: SyntheticControl().fit(outcomes, 0, 24),
        lambda: SyntheticControl().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("synthetic_control demo passed")


if __name__ == "__main__":
    main()
