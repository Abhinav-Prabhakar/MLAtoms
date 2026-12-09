"""A/B testing — deciding whether a difference is real, without peeking.

Chapter:   20-evaluation
Companion: ab_testing.md
Tier 2 · 5 variants: frequentist, sequential, cuped, bayesian, delta_method

All five estimate the same quantity — the treatment-minus-control effect —
and differ in what they assume around it:

    frequentist   Welch two-sample test, normal approximation
    sequential    O'Brien-Fleming alpha spending across interim looks
    cuped         CUPED: subtract theta * (pre-period deviation) first
    bayesian      posterior probability that treatment beats control
    delta_method  ratio metrics (revenue per user) via the delta method

`fit(control, treatment)` takes 1-D arrays. For `delta_method` each arm is
a `(numerator, denominator)` pair of per-user arrays. For `cuped`, pass
`pre_control`/`pre_treatment`. For `sequential`, pass `looks`: a list of
cumulative `(control, treatment)` snapshots in chronological order.
Results land in `result_` (a dict) and in the trailing-underscore attrs.
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = (
    "frequentist",
    "sequential",
    "cuped",
    "bayesian",
    "delta_method",
)


# --------------------------------------------------------------------------- #
# Normal helpers (erf CDF; bisection PPF — no SciPy needed)
# --------------------------------------------------------------------------- #
def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _two_sided_p(z: float) -> float:
    return float(min(1.0, 2.0 * (1.0 - _norm_cdf(abs(z)))))


def obf_boundaries(alpha: float, n_looks: int) -> np.ndarray:
    """O'Brien-Fleming boundaries z_{alpha/2} / sqrt(info fraction)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if isinstance(n_looks, bool) or int(n_looks) < 1:
        raise ValueError("n_looks must be a positive integer")
    crit = _norm_ppf(1.0 - alpha / 2.0)
    fractions = np.arange(1, int(n_looks) + 1) / float(n_looks)
    return crit / np.sqrt(fractions)


# --------------------------------------------------------------------------- #
# Validation and the Welch core
# --------------------------------------------------------------------------- #
def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _check_arm(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < 2:
        raise ValueError(f"{name} needs at least 2 observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _welch(control: np.ndarray, treatment: np.ndarray) -> tuple[float, float]:
    diff = float(treatment.mean() - control.mean())
    var = float(
        treatment.var(ddof=1) / treatment.size
        + control.var(ddof=1) / control.size
    )
    return diff, math.sqrt(max(var, 0.0))


def _is_binary(*arrays: np.ndarray) -> bool:
    return all(np.all(np.isin(a, [0.0, 1.0])) for a in arrays)


# --------------------------------------------------------------------------- #
# A/B test
# --------------------------------------------------------------------------- #
class ABTest:
    """Two-arm experiment analysis under one of five constructions.

    Parameters
    ----------
    variant : one of VARIANTS
    alpha : float, default 0.05
        Two-sided significance level.
    seed : int, default 0
        Seed for the Bayesian Monte Carlo draws.
    n_draws : int, default 20000
        Posterior draws for the `bayesian` variant.
    prior_alpha, prior_beta : float, default 1.0
        Beta prior for binary Bayesian analyses.
    """

    def __init__(
        self,
        variant: str = "frequentist",
        alpha: float = 0.05,
        *,
        seed: int = 0,
        n_draws: int = 20000,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(alpha, bool):
            raise ValueError("alpha must lie in (0, 1)")
        alpha_value = float(alpha)
        if not np.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if isinstance(n_draws, bool) or int(n_draws) < 100:
            raise ValueError("n_draws must be at least 100")
        if prior_alpha <= 0.0 or prior_beta <= 0.0:
            raise ValueError("Beta prior parameters must be positive")
        self.variant = variant
        self.alpha = alpha_value
        self.seed = _seed(seed)
        self.n_draws = int(n_draws)
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.estimate_: float | None = None
        self.result_: dict | None = None

    # -- entry point ------------------------------------------------------- #
    def fit(
        self,
        control,
        treatment,
        pre_control=None,
        pre_treatment=None,
        looks=None,
    ) -> ABTest:
        """Analyse the experiment; see the module docstring for shapes."""
        if self.variant == "delta_method":
            return self._fit_ratio(control, treatment)
        control = _check_arm(control, "control")
        treatment = _check_arm(treatment, "treatment")
        if self.variant == "bayesian":
            return self._fit_bayesian(control, treatment)
        if self.variant == "cuped":
            return self._fit_cuped(
                control, treatment, pre_control, pre_treatment
            )
        if self.variant == "sequential":
            return self._fit_sequential(control, treatment, looks)
        estimate, se = _welch(control, treatment)
        return self._store_normal(estimate, se)

    def _store_normal(self, estimate: float, se: float, extra=None) -> ABTest:
        if se <= 0.0:
            raise ValueError("standard error is zero; the arms are constant")
        z = estimate / se
        crit = _norm_ppf(1.0 - self.alpha / 2.0)
        p_value = _two_sided_p(z)
        self.estimate_ = float(estimate)
        self.se_ = float(se)
        self.z_ = float(z)
        self.p_value_ = float(p_value)
        self.ci_ = np.array(
            [estimate - crit * se, estimate + crit * se]
        )
        self.reject_ = bool(p_value < self.alpha)
        self.prob_better_: float | None = None
        result = {
            "estimate": self.estimate_,
            "se": self.se_,
            "z": self.z_,
            "p_value": self.p_value_,
            "ci": self.ci_,
            "reject": self.reject_,
            "variant": self.variant,
        }
        if extra:
            result.update(extra)
        self.result_ = result
        return self

    # -- CUPED ------------------------------------------------------------- #
    def _fit_cuped(self, control, treatment, pre_c, pre_t) -> ABTest:
        if pre_c is None or pre_t is None:
            raise ValueError("cuped needs pre_control and pre_treatment")
        pre_c = _check_arm(pre_c, "pre_control")
        pre_t = _check_arm(pre_t, "pre_treatment")
        if pre_c.size != control.size or pre_t.size != treatment.size:
            raise ValueError("pre-period arrays must match their arm sizes")
        pooled_pre_mean = float(
            np.concatenate([pre_c, pre_t]).mean()
        )
        num, den = 0.0, 0.0
        for y_arm, pre_arm in ((control, pre_c), (treatment, pre_t)):
            num += float(
                np.sum((pre_arm - pre_arm.mean()) * (y_arm - y_arm.mean()))
            )
            den += float(np.sum((pre_arm - pre_arm.mean()) ** 2))
        if den <= 0.0:
            raise ValueError("pre-period covariate has zero variance")
        theta = num / den
        adj_c = control - theta * (pre_c - pooled_pre_mean)
        adj_t = treatment - theta * (pre_t - pooled_pre_mean)
        estimate, se = _welch(adj_c, adj_t)
        raw_var = 0.5 * (control.var(ddof=1) + treatment.var(ddof=1))
        adj_var = 0.5 * (adj_c.var(ddof=1) + adj_t.var(ddof=1))
        reduction = 1.0 - float(adj_var / raw_var) if raw_var > 0 else 0.0
        self.theta_ = float(theta)
        return self._store_normal(
            estimate, se, {"theta": float(theta),
                           "variance_reduction": reduction}
        )

    # -- sequential -------------------------------------------------------- #
    def _fit_sequential(self, control, treatment, looks) -> ABTest:
        if looks is None:
            looks = [(control, treatment)]
        if len(looks) == 0:
            raise ValueError("looks must be a non-empty list")
        snapshots = []
        for i, pair in enumerate(looks):
            c_i = _check_arm(pair[0], f"looks[{i}] control")
            t_i = _check_arm(pair[1], f"looks[{i}] treatment")
            snapshots.append((c_i, t_i))

        def n_eff(c_arm: np.ndarray, t_arm: np.ndarray) -> float:
            return 1.0 / (1.0 / c_arm.size + 1.0 / t_arm.size)

        final_eff = n_eff(snapshots[-1][0], snapshots[-1][1])
        fractions = np.array(
            [min(n_eff(c_i, t_i) / final_eff, 1.0) for c_i, t_i in snapshots]
        )
        fractions = np.maximum.accumulate(fractions)
        crit = _norm_ppf(1.0 - self.alpha / 2.0)
        boundaries = crit / np.sqrt(fractions)
        zs_list = []
        for c_i, t_i in snapshots:
            diff_i, se_i = _welch(c_i, t_i)
            zs_list.append(diff_i / se_i if se_i > 0 else 0.0)
        zs = np.array(zs_list)
        crossed = np.flatnonzero(np.abs(zs) > boundaries)
        self.look_z_ = zs
        self.boundaries_ = boundaries
        self.info_fractions_ = fractions
        self.stopped_at_ = int(crossed[0]) if crossed.size else -1
        estimate, se = _welch(snapshots[-1][0], snapshots[-1][1])
        extra = {
            "look_z": zs,
            "boundaries": boundaries,
            "info_fractions": fractions,
            "stopped_at": self.stopped_at_,
        }
        return self._store_normal(estimate, se, extra)

    # -- Bayesian ---------------------------------------------------------- #
    def _fit_bayesian(self, control, treatment) -> ABTest:
        rng = np.random.default_rng(self.seed)
        if _is_binary(control, treatment):
            succ_c = float(control.sum())
            succ_t = float(treatment.sum())
            draw_c = rng.beta(
                self.prior_alpha + succ_c,
                self.prior_beta + control.size - succ_c,
                self.n_draws,
            )
            draw_t = rng.beta(
                self.prior_alpha + succ_t,
                self.prior_beta + treatment.size - succ_t,
                self.n_draws,
            )
        else:
            draw_c = rng.normal(
                control.mean(),
                control.std(ddof=1) / math.sqrt(control.size),
                self.n_draws,
            )
            draw_t = rng.normal(
                treatment.mean(),
                treatment.std(ddof=1) / math.sqrt(treatment.size),
                self.n_draws,
            )
        diff_draws = draw_t - draw_c
        self.estimate_ = float(treatment.mean() - control.mean())
        self.prob_better_ = float(np.mean(diff_draws > 0.0))
        tail = min(self.prob_better_, 1.0 - self.prob_better_)
        self.p_value_ = float(min(1.0, 2.0 * tail))
        self.se_ = float(np.std(diff_draws, ddof=1))
        self.z_ = self.estimate_ / self.se_ if self.se_ > 0 else 0.0
        level = self.alpha
        self.ci_ = np.quantile(
            diff_draws, [level / 2.0, 1.0 - level / 2.0]
        )
        self.reject_ = bool(self.ci_[0] > 0.0 or self.ci_[1] < 0.0)
        expected_loss = float(
            np.mean(np.maximum(-diff_draws, 0.0))
            if self.estimate_ >= 0
            else np.mean(np.maximum(diff_draws, 0.0))
        )
        self.result_ = {
            "estimate": self.estimate_,
            "se": self.se_,
            "z": float(self.z_),
            "p_value": self.p_value_,
            "ci": self.ci_,
            "reject": self.reject_,
            "variant": self.variant,
            "prob_better": self.prob_better_,
            "expected_loss": expected_loss,
        }
        return self

    # -- delta method (ratio metrics) -------------------------------------- #
    def _fit_ratio(self, control, treatment) -> ABTest:
        try:
            c_num = _check_arm(control[0], "control numerator")
            c_den = _check_arm(control[1], "control denominator")
            t_num = _check_arm(treatment[0], "treatment numerator")
            t_den = _check_arm(treatment[1], "treatment denominator")
        except TypeError as error:
            raise ValueError(
                "delta_method needs (numerator, denominator) arm pairs"
            ) from error
        if c_num.size != c_den.size or t_num.size != t_den.size:
            raise ValueError("numerator and denominator sizes must match")

        def ratio_and_var(num, den):
            if np.any(den == 0.0):
                raise ValueError("denominators must be non-zero")
            ratio = float(num.sum() / den.sum())
            resid = num - ratio * den
            var = float(
                resid.var(ddof=1) / (num.size * den.mean() ** 2)
            )
            return ratio, var

        r_c, var_c = ratio_and_var(c_num, c_den)
        r_t, var_t = ratio_and_var(t_num, t_den)
        return self._store_normal(
            r_t - r_c,
            math.sqrt(var_c + var_t),
            {"ratio_control": r_c, "ratio_treatment": r_t},
        )


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    alpha = 0.05

    # --- frequentist: hand-check z against an independent computation ---
    rng = np.random.default_rng(0)
    control = rng.normal(0.0, 1.0, 800)
    treatment = rng.normal(0.25, 1.0, 800)
    freq = ABTest("frequentist", alpha).fit(control, treatment)
    diff_manual = treatment.mean() - control.mean()
    se_manual = math.sqrt(
        treatment.var(ddof=1) / 800 + control.var(ddof=1) / 800
    )
    p_manual = _two_sided_p(diff_manual / se_manual)
    assert abs(freq.estimate_ - diff_manual) < 1e-12
    assert abs(freq.p_value_ - p_manual) < 1e-12
    assert freq.reject_ and freq.ci_[0] > 0.0
    print(f"ab: frequentist diff {freq.estimate_:.3f} se {freq.se_:.3f} "
          f"p {freq.p_value_:.4f} (manual p {p_manual:.4f})")

    # --- CUPED: a strong pre-period covariate shrinks the SE ---
    rng = np.random.default_rng(1)
    n_arm = 800
    pre_c = rng.normal(size=n_arm)
    pre_t = rng.normal(size=n_arm)
    y_c = 0.9 * pre_c + rng.normal(scale=0.3, size=n_arm)
    y_t = 0.9 * pre_t + 0.25 + rng.normal(scale=0.3, size=n_arm)
    raw = ABTest("frequentist", alpha).fit(y_c, y_t)
    cuped = ABTest("cuped", alpha).fit(
        y_c, y_t, pre_control=pre_c, pre_treatment=pre_t
    )
    assert abs(cuped.theta_ - 0.9) < 0.12, cuped.theta_
    assert cuped.se_ < 0.6 * raw.se_, (cuped.se_, raw.se_)
    assert abs(cuped.estimate_ - 0.25) < 0.08, cuped.estimate_
    print(f"ab: cuped theta {cuped.theta_:.3f} (truth 0.9), se "
          f"{raw.se_:.3f} -> {cuped.se_:.3f}, "
          f"variance reduction {cuped.result_['variance_reduction']:.2f}")

    # --- delta method: revenue per pageview ---
    rng = np.random.default_rng(2)
    n_arm = 1500
    den_c = rng.integers(1, 6, n_arm).astype(float)
    den_t = rng.integers(1, 6, n_arm).astype(float)
    num_c = 2.0 * den_c + rng.normal(scale=1.0, size=n_arm)
    num_t = 2.4 * den_t + rng.normal(scale=1.0, size=n_arm)
    delta = ABTest("delta_method", alpha).fit((num_c, den_c), (num_t, den_t))
    assert abs(delta.estimate_ - 0.4) < 0.15, delta.estimate_
    assert delta.reject_ and delta.ci_[0] > 0.0
    print(f"ab: delta method ratio diff {delta.estimate_:.3f} "
          f"(truth 0.400) se {delta.se_:.3f} ci "
          f"[{delta.ci_[0]:.3f}, {delta.ci_[1]:.3f}]")

    # --- Bayesian: Beta-Binomial on conversions ---
    rng = np.random.default_rng(3)
    conv_c = (rng.random(5000) < 0.10).astype(float)
    conv_t = (rng.random(5000) < 0.13).astype(float)
    bayes = ABTest("bayesian", alpha, seed=0).fit(conv_c, conv_t)
    assert bayes.prob_better_ > 0.99, bayes.prob_better_
    assert bayes.ci_[0] > 0.0, bayes.ci_
    print(f"ab: bayesian P(treat>control) {bayes.prob_better_:.4f} diff "
          f"{bayes.estimate_:.4f} ci [{bayes.ci_[0]:.4f}, {bayes.ci_[1]:.4f}]")

    # --- sequential vs naive peeking: Monte Carlo Type-I illustration ---
    trials, n_looks, per_look = 2000, 5, 100
    sim_rng = np.random.default_rng(4)
    inc_c = sim_rng.normal(size=(trials, n_looks, per_look))
    inc_t = sim_rng.normal(size=(trials, n_looks, per_look))
    cum_c = np.cumsum(inc_c.sum(axis=2), axis=1)
    cum_t = np.cumsum(inc_t.sum(axis=2), axis=1)
    ns = per_look * np.arange(1, n_looks + 1)
    zmat = (cum_t - cum_c) / ns * np.sqrt(ns / 2.0)
    bounds = obf_boundaries(alpha, n_looks)
    naive_rate = float(np.mean(np.any(np.abs(zmat) > 1.96, axis=1)))
    obf_rate = float(np.mean(np.any(np.abs(zmat) > bounds[None, :], axis=1)))
    final_rate = float(np.mean(np.abs(zmat[:, -1]) > 1.96))
    assert naive_rate > obf_rate + 0.04, (naive_rate, obf_rate)
    assert 0.02 <= obf_rate <= 0.09, obf_rate
    assert abs(final_rate - 0.05) <= 0.025, final_rate
    print(f"ab: sequential type-I over {trials} null trials — naive peeking "
          f"{naive_rate:.3f}, O'Brien-Fleming {obf_rate:.3f}, "
          f"final-look only {final_rate:.3f}")

    # --- sequential API on cumulative snapshots with a real effect ---
    rng = np.random.default_rng(5)
    base_c = rng.normal(0.0, 1.0, 500)
    base_t = rng.normal(0.3, 1.0, 500)
    looks = [
        (base_c[:100 * (k + 1)], base_t[:100 * (k + 1)]) for k in range(5)
    ]
    seq = ABTest("sequential", alpha).fit(base_c, base_t, looks=looks)
    assert seq.boundaries_[0] > seq.boundaries_[-1]
    print(f"ab: sequential boundaries {np.round(seq.boundaries_, 2)} "
          f"z {np.round(seq.look_z_, 2)} stopped_at {seq.stopped_at_}")

    # --- determinism of the Bayesian draws ---
    again = ABTest("bayesian", alpha, seed=0).fit(conv_c, conv_t)
    assert again.prob_better_ == bayes.prob_better_

    refused = 0
    bad_calls = [
        lambda: ABTest(variant="unknown"),
        lambda: ABTest(alpha=0.0),
        lambda: ABTest(alpha=1.0),
        lambda: ABTest(seed=-1),
        lambda: ABTest(n_draws=10),
        lambda: ABTest("frequentist").fit(control[:1], treatment[:1]),
        lambda: ABTest("frequentist").fit(control, treatment[:-1].reshape(-1, 1)),
        lambda: ABTest("cuped").fit(y_c, y_t),
        lambda: ABTest("cuped").fit(
            y_c, y_t, pre_control=pre_c[:-1], pre_treatment=pre_t
        ),
        lambda: ABTest("delta_method").fit(num_c, num_t),
        lambda: ABTest("sequential").fit(base_c, base_t, looks=[]),
        lambda: obf_boundaries(0.05, 0),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"ab: deterministic bayesian refit and {refused}/{len(bad_calls)} "
          f"malformed calls refused")
    print("ab_testing demo passed")


if __name__ == "__main__":
    main()
