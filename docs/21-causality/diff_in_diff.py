"""Difference-in-differences — TWFE, event studies and staggered adoption.

Chapter:   21-causality
Companion: diff_in_diff.md
Tier 2 · 5 variants: twfe, event_study, staggered, synthetic_did,
parallel_trends_test
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = (
    "twfe",
    "event_study",
    "staggered",
    "synthetic_did",
    "parallel_trends_test",
)


def _chi2_sf(stat: float, df: int) -> float:
    """Chi-square survival function via the regularised gamma function."""
    if stat <= 0:
        return 1.0
    a, x = 0.5 * df, 0.5 * stat
    if x < a + 1.0:
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-14:
                break
        prob = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return float(np.clip(1.0 - prob, 0.0, 1.0))
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 501):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    value = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return float(np.clip(value, 0.0, 1.0))


def _project_simplex(vector: np.ndarray) -> np.ndarray:
    sorted_v = np.sort(vector)[::-1]
    cumulative = np.cumsum(sorted_v) - 1.0
    indices = np.arange(1, len(vector) + 1)
    theta = np.max(np.flatnonzero(sorted_v - cumulative / indices > 0))
    threshold = cumulative[theta] / float(theta + 1)
    return np.maximum(vector - threshold, 0.0)


def _simplex_weights(target: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Weights w >= 0, sum w = 1 minimising ||target - w @ features||^2.

    `features` is (k, m): k candidate series of length m. Projected
    gradient descent with the exact Lipschitz step from the Gram matrix.
    """
    gram = features @ features.T
    lipschitz = 2.0 * float(np.linalg.eigvalsh(gram).max()) + 1e-12
    weights = np.full(features.shape[0], 1.0 / features.shape[0])
    rhs = features @ target
    for _ in range(800):
        grad = 2.0 * (gram @ weights - rhs)
        weights = _project_simplex(weights - grad / lipschitz)
    return weights


class DiffInDiff:
    """Panel difference-in-differences estimators.

    Parameters
    ----------
    variant : one of VARIANTS
        `twfe` regresses the outcome on unit and time fixed effects plus
        the treatment indicator. `event_study` replaces the indicator by
        relative-time dummies (reference period -1). `staggered` averages
        Callaway-Sant'Anna group-time effects against not-yet-treated
        controls. `synthetic_did` adds simplex unit and time weights.
        `parallel_trends_test` reports a joint Wald test of the event
        study's pre-treatment coefficients (TWFE point estimate).
    window : int, default 3
        Relative periods shown each side in the event study.
    seed : int, default 0
        Accepted for consistency; all variants are deterministic.
        (`synthetic_did` weight optimisation is deterministic too.)

    Notes
    -----
    `fit(outcome, unit, time, treated, adoption_time)` takes (n,) arrays;
    `unit` holds labels (any hashable), `time` is numeric, `treated` is
    the ever-treated flag (constant within unit), and `adoption_time` is
    a scalar, a dict unit -> adoption time, or a per-observation array.
    Attributes: `effect_`, `standard_error_`, `event_coefs_` (dict),
    `pretrend_stat_`, `pretrend_p_`, `group_time_effects_` (dict),
    `unit_weights_`, `time_weights_`.
    """

    def __init__(self, variant: str = "twfe", *, window: int = 3, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError("window must be a positive integer")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.window = int(window)
        self.seed = int(seed)
        self.effect_: float | None = None
        self.standard_error_: float | None = None
        self.event_coefs_: dict[int, float] | None = None
        self.pretrend_stat_: float | None = None
        self.pretrend_p_: float | None = None
        self.group_time_effects_: dict[tuple[float, float], float] | None = None
        self.unit_weights_: np.ndarray | None = None
        self.time_weights_: np.ndarray | None = None

    # -- data plumbing ----------------------------------------------------- #
    def _prepare(self, outcome, unit, time, treated, adoption_time):
        y = np.asarray(outcome, dtype=float)
        t_arr = np.asarray(time, dtype=float)
        tr = np.asarray(treated, dtype=float)
        unit_arr = np.asarray(unit, dtype=object)
        for name, arr in (("outcome", y), ("time", t_arr), ("treated", tr)):
            if arr.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must contain only finite values")
        if unit_arr.ndim != 1 or len(unit_arr) != len(y):
            raise ValueError("unit must be 1-D and align with outcome")
        if not (len(y) == len(t_arr) == len(tr)) or len(y) < 20:
            raise ValueError("panel arrays must align, n >= 20")
        if not np.all(np.isin(tr, (0.0, 1.0))):
            raise ValueError("treated must contain only 0 and 1")
        uniques, codes = np.unique(unit_arr, return_inverse=True)
        n_units = len(uniques)
        treated_unit = np.zeros(n_units)
        adopt_unit = np.full(n_units, np.inf)
        for j in range(n_units):
            mask = codes == j
            if len(np.unique(tr[mask])) > 1:
                raise ValueError("treated must be constant within a unit")
            treated_unit[j] = tr[mask][0]
        if isinstance(adoption_time, dict):
            for key, value in adoption_time.items():
                hits = np.flatnonzero(uniques == key)
                if len(hits) == 0:
                    raise ValueError(f"adoption_time names unknown unit {key!r}")
                adopt_unit[hits[0]] = float(value)
        elif np.isscalar(adoption_time):
            adopt_unit[treated_unit == 1.0] = float(adoption_time)
        else:
            adopt_arr = np.asarray(adoption_time, dtype=float)
            if adopt_arr.ndim != 1 or len(adopt_arr) != len(y):
                raise ValueError("adoption_time array must align with outcome")
            for j in range(n_units):
                values = np.unique(adopt_arr[codes == j])
                if len(values) > 1:
                    raise ValueError(
                        "adoption_time must be constant within a unit"
                    )
                adopt_unit[j] = values[0]
        if (treated_unit == 1.0).sum() < 1 or (treated_unit == 0.0).sum() < 1:
            raise ValueError("need at least one treated and one control unit")
        times = np.unique(t_arr)
        if len(times) < 3:
            raise ValueError("need at least 3 distinct time periods")
        return y, codes, t_arr, tr, uniques, treated_unit, adopt_unit, times

    @staticmethod
    def _fe_design(codes, t_idx, n_units, n_times, extra):
        parts = [np.ones(len(codes))]
        for j in range(1, n_units):
            parts.append((codes == j).astype(float))
        for s in range(1, n_times):
            parts.append((t_idx == s).astype(float))
        if extra is not None and extra.shape[1]:
            parts.extend(extra[:, k] for k in range(extra.shape[1]))
        return np.column_stack(parts)

    @staticmethod
    def _ols(design, target):
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        dof = max(len(target) - int(np.linalg.matrix_rank(design)), 1)
        sigma2 = float(resid @ resid / dof)
        gram_inv = np.linalg.pinv(design.T @ design)
        cov = sigma2 * gram_inv
        return coef, resid, cov

    # -- variant engines --------------------------------------------------- #
    def fit(self, outcome, unit, time, treated, adoption_time):
        """Fit the panel. Arrays (n,); adoption scalar, dict or array."""
        (y, codes, t_arr, tr, uniques, treated_unit,
         adopt_unit, times) = self._prepare(
            outcome, unit, time, treated, adoption_time)
        n_units, n_times = len(uniques), len(times)
        time_index = {value: i for i, value in enumerate(times)}
        t_idx = np.array([time_index[v] for v in t_arr])
        adopt_obs = adopt_unit[codes]
        d_col = (tr * (t_arr >= adopt_obs)).astype(float)
        self.event_coefs_ = None
        self.group_time_effects_ = None
        self.unit_weights_ = self.time_weights_ = None
        self.pretrend_stat_ = self.pretrend_p_ = None

        if self.variant in ("twfe", "parallel_trends_test"):
            design = self._fe_design(codes, t_idx, n_units, n_times,
                                     d_col.reshape(-1, 1))
            coef, _, cov = self._ols(design, y)
            self.effect_ = float(coef[-1])
            self.standard_error_ = float(np.sqrt(max(cov[-1, -1], 0.0)))
            if self.variant == "parallel_trends_test":
                self._pretrend_test(y, codes, t_idx, t_arr, tr, adopt_obs,
                                    n_units, n_times)
            return self

        if self.variant == "event_study":
            self._event_study(y, codes, t_idx, t_arr, tr, adopt_obs,
                               n_units, n_times)
            post = [v for k, v in self.event_coefs_.items() if k >= 0]
            self.effect_ = float(np.mean(post)) if post else None
            return self

        if self.variant == "staggered":
            self._staggered(y, codes, t_arr, treated_unit, adopt_unit, times)
            return self

        # synthetic_did: balanced panel required.
        self._synthetic_did(y, codes, t_idx, treated_unit, adopt_unit, times)
        return self

    def _event_columns(self, t_arr, tr, adopt_obs):
        rel = np.where(tr == 1.0, t_arr - adopt_obs, np.inf)
        keys = [k for k in range(-self.window, self.window + 1) if k != -1]
        cols = np.column_stack([(rel == k).astype(float) for k in keys])
        return keys, cols

    def _event_study(self, y, codes, t_idx, t_arr, tr, adopt_obs, n_units, n_times):
        keys, cols = self._event_columns(t_arr, tr, adopt_obs)
        design = self._fe_design(codes, t_idx, n_units, n_times, cols)
        coef, resid, cov = self._ols(design, y)
        start = design.shape[1] - len(keys)
        self.event_coefs_ = {int(k): float(coef[start + i])
                             for i, k in enumerate(keys)}
        self.event_cov_ = cov[start:, start:]
        self.event_resid_ = resid
        return coef

    def _pretrend_test(self, y, codes, t_idx, t_arr, tr, adopt_obs,
                       n_units, n_times):
        self._event_study(y, codes, t_idx, t_arr, tr, adopt_obs,
                          n_units, n_times)
        keys = sorted(k for k in self.event_coefs_ if k < -1)
        if not keys:
            raise ValueError("window must reach at least 2 pre periods")
        idx = [sorted(k for k in self.event_coefs_ if k != -1).index(k)
               for k in keys]
        beta = np.array([self.event_coefs_[k] for k in keys])
        sub = self.event_cov_[np.ix_(idx, idx)]
        stat = float(beta @ np.linalg.pinv(sub) @ beta)
        self.pretrend_stat_ = stat
        self.pretrend_p_ = _chi2_sf(stat, len(keys))

    def _staggered(self, y, codes, t_arr, treated_unit, adopt_unit, times):
        cell: dict[tuple[int, float], float] = {}
        for j in range(len(treated_unit)):
            for value in times:
                mask = (codes == j) & (t_arr == value)
                if mask.sum() != 1:
                    raise ValueError(
                        "staggered needs a balanced panel (one obs per "
                        "unit-period)"
                    )
                cell[(j, value)] = float(y[mask][0])
        effects: dict[tuple[float, float], float] = {}
        total, weight_total = 0.0, 0.0
        cohorts = sorted(set(adopt_unit[treated_unit == 1.0].tolist()))
        for g in cohorts:
            members = np.flatnonzero(
                (treated_unit == 1.0) & (adopt_unit == g))
            pre_times = times[times < g]
            if len(pre_times) == 0:
                continue
            pre = pre_times.max()
            for value in times[times >= g]:
                controls = np.flatnonzero(
                    (adopt_unit > value) | (treated_unit == 0.0))
                if len(controls) == 0:
                    continue
                delta_treated = np.mean(
                    [cell[(j, value)] - cell[(j, pre)] for j in members])
                delta_control = np.mean(
                    [cell[(j, value)] - cell[(j, pre)] for j in controls])
                att = float(delta_treated - delta_control)
                effects[(float(g), float(value))] = att
                weight = float(len(members))
                total += weight * att
                weight_total += weight
        if weight_total == 0:
            raise ValueError("no cohort has a pre period and a control")
        self.group_time_effects_ = effects
        self.effect_ = float(total / weight_total)
        self.standard_error_ = None

    def _synthetic_did(self, y, codes, t_idx, treated_unit, adopt_unit, times):
        n_units = len(treated_unit)
        n_times = len(times)
        matrix = np.empty((n_units, n_times))
        for j in range(n_units):
            for s in range(n_times):
                mask = (codes == j) & (t_idx == s)
                if mask.sum() != 1:
                    raise ValueError("synthetic_did needs a balanced panel")
                matrix[j, s] = y[mask][0]
        treated_units = np.flatnonzero(treated_unit == 1.0)
        donor_units = np.flatnonzero(treated_unit == 0.0)
        adopt = adopt_unit[treated_units]
        if len(np.unique(adopt)) != 1:
            raise ValueError("synthetic_did here needs a common adoption time")
        adopt_time = float(adopt[0])
        hits = np.flatnonzero(times == adopt_time)
        if len(hits) == 0:
            raise ValueError("adoption time is not an observed period")
        split = int(hits[0])
        if split < 1 or split >= n_times:
            raise ValueError("adoption must leave pre and post periods")
        treated_mean = matrix[treated_units].mean(axis=0)
        donors = matrix[donor_units]
        unit_w = _simplex_weights(treated_mean[:split], donors[:, :split])
        time_w = _simplex_weights(
            donors[:, split:].mean(axis=1), donors[:, :split].T
        )
        donor_path = unit_w @ donors
        effect = float(
            (treated_mean[split:].mean() - time_w @ treated_mean[:split])
            - (donor_path[split:].mean() - time_w @ donor_path[:split])
        )
        self.unit_weights_ = unit_w
        self.time_weights_ = time_w
        self.effect_ = effect
        self.standard_error_ = None

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def _panel(rng, n_units, times, treated_units, adopt, effect, trend=0.0):
    unit_fe = rng.normal(scale=2.0, size=n_units)
    rows_y, rows_u, rows_t, rows_tr = [], [], [], []
    for j in range(n_units):
        is_tr = j in treated_units
        start = adopt.get(j, 10**9) if isinstance(adopt, dict) else adopt
        for s in times:
            value = unit_fe[j] + 0.4 * s + trend * s * (1.0 if is_tr else 0.0)
            if is_tr and s >= start:
                value += effect
            value += rng.normal(scale=0.5)
            rows_y.append(value)
            rows_u.append(j)
            rows_t.append(float(s))
            rows_tr.append(1.0 if is_tr else 0.0)
    return (np.array(rows_y), np.array(rows_u), np.array(rows_t),
            np.array(rows_tr))


def main() -> None:
    rng = np.random.default_rng(19)
    print("== difference-in-differences: true effect 3.000 ==")
    times = list(range(10))
    y, u, tt, tr = _panel(rng, 40, times, set(range(10)), 6, 3.0)
    twfe = DiffInDiff(variant="twfe").fit(y, u, tt, tr, 6)
    print(f"  twfe: {twfe.effect_:.3f} (SE {twfe.standard_error_:.3f})")
    assert abs(twfe.effect_ - 3.0) < 0.30

    es = DiffInDiff(variant="event_study", window=3).fit(y, u, tt, tr, 6)
    pre = [es.event_coefs_[k] for k in (-3, -2)]
    post = [es.event_coefs_[k] for k in (0, 1, 2, 3)]
    print(f"  event_study: pre {np.round(pre, 3)}, post mean "
          f"{np.mean(post):.3f}, effect attr {es.effect_:.3f}")
    assert all(abs(v) < 0.45 for v in pre)
    assert abs(float(np.mean(post)) - 3.0) < 0.35

    pt = DiffInDiff(variant="parallel_trends_test", window=3).fit(
        y, u, tt, tr, 6)
    print(f"  parallel_trends_test: stat {pt.pretrend_stat_:.3f}, "
          f"p {pt.pretrend_p_:.3f}")
    assert pt.pretrend_p_ > 0.05

    y_bad, u_bad, tt_bad, tr_bad = _panel(
        rng, 40, times, set(range(10)), 6, 3.0, trend=0.60)
    bad = DiffInDiff(variant="parallel_trends_test", window=3).fit(
        y_bad, u_bad, tt_bad, tr_bad, 6)
    print(f"  violated trends: stat {bad.pretrend_stat_:.2f}, "
          f"p {bad.pretrend_p_:.2e}")
    assert bad.pretrend_p_ < 0.01

    print("== staggered adoption: cohorts at t=7, 11, 15, effect 3.000 ==")
    adopt_map = {}
    for j in range(60):
        if j < 10:
            adopt_map[j] = 7
        elif j < 20:
            adopt_map[j] = 11
        elif j < 30:
            adopt_map[j] = 15
    y_s, u_s, tt_s, tr_s = _panel(
        rng, 60, list(range(20)), set(adopt_map), adopt_map, 3.0)
    stag = DiffInDiff(variant="staggered").fit(y_s, u_s, tt_s, tr_s, adopt_map)
    print(f"  staggered (not-yet-treated controls): {stag.effect_:.3f} "
          f"over {len(stag.group_time_effects_)} group-times")
    assert abs(stag.effect_ - 3.0) < 0.35
    stag_twfe = DiffInDiff(variant="twfe").fit(y_s, u_s, tt_s, tr_s, adopt_map)
    print(f"  twfe on the same homogeneous-effect panel: "
          f"{stag_twfe.effect_:.3f}")
    assert abs(stag_twfe.effect_ - 3.0) < 0.40

    print("== synthetic DiD: true effect 4.000 ==")
    y_sd, u_sd, tt_sd, tr_sd = _panel(
        rng, 30, list(range(10)), set(range(5)), 6, 4.0)
    sdid = DiffInDiff(variant="synthetic_did").fit(y_sd, u_sd, tt_sd, tr_sd, 6)
    print(f"  synthetic_did: {sdid.effect_:.3f}, "
          f"unit weights sum {sdid.unit_weights_.sum():.6f}, "
          f"time weights sum {sdid.time_weights_.sum():.6f}")
    assert abs(sdid.effect_ - 4.0) < 0.60
    assert abs(sdid.unit_weights_.sum() - 1.0) < 1e-9
    assert abs(sdid.time_weights_.sum() - 1.0) < 1e-6

    assert abs(_chi2_sf(0.0, 3) - 1.0) < 1e-12
    assert 0.04 < _chi2_sf(7.815, 3) < 0.06

    refused = 0
    bad_calls = [
        lambda: DiffInDiff(variant="did"),
        lambda: DiffInDiff(window=0),
        lambda: DiffInDiff(seed=-1),
        lambda: DiffInDiff().fit(y[:10], u[:10], tt[:10], tr[:10], 6),
        lambda: DiffInDiff().fit(y, u, tt, tr[:10], 6),
        lambda: DiffInDiff().fit(y, u, tt, np.full(len(y), 1.0), 6),
        lambda: DiffInDiff().fit(y, u, tt, tr, {999: 6}),
        lambda: DiffInDiff().effect,
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("diff_in_diff demo passed")


if __name__ == "__main__":
    main()
