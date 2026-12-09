"""Hypothesis tests — exact small-sample p-values, multiplicity included.

Chapter:   20-evaluation
Companion: hypothesis_tests.md
Tier 2 · 6 variants: mcnemar, wilcoxon, permutation, t_test, friedman,
holm_bonferroni

    mcnemar           paired binary classifiers, exact binomial on discordants
    wilcoxon          signed-rank test; exact sign-flip enumeration for n <= 20
    permutation       two-sample (or paired) permutation test on the mean
    t_test            Welch or paired t, p-values via the incomplete beta
    friedman          blocked multi-treatment ranks, chi-square p-value
    holm_bonferroni   step-down multiplicity control over a family of p-values

`HypothesisTest(variant).run(...)` dispatches on the variant; argument
shapes per variant are documented on each `run_*` method. The t and
chi-square distributions are computed from the regularised incomplete
beta/gamma functions (continued fractions), so no SciPy is needed.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

VARIANTS = (
    "mcnemar",
    "wilcoxon",
    "permutation",
    "t_test",
    "friedman",
    "holm_bonferroni",
)


# --------------------------------------------------------------------------- #
# Special functions: incomplete beta / gamma, t and chi-square tails
# --------------------------------------------------------------------------- #
def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, tiny = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _gammaincc_reg(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x)."""
    if x < 0.0 or a <= 0.0:
        raise ValueError("need a > 0 and x >= 0")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        # Series for the lower function P, then return 1 - P.
        ap = a
        total = 1.0 / a
        delta = total
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-14:
                break
        lower = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return float(min(max(1.0 - lower, 0.0), 1.0))
    # Continued fraction for Q directly.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    upper = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return float(min(max(upper, 0.0), 1.0))


def _t_two_sided_p(t_stat: float, df: float) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t_stat * t_stat)
    return float(_betainc_reg(x, df / 2.0, 0.5))


def _t_ppf(p: float, df: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    lo, hi = -100.0, 100.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        x = df / (df + mid * mid)
        ib = _betainc_reg(x, df / 2.0, 0.5)
        cdf = 1.0 - 0.5 * ib if mid >= 0 else 0.5 * ib
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _chi2_sf(x: float, df: float) -> float:
    return _gammaincc_reg(df / 2.0, x / 2.0)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _check_1d(values, name: str, minimum: int = 2) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < minimum:
        raise ValueError(f"{name} needs at least {minimum} values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties sharing their mean rank."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i: j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _binom_two_sided_le(k_min: int, n: int) -> float:
    """Exact two-sided binomial p-value at p = 1/2 for a split at k_min."""
    if n == 0:
        return 1.0
    logs = []
    for i in range(k_min + 1):
        logs.append(
            math.lgamma(n + 1)
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            - n * math.log(2.0)
        )
    mx = max(logs)
    total = math.exp(mx) * sum(math.exp(v - mx) for v in logs)
    return float(min(1.0, 2.0 * total))


# --------------------------------------------------------------------------- #
# Test battery
# --------------------------------------------------------------------------- #
class HypothesisTest:
    """One hypothesis test (or, for `holm_bonferroni`, a correction).

    Parameters
    ----------
    variant : one of VARIANTS
    alpha : float, default 0.05
    seed : int, default 0
        Seed for Monte Carlo permutation runs.
    n_permutations : int, default 9999
        Permutation replicates when exact enumeration is too large.
    """

    def __init__(
        self,
        variant: str = "permutation",
        alpha: float = 0.05,
        *,
        seed: int = 0,
        n_permutations: int = 9999,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(alpha, bool):
            raise ValueError("alpha must lie in (0, 1)")
        alpha_value = float(alpha)
        if not np.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.variant = variant
        self.alpha = alpha_value
        self.seed = _seed(seed)
        self.n_permutations = _positive_int(n_permutations, "n_permutations")
        self.result_: dict | None = None

    def _finish(self, result: dict) -> dict:
        result["reject"] = bool(result["p_value"] < self.alpha)
        result["variant"] = self.variant
        self.result_ = result
        return result

    def run(self, *args, **kwargs) -> dict:
        """Dispatch to the selected test; see `run_<variant>` docstrings."""
        method = getattr(self, f"run_{self.variant}")
        return method(*args, **kwargs)

    # -- McNemar ----------------------------------------------------------- #
    def run_mcnemar_counts(self, b: int, c: int) -> dict:
        """Exact McNemar from discordant counts `b` and `c`."""
        for name, val in (("b", b), ("c", c)):
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"{name} must be a non-negative integer")
            if int(val) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        b_int, c_int = int(b), int(c)
        n_disc = b_int + c_int
        if n_disc == 0:
            return self._finish(
                {"statistic": 0.0, "p_value": 1.0, "b": b_int, "c": c_int}
            )
        stat = (b_int - c_int) ** 2 / n_disc
        p_value = _binom_two_sided_le(min(b_int, c_int), n_disc)
        return self._finish(
            {"statistic": float(stat), "p_value": p_value,
             "b": b_int, "c": c_int}
        )

    def run_mcnemar(self, pred_a, pred_b, y_true) -> dict:
        """McNemar comparing two classifiers on the same labelled rows.

        `b` counts rows only A gets wrong, `c` rows only B gets wrong.
        """
        a = np.asarray(pred_a)
        b_pred = np.asarray(pred_b)
        y = np.asarray(y_true)
        if a.shape != y.shape or b_pred.shape != y.shape:
            raise ValueError("pred_a, pred_b and y_true must share a shape")
        if a.size < 2:
            raise ValueError("mcnemar needs at least 2 rows")
        wrong_a = a != y
        wrong_b = b_pred != y
        b_count = int(np.sum(wrong_a & ~wrong_b))
        c_count = int(np.sum(~wrong_a & wrong_b))
        return self.run_mcnemar_counts(b_count, c_count)

    # -- Wilcoxon signed-rank ---------------------------------------------- #
    def run_wilcoxon(self, *args) -> dict:
        """Wilcoxon signed-rank on differences (one array, or `x - y`)."""
        if len(args) == 1:
            diffs = _check_1d(args[0], "differences")
        elif len(args) == 2:
            x = _check_1d(args[0], "x")
            y = _check_1d(args[1], "y")
            if x.shape != y.shape:
                raise ValueError("x and y must have the same shape")
            diffs = x - y
        else:
            raise ValueError("wilcoxon takes one or two arrays")
        nonzero = diffs[diffs != 0.0]
        if nonzero.size == 0:
            raise ValueError("all differences are zero; test is undefined")
        ranks = _rankdata(np.abs(nonzero))
        w_plus = float(ranks[nonzero > 0].sum())
        n = nonzero.size
        exact = n <= 20
        if exact:
            dist = np.array([0.0])
            for r in ranks:
                dist = np.concatenate([dist, dist + r])
            p_ge = float(np.mean(dist >= w_plus - 1e-12))
            p_le = float(np.mean(dist <= w_plus + 1e-12))
            p_value = min(1.0, 2.0 * min(p_ge, p_le))
            method = "exact_enumeration"
        else:
            _, tie_counts = np.unique(nonzero, return_counts=True)
            tie_term = float(np.sum(tie_counts**3 - tie_counts) / 48.0)
            mean_w = n * (n + 1) / 4.0
            var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term
            sd_w = math.sqrt(max(var_w, 0.0))
            if sd_w <= 0.0:
                raise ValueError("wilcoxon variance is zero (all ties)")
            z = (w_plus - mean_w)
            z -= 0.5 * math.copysign(1.0, z) if z != 0.0 else 0.0
            p_value = 2.0 * (1.0 - _norm_cdf(abs(z / sd_w)))
            method = "normal_approximation"
        return self._finish(
            {
                "statistic": float(min(w_plus, n * (n + 1) / 2.0 - w_plus)),
                "p_value": float(p_value),
                "w_plus": w_plus,
                "n": int(n),
                "method": method,
            }
        )

    # -- Permutation ------------------------------------------------------- #
    def run_permutation(self, *args, paired: bool = False) -> dict:
        """Permutation test on the mean difference.

        Two arrays: two-sample test. `paired=True` with one difference
        array: sign-flip test. Exact when the enumeration is small
        (<= 20000 splits), otherwise Monte Carlo with `n_permutations`.
        """
        if paired:
            if len(args) != 1:
                raise ValueError("paired permutation takes one array")
            diffs = _check_1d(args[0], "differences")
            stat = float(np.mean(diffs))
            n = diffs.size
            if 2**n <= 20000:
                hits, total = 0, 0
                for signs in itertools.product([-1.0, 1.0], repeat=n):
                    total += 1
                    perm_stat = float(np.mean(diffs * np.array(signs)))
                    if abs(perm_stat) >= abs(stat) - 1e-15:
                        hits += 1
                p_value = hits / total
                method = "exact_enumeration"
            else:
                rng = np.random.default_rng(self.seed)
                signs = rng.choice(
                    [-1.0, 1.0], size=(self.n_permutations, n)
                )
                perm_stats = signs @ diffs / n
                hits = int(np.sum(np.abs(perm_stats) >= abs(stat)))
                p_value = (hits + 1.0) / (self.n_permutations + 1.0)
                method = "monte_carlo"
            return self._finish(
                {"statistic": stat, "p_value": float(p_value),
                 "method": method}
            )
        if len(args) != 2:
            raise ValueError("permutation takes two arrays (or paired=True)")
        a = _check_1d(args[0], "a")
        b = _check_1d(args[1], "b")
        stat = float(b.mean() - a.mean())
        pooled = np.concatenate([a, b])
        total_assignments = math.comb(pooled.size, a.size)
        if total_assignments <= 20000:
            hits = 0
            for idx in itertools.combinations(range(pooled.size), a.size):
                mask = np.zeros(pooled.size, dtype=bool)
                mask[list(idx)] = True
                perm_stat = float(pooled[~mask].mean() - pooled[mask].mean())
                if abs(perm_stat) >= abs(stat) - 1e-15:
                    hits += 1
            p_value = hits / total_assignments
            method = "exact_enumeration"
        else:
            rng = np.random.default_rng(self.seed)
            hits = 0
            for _ in range(self.n_permutations):
                perm = rng.permutation(pooled)
                perm_stat = float(
                    perm[a.size:].mean() - perm[: a.size].mean()
                )
                if abs(perm_stat) >= abs(stat):
                    hits += 1
            p_value = (hits + 1.0) / (self.n_permutations + 1.0)
            method = "monte_carlo"
        return self._finish(
            {"statistic": stat, "p_value": float(p_value), "method": method}
        )

    # -- t-test ------------------------------------------------------------ #
    def run_t_test(self, *args, paired: bool = False) -> dict:
        """Welch two-sample t (default) or paired/one-sample t."""
        if paired:
            if len(args) == 1:
                diffs = _check_1d(args[0], "differences")
            elif len(args) == 2:
                x = _check_1d(args[0], "x")
                y = _check_1d(args[1], "y")
                if x.shape != y.shape:
                    raise ValueError("x and y must have the same shape")
                diffs = x - y
            else:
                raise ValueError("paired t_test takes one or two arrays")
            n = diffs.size
            sd = float(diffs.std(ddof=1))
            if sd <= 0.0:
                raise ValueError("differences are constant; t is undefined")
            estimate = float(diffs.mean())
            se = sd / math.sqrt(n)
            t_stat = estimate / se
            df = float(n - 1)
        else:
            if len(args) != 2:
                raise ValueError("t_test takes two arrays (or paired=True)")
            a = _check_1d(args[0], "a")
            b = _check_1d(args[1], "b")
            estimate = float(b.mean() - a.mean())
            va = float(a.var(ddof=1) / a.size)
            vb = float(b.var(ddof=1) / b.size)
            se = math.sqrt(va + vb)
            if se <= 0.0:
                raise ValueError("both arms are constant; t is undefined")
            t_stat = estimate / se
            df = (va + vb) ** 2 / (
                va**2 / (a.size - 1) + vb**2 / (b.size - 1)
            )
        p_value = _t_two_sided_p(t_stat, df)
        crit = _t_ppf(1.0 - self.alpha / 2.0, df)
        result = self._finish(
            {
                "statistic": float(t_stat),
                "p_value": float(p_value),
                "estimate": estimate,
                "se": float(se),
                "df": float(df),
                "ci": np.array([estimate - crit * se, estimate + crit * se]),
            }
        )
        return result

    # -- Friedman ---------------------------------------------------------- #
    def run_friedman(self, matrix) -> dict:
        """Friedman test on a `(n_blocks, k_treatments)` matrix."""
        M = np.asarray(matrix, dtype=float)
        if M.ndim != 2:
            raise ValueError("matrix must be 2-D of shape (n_blocks, k)")
        n_blocks, k = M.shape
        if n_blocks < 2 or k < 2:
            raise ValueError("friedman needs >= 2 blocks and >= 2 treatments")
        if not np.all(np.isfinite(M)):
            raise ValueError("matrix must be finite")
        ranks = np.array([_rankdata(row) for row in M])
        rank_sums = ranks.sum(axis=0)
        stat = 12.0 / (n_blocks * k * (k + 1)) * float(
            np.sum(rank_sums**2)
        ) - 3.0 * n_blocks * (k + 1)
        stat = max(stat, 0.0)
        df = k - 1
        p_value = _chi2_sf(stat, df)
        return self._finish(
            {
                "statistic": float(stat),
                "p_value": float(p_value),
                "rank_sums": rank_sums,
                "df": df,
            }
        )

    # -- Holm-Bonferroni --------------------------------------------------- #
    def run_holm_bonferroni(self, p_values) -> dict:
        """Holm step-down correction over a family of p-values.

        Returns `reject` per hypothesis and Holm-adjusted p-values
        (monotone step-down, clipped to [0, 1]).
        """
        p = np.asarray(p_values, dtype=float)
        if p.ndim != 1 or p.size == 0:
            raise ValueError("p_values must be a non-empty 1-D array")
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("p_values must lie in [0, 1]")
        m = p.size
        order = np.argsort(p)
        sorted_p = p[order]
        adjusted_sorted = np.empty(m)
        running = 0.0
        for i, pv in enumerate(sorted_p):
            running = max(running, (m - i) * pv)
            adjusted_sorted[i] = min(running, 1.0)
        adjusted = np.empty(m)
        adjusted[order] = adjusted_sorted
        reject_sorted = np.zeros(m, dtype=bool)
        # Step-down: reject while the i-th smallest (0-based) beats
        # alpha / (m - i); stop at the first non-rejection.
        for i, pv in enumerate(sorted_p):
            if pv <= self.alpha / (m - i):
                reject_sorted[i] = True
            else:
                break
        reject = np.empty(m, dtype=bool)
        reject[order] = reject_sorted
        result = {
            "statistic": float(np.max(adjusted)) if m else 0.0,
            "p_value": float(np.min(p)),
            "reject": reject,
            "adjusted_p": adjusted,
            "n_hypotheses": int(m),
        }
        # Holm reports a family verdict, not a single reject flag.
        self.result_ = {**result, "variant": self.variant}
        return self.result_


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    alpha = 0.05

    # --- distribution machinery against textbook table values ---
    assert abs(_t_two_sided_p(2.306, 8) - 0.05) < 0.002
    assert abs(_chi2_sf(3.841, 1) - 0.05) < 0.002
    assert abs(_chi2_sf(5.991, 2) - 0.05) < 0.002
    print("tests: t(8) 2.306 -> p~0.050 and chi2 table values check out")

    # --- McNemar: exact binomial vs brute-force sign enumeration ---
    b_disc, c_disc = 2, 8
    mc = HypothesisTest("mcnemar", alpha).run_mcnemar_counts(b_disc, c_disc)
    n_disc = b_disc + c_disc
    hits = 0
    for signs in itertools.product([0, 1], repeat=n_disc):
        if sum(signs) <= min(b_disc, c_disc) or sum(signs) >= max(b_disc, c_disc):
            hits += 1
    p_brute = hits / 2**n_disc
    assert abs(mc["p_value"] - p_brute) < 1e-12, (mc["p_value"], p_brute)
    print(f"tests: mcnemar b={b_disc} c={c_disc} p {mc['p_value']:.4f} "
          f"(brute force {p_brute:.4f})")

    # McNemar through classifier predictions with the same discordants.
    y = np.zeros(20, dtype=int)
    pred_a = y.copy()
    pred_b = y.copy()
    pred_a[:b_disc] = 1            # A wrong, B right on 2 rows
    pred_b[b_disc: b_disc + c_disc] = 1  # B wrong, A right on 8 rows
    mc2 = HypothesisTest("mcnemar", alpha).run(pred_a, pred_b, y)
    assert (mc2["b"], mc2["c"]) == (b_disc, c_disc)
    assert abs(mc2["p_value"] - mc["p_value"]) < 1e-12
    print("tests: mcnemar via predictions recovers the same counts")

    # --- Wilcoxon: exact enumeration vs brute-force sign flips ---
    diffs = np.array([3.0, -1.0, 4.0, 2.0, -0.5, 5.0, 1.5, 2.5])
    wil = HypothesisTest("wilcoxon", alpha).run(diffs)
    abs_sorted = np.sort(np.abs(diffs))
    ranks_demo = np.array(
        [int(np.sum(abs_sorted < v)) + 1 for v in np.abs(diffs)], dtype=float
    )
    w_obs = float(ranks_demo[diffs > 0].sum())
    dist_hits_ge = dist_hits_le = 0
    for signs in itertools.product([0.0, 1.0], repeat=diffs.size):
        w_perm = float(np.sum(ranks_demo * np.array(signs)))
        dist_hits_ge += w_perm >= w_obs - 1e-12
        dist_hits_le += w_perm <= w_obs + 1e-12
    p_brute_w = min(1.0, 2.0 * min(dist_hits_ge, dist_hits_le) / 2**diffs.size)
    assert abs(wil["p_value"] - p_brute_w) < 1e-12, (wil["p_value"], p_brute_w)
    print(f"tests: wilcoxon W+ {w_obs:.1f} p {wil['p_value']:.4f} "
          f"(brute force {p_brute_w:.4f})")

    # Wilcoxon normal approximation on a larger paired sample.
    rng = np.random.default_rng(0)
    paired_diffs = rng.normal(0.4, 1.0, 60)
    wil_big = HypothesisTest("wilcoxon", alpha).run(paired_diffs)
    assert wil_big["method"] == "normal_approximation" and wil_big["reject"]
    print(f"tests: wilcoxon n=60 normal approx p {wil_big['p_value']:.4f}")

    # --- Permutation: exact enumeration vs brute-force relabelling ---
    a_small = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    b_small = a_small + 3.0
    perm = HypothesisTest("permutation", alpha).run(a_small, b_small)
    pooled = np.concatenate([a_small, b_small])
    obs = float(b_small.mean() - a_small.mean())
    hits = 0
    total = 0
    for idx in itertools.combinations(range(16), 8):
        mask = np.zeros(16, dtype=bool)
        mask[list(idx)] = True
        total += 1
        stat = float(pooled[~mask].mean() - pooled[mask].mean())
        hits += abs(stat) >= abs(obs) - 1e-15
    p_brute_p = hits / total
    assert perm["method"] == "exact_enumeration"
    assert abs(perm["p_value"] - p_brute_p) < 1e-12
    print(f"tests: permutation p {perm['p_value']:.5f} "
          f"(brute force {p_brute_p:.5f} over {total} splits)")

    # Permutation Monte Carlo on a null sample should not reject usually.
    rng = np.random.default_rng(1)
    null_a = rng.normal(size=40)
    null_b = rng.normal(size=40)
    perm_mc = HypothesisTest("permutation", alpha, seed=0).run(null_a, null_b)
    assert perm_mc["method"] == "monte_carlo"
    print(f"tests: permutation MC null p {perm_mc['p_value']:.3f}")

    # --- t-test: Welch and paired agree with the hand computation ---
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 1.0, 50)
    yv = rng.normal(0.5, 1.0, 50)
    welch = HypothesisTest("t_test", alpha).run(x, yv)
    va = x.var(ddof=1) / x.size
    vb = yv.var(ddof=1) / yv.size
    t_manual = (yv.mean() - x.mean()) / math.sqrt(va + vb)
    df_manual = (va + vb) ** 2 / (va**2 / 49 + vb**2 / 49)
    assert abs(welch["statistic"] - t_manual) < 1e-10
    assert abs(welch["p_value"] - _t_two_sided_p(t_manual, df_manual)) < 1e-10
    paired = HypothesisTest("t_test", alpha).run(yv - x, paired=True)
    print(f"tests: welch t {welch['statistic']:.3f} df {welch['df']:.1f} "
          f"p {welch['p_value']:.4f}; paired t {paired['statistic']:.3f} "
          f"p {paired['p_value']:.4f}")

    # --- Friedman: planted treatment effect across blocks ---
    rng = np.random.default_rng(3)
    blocks = rng.normal(size=(30, 1)) + np.array([[0.0, 0.5, 1.0]])
    blocks = blocks + rng.normal(scale=0.5, size=(30, 3))
    fried = HypothesisTest("friedman", alpha).run(blocks)
    assert fried["reject"] and fried["p_value"] < 0.001, fried["p_value"]
    rng = np.random.default_rng(4)
    null_blocks = rng.normal(size=(30, 3))
    fried_null = HypothesisTest("friedman", alpha).run(null_blocks)
    print(f"tests: friedman Q {fried['statistic']:.2f} "
          f"p {fried['p_value']:.2e} (null blocks p "
          f"{fried_null['p_value']:.3f})")
    assert fried_null["p_value"] > 0.01

    # --- Holm: hand-worked family, then a FWER simulation ---
    pvals = np.array([0.01, 0.04, 0.03, 0.005, 0.20])
    holm = HypothesisTest("holm_bonferroni", alpha).run(pvals)
    expected_reject = np.array([True, False, False, True, False])
    assert np.array_equal(holm["reject"], expected_reject), holm["reject"]
    assert np.all(np.diff(holm["adjusted_p"][np.argsort(pvals)]) >= -1e-15)
    print(f"tests: holm rejects {np.flatnonzero(holm['reject']).tolist()} "
          f"of {pvals.tolist()} at alpha={alpha}")

    rng = np.random.default_rng(5)
    families = rng.random((2000, 10))
    holm_fwer = 0
    naive_fwer = 0
    for row in families:
        res = HypothesisTest("holm_bonferroni", alpha).run(row)
        holm_fwer += bool(np.any(res["reject"]))
        naive_fwer += bool(np.any(row < alpha))
    holm_rate = holm_fwer / 2000
    naive_rate = naive_fwer / 2000
    assert 0.02 <= holm_rate <= 0.08, holm_rate
    assert naive_rate > 0.25, naive_rate
    print(f"tests: holm FWER {holm_rate:.3f} vs uncorrected {naive_rate:.3f} "
          f"over 2000 null families of 10")

    refused = 0
    bad_calls = [
        lambda: HypothesisTest(variant="unknown"),
        lambda: HypothesisTest(alpha=1.0),
        lambda: HypothesisTest(seed=-1),
        lambda: HypothesisTest("mcnemar").run_mcnemar_counts(-1, 3),
        lambda: HypothesisTest("mcnemar").run_mcnemar_counts(2.5, 3),
        lambda: HypothesisTest("wilcoxon").run(np.zeros(5)),
        lambda: HypothesisTest("wilcoxon").run(np.ones(3), np.ones(4)),
        lambda: HypothesisTest("permutation").run(a_small),
        lambda: HypothesisTest("t_test").run(x),
        lambda: HypothesisTest("t_test").run(
            np.full(10, 1.0), np.full(10, 1.0)
        ),
        lambda: HypothesisTest("friedman").run(np.ones((5, 1))),
        lambda: HypothesisTest("holm_bonferroni").run(np.array([0.1, 1.5])),
        lambda: HypothesisTest("holm_bonferroni").run(np.array([])),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"tests: {refused}/{len(bad_calls)} malformed calls refused")
    print("hypothesis_tests demo passed")


if __name__ == "__main__":
    main()
