"""Drift detection — is the stream still the data I trained on?

Chapter:   20-evaluation
Companion: drift_detection.md
Tier 2 · 7 variants: adwin, ddm, eddm, ks, psi, mmd, page_hinkley

Four variants watch a stream one point at a time and raise an alarm when
the distribution moves underneath them; three compare a reference batch
against a current batch. All share the same contract: an alarm trades
detection delay against false alarms, and the threshold is that trade.

    adwin        adaptive window, variance-aware bound on every split
    ddm          error-rate monitor (p + 3s against its running minimum)
    eddm         spacing between successive errors shrinks under drift
    page_hinkley cumulative-sum test on the mean
    ks           two-sample Kolmogorov-Smirnov statistic with p-value
    psi          population stability index over reference quantile bins
    mmd          kernel two-sample test with a permutation p-value

Streaming variants consume scalars via `update(x)`. Batch variants compare
`fit(reference)` against `detect(current)`. `run(stream)` drives either
style and returns the first alarm index, or -1 when there is none.
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = (
    "adwin",
    "ddm",
    "eddm",
    "ks",
    "psi",
    "mmd",
    "page_hinkley",
)
STREAMING = frozenset(["adwin", "ddm", "eddm", "page_hinkley"])
BATCH = frozenset(["ks", "psi", "mmd"])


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


def _probability(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must lie in (0, 1)")
    out = float(value)
    if not np.isfinite(out) or not 0.0 < out < 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
    return out


def _check_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < 5:
        raise ValueError(f"{name} needs at least 5 values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _check_2d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array of shape (n, d)")
    if arr.shape[0] < 5:
        raise ValueError(f"{name} needs at least 5 rows")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


# --------------------------------------------------------------------------- #
# Batch statistics (also usable as standalone functions)
# --------------------------------------------------------------------------- #
def ks_drift(reference, current, alpha: float = 0.01) -> dict:
    """Two-sample KS statistic and asymptotic Kolmogorov p-value."""
    ref = _check_1d(reference, "reference")
    cur = _check_1d(current, "current")
    alpha = _probability(alpha, "alpha")
    values = np.unique(np.concatenate([ref, cur]))
    cdf_ref = np.searchsorted(np.sort(ref), values, side="right") / ref.size
    cdf_cur = np.searchsorted(np.sort(cur), values, side="right") / cur.size
    stat = float(np.max(np.abs(cdf_ref - cdf_cur)))
    ne = ref.size * cur.size / (ref.size + cur.size)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * stat
    if lam <= 0.0:
        p_value = 1.0
    else:
        terms = np.array(
            [
                ((-1.0) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
                for k in range(1, 101)
            ]
        )
        p_value = float(np.clip(2.0 * terms.sum(), 0.0, 1.0))
    crit = math.sqrt(-0.5 * math.log(alpha / 2.0)) * math.sqrt(
        (ref.size + cur.size) / (ref.size * cur.size)
    )
    return {
        "statistic": stat,
        "p_value": p_value,
        "threshold": float(crit),
        "drift": bool(stat > crit),
    }


def psi_drift(reference, current, threshold: float = 0.25) -> dict:
    """Population stability index over reference-decile bins."""
    ref = _check_1d(reference, "reference")
    cur = _check_1d(current, "current")
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be positive")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, 11)))
    if edges.size < 3:
        raise ValueError("reference is too concentrated for decile bins")
    inner = edges[1:-1]
    ref_counts = np.bincount(
        np.digitize(ref, inner), minlength=edges.size - 1
    ).astype(float)
    cur_counts = np.bincount(
        np.digitize(cur, inner), minlength=edges.size - 1
    ).astype(float)
    ref_prop = (ref_counts + 0.5) / (ref.size + 0.5 * ref_counts.size)
    cur_prop = (cur_counts + 0.5) / (cur.size + 0.5 * cur_counts.size)
    stat = float(
        np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
    )
    return {
        "statistic": stat,
        "p_value": float("nan"),
        "threshold": float(threshold),
        "drift": bool(stat > threshold),
    }


def _mmd2(K: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    Kaa = K[np.ix_(idx_a, idx_a)]
    Kbb = K[np.ix_(idx_b, idx_b)]
    Kab = K[np.ix_(idx_a, idx_b)]
    na, nb = idx_a.size, idx_b.size
    term_a = (Kaa.sum() - np.trace(Kaa)) / (na * (na - 1))
    term_b = (Kbb.sum() - np.trace(Kbb)) / (nb * (nb - 1))
    return float(term_a + term_b - 2.0 * Kab.mean())


def mmd_drift(
    reference, current, alpha: float = 0.05, seed: int = 0, n_permutations: int = 199
) -> dict:
    """Unbiased MMD^2 (RBF, median bandwidth) with permutation p-value."""
    ref = _check_2d(reference, "reference")
    cur = _check_2d(current, "current")
    if ref.shape[1] != cur.shape[1]:
        raise ValueError("reference and current must share the same width")
    alpha = _probability(alpha, "alpha")
    seed = _seed(seed)
    n_permutations = _positive_int(n_permutations, "n_permutations")
    pooled = np.vstack([ref, cur])
    n = pooled.shape[0]
    sq = (
        np.sum(pooled**2, axis=1)[:, None]
        + np.sum(pooled**2, axis=1)[None, :]
        - 2.0 * (pooled @ pooled.T)
    )
    sq = np.maximum(sq, 0.0)
    off_diag = sq[np.triu_indices(n, k=1)]
    bandwidth = float(np.median(np.sqrt(off_diag))) or 1.0
    K = np.exp(-sq / (2.0 * bandwidth**2))
    idx_a = np.arange(ref.shape[0])
    idx_b = np.arange(ref.shape[0], n)
    stat = _mmd2(K, idx_a, idx_b)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        perm_stat = _mmd2(K, perm[: ref.shape[0]], perm[ref.shape[0]:])
        if perm_stat >= stat:
            hits += 1
    p_value = (hits + 1.0) / (n_permutations + 1.0)
    return {
        "statistic": float(stat),
        "p_value": float(p_value),
        "threshold": float(alpha),
        "drift": bool(p_value < alpha),
    }


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class DriftDetector:
    """Streaming or batch drift detector under one of seven constructions.

    Parameters
    ----------
    variant : one of VARIANTS
    delta : float, default 0.002
        ADWIN confidence parameter (smaller is more conservative).
    min_samples : int, default 30
        Minimum observations before any alarm can fire.
    alpha : float, default 0.01
        Significance level for `ks`; `mmd` uses its own default via
        `detect` unless `alpha` is passed there. Kept single for the
        shared constructor shape.
    threshold : float, default 12.0
        Page-Hinkley alarm height (in units of the stream).
    ph_delta : float, default 0.2
        Page-Hinkley slack subtracted every step.
    psi_threshold : float, default 0.25
        PSI value counted as drift.
    batch_size : int, default 50
        Points buffered by batch variants inside `update`/`run`.
    seed : int, default 0
        Seed for the MMD permutation stream.
    n_permutations : int, default 199
        Permutations for the MMD p-value.
    """

    def __init__(
        self,
        variant: str = "adwin",
        *,
        delta: float = 0.002,
        min_samples: int = 30,
        alpha: float = 0.01,
        threshold: float = 12.0,
        ph_delta: float = 0.2,
        psi_threshold: float = 0.25,
        batch_size: int = 50,
        seed: int = 0,
        n_permutations: int = 199,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        delta_value = float(delta)
        if not np.isfinite(delta_value) or not 0.0 < delta_value < 1.0:
            raise ValueError("delta must lie in (0, 1)")
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("threshold must be positive")
        if not np.isfinite(ph_delta) or ph_delta < 0.0:
            raise ValueError("ph_delta must be non-negative")
        if not np.isfinite(psi_threshold) or psi_threshold <= 0.0:
            raise ValueError("psi_threshold must be positive")
        self.variant = variant
        self.delta = delta_value
        self.min_samples = _positive_int(min_samples, "min_samples")
        self.alpha = _probability(alpha, "alpha")
        self.threshold = float(threshold)
        self.ph_delta = float(ph_delta)
        self.psi_threshold = float(psi_threshold)
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.seed = _seed(seed)
        self.n_permutations = _positive_int(n_permutations, "n_permutations")
        self.reference_: np.ndarray | None = None
        self.alarms_: list[int] = []
        self._reset_stream()

    def _reset_stream(self) -> None:
        self.n_seen_ = 0
        self._window: list[float] = []
        self._buffer: list[float] = []
        # DDM state
        self._ddm_n = 0
        self._ddm_errors = 0.0
        self._ddm_p_min = math.inf
        self._ddm_s_min = math.inf
        # EDDM state
        self._eddm_errors = 0
        self._eddm_last = -1
        self._eddm_distances: list[float] = []
        self._eddm_max_level = 0.0
        # Page-Hinkley state
        self._ph_n = 0
        self._ph_sum = 0.0
        self._ph = 0.0
        self._ph_min = 0.0

    def fit(self, reference) -> DriftDetector:
        """Store the reference batch and reset the stream state."""
        if self.variant == "mmd":
            self.reference_ = _check_2d(reference, "reference")
        else:
            self.reference_ = _check_1d(reference, "reference")
        self.alarms_ = []
        self._reset_stream()
        return self

    def _alarm(self) -> bool:
        self.alarms_.append(self.n_seen_ - 1)
        return True

    # -- streaming updates ------------------------------------------------- #
    def update(self, x: float) -> bool:
        """Ingest one scalar; return True exactly when an alarm fires."""
        if isinstance(x, bool) or not np.isfinite(float(x)):
            raise ValueError("x must be a finite number")
        value = float(x)
        self.n_seen_ += 1
        if self.variant == "adwin":
            return self._update_adwin(value)
        if self.variant == "ddm":
            return self._update_ddm(value)
        if self.variant == "eddm":
            return self._update_eddm(value)
        if self.variant == "page_hinkley":
            return self._update_ph(value)
        # Batch variants buffer until a full batch is available.
        self._buffer.append(value)
        if len(self._buffer) >= self.batch_size:
            current = np.array(self._buffer)
            self._buffer = []
            return bool(self.detect(current)["drift"])
        return False

    def _update_adwin(self, value: float) -> bool:
        self._window.append(value)
        w = np.asarray(self._window)
        n = w.size
        if n < 2 * self.min_samples:
            return False
        csum = np.concatenate([[0.0], np.cumsum(w)])
        csum2 = np.concatenate([[0.0], np.cumsum(w**2)])
        best_excess = 0.0
        best_split = -1
        log_term = math.log(4.0 * n / self.delta)
        value_range = float(w.max() - w.min())
        for s in range(self.min_samples, n - self.min_samples + 1):
            n0, n1 = s, n - s
            mean0 = csum[s] / n0
            mean1 = (csum[n] - csum[s]) / n1
            var0 = max(csum2[s] / n0 - mean0**2, 0.0)
            var1 = max((csum2[n] - csum2[s]) / n1 - mean1**2, 0.0)
            var_diff = var0 / n0 + var1 / n1
            m = n0 * n1 / (n0 + n1)
            # Empirical-Bernstein-style bound (variance-aware): the classic
            # ADWIN Hoeffding bound assumes values in [0, 1]; scaling it by
            # the window range makes it far too wide on unbounded streams.
            eps = math.sqrt(var_diff * log_term) + (
                value_range * log_term / (6.0 * m)
            )
            excess = abs(mean0 - mean1) - eps
            if excess > best_excess:
                best_excess = excess
                best_split = s
        if best_split < 0:
            return False
        # Drop the pre-change part and keep only the post-change window.
        self._window = self._window[best_split:]
        return self._alarm()

    def _update_ddm(self, value: float) -> bool:
        err = min(max(value, 0.0), 1.0)
        self._ddm_n += 1
        self._ddm_errors += err
        if self._ddm_n < self.min_samples:
            return False
        p = self._ddm_errors / self._ddm_n
        s = math.sqrt(max(p * (1.0 - p), 0.0) / self._ddm_n)
        if p + s < self._ddm_p_min + self._ddm_s_min:
            self._ddm_p_min, self._ddm_s_min = p, s
        if p + s >= self._ddm_p_min + 3.0 * self._ddm_s_min:
            self._ddm_n = 0
            self._ddm_errors = 0.0
            self._ddm_p_min = math.inf
            self._ddm_s_min = math.inf
            return self._alarm()
        return False

    def _update_eddm(self, value: float) -> bool:
        if value > 0.5:
            idx = self.n_seen_ - 1
            if self._eddm_last >= 0:
                self._eddm_distances.append(float(idx - self._eddm_last))
            self._eddm_last = idx
            self._eddm_errors += 1
        if len(self._eddm_distances) < 10 or self._eddm_errors < self.min_samples:
            return False
        dist = np.asarray(self._eddm_distances)
        level = float(dist.mean() + 2.0 * dist.std())
        if level > self._eddm_max_level:
            self._eddm_max_level = level
        if (
            self._eddm_max_level > 0.0
            and level < 0.95 * self._eddm_max_level
        ):
            self._eddm_errors = 0
            self._eddm_last = -1
            self._eddm_distances = []
            self._eddm_max_level = 0.0
            return self._alarm()
        return False

    def _update_ph(self, value: float) -> bool:
        self._ph_n += 1
        self._ph_sum += value
        mean = self._ph_sum / self._ph_n
        self._ph += value - mean - self.ph_delta
        self._ph_min = min(self._ph_min, self._ph)
        fired = self._ph - self._ph_min > self.threshold
        if fired and self.n_seen_ >= self.min_samples:
            self._ph_n = 0
            self._ph_sum = 0.0
            self._ph = 0.0
            self._ph_min = 0.0
            return self._alarm()
        return False

    # -- batch comparison -------------------------------------------------- #
    def detect(self, current) -> dict:
        """Compare `current` with the fitted reference (batch variants)."""
        if self.reference_ is None:
            raise RuntimeError("call fit before detect")
        if self.variant == "ks":
            return ks_drift(self.reference_, current, self.alpha)
        if self.variant == "psi":
            return psi_drift(
                self.reference_, current, self.psi_threshold
            )
        if self.variant == "mmd":
            cur = np.asarray(current, dtype=float)
            if cur.ndim == 1:
                cur = cur.reshape(-1, 1)
            return mmd_drift(
                self.reference_,
                cur,
                alpha=0.05,
                seed=self.seed,
                n_permutations=self.n_permutations,
            )
        raise ValueError(
            f"{self.variant} is a streaming detector; use update/run"
        )

    def run(self, stream) -> int:
        """Feed a 1-D stream; return the first alarm index or -1."""
        values = np.asarray(stream, dtype=float)
        if values.ndim != 1:
            raise ValueError("stream must be a 1-D array")
        if not np.all(np.isfinite(values)):
            raise ValueError("stream must be finite")
        for value in values:
            if self.update(float(value)):
                return self.n_seen_ - 1
        return -1


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(123)
    pre = rng.normal(0.0, 1.0, 200)
    post = rng.normal(1.0, 1.0, 200)
    values = np.concatenate([pre, post])

    adwin = DriftDetector("adwin", delta=0.001, min_samples=25)
    first = adwin.run(values)
    print(f"drift: adwin first alarm at {first} (change at 200)")
    assert 200 <= first < 300, first

    ph = DriftDetector("page_hinkley", threshold=12.0, ph_delta=0.2)
    first_ph = ph.run(values)
    print(f"drift: page_hinkley first alarm at {first_ph} (change at 200)")
    assert 200 <= first_ph < 280, first_ph

    err_rng = np.random.default_rng(456)
    errors = np.concatenate(
        [
            (err_rng.random(200) < 0.10).astype(float),
            (err_rng.random(200) < 0.45).astype(float),
        ]
    )
    ddm = DriftDetector("ddm", min_samples=30)
    first_ddm = ddm.run(errors)
    print(f"drift: ddm first alarm at {first_ddm} (change at 200)")
    assert 200 <= first_ddm < 340, first_ddm

    eddm = DriftDetector("eddm", min_samples=30)
    first_eddm = eddm.run(errors)
    print(f"drift: eddm first alarm at {first_eddm} (change at 200)")
    assert 200 <= first_eddm < 400, first_eddm

    # No drift: a fresh stream from the same distribution stays quiet.
    quiet = np.random.default_rng(789).normal(0.0, 1.0, 400)
    for variant, kwargs in (
        ("adwin", {"delta": 0.001, "min_samples": 25}),
        ("page_hinkley", {"threshold": 12.0, "ph_delta": 0.2}),
    ):
        det = DriftDetector(variant, **kwargs)
        idx = det.run(quiet)
        print(f"drift: {variant} on stationary stream alarms at {idx}")
        assert idx == -1, (variant, idx)

    # Batch variants: reference vs same-distribution and shifted batches.
    ref = np.random.default_rng(11).normal(0.0, 1.0, 300)
    same = np.random.default_rng(12).normal(0.0, 1.0, 300)
    shifted = np.random.default_rng(13).normal(0.8, 1.0, 300)
    for variant in ("ks", "psi"):
        det = DriftDetector(variant).fit(ref)
        res_same = det.detect(same)
        res_shift = det.detect(shifted)
        print(f"drift: {variant} stat same {res_same['statistic']:.3f} "
              f"shifted {res_shift['statistic']:.3f} "
              f"drift same={res_same['drift']} shifted={res_shift['drift']}")
        assert not res_same["drift"] and res_shift["drift"], variant
    ks_res = ks_drift(ref, same)
    assert ks_res["p_value"] > 0.01, ks_res

    ref2 = np.random.default_rng(21).normal(size=(200, 2))
    same2 = np.random.default_rng(22).normal(size=(200, 2))
    shift2 = same2.copy()
    shift2[:, 0] += 0.7
    mmd_det = DriftDetector("mmd", seed=0, n_permutations=199).fit(ref2)
    res_same = mmd_det.detect(same2)
    res_shift = mmd_det.detect(shift2)
    print(f"drift: mmd stat same {res_same['statistic']:.4f} "
          f"(p {res_same['p_value']:.3f}) shifted "
          f"{res_shift['statistic']:.4f} (p {res_shift['p_value']:.3f})")
    assert not res_same["drift"] and res_shift["drift"]

    # Batch variants through run(): buffered windows against the reference.
    buffered = DriftDetector("ks", batch_size=50).fit(ref)
    idx_buf = buffered.run(np.concatenate([same[:100], shifted[:100]]))
    print(f"drift: ks buffered run first alarm at {idx_buf}")
    assert idx_buf >= 100, idx_buf

    refused = 0
    bad_calls = [
        lambda: DriftDetector(variant="unknown"),
        lambda: DriftDetector(delta=0.0),
        lambda: DriftDetector(delta=1.5),
        lambda: DriftDetector(min_samples=0),
        lambda: DriftDetector(alpha=1.0),
        lambda: DriftDetector(threshold=0.0),
        lambda: DriftDetector(ph_delta=-1.0),
        lambda: DriftDetector("adwin").update(float("nan")),
        lambda: DriftDetector("adwin").detect(values),
        lambda: DriftDetector("ks").detect(same),
        lambda: DriftDetector("adwin").run(values.reshape(2, -1)),
        lambda: ks_drift(ref[:3], same),
        lambda: psi_drift(np.full(50, 1.0), same),
        lambda: mmd_drift(ref2, same2[:, :1]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"drift: {refused}/{len(bad_calls)} malformed calls refused")
    print("drift_detection demo passed")


if __name__ == "__main__":
    main()
