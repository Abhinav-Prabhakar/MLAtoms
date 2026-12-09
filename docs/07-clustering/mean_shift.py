"""Mean shift — climb the kernel density estimate to its modes.

Chapter:   07-clustering
Companion: mean_shift.md
Tier 2 · 4 variants: flat, gaussian, adaptive_bandwidth, merge

Mean shift treats the data as samples from a density and moves every point
uphill on that density:

    m(x) = weighted mean of points near x, weights from the kernel
    x <- m(x)

Points that climb to the same mode form a cluster, so the number of
clusters is discovered rather than prescribed. The variants change the
kernel (flat or Gaussian), let the bandwidth follow local density
(`adaptive_bandwidth`), or merge nearby modes afterwards (`merge`).
Mode-seeking is Comaniciu and Meer's gradient ascent on a kernel density
estimate, rewritten as a fixed-point iteration.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("flat", "gaussian", "adaptive_bandwidth", "merge")

EPS = 1e-12


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _check_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n_samples, n_features)")
    if X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("X needs at least 2 rows and 1 feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = (A * A).sum(axis=1)[:, None]
    b2 = (B * B).sum(axis=1)[None, :]
    return np.maximum(a2 - 2.0 * A @ B.T + b2, 0.0)


class MeanShift:
    """Mean-shift mode seeking.

    Parameters
    ----------
    variant : one of VARIANTS
        `flat` uses a uniform kernel inside `bandwidth`. `gaussian` uses
        Gaussian weights over all points. `adaptive_bandwidth` recomputes
        at each step a bandwidth equal to the current point's
        `n_neighbors`-th neighbour distance times the multiplier in
        `bandwidth` (1.0 when `bandwidth` is None). `merge` runs Gaussian
        mean shift and then greedily
        merges modes closer than `merge_tolerance`.
    bandwidth : float or None, default None
        Kernel width. `None` estimates it as the median distance to the
        `n_neighbors`-th neighbour (for `adaptive_bandwidth` it is the
        multiplier described above).
    n_neighbors : int, default 10
        Neighbour order for bandwidth estimation.
    tol : float, default 1e-4
        Convergence threshold on the shift length.
    max_iter : int, default 100
        Iteration cap per starting point.
    merge_tolerance : float or None, default None
        Mode-merging radius for `merge`; `None` uses `bandwidth`.
    seed : int, default 0
        Validated for API uniformity; the iteration is deterministic.

    Attributes
    ----------
    labels_ : (n,) int
        Cluster of each row (modes in order of first appearance).
    cluster_centres_ : (k, d) float
        Mean of the original points in each cluster.
    modes_ : (k, d) float
        Converged mode positions after grouping/merging.
    bandwidth_ : float
        Effective fixed bandwidth (median adaptive bandwidth when adaptive).
    n_iter_ : int
        Mean number of shift iterations per point.
    converged_fraction_ : float
        Share of points whose last shift was below `tol`.
    """

    def __init__(
        self,
        variant: str = "flat",
        *,
        bandwidth: float | None = None,
        n_neighbors: int = 10,
        tol: float = 1e-4,
        max_iter: int = 100,
        merge_tolerance: float | None = None,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.bandwidth = (
            None if bandwidth is None else _positive_float(bandwidth, "bandwidth")
        )
        self.n_neighbors = _positive_int(n_neighbors, "n_neighbors")
        self.tol = _positive_float(tol, "tol")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.merge_tolerance = (
            None
            if merge_tolerance is None
            else _positive_float(merge_tolerance, "merge_tolerance")
        )
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.cluster_centres_: np.ndarray | None = None
        self.modes_: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Bandwidths
    # ------------------------------------------------------------------ #
    def _bandwidths(self, X: np.ndarray, starts: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        k = min(self.n_neighbors, n - 1)
        d2 = _sq_dists(starts, X)
        kth = np.sqrt(np.partition(d2, k, axis=1)[:, k])
        kth = np.maximum(kth, EPS)
        if self.variant == "adaptive_bandwidth":
            scale = 1.0 if self.bandwidth is None else self.bandwidth
            return kth * scale
        if self.bandwidth is not None:
            return np.full(starts.shape[0], self.bandwidth)
        estimate = float(np.median(kth))
        return np.full(starts.shape[0], max(estimate, EPS))

    # ------------------------------------------------------------------ #
    # Trajectories
    # ------------------------------------------------------------------ #
    def _run(self, X: np.ndarray, starts: np.ndarray):
        widths = self._bandwidths(X, starts)
        current = starts.copy()
        # adaptive_bandwidth recomputes h(x) at the current position each
        # step; the other variants keep a fixed width per trajectory.
        iterations = np.zeros(starts.shape[0], dtype=int)
        converged = np.zeros(starts.shape[0], dtype=bool)
        for _ in range(self.max_iter):
            if self.variant == "adaptive_bandwidth":
                widths = self._bandwidths(X, current)
            d2 = _sq_dists(current, X)
            if self.variant == "flat":
                mask = d2 <= (widths ** 2)[:, None]
                counts = mask.sum(axis=1)
                nxt = current.copy()
                nonempty = counts > 0
                nxt[nonempty] = (mask[nonempty] @ X) / counts[nonempty, None]
            else:
                scale = (2.0 * widths ** 2)[:, None]
                weights = np.exp(-d2 / np.maximum(scale, EPS))
                totals = weights.sum(axis=1)
                nxt = (weights @ X) / np.maximum(totals, EPS)[:, None]
            shift = np.linalg.norm(nxt - current, axis=1)
            done = shift < self.tol
            active = ~converged
            iterations[active] += 1
            current[active] = nxt[active]
            converged |= active & done
            if converged.all():
                break
        return current, iterations, converged, widths

    def _group_modes(self, final: np.ndarray, widths: np.ndarray):
        if self.variant == "merge":
            radius = (
                self.merge_tolerance
                if self.merge_tolerance is not None
                else float(np.median(widths))
            )
        else:
            radius = 0.25 * float(np.median(widths))
        centres: list[np.ndarray] = []
        assignment = np.empty(final.shape[0], dtype=int)
        for i, point in enumerate(final):
            found = -1
            for j, centre in enumerate(centres):
                if float(np.linalg.norm(point - centre)) <= radius:
                    found = j
                    break
            if found < 0:
                found = len(centres)
                centres.append(point.copy())
            assignment[i] = found
        return np.array(centres), assignment

    def _merge_modes(self, final: np.ndarray, assignment: np.ndarray, modes):
        if self.variant != "merge":
            return modes, assignment
        radius = (
            self.merge_tolerance
            if self.merge_tolerance is not None
            else self.bandwidth_
        )
        modes = [row.copy() for row in modes]
        changed = True
        while changed and len(modes) > 1:
            changed = False
            for i in range(len(modes)):
                hit = None
                for j in range(i + 1, len(modes)):
                    if float(np.linalg.norm(modes[i] - modes[j])) <= radius:
                        hit = j
                        break
                if hit is not None:
                    members_i = assignment == i
                    members_j = assignment == hit
                    merged = final[members_i | members_j].mean(axis=0)
                    modes[i] = merged
                    assignment[members_j] = i
                    assignment[assignment > hit] -= 1
                    del modes[hit]
                    changed = True
                    break
        return np.array(modes), assignment

    # ------------------------------------------------------------------ #
    # Fit / predict
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> MeanShift:
        """X: (n, d) -> labels_ (n,), modes_ (k, d)."""
        X = _check_X(X)
        if self.n_neighbors >= X.shape[0]:
            raise ValueError("n_neighbors must be smaller than n_samples")
        final, iterations, converged, widths = self._run(X, X)
        self.bandwidth_ = float(np.median(widths))
        modes, assignment = self._group_modes(final, widths)
        modes, assignment = self._merge_modes(final, assignment, modes)
        self.modes_ = modes
        self.labels_ = assignment
        self.n_clusters_ = int(modes.shape[0])
        self.n_iter_ = float(iterations.mean())
        self.converged_fraction_ = float(converged.mean())
        centres = np.empty((self.n_clusters_, X.shape[1]))
        for j in range(self.n_clusters_):
            centres[j] = X[assignment == j].mean(axis=0)
        self.cluster_centres_ = centres
        self._X = X
        self._final = final
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) labels by climbing from each new point."""
        if self.modes_ is None or not hasattr(self, "_X"):
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self._X.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        final, _, _, _ = self._run(self._X, X)
        d2 = _sq_dists(final, self.modes_)
        return np.argmin(d2, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _adjusted_rand(labels: np.ndarray, truth: np.ndarray) -> float:
    _, lab = np.unique(labels, return_inverse=True)
    _, tru = np.unique(truth, return_inverse=True)
    n = lab.size
    table = np.zeros((lab.max() + 1, tru.max() + 1), dtype=float)
    np.add.at(table, (lab, tru), 1.0)

    def comb2(v):
        return v * (v - 1.0) / 2.0

    sum_comb = float(comb2(table).sum())
    row_comb = float(comb2(table.sum(axis=1)).sum())
    col_comb = float(comb2(table.sum(axis=0)).sum())
    total = comb2(float(n))
    expected = row_comb * col_comb / total if total > 0 else 0.0
    maximum = 0.5 * (row_comb + col_comb)
    return 1.0 if maximum == expected else (sum_comb - expected) / (
        maximum - expected
    )


def main() -> None:
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [5.0, 0.5], [1.0, 5.0]])
    truth = np.repeat(np.arange(3), 100)
    X = centres[truth] + rng.normal(0.0, 0.55, size=(300, 2))

    # --- flat kernel at a bandwidth that spans a blob ---
    flat = MeanShift("flat", bandwidth=1.2).fit(X)
    score = _adjusted_rand(flat.labels_, truth)
    print(
        f"mean_shift: flat ARI {score:.3f} clusters {flat.n_clusters_} "
        f"bandwidth {flat.bandwidth_:.3f} iters {flat.n_iter_:.1f}"
    )
    assert flat.n_clusters_ == 3, flat.n_clusters_
    assert score > 0.95, score
    assert flat.converged_fraction_ > 0.9, flat.converged_fraction_

    # a converged Gaussian mode is a fixed point of the weighted mean
    gauss = MeanShift("gaussian", bandwidth=1.1).fit(X)
    score_g = _adjusted_rand(gauss.labels_, truth)
    h2 = 1.1 ** 2
    for mode in gauss.modes_:
        w = np.exp(-((X - mode) ** 2).sum(axis=1) / (2.0 * h2))
        fixed = (w[:, None] * X).sum(axis=0) / w.sum()
        assert float(np.linalg.norm(fixed - mode)) < 0.05, fixed - mode
    print(
        f"mean_shift: gaussian ARI {score_g:.3f} "
        f"clusters {gauss.n_clusters_} bandwidth {gauss.bandwidth_:.2f}"
    )
    assert gauss.n_clusters_ == 3, gauss.n_clusters_
    assert score_g > 0.95, score_g

    # --- adaptive bandwidth follows the local neighbour distance ---
    adapt = MeanShift("adaptive_bandwidth", bandwidth=1.5, n_neighbors=12).fit(X)
    score_a = _adjusted_rand(adapt.labels_, truth)
    print(
        f"mean_shift: adaptive_bandwidth ARI {score_a:.3f} "
        f"clusters {adapt.n_clusters_} median width {adapt.bandwidth_:.3f}"
    )
    assert adapt.n_clusters_ == 3, adapt.n_clusters_
    assert score_a > 0.90, score_a

    # --- merging collapses modes that sit within merge_tolerance ---
    merged = MeanShift("merge", bandwidth=0.9, merge_tolerance=1.2).fit(X)
    score_m = _adjusted_rand(merged.labels_, truth)
    pairwise = []
    for i in range(merged.n_clusters_):
        for j in range(i + 1, merged.n_clusters_):
            dist = float(np.linalg.norm(merged.modes_[i] - merged.modes_[j]))
            pairwise.append(dist)
    print(
        f"mean_shift: merge ARI {score_m:.3f} clusters {merged.n_clusters_} "
        f"min mode gap {min(pairwise):.2f} (tolerance 1.2)"
    )
    assert merged.n_clusters_ == 3, merged.n_clusters_
    assert score_m > 0.95, score_m
    assert min(pairwise) > 1.2, pairwise

    # wide flat kernel on a ring: local means stay on the ring's arc
    ang = rng.uniform(0.0, 2.0 * np.pi, 240)
    ring = np.column_stack([np.cos(ang), np.sin(ang)]) * 3.0
    ring = ring + rng.normal(0.0, 0.08, size=ring.shape)
    centre_blob = rng.normal(0.0, 0.35, size=(120, 2))
    Xr = np.vstack([ring, centre_blob])
    yr = np.r_[np.zeros(240, int), np.ones(120, int)]
    ring_model = MeanShift("gaussian", bandwidth=0.8).fit(Xr)
    score_r = _adjusted_rand(ring_model.labels_, yr)
    centre_labels = ring_model.labels_[240:]
    majority = int(np.bincount(centre_labels).argmax())
    centre_share = float(np.mean(centre_labels == majority))
    ring_in_centre = float(np.mean(ring_model.labels_[:240] == majority))
    print(
        f"mean_shift: gaussian ring+centre ARI {score_r:.3f} "
        f"clusters {ring_model.n_clusters_} centre share {centre_share:.2f} "
        f"ring in centre cluster {ring_in_centre:.2f}"
    )
    # The ring legitimately splits into arc modes (ARI penalises that);
    # what must hold is that the centre blob keeps its own pure cluster.
    assert centre_share > 0.90, centre_share
    assert ring_in_centre < 0.05, ring_in_centre

    assert np.array_equal(flat.predict(X), flat.labels_) or (
        _adjusted_rand(flat.predict(X), truth) > 0.95
    )
    again = MeanShift("flat", bandwidth=1.2, seed=0).fit(X)
    assert np.array_equal(again.labels_, flat.labels_)

    refused = 0
    bad_calls = [
        lambda: MeanShift("epanechnikov"),
        lambda: MeanShift(bandwidth=0.0),
        lambda: MeanShift(tol=0.0),
        lambda: MeanShift(max_iter=0),
        lambda: MeanShift(n_neighbors=0),
        lambda: MeanShift(seed=-1),
        lambda: MeanShift(merge_tolerance=-1.0),
        lambda: MeanShift(n_neighbors=1000).fit(X),
        lambda: MeanShift().fit(np.ones(5)),
        lambda: MeanShift().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: MeanShift().predict(X),
        lambda: flat.predict(np.ones((3, 5))),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("mean_shift demo passed")


if __name__ == "__main__":
    main()
