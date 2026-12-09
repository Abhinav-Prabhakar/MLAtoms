"""OPTICS — one ordering, every density level read off it afterwards.

Chapter:   07-clustering
Companion: optics.md
Tier 2 · 3 variants: optics, optics_xi, reachability

OPTICS does not return clusters. It returns an ordering of the points in
which points of the same dense region sit next to each other, together with
a reachability distance for each point in that order:

    core(p)  = distance to the min_samples-th nearest neighbour of p
    reach(o, p) = max(core(o), d(o, p))

Plotting reachability against the ordering turns clusters into valleys.
A horizontal cut through the valleys (the `reachability` reading), a
DBSCAN extraction at a chosen radius (`optics`), and the xi valley
extraction (`optics_xi`) are three ways of reading the same plot, so one
data set can be clustered at several densities without re-running the
ordering — the whole point of Ankerst et al.'s algorithm.
"""

from __future__ import annotations

import heapq

import numpy as np

VARIANTS = ("optics", "optics_xi", "reachability")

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


def _unit(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in [0, 1)")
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


def _pairwise(X: np.ndarray) -> np.ndarray:
    sq = (X * X).sum(axis=1)
    d2 = sq[:, None] - 2.0 * X @ X.T + sq[None, :]
    return np.sqrt(np.maximum(d2, 0.0))


class OPTICS:
    """OPTICS ordering with three extraction readings.

    Parameters
    ----------
    variant : one of VARIANTS
        `optics` extracts clusters DBSCAN-style at `eps`. `optics_xi`
        extracts xi valleys from an upper-envelope reachability series
        (a simplified reading; see the companion note). `reachability`
        cuts the raw reachability plot at `eps`: contiguous valleys below
        the line are clusters, everything else is noise.
    min_samples : int, default 5
        Neighbour order of the core distance.
    eps : float or None, default None
        Extraction radius for `optics` and `reachability`. `None` uses
        twice the median core distance.
    xi : float, default 0.5
        Relative drop/rise that makes a reachability segment steep in the
        `optics_xi` reading. Must lie in [0, 1).
    seed : int, default 0
        OPTICS is deterministic; the seed is validated for API uniformity
        and currently unused.

    Attributes
    ----------
    ordering_ : (n,) int
        Point indices in OPTICS order.
    reachability_ : (n,) float
        Reachability distance of each point, in the original row order.
        The first ordered point has reachability inf.
    ordered_reachability_ : (n,) float
        Reachability values along the ordering (the plot itself).
    core_distances_ : (n,) float
        Core distance of each point, original row order.
    labels_ : (n,) int
        Extracted clusters, -1 for noise.
    valley_segments_ : list of (int, int)
        (start, end) positions in the ordering for the xi reading.
    """

    def __init__(
        self,
        variant: str = "optics",
        *,
        min_samples: int = 5,
        eps: float | None = None,
        xi: float = 0.5,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.min_samples = _positive_int(min_samples, "min_samples")
        if eps is not None and (
            isinstance(eps, bool) or not np.isfinite(float(eps)) or float(eps) <= 0
        ):
            raise ValueError("eps must be positive when given")
        self.eps = None if eps is None else float(eps)
        self.xi = _unit(xi, "xi")
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.ordering_: np.ndarray | None = None
        self.reachability_: np.ndarray | None = None
        self.ordered_reachability_: np.ndarray | None = None
        self.core_distances_: np.ndarray | None = None
        self.valley_segments_: list[tuple[int, int]] = []

    # ------------------------------------------------------------------ #
    # Ordering
    # ------------------------------------------------------------------ #
    def _ordering(self, D: np.ndarray):
        n = D.shape[0]
        k = min(self.min_samples, n - 1)
        sorted_d = np.sort(D, axis=1)
        core = sorted_d[:, k].copy()
        reach = np.full(n, np.inf)
        processed = np.zeros(n, dtype=bool)
        ordering: list[int] = []
        heap: list[tuple[float, int]] = []
        start = 0
        while len(ordering) < n:
            if not heap:
                start = int(np.nonzero(~processed)[0][0])
                reach[start] = np.inf
                ordering.append(start)
                processed[start] = True
                current = start
            else:
                _, current = heapq.heappop(heap)
                if processed[current]:
                    continue
                processed[current] = True
                ordering.append(current)
            for v in range(n):
                if processed[v]:
                    continue
                new_reach = max(float(core[current]), float(D[current, v]))
                if new_reach < reach[v]:
                    reach[v] = new_reach
                    heapq.heappush(heap, (new_reach, v))
        return np.array(ordering, dtype=int), reach, core

    # ------------------------------------------------------------------ #
    # Extractions
    # ------------------------------------------------------------------ #
    def _extract_dbscan(self, ordering, reach, core, eps):
        labels = np.full(ordering.size, -1, dtype=int)
        current = -1
        for pos, point in enumerate(ordering):
            if reach[point] > eps:
                if core[point] <= eps:
                    current += 1
                    labels[pos] = current
                else:
                    labels[pos] = -1
            else:
                labels[pos] = current
        return labels

    def _extract_cut(self, ordering, reach, eps):
        labels = np.full(ordering.size, -1, dtype=int)
        current = -1
        active = False
        for pos, point in enumerate(ordering):
            if reach[point] <= eps:
                if not active:
                    current += 1
                    active = True
                labels[pos] = current
            else:
                active = False
        return labels

    def _xi_segments(self, ordered_reach: np.ndarray):
        # A rolling maximum (upper envelope) preserves the isolated
        # inter-cluster spikes that a median filter would erase, while
        # flattening within-cluster jitter into short plateaus.
        finite = ordered_reach[np.isfinite(ordered_reach)]
        top = float(finite.max()) if finite.size else 1.0
        clipped = np.where(np.isfinite(ordered_reach), ordered_reach, 2.0 * top)
        n = clipped.size
        series = np.empty(n)
        for i in range(n):
            lo = max(0, i - 3)
            hi = min(n, i + 4)
            series[i] = float(clipped[lo:hi].max())
        # Compress plateaus into runs; extrema are sign changes between runs.
        run_val: list[float] = []
        run_start: list[int] = []
        run_end: list[int] = []
        for i, value in enumerate(series):
            if run_val and value == run_val[-1]:
                run_end[-1] = i
            else:
                run_val.append(float(value))
                run_start.append(i)
                run_end.append(i)
        vals = np.array(run_val)
        extrema = [0]
        for k in range(1, vals.size - 1):
            if (vals[k] - vals[k - 1]) * (vals[k + 1] - vals[k]) < 0:
                extrema.append(k)
        extrema.append(vals.size - 1)
        # Boundary peaks are envelope peaks that are steep on both sides:
        # each neighbouring valley is at most (1 - xi) of the peak. The
        # clipped first point (run 0) is a boundary by construction.
        # Clusters are the ordered runs between boundary-peak plateaus.
        bounds = [0]
        for pos in range(1, len(extrema) - 1):
            peak = extrema[pos]
            left = float(vals[extrema[pos - 1]])
            right = float(vals[extrema[pos + 1]])
            top = float(vals[peak])
            steep = left <= (1.0 - self.xi) * top and right <= (1.0 - self.xi) * top
            if top > left and top > right and steep:
                bounds.append(int(peak))
        segments: list[tuple[int, int]] = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            start = run_end[a] + 1
            end = run_start[b] - 1
            if end - start + 1 >= self.min_samples:
                segments.append((int(start), int(end)))
        tail_start = run_end[bounds[-1]] + 1
        if n - tail_start >= self.min_samples:
            segments.append((int(tail_start), n - 1))
        return segments

    def _extract_xi(self, ordering, reach):
        labels = np.full(ordering.size, -1, dtype=int)
        self.valley_segments_ = self._xi_segments(
            reach[ordering]
        )
        for cid, (lo, hi) in enumerate(self.valley_segments_):
            labels[lo:hi + 1] = cid
        return labels

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> OPTICS:
        """X: (n, d) -> ordering_ (n,), labels_ (n,)."""
        X = _check_X(X)
        n = X.shape[0]
        if self.min_samples >= n:
            raise ValueError("min_samples must be smaller than n_samples")
        D = _pairwise(X)
        ordering, reach, core = self._ordering(D)
        self.ordering_ = ordering
        self.reachability_ = reach
        self.ordered_reachability_ = reach[ordering]
        self.core_distances_ = core
        eps = self.eps
        if eps is None:
            eps = 2.0 * float(np.median(core[np.isfinite(core)]))
        self.eps_ = float(eps)
        if self.variant == "optics":
            ordered_labels = self._extract_dbscan(ordering, reach, core, eps)
            self.valley_segments_ = []
        elif self.variant == "optics_xi":
            ordered_labels = self._extract_xi(ordering, reach)
        else:
            ordered_labels = self._extract_cut(ordering, reach, eps)
            self.valley_segments_ = []
        labels = np.full(n, -1, dtype=int)
        labels[ordering] = ordered_labels
        self.labels_ = labels
        present = labels[labels >= 0]
        self.n_clusters_ = int(present.max()) + 1 if present.size else 0
        self.n_noise_ = int((labels < 0).sum())
        return self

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
    # tight blob, diffuse blob, surrounding ring: densities differ by design
    per = 120
    X_tight = rng.normal([0.0, 0.0], 0.30, size=(per, 2))
    X_diffuse = rng.normal([6.5, 0.0], 0.70, size=(per, 2))
    ang = rng.uniform(0.0, 2.0 * np.pi, per)
    X_ring = np.column_stack([np.cos(ang), np.sin(ang)]) * 1.7 + np.array(
        [3.2, 5.0]
    )
    X_ring = X_ring + rng.normal(0.0, 0.06, size=(per, 2))
    X = np.vstack([X_tight, X_diffuse, X_ring])
    truth = np.repeat(np.arange(3), per)

    model = OPTICS("optics", min_samples=6, eps=0.9).fit(X)
    score = _adjusted_rand(model.labels_, truth)
    print(
        f"optics: optics ARI {score:.3f} clusters {model.n_clusters_} "
        f"noise {model.n_noise_}"
    )
    assert model.n_clusters_ == 3, model.n_clusters_
    assert score > 0.90, score
    # the ordering is a permutation and starts with the only infinite reach
    assert np.array_equal(np.sort(model.ordering_), np.arange(X.shape[0]))
    assert np.isinf(model.ordered_reachability_[0])
    assert np.all(np.isfinite(model.ordered_reachability_[1:]))
    # core distance really is the min_samples-th neighbour distance
    D = _pairwise(X)
    check = np.sort(D, axis=1)[:, 6]
    assert np.allclose(model.core_distances_, check)
    # each reachability is realised by some earlier ordered predecessor:
    # r(p) = min over earlier o of max(core(o), d(o, p))
    pos_of = np.empty(X.shape[0], dtype=int)
    pos_of[model.ordering_] = np.arange(X.shape[0])
    for p in model.ordering_[1:]:
        earlier = model.ordering_[: pos_of[p]]
        realised = np.maximum(model.core_distances_[earlier], D[earlier, p])
        assert model.reachability_[p] <= realised.min() + 1e-9
        assert np.isclose(model.reachability_[p], realised.min())

    xi_model = OPTICS("optics_xi", min_samples=6, xi=0.5).fit(X)
    score_xi = _adjusted_rand(xi_model.labels_, truth)
    print(
        f"optics: optics_xi ARI {score_xi:.3f} "
        f"clusters {xi_model.n_clusters_} valleys {xi_model.valley_segments_}"
    )
    assert xi_model.n_clusters_ == 3, xi_model.valley_segments_
    assert score_xi > 0.85, score_xi

    cut = OPTICS("reachability", min_samples=6, eps=0.9).fit(X)
    kept = cut.labels_ >= 0
    score_cut = _adjusted_rand(cut.labels_[kept], truth[kept]) if kept.any() else 0.0
    print(
        f"optics: reachability cut ARI {score_cut:.3f} "
        f"clusters {cut.n_clusters_} kept {int(kept.sum())}/{X.shape[0]}"
    )
    assert cut.n_clusters_ >= 3, cut.n_clusters_
    assert score_cut > 0.90, score_cut
    assert np.array_equal(cut.ordering_, model.ordering_)
    assert np.allclose(cut.ordered_reachability_, model.ordered_reachability_)

    refused = 0
    bad_calls = [
        lambda: OPTICS("hdbscan"),
        lambda: OPTICS(min_samples=0),
        lambda: OPTICS(xi=1.0),
        lambda: OPTICS(xi=-0.1),
        lambda: OPTICS(eps=0.0),
        lambda: OPTICS(seed=-1),
        lambda: OPTICS(min_samples=1000).fit(X),
        lambda: OPTICS().fit(np.ones(4)),
        lambda: OPTICS().fit(np.array([[np.nan, 0.0], [0.0, 1.0]])),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused
    print("optics demo passed")


if __name__ == "__main__":
    main()
