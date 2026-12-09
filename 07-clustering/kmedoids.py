"""k-medoids — centres that must be real points.

Chapter:   07-clustering
Companion: kmedoids.md
Tier 2 · 5 variants: pam, voronoi_iteration, clara, clarans, alternating

k-medoids minimises the sum of distances to the nearest medoid:

    J(M) = sum_i min_{m in M} D[i, m]

where each medoid `m` is the index of an actual row of `X`. The medoid
constraint is the point: a centre dragged by outliers, as a mean is, cannot
happen, because the centre must sit on data. The variants differ in how they
search the combinatorial space of medoid sets: exact swap search (pam),
alternating assignment and exact medoid updates (voronoi_iteration), one
swap at a time (alternating), and the two sampling schemes of Schubert
et al. and Ng and Han (clara, clarans).
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "pam",
    "voronoi_iteration",
    "clara",
    "clarans",
    "alternating",
)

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
    """Euclidean distances, shape (n, n)."""
    sq = (X * X).sum(axis=1)
    d2 = sq[:, None] - 2.0 * X @ X.T + sq[None, :]
    return np.sqrt(np.maximum(d2, 0.0))


def _cost(D: np.ndarray, medoids: np.ndarray) -> float:
    return float(D[:, medoids].min(axis=1).sum())


def _labels_from(D: np.ndarray, medoids: np.ndarray) -> np.ndarray:
    return np.argmin(D[:, medoids], axis=1)


class KMedoids:
    """k-medoids clustering with five search strategies.

    Parameters
    ----------
    variant : one of VARIANTS
        `pam` is BUILD followed by best-improvement SWAP. `voronoi_iteration`
        alternates nearest-medoid assignment with exact per-cluster medoid
        updates. `alternating` accepts the first improving swap found in a
        fixed scan order (see the companion note). `clara` runs the Voronoi
        iteration on subsamples. `clarans` runs randomised swap search.
    n_clusters : int, default 3
        Number of medoids `k`.
    max_iter : int, default 100
        Iteration cap for the deterministic variants.
    sample_size : int or None, default None
        Subsample size for `clara`; `None` uses min(n, 60) or 5k, whichever
        is larger.
    n_init : int, default 5
        Subsamples for `clara`, restarts for `clarans`.
    max_swaps : int, default 300
        Swap proposals for `clarans`.
    seed : int, default 0
        Seed for every stochastic step.

    Attributes
    ----------
    labels_ : (n,) int
        Cluster index of each row, 0..k-1 in medoid order.
    medoid_indices_ : (k,) int
        Row indices of the medoids.
    medoids_ : (k, d) float
        The medoid rows themselves.
    cost_ : float
        Total distance to the nearest medoid.
    cost_history_ : list of float
        Cost after each accepted round (monotone for pam/voronoi_iteration).
    """

    def __init__(
        self,
        variant: str = "pam",
        *,
        n_clusters: int = 3,
        max_iter: int = 100,
        sample_size: int | None = None,
        n_init: int = 5,
        max_swaps: int = 300,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_clusters = _positive_int(n_clusters, "n_clusters")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.sample_size = (
            None if sample_size is None else _positive_int(sample_size, "sample_size")
        )
        self.n_init = _positive_int(n_init, "n_init")
        self.max_swaps = _positive_int(max_swaps, "max_swaps")
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.medoid_indices_: np.ndarray | None = None
        self.medoids_: np.ndarray | None = None
        self.cost_: float | None = None
        self.cost_history_: list[float] = []

    # ------------------------------------------------------------------ #
    # Search primitives on a distance matrix
    # ------------------------------------------------------------------ #
    def _build(self, D: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        k = self.n_clusters
        first = int(np.argmin(D.sum(axis=1)))
        medoids = [first]
        current = D[:, first].copy()
        for _ in range(1, k):
            cand = np.minimum(current[:, None], D).sum(axis=0)
            cand[medoids] = np.inf
            nxt = int(np.argmin(cand))
            medoids.append(nxt)
            current = np.minimum(current, D[:, nxt])
        return np.array(medoids, dtype=int)

    def _best_swap(self, D, medoids):
        """Best single swap (out_position, in_index, new_cost)."""
        n = D.shape[0]
        best_cost = _cost(D, medoids)
        best_pair = None
        best_new = best_cost
        in_medoid = np.zeros(n, dtype=bool)
        in_medoid[medoids] = True
        outside = np.nonzero(~in_medoid)[0]
        for pos in range(medoids.size):
            kept = np.delete(medoids, pos)
            base = D[:, kept].min(axis=1) if kept.size else np.full(n, np.inf)
            totals = np.minimum(base[:, None], D[:, outside]).sum(axis=0)
            j = int(np.argmin(totals))
            if float(totals[j]) < best_new - 1e-12:
                best_new = float(totals[j])
                best_pair = (pos, int(outside[j]))
        return best_pair, best_new

    def _pam(self, D, medoids):
        history = [_cost(D, medoids)]
        for _ in range(self.max_iter):
            pair, new_cost = self._best_swap(D, medoids)
            if pair is None:
                break
            medoids[pair[0]] = pair[1]
            history.append(new_cost)
        return medoids, history

    def _voronoi(self, D, medoids):
        history = [_cost(D, medoids)]
        for _ in range(self.max_iter):
            labels = _labels_from(D, medoids)
            new_medoids = medoids.copy()
            for j in range(medoids.size):
                members = np.nonzero(labels == j)[0]
                if members.size == 0:
                    continue
                sums = D[np.ix_(members, members)].sum(axis=0)
                new_medoids[j] = int(members[int(np.argmin(sums))])
            if np.array_equal(np.sort(new_medoids), np.sort(medoids)):
                medoids = new_medoids
                break
            medoids = new_medoids
            history.append(_cost(D, medoids))
        return medoids, history

    def _alternating(self, D, medoids):
        """First-improvement swaps interleaved with reassignment."""
        n = D.shape[0]
        history = [_cost(D, medoids)]
        for _ in range(self.max_iter):
            labels = _labels_from(D, medoids)
            current = history[-1]
            improved = False
            in_medoid = np.zeros(n, dtype=bool)
            in_medoid[medoids] = True
            for pos in range(medoids.size):
                for cand in range(n):
                    if in_medoid[cand]:
                        continue
                    trial = medoids.copy()
                    trial[pos] = cand
                    trial_cost = _cost(D, trial)
                    if trial_cost < current - 1e-12:
                        medoids = trial
                        history.append(trial_cost)
                        current = trial_cost
                        in_medoid[medoids[pos]] = False
                        in_medoid[cand] = True
                        improved = True
                        break
                if improved:
                    break
            _ = labels
            if not improved:
                break
        return medoids, history

    def _clara(self, D, rng):
        n = D.shape[0]
        size = self.sample_size
        if size is None:
            size = min(n, max(60, 5 * self.n_clusters))
        if size < self.n_clusters:
            raise ValueError("sample_size must be at least n_clusters")
        if size > n:
            raise ValueError("sample_size must not exceed n_samples")
        best_medoids, best_history, best_cost = None, [], np.inf
        for _ in range(self.n_init):
            sample = np.sort(rng.choice(n, size=size, replace=False))
            sub = D[np.ix_(sample, sample)]
            start = self._build(sub, rng)
            local, _ = self._voronoi(sub, start)
            full = sample[local]
            full_cost = _cost(D, full)
            if full_cost < best_cost:
                best_medoids, best_cost = full, full_cost
                best_history = [full_cost]
        return best_medoids, best_history

    def _clarans(self, D, rng):
        n = D.shape[0]
        k = self.n_clusters
        medoids = np.sort(rng.choice(n, size=k, replace=False))
        best = medoids.copy()
        best_cost = _cost(D, medoids)
        history = [best_cost]
        stale = 0
        for _ in range(self.max_swaps):
            pos = int(rng.integers(k))
            cand = int(rng.integers(n))
            if cand in medoids:
                stale += 1
                continue
            trial = medoids.copy()
            trial[pos] = cand
            trial_cost = _cost(D, trial)
            if trial_cost < best_cost - 1e-12:
                medoids, best, best_cost = trial, trial.copy(), trial_cost
                history.append(trial_cost)
                stale = 0
            else:
                stale += 1
                if stale >= 2 * self.max_swaps // max(1, self.n_init) + 10:
                    medoids = np.sort(rng.choice(n, size=k, replace=False))
                    stale = 0
                    c = _cost(D, medoids)
                    if c < best_cost:
                        best, best_cost = medoids.copy(), c
                        history.append(c)
        return best, history

    # ------------------------------------------------------------------ #
    # Fit / predict
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> KMedoids:
        """X: (n, d) -> labels_ (n,), medoid_indices_ (k,)."""
        X = _check_X(X)
        n = X.shape[0]
        if self.n_clusters > n:
            raise ValueError("n_clusters must not exceed n_samples")
        rng = np.random.default_rng(self.seed)
        D = _pairwise(X)
        self._D = D
        if self.variant == "pam":
            medoids, history = self._pam(D, self._build(D, rng))
        elif self.variant == "voronoi_iteration":
            start = rng.choice(n, size=self.n_clusters, replace=False)
            medoids, history = self._voronoi(D, np.asarray(start, dtype=int))
        elif self.variant == "alternating":
            start = rng.choice(n, size=self.n_clusters, replace=False)
            medoids, history = self._alternating(D, np.asarray(start, dtype=int))
        elif self.variant == "clara":
            medoids, history = self._clara(D, rng)
        else:
            medoids, history = self._clarans(D, rng)
        # A final Voronoi polish is deliberately NOT applied: each variant
        # reports the medoids its own search actually found.
        order = np.argsort(medoids, kind="mergesort")
        self.medoid_indices_ = np.asarray(medoids, dtype=int)[order]
        self.medoids_ = X[self.medoid_indices_].copy()
        self.labels_ = _labels_from(D, self.medoid_indices_)
        self.cost_ = _cost(D, self.medoid_indices_)
        self.cost_history_ = [float(c) for c in history]
        self.n_iter_ = len(history)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) nearest-medoid labels."""
        if self.medoids_ is None:
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self.medoids_.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        d2 = ((X[:, None, :] - self.medoids_[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(d2, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _adjusted_rand(labels: np.ndarray, truth: np.ndarray) -> float:
    """Adjusted Rand index from the contingency table."""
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
    if maximum == expected:
        return 1.0
    return (sum_comb - expected) / (maximum - expected)


def main() -> None:
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    truth = np.repeat(np.arange(3), 60)
    X = centres[truth] + rng.normal(0.0, 0.5, size=(180, 2))
    outliers = rng.uniform(-4.0, 9.0, size=(8, 2))
    X_all = np.vstack([X, outliers])
    inlier = np.r_[np.ones(180, dtype=bool), np.zeros(8, dtype=bool)]

    scores = {}
    for variant in VARIANTS:
        model = KMedoids(variant, n_clusters=3, seed=1).fit(X_all)
        score = _adjusted_rand(model.labels_[inlier], truth)
        scores[variant] = (score, model)
        print(
            f"kmedoids: {variant:18s} ARI {score:.3f} cost {model.cost_:.2f} "
            f"medoids {model.medoid_indices_}"
        )
        assert score > 0.90, (variant, score)
        # every medoid is a data row, by construction
        assert np.allclose(model.medoids_, X_all[model.medoid_indices_])
        assert np.array_equal(np.sort(model.medoid_indices_),
                              model.medoid_indices_)
        assert model.predict(X_all[:5]).shape == (5,)

    for name in ("pam", "voronoi_iteration", "alternating", "clarans"):
        hist = scores[name][1].cost_history_
        assert np.all(np.diff(hist) <= 1e-9), (name, hist)

    pam_cost = scores["pam"][1].cost_
    assert pam_cost <= scores["alternating"][1].cost_ + 1e-9
    assert pam_cost <= scores["clara"][1].cost_ + 1e-9

    again = KMedoids("clarans", n_clusters=3, seed=1).fit(X_all)
    assert np.array_equal(again.medoid_indices_,
                          scores["clarans"][1].medoid_indices_)
    clara_again = KMedoids("clara", n_clusters=3, seed=1).fit(X_all)
    assert clara_again.cost_ == scores["clara"][1].cost_

    refused = 0
    bad_calls = [
        lambda: KMedoids("fastpam"),
        lambda: KMedoids(n_clusters=0),
        lambda: KMedoids(max_iter=0),
        lambda: KMedoids(seed=-1),
        lambda: KMedoids(sample_size=0),
        lambda: KMedoids(n_clusters=500).fit(X),
        lambda: KMedoids("clara", sample_size=2).fit(X),
        lambda: KMedoids().fit(np.ones(5)),
        lambda: KMedoids().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: KMedoids().predict(X),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("kmedoids demo passed")


if __name__ == "__main__":
    main()
