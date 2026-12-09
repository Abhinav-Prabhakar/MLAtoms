"""Cluster validity — scoring a partition without peeking at truth.

Chapter:   07-clustering
Companion: cluster_validity.md
Tier 2 · 6 variants: silhouette, davies_bouldin, calinski_harabasz, gap,
rand_index, dunn

Internal indices score a partition from `X` and `labels` alone.
Silhouette compares each point with its own cluster and the nearest
rival; Davies-Bouldin averages worst-case cluster overlap (lower is
better); Calinski-Harabasz is a trace ratio of between- to
within-cluster scatter (higher is better); Dunn's index is the worst
separation over the worst diameter. The gap statistic compares the
log within-cluster dispersion with reference data drawn uniformly from
the bounding box, which turns "how many clusters" into a testable
question. `rand_index` (and its adjusted form) is external: it needs a
second, reference labelling.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "gap",
    "dunn",
    "rand_index",
)

EPS = 1e-12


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


def _check_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n_samples, n_features)")
    if X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("X needs at least 2 rows and 1 feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _check_labels(labels: np.ndarray, n: int) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.shape != (n,):
        raise ValueError("labels must have one entry per row of X")
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    return labels


def _unique_labels(labels: np.ndarray) -> np.ndarray:
    values, inverse = np.unique(labels, return_inverse=True)
    return inverse.astype(int)


def _pairwise(X: np.ndarray) -> np.ndarray:
    sq = (X * X).sum(axis=1)
    d2 = sq[:, None] - 2.0 * X @ X.T + sq[None, :]
    return np.sqrt(np.maximum(d2, 0.0))


def _clusters(labels: np.ndarray):
    inverse = _unique_labels(labels)
    return inverse, int(inverse.max()) + 1


# --------------------------------------------------------------------------- #
# Internal indices (functions state their shapes in their docstrings)
# --------------------------------------------------------------------------- #
def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-point silhouettes. X: (n, d), labels: (n,) -> (n,) in [-1, 1]."""
    X = _check_X(X)
    labels = _check_labels(labels, X.shape[0])
    inverse, k = _clusters(labels)
    n = X.shape[0]
    if k < 2:
        raise ValueError("silhouette needs at least 2 clusters")
    if k >= n:
        raise ValueError("silhouette is undefined when every point is alone")
    D = _pairwise(X)
    out = np.zeros(n)
    for i in range(n):
        own = inverse == inverse[i]
        own[i] = False
        if not own.any():
            out[i] = 0.0
            continue
        a = float(D[i, own].mean())
        b = np.inf
        for j in range(k):
            if j == inverse[i]:
                continue
            members = inverse == j
            b = min(b, float(D[i, members].mean()))
        denom = max(a, b)
        out[i] = 0.0 if denom <= EPS else (b - a) / denom
    return out


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette. X: (n, d), labels: (n,) -> float in [-1, 1]."""
    return float(np.mean(silhouette_samples(X, labels)))


def davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Davies-Bouldin index (lower is better). X: (n, d), labels: (n,)."""
    X = _check_X(X)
    labels = _check_labels(labels, X.shape[0])
    inverse, k = _clusters(labels)
    if k < 2:
        raise ValueError("Davies-Bouldin needs at least 2 clusters")
    centres = np.empty((k, X.shape[1]))
    scatter = np.zeros(k)
    for j in range(k):
        members = X[inverse == j]
        centres[j] = members.mean(axis=0)
        scatter[j] = float(np.linalg.norm(members - centres[j], axis=1).mean())
    worst = np.zeros(k)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            dist = float(np.linalg.norm(centres[i] - centres[j]))
            if dist <= EPS:
                raise ValueError("coincident cluster centres: index undefined")
            worst[i] = max(worst[i], (scatter[i] + scatter[j]) / dist)
    return float(worst.mean())


def calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Calinski-Harabasz index (higher is better). X: (n, d), labels: (n,)."""
    X = _check_X(X)
    labels = _check_labels(labels, X.shape[0])
    inverse, k = _clusters(labels)
    n = X.shape[0]
    if k < 2:
        raise ValueError("Calinski-Harabasz needs at least 2 clusters")
    if k >= n:
        raise ValueError("Calinski-Harabasz needs fewer clusters than points")
    overall = X.mean(axis=0)
    between = 0.0
    within = 0.0
    for j in range(k):
        members = X[inverse == j]
        centre = members.mean(axis=0)
        between += members.shape[0] * float(((centre - overall) ** 2).sum())
        within += float(((members - centre) ** 2).sum())
    if within <= EPS:
        return float("inf")
    return float((between / (k - 1)) / (within / (n - k)))


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Dunn index (higher is better). X: (n, d), labels: (n,) -> float."""
    X = _check_X(X)
    labels = _check_labels(labels, X.shape[0])
    inverse, k = _clusters(labels)
    if k < 2:
        raise ValueError("Dunn index needs at least 2 clusters")
    D = _pairwise(X)
    max_diameter = 0.0
    for j in range(k):
        members = np.nonzero(inverse == j)[0]
        if members.size > 1:
            sub = D[np.ix_(members, members)]
            max_diameter = max(max_diameter, float(sub.max()))
    min_separation = np.inf
    for a in range(k):
        for b in range(a + 1, k):
            ma = np.nonzero(inverse == a)[0]
            mb = np.nonzero(inverse == b)[0]
            min_separation = min(min_separation, float(D[np.ix_(ma, mb)].min()))
    if max_diameter <= EPS:
        return float("inf") if min_separation > EPS else 0.0
    return float(min_separation / max_diameter)


def _within_ss(X: np.ndarray, labels: np.ndarray) -> float:
    inverse, _ = _clusters(labels)
    total = 0.0
    for j in range(int(inverse.max()) + 1):
        members = X[inverse == j]
        if members.size:
            total += float(((members - members.mean(axis=0)) ** 2).sum())
    return total


def gap_statistic(
    X: np.ndarray,
    ks,
    cluster_fn,
    *,
    n_refs: int = 10,
    seed: int = 0,
):
    """Gap statistic over candidate cluster counts.

    X: (n, d). `ks` is a sequence of candidate counts. `cluster_fn` is a
    callable taking (data, k) and returning labels (m,) for that data.
    Returns (gaps, sds): arrays of shape (len(ks),) with Gap(k) and the
    simulation standard deviation of log Wk under the reference.
    """
    X = _check_X(X)
    ks = [int(k) for k in ks]
    if not ks or min(ks) < 1:
        raise ValueError("ks must be a non-empty sequence of positive counts")
    if max(ks) >= X.shape[0]:
        raise ValueError("each k must be smaller than n_samples")
    if not callable(cluster_fn):
        raise ValueError("cluster_fn must be callable: (data, k) -> labels")
    rng = np.random.default_rng(_seed(seed))
    n_refs = _positive_int(n_refs, "n_refs")
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    gaps = np.zeros(len(ks))
    sds = np.zeros(len(ks))
    for pos, k in enumerate(ks):
        w_data = _within_ss(X, np.asarray(cluster_fn(X, k)))
        ref_logs = []
        for _ in range(n_refs):
            ref = rng.uniform(lo, hi, size=X.shape)
            w_ref = _within_ss(ref, np.asarray(cluster_fn(ref, k)))
            ref_logs.append(np.log(max(w_ref, EPS)))
        ref_logs_arr = np.array(ref_logs)
        gaps[pos] = float(ref_logs_arr.mean() - np.log(max(w_data, EPS)))
        sds[pos] = float(ref_logs_arr.std(ddof=1)) if n_refs > 1 else 0.0
    return gaps, sds


def select_k_gap(ks, gaps: np.ndarray, sds: np.ndarray) -> int:
    """1-SE rule: smallest k with Gap(k) >= Gap(k+1) - sd(k+1)."""
    ks = list(ks)
    gaps = np.asarray(gaps, dtype=float)
    sds = np.asarray(sds, dtype=float)
    if gaps.shape != (len(ks),) or sds.shape != (len(ks),):
        raise ValueError("gaps and sds must match the length of ks")
    for i in range(len(ks) - 1):
        if gaps[i] >= gaps[i + 1] - sds[i + 1]:
            return int(ks[i])
    return int(ks[-1])


# --------------------------------------------------------------------------- #
# External indices
# --------------------------------------------------------------------------- #
def _contingency(labels_a: np.ndarray, labels_b: np.ndarray) -> np.ndarray:
    a = _unique_labels(np.asarray(labels_a))
    b = _unique_labels(np.asarray(labels_b))
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=float)
    np.add.at(table, (a, b), 1.0)
    return table


def rand_index(labels: np.ndarray, labels_true: np.ndarray) -> float:
    """Rand index in [0, 1]. Both inputs: (n,)."""
    a = np.asarray(labels)
    b = np.asarray(labels_true)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("both labellings must be 1-D arrays of equal length")
    if a.size < 2:
        raise ValueError("Rand index needs at least 2 points")
    table = _contingency(a, b)

    def comb2(v):
        return v * (v - 1.0) / 2.0

    n = a.size
    total = comb2(float(n))
    agree_same = float(comb2(table).sum())
    same_a = float(comb2(table.sum(axis=1)).sum())
    same_b = float(comb2(table.sum(axis=0)).sum())
    agree_diff = total - same_a - same_b + agree_same
    return float((agree_same + agree_diff) / total) if total > 0 else 1.0


def adjusted_rand_index(labels: np.ndarray, labels_true: np.ndarray) -> float:
    """Adjusted Rand index. Both inputs: (n,), -> float, 1 is perfect."""
    a = np.asarray(labels)
    b = np.asarray(labels_true)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("both labellings must be 1-D arrays of equal length")
    if a.size < 2:
        raise ValueError("adjusted Rand index needs at least 2 points")
    table = _contingency(a, b)

    def comb2(v):
        return v * (v - 1.0) / 2.0

    n = a.size
    sum_comb = float(comb2(table).sum())
    row_comb = float(comb2(table.sum(axis=1)).sum())
    col_comb = float(comb2(table.sum(axis=0)).sum())
    total = comb2(float(n))
    expected = row_comb * col_comb / total if total > 0 else 0.0
    maximum = 0.5 * (row_comb + col_comb)
    if maximum == expected:
        return 1.0
    return float((sum_comb - expected) / (maximum - expected))


class ClusterValidity:
    """One validity variant behind a `score` call.

    Parameters
    ----------
    variant : one of VARIANTS
        Index to compute. `gap` additionally uses `ks`, `n_refs` and a
        `cluster_fn` passed to `score_gap`. `rand_index` needs a second
        labelling passed to `score`.
    n_refs : int, default 10
        Reference data sets for the gap statistic.
    seed : int, default 0
        Seed for gap reference sampling.
    """

    def __init__(self, variant: str = "silhouette", *, n_refs: int = 10,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_refs = _positive_int(n_refs, "n_refs")
        self.seed = _seed(seed)
        self.gaps_: np.ndarray | None = None
        self.sds_: np.ndarray | None = None
        self.ks_: list[int] | None = None

    def score(self, X: np.ndarray, labels: np.ndarray,
              labels_true: np.ndarray | None = None) -> float:
        """X: (n, d), labels: (n,) -> float. `rand_index` needs labels_true."""
        if self.variant == "rand_index":
            if labels_true is None:
                raise ValueError("rand_index needs labels_true")
            return rand_index(labels, labels_true)
        if self.variant == "gap":
            raise ValueError("use score_gap(X, ks, cluster_fn) for the gap variant")
        if self.variant == "silhouette":
            return silhouette_score(X, labels)
        if self.variant == "davies_bouldin":
            return davies_bouldin_score(X, labels)
        if self.variant == "calinski_harabasz":
            return calinski_harabasz_score(X, labels)
        return dunn_index(X, labels)

    def score_gap(self, X: np.ndarray, ks, cluster_fn):
        """Gap variant: returns (gaps, sds), each shape (len(ks),)."""
        if self.variant != "gap":
            raise ValueError("score_gap is only for the gap variant")
        gaps, sds = gap_statistic(
            X, ks, cluster_fn, n_refs=self.n_refs, seed=self.seed
        )
        self.gaps_, self.sds_ = gaps, sds
        self.ks_ = [int(k) for k in ks]
        return gaps, sds

    def select_k(self) -> int:
        """1-SE choice from a previous `score_gap` call."""
        if self.gaps_ is None or self.sds_ is None or self.ks_ is None:
            raise RuntimeError("call score_gap before select_k")
        return select_k_gap(self.ks_, self.gaps_, self.sds_)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _lloyd_once(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    idx = rng.choice(n, size=k, replace=False)
    centres = X[idx].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(50):
        d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(d2, axis=1)
        new_centres = centres.copy()
        for j in range(k):
            members = X[new_labels == j]
            if members.size:
                new_centres[j] = members.mean(axis=0)
        done = np.array_equal(new_labels, labels) and np.allclose(
            new_centres, centres
        )
        labels, centres = new_labels, new_centres
        if done:
            break
    return labels


def _tiny_kmeans(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Minimal Lloyd run used only as the gap statistic's cluster_fn."""
    n = X.shape[0]
    if k == 1:
        return np.zeros(n, dtype=int)
    best_labels, best_w = None, np.inf
    for restart in range(6):
        rng = np.random.default_rng(seed + 101 * restart + k)
        labels = _lloyd_once(X, k, rng)
        w = _within_ss(X, labels)
        if w < best_w:
            best_labels, best_w = labels, w
    return best_labels


def main() -> None:
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    truth = np.repeat(np.arange(3), 60)
    X = centres[truth] + rng.normal(0.0, 0.55, size=(180, 2))
    shuffled = rng.permutation(truth)

    sil_true = silhouette_score(X, truth)
    sil_rand = silhouette_score(X, shuffled)
    samples = silhouette_samples(X, truth)
    print(
        f"cluster_validity: silhouette true {sil_true:.3f} random {sil_rand:.3f} "
        f"samples in [{samples.min():.2f}, {samples.max():.2f}]"
    )
    assert -1.0 <= sil_true <= 1.0
    assert sil_true > 0.4, sil_true
    assert sil_true > sil_rand + 0.3, (sil_true, sil_rand)

    db_true = davies_bouldin_score(X, truth)
    db_rand = davies_bouldin_score(X, shuffled)
    print(
        f"cluster_validity: davies_bouldin true {db_true:.3f} "
        f"random {db_rand:.3f} (lower is better)"
    )
    assert db_true < db_rand, (db_true, db_rand)
    assert db_true < 1.0, db_true

    ch_true = calinski_harabasz_score(X, truth)
    ch_rand = calinski_harabasz_score(X, shuffled)
    print(
        f"cluster_validity: calinski_harabasz true {ch_true:.1f} "
        f"random {ch_rand:.1f} (higher is better)"
    )
    assert ch_true > 5.0 * ch_rand, (ch_true, ch_rand)

    dunn_true = dunn_index(X, truth)
    dunn_rand = dunn_index(X, shuffled)
    print(
        f"cluster_validity: dunn true {dunn_true:.3f} "
        f"random {dunn_rand:.3f} (higher is better)"
    )
    assert dunn_true > dunn_rand, (dunn_true, dunn_rand)
    assert dunn_true > 0.2, dunn_true

    ri_self = rand_index(truth, truth)
    ari_self = adjusted_rand_index(truth, truth)
    ari_rand = adjusted_rand_index(shuffled, truth)
    print(
        f"cluster_validity: rand self {ri_self:.3f} adjusted self "
        f"{ari_self:.3f} adjusted random {ari_rand:.3f}"
    )
    assert ri_self == 1.0 and ari_self == 1.0
    assert abs(ari_rand) < 0.15, ari_rand
    relabelled = np.array([2, 0, 1])[truth]
    assert adjusted_rand_index(relabelled, truth) == 1.0

    gapper = ClusterValidity("gap", n_refs=5, seed=0)
    ks = [1, 2, 3, 4, 5]
    gaps, sds = gapper.score_gap(X, ks, lambda data, k: _tiny_kmeans(data, k))
    chosen = gapper.select_k()
    print(
        f"cluster_validity: gap ks {ks} gaps {np.round(gaps, 3)} "
        f"sds {np.round(sds, 3)} selected k {chosen}"
    )
    assert chosen == 3, (chosen, gaps, sds)
    assert gaps.shape == (5,) and np.all(np.isfinite(gaps))

    # the class wrapper agrees with the functions
    assert ClusterValidity("silhouette").score(X, truth) == sil_true
    assert ClusterValidity("rand_index").score(X, shuffled, truth) == rand_index(
        shuffled, truth
    )

    refused = 0
    bad_calls = [
        lambda: ClusterValidity("bic"),
        lambda: ClusterValidity(n_refs=0),
        lambda: ClusterValidity(seed=-1),
        lambda: silhouette_score(X, np.zeros(180, dtype=int)),
        lambda: silhouette_score(X, np.arange(180)),
        lambda: davies_bouldin_score(X, np.zeros(180, dtype=int)),
        lambda: calinski_harabasz_score(X, np.zeros(180, dtype=int)),
        lambda: dunn_index(X, np.zeros(180, dtype=int)),
        lambda: silhouette_score(X, truth[:10]),
        lambda: rand_index(truth, truth[:10]),
        lambda: adjusted_rand_index(truth[:1], truth[:1]),
        lambda: ClusterValidity("rand_index").score(X, truth),
        lambda: ClusterValidity("gap").score(X, truth),
        lambda: ClusterValidity("silhouette").score_gap(X, ks, _tiny_kmeans),
        lambda: ClusterValidity("gap").select_k(),
        lambda: gap_statistic(X, [], _tiny_kmeans),
        lambda: gap_statistic(X, ks, None),
        lambda: select_k_gap([1, 2], np.array([1.0]), np.array([0.1, 0.1])),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("cluster_validity demo passed")


if __name__ == "__main__":
    main()
