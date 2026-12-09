"""Similarity graphs — turning points into edges and affinities.

Chapter:   00-primitives
Companion: similarity_graphs.md
Tier 2 · 8 variants: knn, epsilon_ball, mutual_knn, heat_kernel, cosine,
mutual_reachability, nystrom, anchor

Conventions: binary builders (knn, epsilon_ball, mutual_knn) return 0/1
adjacency with a zero diagonal. heat_kernel and cosine return affinities in
[0, 1] with unit diagonal. mutual_reachability returns a distance matrix
(zero diagonal). nystrom approximates a kernel matrix (unit-ish diagonal
kept). anchor returns a row-stochastic affinity. `build_graph` dispatches on
`variant=`; every builder is also importable under its own name.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# random.py in this chapter shadows the stdlib `random` module when the
# chapter directory is sys.path[0] (script runs), which breaks numpy's
# lazy `np.random` import. Drop this directory before importing numpy.
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path = [_p for _p in _sys.path
             if _os.path.abspath(_p or _os.getcwd()) != _here]

import numpy as np  # noqa: E402

VARIANTS = (
    "knn", "epsilon_ball", "mutual_knn", "heat_kernel", "cosine",
    "mutual_reachability", "nystrom", "anchor",
)


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _nonnegative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _seed_value(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _check_points(X, name: str = "X") -> np.ndarray:
    points = np.asarray(X, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 1:
        raise ValueError(f"{name} must be (n, d) with n >= 2, got "
                         f"{points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must be finite")
    return points


def _check_k(k, n: int) -> int:
    neighbours = _positive_int(k, "k")
    if neighbours >= n:
        raise ValueError(f"k must be below n={n}, got {neighbours}")
    return neighbours


def pairwise_sq_dists(X: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances via ||x||^2 + ||y||^2 - 2<x, y>, clipped
    at zero. Returns (n, n) with an exactly zero diagonal."""
    points = _check_points(X)
    sq = (points * points).sum(axis=1)
    dists = sq[:, None] + sq[None, :] - 2.0 * (points @ points.T)
    dists = np.maximum(dists, 0.0)
    np.fill_diagonal(dists, 0.0)
    return dists


def pairwise_dists(X: np.ndarray) -> np.ndarray:
    return np.sqrt(pairwise_sq_dists(X))


def _cosine_similarity(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1)
    safe = np.where(norms > 0.0, norms, 1.0)
    sim = (X @ X.T) / np.outer(safe, safe)
    sim = np.clip(sim, -1.0, 1.0)
    zero = norms == 0.0
    if np.any(zero):
        sim[zero, :] = 0.0
        sim[:, zero] = 0.0
    return sim


def _knn_indices(distances: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest others per row (self excluded)."""
    work = distances.copy()
    np.fill_diagonal(work, np.inf)
    return np.argsort(work, axis=1, kind="stable")[:, :k]


def _adjacency_from_indices(n: int, indices: np.ndarray) -> np.ndarray:
    adj = np.zeros((n, n))
    rows = np.repeat(np.arange(n), indices.shape[1])
    adj[rows, indices.ravel()] = 1.0
    np.fill_diagonal(adj, 0.0)
    return adj


# --------------------------------------------------------------------------- #
# Binary neighbour graphs
# --------------------------------------------------------------------------- #
def knn_graph(X, k=5, symmetric=False) -> np.ndarray:
    """Directed k-nearest-neighbour adjacency (n, n), zero diagonal.

    A[i, j] = 1 when j is among the k nearest neighbours of i. With
    `symmetric=True` returns the union symmetrisation max(A, A.T).
    """
    points = _check_points(X)
    neighbours = _check_k(k, points.shape[0])
    adj = _adjacency_from_indices(
        points.shape[0], _knn_indices(pairwise_dists(points), neighbours))
    if symmetric:
        adj = np.maximum(adj, adj.T)
    return adj


def epsilon_ball_graph(X, epsilon) -> np.ndarray:
    """Radius graph: A[i, j] = 1 when ||x_i - x_j|| <= epsilon, i != j."""
    points = _check_points(X)
    radius = _nonnegative_float(epsilon, "epsilon")
    adj = (pairwise_dists(points) <= radius).astype(float)
    np.fill_diagonal(adj, 0.0)
    return adj


def mutual_knn_graph(X, k=5) -> np.ndarray:
    """Mutual kNN: edge only when each point lists the other. Symmetric."""
    directed = knn_graph(X, k=k)
    return directed * directed.T


# --------------------------------------------------------------------------- #
# Weighted affinities
# --------------------------------------------------------------------------- #
def heat_kernel_graph(X, sigma=None, k=None) -> np.ndarray:
    """Gaussian affinity exp(-d^2 / (2 sigma^2)), unit diagonal, in [0, 1].

    With `k`, weights live only on the symmetrised kNN support (a sparse
    graph); without it the full kernel is returned. `sigma=None` uses the
    median pairwise distance (a single-scale heuristic, see failure modes).
    """
    points = _check_points(X)
    sq = pairwise_sq_dists(points)
    if sigma is None:
        upper = sq[np.triu_indices(points.shape[0], k=1)]
        scale = float(np.sqrt(np.median(upper))) if upper.size else 1.0
        if scale <= 0.0:
            scale = 1.0
    else:
        scale = _positive_float(sigma, "sigma")
    weights = np.exp(-sq / (2.0 * scale * scale))
    if k is not None:
        neighbours = _check_k(k, points.shape[0])
        support = knn_graph(points, k=neighbours, symmetric=True)
        weights = weights * support
        np.fill_diagonal(weights, 1.0)
    return weights


def cosine_graph(X, k=5, symmetric=True) -> np.ndarray:
    """Cosine affinity on the cosine-kNN support, clipped to [0, 1].

    Neighbours are chosen by cosine similarity; negative similarities are
    dropped (graphs need non-negative weights). Unit diagonal where the row
    has non-zero norm, zero for a zero row.
    """
    points = _check_points(X)
    neighbours = _check_k(k, points.shape[0])
    sim = _cosine_similarity(points)
    work = sim.copy()
    np.fill_diagonal(work, -np.inf)
    order = np.argsort(-work, axis=1, kind="stable")[:, :neighbours]
    support = _adjacency_from_indices(points.shape[0], order)
    if symmetric:
        support = np.maximum(support, support.T)
    weights = np.clip(sim, 0.0, 1.0) * support
    norms = np.linalg.norm(points, axis=1)
    np.fill_diagonal(weights, np.where(norms > 0.0, 1.0, 0.0))
    return weights


# --------------------------------------------------------------------------- #
# Smoothed distances
# --------------------------------------------------------------------------- #
def mutual_reachability(X, k=5) -> np.ndarray:
    """HDBSCAN mutual reachability distance (n, n), zero diagonal.

    d_mr(a, b) = max(core_k(a), core_k(b), d(a, b)) where core_k is the
    distance to the k-th nearest neighbour. Outliers stop being anomalously
    far: every distance from an outlier is at least its own core distance.
    """
    points = _check_points(X)
    neighbours = _check_k(k, points.shape[0])
    dists = pairwise_dists(points)
    order = np.argsort(dists, axis=1, kind="stable")
    core = dists[np.arange(points.shape[0]), order[:, neighbours]]
    smoothed = np.maximum(dists, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(smoothed, 0.0)
    return smoothed


# --------------------------------------------------------------------------- #
# Low-rank and land-mark constructions
# --------------------------------------------------------------------------- #
def nystrom_approx(K, landmark_idx) -> np.ndarray:
    """Nyström approximation K_nm K_mm^+ K_mn of a symmetric kernel (n, n).

    Exact when the landmarks are all n points. The landmark block is inverted
    through its eigendecomposition with tiny negative eigenvalues clipped.
    """
    kernel = np.asarray(K, dtype=float)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("K must be a square matrix")
    if not np.allclose(kernel, kernel.T, atol=1e-8):
        raise ValueError("K must be symmetric")
    if not np.all(np.isfinite(kernel)):
        raise ValueError("K must be finite")
    idx = np.asarray(landmark_idx)
    if idx.dtype.kind not in "iu" or idx.ndim != 1 or idx.size == 0:
        raise ValueError("landmark_idx must be a non-empty integer array")
    if int(idx.min()) < 0 or int(idx.max()) >= kernel.shape[0]:
        raise ValueError("landmark indices out of range")
    if len(np.unique(idx)) != idx.size:
        raise ValueError("landmark indices must be distinct")
    block = kernel[np.ix_(idx, idx)]
    values, vectors = np.linalg.eigh(block)
    tol = max(float(values.max(initial=0.0)), 1.0) * 1e-12
    inverse_sqrt = np.where(
        values > tol, 1.0 / np.sqrt(np.maximum(values, tol)), 0.0)
    factor = (vectors * inverse_sqrt) @ vectors.T
    cross = kernel[:, idx]
    approx = cross @ factor @ factor @ cross.T
    return 0.5 * (approx + approx.T)


def nystrom_features(K, landmark_idx) -> np.ndarray:
    """Nyström feature map Phi (n, m) with Phi Phi^T = nystrom_approx(K, .)."""
    approx = nystrom_approx(K, landmark_idx)
    values, vectors = np.linalg.eigh(approx)
    keep = values > max(float(values.max(initial=0.0)), 1.0) * 1e-12
    return vectors[:, keep] * np.sqrt(np.maximum(values[keep], 0.0))


def anchor_graph(X, n_anchors, anchor_k=5, seed=0) -> np.ndarray:
    """Anchor graph S Lambda^{-1} S^T (n, n), row-stochastic and symmetric.

    Anchors are a seeded random subset of the points (a faithful core: the
    paper learns them by k-means; random landmarks keep this file free of a
    clustering dependency). Each point connects to its nearest `anchor_k`
    anchors with self-tuned Gaussian weights normalised to sum to one;
    Lambda holds the anchor degrees.
    """
    points = _check_points(X)
    n = points.shape[0]
    anchors_n = _positive_int(n_anchors, "n_anchors")
    if anchors_n > n:
        raise ValueError(f"n_anchors must not exceed n={n}")
    width = _positive_int(anchor_k, "anchor_k")
    if width > anchors_n:
        raise ValueError("anchor_k must not exceed n_anchors")
    rng = np.random.default_rng(_seed_value(seed))
    chosen = rng.choice(n, size=anchors_n, replace=False)
    anchors = points[chosen]
    sq = (points * points).sum(axis=1)[:, None] \
        + (anchors * anchors).sum(axis=1)[None, :] \
        - 2.0 * (points @ anchors.T)
    sq = np.maximum(sq, 0.0)
    nearest = np.argsort(sq, axis=1, kind="stable")[:, :width]
    local = np.take_along_axis(sq, nearest, axis=1)
    scale = local[:, -1].copy()
    scale = np.where(scale > 0.0, scale, 1.0)
    weights = np.exp(-local / scale[:, None])
    sums = weights.sum(axis=1, keepdims=True)
    weights = weights / np.where(sums > 0.0, sums, 1.0)
    sparse = np.zeros((n, anchors_n))
    rows = np.repeat(np.arange(n), width)
    sparse[rows, nearest.ravel()] = weights.ravel()
    degree = sparse.sum(axis=0)
    inv_degree = np.where(degree > 0.0, 1.0 / np.where(degree > 0, degree, 1), 0.0)
    graph = sparse @ np.diag(inv_degree) @ sparse.T
    return 0.5 * (graph + graph.T)


_DISPATCH = {
    "knn": knn_graph,
    "epsilon_ball": epsilon_ball_graph,
    "mutual_knn": mutual_knn_graph,
    "heat_kernel": heat_kernel_graph,
    "cosine": cosine_graph,
    "mutual_reachability": mutual_reachability,
    "anchor": anchor_graph,
}


def build_graph(variant: str, X, **kwargs) -> np.ndarray:
    """Dispatch to a graph builder by variant name; same kwargs as the
    builder. nystrom takes a kernel matrix instead of points: pass it as X
    together with `landmark_idx=...`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "nystrom":
        if "landmark_idx" not in kwargs:
            raise ValueError("nystrom needs landmark_idx=...")
        return nystrom_approx(X, kwargs.pop("landmark_idx"))
    return _DISPATCH[variant](X, **kwargs)


def main() -> None:
    rng = np.random.default_rng(0)
    blobs = np.vstack([
        rng.normal(0.0, 0.4, (15, 2)),
        rng.normal(4.0, 0.4, (15, 2)),
    ])
    n = blobs.shape[0]

    # 1. knn: exactly k neighbours per row, none of them self.
    adj = knn_graph(blobs, k=5)
    assert np.allclose(adj.sum(axis=1), 5.0)
    assert not np.any(np.diag(adj))
    union = knn_graph(blobs, k=5, symmetric=True)
    assert np.allclose(union, np.maximum(adj, adj.T))
    print(f"knn: row sums exactly 5, edges {int(adj.sum())} directed")

    # 2. epsilon_ball grows monotonically to the complete graph.
    dists = pairwise_dists(blobs)
    small = epsilon_ball_graph(blobs, 0.5)
    mid = epsilon_ball_graph(blobs, 1.5)
    full = epsilon_ball_graph(blobs, float(dists.max()))
    assert np.all(small <= mid) and np.all(mid <= full)
    assert np.allclose(full, 1.0 - np.eye(n))
    print(f"epsilon_ball: {int(small.sum())} -> {int(mid.sum())} -> "
          f"{int(full.sum())} edges as epsilon grows")

    # 3. mutual_knn is the intersection: symmetric and inside knn.
    mutual = mutual_knn_graph(blobs, k=5)
    assert np.allclose(mutual, mutual.T)
    assert np.all(mutual <= adj)
    print(f"mutual_knn: {int(mutual.sum())} directed edges survive mutuality")

    # 4. heat kernel: symmetric, in [0, 1], unit diagonal, PSD when dense.
    dense = heat_kernel_graph(blobs, sigma=1.0)
    assert np.allclose(dense, dense.T)
    assert np.allclose(np.diag(dense), 1.0)
    assert dense.min() >= 0.0 and dense.max() <= 1.0
    min_eig = float(np.linalg.eigvalsh(dense).min())
    assert min_eig > -1e-9, min_eig
    assert np.allclose(heat_kernel_graph(blobs, sigma=1e6), np.ones((n, n)),
                       atol=1e-6)
    sparse_heat = heat_kernel_graph(blobs, sigma=1.0, k=5)
    assert np.all(sparse_heat <= dense + 1e-12)
    print(f"heat_kernel: min eigenvalue {min_eig:.1e}, sigma->inf gives ones")

    # 5. cosine: neighbours by angle; scale of a row changes nothing.
    scaled = blobs.copy()
    scaled[0] *= 10.0
    angle = cosine_graph(blobs, k=5)
    angle_scaled = cosine_graph(scaled, k=5)
    assert np.allclose(angle, angle_scaled)
    assert np.allclose(np.diag(angle), 1.0)
    assert angle.min() >= 0.0 and angle.max() <= 1.0
    print("cosine: invariant to per-row scaling, weights in [0, 1]")

    # 6. mutual reachability lifts every outlier distance to its core.
    probed = np.vstack([blobs, [[30.0, 30.0]]])
    reach = mutual_reachability(probed, k=5)
    plain = pairwise_dists(probed)
    assert np.allclose(reach, reach.T)
    assert np.all(reach + 1e-12 >= plain)
    core_outlier = float(np.sort(plain[-1])[5])
    assert np.allclose(reach[-1, :-1].min(), max(core_outlier,
                                                  plain[-1, :-1].min()),
                       atol=1e-9)
    assert reach[-1, :-1].min() >= core_outlier - 1e-9
    print(f"mutual_reachability: outlier core {core_outlier:.2f}, nearest "
          f"reachability {reach[-1, :-1].min():.2f} (plain {plain[-1, :-1].min():.2f})")

    # 7. nystrom: exact with all landmarks, PSD, error falls with more.
    kernel = heat_kernel_graph(blobs, sigma=1.5)
    exact = nystrom_approx(kernel, np.arange(n))
    assert np.allclose(exact, kernel, atol=1e-8)
    errs = {}
    for m in (5, 10, 20):
        spread_idx = np.unique(np.linspace(0, n - 1, m).astype(int))
        approx = nystrom_approx(kernel, spread_idx)
        errs[m] = float(np.linalg.norm(kernel - approx))
        assert np.allclose(approx, approx.T)
        assert np.linalg.eigvalsh(approx).min() > -1e-8
    ten = np.unique(np.linspace(0, n - 1, 10).astype(int))
    feats = nystrom_features(kernel, ten)
    assert np.allclose(feats @ feats.T, nystrom_approx(kernel, ten),
                       atol=1e-8)
    assert errs[5] > errs[10] > errs[20], errs
    print(f"nystrom: Frobenius errors {errs[5]:.3f} (m=5), {errs[10]:.3f} "
          f"(m=10), {errs[20]:.3f} (m=20); exact at m=n")

    # 8. anchor: symmetric, row-stochastic, rank at most the anchor count.
    anchored = anchor_graph(blobs, n_anchors=8, anchor_k=3, seed=0)
    assert np.allclose(anchored, anchored.T)
    assert np.allclose(anchored.sum(axis=1), 1.0, atol=1e-8)
    rank = int(np.linalg.matrix_rank(anchored, tol=1e-8))
    assert rank <= 8, rank
    assert np.linalg.eigvalsh(anchored).min() > -1e-9
    print(f"anchor: rows sum to 1, rank {rank} <= 8 anchors, PSD")

    # 9. Dispatcher agrees with the builders.
    assert np.array_equal(build_graph("knn", blobs, k=5), adj)
    assert np.array_equal(build_graph("mutual_knn", blobs, k=5), mutual)
    print("build_graph dispatcher: knn and mutual_knn routed")

    refused = 0
    bad_calls = [
        lambda: build_graph("mst", blobs),
        lambda: build_graph("knn", blobs, bogus=1),
        lambda: build_graph("nystrom", kernel),
        lambda: knn_graph(blobs, k=0),
        lambda: knn_graph(blobs, k=n),
        lambda: knn_graph(np.zeros((3,))), 
        lambda: epsilon_ball_graph(blobs, -0.5),
        lambda: heat_kernel_graph(blobs, sigma=0.0),
        lambda: cosine_graph(blobs, k=99),
        lambda: mutual_reachability(blobs, k=0),
        lambda: nystrom_approx(np.ones((3, 4)), np.array([0])),
        lambda: nystrom_approx(kernel, np.array([], dtype=int)),
        lambda: nystrom_approx(kernel, np.array([0, 0])),
        lambda: nystrom_approx(kernel, np.array([n])),
        lambda: anchor_graph(blobs, n_anchors=n + 1),
        lambda: anchor_graph(blobs, n_anchors=4, anchor_k=9),
        lambda: anchor_graph(blobs, n_anchors=4, seed=-1),
        lambda: pairwise_dists(np.array([[0.0, np.nan], [1.0, 1.0]])),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("similarity_graphs demo passed")


if __name__ == "__main__":
    main()
