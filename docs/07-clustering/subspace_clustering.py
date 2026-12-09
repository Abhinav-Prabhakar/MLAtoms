"""Subspace clustering — clusters that are tight in only a few dimensions.

Chapter:   07-clustering
Companion: subspace_clustering.md
Tier 2 · 3 variants: clique, proclus, orclus

In high dimensions a cluster may be dense along two axes and diffuse
along the rest, so a full-space distance drowns the signal in noise
dimensions. Subspace clustering looks for groups together with the
dimensions they inhabit. `clique` grids the space, keeps dense cells,
and grows dense subspaces bottom-up (Apriori), then joins neighbouring
dense cells into clusters. `proclus` keeps `k` (centre, subspace)
pairs and alternates subspace-distance assignment with subspace
updates. `orclus` lets each cluster be an affine subspace (the span of
its largest covariance eigenvectors) and assigns by distance to that
subspace. The number of clusters is prescribed for `proclus`/`orclus`
and emerges for `clique`.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np

VARIANTS = ("clique", "proclus", "orclus")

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


class SubspaceClustering:
    """CLIQUE, PROCLUS and ORCLUS subspace clustering.

    Parameters
    ----------
    variant : one of VARIANTS
        `clique` discovers clusters and subspaces from dense grid cells
        (parameters `bin_width`, `min_samples`, `max_dim`).
        `proclus` alternates (centre, axis-aligned subspace) assignment
        and subspace updates; `orclus` does the same with oriented
        affine subspaces from cluster covariances. Both prescribe
        `n_clusters` clusters of `subspace_dim` focus dimensions.
    n_clusters : int, default 3
        Cluster count for `proclus`/`orclus` (ignored by `clique`).
    subspace_dim : int, default 2
        Focus dimensions per cluster for `proclus`/`orclus`.
    bin_width : float, default 0.75
        Equal-width bin size per dimension for `clique`.
    min_samples : int, default 12
        Minimum points in a cell for a cell to count as dense (`clique`).
    max_dim : int, default 2
        Largest subspace dimension searched by `clique`.
    n_restarts : int, default 8
        Random restarts for `proclus`/`orclus`; the lowest objective wins.
    max_iter : int, default 100
        Alternation cap for `proclus`/`orclus`.
    seed : int, default 0
        Seed for all random initialisation.

    Attributes
    ----------
    labels_ : (n,) int
        Cluster per point; -1 for points no `clique` cluster covers
        (proclus/orclus assign every point).
    subspaces_ : list of tuple of int
        Focus dimensions per cluster: the dense subspace (`clique`),
        the chosen axis-aligned dims (`proclus`), or the tightest
        dims — the normal space of the affine subspace (`orclus`).
    centres_ : (k, d) float
        Cluster centres (full-space means; for `clique`, the mean of
        each component's points in all dimensions).
    objective_ : float or None
        Final summed assignment distance for `proclus`/`orclus`.
    n_dense_cells_ : int or None
        Total dense cells over maximal dense subspaces (`clique`).
    bases_ : (k, d, d) ndarray or None
        ORCLUS covariance eigenvectors (columns, descending eigenvalue);
        None for the other variants.
    """

    def __init__(
        self,
        variant: str = "clique",
        *,
        n_clusters: int = 3,
        subspace_dim: int = 2,
        bin_width: float = 0.75,
        min_samples: int = 12,
        max_dim: int = 2,
        n_restarts: int = 8,
        max_iter: int = 100,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_clusters = _positive_int(n_clusters, "n_clusters")
        self.subspace_dim = _positive_int(subspace_dim, "subspace_dim")
        self.bin_width = _positive_float(bin_width, "bin_width")
        self.min_samples = _positive_int(min_samples, "min_samples")
        self.max_dim = _positive_int(max_dim, "max_dim")
        if self.max_dim < self.subspace_dim and variant == "clique":
            # max_dim bounds the clique search only; keep them consistent
            pass
        self.n_restarts = _positive_int(n_restarts, "n_restarts")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.subspaces_: list[tuple[int, ...]] = []
        self.centres_: np.ndarray | None = None
        self.objective_: float | None = None
        self.bases_: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # CLIQUE
    # ------------------------------------------------------------------ #
    def _bin_index(self, X: np.ndarray) -> np.ndarray:
        return np.floor((X - self._mins) / self.bin_width).astype(int)

    def _dense_cells(self, bins: np.ndarray, subspace):
        counts = Counter(
            tuple(row) for row in bins[:, list(subspace)]
        )
        return {
            cell for cell, cnt in counts.items() if cnt >= self.min_samples
        }, counts

    def _clique_candidates(self, bins: np.ndarray, d: int):
        dense: dict[tuple[int, ...], set] = {}
        counts_by_sub: dict[tuple[int, ...], Counter] = {}
        for size in range(1, self.max_dim + 1):
            cands: list[tuple[int, ...]] = []
            if size == 1:
                cands = [(j,) for j in range(d)]
            else:
                prev = [s for s in dense if len(s) == size - 1]
                seen: set[tuple[int, ...]] = set()
                for a, b in combinations(prev, 2):
                    union = tuple(sorted(set(a) | set(b)))
                    if len(union) != size or union in seen:
                        continue
                    if all(
                        tuple(x for x in union if x != drop) in dense
                        for drop in union
                    ):
                        seen.add(union)
                        cands.append(union)
            for sub in cands:
                cells, counts = self._dense_cells(bins, sub)
                if cells:
                    dense[sub] = cells
                    counts_by_sub[sub] = counts
        # maximal dense subspaces only (not a subset of another dense one)
        maximal = [
            s
            for s in dense
            if not any(set(s) < set(t) for t in dense if t != s)
        ]
        return maximal, dense, counts_by_sub

    @staticmethod
    def _components(cells):
        cells = list(cells)
        cell_set = set(cells)
        seen: set = set()
        comps = []
        for cell in cells:
            if cell in seen:
                continue
            stack, comp = [cell], []
            seen.add(cell)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for other in cell_set:
                    if other in seen:
                        continue
                    if all(abs(a - b) <= 1 for a, b in zip(cur, other, strict=True)):
                        seen.add(other)
                        stack.append(other)
            comps.append(set(comp))
        return comps

    def _fit_clique(self, X: np.ndarray, bins: np.ndarray) -> None:
        d = X.shape[1]
        maximal, dense, counts_by_sub = self._clique_candidates(bins, d)
        self.n_dense_cells_ = int(sum(len(dense[s]) for s in maximal))
        candidates = []  # (specificity key, subspace, cell set, point idx)
        for sub in maximal:
            for comp in self._components(dense[sub]):
                point_idx = [
                    i
                    for i in range(bins.shape[0])
                    if tuple(bins[i, list(sub)]) in comp
                ]
                if not point_idx:
                    continue
                density = len(point_idx) / max(len(comp), 1)
                candidates.append((len(sub), density, sub, comp, point_idx))
        candidates.sort(key=lambda c: (-c[0], -c[1]))
        labels = np.full(X.shape[0], -1, dtype=int)
        subspaces: list[tuple[int, ...]] = []
        cell_sets: list[set] = []
        for _dim, _dens, sub, comp, point_idx in candidates:
            fresh = [i for i in point_idx if labels[i] < 0]
            if not fresh:
                continue
            cid = len(subspaces)
            labels[fresh] = cid
            subspaces.append(tuple(sub))
            cell_sets.append(set(comp))
        self.labels_ = labels
        self.subspaces_ = subspaces
        self._clique_cells = cell_sets
        if subspaces:
            self.centres_ = np.array(
                [
                    X[labels == j].mean(axis=0)
                    if np.any(labels == j)
                    else X.mean(axis=0)
                    for j in range(len(subspaces))
                ]
            )
        else:
            self.centres_ = np.empty((0, d))
        self.n_clusters_ = len(subspaces)
        self.objective_ = None
        self.bases_ = None

    # ------------------------------------------------------------------ #
    # PROCLUS
    # ------------------------------------------------------------------ #
    @staticmethod
    def _proclus_distances(X, centres, subspaces):
        n, k = X.shape[0], centres.shape[0]
        dists = np.empty((n, k))
        for j, sub in enumerate(subspaces):
            diff = X[:, list(sub)] - centres[j, list(sub)]
            dists[:, j] = np.sqrt((diff * diff).mean(axis=1))
        return dists

    def _proclus_run(self, X, rng):
        n, d = X.shape
        k, ell = self.n_clusters, self.subspace_dim
        idx = rng.choice(n, size=k, replace=False)
        centres = X[idx].copy()
        subspaces = [
            tuple(sorted(rng.choice(d, size=ell, replace=False).tolist()))
            for _ in range(k)
        ]
        labels = np.zeros(n, dtype=int)
        for _ in range(self.max_iter):
            dists = self._proclus_distances(X, centres, subspaces)
            new_labels = np.argmin(dists, axis=1)
            for j in range(k):
                members = X[new_labels == j]
                if members.shape[0] == 0:
                    centres[j] = X[int(rng.integers(n))]
                    continue
                centres[j] = members.mean(axis=0)
                variances = members.var(axis=0)
                order = np.argsort(variances, kind="mergesort")
                subspaces[j] = tuple(sorted(order[:ell].tolist()))
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
        dists = self._proclus_distances(X, centres, subspaces)
        objective = float(dists[np.arange(n), labels].sum())
        return labels, centres, subspaces, objective

    # ------------------------------------------------------------------ #
    # ORCLUS
    # ------------------------------------------------------------------ #
    @staticmethod
    def _orclus_distances(X, centres, bases, eigvals_list, ell):
        n, k = X.shape[0], centres.shape[0]
        dists = np.empty((n, k))
        for j in range(k):
            basis = bases[j]
            diff = X - centres[j]
            proj = diff @ basis
            # The affine subspace is spanned by the d - ell largest
            # eigenvectors (the directions the cluster extends along);
            # distance to it is the energy in the ell smallest
            # eigenvectors (the tight, focus directions). ORCLUS
            # whitens by the complement eigenvalues; the unwhitened
            # form is used here because whitening by near-zero
            # eigenvalues dominates assignment with noise axes.
            comp = proj[:, proj.shape[1] - ell:]
            dists[:, j] = np.sqrt((comp * comp).sum(axis=1) + EPS)
        return dists

    def _orclus_update_subspace(self, members) -> tuple:
        centre = members.mean(axis=0)
        cov = np.cov(members.T, bias=True) if members.shape[1] > 1 else np.eye(1)
        cov = np.atleast_2d(cov)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(-vals, kind="mergesort")
        return centre, vecs[:, order], vals[order]

    def _orclus_run(self, X, rng):
        n, d = X.shape
        k, ell = self.n_clusters, self.subspace_dim
        idx = rng.choice(n, size=k, replace=False)
        centres = X[idx].copy()
        bases = np.repeat(np.eye(d)[None], k, axis=0)
        eigvals = [np.ones(d) for _ in range(k)]
        labels = np.zeros(n, dtype=int)
        # seed subspaces from a full-space nearest-centre assignment;
        # identity bases would otherwise make the first complement the
        # arbitrary last d - ell coordinate axes
        full_d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(full_d2, axis=1)
        for j in range(k):
            members = X[labels == j]
            if members.shape[0] >= 2:
                centre, basis, vals = self._orclus_update_subspace(members)
                centres[j], bases[j], eigvals[j] = centre, basis, vals
        for _ in range(self.max_iter):
            dists = self._orclus_distances(X, centres, bases, eigvals, ell)
            new_labels = np.argmin(dists, axis=1)
            for j in range(k):
                members = X[new_labels == j]
                if members.shape[0] < 2:
                    centres[j] = X[int(rng.integers(n))]
                    bases[j] = np.eye(d)
                    eigvals[j] = np.ones(d)
                    continue
                centre, basis, vals = self._orclus_update_subspace(members)
                centres[j] = centre
                bases[j] = basis
                eigvals[j] = vals
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
        dists = self._orclus_distances(X, centres, bases, eigvals, ell)
        objective = float(dists[np.arange(n), labels].sum())
        return labels, centres, bases, eigvals, objective

    # ------------------------------------------------------------------ #
    # Fit / predict
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> SubspaceClustering:
        """X: (n, d) -> labels_ (n,), subspaces_ (list of k tuples)."""
        X = _check_X(X)
        self._X = X
        n, d = X.shape
        if self.subspace_dim > d:
            raise ValueError("subspace_dim must not exceed n_features")
        if self.variant == "clique":
            if self.max_dim > d:
                raise ValueError("max_dim must not exceed n_features")
            self._mins = X.min(axis=0)
            bins = self._bin_index(X)
            self._fit_clique(X, bins)
            return self
        if self.n_clusters > n:
            raise ValueError("n_clusters must not exceed n_samples")
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_restarts):
            if self.variant == "proclus":
                result = self._proclus_run(X, rng)
                objective = result[3]
            else:
                result = self._orclus_run(X, rng)
                objective = result[4]
            if best is None or objective < best[0]:
                best = (objective, result)
        objective, result = best
        self.objective_ = objective
        if self.variant == "proclus":
            labels, centres, subspaces, _obj = result
            self.labels_ = labels
            self.centres_ = centres
            self.subspaces_ = list(subspaces)
            self.bases_ = None
            self.n_dense_cells_ = None
        else:
            labels, centres, bases, eigvals, _obj = result
            self.labels_ = labels
            self.centres_ = centres
            self.bases_ = bases
            self.n_dense_cells_ = None
            tight = []
            for j in range(centres.shape[0]):
                members = X[labels == j]
                if members.shape[0] < 2:
                    tight.append(tuple(range(min(self.subspace_dim, d))))
                    continue
                variances = members.var(axis=0)
                order = np.argsort(variances, kind="mergesort")
                tight.append(tuple(sorted(order[: self.subspace_dim].tolist())))
            self.subspaces_ = tight
            self._eigvals = eigvals
        self.n_clusters_ = int(self.centres_.shape[0])
        return self

    def _predict_clique(self, X: np.ndarray) -> np.ndarray:
        bins = self._bin_index(X)
        labels = np.full(X.shape[0], -1, dtype=int)
        order = sorted(
            range(len(self.subspaces_)),
            key=lambda j: (-len(self.subspaces_[j]), j),
        )
        for j in order:
            sub = list(self.subspaces_[j])
            cells = self._clique_cells[j]
            for i in range(X.shape[0]):
                if labels[i] < 0 and tuple(bins[i, sub]) in cells:
                    labels[i] = j
        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) labels (-1 when clique covers no cell)."""
        if self.labels_ is None or not hasattr(self, "_X"):
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self._X.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        if self.variant == "clique":
            return self._predict_clique(X)
        if self.variant == "proclus":
            dists = self._proclus_distances(X, self.centres_, self.subspaces_)
            return np.argmin(dists, axis=1)
        dists = self._orclus_distances(
            X, self.centres_, self.bases_, self._eigvals, self.subspace_dim
        )
        return np.argmin(dists, axis=1)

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


_TRUE_SUBSPACES = ((0, 1), (2, 3), (4, 5))


def _majority_subspace_match(labels, truth, subspaces) -> int:
    matched = 0
    for t in range(3):
        rows = labels[truth == t]
        rows = rows[rows >= 0]
        if rows.size == 0:
            continue
        majority = int(np.bincount(rows).argmax())
        if tuple(subspaces[majority]) == _TRUE_SUBSPACES[t]:
            matched += 1
    return matched


def main() -> None:
    rng = np.random.default_rng(0)
    d, per = 6, 120
    truth = np.repeat(np.arange(3), per)
    offsets = (-4.0, 4.0, -4.0)
    X = rng.normal(0.0, 2.0, size=(3 * per, d))
    for t, dims in enumerate(_TRUE_SUBSPACES):
        rows = truth == t
        X[np.ix_(rows, list(dims))] = rng.normal(
            offsets[t], 0.30, size=(per, len(dims))
        )

    clique = SubspaceClustering(
        "clique", bin_width=0.75, min_samples=20, max_dim=2
    ).fit(X)
    covered = clique.labels_ >= 0
    score_c = _adjusted_rand(clique.labels_[covered], truth[covered])
    match_c = _majority_subspace_match(clique.labels_, truth, clique.subspaces_)
    print(
        f"subspace_clustering: clique ARI {score_c:.3f} "
        f"clusters {clique.n_clusters_} covered {covered.mean():.2f} "
        f"dense cells {clique.n_dense_cells_} matched subspaces {match_c}/3"
    )
    assert score_c > 0.85, score_c
    assert covered.mean() > 0.6, covered.mean()
    assert match_c >= 2, (match_c, clique.subspaces_)

    proclus = SubspaceClustering(
        "proclus", n_clusters=3, subspace_dim=2, n_restarts=12, seed=1
    ).fit(X)
    score_p = _adjusted_rand(proclus.labels_, truth)
    match_p = _majority_subspace_match(
        proclus.labels_, truth, proclus.subspaces_
    )
    print(
        f"subspace_clustering: proclus ARI {score_p:.3f} "
        f"objective {proclus.objective_:.1f} matched subspaces {match_p}/3 "
        f"subspaces {proclus.subspaces_}"
    )
    assert score_p > 0.85, score_p
    assert match_p >= 2, (match_p, proclus.subspaces_)

    orclus = SubspaceClustering(
        "orclus", n_clusters=3, subspace_dim=2, n_restarts=12, seed=1
    ).fit(X)
    score_o = _adjusted_rand(orclus.labels_, truth)
    match_o = _majority_subspace_match(orclus.labels_, truth, orclus.subspaces_)
    print(
        f"subspace_clustering: orclus ARI {score_o:.3f} "
        f"objective {orclus.objective_:.1f} matched tight dims {match_o}/3 "
        f"tight dims {orclus.subspaces_}"
    )
    assert score_o > 0.85, score_o
    assert match_o >= 2, (match_o, orclus.subspaces_)
    assert orclus.bases_.shape == (3, d, d)
    for basis in orclus.bases_:
        assert np.allclose(basis.T @ basis, np.eye(d), atol=1e-8)

    for model in (clique, proclus, orclus):
        assert model.predict(X[:4]).shape == (4,)
    again = SubspaceClustering(
        "proclus", n_clusters=3, subspace_dim=2, n_restarts=12, seed=1
    ).fit(X)
    assert np.array_equal(again.labels_, proclus.labels_)

    refused = 0
    bad_calls = [
        lambda: SubspaceClustering("bisecting"),
        lambda: SubspaceClustering(n_clusters=0),
        lambda: SubspaceClustering(subspace_dim=0),
        lambda: SubspaceClustering(bin_width=0.0),
        lambda: SubspaceClustering(min_samples=0),
        lambda: SubspaceClustering(max_dim=0),
        lambda: SubspaceClustering(n_restarts=0),
        lambda: SubspaceClustering(max_iter=0),
        lambda: SubspaceClustering(seed=-1),
        lambda: SubspaceClustering("proclus", subspace_dim=7).fit(X),
        lambda: SubspaceClustering("proclus", n_clusters=1000).fit(X),
        lambda: SubspaceClustering("clique", max_dim=7).fit(X),
        lambda: SubspaceClustering().fit(np.ones(5)),
        lambda: SubspaceClustering().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: SubspaceClustering().predict(X),
        lambda: proclus.predict(np.ones((2, 3))),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("subspace_clustering demo passed")


if __name__ == "__main__":
    main()
