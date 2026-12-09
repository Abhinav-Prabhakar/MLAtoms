"""BIRCH — summarise points into cluster features, then cluster those.

Chapter:   07-clustering
Companion: birch.md
Tier 2 · 3 variants: birch, cf_tree, phase1_phase2

BIRCH (Zhang, Ramakrishnan and Livny) compresses a stream of points into
cluster features

    CF = (N, LS, SS),   LS = sum x_i,   SS = sum ||x_i||^2,

which are additive: the CF of a union is the sum of the CFs of its parts.
Phase 1 inserts points one by one into a CF-tree bounded by a radius
threshold; each leaf entry is a CF summarising many points, so the tree
is a lossy sketch of the data. Phase 2 clusters the leaf CFs into the
requested number of clusters. `cf_tree` stops after phase 1 and reports
leaf entries as micro-clusters; `birch` merges leaf CFs agglomeratively;
`phase1_phase2` clusters leaf CFs with weighted k-means instead. Keeping
member indices in leaf entries is a demo-scale simplification (a real
BIRCH keeps only the CF); it exists so points can be labelled by entry.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("birch", "cf_tree", "phase1_phase2")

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


class ClusterFeature:
    """A BIRCH cluster feature CF = (N, LS, SS).

    `LS` has shape (d,) and `SS` is the scalar sum of squared norms.
    Centroid, radius and diameter follow from `N`, `LS`, `SS` alone:

        c = LS / N
        R^2 = SS / N - ||c||^2   (radius about the centroid)
    """

    def __init__(self, n: int, ls: np.ndarray, ss: float) -> None:
        self.N = int(n)
        self.LS = np.asarray(ls, dtype=float).copy()
        self.SS = float(ss)

    @classmethod
    def from_point(cls, x: np.ndarray) -> ClusterFeature:
        return cls(1, np.asarray(x, dtype=float).copy(), float((x * x).sum()))

    def __add__(self, other: ClusterFeature) -> ClusterFeature:
        if self.LS.shape != other.LS.shape:
            raise ValueError("cluster features must share a dimension")
        return ClusterFeature(self.N + other.N, self.LS + other.LS,
                              self.SS + other.SS)

    @property
    def centroid(self) -> np.ndarray:
        if self.N < 1:
            raise ValueError("an empty cluster feature has no centroid")
        return self.LS / self.N

    @property
    def radius(self) -> float:
        c = self.centroid
        value = self.SS / self.N - float((c * c).sum())
        return float(np.sqrt(max(value, 0.0)))

    def as_tuple(self) -> tuple[int, np.ndarray, float]:
        return self.N, self.LS.copy(), self.SS


def cf_add(a: ClusterFeature, b: ClusterFeature) -> ClusterFeature:
    """Add two cluster features: (N1+N2, LS1+LS2, SS1+SS2)."""
    return a + b


class _Entry:
    __slots__ = ("cf", "child", "members")

    def __init__(self, cf, child=None, members=None):
        self.cf = cf
        self.child = child
        self.members = list(members) if members is not None else []


class _Node:
    __slots__ = ("is_leaf", "entries")

    def __init__(self, is_leaf: bool):
        self.is_leaf = is_leaf
        self.entries: list[_Entry] = []


def _node_cf(node: _Node) -> ClusterFeature:
    total = None
    for entry in node.entries:
        total = entry.cf if total is None else total + entry.cf
    if total is None:
        raise ValueError("cannot summarise an empty node")
    return total


class Birch:
    """BIRCH with a CF-tree phase 1 and two phase-2 readings.

    Parameters
    ----------
    variant : one of VARIANTS
        `cf_tree` keeps leaf entries as the clusters. `birch` merges
        leaf CFs agglomeratively (closest centroids first, merging by
        CF addition) until `n_clusters` remain. `phase1_phase2` runs
        weighted k-means over leaf CF centroids in phase 2.
    threshold : float, default 0.8
        Maximum radius of a leaf CF before a new entry is created.
    branching_factor : int, default 8
        Maximum entries per tree node before a split.
    n_clusters : int, default 3
        Phase-2 cluster count (ignored by `cf_tree`).
    seed : int, default 0
        Seed for the phase-2 k-means restarts.

    Attributes
    ----------
    labels_ : (n,) int
        Cluster of each point.
    cluster_centres_ : (k, d) float
        Centroids of the final clusters (None-shaped for cf_tree it is
        the leaf-entry centroids, one row per micro-cluster).
    leaf_cfs_ : list of ClusterFeature
        Leaf-entry cluster features after phase 1.
    root_cf_ : ClusterFeature
        Sum of all leaf CFs; equals the CF of the whole data set.
    n_leaf_entries_ : int
        Number of leaf entries (micro-clusters) after phase 1.
    """

    def __init__(
        self,
        variant: str = "birch",
        *,
        threshold: float = 0.8,
        branching_factor: int = 8,
        n_clusters: int = 3,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.threshold = _positive_float(threshold, "threshold")
        self.branching_factor = _positive_int(branching_factor, "branching_factor")
        if self.branching_factor < 2:
            raise ValueError("branching_factor must be at least 2")
        self.n_clusters = _positive_int(n_clusters, "n_clusters")
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.cluster_centres_: np.ndarray | None = None
        self.leaf_cfs_: list[ClusterFeature] = []
        self.root_cf_: ClusterFeature | None = None
        self.n_leaf_entries_ = 0

    # ------------------------------------------------------------------ #
    # CF-tree insertion
    # ------------------------------------------------------------------ #
    @staticmethod
    def _closest_entry(node: _Node, x: np.ndarray) -> int:
        best_pos, best_dist = 0, np.inf
        for pos, entry in enumerate(node.entries):
            dist = float(np.linalg.norm(entry.cf.centroid - x))
            if dist < best_dist:
                best_pos, best_dist = pos, dist
        return best_pos

    def _split_node(self, node: _Node) -> list[_Node]:
        entries = node.entries
        far_a, far_b, far_dist = 0, min(1, len(entries) - 1), -1.0
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                dist = float(
                    np.linalg.norm(
                        entries[i].cf.centroid - entries[j].cf.centroid
                    )
                )
                if dist > far_dist:
                    far_a, far_b, far_dist = i, j, dist
        seed_a = entries[far_a].cf.centroid
        seed_b = entries[far_b].cf.centroid
        left, right = _Node(node.is_leaf), _Node(node.is_leaf)
        for pos, entry in enumerate(entries):
            da = float(np.linalg.norm(entry.cf.centroid - seed_a))
            db = float(np.linalg.norm(entry.cf.centroid - seed_b))
            if pos == far_a or da <= db:
                left.entries.append(entry)
            else:
                right.entries.append(entry)
        if not left.entries or not right.entries:
            # degenerate split (coincident centroids): halve by position
            half = max(1, len(entries) // 2)
            left.entries, right.entries = entries[:half], entries[half:]
            if not right.entries:
                right.entries = left.entries[-1:]
                left.entries = left.entries[:-1]
        return [left, right]

    def _insert(self, node: _Node, point_cf: ClusterFeature, x, index: int):
        """Insert into `node`; return the list of nodes replacing it."""
        if node.is_leaf:
            if node.entries:
                pos = self._closest_entry(node, x)
                entry = node.entries[pos]
                merged = entry.cf + point_cf
                if merged.radius <= self.threshold:
                    entry.cf = merged
                    entry.members.append(index)
                    return [node]
            node.entries.append(_Entry(point_cf, members=[index]))
            if len(node.entries) <= self.branching_factor:
                return [node]
            return self._split_node(node)
        pos = self._closest_entry(node, x)
        child = node.entries[pos].child
        new_children = self._insert(child, point_cf, x, index)
        del node.entries[pos]
        for new_child in new_children:
            node.entries.append(_Entry(_node_cf(new_child), child=new_child))
        if len(node.entries) <= self.branching_factor:
            return [node]
        return self._split_node(node)

    def _collect_leaves(self, node: _Node, out: list[_Node]) -> None:
        if node.is_leaf:
            out.append(node)
            return
        for entry in node.entries:
            self._collect_leaves(entry.child, out)

    # ------------------------------------------------------------------ #
    # Phase 2
    # ------------------------------------------------------------------ #
    def _phase2_agglomerative(self, leaf_cfs: list[ClusterFeature]):
        clusters = list(leaf_cfs)
        while len(clusters) > self.n_clusters:
            best_pair, best_dist = None, np.inf
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    dist = float(
                        np.linalg.norm(
                            clusters[i].centroid - clusters[j].centroid
                        )
                    )
                    if dist < best_dist:
                        best_pair, best_dist = (i, j), dist
            i, j = best_pair
            clusters[i] = clusters[i] + clusters[j]
            del clusters[j]
        return clusters

    def _phase2_kmeans(self, leaf_cfs: list[ClusterFeature], rng):
        weights = np.array([cf.N for cf in leaf_cfs], dtype=float)
        points = np.array([cf.centroid for cf in leaf_cfs])
        k = min(self.n_clusters, len(leaf_cfs))
        best = None
        for _ in range(5):
            idx = rng.choice(len(points), size=k, replace=False)
            centres = points[idx].copy()
            assign = np.zeros(len(points), dtype=int)
            for _it in range(50):
                d2 = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
                new_assign = np.argmin(d2, axis=1)
                new_centres = centres.copy()
                for j in range(k):
                    mask = new_assign == j
                    if mask.any():
                        w = weights[mask]
                        new_centres[j] = (points[mask] * w[:, None]).sum(
                            axis=0
                        ) / w.sum()
                done = np.array_equal(new_assign, assign)
                assign, centres = new_assign, new_centres
                if done:
                    break
            cost = float(
                (weights * ((points - centres[assign]) ** 2).sum(axis=1)).sum()
            )
            if best is None or cost < best[0]:
                best = (cost, centres, assign.copy())
        return self._centres_to_cfs(best[1], leaf_cfs, best[2])

    def _centres_to_cfs(self, centres, leaf_cfs, assign):
        # Rebuild a CF per k-means cluster by summing its leaf CFs, so the
        # phase-2 output is CF-additive just like the agglomerative one.
        out = []
        for j in range(centres.shape[0]):
            total = None
            for cf, a in zip(leaf_cfs, assign, strict=True):
                if a == j:
                    total = cf if total is None else total + cf
            if total is None:
                total = ClusterFeature.from_point(centres[j])
            out.append(total)
        return out

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> Birch:
        """X: (n, d) -> labels_ (n,), cluster_centres_ (k, d)."""
        X = _check_X(X)
        n = X.shape[0]
        if self.variant != "cf_tree" and self.n_clusters > n:
            raise ValueError("n_clusters must not exceed n_samples")
        root = _Node(is_leaf=True)
        root.entries.append(_Entry(ClusterFeature.from_point(X[0]), members=[0]))
        for i in range(1, n):
            point_cf = ClusterFeature.from_point(X[i])
            replaced = self._insert(root, point_cf, X[i], i)
            if len(replaced) > 1:
                new_root = _Node(is_leaf=False)
                for child in replaced:
                    new_root.entries.append(
                        _Entry(_node_cf(child), child=child)
                    )
                root = new_root
            else:
                root = replaced[0]
        self._root = root
        leaves: list[_Node] = []
        self._collect_leaves(root, leaves)
        leaf_entries = [entry for leaf in leaves for entry in leaf.entries]
        self.leaf_cfs_ = [entry.cf for entry in leaf_entries]
        self.n_leaf_entries_ = len(leaf_entries)
        # additivity invariant: leaf CFs sum to the whole-data CF
        total = None
        for cf in self.leaf_cfs_:
            total = cf if total is None else total + cf
        self.root_cf_ = total
        if self.variant == "cf_tree":
            labels = np.empty(n, dtype=int)
            for cid, entry in enumerate(leaf_entries):
                labels[np.array(entry.members, dtype=int)] = cid
            self.labels_ = labels
            self.cluster_centres_ = np.array(
                [cf.centroid for cf in self.leaf_cfs_]
            )
            self.n_clusters_ = len(leaf_entries)
            return self
        if self.n_leaf_entries_ < self.n_clusters:
            raise ValueError(
                "phase 1 produced fewer leaf entries than n_clusters; "
                "lower threshold or branching_factor"
            )
        rng = np.random.default_rng(self.seed)
        if self.variant == "birch":
            final_cfs = self._phase2_agglomerative(self.leaf_cfs_)
        else:
            final_cfs = self._phase2_kmeans(self.leaf_cfs_, rng)
        centres = np.array([cf.centroid for cf in final_cfs])
        self.cluster_centres_ = centres
        self.final_cfs_ = final_cfs
        d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        self.labels_ = np.argmin(d2, axis=1).astype(int)
        self.n_clusters_ = int(centres.shape[0])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) nearest final-centre labels."""
        if self.cluster_centres_ is None:
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self.cluster_centres_.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        d2 = ((X[:, None, :] - self.cluster_centres_[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(d2, axis=1).astype(int)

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
    # CF additivity, checked directly
    a = ClusterFeature.from_point(np.array([1.0, 2.0]))
    b = ClusterFeature.from_point(np.array([3.0, 4.0])) + ClusterFeature.from_point(
        np.array([5.0, 6.0])
    )
    parent = a + b
    assert parent.N == 3
    assert np.allclose(parent.LS, [9.0, 12.0])
    assert np.isclose(parent.SS, 1.0 + 4.0 + 9.0 + 16.0 + 25.0 + 36.0)
    assert np.allclose(parent.centroid, [3.0, 4.0])
    assert np.isclose(parent.radius, float(np.sqrt(16.0 / 3.0)))

    centres = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    truth = np.repeat(np.arange(3), 100)
    X = centres[truth] + rng.normal(0.0, 0.5, size=(300, 2))

    tree = Birch("cf_tree", threshold=0.8, branching_factor=8).fit(X)
    whole = ClusterFeature(sum(1 for _ in range(300)), X.sum(axis=0),
                           float((X * X).sum()))
    assert tree.root_cf_.N == 300
    assert np.allclose(tree.root_cf_.LS, whole.LS)
    assert np.isclose(tree.root_cf_.SS, whole.SS)
    # every leaf entry is at least 90% one true class (micro-cluster purity)
    pure = 0
    for cid in range(tree.n_clusters_):
        members = truth[tree.labels_ == cid]
        if members.size:
            pure += int(np.bincount(members, minlength=3).max() == members.size)
    print(
        f"birch: cf_tree {tree.n_leaf_entries_} leaf entries, "
        f"pure entries {pure}/{tree.n_clusters_}, "
        f"root N {tree.root_cf_.N} SS {tree.root_cf_.SS:.1f}"
    )
    assert tree.n_leaf_entries_ >= 3
    assert pure == tree.n_clusters_, (pure, tree.n_clusters_)

    grouped = Birch(
        "birch", threshold=0.8, branching_factor=8, n_clusters=3
    ).fit(X)
    score = _adjusted_rand(grouped.labels_, truth)
    print(
        f"birch: birch ARI {score:.3f} clusters {grouped.n_clusters_} "
        f"from {grouped.n_leaf_entries_} leaf entries"
    )
    assert score > 0.95, score
    assert grouped.n_clusters_ == 3
    assert np.array_equal(grouped.predict(X), grouped.labels_)

    phased = Birch(
        "phase1_phase2", threshold=0.8, branching_factor=8, n_clusters=3, seed=1
    ).fit(X)
    score_p = _adjusted_rand(phased.labels_, truth)
    print(
        f"birch: phase1_phase2 ARI {score_p:.3f} "
        f"clusters {phased.n_clusters_} from {phased.n_leaf_entries_} entries"
    )
    assert score_p > 0.95, score_p
    # phase-2 CFs still sum to the whole-data CF
    total2 = None
    for cf in phased.final_cfs_:
        total2 = cf if total2 is None else total2 + cf
    assert total2.N == 300 and np.allclose(total2.LS, X.sum(axis=0))

    # force splits: a tiny branching factor and threshold grow a real tree
    forced = Birch(
        "birch", threshold=0.5, branching_factor=2, n_clusters=3
    ).fit(X)
    score_f = _adjusted_rand(forced.labels_, truth)
    print(
        f"birch: forced-split ARI {score_f:.3f} "
        f"leaf entries {forced.n_leaf_entries_} root is_leaf {forced._root.is_leaf}"
    )
    assert not forced._root.is_leaf
    assert forced.n_leaf_entries_ > tree.n_leaf_entries_
    assert score_f > 0.95, score_f
    assert forced.root_cf_.N == 300
    assert np.allclose(forced.root_cf_.LS, X.sum(axis=0))

    radii = [cf.radius for cf in tree.leaf_cfs_]
    print(
        f"birch: leaf radii min {min(radii):.3f} max {max(radii):.3f} "
        f"(threshold 0.8)"
    )
    assert max(radii) <= 0.8 + 1e-9, max(radii)

    refused = 0
    bad_calls = [
        lambda: Birch("birch2"),
        lambda: Birch(threshold=0.0),
        lambda: Birch(branching_factor=1),
        lambda: Birch(n_clusters=0),
        lambda: Birch(seed=-1),
        lambda: Birch(n_clusters=1000).fit(X),
        lambda: Birch().fit(np.ones(5)),
        lambda: Birch().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: Birch().predict(X),
        lambda: cf_add(a, ClusterFeature.from_point(np.array([1.0]))),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("birch demo passed")


if __name__ == "__main__":
    main()
