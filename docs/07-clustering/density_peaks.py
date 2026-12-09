"""Density peaks clustering — centres are dense and far from denser points.

Chapter:   07-clustering
Companion: density_peaks.md
Tier 2 · 4 variants: dpc, adaptive, fuzzy, density_cut

Rodriguez and Laio's density peaks algorithm scores every point by a
local density rho and by delta, its distance to the nearest point of
higher density. Cluster centres have both large: gamma = rho * delta
picks them out of the rho-delta plane, and every other point joins the
cluster of its nearest denser neighbour, following the chain uphill.
`adaptive` replaces the global cutoff distance with a per-point
k-nearest-neighbour scale. `fuzzy` assigns soft memberships from the
centres' gammas and distances. `density_cut` instead cuts the uphill
chains where delta is large, so the cluster count emerges from the cuts.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("dpc", "adaptive", "fuzzy", "density_cut")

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


def _unit(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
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


class DensityPeaks:
    """Density peaks clustering (Rodriguez and Laio, 2014).

    Parameters
    ----------
    variant : one of VARIANTS
        `dpc` uses the cutoff kernel for rho with a global `dc`.
        `adaptive` estimates rho by a kNN density estimator from the
        `n_neighbors`-th neighbour distance. `fuzzy` uses a Gaussian
        kernel density and soft centre memberships. `density_cut` builds
        the uphill parent graph and cuts edges longer than `cut_quantile`
        of the delta distribution.
    n_clusters : int, default 3
        Number of centres for `dpc`, `adaptive`, `fuzzy`.
    dc : float or None, default None
        Cutoff distance; `None` uses the `dc_quantile` quantile of the
        pairwise distances.
    dc_quantile : float, default 0.02
        Quantile for estimating `dc` (the 2% rule of the paper).
    n_neighbors : int, default 10
        Neighbour order for the `adaptive` kNN density estimate.
    cut_quantile : float, default 0.9
        Delta quantile for `density_cut` cuts.
    seed : int, default 0
        Validated for API uniformity; the algorithm is deterministic.

    Attributes
    ----------
    labels_ : (n,) int
        Cluster index per point (centres first, in gamma order for the
        top-k variants; component order for `density_cut`).
    centres_ : (k,) int
        Row indices of the cluster centres.
    rho_ : (n,) float
        Local density per point.
    delta_ : (n,) float
        Distance to the nearest denser point (max distance for the top point).
    gamma_ : (n,) float
        rho * delta.
    parent_ : (n,) int
        Nearest denser neighbour per point (-1 for the global top point).
    membership_ : (n, k) float or None
        Fuzzy memberships for `fuzzy`, else None. Rows sum to 1.
    """

    def __init__(
        self,
        variant: str = "dpc",
        *,
        n_clusters: int = 3,
        dc: float | None = None,
        dc_quantile: float = 0.02,
        n_neighbors: int = 10,
        cut_quantile: float = 0.9,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_clusters = _positive_int(n_clusters, "n_clusters")
        self.dc = None if dc is None else _positive_float(dc, "dc")
        self.dc_quantile = _unit(dc_quantile, "dc_quantile")
        self.n_neighbors = _positive_int(n_neighbors, "n_neighbors")
        self.cut_quantile = _unit(cut_quantile, "cut_quantile")
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.centres_: np.ndarray | None = None
        self.rho_: np.ndarray | None = None
        self.delta_: np.ndarray | None = None
        self.gamma_: np.ndarray | None = None
        self.parent_: np.ndarray | None = None
        self.membership_: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Density and uphill structure
    # ------------------------------------------------------------------ #
    def _density(self, D: np.ndarray, dim: int = 2) -> np.ndarray:
        n = D.shape[0]
        if self.variant == "dpc":
            if self.dc is None:
                upper = D[np.triu_indices(n, k=1)]
                dc = float(np.quantile(upper, self.dc_quantile))
            else:
                dc = self.dc
            self.dc_ = max(dc, EPS)
            return (self.dc_ > D).sum(axis=1).astype(float) - 1.0
        if self.variant == "adaptive":
            # kNN density estimate: rho falls as the kth-neighbour
            # distance grows, so density peaks sit where neighbours pack.
            k = min(self.n_neighbors, n - 1)
            sigma = np.sort(D, axis=1)[:, k]
            sigma = np.maximum(sigma, EPS)
            scale = float(np.median(sigma))
            return (scale / sigma) ** dim
        # fuzzy and density_cut use the Gaussian kernel at dc
        if self.dc is None:
            upper = D[np.triu_indices(n, k=1)]
            dc = float(np.quantile(upper, 0.05))
        else:
            dc = self.dc
        self.dc_ = max(dc, EPS)
        return np.exp(-((D / self.dc_) ** 2)).sum(axis=1) - 1.0

    @staticmethod
    def _uphill(D: np.ndarray, rho: np.ndarray):
        n = rho.size
        order = np.lexsort((np.arange(n), -rho))
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(n)
        parent = np.full(n, -1, dtype=int)
        delta = np.zeros(n)
        for pos, point in enumerate(order):
            if pos == 0:
                delta[point] = float(D[point].max())
                continue
            higher = order[:pos]
            nearest = int(higher[int(np.argmin(D[point, higher]))])
            parent[point] = nearest
            delta[point] = float(D[point, nearest])
        return parent, delta, order, rank

    def _assign_uphill(self, parent, centres):
        n = parent.size
        centre_label = {int(c): j for j, c in enumerate(centres)}
        labels = np.full(n, -1, dtype=int)
        for i in range(n):
            node = i
            seen = 0
            while node not in centre_label and node >= 0 and seen <= n:
                node = int(parent[node])
                seen += 1
            labels[i] = centre_label.get(int(node), 0)
        return labels

    def _assign_cut(self, parent, delta):
        n = parent.size
        threshold = float(np.quantile(delta[1:], self.cut_quantile)) if n > 2 else 0.0
        self.cut_threshold_ = threshold
        labels = np.full(n, -1, dtype=int)
        next_label = 0
        centres = []
        for i in range(n):
            if labels[i] >= 0:
                continue
            # climb to the component root (cut edge or top point)
            chain = []
            node = i
            while True:
                chain.append(node)
                p = int(parent[node])
                if p < 0 or delta[node] > threshold:
                    break
                node = p
                if len(chain) > n:
                    break
            root = chain[-1]
            if root not in centres:
                centres.append(root)
            cid = centres.index(root)
            for node in chain:
                if labels[node] < 0:
                    labels[node] = cid
            next_label += 1
        return labels, np.array(centres, dtype=int)

    def _fuzzy_memberships(self, D: np.ndarray, centres: np.ndarray):
        gamma = self.gamma_
        scale = np.maximum(gamma[centres], EPS)
        strength = scale / scale.max()
        dists = D[:, centres]
        sigma = max(float(np.median(dists.min(axis=1))), EPS)
        affinity = strength[None, :] * np.exp(-(dists ** 2) / (2.0 * sigma ** 2))
        totals = affinity.sum(axis=1, keepdims=True)
        return affinity / np.maximum(totals, EPS)

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> DensityPeaks:
        """X: (n, d) -> labels_ (n,), centres_ (k,)."""
        X = _check_X(X)
        self._X = X
        n = X.shape[0]
        if self.variant != "density_cut" and self.n_clusters > n:
            raise ValueError("n_clusters must not exceed n_samples")
        if self.n_neighbors >= n:
            raise ValueError("n_neighbors must be smaller than n_samples")
        D = _pairwise(X)
        rho = self._density(D, dim=X.shape[1])
        parent, delta, order, _rank = self._uphill(D, rho)
        gamma = rho * delta
        self.rho_, self.delta_, self.gamma_, self.parent_ = rho, delta, gamma, parent
        self._order = order
        if self.variant == "density_cut":
            labels, centres = self._assign_cut(parent, delta)
            self.centres_ = centres
            self.labels_ = labels
            self.membership_ = None
        else:
            centres = order[np.argsort(-gamma[order], kind="mergesort")][
                : self.n_clusters
            ]
            # top-k by gamma, reported in descending gamma order
            centres = centres[np.argsort(-gamma[centres], kind="mergesort")]
            self.centres_ = np.asarray(centres, dtype=int)
            if self.variant == "fuzzy":
                membership = self._fuzzy_memberships(D, self.centres_)
                self.membership_ = membership
                self.labels_ = np.argmax(membership, axis=1).astype(int)
            else:
                self.membership_ = None
                self.labels_ = self._assign_uphill(parent, self.centres_)
        self.n_clusters_ = int(self.centres_.size)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) nearest-centre labels."""
        if self.centres_ is None or not hasattr(self, "_X"):
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self._X.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        centres_X = self._X[self.centres_]
        d2 = ((X[:, None, :] - centres_X[None, :, :]) ** 2).sum(axis=2)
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
    # rings: density peaks should not need a centroid geometry
    ang_in = rng.uniform(0.0, 2.0 * np.pi, 140)
    inner = np.column_stack([np.cos(ang_in), np.sin(ang_in)]) * 0.8
    ang_out = rng.uniform(0.0, 2.0 * np.pi, 140)
    outer = np.column_stack([np.cos(ang_out), np.sin(ang_out)]) * 2.4
    X_rings = np.vstack([inner, outer]) + rng.normal(0.0, 0.07, size=(280, 2))
    truth_rings = np.repeat(np.arange(2), 140)

    dpc = DensityPeaks("dpc", n_clusters=2, dc_quantile=0.03).fit(X_rings)
    score = _adjusted_rand(dpc.labels_, truth_rings)
    print(
        f"density_peaks: dpc rings ARI {score:.3f} centres {dpc.centres_} "
        f"dc {dpc.dc_:.3f}"
    )
    # Known failure, asserted as such: top-gamma picks two sub-peaks of
    # the dense inner ring, so the outer ring never gets a centre.
    assert np.all(dpc.centres_ < 140), dpc.centres_
    assert score < 0.35, score
    top_gamma = np.sort(dpc.gamma_)[::-1][:2]
    assert np.allclose(np.sort(dpc.gamma_[dpc.centres_])[::-1], top_gamma)
    # parent chains climb in density (ties broken by row order)
    for i in range(X_rings.shape[0]):
        p = int(dpc.parent_[i])
        if p >= 0:
            assert dpc.rho_[p] > dpc.rho_[i] or (
                dpc.rho_[p] == dpc.rho_[i] and p < i
            )

    centres = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    truth = np.repeat(np.arange(3), 80)
    X = centres[truth] + rng.normal(0.0, 0.5, size=(240, 2))

    blobs = DensityPeaks("dpc", n_clusters=3, dc_quantile=0.02).fit(X)
    score_b = _adjusted_rand(blobs.labels_, truth)
    print(
        f"density_peaks: dpc blobs ARI {score_b:.3f} "
        f"centres {blobs.centres_} dc {blobs.dc_:.3f}"
    )
    assert score_b > 0.95, score_b

    adapt = DensityPeaks("adaptive", n_clusters=3, n_neighbors=10).fit(X)
    score_a = _adjusted_rand(adapt.labels_, truth)
    print(
        f"density_peaks: adaptive ARI {score_a:.3f} "
        f"centres {adapt.centres_} rho range "
        f"[{adapt.rho_.min():.1f}, {adapt.rho_.max():.1f}]"
    )
    assert score_a > 0.95, score_a

    fuzzy = DensityPeaks("fuzzy", n_clusters=3).fit(X)
    score_f = _adjusted_rand(fuzzy.labels_, truth)
    print(
        f"density_peaks: fuzzy ARI {score_f:.3f} "
        f"membership row-sum err {np.abs(fuzzy.membership_.sum(axis=1) - 1).max():.1e} "
        f"mean max membership {fuzzy.membership_.max(axis=1).mean():.2f}"
    )
    assert score_f > 0.95, score_f
    assert np.allclose(fuzzy.membership_.sum(axis=1), 1.0)

    cut = DensityPeaks("density_cut", cut_quantile=0.99).fit(X)
    score_c = _adjusted_rand(cut.labels_, truth)
    print(
        f"density_peaks: density_cut ARI {score_c:.3f} "
        f"clusters {cut.n_clusters_} centres {cut.centres_} "
        f"cut {cut.cut_threshold_:.2f}"
    )
    assert cut.n_clusters_ == 3, cut.n_clusters_
    assert score_c > 0.95, score_c

    for model in (dpc, adapt, fuzzy, cut):
        assert model.predict(X[:3] if model is not dpc else X_rings[:3]).shape == (3,)
    again = DensityPeaks("dpc", n_clusters=2, dc_quantile=0.03).fit(X_rings)
    assert np.array_equal(again.centres_, dpc.centres_)

    refused = 0
    bad_calls = [
        lambda: DensityPeaks("dbscan"),
        lambda: DensityPeaks(n_clusters=0),
        lambda: DensityPeaks(dc=0.0),
        lambda: DensityPeaks(dc_quantile=0.0),
        lambda: DensityPeaks(dc_quantile=1.0),
        lambda: DensityPeaks(cut_quantile=1.5),
        lambda: DensityPeaks(n_neighbors=0),
        lambda: DensityPeaks(seed=-1),
        lambda: DensityPeaks(n_clusters=1000).fit(X),
        lambda: DensityPeaks(n_neighbors=1000).fit(X),
        lambda: DensityPeaks().fit(np.ones(5)),
        lambda: DensityPeaks().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: DensityPeaks().predict(X),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("density_peaks demo passed")


if __name__ == "__main__":
    main()
