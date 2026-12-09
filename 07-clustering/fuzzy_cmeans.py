"""Fuzzy c-means — degrees of belonging, in four flavours.

Chapter:   07-clustering
Companion: fuzzy_cmeans.md
Tier 2 · 4 variants: fcm, possibilistic, gustafson_kessel, noise_clustering

Fuzzy c-means (Bezdek) minimises a weighted within-cluster sum

    J_m(U, V) = sum_i sum_k u_ik^m ||x_i - v_k||^2,   sum_k u_ik = 1,

by alternating membership and centre updates. The other variants relax
the row-sum constraint (`possibilistic`: typicalities that need not sum
to 1, so outliers can belong nowhere), adapt the metric to each cluster
(`gustafson_kessel`: Mahalanobis distances from the cluster covariance),
or add an explicit noise cluster at a fixed distance `delta`
(`noise_clustering`, Dave) so far points drop out instead of distorting
every centre.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("fcm", "possibilistic", "gustafson_kessel", "noise_clustering")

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


def _sq_dists(X: np.ndarray, centres: np.ndarray) -> np.ndarray:
    x2 = (X * X).sum(axis=1)[:, None]
    c2 = (centres * centres).sum(axis=1)[None, :]
    return np.maximum(x2 - 2.0 * X @ centres.T + c2, 0.0)


class FuzzyCMeans:
    """Fuzzy c-means and three relaxations of it.

    Parameters
    ----------
    variant : one of VARIANTS
        `fcm` is Bezdek's alternating optimisation. `possibilistic`
        replaces memberships by typicalities with a per-cluster distance
        scale (initialised from a short FCM run; see the companion note).
        `gustafson_kessel` uses covariance-adapted distances.
        `noise_clustering` adds a noise cluster at distance `delta`.
    n_clusters : int, default 3
        Number of clusters `k`.
    m : float, default 2.0
        Fuzzifier, must exceed 1. Larger `m` softens memberships.
    max_iter : int, default 100
        Iteration cap.
    tol : float, default 1e-5
        Stop when the objective changes by less than `tol` relatively.
    noise_distance : float or None, default None
        `delta` for `noise_clustering`; `None` uses the median distance
        from points to their nearest fitted centre after initialisation.
    reg_covar : float, default 1e-6
        Diagonal regularisation for Gustafson-Kessel covariances.
    seed : int, default 0
        Seed for centre initialisation.

    Attributes
    ----------
    membership_ : (n, k) float
        Memberships (FCM/GK/noise) or typicalities (possibilistic).
        Rows sum to 1 except for `possibilistic`, and except for
        `noise_clustering`, whose rows sum to `1 - noise_membership_`.
    noise_membership_ : (n,) float or None
        Noise-cluster membership for `noise_clustering`, else None.
    cluster_centres_ : (k, d) float
        Cluster centres.
    covariances_ : (k, d, d) ndarray or None
        Gustafson-Kessel covariances; None for the other variants.
    labels_ : (n,) int
        Hard labels by largest membership; -1 when the noise cluster wins.
    objective_history_ : list of float
        Objective per iteration (monotone for `fcm`).
    """

    def __init__(
        self,
        variant: str = "fcm",
        *,
        n_clusters: int = 3,
        m: float = 2.0,
        max_iter: int = 100,
        tol: float = 1e-5,
        noise_distance: float | None = None,
        reg_covar: float = 1e-6,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_clusters = _positive_int(n_clusters, "n_clusters")
        self.m = _positive_float(m, "m")
        if self.m <= 1.0:
            raise ValueError("m must exceed 1")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.tol = _positive_float(tol, "tol")
        self.noise_distance = (
            None
            if noise_distance is None
            else _positive_float(noise_distance, "noise_distance")
        )
        self.reg_covar = _positive_float(reg_covar, "reg_covar")
        self.seed = _seed(seed)
        self.membership_: np.ndarray | None = None
        self.noise_membership_: np.ndarray | None = None
        self.cluster_centres_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.objective_history_: list[float] = []

    # ------------------------------------------------------------------ #
    # Initialisation
    # ------------------------------------------------------------------ #
    def _init_centres(self, X: np.ndarray, rng: np.random.Generator):
        n = X.shape[0]
        idx = [int(rng.integers(n))]
        dist = ((X - X[idx[0]]) ** 2).sum(axis=1)
        for _ in range(1, self.n_clusters):
            total = float(dist.sum())
            if total <= EPS:
                idx.append(int(rng.integers(n)))
            else:
                idx.append(int(rng.choice(n, p=dist / total)))
            dist = np.minimum(dist, ((X - X[idx[-1]]) ** 2).sum(axis=1))
        return X[idx].copy()

    # ------------------------------------------------------------------ #
    # Membership updates
    # ------------------------------------------------------------------ #
    def _memberships(self, d2: np.ndarray) -> np.ndarray:
        n, k = d2.shape
        U = np.zeros((n, k))
        zero = d2 <= EPS
        has_zero = zero.any(axis=1)
        safe = np.where(zero, 1.0, d2)
        # U[i, j] = 1 / sum_q (d_ij / d_iq)^(2/(m-1)) with d^2 entries:
        # (d_ij^2 / d_iq^2)^(1/(m-1))
        exponent = 1.0 / (self.m - 1.0)
        ratio2 = safe[:, :, None] / safe[:, None, :]
        denom = (ratio2 ** exponent).sum(axis=2)
        U = 1.0 / np.maximum(denom, EPS)
        if has_zero.any():
            U[has_zero] = 0.0
            rows = np.nonzero(has_zero)[0]
            counts = zero[rows].sum(axis=1)
            U[rows[:, None], np.nonzero(zero[rows])[1]] = (
                1.0 / counts[:, None]
            ).ravel()
        U = np.clip(U, 0.0, 1.0)
        return U

    def _noise_memberships(self, d2: np.ndarray, delta: float):
        exponent = 1.0 / (self.m - 1.0)
        delta2 = delta * delta
        # columns: real clusters, then the noise cluster at distance delta
        extended = np.hstack([d2, np.full((d2.shape[0], 1), delta2)])
        safe = np.maximum(extended, EPS)
        ratio2 = safe[:, :, None] / safe[:, None, :]
        denom = (ratio2 ** exponent).sum(axis=2)
        U_full = 1.0 / np.maximum(denom, EPS)
        zero = extended <= EPS
        has_zero = zero.any(axis=1)
        if has_zero.any():
            U_full[has_zero] = 0.0
            rows = np.nonzero(has_zero)[0]
            counts = zero[rows].sum(axis=1)
            cols = np.nonzero(zero[rows])[1]
            U_full[rows[:, None], cols] = (1.0 / counts[:, None]).ravel()
        return U_full[:, :-1], U_full[:, -1]

    def _typicalities(self, d2: np.ndarray, eta: np.ndarray) -> np.ndarray:
        exponent = 1.0 / (self.m - 1.0)
        scale = np.maximum(eta, EPS)[None, :]
        return 1.0 / (1.0 + (d2 / scale) ** exponent)

    # ------------------------------------------------------------------ #
    # Centre and covariance updates
    # ------------------------------------------------------------------ #
    def _centres(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        powered = weights ** self.m
        totals = np.maximum(powered.sum(axis=0), EPS)
        return (powered.T @ X) / totals[:, None]

    def _covariances(self, X: np.ndarray, U: np.ndarray, centres):
        n, d = X.shape
        k = self.n_clusters
        covs = np.empty((k, d, d))
        powered = U ** self.m
        for j in range(k):
            diff = X - centres[j]
            total = float(powered[:, j].sum())
            cov = (powered[:, j][:, None] * diff).T @ diff / max(total, EPS)
            cov = cov + self.reg_covar * np.eye(d)
            covs[j] = cov
        return covs

    def _gk_d2(self, X: np.ndarray, centres, covs) -> np.ndarray:
        n, d = X.shape
        k = self.n_clusters
        out = np.empty((n, k))
        for j in range(k):
            cov = covs[j]
            det = float(np.linalg.det(cov))
            if det <= EPS:
                det = EPS
            # A_j = det(F_j)^(1/d) F_j^{-1}; distance is quadratic in A_j
            try:
                inv = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                inv = np.linalg.pinv(cov)
            A = (det ** (1.0 / d)) * inv
            diff = X - centres[j]
            out[:, j] = np.maximum((diff @ A * diff).sum(axis=1), 0.0)
        return out

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> FuzzyCMeans:
        """X: (n, d) -> membership_ (n, k), labels_ (n,)."""
        X = _check_X(X)
        n, d = X.shape
        if self.n_clusters > n:
            raise ValueError("n_clusters must not exceed n_samples")
        rng = np.random.default_rng(self.seed)
        centres = self._init_centres(X, rng)
        history: list[float] = []
        covs = None
        eta = None
        delta = self.noise_distance
        U = np.full((n, self.n_clusters), 1.0 / self.n_clusters)
        noise_U = None
        prev = np.inf
        for _ in range(self.max_iter):
            if self.variant == "gustafson_kessel":
                if covs is None:
                    covs = np.repeat(
                        (np.cov(X.T, bias=True) + self.reg_covar * np.eye(d))[None],
                        self.n_clusters,
                        axis=0,
                    )
                d2 = self._gk_d2(X, centres, covs)
                U_new = self._memberships(d2)
            elif self.variant == "possibilistic":
                d2 = _sq_dists(X, centres)
                if eta is None:
                    U_new = self._memberships(d2)
                    # scale from the initial FCM-like memberships
                    eta = ((U_new ** self.m) * d2).sum(axis=0) / np.maximum(
                        (U_new ** self.m).sum(axis=0), EPS
                    )
                else:
                    U_new = self._typicalities(d2, eta)
            elif self.variant == "noise_clustering":
                d2 = _sq_dists(X, centres)
                if delta is None:
                    nearest = np.sqrt(d2.min(axis=1))
                    delta = float(np.median(nearest)) * 2.0
                    delta = max(delta, EPS)
                U_new, noise_U = self._noise_memberships(d2, delta)
            else:
                d2 = _sq_dists(X, centres)
                U_new = self._memberships(d2)
            powered = U_new ** self.m
            objective = float((powered * d2).sum())
            history.append(objective)
            centres = self._centres(X, U_new)
            U = U_new
            if self.variant == "gustafson_kessel":
                covs = self._covariances(X, U, centres)
            if self.variant == "possibilistic":
                d2_new = _sq_dists(X, centres)
                total = np.maximum(powered.sum(axis=0), EPS)
                eta = (powered * d2_new).sum(axis=0) / total
                U = self._typicalities(d2_new, eta)
                objective = float(((U ** self.m) * d2_new).sum())
                history[-1] = objective
            if np.isfinite(prev) and abs(prev - objective) <= self.tol * max(
                1.0, abs(prev)
            ):
                prev = objective
                break
            prev = objective
        self.membership_ = U
        self.cluster_centres_ = centres
        self.objective_history_ = history
        self.n_iter_ = len(history)
        self.covariances_ = covs if self.variant == "gustafson_kessel" else None
        self.eta_ = eta if self.variant == "possibilistic" else None
        if self.variant == "noise_clustering":
            self.noise_membership_ = noise_U
            self.noise_distance_ = float(delta)
            labels = np.argmax(U, axis=1)
            labels = np.where(noise_U > U.max(axis=1), -1, labels)
            self.labels_ = labels.astype(int)
        else:
            self.noise_membership_ = None
            self.labels_ = np.argmax(U, axis=1).astype(int)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (mix, d) -> (mix,) hard labels (noise cluster excluded)."""
        if self.cluster_centres_ is None:
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self.cluster_centres_.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        if self.variant == "possibilistic" and self.eta_ is not None:
            d2 = _sq_dists(X, self.cluster_centres_)
            typical = self._typicalities(d2, self.eta_)
            return np.argmax(typical, axis=1)
        if self.variant == "gustafson_kessel" and self.covariances_ is not None:
            d2 = self._gk_d2(X, self.cluster_centres_, self.covariances_)
            return np.argmax(self._memberships(d2), axis=1)
        d2 = _sq_dists(X, self.cluster_centres_)
        if self.variant == "noise_clustering" and self.noise_membership_ is not None:
            U, noise = self._noise_memberships(d2, self.noise_distance_)
            labels = np.argmax(U, axis=1)
            return np.where(noise > U.max(axis=1), -1, labels).astype(int)
        return np.argmax(self._memberships(d2), axis=1)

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
    centres = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    truth = np.repeat(np.arange(3), 80)
    X = centres[truth] + rng.normal(0.0, 0.5, size=(240, 2))
    outliers = np.array([[12.0, 12.0], [-8.0, 10.0], [14.0, -6.0]])
    X_all = np.vstack([X, outliers])
    inlier = np.r_[np.ones(240, dtype=bool), np.zeros(3, dtype=bool)]

    fcm = FuzzyCMeans("fcm", n_clusters=3, seed=1).fit(X_all)
    score = _adjusted_rand(fcm.labels_[inlier], truth)
    rows = fcm.membership_.sum(axis=1)
    print(
        f"fuzzy_cmeans: fcm ARI {score:.3f} "
        f"objective {fcm.objective_history_[-1]:.2f} iters {fcm.n_iter_}"
    )
    assert score > 0.95, score
    assert np.allclose(rows, 1.0), rows[:5]
    assert np.all(fcm.membership_ >= 0.0) and np.all(fcm.membership_ <= 1.0)
    hist = np.array(fcm.objective_history_)
    assert np.all(np.diff(hist) <= 1e-6), hist[:6]

    pcm = FuzzyCMeans("possibilistic", n_clusters=3, seed=1).fit(X_all)
    score_p = _adjusted_rand(pcm.labels_[inlier], truth)
    typ_rows = pcm.membership_.sum(axis=1)
    print(
        f"fuzzy_cmeans: possibilistic ARI {score_p:.3f} "
        f"typicality row sums inlier {typ_rows[inlier].mean():.2f} "
        f"outlier {typ_rows[~inlier].mean():.2f}"
    )
    assert score_p > 0.90, score_p
    assert np.all(pcm.membership_ >= 0.0) and np.all(pcm.membership_ <= 1.0)
    assert typ_rows[~inlier].mean() < typ_rows[inlier].mean() - 0.3

    gk = FuzzyCMeans("gustafson_kessel", n_clusters=3, seed=1).fit(X_all)
    score_g = _adjusted_rand(gk.labels_[inlier], truth)
    eig_min = min(float(np.linalg.eigvalsh(c).min()) for c in gk.covariances_)
    print(
        f"fuzzy_cmeans: gustafson_kessel ARI {score_g:.3f} "
        f"min covariance eigenvalue {eig_min:.4f}"
    )
    assert score_g > 0.90, score_g
    assert np.allclose(gk.membership_.sum(axis=1), 1.0)
    assert eig_min > 0.0
    for cov in gk.covariances_:
        assert np.allclose(cov, cov.T)

    nc = FuzzyCMeans(
        "noise_clustering", n_clusters=3, noise_distance=2.0, seed=1
    ).fit(X_all)
    score_n = _adjusted_rand(nc.labels_[inlier], truth)
    print(
        f"fuzzy_cmeans: noise_clustering ARI {score_n:.3f} "
        f"outliers labelled noise {int((nc.labels_[~inlier] < 0).sum())}/3 "
        f"noise membership outlier mean {nc.noise_membership_[~inlier].mean():.2f}"
    )
    assert score_n > 0.95, score_n
    assert np.allclose(
        nc.membership_.sum(axis=1) + nc.noise_membership_, 1.0
    )
    assert np.all(nc.labels_[~inlier] < 0), nc.labels_[~inlier]
    assert nc.noise_membership_[~inlier].mean() > 0.8

    for model in (fcm, pcm, gk, nc):
        assert model.predict(X_all[:4]).shape == (4,)
    again = FuzzyCMeans("fcm", n_clusters=3, seed=1).fit(X_all)
    assert np.allclose(again.membership_, fcm.membership_)

    refused = 0
    bad_calls = [
        lambda: FuzzyCMeans("pcm"),
        lambda: FuzzyCMeans(m=1.0),
        lambda: FuzzyCMeans(m=0.5),
        lambda: FuzzyCMeans(n_clusters=0),
        lambda: FuzzyCMeans(max_iter=0),
        lambda: FuzzyCMeans(tol=0.0),
        lambda: FuzzyCMeans(reg_covar=0.0),
        lambda: FuzzyCMeans(noise_distance=-1.0),
        lambda: FuzzyCMeans(seed=-1),
        lambda: FuzzyCMeans(n_clusters=1000).fit(X),
        lambda: FuzzyCMeans().fit(np.ones(5)),
        lambda: FuzzyCMeans().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: FuzzyCMeans().predict(X),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("fuzzy_cmeans demo passed")


if __name__ == "__main__":
    main()
