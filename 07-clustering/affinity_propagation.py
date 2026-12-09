"""Affinity propagation — exemplars chosen by message passing.

Chapter:   07-clustering
Companion: affinity_propagation.md
Tier 2 · 3 variants: ap, damped, sparse_ap

Affinity propagation (Frey and Dueck) treats every point as a potential
exemplar and exchanges two messages between points:

    responsibility  r(i, k) = s(i, k) - max_{k' != k} [a(i, k') + s(i, k')]
    availability    a(i, k) = min(0, r(k, k) + sum_{i'} max(0, r(i', k)))

with similarities s(i, k) = -||x_i - x_k||^2 off the diagonal and a
preference s(k, k) on it. Point k is an exemplar when its self-evidence
a(k, k) + r(k, k) is positive, and every point joins its best exemplar.
The number of clusters is whatever the preferences support. `damped`
raises the message damping that stops oscillation; `sparse_ap` keeps
only the strongest `n_neighbors` similarities per point.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ap", "damped", "sparse_ap")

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


class AffinityPropagation:
    """Affinity propagation exemplar clustering.

    Parameters
    ----------
    variant : one of VARIANTS
        `ap` uses `damping` (default 0.5). `damped` uses damping 0.9
        unless `damping` is given explicitly. `sparse_ap` allows only
        the `n_neighbors` largest similarities per point (plus the
        diagonal); disallowed messages stay at -inf.
    damping : float or None, default None
        Damping factor in [0, 1); `None` resolves per variant as above.
    max_iter : int, default 200
        Message-passing iterations.
    preference : float or None, default None
        Diagonal similarity; `None` uses the median off-diagonal
        similarity.
    n_neighbors : int, default 20
        Kept similarities per point for `sparse_ap`.
    tol : int, default 15
        Iterations with an unchanged exemplar set before declaring
        convergence.
    seed : int, default 0
        Validated for API uniformity; message passing is deterministic.

    Attributes
    ----------
    labels_ : (n,) int
        Index into `exemplars_` of each point's chosen exemplar.
    exemplars_ : (k,) int
        Row indices chosen as exemplars.
    responsibilities_ : (n, n) float
        Final responsibility messages (sparse rows contain -inf).
    availabilities_ : (n, n) float
        Final availability messages.
    similarities_ : (n, n) float
        Similarity matrix actually used (masked for `sparse_ap`).
    n_iter_ : int
        Iterations run.
    converged_ : bool
        Whether the exemplar set stabilised for `tol` iterations.
    """

    def __init__(
        self,
        variant: str = "ap",
        *,
        damping: float | None = None,
        max_iter: int = 200,
        preference: float | None = None,
        n_neighbors: int = 20,
        tol: int = 15,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        if damping is None:
            self.damping = 0.9 if variant == "damped" else 0.5
        else:
            if isinstance(damping, bool):
                raise ValueError("damping must be a number in [0, 1)")
            value = float(damping)
            if not np.isfinite(value) or value < 0.0 or value >= 1.0:
                raise ValueError("damping must lie in [0, 1)")
            self.damping = value
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.preference = (
            None if preference is None else float(preference)
        )
        if preference is not None and not np.isfinite(float(preference)):
            raise ValueError("preference must be finite")
        self.n_neighbors = _positive_int(n_neighbors, "n_neighbors")
        self.tol = _positive_int(tol, "tol")
        self.seed = _seed(seed)
        self.labels_: np.ndarray | None = None
        self.exemplars_: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Messages
    # ------------------------------------------------------------------ #
    @staticmethod
    def _similarities(X: np.ndarray, preference):
        sq = (X * X).sum(axis=1)
        d2 = sq[:, None] - 2.0 * X @ X.T + sq[None, :]
        S = -np.maximum(d2, 0.0)
        n = X.shape[0]
        if preference is None:
            off = S[~np.eye(n, dtype=bool)]
            pref = float(np.median(off))
        else:
            pref = float(preference)
        np.fill_diagonal(S, pref)
        return S, pref

    def _mask_sparse(self, S: np.ndarray) -> np.ndarray:
        n = S.shape[0]
        L = min(self.n_neighbors, n - 1)
        allowed = np.eye(n, dtype=bool)
        # largest similarities off the diagonal per row
        score = S.copy()
        np.fill_diagonal(score, -np.inf)
        order = np.argsort(-score, axis=1)
        top = order[:, :L]
        rows = np.repeat(np.arange(n), L)
        allowed[rows, top.ravel()] = True
        return allowed

    @staticmethod
    def _update(S, allowed, R, A, damping):
        n = S.shape[0]
        cand = A + S
        # top two candidates per row (allowed entries only; S is -inf out)
        order = np.argsort(-cand, axis=1)
        top1_idx = order[:, 0]
        top1 = cand[np.arange(n), top1_idx]
        top2 = cand[np.arange(n), order[:, 1]] if n > 1 else np.full(n, -np.inf)
        competitor = np.where(
            np.arange(n)[None, :] == top1_idx[:, None],
            top2[:, None],
            top1[:, None],
        )
        R_new = S - competitor
        R_new = np.where(allowed, R_new, -np.inf)
        R = damping * R + (1.0 - damping) * R_new
        R = np.where(allowed, R, -np.inf)
        pos = np.maximum(R, 0.0)
        col_sum = pos.sum(axis=0)
        diag_r = np.diag(R).copy()
        diag_pos = np.diag(pos).copy()
        A_new = np.minimum(
            0.0, diag_r[None, :] + col_sum[None, :] - pos - diag_pos[None, :]
        )
        np.fill_diagonal(A_new, col_sum - diag_pos)
        A_new = np.where(allowed, A_new, -np.inf)
        A = damping * A + (1.0 - damping) * A_new
        A = np.where(allowed, A, -np.inf)
        return R, A

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> AffinityPropagation:
        """X: (n, d) -> labels_ (n,), exemplars_ (k,)."""
        X = _check_X(X)
        self._X = X
        n = X.shape[0]
        if self.variant == "sparse_ap" and self.n_neighbors >= n:
            raise ValueError("n_neighbors must be smaller than n_samples")
        S_dense, pref = self._similarities(X, self.preference)
        self.preference_ = pref
        if self.variant == "sparse_ap":
            allowed = self._mask_sparse(S_dense)
            S = np.where(allowed, S_dense, -np.inf)
        else:
            allowed = np.ones((n, n), dtype=bool)
            S = S_dense
        self.allowed_ = allowed
        self.similarities_ = S
        R = np.zeros((n, n))
        A = np.zeros((n, n))
        if self.variant == "sparse_ap":
            R = np.where(allowed, R, -np.inf)
            A = np.where(allowed, A, -np.inf)
        exemplars = np.array([], dtype=int)
        stable = 0
        converged = False
        n_done = 0
        for _step in range(1, self.max_iter + 1):
            n_done = _step
            R, A = self._update(S, allowed, R, A, self.damping)
            evidence_diag = np.diag(A) + np.diag(R)
            new_exemplars = np.nonzero(evidence_diag > 0)[0]
            if new_exemplars.size and np.array_equal(new_exemplars, exemplars):
                stable += 1
                if stable >= self.tol:
                    converged = True
                    break
            else:
                stable = 0
                exemplars = new_exemplars
        self.responsibilities_ = R
        self.availabilities_ = A
        self.n_iter_ = int(n_done)
        self.converged_ = bool(converged)
        evidence_diag = np.diag(A) + np.diag(R)
        if exemplars.size == 0:
            exemplars = np.array([int(np.argmax(evidence_diag))])
        self.exemplars_ = np.asarray(exemplars, dtype=int)
        evidence = A + R
        chosen = np.argmax(evidence[:, self.exemplars_], axis=1)
        self.labels_ = chosen.astype(int)
        self.n_clusters_ = int(self.exemplars_.size)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) nearest-exemplar labels (by similarity)."""
        if self.exemplars_ is None or not hasattr(self, "_X"):
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        if X.shape[1] != self._X.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        ex = self._X[self.exemplars_]
        d2 = ((X[:, None, :] - ex[None, :, :]) ** 2).sum(axis=2)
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
    centres = np.array([[0.0, 0.0], [5.0, 0.5], [1.5, 5.0]])
    truth = np.repeat(np.arange(3), 80)
    X = centres[truth] + rng.normal(0.0, 0.6, size=(240, 2))

    ap = AffinityPropagation("ap", max_iter=200).fit(X)
    score = _adjusted_rand(ap.labels_, truth)
    print(
        f"affinity_propagation: ap ARI {score:.3f} "
        f"exemplars {ap.n_clusters_} iters {ap.n_iter_} "
        f"converged {ap.converged_} preference {ap.preference_:.2f}"
    )
    assert score > 0.85, score
    assert ap.n_clusters_ >= 3, ap.n_clusters_
    # every label indexes a genuine exemplar row
    assert ap.labels_.min() >= 0 and ap.labels_.max() < ap.n_clusters_
    diag_evidence = np.diag(ap.availabilities_) + np.diag(ap.responsibilities_)
    assert np.all(diag_evidence[ap.exemplars_] > -np.inf)

    damped = AffinityPropagation("damped", max_iter=400).fit(X)
    score_d = _adjusted_rand(damped.labels_, truth)
    print(
        f"affinity_propagation: damped ARI {score_d:.3f} "
        f"exemplars {damped.n_clusters_} iters {damped.n_iter_} "
        f"damping {damped.damping}"
    )
    assert score_d > 0.85, score_d
    assert damped.damping == 0.9

    sparse = AffinityPropagation("sparse_ap", n_neighbors=40, max_iter=200).fit(X)
    score_s = _adjusted_rand(sparse.labels_, truth)
    finite_frac = float(np.isfinite(sparse.similarities_).mean())
    print(
        f"affinity_propagation: sparse_ap ARI {score_s:.3f} "
        f"exemplars {sparse.n_clusters_} iters {sparse.n_iter_} "
        f"finite similarities {finite_frac:.2f}"
    )
    assert score_s > 0.85, score_s
    assert finite_frac <= 41.0 / 240.0 + 1e-9, finite_frac
    assert np.all(np.isfinite(sparse.responsibilities_[sparse.allowed_]))

    for model in (ap, damped, sparse):
        assert model.predict(X[:4]).shape == (4,)
    again = AffinityPropagation("ap", max_iter=200)
    again.fit(X)
    assert np.array_equal(again.exemplars_, ap.exemplars_)

    refused = 0
    bad_calls = [
        lambda: AffinityPropagation("kmeans"),
        lambda: AffinityPropagation(damping=1.0),
        lambda: AffinityPropagation(damping=-0.1),
        lambda: AffinityPropagation(max_iter=0),
        lambda: AffinityPropagation(tol=0),
        lambda: AffinityPropagation(n_neighbors=0),
        lambda: AffinityPropagation(seed=-1),
        lambda: AffinityPropagation(preference=np.inf),
        lambda: AffinityPropagation("sparse_ap", n_neighbors=1000).fit(X),
        lambda: AffinityPropagation().fit(np.ones(5)),
        lambda: AffinityPropagation().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: AffinityPropagation().predict(X),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("affinity_propagation demo passed")


if __name__ == "__main__":
    main()
