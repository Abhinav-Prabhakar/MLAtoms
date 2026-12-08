"""Learning to rank — pairwise and listwise losses over graded relevance.

Chapter:   17-recommender
Companion: ranking_losses.md
Tier 2 · 6 variants: ranknet, lambdarank, listnet, listmle, lambdamart,
approx_ndcg
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "ranknet",
    "lambdarank",
    "listnet",
    "listmle",
    "lambdamart",
    "approx_ndcg",
)


# --------------------------------------------------------------------------- #
# Metrics and small numerics
# --------------------------------------------------------------------------- #
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def _dcg(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    order = np.argsort(-scores, kind="stable")[:k]
    gains = np.power(2.0, y[order]) - 1.0
    return float(np.sum(gains / np.log2(np.arange(2, len(order) + 2))))


def _ndcg(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    ideal = _dcg(y, y, k)
    return _dcg(scores, y, k) / ideal if ideal > 0.0 else 0.0


def _swap_delta(
    scores: np.ndarray, y: np.ndarray, first: int, second: int, k: int
) -> float:
    """NDCG lost by swapping two positions in the current ranking."""
    base = _dcg(scores, y, k)
    swapped = scores.copy()
    swapped[first], swapped[second] = swapped[second], swapped[first]
    return abs(_dcg(swapped, y, k) - base)


def _split(groups: np.ndarray):
    start = 0
    for size in groups:
        yield np.arange(start, start + size)
        start += size


def _mean_ndcg(
    scores: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int
) -> float:
    return float(np.mean([_ndcg(scores[idx], y[idx], k) for idx in _split(groups)]))


# --------------------------------------------------------------------------- #
# Losses and score gradients
# --------------------------------------------------------------------------- #
def _ranknet_loss(scores: np.ndarray, y: np.ndarray) -> float:
    total = 0.0
    m = len(scores)
    for a in range(m):
        for b in range(a + 1, m):
            if y[a] == y[b]:
                continue
            hi, lo = (a, b) if y[a] > y[b] else (b, a)
            total += float(np.logaddexp(0.0, scores[lo] - scores[hi]))
    return total


def _ranknet_gradient(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(scores)
    m = len(scores)
    for a in range(m):
        for b in range(a + 1, m):
            if y[a] == y[b]:
                continue
            hi, lo = (a, b) if y[a] > y[b] else (b, a)
            p = _sigmoid(scores[lo] - scores[hi])
            grad[hi] -= p
            grad[lo] += p
    return grad


def _lambdas(scores: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """LambdaRank ascent direction: positive moves an item up the list."""
    lam = np.zeros_like(scores)
    m = len(scores)
    for a in range(m):
        for b in range(a + 1, m):
            if y[a] == y[b]:
                continue
            hi, lo = (a, b) if y[a] > y[b] else (b, a)
            delta = _swap_delta(scores, y, a, b, k)
            weight = delta * _sigmoid(scores[lo] - scores[hi])
            lam[hi] += weight
            lam[lo] -= weight
    return lam


def _listnet_loss(scores: np.ndarray, y: np.ndarray, tau: float) -> float:
    z = scores / tau
    q = _softmax(y)
    return float(np.logaddexp.reduce(z) - q @ z)


def _listnet_gradient(scores: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    p = _softmax(scores / tau)
    q = _softmax(y)
    return (p - q) / tau


def _listmle_loss_gradient(
    scores: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray]:
    order = np.argsort(-y, kind="stable")
    loss = 0.0
    grad = np.zeros_like(scores)
    for t in range(len(order) - 1):
        tail = order[t:]
        z = scores[tail]
        lse = float(np.logaddexp.reduce(z))
        loss += lse - scores[order[t]]
        p = np.exp(z - lse)
        grad[tail] += p
        grad[order[t]] -= 1.0
    return loss, grad


def _approx_ndcg_loss_gradient(
    scores: np.ndarray, y: np.ndarray, tau: float
) -> tuple[float, np.ndarray]:
    """Smooth NDCG with a sigmoid approximation to each item's rank."""
    m = len(scores)
    gains = np.power(2.0, y) - 1.0
    diff = (scores[:, None] - scores[None, :]) / tau
    sig = _sigmoid(diff)
    ranks = 0.5 + np.sum(sig, axis=0)  # 1 + sum_{i != j} sigmoid, diagonal 0.5
    logr = np.log2(1.0 + ranks)
    disc = 1.0 / logr
    ideal = np.argsort(-y, kind="stable")
    idcg = float(
        np.sum(gains[ideal] / np.log2(1.0 + np.arange(1, m + 1)))
    )
    if idcg == 0.0:
        return 0.0, np.zeros_like(scores)
    loss = -float(np.sum(gains * disc)) / idcg

    ddisc = 1.0 / ((1.0 + ranks) * np.log(2.0) * logr**2)
    c = gains * ddisc / idcg
    p = sig * (1.0 - sig) / tau
    np.fill_diagonal(p, 0.0)
    grad = -c * np.sum(p, axis=1) + p @ c
    return loss, grad


def _objective(
    variant: str,
    scores: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    k: int,
    tau: float,
) -> float:
    total = 0.0
    for idx in _split(groups):
        s, t = scores[idx], y[idx]
        if variant == "ranknet":
            total += _ranknet_loss(s, t)
        elif variant == "lambdarank":
            total -= _ndcg(s, t, k)
        elif variant == "listnet":
            total += _listnet_loss(s, t, tau)
        elif variant == "listmle":
            total += _listmle_loss_gradient(s, t)[0]
        elif variant == "approx_ndcg":
            total += _approx_ndcg_loss_gradient(s, t, tau)[0]
        else:  # pragma: no cover - guarded by the constructor
            raise ValueError(f"unknown variant {variant!r}")
    return total / len(groups)


def _score_gradient(
    variant: str,
    scores: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    k: int,
    tau: float,
) -> np.ndarray:
    grad = np.zeros_like(scores)
    for idx in _split(groups):
        s, t = scores[idx], y[idx]
        if variant == "ranknet":
            grad[idx] = _ranknet_gradient(s, t)
        elif variant == "lambdarank":
            grad[idx] = -_lambdas(s, t, k)
        elif variant == "listnet":
            grad[idx] = _listnet_gradient(s, t, tau)
        elif variant == "listmle":
            grad[idx] = _listmle_loss_gradient(s, t)[1]
        elif variant == "approx_ndcg":
            grad[idx] = _approx_ndcg_loss_gradient(s, t, tau)[1]
        else:  # pragma: no cover - guarded by the constructor
            raise ValueError(f"unknown variant {variant!r}")
    return grad / len(groups)


# --------------------------------------------------------------------------- #
# A regression stump for LambdaMART
# --------------------------------------------------------------------------- #
class _Stump:
    __slots__ = ("feature", "threshold", "left", "right")

    def __init__(self, feature: int, threshold: float, left: float, right: float):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, self.feature] <= self.threshold, self.left, self.right)


def _fit_stump(X: np.ndarray, target: np.ndarray) -> _Stump:
    """Least-squares stump over all features and midpoints."""
    n, d = X.shape
    total = float(np.sum(target))
    total2 = float(np.sum(target**2))
    best_sse = np.inf
    best = (0, float(X[0, 0]), total / n, total / n)
    for f in range(d):
        order = np.argsort(X[:, f], kind="stable")
        x = X[order, f]
        t = target[order]
        csum = np.cumsum(t)
        csum2 = np.cumsum(t**2)
        for cut in range(1, n):
            if x[cut] == x[cut - 1]:
                continue
            left_n, right_n = cut, n - cut
            left_s, right_s = csum[cut - 1], total - csum[cut - 1]
            left_ss = csum2[cut - 1] - left_s**2 / left_n
            right_ss = (total2 - csum2[cut - 1]) - right_s**2 / right_n
            sse = left_ss + right_ss
            if sse < best_sse:
                best_sse = sse
                best = (
                    f,
                    0.5 * (x[cut - 1] + x[cut]),
                    left_s / left_n,
                    right_s / right_n,
                )
    return _Stump(*best)


# --------------------------------------------------------------------------- #
# Public model
# --------------------------------------------------------------------------- #
class LearningToRank:
    """Fit a linear scorer or a LambdaMART ensemble from graded relevance.

    Parameters
    ----------
    variant : one of VARIANTS
    n_iter : gradient steps for the linear variants
    learning_rate : step size for the linear variants
    k : cut-off for NDCG and for the LambdaRank delta
    tau : temperature for `listnet` and `approx_ndcg`
    n_rounds, shrinkage : boosting rounds and learning rate for `lambdamart`

    `fit` takes X of shape (n, d), relevance y of shape (n,), and query sizes
    `groups` of shape (n_queries,) that sum to n.
    """

    def __init__(
        self,
        variant: str = "ranknet",
        n_iter: int = 300,
        learning_rate: float = 0.3,
        k: int = 10,
        tau: float = 1.0,
        n_rounds: int = 60,
        shrinkage: float = 0.1,
        seed: int = 0,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if n_iter < 1 or n_rounds < 1:
            raise ValueError("n_iter and n_rounds must be at least 1")
        if learning_rate <= 0.0 or shrinkage <= 0.0:
            raise ValueError("learning_rate and shrinkage must be positive")
        if tau <= 0.0:
            raise ValueError("tau must be positive")
        if k < 1:
            raise ValueError("k must be at least 1")
        self.variant = variant
        self.n_iter = int(n_iter)
        self.learning_rate = float(learning_rate)
        self.k = int(k)
        self.tau = float(tau)
        self.n_rounds = int(n_rounds)
        self.shrinkage = float(shrinkage)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.w_: np.ndarray | None = None
        self.trees_: list[_Stump] = []
        self.loss_: list[float] = []
        self.n_features_: int | None = None

    def _validate(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray
    ) -> None:
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X must have shape (n, d) with d >= 1")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must have shape (n,) matching X")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinity")
        if np.any(y < 0.0):
            raise ValueError("relevance labels must be non-negative")
        if groups.ndim != 1 or len(groups) == 0:
            raise ValueError("groups must be a non-empty 1-D array")
        if np.any(groups <= 0):
            raise ValueError("every query must contain at least one item")
        if int(np.sum(groups)) != len(y):
            raise ValueError("groups must sum to the number of rows in X")

    def fit(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray
    ) -> LearningToRank:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        groups = np.asarray(groups, dtype=int)
        self._validate(X, y, groups)
        self.n_features_ = X.shape[1]
        self.w_ = None
        self.loss_ = []
        self.trees_ = []
        self._rng = np.random.default_rng(self.seed)
        if self.variant == "lambdamart":
            self._fit_mart(X, y, groups)
        else:
            self._fit_linear(X, y, groups)
        return self

    def _fit_linear(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray
    ) -> None:
        # Distinct initial scores matter: LambdaRank has zero gradient when
        # every item is tied, because swapping tied items leaves NDCG alone.
        w = 0.01 * self._rng.normal(size=X.shape[1])
        for _ in range(self.n_iter):
            scores = X @ w
            grad_scores = _score_gradient(
                self.variant, scores, y, groups, self.k, self.tau
            )
            w -= self.learning_rate * (X.T @ grad_scores)
            self.loss_.append(
                _objective(self.variant, X @ w, y, groups, self.k, self.tau)
            )
        self.w_ = w

    def _fit_mart(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray
    ) -> None:
        scores = 0.01 * self._rng.normal(size=len(y))
        for _ in range(self.n_rounds):
            lam = np.zeros(len(y))
            for idx in _split(groups):
                lam[idx] = _lambdas(scores[idx], y[idx], self.k)
            tree = _fit_stump(X, lam)
            scores += self.shrinkage * tree.predict(X)
            self.trees_.append(tree)
            self.loss_.append(-_mean_ndcg(scores, y, groups, self.k))

    def _check_fitted(self, X: np.ndarray) -> np.ndarray:
        if self.n_features_ is None:
            raise RuntimeError("call fit before scores or ndcg")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must have shape (n, {self.n_features_})")
        return X

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = self._check_fitted(X)
        if self.w_ is not None:
            return X @ self.w_
        total = np.zeros(len(X))
        for tree in self.trees_:
            total += self.shrinkage * tree.predict(X)
        return total

    def ndcg(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        k: int | None = None,
    ) -> float:
        cut = self.k if k is None else int(k)
        if cut < 1:
            raise ValueError("k must be at least 1")
        scores = self.scores(X)
        y = np.asarray(y, dtype=float)
        groups = np.asarray(groups, dtype=int)
        if len(y) != len(scores) or int(np.sum(groups)) != len(y):
            raise ValueError("y and groups must describe the rows of X")
        return _mean_ndcg(scores, y, groups, cut)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _numeric_gradient(
    variant: str,
    scores: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    k: int,
    tau: float,
) -> np.ndarray:
    eps = 1e-6
    grad = np.zeros_like(scores)
    for i in range(len(scores)):
        up = scores.copy()
        down = scores.copy()
        up[i] += eps
        down[i] -= eps
        grad[i] = (
            _objective(variant, up, y, groups, k, tau)
            - _objective(variant, down, y, groups, k, tau)
        ) / (2.0 * eps)
    return grad


def _make_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_queries, items, d = 40, 8, 4
    groups = np.full(n_queries, items)
    X = rng.normal(size=(n_queries * items, d))
    true_w = np.array([1.1, -0.7, 0.5, 0.3])
    latent = X @ true_w + 0.3 * rng.normal(size=len(X))
    y = np.empty(len(X))
    grades = np.array([4, 3, 3, 2, 2, 1, 1, 0], dtype=float)
    for idx in _split(groups):
        order = np.argsort(-latent[idx], kind="stable")
        y[idx[order]] = grades
    return X, y, groups


def main() -> None:
    X, y, groups = _make_data()
    k = 5
    print("== data ==")
    print(f"  {len(groups)} queries, {len(y)} items, {X.shape[1]} features")

    baseline = _mean_ndcg(
        np.random.default_rng(1).normal(size=len(y)), y, groups, k
    )
    print(f"  random-score NDCG@{k} {baseline:.3f}")

    # Closed forms and invariants before fitting anything.
    assert np.isclose(_ndcg(np.array([2.0, 1.0]), np.array([1.0, 0.0]), 2), 1.0)
    pair = np.array([2])
    loss = _objective(
        "ranknet", np.array([1.0, 0.0]), np.array([1.0, 0.0]), pair, 2, 1.0
    )
    assert np.isclose(loss, np.logaddexp(0.0, -1.0))
    loss, _ = _listmle_loss_gradient(
        np.array([0.0, 1.0]), np.array([1.0, 0.0])
    )
    assert np.isclose(loss, np.logaddexp(0.0, 1.0))
    empty_loss, empty_grad = _approx_ndcg_loss_gradient(
        np.zeros(3), np.zeros(3), 0.7
    )
    assert empty_loss == 0.0 and not np.any(empty_grad)

    lam = _lambdas(np.array([0.0, 1.0]), np.array([1.0, 0.0]), 2)
    assert np.isclose(np.sum(lam), 0.0)
    assert lam[0] > 0.0 > lam[1]

    # Every smooth objective matches a central difference.
    tiny_groups = np.array([6])
    tiny_y = np.array([5.0, 2.0, 4.0, 1.0, 0.0, 3.0])
    tiny_s = np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.0])
    for variant in ("ranknet", "listnet", "listmle", "approx_ndcg"):
        analytic = _score_gradient(
            variant, tiny_s, tiny_y, tiny_groups, 3, 0.7
        )
        numeric = _numeric_gradient(
            variant, tiny_s, tiny_y, tiny_groups, 3, 0.7
        )
        assert np.allclose(analytic, numeric, atol=2e-4), variant

    configs = {
        "ranknet": dict(n_iter=400, learning_rate=0.3),
        "lambdarank": dict(n_iter=400, learning_rate=0.3),
        "listnet": dict(n_iter=400, learning_rate=0.3),
        "listmle": dict(n_iter=400, learning_rate=0.3),
        "approx_ndcg": dict(n_iter=400, learning_rate=0.2, tau=0.5),
        "lambdamart": dict(n_rounds=80, shrinkage=0.2),
    }

    print("== variants ==")
    fitted = {}
    for variant in VARIANTS:
        model = LearningToRank(variant=variant, k=k, **configs[variant])
        model.fit(X, y, groups)
        train = model.ndcg(X, y, groups)
        fitted[variant] = model
        extra = (
            f"{len(model.trees_)} trees"
            if variant == "lambdamart"
            else f"|w| {np.linalg.norm(model.w_):.2f}"
        )
        print(
            f"  {variant:12s} NDCG@{k} {train:.3f}  "
            f"loss {model.loss_[0]:7.3f} -> {model.loss_[-1]:7.3f}  {extra}"
        )
        assert train > baseline + 0.15, variant
        if variant != "lambdarank":
            assert model.loss_[-1] < model.loss_[0], variant

    assert len(fitted["lambdamart"].trees_) == configs["lambdamart"]["n_rounds"]
    first = LearningToRank(variant="ranknet", k=k, **configs["ranknet"])
    first.fit(X, y, groups)
    second = LearningToRank(variant="ranknet", k=k, **configs["ranknet"])
    second.fit(X, y, groups)
    assert np.array_equal(first.scores(X), second.scores(X))
    other = LearningToRank(
        variant="lambdamart", k=k, seed=1, **configs["lambdamart"]
    )
    other.fit(X, y, groups)
    assert not np.allclose(fitted["lambdamart"].scores(X), other.scores(X))

    refused = 0
    bad_calls = [
        lambda: LearningToRank(variant="pointwise"),
        lambda: LearningToRank(k=0),
        lambda: LearningToRank(tau=0.0),
        lambda: LearningToRank().fit(X, y, groups[:-1]),
        lambda: LearningToRank().fit(X, -y, groups),
        lambda: LearningToRank().fit(X[:, :0], y, groups),
        lambda: LearningToRank().fit(X, y, np.r_[0, groups[1:]]),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print(f"  baseline {baseline:.3f}")
    print("  deterministic fits: True")
    print("  seed changes lambdamart: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("ranking_losses demo passed")


if __name__ == "__main__":
    main()
