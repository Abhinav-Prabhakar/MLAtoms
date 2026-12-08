"""Implicit ALS — confidence-weighted factorisation for implicit feedback.

Chapter:   17-recommender
Companion: als.md
Tier 2 · 3 variants: implicit_als, weighted_als, bm25_weight
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("implicit_als", "weighted_als", "bm25_weight")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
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


def _unit_float(value, name: str) -> float:
    number = _positive_float(value, name)
    if number > 1.0:
        raise ValueError(f"{name} must lie in (0, 1]")
    return number


def _non_negative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _check_interactions(R) -> np.ndarray:
    """Validate a dense user-by-item matrix; zero marks no interaction."""
    try:
        array = np.asarray(R, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("R must be a rectangular array of numbers") from error
    if array.ndim != 2:
        raise ValueError("R must be two-dimensional")
    users, items = array.shape
    if users < 2 or items < 2:
        raise ValueError("R needs at least two users and two items")
    if not np.all(np.isfinite(array)):
        raise ValueError("R must be finite")
    if np.any(array < 0.0):
        raise ValueError("R must be non-negative; zero marks no interaction")
    if np.count_nonzero(array) < 2:
        raise ValueError("R must contain at least two interactions")
    return array


def _check_id(value, size: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0 or value >= size:
        raise ValueError(f"{name} is outside the fitted matrix")
    return int(value)


def _bm25_weights(R: np.ndarray, k1: float, b: float) -> np.ndarray:
    """BM25 weighting: downweight popular items and long histories."""
    users = R.shape[0]
    lengths = (R > 0.0).sum(axis=1).astype(float)
    average = lengths.mean()
    frequency = (R > 0.0).sum(axis=0).astype(float)
    idf = np.log(1.0 + users / (1.0 + frequency))
    denominator = (k1 * (1.0 - b + b * lengths[:, None] / average)
                   + R)
    values = idf[None, :] * (k1 + 1.0) * R / denominator
    return np.where(R > 0.0, values, 0.0)


class ImplicitALS:
    """Confidence-weighted ALS for implicit feedback.

    Parameters
    ----------
    variant : {"implicit_als", "weighted_als", "bm25_weight"}
        `implicit_als` uses the Hu-Koren-Volinsky confidence
        ``1 + alpha * R``. `weighted_als` takes a separate weight matrix in
        `fit` and uses ``1 + alpha * weights``. `bm25_weight` applies BM25
        weighting to `R` before the same confidence transform.
    factors : int, default 8
        Latent dimension.
    epochs : int, default 15
        Number of ALS sweeps.
    regularization : float, default 0.1
        Ridge penalty added to every normal equation.
    alpha : float, default 10.0
        Confidence scale. Larger values make observed interactions matter
        more relative to the implicit zeros.
    k1 : float, default 1.2
        BM25 term-frequency saturation.
    b : float, default 0.75
        BM25 length normalisation, in (0, 1].
    seed : int, default 0
        Seed for the factor initialisation.
    """

    def __init__(self, variant: str = "implicit_als", *, factors: int = 8,
                 epochs: int = 15, regularization: float = 0.1,
                 alpha: float = 10.0, k1: float = 1.2, b: float = 0.75,
                 seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        self.epochs = _positive_int(epochs, "epochs")
        self.regularization = _positive_float(
            regularization, "regularization")
        self.alpha = _positive_float(alpha, "alpha")
        self.k1 = _positive_float(k1, "k1")
        self.b = _unit_float(b, "b")
        self.seed = _non_negative_int(seed, "seed")
        self.fitted_ = False
        self.n_users_: int | None = None
        self.n_items_: int | None = None
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None
        self.preference_: np.ndarray | None = None
        self.confidence_: np.ndarray | None = None
        self.observed_: np.ndarray | None = None
        self.loss_: list[float] = []

    def fit(self, R, weights=None) -> ImplicitALS:
        """Fit the factor model.

        Parameters
        ----------
        R : (n_users, n_items) array
            Non-negative interaction strengths; zero marks no interaction.
        weights : (n_users, n_items) array, optional
            Required by `weighted_als` and refused by the other variants.
            Entries must be zero where `R` is zero; non-negative elsewhere.
        """
        array = _check_interactions(R)
        self.n_users_, self.n_items_ = array.shape
        observed = array > 0.0
        self.observed_ = observed
        self.preference_ = observed.astype(float)

        if self.variant == "weighted_als":
            if weights is None:
                raise ValueError("weighted_als requires a weight matrix")
            self.weights_ = self._check_weights(weights, observed)
        elif weights is not None:
            raise ValueError("weights are only accepted by weighted_als")
        elif self.variant == "bm25_weight":
            self.weights_ = _bm25_weights(array, self.k1, self.b)
        else:
            self.weights_ = array.copy()

        self.confidence_ = 1.0 + self.alpha * self.weights_
        rng = np.random.default_rng(self.seed)
        self.user_factors_ = rng.normal(
            0.0, 0.01, (self.n_users_, self.factors))
        self.item_factors_ = rng.normal(
            0.0, 0.01, (self.n_items_, self.factors))
        self.loss_ = []
        identity = self.regularization * np.eye(self.factors)

        for _ in range(self.epochs):
            for user in range(self.n_users_):
                confidence = self.confidence_[user]
                weighted_items = self.item_factors_ * confidence[:, None]
                left = self.item_factors_.T @ weighted_items + identity
                right = self.item_factors_.T @ (
                    confidence * self.preference_[user])
                self.user_factors_[user] = np.linalg.solve(left, right)

            for item in range(self.n_items_):
                confidence = self.confidence_[:, item]
                weighted_users = self.user_factors_ * confidence[:, None]
                left = self.user_factors_.T @ weighted_users + identity
                right = self.user_factors_.T @ (
                    confidence * self.preference_[:, item])
                self.item_factors_[item] = np.linalg.solve(left, right)

            self.loss_.append(self._objective())

        self.fitted_ = True
        return self

    def _check_weights(self, weights, observed: np.ndarray) -> np.ndarray:
        try:
            array = np.asarray(weights, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("weights must be an array of numbers") from error
        if array.shape != observed.shape:
            raise ValueError("weights must match R in shape")
        if not np.all(np.isfinite(array)):
            raise ValueError("weights must be finite")
        if np.any(array < 0.0):
            raise ValueError("weights must be non-negative")
        if np.any(array[~observed] > 0.0):
            raise ValueError("weights must be zero where R is zero")
        return array

    def _objective(self) -> float:
        residual = self.preference_ - self.user_factors_ @ (
            self.item_factors_.T)
        error = float(np.sum(self.confidence_ * residual ** 2))
        penalty = float(self.regularization * (
            np.sum(self.user_factors_ ** 2)
            + np.sum(self.item_factors_ ** 2)))
        return error + penalty

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise ValueError("fit must be called before scoring")

    def scores(self, user) -> np.ndarray:
        """Return an `(n_items,)` preference score for one user."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        return self.user_factors_[user] @ self.item_factors_.T

    def recommend(self, user, k: int = 10,
                  exclude_seen: bool = True) -> np.ndarray:
        """Return up to `k` items, best score first; ties by item id."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        k = _positive_int(k, "k")
        scores = self.scores(user).copy()
        if exclude_seen:
            scores[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]


def _demo_data() -> np.ndarray:
    """Two taste groups with one held-out item in each."""
    return np.array([
        [5.0, 4.0, 1.0, 0.0, 0.0, 0.0],
        [4.0, 5.0, 1.0, 0.0, 0.0, 0.0],
        [5.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        [4.0, 5.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0, 4.0, 1.0],
        [0.0, 0.0, 0.0, 4.0, 5.0, 1.0],
        [0.0, 0.0, 0.0, 5.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 4.0, 5.0, 1.0],
    ])


def _refusals() -> int:
    data = _demo_data()
    model = ImplicitALS(factors=2, epochs=2).fit(data)
    calls = [
        lambda: ImplicitALS("nope"),
        lambda: ImplicitALS("implicit_als", factors=0),
        lambda: ImplicitALS("implicit_als", epochs=0),
        lambda: ImplicitALS("implicit_als", alpha=0.0),
        lambda: ImplicitALS("implicit_als", alpha="x"),
        lambda: ImplicitALS("implicit_als", regularization=0.0),
        lambda: ImplicitALS("implicit_als", k1=0.0),
        lambda: ImplicitALS("implicit_als", b=-0.1),
        lambda: ImplicitALS("implicit_als", b=1.1),
        lambda: ImplicitALS("implicit_als", seed=-1),
        lambda: ImplicitALS().fit(np.zeros(3)),
        lambda: ImplicitALS().fit(np.zeros((0, 3))),
        lambda: ImplicitALS().fit(np.zeros((2, 1))),
        lambda: ImplicitALS().fit(np.zeros((2, 2))),
        lambda: ImplicitALS().fit(np.array([[1.0, np.nan],
                                            [1.0, 1.0]])),
        lambda: ImplicitALS().fit(np.array([[1.0, -1.0],
                                            [1.0, 1.0]])),
        lambda: ImplicitALS("weighted_als").fit(data),
        lambda: ImplicitALS("implicit_als").fit(data, weights=data),
        lambda: ImplicitALS("weighted_als").fit(data, weights=np.ones((2, 2))),
        lambda: ImplicitALS("weighted_als").fit(data, weights=-data),
        lambda: ImplicitALS("weighted_als").fit(
            data, weights=np.where(data > 0, 0.0, 1.0)),
        lambda: ImplicitALS().recommend(0),
        lambda: ImplicitALS().scores(0),
        lambda: model.recommend(0, k=0),
        lambda: model.recommend(8),
    ]
    refused = 0
    for call in calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def main() -> None:
    data = _demo_data()
    interactions = int(np.count_nonzero(data))
    print("== data ==")
    print(f"  {data.shape[0]} users, {data.shape[1]} items, "
          f"{interactions} interactions")
    print(f"  density {interactions / data.size:.3f}")

    settings = dict(factors=2, epochs=25, regularization=0.1, alpha=10.0,
                    seed=0)
    models = {
        "implicit_als": ImplicitALS("implicit_als", **settings).fit(data),
        "weighted_als": ImplicitALS("weighted_als", **settings).fit(
            data, weights=data),
        "bm25_weight": ImplicitALS("bm25_weight", **settings).fit(data),
    }

    for name, model in models.items():
        print(f"== {name} ==")
        print(f"  loss {model.loss_[0]:.3f} -> {model.loss_[-1]:.3f}")
        print(f"  user 2 top-2 {model.recommend(2, k=2)}")
        print(f"  user 6 top-2 {model.recommend(6, k=2)}")
        assert model.recommend(2, k=1).tolist() == [2]
        assert model.recommend(6, k=1).tolist() == [5]
        assert model.loss_[-1] < model.loss_[0]

    assert np.allclose(models["weighted_als"].scores(2),
                       models["implicit_als"].scores(2))

    bm25 = _bm25_weights(data, 1.2, 0.75)
    assert bm25[data == 0].sum() == 0.0
    assert np.all(bm25[data > 0] > 0.0)
    assert bm25[0, 0] > bm25[0, 2]
    probe = np.array([[1.0, 1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0, 0.0],
                      [0.0, 1.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0, 1.0]])
    probe_weights = _bm25_weights(probe, 1.2, 0.75)
    assert probe_weights[0, 0] > probe_weights[0, 1]

    weighted = ImplicitALS("weighted_als", **settings).fit(
        data, weights=data ** 2)
    assert weighted.recommend(2, k=1).tolist() == [2]

    plain = ImplicitALS(**settings).fit(data)
    assert np.allclose(models["implicit_als"].scores(0),
                       plain.scores(0))
    assert 0 not in models["implicit_als"].recommend(0, k=5)

    first = ImplicitALS(**settings).fit(data)
    second = ImplicitALS(**settings).fit(data)
    assert np.array_equal(first.scores(0), second.scores(0))
    other = ImplicitALS(
        factors=2, epochs=25, regularization=0.1, alpha=10.0, seed=1).fit(
            data)
    assert not np.allclose(first.scores(0), other.scores(0))

    same = np.allclose(models["weighted_als"].scores(2),
                       models["implicit_als"].scores(2))
    print("== checks ==")
    print(f"  weighted equals implicit: {same}")
    print(f"  bm25 item0 {bm25[0, 0]:.3f}, item2 {bm25[0, 2]:.3f}")
    print(f"  deterministic: {np.array_equal(first.scores(0), second.scores(0))}")
    print(f"  seed changes factors: "
          f"{not np.allclose(first.scores(0), other.scores(0))}")

    refused = _refusals()
    print("== refusals ==")
    print(f"  {refused} of 25 malformed calls refused")
    assert refused == 25

    print()
    print("implicit ALS demo passed")


if __name__ == "__main__":
    main()
