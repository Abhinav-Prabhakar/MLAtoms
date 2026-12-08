"""BPR — Bayesian personalised ranking from pairwise preferences.

Chapter:   17-recommender
Companion: bpr.md
Tier 2 · 3 variants: bpr, negative_sampling, wbpr
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("bpr", "negative_sampling", "wbpr")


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


def _non_negative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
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


class BPR:
    """Pairwise ranking model trained with the BPR loss.

    Parameters
    ----------
    variant : {"bpr", "negative_sampling", "wbpr"}
        `bpr` samples negatives uniformly. `negative_sampling` samples them
        proportionally to popularity raised to `exponent`. `wbpr` samples
        uniformly but weights each negative by ``1 + beta * popularity``.
    factors : int, default 8
        Latent dimension.
    epochs : int, default 50
        Number of passes over the sampled triples.
    learning_rate : float, default 0.05
        SGD step size.
    regularization : float, default 0.01
        L2 penalty on the factors.
    negatives : int, default 1
        Negative items sampled per positive interaction per epoch.
    exponent : float, default 0.75
        Popularity exponent for `negative_sampling`, in (0, 1].
    beta : float, default 0.5
        Popularity coefficient for `wbpr`; zero reduces it to `bpr`.
    seed : int, default 0
        Seed for factor initialisation and sampling.
    """

    def __init__(self, variant: str = "bpr", *, factors: int = 8,
                 epochs: int = 50, learning_rate: float = 0.05,
                 regularization: float = 0.01, negatives: int = 1,
                 exponent: float = 0.75, beta: float = 0.5,
                 seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        self.epochs = _positive_int(epochs, "epochs")
        self.learning_rate = _positive_float(
            learning_rate, "learning_rate")
        self.regularization = _positive_float(
            regularization, "regularization")
        self.negatives = _positive_int(negatives, "negatives")
        self.exponent = _unit_float(exponent, "exponent")
        self.beta = _non_negative_float(beta, "beta")
        self.seed = _non_negative_int(seed, "seed")
        self.fitted_ = False
        self.n_users_: int | None = None
        self.n_items_: int | None = None
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None
        self.observed_: np.ndarray | None = None
        self.negative_weights_: np.ndarray | None = None
        self.sampling_weights_: np.ndarray | None = None
        self.loss_: list[float] = []

    def fit(self, R) -> BPR:
        """Fit the model on positive interactions.

        Parameters
        ----------
        R : (n_users, n_items) array
            Non-negative interactions; zero marks an unobserved pair. Every
            training user must have at least one positive and one unobserved
            item so a negative can be sampled.
        """
        array = _check_interactions(R)
        self.n_users_, self.n_items_ = array.shape
        self.observed_ = array > 0.0
        counts = self.observed_.sum(axis=0).astype(float)
        self.negative_weights_ = 1.0 + self.beta * counts
        self.sampling_weights_ = counts ** self.exponent
        self.loss_ = []

        rng = np.random.default_rng(self.seed)
        self.user_factors_ = rng.normal(
            0.0, 0.1, (self.n_users_, self.factors))
        self.item_factors_ = rng.normal(
            0.0, 0.1, (self.n_items_, self.factors))

        usable = ((self.observed_.sum(axis=1) > 0)
                  & ((~self.observed_).sum(axis=1) > 0))
        if not np.any(usable):
            raise ValueError("R needs a user with a positive and a negative")
        for _ in range(self.epochs):
            triples = self._sample_triples(rng)
            order = rng.permutation(len(triples))
            for index in order:
                user, positive, negative = triples[index]
                self._update(int(user), int(positive), int(negative))
            self.loss_.append(self._objective())

        self.fitted_ = True
        return self

    def _sample_triples(self, rng: np.random.Generator) -> np.ndarray:
        triples = []
        for user in range(self.n_users_):
            positives = np.flatnonzero(self.observed_[user])
            pool = np.flatnonzero(~self.observed_[user])
            if len(positives) == 0 or len(pool) == 0:
                continue
            if self.variant == "negative_sampling":
                weights = self.sampling_weights_[pool]
                probability = weights / weights.sum()
            else:
                probability = None
            for positive in positives:
                chosen = rng.choice(
                    pool, size=self.negatives, p=probability)
                for negative in np.atleast_1d(chosen):
                    triples.append((user, int(positive), int(negative)))
        return np.asarray(triples, dtype=int)

    def _pair_weight(self, negative: int) -> float:
        if self.variant != "wbpr":
            return 1.0
        return float(self.negative_weights_[negative])

    def _update(self, user: int, positive: int, negative: int) -> None:
        user_vector = self.user_factors_[user].copy()
        positive_vector = self.item_factors_[positive].copy()
        negative_vector = self.item_factors_[negative].copy()
        margin = float(user_vector @ (positive_vector - negative_vector))
        weight = self._pair_weight(negative)
        gradient = weight * float(np.exp(-np.logaddexp(0.0, margin)))
        rate = self.learning_rate
        penalty = self.regularization
        self.user_factors_[user] += rate * (
            gradient * (positive_vector - negative_vector)
            - penalty * user_vector)
        self.item_factors_[positive] += rate * (
            gradient * user_vector - penalty * positive_vector)
        self.item_factors_[negative] += rate * (
            -gradient * user_vector - penalty * negative_vector)

    def _objective(self) -> float:
        scores = self.user_factors_ @ self.item_factors_.T
        total = 0.0
        for user in range(self.n_users_):
            positives = np.flatnonzero(self.observed_[user])
            negatives = np.flatnonzero(~self.observed_[user])
            if len(positives) == 0 or len(negatives) == 0:
                continue
            margin = (scores[user, positives][:, None]
                      - scores[user, negatives][None, :])
            weights = np.array([
                self._pair_weight(int(item)) for item in negatives])
            total += float(np.sum(
                weights[None, :] * np.logaddexp(0.0, -margin)))
        penalty = self.regularization * (
            np.sum(self.user_factors_ ** 2)
            + np.sum(self.item_factors_ ** 2))
        return total + float(penalty)

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise ValueError("fit must be called before scoring")

    def scores(self, user) -> np.ndarray:
        """Return an `(n_items,)` ranking score for one user."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        return self.user_factors_[user] @ self.item_factors_.T

    def predict(self, user, item) -> float:
        """Return the ranking score for one user-item pair."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        item = _check_id(item, self.n_items_, "item")
        return float(self.user_factors_[user] @ self.item_factors_[item])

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
    """Two taste groups with one held-out item per group."""
    return np.array([
        [5.0, 4.0, 5.0, 0.0, 0.0, 0.0],
        [4.0, 5.0, 5.0, 0.0, 0.0, 0.0],
        [5.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        [4.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0, 4.0, 5.0],
        [0.0, 0.0, 0.0, 4.0, 5.0, 5.0],
        [0.0, 0.0, 0.0, 5.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 4.0, 5.0, 0.0],
    ])


def _refusals() -> int:
    data = _demo_data()
    model = BPR(factors=2, epochs=2).fit(data)
    no_negative = np.array([[1.0, 1.0], [1.0, 1.0]])
    calls = [
        lambda: BPR("nope"),
        lambda: BPR("bpr", factors=0),
        lambda: BPR("bpr", factors=2.5),
        lambda: BPR("bpr", epochs=0),
        lambda: BPR("bpr", learning_rate=0.0),
        lambda: BPR("bpr", learning_rate="x"),
        lambda: BPR("bpr", regularization=0.0),
        lambda: BPR("bpr", negatives=0),
        lambda: BPR("bpr", exponent=0.0),
        lambda: BPR("bpr", exponent=1.5),
        lambda: BPR("bpr", beta=-0.1),
        lambda: BPR("bpr", seed=-1),
        lambda: BPR().fit(np.zeros(3)),
        lambda: BPR().fit(np.zeros((0, 3))),
        lambda: BPR().fit(np.zeros((2, 1))),
        lambda: BPR().fit(np.zeros((2, 2))),
        lambda: BPR().fit(np.array([[1.0, np.nan], [1.0, 1.0]])),
        lambda: BPR().fit(np.array([[1.0, -1.0], [1.0, 1.0]])),
        lambda: BPR().fit(np.zeros((2, 2, 2))),
        lambda: BPR().fit(no_negative),
        lambda: BPR().predict(0, 0),
        lambda: model.predict(-1, 0),
        lambda: model.predict(0, 6),
        lambda: model.predict(0.5, 0),
        lambda: model.scores(8),
        lambda: model.recommend(0, k=0),
        lambda: model.recommend(0, k=1.5),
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

    settings = dict(factors=4, epochs=300, learning_rate=0.05,
                    regularization=0.01, seed=0)
    models = {
        "bpr": BPR("bpr", **settings).fit(data),
        "negative_sampling": BPR("negative_sampling", **settings).fit(data),
        "wbpr": BPR("wbpr", **settings).fit(data),
    }

    for name, model in models.items():
        print(f"== {name} ==")
        print(f"  loss {model.loss_[0]:.3f} -> {model.loss_[-1]:.3f}")
        print(f"  user 2 top-3 {model.recommend(2, k=3)}")
        print(f"  user 6 top-3 {model.recommend(6, k=3)}")
        assert model.recommend(2, k=1).tolist() == [2]
        assert model.recommend(6, k=1).tolist() == [5]
        assert model.loss_[-1] < model.loss_[0]

    for model in models.values():
        scores = model.scores(2)
        assert scores[2] > scores[3]
        assert scores[2] > scores[4]
        assert scores[2] > scores[5]
        assert model.predict(2, 2) == scores[2]

    weights = models["wbpr"].negative_weights_
    assert weights.shape == (6,)
    assert weights[0] > weights[2]
    assert weights[3] > weights[2]
    sampled = models["negative_sampling"].sampling_weights_
    assert sampled[0] > sampled[2]
    assert sampled[3] > sampled[5]

    plain = BPR("wbpr", factors=4, epochs=300, learning_rate=0.05,
                regularization=0.01, beta=0.0, seed=0).fit(data)
    assert np.allclose(plain.scores(0), models["bpr"].scores(0))

    first = BPR("bpr", **settings).fit(data)
    second = BPR("bpr", **settings).fit(data)
    assert np.array_equal(first.scores(0), second.scores(0))
    other = BPR("bpr", factors=4, epochs=300, learning_rate=0.05,
                regularization=0.01, seed=1).fit(data)
    assert not np.allclose(first.scores(0), other.scores(0))

    many = BPR("bpr", factors=4, epochs=300, learning_rate=0.05,
               regularization=0.01, negatives=3, seed=0).fit(data)
    assert many.recommend(2, k=1).tolist() == [2]
    assert 0 not in models["bpr"].recommend(0, k=5)

    print("== checks ==")
    print(f"  wbpr weight item0 {weights[0]:.2f}, item2 {weights[2]:.2f}")
    print(f"  sampling weight item0 {sampled[0]:.2f}, "
          f"item2 {sampled[2]:.2f}")
    print(f"  wbpr beta=0 equals bpr: "
          f"{np.allclose(plain.scores(0), models['bpr'].scores(0))}")
    print(f"  deterministic: {np.array_equal(first.scores(0), second.scores(0))}")
    print(f"  seed changes factors: "
          f"{not np.allclose(first.scores(0), other.scores(0))}")

    refused = _refusals()
    print("== refusals ==")
    print(f"  {refused} of 27 malformed calls refused")
    assert refused == 27

    print()
    print("bpr demo passed")


if __name__ == "__main__":
    main()
