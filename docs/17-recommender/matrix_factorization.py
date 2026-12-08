"""Matrix factorisation — biased factors trained by SGD, ALS or spectra.

Chapter:   17-recommender
Companion: matrix_factorization.md
Tier 1 · 5 variants: biased_mf, sgd, als, svd, regularized
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("biased_mf", "sgd", "als", "svd", "regularized")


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


def _non_negative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _check_ratings(R) -> np.ndarray:
    """Validate a dense rating matrix; zero marks a missing entry."""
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
        raise ValueError("R must be non-negative; zero marks a missing entry")
    if np.count_nonzero(array) < 2:
        raise ValueError("R must contain at least two ratings")
    return array


def _check_id(value, size: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0 or value >= size:
        raise ValueError(f"{name} is outside the fitted matrix")
    return int(value)


class MatrixFactorization:
    """Biased matrix factorisation with five training procedures.

    Parameters
    ----------
    variant : {"biased_mf", "sgd", "als", "svd", "regularized"}
        `sgd` learns plain factors ``p_u . q_i``; `biased_mf` adds a global
        mean and user/item biases; `als` fits the same biased model by
        alternating ridge regressions; `svd` truncates the SVD of a
        user-mean-filled matrix; `regularized` runs soft-impute, the
        nuclear-norm completion that thresholds singular values.
    factors : int, default 8
        Latent dimension. For `svd` and `regularized` it also caps the rank.
    epochs : int, default 200
        SGD passes or ALS sweeps or soft-impute iterations. Ignored by `svd`.
    learning_rate : float, default 0.01
        SGD step size; ignored by the other variants.
    regularization : float, default 0.05
        L2 penalty for SGD and ALS, and the singular-value threshold for
        `regularized`. `svd` ignores it. Must be positive.
    seed : int, default 0
        Seed for factor initialisation and the SGD order.
    """

    def __init__(self, variant: str = "biased_mf", *, factors: int = 8,
                 epochs: int = 200, learning_rate: float = 0.01,
                 regularization: float = 0.05, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        self.epochs = _positive_int(epochs, "epochs")
        self.learning_rate = _positive_float(
            learning_rate, "learning_rate")
        self.regularization = _positive_float(
            regularization, "regularization")
        self.seed = _non_negative_int(seed, "seed")
        self.fitted_ = False
        self.n_users_: int | None = None
        self.n_items_: int | None = None
        self.global_mean_ = 0.0
        self.user_bias_: np.ndarray | None = None
        self.item_bias_: np.ndarray | None = None
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None
        self.reconstruction_: np.ndarray | None = None
        self.observed_: np.ndarray | None = None
        self.loss_: list[float] = []

    def fit(self, R) -> MatrixFactorization:
        """Fit the model to a sparse rating matrix.

        Parameters
        ----------
        R : (n_users, n_items) array
            Dense ratings with zero marking a missing entry. At least two
            users, two items and two rated entries are required.
        """
        array = _check_ratings(R)
        self.n_users_, self.n_items_ = array.shape
        observed = array > 0.0
        self.observed_ = observed.copy()
        self.global_mean_ = float(array[observed].mean())
        self.loss_ = []

        if self.variant in ("sgd", "biased_mf"):
            self._fit_sgd(array, observed,
                          biased=self.variant == "biased_mf")
        elif self.variant == "als":
            self._fit_als(array, observed)
        elif self.variant == "svd":
            self._fit_svd(array, observed)
        else:
            self._fit_soft_impute(array, observed)

        self.fitted_ = True
        return self

    def _initialise(self) -> np.random.Generator:
        rng = np.random.default_rng(self.seed)
        scale = 0.1
        self.user_factors_ = rng.normal(
            0.0, scale, (self.n_users_, self.factors))
        self.item_factors_ = rng.normal(
            0.0, scale, (self.n_items_, self.factors))
        self.user_bias_ = np.zeros(self.n_users_)
        self.item_bias_ = np.zeros(self.n_items_)
        return rng

    def _score(self, user: int, item: int) -> float:
        dot = float(self.user_factors_[user] @ self.item_factors_[item])
        if self.variant == "sgd":
            return dot
        return (self.global_mean_ + self.user_bias_[user]
                + self.item_bias_[item] + dot)

    def _matrix(self) -> np.ndarray:
        if self.variant == "sgd":
            return self.user_factors_ @ self.item_factors_.T
        if self.variant in ("biased_mf", "als"):
            return (self.global_mean_ + self.user_bias_[:, None]
                    + self.item_bias_[None, :]
                    + self.user_factors_ @ self.item_factors_.T)
        if self.variant == "svd":
            return self.reconstruction_.copy()
        return self.global_mean_ + self.reconstruction_

    def _record_loss(self, R: np.ndarray, observed: np.ndarray) -> None:
        errors = R[observed] - self._matrix()[observed]
        self.loss_.append(float(np.sqrt(np.mean(errors ** 2))))

    def _fit_sgd(self, R: np.ndarray, observed: np.ndarray,
                 biased: bool) -> None:
        rng = self._initialise()
        rows, columns = np.nonzero(observed)
        values = R[rows, columns]
        rate = self.learning_rate
        penalty = self.regularization
        for _ in range(self.epochs):
            for index in rng.permutation(len(values)):
                user = rows[index]
                item = columns[index]
                error = values[index] - self._score(user, item)
                if biased:
                    self.user_bias_[user] += rate * (
                        error - penalty * self.user_bias_[user])
                    self.item_bias_[item] += rate * (
                        error - penalty * self.item_bias_[item])
                user_vector = self.user_factors_[user].copy()
                item_vector = self.item_factors_[item].copy()
                self.user_factors_[user] += rate * (
                    error * item_vector - penalty * user_vector)
                self.item_factors_[item] += rate * (
                    error * user_vector - penalty * item_vector)
            self._record_loss(R, observed)

    def _fit_als(self, R: np.ndarray, observed: np.ndarray) -> None:
        self._initialise()
        size = self.factors + 1
        ridge = self.regularization * np.eye(size)
        for _ in range(self.epochs):
            item_augmented = np.concatenate(
                [self.item_factors_, np.ones((self.n_items_, 1))], axis=1)
            for user in range(self.n_users_):
                columns = np.flatnonzero(observed[user])
                if len(columns) == 0:
                    continue
                design = item_augmented[columns]
                target = (R[user, columns] - self.global_mean_
                          - self.item_bias_[columns])
                solution = np.linalg.solve(
                    design.T @ design + ridge, design.T @ target)
                self.user_factors_[user] = solution[:self.factors]
                self.user_bias_[user] = solution[self.factors]

            user_augmented = np.concatenate(
                [self.user_factors_, np.ones((self.n_users_, 1))], axis=1)
            for item in range(self.n_items_):
                rows = np.flatnonzero(observed[:, item])
                if len(rows) == 0:
                    continue
                design = user_augmented[rows]
                target = (R[rows, item] - self.global_mean_
                          - self.user_bias_[rows])
                solution = np.linalg.solve(
                    design.T @ design + ridge, design.T @ target)
                self.item_factors_[item] = solution[:self.factors]
                self.item_bias_[item] = solution[self.factors]
            self._record_loss(R, observed)

    def _fit_svd(self, R: np.ndarray, observed: np.ndarray) -> None:
        filled = R.copy()
        counts = observed.sum(axis=1)
        means = np.divide(
            R.sum(axis=1), counts, out=np.full(self.n_users_,
                                               self.global_mean_),
            where=counts > 0)
        for user in range(self.n_users_):
            missing = ~observed[user]
            filled[user, missing] = means[user]
        left, singular, right = np.linalg.svd(filled, full_matrices=False)
        rank = min(self.factors, len(singular))
        self.reconstruction_ = (
            (left[:, :rank] * singular[:rank]) @ right[:rank])
        self._record_loss(R, observed)

    def _fit_soft_impute(self, R: np.ndarray,
                         observed: np.ndarray) -> None:
        centred = np.where(observed, R - self.global_mean_, 0.0)
        estimate = np.zeros_like(centred)
        for _ in range(self.epochs):
            filled = np.where(observed, centred, estimate)
            left, singular, right = np.linalg.svd(
                filled, full_matrices=False)
            kept = np.maximum(singular - self.regularization, 0.0)
            rank = min(self.factors, len(kept))
            estimate = (left[:, :rank] * kept[:rank]) @ right[:rank]
            self.reconstruction_ = estimate
            self._record_loss(R, observed)

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise ValueError("fit must be called before prediction")

    def predict(self, user, item) -> float:
        """Return the predicted rating for one user-item pair."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        item = _check_id(item, self.n_items_, "item")
        return float(self._matrix()[user, item])

    def predict_all(self, user) -> np.ndarray:
        """Return an `(n_items,)` prediction vector for one user."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        return self._matrix()[user].copy()

    def recommend(self, user, k: int = 10,
                  exclude_seen: bool = True) -> np.ndarray:
        """Return up to `k` items, best predicted rating first.

        Ties are broken by ascending item id. With `exclude_seen` true, items
        the user rated in the training matrix are removed.
        """
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        k = _positive_int(k, "k")
        scores = self._matrix()[user].copy()
        if exclude_seen:
            scores[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]

    def rmse(self, R) -> float:
        """Return the root-mean-square error on the rated entries of `R`."""
        self._require_fitted()
        array = _check_ratings(R)
        if array.shape != (self.n_users_, self.n_items_):
            raise ValueError("R must match the fitted matrix shape")
        observed = array > 0.0
        errors = array[observed] - self._matrix()[observed]
        return float(np.sqrt(np.mean(errors ** 2)))


def _demo_data():
    """A rank-two generator, a fixed observation pattern, a temporal split."""
    rng = np.random.default_rng(7)
    users, items, rank = 8, 10, 2
    user_bias = rng.normal(0.0, 0.35, users)
    item_bias = rng.normal(0.0, 0.35, items)
    user_factors = rng.normal(0.0, 0.6, (users, rank))
    item_factors = rng.normal(0.0, 0.6, (items, rank))
    truth = (3.5 + user_bias[:, None] + item_bias[None, :]
             + user_factors @ item_factors.T)
    truth += rng.normal(0.0, 0.15, (users, items))
    truth = np.clip(truth, 1.0, 5.0)

    observed = np.zeros((users, items), dtype=bool)
    for user in range(users):
        for offset in range(7):
            observed[user, (3 * user + offset) % items] = True

    train = observed.copy()
    held = np.flatnonzero(observed)[::5]
    train.flat[held] = False
    test = observed & ~train
    train_matrix = np.where(train, truth, 0.0)
    test_matrix = np.where(test, truth, 0.0)
    return train_matrix, test_matrix, truth, user_bias, item_bias


def _refusals() -> int:
    train, _, _, _, _ = _demo_data()
    model = MatrixFactorization("biased_mf", factors=2, epochs=2).fit(train)
    calls = [
        lambda: MatrixFactorization("nope"),
        lambda: MatrixFactorization("sgd", factors=0),
        lambda: MatrixFactorization("sgd", factors=2.5),
        lambda: MatrixFactorization("sgd", epochs=0),
        lambda: MatrixFactorization("sgd", learning_rate=0.0),
        lambda: MatrixFactorization("sgd", learning_rate="x"),
        lambda: MatrixFactorization("sgd", regularization=0.0),
        lambda: MatrixFactorization("sgd", seed=-1),
        lambda: MatrixFactorization().fit(np.zeros(3)),
        lambda: MatrixFactorization().fit(np.zeros((0, 3))),
        lambda: MatrixFactorization().fit(np.zeros((2, 1))),
        lambda: MatrixFactorization().fit(np.zeros((2, 2))),
        lambda: MatrixFactorization().fit(np.array([[1.0, np.nan],
                                                    [1.0, 1.0]])),
        lambda: MatrixFactorization().fit(np.array([[1.0, -1.0],
                                                    [1.0, 1.0]])),
        lambda: MatrixFactorization().fit(np.zeros((2, 2, 2))),
        lambda: model.predict(-1, 0),
        lambda: model.predict(0, 10),
        lambda: model.predict(0.5, 0),
        lambda: model.predict_all(8),
        lambda: model.recommend(0, k=0),
        lambda: model.recommend(0, k=1.5),
        lambda: model.rmse(np.zeros((2, 2))),
        lambda: MatrixFactorization().predict(0, 0),
        lambda: MatrixFactorization().rmse(train),
    ]
    refused = 0
    for call in calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def main() -> None:
    train, test, truth, true_user_bias, true_item_bias = _demo_data()
    baseline = float(np.sqrt(np.mean(
        (test[test > 0] - train[train > 0].mean()) ** 2)))
    print("== data ==")
    print(f"  {train.shape[0]} users, {train.shape[1]} items, "
          f"{np.count_nonzero(train)} train, {np.count_nonzero(test)} test")
    print(f"  global-mean baseline RMSE {baseline:.3f}")

    settings = dict(factors=4, epochs=400, learning_rate=0.03,
                    regularization=0.05, seed=0)
    models = {
        "sgd": MatrixFactorization("sgd", **settings).fit(train),
        "biased_mf": MatrixFactorization("biased_mf", **settings).fit(train),
        "als": MatrixFactorization(
            "als", factors=4, epochs=25, learning_rate=0.03,
            regularization=0.1, seed=0).fit(train),
        "svd": MatrixFactorization(
            "svd", factors=3, epochs=1, learning_rate=0.03,
            regularization=0.05, seed=0).fit(train),
        "regularized": MatrixFactorization(
            "regularized", factors=4, epochs=100, learning_rate=0.03,
            regularization=0.5, seed=0).fit(train),
    }

    print("== test RMSE ==")
    scores = {}
    for name, model in models.items():
        value = model.rmse(test)
        scores[name] = value
        print(f"  {name:<12} {value:.3f}")
        assert value < baseline
        if name != "svd":
            assert model.loss_[-1] < model.loss_[0]

    assert scores["biased_mf"] < scores["sgd"]
    assert scores["als"] < baseline
    assert scores["regularized"] < scores["svd"]

    rank_svd = np.linalg.matrix_rank(models["svd"].reconstruction_)
    rank_reg = np.linalg.matrix_rank(models["regularized"].reconstruction_)
    assert rank_svd <= models["svd"].factors
    assert rank_reg <= models["regularized"].factors

    correlation = np.corrcoef(
        models["biased_mf"].user_bias_, true_user_bias)[0, 1]
    assert correlation > 0.5
    assert models["biased_mf"].predict_all(0).shape == (train.shape[1],)
    assert models["biased_mf"].recommend(0, k=3).size == 3

    first = MatrixFactorization("biased_mf", **settings).fit(train)
    second = MatrixFactorization("biased_mf", **settings).fit(train)
    assert np.array_equal(first.predict_all(0), second.predict_all(0))
    other = MatrixFactorization("biased_mf", seed=1, **{
        key: value for key, value in settings.items() if key != "seed"}).fit(
            train)
    assert not np.allclose(first.predict_all(0), other.predict_all(0))

    held_user, held_item = np.argwhere(test)[0]
    prediction = models["biased_mf"].predict(held_user, held_item)
    gap = abs(prediction - truth[held_user, held_item])
    assert gap < 1.0

    print("== checks ==")
    print(f"  bias correlation {correlation:.3f}")
    print(f"  SVD rank {rank_svd}, soft-impute rank {rank_reg}")
    print(f"  held-out prediction {prediction:.3f}, gap {gap:.3f}")
    print(f"  deterministic: "
          f"{np.array_equal(first.predict_all(0), second.predict_all(0))}")
    print(f"  seed changes SGD: "
          f"{not np.allclose(first.predict_all(0), other.predict_all(0))}")

    refused = _refusals()
    print("== refusals ==")
    print(f"  {refused} of 24 malformed calls refused")
    assert refused == 24

    print()
    print("matrix factorisation demo passed")


if __name__ == "__main__":
    main()
