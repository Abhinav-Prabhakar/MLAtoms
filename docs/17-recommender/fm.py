"""Factorization machines — second-order interactions over sparse features.

Chapter:   17-recommender
Companion: fm.md
Tier 2 · 4 variants: fm, fm_sgd, fm_als, second_order
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("fm", "fm_sgd", "fm_als", "second_order")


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


class FactorizationMachine:
    """Second-order factorisation machine on one-hot user and item blocks.

    Parameters
    ----------
    variant : {"fm", "fm_sgd", "fm_als", "second_order"}
        `fm` trains by SGD with per-coordinate AdaGrad steps, `fm_sgd` by
        plain constant-rate SGD, `fm_als` by alternating ridge solves and
        `second_order` fits an explicit full pairwise polynomial by ridge
        regression.
    factors : int, default 4
        Latent dimension of the interaction term.
    epochs : int, default 200
        SGD passes or ALS sweeps; ignored by `second_order`.
    learning_rate : float, default 0.01
        SGD step size; ignored by `fm_als` and `second_order`.
    regularization : float, default 0.05
        L2 penalty for every variant. `second_order` uses it as the ridge
        penalty on the full pairwise coefficients.
    seed : int, default 0
        Seed for factor initialisation and the SGD order.
    """

    def __init__(self, variant: str = "fm", *, factors: int = 4,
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
        self.bias_: float = 0.0
        self.linear_: np.ndarray | None = None
        self.factors_: np.ndarray | None = None
        self.coefficients_: np.ndarray | None = None
        self.observed_: np.ndarray | None = None
        self.loss_: list[float] = []

    def fit(self, R) -> FactorizationMachine:
        """Fit the machine to a sparse rating matrix.

        Parameters
        ----------
        R : (n_users, n_items) array
            Dense ratings with zero marking a missing entry. At least two
            users, two items and two rated entries are required.
        """
        array = _check_ratings(R)
        self.n_users_, self.n_items_ = array.shape
        self.observed_ = array > 0.0
        self.loss_ = []
        self.bias_ = float(array[self.observed_].mean())
        size = self.n_users_ + self.n_items_
        self.linear_ = np.zeros(size)
        rng = np.random.default_rng(self.seed)
        self.factors_ = rng.normal(
            0.0, 0.1, (size, self.factors))
        self.coefficients_ = None

        if self.variant == "fm":
            self._fit_sgd(array, adaptive=True)
        elif self.variant == "fm_sgd":
            self._fit_sgd(array, adaptive=False)
        elif self.variant == "fm_als":
            self._fit_als(array)
        else:
            self._fit_second_order(array)

        self.fitted_ = True
        return self

    def _score(self, user: int, item: int) -> float:
        return float(self.bias_ + self.linear_[user]
                     + self.linear_[self.n_users_ + item]
                     + self.factors_[user] @ self.factors_[
                         self.n_users_ + item])

    def _fit_sgd(self, R: np.ndarray, adaptive: bool) -> None:
        rng = np.random.default_rng(self.seed)
        rows, columns = np.nonzero(self.observed_)
        values = R[rows, columns]
        rate = self.learning_rate
        penalty = self.regularization
        bias_accumulator = 1e-8
        linear_accumulator = np.full(len(self.linear_), 1e-8)
        factor_accumulator = np.full_like(self.factors_, 1e-8)

        for _ in range(self.epochs):
            for index in rng.permutation(len(values)):
                user = int(rows[index])
                item = int(columns[index])
                error = float(values[index] - self._score(user, item))
                offset = self.n_users_ + item

                bias_gradient = error
                user_gradient = error - penalty * self.linear_[user]
                item_gradient = error - penalty * self.linear_[offset]
                user_vector = self.factors_[user].copy()
                item_vector = self.factors_[offset].copy()
                user_factor_gradient = (
                    error * item_vector - penalty * user_vector)
                item_factor_gradient = (
                    error * user_vector - penalty * item_vector)

                if adaptive:
                    bias_accumulator += bias_gradient ** 2
                    self.bias_ += rate * bias_gradient / np.sqrt(
                        bias_accumulator)
                    linear_accumulator[user] += user_gradient ** 2
                    linear_accumulator[offset] += item_gradient ** 2
                    self.linear_[user] += rate * user_gradient / np.sqrt(
                        linear_accumulator[user])
                    self.linear_[offset] += rate * item_gradient / np.sqrt(
                        linear_accumulator[offset])
                    factor_accumulator[user] += user_factor_gradient ** 2
                    factor_accumulator[offset] += item_factor_gradient ** 2
                    self.factors_[user] += rate * user_factor_gradient / (
                        np.sqrt(factor_accumulator[user]))
                    self.factors_[offset] += rate * item_factor_gradient / (
                        np.sqrt(factor_accumulator[offset]))
                else:
                    self.bias_ += rate * bias_gradient
                    self.linear_[user] += rate * user_gradient
                    self.linear_[offset] += rate * item_gradient
                    self.factors_[user] += rate * user_factor_gradient
                    self.factors_[offset] += rate * item_factor_gradient

            self.loss_.append(self._rmse_on(R))

    def _fit_als(self, R: np.ndarray) -> None:
        penalty = self.regularization
        identity = penalty * np.eye(self.factors + 1)
        for _ in range(self.epochs):
            for user in range(self.n_users_):
                items = np.flatnonzero(self.observed_[user])
                if len(items) == 0:
                    continue
                item_rows = self.n_users_ + items
                design = np.column_stack(
                    [np.ones(len(items)), self.factors_[item_rows]])
                target = (R[user, items] - self.bias_
                          - self.linear_[item_rows])
                solution = np.linalg.solve(
                    design.T @ design + identity, design.T @ target)
                self.linear_[user] = solution[0]
                self.factors_[user] = solution[1:]

            for item in range(self.n_items_):
                rows = np.flatnonzero(self.observed_[:, item])
                if len(rows) == 0:
                    continue
                design = np.column_stack(
                    [np.ones(len(rows)), self.factors_[rows]])
                target = (R[rows, item] - self.bias_
                          - self.linear_[rows])
                solution = np.linalg.solve(
                    design.T @ design + identity, design.T @ target)
                self.linear_[self.n_users_ + item] = solution[0]
                self.factors_[self.n_users_ + item] = solution[1:]

            self.loss_.append(self._rmse_on(R))

    def _fit_second_order(self, R: np.ndarray) -> None:
        users, items = np.nonzero(self.observed_)
        values = R[users, items]
        width = 1 + self.n_users_ + self.n_items_
        width += self.n_users_ * self.n_items_
        design = np.zeros((len(values), width))
        design[:, 0] = 1.0
        design[np.arange(len(values)), 1 + users] = 1.0
        design[np.arange(len(values)),
               1 + self.n_users_ + items] = 1.0
        cell = self.n_users_ + self.n_items_ + 1
        design[np.arange(len(values)),
               cell + users * self.n_items_ + items] = 1.0
        penalty = self.regularization * np.eye(width)
        penalty[0, 0] = 0.0
        self.coefficients_ = np.linalg.solve(
            design.T @ design + penalty, design.T @ values)
        self.loss_.append(self._rmse_on(R))

    def _rmse_on(self, R: np.ndarray) -> float:
        errors = R[self.observed_] - self._matrix()[self.observed_]
        return float(np.sqrt(np.mean(errors ** 2)))

    def _matrix(self) -> np.ndarray:
        if self.variant == "second_order":
            users = self.n_users_
            items = self.n_items_
            coefficients = self.coefficients_
            user_bias = coefficients[1:1 + users]
            item_bias = coefficients[1 + users:1 + users + items]
            cells = coefficients[1 + users + items:].reshape(users, items)
            return (coefficients[0] + user_bias[:, None]
                    + item_bias[None, :] + cells)
        matrix = (self.bias_ + self.linear_[:self.n_users_, None]
                  + self.linear_[self.n_users_:][None, :])
        matrix = matrix + (self.factors_[:self.n_users_]
                           @ self.factors_[self.n_users_:].T)
        return matrix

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
        """Return up to `k` items, best predicted rating first."""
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
    return train_matrix, test_matrix, truth


def _refusals() -> int:
    train, _, _ = _demo_data()
    model = FactorizationMachine("fm", factors=2, epochs=2).fit(train)
    calls = [
        lambda: FactorizationMachine("nope"),
        lambda: FactorizationMachine("fm", factors=0),
        lambda: FactorizationMachine("fm", factors=2.5),
        lambda: FactorizationMachine("fm", epochs=0),
        lambda: FactorizationMachine("fm", learning_rate=0.0),
        lambda: FactorizationMachine("fm", learning_rate="x"),
        lambda: FactorizationMachine("fm", regularization=0.0),
        lambda: FactorizationMachine("fm", seed=-1),
        lambda: FactorizationMachine().fit(np.zeros(3)),
        lambda: FactorizationMachine().fit(np.zeros((0, 3))),
        lambda: FactorizationMachine().fit(np.zeros((2, 1))),
        lambda: FactorizationMachine().fit(np.zeros((2, 2))),
        lambda: FactorizationMachine().fit(np.array([[1.0, np.nan],
                                                     [1.0, 1.0]])),
        lambda: FactorizationMachine().fit(np.array([[1.0, -1.0],
                                                     [1.0, 1.0]])),
        lambda: FactorizationMachine().fit(np.zeros((2, 2, 2))),
        lambda: FactorizationMachine().predict(0, 0),
        lambda: model.predict(-1, 0),
        lambda: model.predict(0, 10),
        lambda: model.predict(0.5, 0),
        lambda: model.predict_all(8),
        lambda: model.recommend(0, k=0),
        lambda: model.recommend(0, k=1.5),
        lambda: model.rmse(np.zeros((2, 2))),
        lambda: FactorizationMachine().rmse(train),
    ]
    refused = 0
    for call in calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def main() -> None:
    train, test, truth = _demo_data()
    baseline = float(np.sqrt(np.mean(
        (test[test > 0] - train[train > 0].mean()) ** 2)))
    print("== data ==")
    print(f"  {train.shape[0]} users, {train.shape[1]} items, "
          f"{np.count_nonzero(train)} train, {np.count_nonzero(test)} test")
    print(f"  global-mean baseline RMSE {baseline:.3f}")

    models = {
        "fm": FactorizationMachine(
            "fm", factors=2, epochs=200, learning_rate=0.03,
            regularization=0.05, seed=0).fit(train),
        "fm_sgd": FactorizationMachine(
            "fm_sgd", factors=2, epochs=200, learning_rate=0.03,
            regularization=0.05, seed=0).fit(train),
        "fm_als": FactorizationMachine(
            "fm_als", factors=2, epochs=25, learning_rate=0.01,
            regularization=0.1, seed=0).fit(train),
        "second_order": FactorizationMachine(
            "second_order", factors=2, epochs=1, learning_rate=0.01,
            regularization=0.1, seed=0).fit(train),
    }

    print("== test RMSE ==")
    scores = {}
    for name, model in models.items():
        value = model.rmse(test)
        scores[name] = value
        print(f"  {name:<14} test {value:.3f}  "
              f"train {model.loss_[-1]:.3f}")
        assert value < baseline

    assert scores["fm_als"] < scores["second_order"]
    assert scores["fm"] < scores["second_order"]
    assert scores["fm"] < scores["fm_sgd"]
    assert models["fm"].loss_[-1] < models["fm"].loss_[0]
    assert models["fm_sgd"].loss_[-1] < models["fm_sgd"].loss_[0]
    assert models["fm_als"].loss_[-1] < models["fm_als"].loss_[0]

    model = models["fm"]
    manual = (model.bias_ + model.linear_[0]
              + model.linear_[model.n_users_]
              + model.factors_[0] @ model.factors_[model.n_users_])
    assert np.isclose(model.predict(0, 0), manual)
    assert model.predict_all(0).shape == (train.shape[1],)
    assert model.recommend(0, k=3).size == 3
    assert not np.any(model.observed_[0][model.recommend(0, k=5)])

    parameters_fm = 1 + model.n_users_ + model.n_items_
    parameters_fm += (model.n_users_ + model.n_items_) * model.factors
    parameters_so = 1 + model.n_users_ + model.n_items_
    parameters_so += model.n_users_ * model.n_items_
    print("== checks ==")
    print(f"  FM parameters {parameters_fm}, "
          f"second-order parameters {parameters_so}")
    print(f"  factor shape {model.factors_.shape}")
    print(f"  fm loss {model.loss_[0]:.3f} -> {model.loss_[-1]:.3f}")

    first = FactorizationMachine(
        "fm", factors=2, epochs=200, learning_rate=0.03,
        regularization=0.05, seed=0).fit(train)
    second = FactorizationMachine(
        "fm", factors=2, epochs=200, learning_rate=0.03,
        regularization=0.05, seed=0).fit(train)
    assert np.array_equal(first.predict_all(0), second.predict_all(0))
    other = FactorizationMachine(
        "fm", factors=2, epochs=200, learning_rate=0.03,
        regularization=0.05, seed=1).fit(train)
    assert not np.allclose(first.predict_all(0), other.predict_all(0))

    held_user, held_item = np.argwhere(test)[0]
    gap = abs(models["fm"].predict(held_user, held_item)
              - truth[held_user, held_item])
    print(f"  held-out gap {gap:.3f}")
    print(f"  deterministic: "
          f"{np.array_equal(first.predict_all(0), second.predict_all(0))}")
    print(f"  seed changes factors: "
          f"{not np.allclose(first.predict_all(0), other.predict_all(0))}")

    refused = _refusals()
    print("== refusals ==")
    print(f"  {refused} of 24 malformed calls refused")
    assert refused == 24

    print()
    print("factorisation machine demo passed")


if __name__ == "__main__":
    main()
