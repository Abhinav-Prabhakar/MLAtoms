"""SVD++ — biased factorisation with implicit-feedback factors.

Chapter:   17-recommender
Companion: svd_plusplus.md
Tier 3 · 3 variants: svdpp, asymmetric, implicit_factors
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("svdpp", "asymmetric", "implicit_factors")


def _normalised_sum(factors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean of the selected rows, scaled by 1/sqrt(count)."""
    count = int(np.sum(mask))
    if count == 0:
        return np.zeros(factors.shape[1])
    return factors[mask].sum(axis=0) / np.sqrt(count)


class SVDPlusPlus:
    """Fit explicit ratings with biases, latent factors and an implicit sum.

    Parameters
    ----------
    variant : one of VARIANTS
    n_factors : latent dimension
    n_epochs : passes over the ratings
    learning_rate : SGD step size
    reg : L2 penalty on the factors and biases
    seed : random initialisation

    `fit(ratings, implicit, n_users, n_items)` takes ratings of shape (n, 3)
    with columns (user, item, rating), and a binary implicit matrix of shape
    (n_users, n_items). `predict(u, i)` returns one score per pair.
    """

    def __init__(
        self,
        variant: str = "svdpp",
        n_factors: int = 8,
        n_epochs: int = 40,
        learning_rate: float = 0.01,
        reg: float = 0.05,
        seed: int = 0,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if n_factors < 1 or n_epochs < 1:
            raise ValueError("n_factors and n_epochs must be at least 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if reg < 0.0:
            raise ValueError("reg must be non-negative")
        self.variant = variant
        self.n_factors = int(n_factors)
        self.n_epochs = int(n_epochs)
        self.learning_rate = float(learning_rate)
        self.reg = float(reg)
        self.seed = int(seed)
        self.P_: np.ndarray | None = None
        self.X_: np.ndarray | None = None
        self.Q_: np.ndarray | None = None
        self.Y_: np.ndarray | None = None
        self.bu_: np.ndarray | None = None
        self.bi_: np.ndarray | None = None
        self.user_repr_: np.ndarray | None = None
        self.implicit_: np.ndarray | None = None
        self.rated_: np.ndarray | None = None
        self.mu_ = 0.0
        self.loss_: list[float] = []

    def _validate(
        self,
        ratings: np.ndarray,
        implicit: np.ndarray,
        n_users: int,
        n_items: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if ratings.ndim != 2 or ratings.shape[1] != 3 or len(ratings) == 0:
            raise ValueError("ratings must have shape (n, 3) with n >= 1")
        if not np.all(np.isfinite(ratings)):
            raise ValueError("ratings contain NaN or infinity")
        rows = ratings[:, :2]
        if not np.all(rows == np.floor(rows)):
            raise ValueError("user and item indices must be integers")
        users = rows[:, 0].astype(int)
        items = rows[:, 1].astype(int)
        if np.any(users < 0) or np.any(users >= n_users):
            raise ValueError("a user index is outside [0, n_users)")
        if np.any(items < 0) or np.any(items >= n_items):
            raise ValueError("an item index is outside [0, n_items)")
        if implicit.shape != (n_users, n_items):
            raise ValueError("implicit must have shape (n_users, n_items)")
        if not np.all((implicit == 0) | (implicit == 1)):
            raise ValueError("implicit must contain only zeros and ones")
        return users, items, ratings[:, 2], implicit.astype(bool)

    def fit(
        self,
        ratings: np.ndarray,
        implicit: np.ndarray,
        n_users: int,
        n_items: int,
    ) -> SVDPlusPlus:
        if n_users != int(n_users) or n_users < 1:
            raise ValueError("n_users must be a positive integer")
        if n_items != int(n_items) or n_items < 1:
            raise ValueError("n_items must be a positive integer")
        n_users, n_items = int(n_users), int(n_items)
        ratings = np.asarray(ratings, dtype=float)
        implicit = np.asarray(implicit)
        users, items, values, implicit = self._validate(
            ratings, implicit, n_users, n_items
        )

        self.n_users_ = n_users
        self.n_items_ = n_items
        self.implicit_ = implicit
        self.rated_ = np.zeros((n_users, n_items), dtype=bool)
        self.rated_[users, items] = True
        self.mu_ = float(np.mean(values))
        rng = np.random.default_rng(self.seed)
        d = self.n_factors
        self.P_ = (
            rng.normal(scale=0.1, size=(n_users, d))
            if self.variant == "svdpp"
            else None
        )
        self.X_ = (
            rng.normal(scale=0.1, size=(n_items, d))
            if self.variant == "asymmetric"
            else None
        )
        self.Q_ = rng.normal(scale=0.1, size=(n_items, d))
        self.Y_ = rng.normal(scale=0.1, size=(n_items, d))
        self.bu_ = np.zeros(n_users)
        self.bi_ = np.zeros(n_items)
        self.loss_ = []

        implicit_norm = np.sqrt(np.maximum(implicit.sum(axis=1), 1))
        rated_norm = np.sqrt(np.maximum(self.rated_.sum(axis=1), 1))
        lr = self.learning_rate
        reg = self.reg
        for _ in range(self.n_epochs):
            order = rng.permutation(len(values))
            for n in order:
                u, i, value = users[n], items[n], values[n]
                s = _normalised_sum(self.Y_, implicit[u])
                if self.variant == "svdpp":
                    user_vec = self.P_[u] + s
                elif self.variant == "asymmetric":
                    user_vec = _normalised_sum(self.X_, self.rated_[u]) + s
                else:
                    user_vec = s

                pred = (
                    self.mu_
                    + self.bu_[u]
                    + self.bi_[i]
                    + float(self.Q_[i] @ user_vec)
                )
                error = value - pred
                self.bu_[u] += lr * (error - reg * self.bu_[u])
                self.bi_[i] += lr * (error - reg * self.bi_[i])
                q = self.Q_[i].copy()
                if self.variant == "svdpp":
                    self.P_[u] += lr * (error * q - reg * self.P_[u])
                if self.variant == "asymmetric":
                    for j in np.flatnonzero(self.rated_[u]):
                        self.X_[j] += lr * (
                            error * q / rated_norm[u] - reg * self.X_[j]
                        )
                for j in np.flatnonzero(implicit[u]):
                    self.Y_[j] += lr * (
                        error * q / implicit_norm[u] - reg * self.Y_[j]
                    )
                self.Q_[i] += lr * (error * user_vec - reg * q)

            self._refresh_user_repr()
            pred = self.predict(users, items)
            self.loss_.append(float(np.sqrt(np.mean((values - pred) ** 2))))
        return self

    def _refresh_user_repr(self) -> None:
        d = self.n_factors
        implicit = self.implicit_
        s = np.zeros((self.n_users_, d))
        for u in range(self.n_users_):
            s[u] = _normalised_sum(self.Y_, implicit[u])
        if self.variant == "svdpp":
            self.user_repr_ = self.P_ + s
        elif self.variant == "asymmetric":
            x = np.zeros((self.n_users_, d))
            for u in range(self.n_users_):
                x[u] = _normalised_sum(self.X_, self.rated_[u])
            self.user_repr_ = x + s
        else:
            self.user_repr_ = s

    def _check_fitted(self) -> None:
        if self.user_repr_ is None:
            raise RuntimeError("call fit before predict")

    def predict(self, u, i):
        self._check_fitted()
        u = np.asarray(u)
        i = np.asarray(i)
        if u.shape != i.shape:
            raise ValueError("u and i must have the same shape")
        if not np.issubdtype(u.dtype, np.integer):
            u_is_int = bool(np.all(u == np.floor(u)))
            if not u_is_int:
                raise ValueError("user indices must be integers")
        if not np.issubdtype(i.dtype, np.integer):
            i_is_int = bool(np.all(i == np.floor(i)))
            if not i_is_int:
                raise ValueError("item indices must be integers")
        u = u.astype(int)
        i = i.astype(int)
        if np.any(u < 0) or np.any(u >= self.n_users_):
            raise ValueError("a user index is outside the fitted range")
        if np.any(i < 0) or np.any(i >= self.n_items_):
            raise ValueError("an item index is outside the fitted range")
        out = (
            self.mu_
            + self.bu_[u]
            + self.bi_[i]
            + np.sum(self.Q_[i] * self.user_repr_[u], axis=-1)
        )
        return float(out) if np.ndim(out) == 0 else out

    def n_parameters(self) -> int:
        self._check_fitted()
        total = len(self.bu_) + len(self.bi_) + self.Q_.size + self.Y_.size
        if self.P_ is not None:
            total += self.P_.size
        if self.X_ is not None:
            total += self.X_.size
        return int(total)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _make_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_users, n_items, rank = 40, 25, 3
    U = rng.normal(size=(n_users, rank))
    V = rng.normal(size=(n_items, rank))
    bu = rng.normal(scale=0.3, size=n_users)
    bi = rng.normal(scale=0.3, size=n_items)
    raw = 3.2 + bu[:, None] + bi[None, :] + 1.2 * (U @ V.T)
    dense = np.clip(np.round(raw + 0.2 * rng.normal(size=raw.shape)), 1, 5)

    implicit = raw > np.quantile(raw, 0.55, axis=1, keepdims=True)
    observed = rng.random(raw.shape) < 0.8
    for u in range(n_users):
        if observed[u].sum() < 6:
            observed[u, rng.choice(n_items, 6, replace=False)] = True

    train, test = [], []
    for u in range(n_users):
        idx = np.flatnonzero(observed[u])
        rng.shuffle(idx)
        cut = max(2, min(len(idx) - 1, int(round(0.75 * len(idx)))))
        train.extend((u, int(i), dense[u, i]) for i in idx[:cut])
        test.extend((u, int(i), dense[u, i]) for i in idx[cut:])
    return (
        np.asarray(train, dtype=float),
        np.asarray(test, dtype=float),
        implicit,
        n_users,
        n_items,
    )


def main() -> None:
    train, test, implicit, n_users, n_items = _make_data()
    users, items, values = train.T
    test_users, test_items, test_values = test.T
    baseline = float(np.sqrt(np.mean((test_values - np.mean(values)) ** 2)))

    print("== data ==")
    print(f"  {n_users} users, {n_items} items")
    print(f"  {len(train)} train, {len(test)} test ratings")
    print(f"  global-mean RMSE {baseline:.3f}")

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = SVDPlusPlus(
            variant=variant,
            n_factors=4,
            n_epochs=60,
            learning_rate=0.01,
            reg=0.05,
            seed=0,
        ).fit(train, implicit, n_users, n_items)
        models[variant] = model
        train_rmse = model.loss_[-1]
        test_rmse = float(
            np.sqrt(np.mean((test_values - model.predict(test_users, test_items)) ** 2))
        )
        print(
            f"  {variant:16s} train {train_rmse:.3f}  test {test_rmse:.3f}  "
            f"parameters {model.n_parameters():4d}"
        )
        assert test_rmse < baseline - 0.1, variant

    assert models["svdpp"].P_ is not None
    assert models["asymmetric"].P_ is None
    assert models["asymmetric"].X_ is not None
    assert models["implicit_factors"].P_ is None
    assert models["implicit_factors"].X_ is None
    assert (
        models["svdpp"].n_parameters()
        > models["asymmetric"].n_parameters()
        > models["implicit_factors"].n_parameters()
    )

    again = SVDPlusPlus(
        variant="svdpp",
        n_factors=4,
        n_epochs=60,
        learning_rate=0.01,
        reg=0.05,
        seed=0,
    ).fit(train, implicit, n_users, n_items)
    assert np.array_equal(
        models["svdpp"].predict(users, items), again.predict(users, items)
    )
    other = SVDPlusPlus(
        variant="svdpp",
        n_factors=4,
        n_epochs=60,
        learning_rate=0.01,
        reg=0.05,
        seed=1,
    ).fit(train, implicit, n_users, n_items)
    assert not np.allclose(
        models["svdpp"].predict(users, items), other.predict(users, items)
    )

    bad_ratings = train.copy()
    bad_ratings[0, 0] = n_users
    bad_implicit = implicit[:, :-1]
    refused = 0
    bad_calls = [
        lambda: SVDPlusPlus(variant="svd"),
        lambda: SVDPlusPlus(n_factors=0),
        lambda: SVDPlusPlus(n_epochs=0),
        lambda: SVDPlusPlus(learning_rate=0.0),
        lambda: SVDPlusPlus(reg=-0.1),
        lambda: SVDPlusPlus().fit(train[:, :2], implicit, n_users, n_items),
        lambda: SVDPlusPlus().fit(bad_ratings, implicit, n_users, n_items),
        lambda: SVDPlusPlus().fit(train, bad_implicit, n_users, n_items),
        lambda: SVDPlusPlus().predict(0, 0),
        lambda: models["svdpp"].predict(n_users, 0),
        lambda: models["svdpp"].predict(0, n_items),
        lambda: models["svdpp"].predict(0.5, 0),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  deterministic fit: True")
    print("  seed changes factors: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("svd_plusplus demo passed")


if __name__ == "__main__":
    main()
