"""Field-aware factorisation machines — one factor per field pair.

Chapter:   17-recommender
Companion: ffm.md
Tier 3 · 2 variants: ffm, ffm_sgd
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ffm", "ffm_sgd")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class FieldAwareFM:
    """Field-aware factorisation machine for categorical features.

    Parameters
    ----------
    variant : "ffm" for full-batch gradient descent, "ffm_sgd" for Adagrad
    n_factors : latent dimension of each field-pair factor
    n_epochs : full-batch steps for "ffm", passes over the data for "ffm_sgd"
    learning_rate : step size
    reg : L2 penalty on the linear weights and factors
    seed : random initialisation

    `fit(X, y, field_sizes)` takes an integer matrix of shape (n, m) whose
    column f holds categories in [0, field_sizes[f]), and binary labels.
    `predict_proba(X)` returns one probability per row.
    """

    def __init__(
        self,
        variant: str = "ffm",
        n_factors: int = 4,
        n_epochs: int = 200,
        learning_rate: float = 0.5,
        reg: float = 1e-4,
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
        self.field_sizes_: list[int] | None = None
        self.V_: list[np.ndarray] | None = None
        self.w_: list[np.ndarray] | None = None
        self.b_ = 0.0
        self.loss_: list[float] = []

    def _validate(
        self, X: np.ndarray, y: np.ndarray, field_sizes: list[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must have shape (n, m) with n >= 1")
        sizes = [int(s) for s in field_sizes]
        if len(sizes) != X.shape[1]:
            raise ValueError("field_sizes must have one entry per column")
        if any(s < 1 for s in sizes):
            raise ValueError("every field must have at least one category")
        if not np.issubdtype(X.dtype, np.integer):
            all_integer = bool(np.all(np.floor(X) == X))
            if not all_integer:
                raise ValueError("X must contain integer categories")
        X = X.astype(int)
        if np.any(X < 0):
            raise ValueError("a category index is negative")
        for f, size in enumerate(sizes):
            if np.any(X[:, f] >= size):
                raise ValueError(f"column {f} has a category outside its field")
        if y.shape != (len(X),):
            raise ValueError("y must have one label per row")
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("y must contain only zeros and ones")
        return X, y, sizes

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        field_sizes: list[int] | np.ndarray,
    ) -> FieldAwareFM:
        X, y, sizes = self._validate(X, y, field_sizes)
        n, m = X.shape
        d = self.n_factors
        rng = np.random.default_rng(self.seed)
        self.field_sizes_ = sizes
        self.V_ = [
            rng.normal(scale=0.01, size=(size, m, d)) for size in sizes
        ]
        self.w_ = [np.zeros(size) for size in sizes]
        rate = float(np.clip(np.mean(y), 1e-3, 1.0 - 1e-3))
        self.b_ = float(np.log(rate / (1.0 - rate)))
        self.loss_ = []

        if self.variant == "ffm":
            self._fit_full_batch(X, y)
        else:
            self._fit_adagrad(X, y)
        return self

    def _fit_full_batch(self, X: np.ndarray, y: np.ndarray) -> None:
        n, m = X.shape
        lr = self.learning_rate
        reg = self.reg
        for _ in range(self.n_epochs):
            p = self.predict_proba(X)
            g = (p - y) / n
            grad_w = [np.zeros_like(w) for w in self.w_]
            grad_V = [np.zeros_like(v) for v in self.V_]
            for f in range(m):
                np.add.at(grad_w[f], X[:, f], g)
                for h in range(f + 1, m):
                    a = self.V_[f][X[:, f], h]
                    b = self.V_[h][X[:, h], f]
                    np.add.at(grad_V[f], (X[:, f], h), g[:, None] * b)
                    np.add.at(grad_V[h], (X[:, h], f), g[:, None] * a)
            self.b_ -= lr * float(np.sum(g))
            for f in range(m):
                self.w_[f] -= lr * (grad_w[f] + reg * self.w_[f])
                penalised = reg * self.V_[f]
                grad_V[f] += penalised
                self.V_[f] -= lr * grad_V[f]
            self.loss_.append(self._log_loss(X, y))

    def _fit_adagrad(self, X: np.ndarray, y: np.ndarray) -> None:
        n, m = X.shape
        rng = np.random.default_rng(self.seed + 1)
        lr = self.learning_rate
        reg = self.reg
        eps = 1e-8
        acc_w = [np.full(size, eps) for size in self.field_sizes_]
        acc_V = [np.full_like(v, eps) for v in self.V_]
        for _ in range(self.n_epochs):
            for i in rng.permutation(n):
                x = X[i]
                z = self._score_one(x)
                p = float(_sigmoid(np.array([z]))[0])
                g = p - y[i]
                self.b_ -= lr * g
                for f in range(m):
                    xf = x[f]
                    w_grad = g + reg * self.w_[f][xf]
                    acc_w[f][xf] += w_grad * w_grad
                    self.w_[f][xf] -= lr * w_grad / np.sqrt(acc_w[f][xf])
                    for h in range(f + 1, m):
                        xh = x[h]
                        a = self.V_[f][xf, h].copy()
                        b = self.V_[h][xh, f].copy()
                        gf = g * b + reg * a
                        gh = g * a + reg * b
                        acc_V[f][xf, h] += gf * gf
                        acc_V[h][xh, f] += gh * gh
                        self.V_[f][xf, h] -= (
                            lr * gf / np.sqrt(acc_V[f][xf, h])
                        )
                        self.V_[h][xh, f] -= (
                            lr * gh / np.sqrt(acc_V[h][xh, f])
                        )
            self.loss_.append(self._log_loss(X, y))

    def _score_one(self, x: np.ndarray) -> float:
        m = len(x)
        score = self.b_
        for f in range(m):
            score += self.w_[f][x[f]]
            for h in range(f + 1, m):
                score += float(self.V_[f][x[f], h] @ self.V_[h][x[h], f])
        return score

    def _scores(self, X: np.ndarray) -> np.ndarray:
        n, m = X.shape
        out = np.full(n, self.b_)
        for f in range(m):
            out += self.w_[f][X[:, f]]
            for h in range(f + 1, m):
                out += np.sum(
                    self.V_[f][X[:, f], h] * self.V_[h][X[:, h], f], axis=1
                )
        return out

    def _log_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(self.predict_proba(X), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    def _check_fitted(self) -> None:
        if self.V_ is None:
            raise RuntimeError("call fit before predict")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.field_sizes_):
            raise ValueError("X must have the fitted number of columns")
        if not np.issubdtype(X.dtype, np.integer):
            all_integer = bool(np.all(np.floor(X) == X))
            if not all_integer:
                raise ValueError("X must contain integer categories")
        X = X.astype(int)
        for f, size in enumerate(self.field_sizes_):
            if np.any(X[:, f] < 0) or np.any(X[:, f] >= size):
                raise ValueError(f"column {f} has a category outside its field")
        return _sigmoid(self._scores(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def n_parameters(self) -> int:
        self._check_fitted()
        d = self.n_factors
        m = len(self.field_sizes_)
        total = 1 + sum(self.field_sizes_)
        total += d * m * sum(self.field_sizes_)
        return int(total)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _make_data(seed: int = 0, n: int = 2000, n_fields: int = 6, categories: int = 5):
    rng = np.random.default_rng(seed)
    rank = 3
    V_true = rng.normal(scale=0.45, size=(n_fields, categories, n_fields, rank))
    w_true = rng.normal(scale=0.25, size=(n_fields, categories))
    X = rng.integers(0, categories, size=(n, n_fields))
    score = np.zeros(n)
    for f in range(n_fields):
        score += w_true[f][X[:, f]]
        for h in range(f + 1, n_fields):
            score += np.sum(
                V_true[f][X[:, f], h] * V_true[h][X[:, h], f], axis=1
            )
    prob = _sigmoid(score)
    y = (rng.random(n) < prob).astype(float)
    order = rng.permutation(n)
    cut = int(round(0.75 * n))
    return X[order[:cut]], y[order[:cut]], X[order[cut:]], y[order[cut:]], \
        [categories] * n_fields


def main() -> None:
    X_train, y_train, X_test, y_test, sizes = _make_data()
    base = float(np.clip(np.mean(y_train), 1e-6, 1.0 - 1e-6))
    baseline = float(
        -np.mean(
            y_test * np.log(base) + (1.0 - y_test) * np.log(1.0 - base)
        )
    )

    print("== data ==")
    print(f"  {len(X_train)} train, {len(X_test)} test rows")
    print(f"  {len(sizes)} fields, {sizes[0]} categories each")
    print(f"  positive rate {np.mean(y_train):.3f}")
    print(f"  prior log loss {baseline:.4f}")

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = FieldAwareFM(
            variant=variant,
            n_factors=3,
            n_epochs=800 if variant == "ffm" else 10,
            learning_rate=1.0 if variant == "ffm" else 0.1,
            reg=1e-3 if variant == "ffm" else 1e-6,
            seed=0,
        ).fit(X_train, y_train, sizes)
        models[variant] = model
        test_loss = model._log_loss(X_test, y_test)
        accuracy = float(np.mean(model.predict(X_test) == y_test))
        print(
            f"  {variant:8s} train {model.loss_[-1]:.4f}  test {test_loss:.4f}"
            f"  acc {accuracy:.3f}  parameters {model.n_parameters():4d}"
        )
        assert test_loss < baseline - 0.1, variant

    gap = np.abs(
        models["ffm"].predict_proba(X_test)
        - models["ffm_sgd"].predict_proba(X_test)
    )
    assert float(np.mean(gap)) < 0.15

    again = FieldAwareFM(
        variant="ffm",
        n_factors=3,
        n_epochs=800,
        learning_rate=1.0,
        reg=1e-3,
        seed=0,
    ).fit(X_train, y_train, sizes)
    assert np.array_equal(
        models["ffm"].predict_proba(X_test), again.predict_proba(X_test)
    )
    other = FieldAwareFM(
        variant="ffm",
        n_factors=3,
        n_epochs=800,
        learning_rate=1.0,
        reg=1e-3,
        seed=1,
    ).fit(X_train, y_train, sizes)
    assert not np.allclose(
        models["ffm"].predict_proba(X_test), other.predict_proba(X_test)
    )
    assert (
        models["ffm"].n_parameters()
        == models["ffm_sgd"].n_parameters()
        == 1 + sum(sizes) + 3 * len(sizes) * sum(sizes)
    )

    bad_X = X_train.copy()
    bad_X[0, 0] = sizes[0]
    bad_y = y_train.copy()
    bad_y[0] = 0.5
    refused = 0
    bad_calls = [
        lambda: FieldAwareFM(variant="fm"),
        lambda: FieldAwareFM(n_factors=0),
        lambda: FieldAwareFM(n_epochs=0),
        lambda: FieldAwareFM(learning_rate=0.0),
        lambda: FieldAwareFM(reg=-1.0),
        lambda: FieldAwareFM().fit(X_train[:, :-1], y_train, sizes),
        lambda: FieldAwareFM().fit(X_train, y_train, sizes[:-1]),
        lambda: FieldAwareFM().fit(bad_X, y_train, sizes),
        lambda: FieldAwareFM().fit(X_train, bad_y, sizes),
        lambda: FieldAwareFM().predict_proba(X_test),
        lambda: models["ffm"].predict_proba(X_test[:, :-1]),
        lambda: models["ffm"].predict_proba(bad_X),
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
    print("ffm demo passed")


if __name__ == "__main__":
    main()
