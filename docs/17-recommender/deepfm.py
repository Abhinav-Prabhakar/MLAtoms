"""Deep CTR models — wide, deep and an explicit interaction block.

Chapter:   17-recommender
Companion: deepfm.md
Tier 3 · 4 variants: wide_deep, deepfm, dcn, autoint
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("wide_deep", "deepfm", "dcn", "autoint")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class DeepCTR:
    """Wide linear part, one-hidden-layer MLP, and a variant interaction block.

    Parameters
    ----------
    variant : one of VARIANTS
    n_factors : embedding dimension
    hidden : width of the MLP hidden layer
    n_cross_layers : cross layers for "dcn"
    n_epochs : full-batch Adam steps
    learning_rate : Adam step size
    reg : L2 penalty on weights and embeddings
    seed : random initialisation

    `fit(X, y, field_sizes)` takes an integer matrix of shape (n, m) with one
    categorical column per field, and binary labels. `predict_proba(X)` returns
    one probability per row.
    """

    def __init__(
        self,
        variant: str = "deepfm",
        n_factors: int = 8,
        hidden: int = 32,
        n_cross_layers: int = 2,
        n_epochs: int = 400,
        learning_rate: float = 0.01,
        reg: float = 1e-5,
        seed: int = 0,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if n_factors < 1 or hidden < 1 or n_cross_layers < 1:
            raise ValueError("n_factors, hidden and n_cross_layers must be >= 1")
        if n_epochs < 1:
            raise ValueError("n_epochs must be at least 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if reg < 0.0:
            raise ValueError("reg must be non-negative")
        self.variant = variant
        self.n_factors = int(n_factors)
        self.hidden = int(hidden)
        self.n_cross_layers = int(n_cross_layers)
        self.n_epochs = int(n_epochs)
        self.learning_rate = float(learning_rate)
        self.reg = float(reg)
        self.seed = int(seed)
        self.field_sizes_: list[int] | None = None
        self.E_: list[np.ndarray] | None = None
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
        self, X: np.ndarray, y: np.ndarray, field_sizes: list[int] | np.ndarray
    ) -> DeepCTR:
        X, y, sizes = self._validate(X, y, field_sizes)
        self.field_sizes_ = sizes
        n, m = X.shape
        d, h = self.n_factors, self.hidden
        rng = np.random.default_rng(self.seed)
        D = m * d
        self.E_ = [rng.normal(scale=0.1, size=(size, d)) for size in sizes]
        self.w_ = [np.zeros(size) for size in sizes]
        self.b_ = np.zeros(())
        self.W1_ = rng.normal(scale=1.0 / np.sqrt(D), size=(D, h))
        self.b1_ = np.zeros(h)
        self.w2_ = rng.normal(scale=1.0 / np.sqrt(h), size=h)
        self.b2_ = np.zeros(())
        self.u_ = rng.normal(scale=1.0 / np.sqrt(D), size=D)
        self.Wq_ = rng.normal(scale=1.0 / np.sqrt(d), size=(d, d))
        self.Wk_ = rng.normal(scale=1.0 / np.sqrt(d), size=(d, d))
        self.Wv_ = rng.normal(scale=1.0 / np.sqrt(d), size=(d, d))
        self.attn_u_ = rng.normal(scale=1.0 / np.sqrt(d), size=d)
        self.cross_W_ = [
            rng.normal(scale=1.0 / np.sqrt(D), size=D)
            for _ in range(self.n_cross_layers)
        ]
        self.cross_b_ = [np.zeros(D) for _ in range(self.n_cross_layers)]
        self.loss_ = []
        params = self._param_dict()
        self._m = {key: np.zeros_like(value) for key, value in params.items()}
        self._v = {key: np.zeros_like(value) for key, value in params.items()}
        self._t = 0
        for _ in range(self.n_epochs):
            _, cache = self._forward(X)
            grads = self._backward(cache, y)
            self._adam_step(grads)
            self.loss_.append(self._loss_only(X, y))
        return self

    def _param_dict(self) -> dict[str, np.ndarray]:
        params: dict[str, np.ndarray] = {
            "b": self.b_,
            "W1": self.W1_,
            "b1": self.b1_,
            "w2": self.w2_,
            "b2": self.b2_,
        }
        for f in range(len(self.field_sizes_)):
            params[f"E{f}"] = self.E_[f]
            params[f"lin{f}"] = self.w_[f]
        if self.variant == "dcn":
            params["u"] = self.u_
            for layer in range(self.n_cross_layers):
                params[f"cw{layer}"] = self.cross_W_[layer]
                params[f"cb{layer}"] = self.cross_b_[layer]
        if self.variant == "autoint":
            params["au"] = self.attn_u_
            params["Wq"] = self.Wq_
            params["Wk"] = self.Wk_
            params["Wv"] = self.Wv_
        return params

    def _decay_keys(self) -> set[str]:
        keys = {"W1", "w2"}
        keys.update(f"E{f}" for f in range(len(self.field_sizes_)))
        keys.update(f"lin{f}" for f in range(len(self.field_sizes_)))
        if self.variant == "dcn":
            keys.add("u")
            keys.update(f"cw{layer}" for layer in range(self.n_cross_layers))
        if self.variant == "autoint":
            keys.update(("au", "Wq", "Wk", "Wv"))
        return keys

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, dict]:
        n, m = X.shape
        d = self.n_factors
        E = [self.E_[f][X[:, f]] for f in range(m)]
        x0 = np.concatenate(E, axis=1)
        cache: dict = {"X": X, "E": E, "x0": x0}
        linear = np.full(n, float(self.b_))
        for f in range(m):
            linear += self.w_[f][X[:, f]]
        pre1 = x0 @ self.W1_ + self.b1_
        hidden = np.maximum(pre1, 0.0)
        deep = hidden @ self.w2_ + self.b2_
        inter = np.zeros(n)
        cache["pre1"] = pre1
        cache["hidden"] = hidden
        if self.variant == "deepfm":
            s = np.zeros((n, d))
            sq = np.zeros((n, d))
            for e in E:
                s += e
                sq += e * e
            inter = 0.5 * np.sum(s * s - sq, axis=1)
            cache["s"] = s
        elif self.variant == "dcn":
            x_list = [x0]
            t_list: list[np.ndarray] = []
            x = x0
            for w, b in zip(self.cross_W_, self.cross_b_, strict=False):
                t = x @ w
                x = x0 * t[:, None] + b + x
                x_list.append(x)
                t_list.append(t)
            inter = x @ self.u_
            cache["x_list"] = x_list
            cache["t_list"] = t_list
        elif self.variant == "autoint":
            E_stack = np.stack(E, axis=1)
            Q = E_stack @ self.Wq_
            K = E_stack @ self.Wk_
            V = E_stack @ self.Wv_
            scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
            scores -= np.max(scores, axis=-1, keepdims=True)
            A = np.exp(scores)
            A /= np.sum(A, axis=-1, keepdims=True)
            attn_out = A @ V
            H = attn_out + E_stack
            g = np.sum(H, axis=1)
            inter = g @ self.attn_u_
            cache.update(
                {"E_stack": E_stack, "Q": Q, "K": K, "V": V,
                 "A": A, "g": g}
            )
        logits = linear + deep + inter
        cache["logits"] = logits
        return logits, cache

    def _backward(self, cache: dict, y: np.ndarray) -> dict[str, np.ndarray]:
        X, E, x0 = cache["X"], cache["E"], cache["x0"]
        n, m = X.shape
        d = self.n_factors
        params = self._param_dict()
        grads = {key: np.zeros_like(value) for key, value in params.items()}
        p = _sigmoid(cache["logits"])
        dz = (p - y) / n
        grads["b"] = np.array(float(np.sum(dz)))
        for f in range(m):
            np.add.at(grads[f"lin{f}"], X[:, f], dz)
        grads["w2"] = cache["hidden"].T @ dz
        grads["b2"] = np.array(float(np.sum(dz)))
        dpre = (dz[:, None] * self.w2_) * (cache["pre1"] > 0.0)
        grads["W1"] = x0.T @ dpre
        grads["b1"] = np.sum(dpre, axis=0)
        dx0 = dpre @ self.W1_.T
        if self.variant == "deepfm":
            s = cache["s"]
            for f in range(m):
                lo, hi = f * d, (f + 1) * d
                dx0[:, lo:hi] += dz[:, None] * (s - E[f])
        elif self.variant == "dcn":
            dx = dz[:, None] * self.u_
            grads["u"] = cache["x_list"][-1].T @ dz
            for layer in reversed(range(self.n_cross_layers)):
                x_prev = cache["x_list"][layer]
                t = cache["t_list"][layer]
                w = self.cross_W_[layer]
                grads[f"cb{layer}"] = np.sum(dx, axis=0)
                dt = np.sum(dx * x0, axis=1)
                grads[f"cw{layer}"] = x_prev.T @ dt
                dx0 += dx * t[:, None]
                dx = dx + dt[:, None] * w
            dx0 += dx
        elif self.variant == "autoint":
            E_stack = cache["E_stack"]
            Q, K, V = cache["Q"], cache["K"], cache["V"]
            A = cache["A"]
            dH = np.broadcast_to(
                dz[:, None, None] * self.attn_u_[None, None, :],
                (n, m, d),
            ).copy()
            grads["au"] = cache["g"].T @ dz
            dO = dH
            dE = dH.copy()
            dA = dO @ V.transpose(0, 2, 1)
            dV = A.transpose(0, 2, 1) @ dO
            dS = A * (dA - np.sum(dA * A, axis=-1, keepdims=True))
            scale = 1.0 / np.sqrt(d)
            dQ = (dS @ K) * scale
            dK = (dS.transpose(0, 2, 1) @ Q) * scale
            E2 = E_stack.reshape(-1, d)
            dQ2 = dQ.reshape(-1, d)
            dK2 = dK.reshape(-1, d)
            dV2 = dV.reshape(-1, d)
            grads["Wq"] = E2.T @ dQ2
            grads["Wk"] = E2.T @ dK2
            grads["Wv"] = E2.T @ dV2
            dE += (dQ2 @ self.Wq_.T).reshape(n, m, d)
            dE += (dK2 @ self.Wk_.T).reshape(n, m, d)
            dE += (dV2 @ self.Wv_.T).reshape(n, m, d)
            dx0 += dE.reshape(n, m * d)
        for f in range(m):
            lo, hi = f * d, (f + 1) * d
            np.add.at(grads[f"E{f}"], X[:, f], dx0[:, lo:hi])
        return grads

    def _loss_only(self, X: np.ndarray, y: np.ndarray) -> float:
        logits, _ = self._forward(X)
        p = np.clip(_sigmoid(logits), 1e-12, 1.0 - 1e-12)
        bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        penalty = 0.0
        params = self._param_dict()
        for key in self._decay_keys():
            penalty += 0.5 * self.reg * float(np.sum(params[key] ** 2))
        return float(bce + penalty)

    def _adam_step(self, grads: dict[str, np.ndarray]) -> None:
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        decay = self._decay_keys()
        params = self._param_dict()
        for key, param in params.items():
            g = grads[key]
            if key in decay:
                g = g + self.reg * param
            m = self._m[key]
            v = self._v[key]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * g * g
            m_hat = m / (1.0 - beta1**self._t)
            v_hat = v / (1.0 - beta2**self._t)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def _check_fitted(self) -> None:
        if self.E_ is None:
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
        logits, _ = self._forward(X)
        return _sigmoid(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def n_parameters(self) -> int:
        self._check_fitted()
        m, d = len(self.field_sizes_), self.n_factors
        total = 1 + sum(self.field_sizes_) + d * sum(self.field_sizes_)
        total += m * d * self.hidden + self.hidden
        total += self.hidden + 1
        if self.variant == "dcn":
            total += m * d
            total += self.n_cross_layers * (m * d + 1)
        if self.variant == "autoint":
            total += 3 * d * d + d
        return int(total)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _make_data(
    seed: int = 0, n: int = 8000, n_fields: int = 6, categories: int = 8
):
    rng = np.random.default_rng(seed)
    rank = 4
    E_true = rng.normal(scale=0.45, size=(n_fields, categories, rank))
    w_true = rng.normal(scale=0.3, size=(n_fields, categories))
    a0 = rng.normal(size=rank)
    a1 = rng.normal(size=rank)
    X = rng.integers(0, categories, size=(n, n_fields))
    score = np.zeros(n)
    for f in range(n_fields):
        score += w_true[f][X[:, f]]
    for f in range(n_fields):
        for h in range(f + 1, n_fields):
            score += 0.8 * np.sum(
                E_true[f][X[:, f]] * E_true[h][X[:, h]], axis=1
            )
    left = E_true[0][X[:, 0]] @ a0
    right = E_true[1][X[:, 1]] @ a1
    score += 1.5 * left * right
    prob = _sigmoid(score)
    y = (rng.random(n) < prob).astype(float)
    order = rng.permutation(n)
    cut = int(round(0.75 * n))
    sizes = [categories] * n_fields
    return X[order[:cut]], y[order[:cut]], X[order[cut:]], y[order[cut:]], sizes


def _gradient_check(model: DeepCTR, X: np.ndarray, y: np.ndarray) -> int:
    _, cache = model._forward(X)
    grads = model._backward(cache, y)
    params = model._param_dict()
    keys = ["E0", "W1", "w2"]
    if model.variant == "dcn":
        keys += ["cw0", "u"]
    elif model.variant == "autoint":
        keys += ["Wq", "au"]
    checked = 0
    eps = 1e-6
    for key in keys:
        flat = params[key].reshape(-1)
        grad = grads[key].reshape(-1)
        for index in range(min(2, flat.size)):
            old = flat[index]
            flat[index] = old + eps
            plus = model._loss_only(X, y)
            flat[index] = old - eps
            minus = model._loss_only(X, y)
            flat[index] = old
            numeric = (plus - minus) / (2.0 * eps)
            analytic = grad[index] + model.reg * old
            assert np.isclose(analytic, numeric, atol=1e-6), (key, index)
            checked += 1
    return checked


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
        model = DeepCTR(
            variant=variant,
            n_factors=4,
            hidden=24,
            n_cross_layers=2,
            n_epochs=150,
            learning_rate=0.005,
            reg=1e-3,
            seed=0,
        ).fit(X_train, y_train, sizes)
        models[variant] = model
        test_loss = model._loss_only(X_test, y_test)
        accuracy = float(np.mean(model.predict(X_test) == y_test))
        print(
            f"  {variant:10s} train {model.loss_[-1]:.4f}  test {test_loss:.4f}"
            f"  acc {accuracy:.3f}  parameters {model.n_parameters():5d}"
        )
        assert test_loss < baseline - 0.07, variant

    tiny_X, tiny_y, _, _, tiny_sizes = _make_data(seed=3, n=60)
    tiny_X, tiny_y = tiny_X[:40], tiny_y[:40]
    checked = 0
    for variant in VARIANTS:
        small = DeepCTR(
            variant=variant,
            n_factors=3,
            hidden=5,
            n_cross_layers=2,
            n_epochs=1,
            learning_rate=0.01,
            reg=1e-3,
            seed=0,
        ).fit(tiny_X, tiny_y, tiny_sizes)
        checked += _gradient_check(small, tiny_X, tiny_y)

    gap = np.abs(
        models["deepfm"].predict_proba(X_test)
        - models["wide_deep"].predict_proba(X_test)
    )
    assert float(np.mean(gap)) > 0.001

    again = DeepCTR(
        variant="deepfm",
        n_factors=4,
        hidden=24,
        n_epochs=150,
        learning_rate=0.005,
        reg=1e-3,
        seed=0,
    ).fit(X_train, y_train, sizes)
    assert np.array_equal(
        models["deepfm"].predict_proba(X_test), again.predict_proba(X_test)
    )
    other = DeepCTR(
        variant="deepfm",
        n_factors=4,
        hidden=24,
        n_epochs=150,
        learning_rate=0.005,
        reg=1e-3,
        seed=1,
    ).fit(X_train, y_train, sizes)
    assert not np.allclose(
        models["deepfm"].predict_proba(X_test), other.predict_proba(X_test)
    )

    bad_X = X_train.copy()
    bad_X[0, 0] = sizes[0]
    bad_y = y_train.copy()
    bad_y[0] = 0.5
    refused = 0
    bad_calls = [
        lambda: DeepCTR(variant="fm"),
        lambda: DeepCTR(n_factors=0),
        lambda: DeepCTR(hidden=0),
        lambda: DeepCTR(n_cross_layers=0),
        lambda: DeepCTR(n_epochs=0),
        lambda: DeepCTR(learning_rate=0.0),
        lambda: DeepCTR(reg=-1.0),
        lambda: DeepCTR().fit(X_train[:, :-1], y_train, sizes),
        lambda: DeepCTR().fit(X_train, y_train, sizes[:-1]),
        lambda: DeepCTR().fit(bad_X, y_train, sizes),
        lambda: DeepCTR().fit(X_train, bad_y, sizes),
        lambda: DeepCTR().predict_proba(X_test),
        lambda: models["deepfm"].predict_proba(X_test[:, :-1]),
        lambda: models["deepfm"].predict_proba(bad_X),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print(f"  gradient checks: {checked}")
    print("  deterministic fit: True")
    print("  seed changes weights: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("deepfm demo passed")


if __name__ == "__main__":
    main()
