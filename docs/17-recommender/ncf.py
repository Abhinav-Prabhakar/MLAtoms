"""Neural collaborative filtering — learned interaction functions.

Chapter:   17-recommender
Companion: ncf.md
Tier 3 · 3 variants: gmf, mlp, neumf
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("gmf", "mlp", "neumf")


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


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class NCF:
    """Neural collaborative filtering over user and item embeddings.

    Parameters
    ----------
    variant : {"gmf", "mlp", "neumf"}
        `gmf` scores the elementwise product of the embeddings, `mlp` pushes
        their concatenation through ReLU layers, and `neumf` fuses both.
    factors : int, default 4
        Embedding dimension.
    hidden : tuple of int, default (16, 8)
        Widths of the MLP tower, used by `mlp` and `neumf`.
    epochs : int, default 20
        Passes over the training triples.
    batch_size : int, default 256
        Mini-batch size.
    learning_rate : float, default 0.008
        Adam step size.
    reg : float, default 2e-4
        L2 penalty on embeddings and weight matrices.
    seed : int, default 0
        Seed for initialisation and shuffling.

    `fit(users, items, labels, n_users, n_items)` takes integer ids and binary
    labels. `predict_proba(users, items)` returns one probability per pair.
    `scores(user)` returns the logit of every item for one user.
    """

    def __init__(
        self,
        variant: str = "neumf",
        *,
        factors: int = 4,
        hidden: tuple[int, ...] = (16, 8),
        epochs: int = 20,
        batch_size: int = 256,
        learning_rate: float = 0.008,
        reg: float = 2e-4,
        seed: int = 0,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        try:
            widths = tuple(hidden)
        except TypeError as error:
            raise ValueError("hidden must be a tuple of widths") from error
        if not widths:
            raise ValueError("hidden must contain at least one width")
        self.hidden = tuple(_positive_int(w, "hidden width") for w in widths)
        self.epochs = _positive_int(epochs, "epochs")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.learning_rate = _positive_float(learning_rate, "learning_rate")
        self.reg = _non_negative_float(reg, "reg")
        self.seed = _non_negative_int(seed, "seed")
        self.n_users_: int | None = None
        self.n_items_: int | None = None
        self.loss_: list[float] = []

    def _validate(
        self,
        users: np.ndarray,
        items: np.ndarray,
        labels: np.ndarray,
        n_users: int,
        n_items: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        n_users = _positive_int(n_users, "n_users")
        n_items = _positive_int(n_items, "n_items")
        users = np.asarray(users)
        items = np.asarray(items)
        labels = np.asarray(labels, dtype=float)
        if users.ndim != 1 or items.ndim != 1:
            raise ValueError("users and items must be one-dimensional")
        if len(users) == 0:
            raise ValueError("at least one interaction is required")
        if len(users) != len(items) or len(users) != len(labels):
            raise ValueError("users, items and labels must have equal length")
        if not np.issubdtype(users.dtype, np.integer):
            raise ValueError("users must contain integer ids")
        if not np.issubdtype(items.dtype, np.integer):
            raise ValueError("items must contain integer ids")
        users = users.astype(int)
        items = items.astype(int)
        if np.any(users < 0) or np.any(users >= n_users):
            raise ValueError("a user id is outside the fitted range")
        if np.any(items < 0) or np.any(items >= n_items):
            raise ValueError("an item id is outside the fitted range")
        if not np.all((labels == 0.0) | (labels == 1.0)):
            raise ValueError("labels must contain only zeros and ones")
        return users, items, labels, n_users, n_items

    def fit(
        self,
        users: np.ndarray,
        items: np.ndarray,
        labels: np.ndarray,
        n_users: int,
        n_items: int,
    ) -> NCF:
        users, items, labels, n_users, n_items = self._validate(
            users, items, labels, n_users, n_items
        )
        self.n_users_, self.n_items_ = n_users, n_items
        d = self.factors
        rng = np.random.default_rng(self.seed)
        if self.variant == "neumf":
            self.Ug_ = rng.normal(0.0, 0.1, (n_users, d))
            self.Vg_ = rng.normal(0.0, 0.1, (n_items, d))
            self.Um_ = rng.normal(0.0, 0.1, (n_users, d))
            self.Vm_ = rng.normal(0.0, 0.1, (n_items, d))
        else:
            self.U_ = rng.normal(0.0, 0.1, (n_users, d))
            self.V_ = rng.normal(0.0, 0.1, (n_items, d))
        self.b_ = np.zeros(())
        if self.variant == "gmf":
            self.wg_ = np.ones(d)
        if self.variant in ("mlp", "neumf"):
            fan_in = 2 * d
            self.W_ = []
            self.bh_ = []
            for width in self.hidden:
                self.W_.append(
                    rng.normal(scale=np.sqrt(2.0 / fan_in), size=(fan_in, width))
                )
                self.bh_.append(np.zeros(width))
                fan_in = width
            if self.variant == "mlp":
                self.w_out_ = rng.normal(scale=1.0 / np.sqrt(fan_in), size=fan_in)
            else:
                self.wf_ = rng.normal(
                    scale=1.0 / np.sqrt(d + fan_in), size=d + fan_in
                )
        self.loss_ = []
        params = self._param_dict()
        self._m = {key: np.zeros_like(value) for key, value in params.items()}
        self._v = {key: np.zeros_like(value) for key, value in params.items()}
        self._t = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(users))
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                logits, cache = self._forward(users[batch], items[batch])
                total += float(np.sum(self._bce(logits, labels[batch])))
                grads = self._backward(cache, labels[batch])
                self._adam_step(grads)
            self.loss_.append(total / len(users))
        return self

    def _param_dict(self) -> dict[str, np.ndarray]:
        if self.variant == "neumf":
            params: dict[str, np.ndarray] = {
                "Ug": self.Ug_,
                "Vg": self.Vg_,
                "Um": self.Um_,
                "Vm": self.Vm_,
                "b": self.b_,
            }
        else:
            params = {"U": self.U_, "V": self.V_, "b": self.b_}
        if self.variant == "gmf":
            params["wg"] = self.wg_
        if self.variant in ("mlp", "neumf"):
            for layer in range(len(self.W_)):
                params[f"W{layer}"] = self.W_[layer]
                params[f"bh{layer}"] = self.bh_[layer]
            if self.variant == "mlp":
                params["w_out"] = self.w_out_
            else:
                params["wf"] = self.wf_
        return params

    def _decay_keys(self) -> set[str]:
        keys = {"Ug", "Vg", "Um", "Vm"} if self.variant == "neumf" else {"U", "V"}
        if self.variant == "gmf":
            keys.add("wg")
        if self.variant in ("mlp", "neumf"):
            keys.update(f"W{layer}" for layer in range(len(self.W_)))
            keys.add("w_out" if self.variant == "mlp" else "wf")
        return keys

    def _forward(
        self, users: np.ndarray, items: np.ndarray
    ) -> tuple[np.ndarray, dict]:
        cache: dict = {"users": users, "items": items}
        logits = np.full(len(users), float(self.b_))
        if self.variant == "neumf":
            Pg, Qg = self.Ug_[users], self.Vg_[items]
            Pm, Qm = self.Um_[users], self.Vm_[items]
            cache.update({"Pg": Pg, "Qg": Qg, "Pm": Pm, "Qm": Qm})
        else:
            P, Q = self.U_[users], self.V_[items]
            cache.update({"P": P, "Q": Q})
        if self.variant in ("gmf", "neumf"):
            g = Pg * Qg if self.variant == "neumf" else P * Q
            cache["g"] = g
            if self.variant == "gmf":
                logits = logits + g @ self.wg_
        if self.variant in ("mlp", "neumf"):
            if self.variant == "neumf":
                h = np.concatenate([Pm, Qm], axis=1)
            else:
                h = np.concatenate([P, Q], axis=1)
            h_list = [h]
            a_list = []
            for W, bh in zip(self.W_, self.bh_, strict=False):
                a = h @ W + bh
                h = np.maximum(a, 0.0)
                a_list.append(a)
                h_list.append(h)
            cache["h_list"] = h_list
            cache["a_list"] = a_list
            if self.variant == "mlp":
                logits = logits + h @ self.w_out_
            else:
                f = np.concatenate([cache["g"], h], axis=1)
                cache["f"] = f
                logits = logits + f @ self.wf_
        cache["logits"] = logits
        return logits, cache

    def _mlp_backward(
        self, cache: dict, dh: np.ndarray, grads: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        h_list = cache["h_list"]
        a_list = cache["a_list"]
        for layer in reversed(range(len(self.W_))):
            da = dh * (a_list[layer] > 0.0)
            grads[f"W{layer}"] = h_list[layer].T @ da
            grads[f"bh{layer}"] = np.sum(da, axis=0)
            dh = da @ self.W_[layer].T
        d = self.factors
        return dh[:, :d], dh[:, d:]

    def _backward(self, cache: dict, labels: np.ndarray) -> dict[str, np.ndarray]:
        params = self._param_dict()
        grads = {key: np.zeros_like(value) for key, value in params.items()}
        p = _sigmoid(cache["logits"])
        dz = (p - labels) / len(labels)
        grads["b"] = np.array(float(np.sum(dz)))
        if self.variant == "gmf":
            grads["wg"] = cache["g"].T @ dz
            dg = dz[:, None] * self.wg_
            dP = dg * cache["Q"]
            dQ = dg * cache["P"]
            np.add.at(grads["U"], cache["users"], dP)
            np.add.at(grads["V"], cache["items"], dQ)
        elif self.variant == "mlp":
            grads["w_out"] = cache["h_list"][-1].T @ dz
            dh = dz[:, None] * self.w_out_
            dP, dQ = self._mlp_backward(cache, dh, grads)
            np.add.at(grads["U"], cache["users"], dP)
            np.add.at(grads["V"], cache["items"], dQ)
        else:
            grads["wf"] = cache["f"].T @ dz
            df = dz[:, None] * self.wf_
            dg = df[:, : self.factors]
            dh = df[:, self.factors :]
            dPg = dg * cache["Qg"]
            dQg = dg * cache["Pg"]
            dPm, dQm = self._mlp_backward(cache, dh, grads)
            np.add.at(grads["Ug"], cache["users"], dPg)
            np.add.at(grads["Vg"], cache["items"], dQg)
            np.add.at(grads["Um"], cache["users"], dPm)
            np.add.at(grads["Vm"], cache["items"], dQm)
        return grads

    @staticmethod
    def _bce(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return np.logaddexp(0.0, logits) - labels * logits

    def _loss_only(
        self, users: np.ndarray, items: np.ndarray, labels: np.ndarray
    ) -> float:
        logits, _ = self._forward(users, items)
        loss = float(np.mean(self._bce(logits, labels)))
        params = self._param_dict()
        for key in self._decay_keys():
            loss += 0.5 * self.reg * float(np.sum(params[key] ** 2))
        return loss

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
        if self.n_users_ is None:
            raise RuntimeError("call fit before scoring")

    def _check_ids(
        self, users: np.ndarray, items: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        users = np.asarray(users)
        items = np.asarray(items)
        if users.ndim != 1 or items.ndim != 1 or len(users) != len(items):
            raise ValueError("users and items must be one-dimensional and aligned")
        if not np.issubdtype(users.dtype, np.integer):
            raise ValueError("users must contain integer ids")
        if not np.issubdtype(items.dtype, np.integer):
            raise ValueError("items must contain integer ids")
        users = users.astype(int)
        items = items.astype(int)
        if np.any(users < 0) or np.any(users >= self.n_users_):
            raise ValueError("a user id is outside the fitted range")
        if np.any(items < 0) or np.any(items >= self.n_items_):
            raise ValueError("an item id is outside the fitted range")
        return users, items

    def predict_proba(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users, items = self._check_ids(users, items)
        logits, _ = self._forward(users, items)
        return _sigmoid(logits)

    def scores(self, user: int) -> np.ndarray:
        """Return the logit of every item for one user."""
        self._check_fitted()
        if not isinstance(user, (int, np.integer)) or isinstance(user, bool):
            raise ValueError("user must be an integer")
        if user < 0 or user >= self.n_users_:
            raise ValueError("user is outside the fitted range")
        items = np.arange(self.n_items_)
        users = np.full(self.n_items_, int(user))
        logits, _ = self._forward(users, items)
        return logits

    def n_parameters(self) -> int:
        self._check_fitted()
        d = self.factors
        copies = 2 if self.variant == "neumf" else 1
        total = copies * d * (self.n_users_ + self.n_items_) + 1
        if self.variant == "gmf":
            total += d
        if self.variant in ("mlp", "neumf"):
            fan_in = 2 * d
            for width in self.hidden:
                total += fan_in * width + width
                fan_in = width
            total += fan_in if self.variant == "mlp" else d + fan_in
        return int(total)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _make_data(
    seed: int = 0,
    n_users: int = 400,
    n_items: int = 100,
    per_user: int = 12,
    n_genres: int = 5,
) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    rank = 4
    U_true = rng.normal(size=(n_users, rank))
    V_true = rng.normal(size=(n_items, rank))
    bias = rng.normal(scale=0.3, size=n_items)
    user_genre = rng.integers(0, n_genres, size=n_users)
    item_genre = np.arange(n_items) % n_genres
    genre_match = (user_genre[:, None] == item_genre[None, :]).astype(float)
    scores = 0.8 * U_true @ V_true.T + 0.7 * genre_match + 0.3 * bias

    observed: list[list[int]] = []
    for user in range(n_users):
        p = np.exp(2.0 * (scores[user] - scores[user].max()))
        p /= p.sum()
        chosen = rng.choice(n_items, size=per_user, replace=False, p=p)
        observed.append(sorted(int(item) for item in chosen))

    train_pos: list[list[int]] = []
    test_pos: list[list[int]] = []
    for items in observed:
        order = rng.permutation(len(items))
        cut = int(round(0.75 * len(items)))
        train_pos.append(sorted(items[i] for i in order[:cut]))
        test_pos.append(sorted(items[i] for i in order[cut:]))

    full_seen = [set(items) for items in observed]
    train_seen = [set(items) for items in train_pos]

    def sample(ratio: int, seen: list[set[int]], pos: list[list[int]]):
        us, its, ys = [], [], []
        for user in range(n_users):
            pool = np.array(
                [item for item in range(n_items) if item not in seen[user]]
            )
            for item in pos[user]:
                us.append(user)
                its.append(item)
                ys.append(1.0)
                picks = rng.choice(pool, size=ratio, replace=False)
                for negative in np.atleast_1d(picks):
                    us.append(user)
                    its.append(int(negative))
                    ys.append(0.0)
        return np.asarray(us), np.asarray(its), np.asarray(ys)

    train = sample(3, train_seen, train_pos)
    test = sample(3, full_seen, test_pos)
    order = rng.permutation(len(train[0]))
    train = tuple(array[order] for array in train)
    order = rng.permutation(len(test[0]))
    test = tuple(array[order] for array in test)
    return train, test, train_pos, test_pos, train_seen, n_users, n_items


def _evaluate(
    model: NCF,
    test_pos: list[list[int]],
    train_seen: list[set[int]],
    k: int = 10,
) -> tuple[float, float]:
    hits = 0
    ndcg = 0.0
    idcg = 0.0
    for user, positives in enumerate(test_pos):
        scores = model.scores(user)
        scores[list(train_seen[user])] = -np.inf
        order = np.argsort(-scores)[:k]
        ranks = [rank for rank, item in enumerate(order) if item in positives]
        hits += 1 if ranks else 0
        ndcg += sum(1.0 / np.log2(rank + 2) for rank in ranks)
        idcg += sum(
            1.0 / np.log2(rank + 2) for rank in range(min(len(positives), k))
        )
    return hits / len(test_pos), ndcg / idcg


def _popularity(
    test_pos: list[list[int]], train_seen: list[set[int]], n_items: int
) -> tuple[float, float]:
    counts = np.zeros(n_items)
    for seen in train_seen:
        counts[list(seen)] += 1.0
    hits = 0
    ndcg = 0.0
    idcg = 0.0
    for user, positives in enumerate(test_pos):
        scores = counts.copy()
        scores[list(train_seen[user])] = -np.inf
        order = np.argsort(-scores)[:10]
        ranks = [rank for rank, item in enumerate(order) if item in positives]
        hits += 1 if ranks else 0
        ndcg += sum(1.0 / np.log2(rank + 2) for rank in ranks)
        idcg += sum(
            1.0 / np.log2(rank + 2) for rank in range(min(len(positives), 10))
        )
    return hits / len(test_pos), ndcg / idcg


def _gradient_check(
    model: NCF, users: np.ndarray, items: np.ndarray, labels: np.ndarray
) -> int:
    _, cache = model._forward(users, items)
    grads = model._backward(cache, labels)
    params = model._param_dict()
    if model.variant == "gmf":
        keys = ["U", "V", "wg"]
    elif model.variant == "mlp":
        keys = ["U", "V", "W0", "w_out"]
    else:
        keys = ["Ug", "Vg", "Um", "W0", "wf"]
    checked = 0
    eps = 1e-6
    for key in keys:
        flat = params[key].reshape(-1)
        grad = grads[key].reshape(-1)
        for index in range(min(2, flat.size)):
            old = flat[index]
            flat[index] = old + eps
            plus = model._loss_only(users, items, labels)
            flat[index] = old - eps
            minus = model._loss_only(users, items, labels)
            flat[index] = old
            numeric = (plus - minus) / (2.0 * eps)
            analytic = grad[index] + model.reg * old
            assert np.isclose(analytic, numeric, atol=1e-6), (key, index)
            checked += 1
    return checked


def main() -> None:
    train, test, train_pos, test_pos, train_seen, n_users, n_items = _make_data()
    train_users, train_items, train_labels = train
    test_users, test_items, test_labels = test

    print("== data ==")
    print(f"  {n_users} users, {n_items} items")
    print(f"  {len(train_labels)} train pairs, {len(test_labels)} test pairs")
    print(f"  train positives {int(np.sum(train_labels))}")

    base_hr, base_ndcg = _popularity(test_pos, train_seen, n_items)
    print(f"  popularity HR@10 {base_hr:.3f}  NDCG@10 {base_ndcg:.3f}")

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = NCF(variant=variant).fit(
            train_users, train_items, train_labels, n_users, n_items
        )
        models[variant] = model
        test_loss = model._loss_only(test_users, test_items, test_labels)
        hr, ndcg = _evaluate(model, test_pos, train_seen)
        print(
            f"  {variant:6s} train {model.loss_[-1]:.4f}  test {test_loss:.4f}"
            f"  HR@10 {hr:.3f}  NDCG@10 {ndcg:.3f}"
            f"  params {model.n_parameters():5d}"
        )
        assert test_loss < 0.69, variant
        assert hr > base_hr + 0.05, variant

    tiny = _make_data(seed=5, n_users=20, n_items=12, per_user=5)
    tiny_train, _, _, _, _, tiny_users, tiny_items = tiny
    tu, ti, ty = tiny_train
    checked = 0
    for variant in VARIANTS:
        small = NCF(
            variant=variant,
            factors=3,
            hidden=(5,),
            epochs=1,
            batch_size=16,
            learning_rate=0.01,
            reg=1e-3,
            seed=0,
        ).fit(tu, ti, ty, tiny_users, tiny_items)
        checked += _gradient_check(small, tu[:8], ti[:8], ty[:8])

    again = NCF(variant="neumf", seed=0).fit(
        train_users, train_items, train_labels, n_users, n_items
    )
    assert np.array_equal(
        models["neumf"].predict_proba(test_users[:50], test_items[:50]),
        again.predict_proba(test_users[:50], test_items[:50]),
    )
    other = NCF(variant="neumf", seed=1).fit(
        train_users, train_items, train_labels, n_users, n_items
    )
    assert not np.allclose(
        models["neumf"].predict_proba(test_users[:50], test_items[:50]),
        other.predict_proba(test_users[:50], test_items[:50]),
    )

    bad_users = train_users.copy()
    bad_users[0] = n_users
    bad_items = train_items.copy()
    bad_items[0] = -1
    bad_labels = train_labels.copy()
    bad_labels[0] = 0.5
    refused = 0
    bad_calls = [
        lambda: NCF(variant="mf"),
        lambda: NCF(factors=0),
        lambda: NCF(hidden=()),
        lambda: NCF(hidden=(0,)),
        lambda: NCF(epochs=0),
        lambda: NCF(batch_size=0),
        lambda: NCF(learning_rate=0.0),
        lambda: NCF(reg=-1.0),
        lambda: NCF().fit(train_users, train_items, train_labels, 0, n_items),
        lambda: NCF().fit(
            train_users, train_items, train_labels[:-1], n_users, n_items
        ),
        lambda: NCF().fit(bad_users, train_items, train_labels, n_users, n_items),
        lambda: NCF().fit(train_users, bad_items, train_labels, n_users, n_items),
        lambda: NCF().fit(train_users, train_items, bad_labels, n_users, n_items),
        lambda: NCF().predict_proba(train_users, train_items),
        lambda: models["neumf"].predict_proba(
            bad_users, test_items[: len(bad_users)]
        ),
        lambda: models["neumf"].scores(n_users),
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
    print("ncf demo passed")


if __name__ == "__main__":
    main()
