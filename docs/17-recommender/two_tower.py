"""Two-tower retrieval — dual encoders, negative sampling and ANN serving.

Chapter:   17-recommender
Companion: two_tower.md
Tier 2 · 4 variants: dual_encoder, in_batch_negatives, hard_negatives,
ann_serve
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("dual_encoder", "in_batch_negatives", "hard_negatives",
            "ann_serve")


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


def _check_features(features, rows: int, name: str) -> np.ndarray:
    try:
        array = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric matrix") from error
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if array.shape[0] != rows:
        raise ValueError(f"{name} must have one row per entity")
    if array.shape[1] < 1:
        raise ValueError(f"{name} must have at least one column")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _check_id(value, size: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0 or value >= size:
        raise ValueError(f"{name} is outside the fitted matrix")
    return int(value)


class TwoTower:
    """Dual-encoder retrieval model trained with a softmax over negatives.

    Parameters
    ----------
    variant : {"dual_encoder", "in_batch_negatives", "hard_negatives",
               "ann_serve"}
        `dual_encoder` uses random negatives, `in_batch_negatives` reuses the
        other batch positives, `hard_negatives` mines the current model's top
        non-interacted items, and `ann_serve` trains like the in-batch variant
        and additionally builds a random-hyperplane LSH index for serving.
    factors : int, default 8
        Output embedding size of each tower.
    hidden : int, default 16
        Hidden width of the tanh layer in each tower.
    epochs : int, default 60
        Number of passes over the training positives.
    learning_rate : float, default 0.1
        SGD step size.
    negatives : int, default 4
        Negative samples per positive for the sampled-softmax variants.
    temperature : float, default 0.1
        Scale applied to the cosine logits.
    regularization : float, default 0.0001
        Weight decay on the tower matrices.
    tables : int, default 8
        Number of hash tables in the LSH index.
    bits : int, default 6
        Number of hyperplanes per table.
    seed : int, default 0
        Seed for initialisation, sampling and the hash functions.
    """

    def __init__(self, variant: str = "dual_encoder", *, factors: int = 8,
                 hidden: int = 16, epochs: int = 60,
                 learning_rate: float = 0.1, negatives: int = 4,
                 temperature: float = 0.1,
                 regularization: float = 0.0001, tables: int = 8,
                 bits: int = 6, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        self.hidden = _positive_int(hidden, "hidden")
        self.epochs = _positive_int(epochs, "epochs")
        self.learning_rate = _positive_float(
            learning_rate, "learning_rate")
        self.negatives = _positive_int(negatives, "negatives")
        self.temperature = _positive_float(temperature, "temperature")
        self.regularization = _non_negative_float(
            regularization, "regularization")
        self.tables = _positive_int(tables, "tables")
        self.bits = _positive_int(bits, "bits")
        self.seed = _non_negative_int(seed, "seed")
        self.fitted_ = False
        self.n_users_: int | None = None
        self.n_items_: int | None = None
        self.user_features_: np.ndarray | None = None
        self.item_features_: np.ndarray | None = None
        self.observed_: np.ndarray | None = None
        self.user_W1_: np.ndarray | None = None
        self.user_b1_: np.ndarray | None = None
        self.user_W2_: np.ndarray | None = None
        self.user_b2_: np.ndarray | None = None
        self.item_W1_: np.ndarray | None = None
        self.item_b1_: np.ndarray | None = None
        self.item_W2_: np.ndarray | None = None
        self.item_b2_: np.ndarray | None = None
        self.loss_: list[float] = []
        self.index_: list[dict] | None = None
        self.planes_: np.ndarray | None = None

    def fit(self, R, user_features=None, item_features=None) -> TwoTower:
        """Fit both towers on observed interactions.

        Parameters
        ----------
        R : (n_users, n_items) array
            Non-negative interactions; zero marks an unobserved pair.
        user_features : (n_users, d_u) array, optional
            Side features concatenated after the user one-hot block.
        item_features : (n_items, d_i) array, optional
            Side features concatenated after the item one-hot block.
        """
        array = _check_interactions(R)
        self.n_users_, self.n_items_ = array.shape
        self.observed_ = array > 0.0
        user_side = np.zeros((self.n_users_, 0))
        item_side = np.zeros((self.n_items_, 0))
        if user_features is not None:
            user_side = _check_features(
                user_features, self.n_users_, "user_features")
        if item_features is not None:
            item_side = _check_features(
                item_features, self.n_items_, "item_features")
        self.user_features_ = np.hstack(
            [np.eye(self.n_users_), user_side])
        self.item_features_ = np.hstack(
            [np.eye(self.n_items_), item_side])
        self._initialise()
        self.loss_ = []
        rng = np.random.default_rng(self.seed)

        for _ in range(self.epochs):
            if self.variant in ("in_batch_negatives", "ann_serve"):
                loss = self._step_in_batch(rng)
            else:
                loss = self._step_sampled(
                    rng, hard=self.variant == "hard_negatives")
            self.loss_.append(loss)

        if self.variant == "ann_serve":
            self._build_index()
        self.fitted_ = True
        return self

    def _initialise(self) -> None:
        rng = np.random.default_rng(self.seed)
        user_input = self.user_features_.shape[1]
        item_input = self.item_features_.shape[1]
        scale_u = 1.0 / np.sqrt(user_input)
        scale_i = 1.0 / np.sqrt(item_input)
        hidden = self.hidden
        factors = self.factors
        self.user_W1_ = rng.normal(0.0, scale_u, (user_input, hidden))
        self.user_b1_ = np.zeros(hidden)
        self.user_W2_ = rng.normal(0.0, 0.1, (hidden, factors))
        self.user_b2_ = np.zeros(factors)
        self.item_W1_ = rng.normal(0.0, scale_i, (item_input, hidden))
        self.item_b1_ = np.zeros(hidden)
        self.item_W2_ = rng.normal(0.0, 0.1, (hidden, factors))
        self.item_b2_ = np.zeros(factors)

    def _forward(self, features: np.ndarray, W1, b1, W2, b2):
        hidden = np.tanh(features @ W1 + b1)
        raw = hidden @ W2 + b2
        norm = np.linalg.norm(raw, axis=1, keepdims=True)
        norm = np.maximum(norm, 1e-12)
        return hidden, raw / norm, norm

    def _backward(self, features: np.ndarray, hidden: np.ndarray,
                  embedding: np.ndarray, norm: np.ndarray,
                  gradient: np.ndarray, W2):
        raw_gradient = (gradient - embedding * np.sum(
            gradient * embedding, axis=1, keepdims=True)) / norm
        dW2 = hidden.T @ raw_gradient
        db2 = raw_gradient.sum(axis=0)
        hidden_gradient = (raw_gradient @ W2.T) * (1.0 - hidden ** 2)
        dW1 = features.T @ hidden_gradient
        db1 = hidden_gradient.sum(axis=0)
        return dW1, db1, dW2, db2

    def _embeddings(self):
        user_hidden, user_embedding, user_norm = self._forward(
            self.user_features_, self.user_W1_, self.user_b1_,
            self.user_W2_, self.user_b2_)
        item_hidden, item_embedding, item_norm = self._forward(
            self.item_features_, self.item_W1_, self.item_b1_,
            self.item_W2_, self.item_b2_)
        return (user_hidden, user_embedding, user_norm,
                item_hidden, item_embedding, item_norm)

    def _apply_user(self, dW1, db1, dW2, db2) -> None:
        rate = self.learning_rate
        decay = self.regularization
        self.user_W1_ -= rate * (dW1 + decay * self.user_W1_)
        self.user_b1_ -= rate * db1
        self.user_W2_ -= rate * (dW2 + decay * self.user_W2_)
        self.user_b2_ -= rate * db2

    def _apply_item(self, dW1, db1, dW2, db2) -> None:
        rate = self.learning_rate
        decay = self.regularization
        self.item_W1_ -= rate * (dW1 + decay * self.item_W1_)
        self.item_b1_ -= rate * db1
        self.item_W2_ -= rate * (dW2 + decay * self.item_W2_)
        self.item_b2_ -= rate * db2

    def _random_negatives(self, rng, positives):
        chosen = np.empty((len(positives), self.negatives), dtype=int)
        for row, (user, _) in enumerate(positives):
            pool = np.flatnonzero(~self.observed_[user])
            if len(pool) == 0:
                raise ValueError("a user has no non-interacted items")
            replace = len(pool) < self.negatives
            chosen[row] = rng.choice(pool, self.negatives, replace=replace)
        return chosen

    def _step_sampled(self, rng, hard: bool) -> float:
        positives = np.argwhere(self.observed_)
        (user_hidden, user_embedding, user_norm,
         item_hidden, item_embedding, item_norm) = self._embeddings()
        if hard:
            scores = user_embedding @ item_embedding.T
            negatives = np.empty((len(positives), self.negatives), dtype=int)
            for row, (user, _) in enumerate(positives):
                allowed = np.flatnonzero(~self.observed_[user])
                if len(allowed) == 0:
                    raise ValueError("a user has no non-interacted items")
                ranking = allowed[np.argsort(-scores[user, allowed])]
                if len(ranking) >= self.negatives:
                    negatives[row] = ranking[:self.negatives]
                else:
                    negatives[row] = rng.choice(
                        ranking, self.negatives, replace=True)
        else:
            negatives = self._random_negatives(rng, positives)
        candidates = np.column_stack([positives[:, 1], negatives])
        user_vectors = user_embedding[positives[:, 0]]
        item_vectors = item_embedding[candidates]
        logits = np.einsum(
            "bk,bnk->bn", user_vectors, item_vectors) / self.temperature
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        total = exponentials.sum(axis=1, keepdims=True)
        loss = float(np.mean(
            np.log(total[:, 0]) + logits.max(axis=1) - logits[:, 0]))
        gradient = exponentials / total
        gradient[:, 0] -= 1.0
        gradient /= len(positives) * self.temperature

        d_user = np.einsum("bn,bnk->bk", gradient, item_vectors)
        d_item = gradient[:, :, None] * user_vectors[:, None, :]
        user_gradient = np.zeros_like(user_embedding)
        np.add.at(user_gradient, positives[:, 0], d_user)
        item_gradient = np.zeros_like(item_embedding)
        np.add.at(item_gradient, candidates.ravel(),
                  d_item.reshape(-1, self.factors))

        self._apply_user(*self._backward(
            self.user_features_, user_hidden, user_embedding,
            user_norm, user_gradient, self.user_W2_))
        self._apply_item(*self._backward(
            self.item_features_, item_hidden, item_embedding,
            item_norm, item_gradient, self.item_W2_))
        return loss

    def _step_in_batch(self, rng) -> float:
        positives = np.argwhere(self.observed_)
        order = rng.permutation(len(positives))
        used_users: set[int] = set()
        used_items: set[int] = set()
        users: list[int] = []
        items: list[int] = []
        for index in order:
            user, item = int(positives[index, 0]), int(positives[index, 1])
            if user in used_users or item in used_items:
                continue
            used_users.add(user)
            used_items.add(item)
            users.append(user)
            items.append(item)
        if len(users) < 2:
            raise ValueError("the matrix has too few distinct pairs")

        (user_hidden, user_embedding, user_norm,
         item_hidden, item_embedding, item_norm) = self._embeddings()
        user_rows = np.asarray(users)
        item_rows = np.asarray(items)
        batch_users = user_embedding[user_rows]
        batch_items = item_embedding[item_rows]
        logits = batch_users @ batch_items.T / self.temperature
        known = self.observed_[user_rows][:, item_rows]
        known[np.arange(len(users)), np.arange(len(users))] = False
        logits[known] = -np.inf
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        total = exponentials.sum(axis=1, keepdims=True)
        diagonal = np.diag(logits)
        loss = float(np.mean(
            np.log(total[:, 0]) + logits.max(axis=1) - diagonal))
        gradient = exponentials / total
        gradient[np.arange(len(users)), np.arange(len(users))] -= 1.0
        gradient /= len(users) * self.temperature

        d_users = gradient @ batch_items
        d_items = gradient.T @ batch_users
        user_gradient = np.zeros_like(user_embedding)
        item_gradient = np.zeros_like(item_embedding)
        np.add.at(user_gradient, user_rows, d_users)
        np.add.at(item_gradient, item_rows, d_items)

        self._apply_user(*self._backward(
            self.user_features_, user_hidden, user_embedding,
            user_norm, user_gradient, self.user_W2_))
        self._apply_item(*self._backward(
            self.item_features_, item_hidden, item_embedding,
            item_norm, item_gradient, self.item_W2_))
        return loss

    def _build_index(self) -> None:
        rng = np.random.default_rng(self.seed + 1)
        _, embedding, _ = self._forward(
            self.item_features_, self.item_W1_, self.item_b1_,
            self.item_W2_, self.item_b2_)
        self.planes_ = rng.normal(
            0.0, 1.0, (self.tables, self.factors, self.bits))
        self.index_ = []
        powers = 2 ** np.arange(self.bits)
        for table in range(self.tables):
            codes = (embedding @ self.planes_[table] > 0.0).astype(int)
            codes = codes @ powers
            buckets: dict[int, list[int]] = {}
            for item, code in enumerate(codes):
                buckets.setdefault(int(code), []).append(item)
            self.index_.append(buckets)

    def _ann_lookup(self, embedding: np.ndarray, k: int) -> np.ndarray:
        powers = 2 ** np.arange(self.bits)
        found: set[int] = set()
        for table, buckets in enumerate(self.index_):
            code = int((embedding @ self.planes_[table] > 0.0).astype(int)
                       @ powers)
            found.update(buckets.get(code, []))
        if len(found) < k:
            return np.arange(self.n_items_)
        return np.array(sorted(found), dtype=int)

    def _ann_candidates(self, user: int, k: int) -> np.ndarray:
        _, embedding, _ = self._forward(
            self.user_features_[user:user + 1], self.user_W1_,
            self.user_b1_, self.user_W2_, self.user_b2_)
        return self._ann_lookup(embedding[0], k)

    def scores_for_features(self, features) -> np.ndarray:
        """Return an `(n_rows, n_items)` score matrix for arbitrary users.

        The columns must match the fitted user feature layout, so a new user
        can be scored by zeroing the id block and supplying the side features.
        """
        self._require_fitted()
        array = np.asarray(features, dtype=float)
        if array.ndim != 2:
            raise ValueError("features must be two-dimensional")
        if array.shape[1] != self.user_features_.shape[1]:
            raise ValueError("features must match the fitted width")
        if not np.all(np.isfinite(array)):
            raise ValueError("features must be finite")
        _, embedding, _ = self._forward(
            array, self.user_W1_, self.user_b1_,
            self.user_W2_, self.user_b2_)
        _, item_embedding, _ = self._forward(
            self.item_features_, self.item_W1_, self.item_b1_,
            self.item_W2_, self.item_b2_)
        return embedding @ item_embedding.T

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise ValueError("fit must be called before scoring")

    def scores(self, user) -> np.ndarray:
        """Return an `(n_items,)` score vector for one user."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        _, user_embedding, _ = self._forward(
            self.user_features_[user:user + 1], self.user_W1_,
            self.user_b1_, self.user_W2_, self.user_b2_)
        _, item_embedding, _ = self._forward(
            self.item_features_, self.item_W1_, self.item_b1_,
            self.item_W2_, self.item_b2_)
        return (user_embedding @ item_embedding.T)[0]

    def candidates(self, user, k: int = 10) -> np.ndarray:
        """Return the LSH candidate set for one user, or every item."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        k = _positive_int(k, "k")
        if self.index_ is None:
            return np.arange(self.n_items_)
        return self._ann_candidates(user, k)

    def retrieve(self, user, k: int = 10) -> np.ndarray:
        """Return up to `k` items from the ANN index or the full catalogue."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        k = _positive_int(k, "k")
        if self.index_ is None:
            scores = self.scores(user)
            order = np.lexsort((np.arange(self.n_items_), -scores))
            return order[:k]
        candidates = self._ann_candidates(user, k)
        scores = self.scores(user)[candidates]
        order = np.lexsort((candidates, -scores))
        return candidates[order[:k]]

    def recommend(self, user, k: int = 10,
                  exclude_seen: bool = True) -> np.ndarray:
        """Return up to `k` items, best score first; ties by item id."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        k = _positive_int(k, "k")
        scores = self.scores(user)
        if self.index_ is not None:
            candidates = self._ann_candidates(user, k + 1)
            masked = np.full(self.n_items_, -np.inf)
            masked[candidates] = scores[candidates]
        else:
            masked = scores.copy()
        if exclude_seen:
            masked[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(masked))
        order = np.lexsort((eligible, -masked[eligible]))
        return eligible[order[:k]]


def _demo_data():
    """Three genres, held-out test users and one held-out item per user."""
    rng = np.random.default_rng(11)
    genres, per_genre, per_genre_users = 3, 16, 20
    train_users = 15
    n_items = genres * per_genre
    n_users = genres * per_genre_users
    item_genre = np.repeat(np.arange(genres), per_genre)
    user_genre = np.repeat(np.arange(genres), per_genre_users)
    quality = np.concatenate([
        rng.permutation(per_genre) for _ in range(genres)])
    interactions = np.zeros((n_users, n_items))
    for user in range(n_users):
        genre = user_genre[user]
        block = np.arange(genre * per_genre, (genre + 1) * per_genre)
        order = block[np.argsort(-quality[block])]
        chosen = rng.choice(order[:6], size=5, replace=False)
        interactions[user, chosen] = 1.0

    train = np.zeros_like(interactions)
    known = np.zeros_like(interactions)
    held = np.zeros_like(interactions)
    for user in range(n_users):
        genre = user_genre[user]
        offset = user - genre * per_genre_users
        items = np.flatnonzero(interactions[user])
        target = int(rng.choice(items))
        if offset < train_users:
            train[user] = interactions[user]
        else:
            known[user, items] = 1.0
            known[user, target] = 0.0
            held[user, target] = 1.0
    test_users = np.flatnonzero(held.sum(axis=1) > 0)
    test_features = np.concatenate([
        np.zeros((len(test_users), n_users)),
        np.eye(genres)[user_genre[test_users]]], axis=1)
    user_features = np.eye(genres)[user_genre]
    item_features = np.eye(genres)[item_genre]
    return (train, known, held, test_users, test_features,
            user_features, item_features)


def _tower_parameters(width: int, hidden: int, factors: int) -> int:
    return width * hidden + hidden + hidden * factors + factors


def _cold_ranks(model, known, held, test_users, test_features) -> np.ndarray:
    scores = model.scores_for_features(test_features)
    ranks = []
    for row, user in enumerate(test_users):
        row_scores = scores[row].copy()
        row_scores[known[user] > 0] = -np.inf
        target = int(np.argmax(held[user]))
        order = np.lexsort((np.arange(len(row_scores)), -row_scores))
        ranks.append(int(np.flatnonzero(order == target)[0]) + 1)
    return np.asarray(ranks)


def _refusals() -> int:
    data = np.array([[1.0, 0.0], [0.0, 1.0]])
    model = TwoTower(epochs=2, seed=0).fit(data)
    calls = [
        lambda: TwoTower("nope"),
        lambda: TwoTower(factors=0),
        lambda: TwoTower(factors=2.5),
        lambda: TwoTower(hidden=0),
        lambda: TwoTower(epochs=0),
        lambda: TwoTower(learning_rate=0.0),
        lambda: TwoTower(learning_rate="x"),
        lambda: TwoTower(negatives=0),
        lambda: TwoTower(temperature=0.0),
        lambda: TwoTower(regularization=-1.0),
        lambda: TwoTower(tables=0),
        lambda: TwoTower(bits=0),
        lambda: TwoTower(seed=-1),
        lambda: TwoTower().fit(np.zeros(3)),
        lambda: TwoTower().fit(np.zeros((0, 3))),
        lambda: TwoTower().fit(np.zeros((2, 1))),
        lambda: TwoTower().fit(np.zeros((2, 2))),
        lambda: TwoTower(epochs=2).fit(np.ones((2, 2))),
        lambda: TwoTower().fit(np.array([[1.0, np.nan], [0.0, 1.0]])),
        lambda: TwoTower().fit(np.array([[1.0, -1.0], [0.0, 1.0]])),
        lambda: TwoTower().fit(np.zeros((2, 2, 2))),
        lambda: TwoTower().fit(data, user_features=np.ones((3, 1))),
        lambda: TwoTower().fit(data, user_features=np.ones((2, 0))),
        lambda: TwoTower().fit(data, item_features=np.ones(2)),
        lambda: TwoTower().fit(
            data, item_features=np.array([[1.0], [np.nan]])),
        lambda: TwoTower().scores(0),
        lambda: model.scores(-1),
        lambda: model.scores(2),
        lambda: model.scores(0.5),
        lambda: model.retrieve(0, k=0),
        lambda: model.retrieve(0, k=1.5),
        lambda: model.recommend(0, k=0),
        lambda: model.recommend(5),
        lambda: model.candidates(-1),
        lambda: model.scores_for_features(np.ones(2)),
        lambda: model.scores_for_features(np.ones((1, 3))),
        lambda: model.scores_for_features(np.full((1, 2), np.nan)),
    ]
    refused = 0
    for call in calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def main() -> None:
    (train, known, held, test_users, test_features,
     user_features, item_features) = _demo_data()
    print("== data ==")
    print(f"  {train.shape[0]} users, {train.shape[1]} items, "
          f"{int(train.sum())} interactions")
    print(f"  {len(test_users)} cold users, {int(held.sum())} held-out items")

    settings = dict(factors=8, hidden=16, epochs=200, learning_rate=0.1,
                    negatives=8, temperature=0.1, seed=0)
    results = {}
    for variant in ("dual_encoder", "hard_negatives",
                    "in_batch_negatives"):
        model = TwoTower(variant, **settings).fit(
            train, user_features, item_features)
        ranks = _cold_ranks(model, known, held, test_users, test_features)
        results[variant] = (model, ranks)
        print(f"== {variant} ==")
        print(f"  loss {model.loss_[0]:.3f} -> {model.loss_[-1]:.3f}")
        print(f"  recall@3 {(ranks <= 3).mean():.3f}, "
              f"MRR {(1.0 / ranks).mean():.3f}")

    for model, ranks in results.values():
        assert model.loss_[-1] < model.loss_[0]
        assert (ranks <= 3).mean() >= 0.25
        assert (1.0 / ranks).mean() >= 0.2
    assert (results["dual_encoder"][1] <= 3).mean() == 1.0
    assert (results["hard_negatives"][1] <= 3).mean() == 1.0
    assert (results["in_batch_negatives"][1] <= 3).mean() < 0.5

    cold_scores = results["dual_encoder"][0].scores_for_features(
        test_features)
    assert cold_scores.shape == (len(test_users), train.shape[1])
    per_genre = train.shape[1] // 3
    for row in range(len(test_users)):
        genre = int(np.argmax(test_features[row, train.shape[0]:]))
        own = slice(genre * per_genre, (genre + 1) * per_genre)
        mask = np.ones(train.shape[1], dtype=bool)
        mask[own] = False
        assert cold_scores[row, own].mean() > cold_scores[row, mask].mean()

    user_parameters = _tower_parameters(
        user_features.shape[1] + train.shape[0], 16, 8)
    item_parameters = _tower_parameters(
        item_features.shape[1] + train.shape[1], 16, 8)
    print("== parameters ==")
    print(f"  user tower {user_parameters:,}, item tower "
          f"{item_parameters:,}, total {user_parameters + item_parameters:,}")
    assert user_parameters == 1160
    assert item_parameters == 968

    serving = TwoTower("ann_serve", **settings).fit(
        train, user_features, item_features)
    batch = results["in_batch_negatives"][0]
    assert np.allclose(serving.loss_, batch.loss_)
    assert all(np.allclose(serving.scores(user), batch.scores(user))
               for user in range(train.shape[0]))

    sizes = []
    hits = []
    for user in range(train.shape[0]):
        exact = set(np.argsort(-serving.scores(user))[:10].tolist())
        candidate = set(serving.candidates(user, 10).tolist())
        sizes.append(len(candidate))
        hits.append(len(exact & candidate) / 10.0)
    print("== ann ==")
    print(f"  {serving.tables} tables x {serving.bits} bits, "
          f"mean candidates {np.mean(sizes):.1f}/{train.shape[1]}")
    print(f"  candidate recall@10 {np.mean(hits):.3f}")
    assert np.mean(sizes) < 0.6 * train.shape[1]
    assert np.mean(hits) >= 0.9
    exact = np.lexsort(
        (np.arange(train.shape[1]), -serving.scores(0)))[:5]
    assert set(serving.retrieve(0, 5).tolist()) == set(exact.tolist())
    assert not np.intersect1d(serving.recommend(0, 10),
                              np.flatnonzero(train[0])).size

    first = TwoTower("dual_encoder", **settings).fit(
        train, user_features, item_features)
    second = TwoTower("dual_encoder", **settings).fit(
        train, user_features, item_features)
    other = TwoTower("dual_encoder", **dict(settings, seed=1)).fit(
        train, user_features, item_features)
    print("== checks ==")
    print(f"  deterministic: "
          f"{np.array_equal(first.scores(0), second.scores(0))}")
    print(f"  seed changes scores: "
          f"{not np.allclose(first.scores(0), other.scores(0))}")
    assert np.array_equal(first.scores(0), second.scores(0))
    assert not np.allclose(first.scores(0), other.scores(0))

    refused = _refusals()
    print(f"  {refused} of 37 malformed calls refused")
    assert refused == 37

    print()
    print("two_tower demo passed")


if __name__ == "__main__":
    main()
