"""Cold start — content profiles, hybrid factors and optimistic exploration.

Chapter:   17-recommender
Companion: cold_start.md
Tier 3 · 3 variants: content_based, hybrid, exploration
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("content_based", "hybrid", "exploration")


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


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class ColdStart:
    """Score items for a user with few or no interactions.

    Parameters
    ----------
    variant : {"content_based", "hybrid", "exploration"}
        `content_based` builds a profile from item features, `hybrid` maps
        features to collaborative factors and blends the two scores, and
        `exploration` adds a UCB bonus based on feature uncertainty.
    factors : int, default 8
        Latent dimension of the internal matrix factorisation for `hybrid`.
    ridge : float, default 1.0
        Ridge penalty for the feature-to-factor map and the user solve.
    blend : float, default 4.0
        Strength of the content prior in `hybrid`; larger values keep the
        content score dominant for longer.
    beta : float, default 0.2
        UCB exploration weight for `exploration`.
    epochs : int, default 200
        Adam steps for the internal factorisation.
    learning_rate : float, default 0.05
        Adam step size for the factorisation.
    reg : float, default 1e-4
        L2 penalty on the latent factors.
    seed : int, default 0
        Seed for factor initialisation.

    `fit(R, F)` takes a warm user-by-item interaction matrix and item content
    features. `scores(observed)` returns one score per item for a cold user
    who has interacted with the listed items.
    """

    def __init__(
        self,
        variant: str = "hybrid",
        *,
        factors: int = 8,
        ridge: float = 1.0,
        blend: float = 4.0,
        beta: float = 0.2,
        epochs: int = 200,
        learning_rate: float = 0.05,
        reg: float = 1e-4,
        seed: int = 0,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        self.ridge = _positive_float(ridge, "ridge")
        self.blend = _non_negative_float(blend, "blend")
        self.beta = _non_negative_float(beta, "beta")
        self.epochs = _positive_int(epochs, "epochs")
        self.learning_rate = _positive_float(learning_rate, "learning_rate")
        self.reg = _non_negative_float(reg, "reg")
        self.seed = _non_negative_int(seed, "seed")
        self.n_items_: int | None = None
        self.features_: np.ndarray | None = None
        self.popularity_: np.ndarray | None = None
        self.loss_: list[float] = []

    def fit(self, R: np.ndarray, F: np.ndarray) -> ColdStart:
        R = np.asarray(R, dtype=float)
        F = np.asarray(F, dtype=float)
        if R.ndim != 2:
            raise ValueError("R must be a two-dimensional interaction matrix")
        n_users, n_items = R.shape
        if n_users < 2 or n_items < 2:
            raise ValueError("R needs at least two users and two items")
        if not np.all(np.isfinite(R)):
            raise ValueError("R must be finite")
        if np.any(R < 0.0):
            raise ValueError("R must be non-negative")
        if np.count_nonzero(R) < 2:
            raise ValueError("R must contain at least two interactions")
        if F.ndim != 2 or len(F) != n_items:
            raise ValueError("F must have one row per item")
        if F.shape[1] < 1:
            raise ValueError("F must have at least one feature")
        if not np.all(np.isfinite(F)):
            raise ValueError("F must be finite")
        self.n_items_ = n_items
        self.features_ = F
        self.popularity_ = R.mean(axis=0)
        self.loss_ = []
        if self.variant == "hybrid":
            self.P_, self.Q_ = self._fit_factors(R)
            gram = F.T @ F + self.ridge * np.eye(F.shape[1])
            self.W_ = np.linalg.solve(gram, F.T @ self.Q_)
            self.Q_hat_ = F @ self.W_
        return self

    def _fit_factors(self, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_users, n_items = R.shape
        d = self.factors
        rng = np.random.default_rng(self.seed)
        P = rng.normal(0.0, 0.1, (n_users, d))
        Q = rng.normal(0.0, 0.1, (n_items, d))
        bu = np.zeros(n_users)
        bi = np.zeros(n_items)
        rate = float(np.clip(R.mean(), 1e-6, 1.0 - 1e-6))
        mu = np.array(np.log(rate) - np.log1p(-rate))
        params = {"P": P, "Q": Q, "bu": bu, "bi": bi, "mu": mu}
        state = {key: np.zeros_like(value) for key, value in params.items()}
        second = {key: np.zeros_like(value) for key, value in params.items()}
        for step in range(1, self.epochs + 1):
            logits = mu + bu[:, None] + bi[None, :] + P @ Q.T
            prob = _sigmoid(logits)
            dz = (prob - R) / R.size
            grads = {
                "P": dz @ Q + self.reg * P,
                "Q": dz.T @ P + self.reg * Q,
                "bu": dz.sum(axis=1),
                "bi": dz.sum(axis=0),
                "mu": np.array(float(dz.sum())),
            }
            for key in params:
                m, v = state[key], second[key]
                m *= 0.9
                m += 0.1 * grads[key]
                v *= 0.999
                v += 0.001 * grads[key] ** 2
                m_hat = m / (1.0 - 0.9**step)
                v_hat = v / (1.0 - 0.999**step)
                params[key] -= self.learning_rate * m_hat / (
                    np.sqrt(v_hat) + 1e-8
                )
            self.loss_.append(
                float(np.mean(np.logaddexp(0.0, logits) - R * logits))
            )
        return P, Q

    def _check_observed(self, observed) -> np.ndarray:
        self._require_fitted()
        observed = np.asarray(observed)
        if observed.ndim != 1:
            raise ValueError("observed must be one-dimensional")
        if observed.size == 0:
            return observed.astype(int)
        if not np.issubdtype(observed.dtype, np.integer):
            all_integer = bool(np.all(np.floor(observed) == observed))
            if not all_integer:
                raise ValueError("observed must contain integer item ids")
        observed = observed.astype(int)
        if np.any(observed < 0) or np.any(observed >= self.n_items_):
            raise ValueError("an observed item is outside the catalogue")
        if len(np.unique(observed)) != len(observed):
            raise ValueError("observed items must be unique")
        return observed

    def _content_scores(self, observed: np.ndarray) -> np.ndarray:
        F = self.features_
        if observed.size == 0:
            return self.popularity_.copy()
        profile = F[observed].mean(axis=0)
        unit_profile = profile / max(float(np.linalg.norm(profile)), 1e-12)
        return _unit_rows(F) @ unit_profile

    def scores(self, observed) -> np.ndarray:
        """Return one score per item for a cold user."""
        observed = self._check_observed(observed)
        if self.variant == "content_based":
            return self._content_scores(observed)
        if self.variant == "exploration":
            F = self.features_
            if observed.size == 0:
                theta = np.zeros(F.shape[1])
                A = self.ridge * np.eye(F.shape[1])
            else:
                X = F[observed]
                A = self.ridge * np.eye(F.shape[1]) + X.T @ X
                theta = np.linalg.solve(A, X.T @ np.ones(len(observed)))
            solved = np.linalg.solve(A, F.T)
            uncertainty = np.sqrt(np.maximum(np.sum(F * solved.T, axis=1), 0.0))
            bonus = self.beta * uncertainty
            if observed.size == 0:
                return bonus
            return F @ theta + bonus
        content = self._content_scores(observed)
        if observed.size == 0:
            return content
        q_hat = self.Q_hat_
        q_seen = q_hat[observed]
        gram = q_seen.T @ q_seen + self.ridge * np.eye(q_seen.shape[1])
        p = np.linalg.solve(gram, q_seen.T @ np.ones(len(observed)))
        collaborative = q_hat @ p
        scale = float(np.std(collaborative))
        if scale > 0.0:
            collaborative = (collaborative - np.mean(collaborative)) / scale
        weight = len(observed) / (len(observed) + self.blend)
        return weight * collaborative + (1.0 - weight) * content

    def _require_fitted(self) -> None:
        if self.n_items_ is None:
            raise RuntimeError("call fit before scoring")


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _make_data(
    seed: int = 0,
    n_items: int = 120,
    n_warm: int = 500,
    n_cold: int = 80,
    n_features: int = 6,
    rank: int = 3,
) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n_items, n_features))
    B = rng.normal(scale=0.8, size=(n_features, rank))
    V = F @ B + 0.4 * rng.normal(size=(n_items, rank))
    warm_taste = rng.normal(size=(n_warm, rank))
    cold_taste = rng.normal(size=(n_cold, rank))

    R = np.zeros((n_warm, n_items))
    warm_scores = warm_taste @ V.T
    for user in range(n_warm):
        p = np.exp(2.0 * (warm_scores[user] - warm_scores[user].max()))
        p /= p.sum()
        chosen = rng.choice(n_items, size=10, replace=False, p=p)
        R[user, chosen] = 1.0

    cold_scores = cold_taste @ V.T
    observed: list[np.ndarray] = []
    heldout: list[np.ndarray] = []
    for user in range(n_cold):
        p = np.exp(2.5 * (cold_scores[user] - cold_scores[user].max()))
        p /= p.sum()
        chosen = rng.choice(n_items, size=8, replace=False, p=p)
        order = rng.permutation(8)
        observed.append(np.sort(chosen[order[:3]]))
        heldout.append(np.sort(chosen[order[3:]]))
    return R, F, observed, heldout, n_items


def _evaluate(
    model: ColdStart,
    observed: list[np.ndarray],
    heldout: list[np.ndarray],
    k: int = 5,
) -> tuple[float, float, float]:
    hits = 0
    ndcg = 0.0
    idcg = 0.0
    shown: set[int] = set()
    for seen, positive in zip(observed, heldout, strict=False):
        scores = model.scores(seen)
        scores[seen] = -np.inf
        order = np.argsort(-scores)[:k]
        shown.update(int(item) for item in order)
        ranks = [rank for rank, item in enumerate(order) if item in positive]
        hits += 1 if ranks else 0
        ndcg += sum(1.0 / np.log2(rank + 2) for rank in ranks)
        idcg += sum(
            1.0 / np.log2(rank + 2) for rank in range(min(len(positive), k))
        )
    coverage = len(shown) / model.n_items_
    return hits / len(observed), ndcg / idcg, coverage


def _popularity(
    R: np.ndarray,
    observed: list[np.ndarray],
    heldout: list[np.ndarray],
    k: int = 5,
) -> tuple[float, float, float]:
    scores = R.mean(axis=0)
    hits = 0
    ndcg = 0.0
    idcg = 0.0
    shown: set[int] = set()
    for seen, positive in zip(observed, heldout, strict=False):
        ranked = scores.copy()
        ranked[seen] = -np.inf
        order = np.argsort(-ranked)[:k]
        shown.update(int(item) for item in order)
        ranks = [rank for rank, item in enumerate(order) if item in positive]
        hits += 1 if ranks else 0
        ndcg += sum(1.0 / np.log2(rank + 2) for rank in ranks)
        idcg += sum(
            1.0 / np.log2(rank + 2) for rank in range(min(len(positive), k))
        )
    return hits / len(observed), ndcg / idcg, len(shown) / R.shape[1]


def main() -> None:
    R, F, observed, heldout, n_items = _make_data()

    print("== data ==")
    print(f"  {R.shape[0]} warm users, {len(observed)} cold users")
    print(f"  {n_items} items, {F.shape[1]} content features")
    print(f"  {int(R.sum())} warm interactions, 3 observed + 5 held out")
    base_hr, base_ndcg, base_cov = _popularity(R, observed, heldout)
    print(
        f"  popularity HR@5 {base_hr:.3f}  NDCG@5 {base_ndcg:.3f}"
        f"  coverage {base_cov:.3f}"
    )

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = ColdStart(variant=variant).fit(R, F)
        models[variant] = model
        hr, ndcg, coverage = _evaluate(model, observed, heldout)
        extra = ""
        if variant == "hybrid":
            extra = f"  mf loss {model.loss_[-1]:.4f}"
        if variant == "exploration":
            extra = f"  beta {model.beta:.1f}"
        print(
            f"  {variant:13s} HR@5 {hr:.3f}  NDCG@5 {ndcg:.3f}"
            f"  coverage {coverage:.3f}{extra}"
        )
        assert hr > base_hr, variant
        assert ndcg > base_ndcg, variant
    assert _evaluate(models["hybrid"], observed, heldout)[0] > base_hr + 0.05
    for variant in VARIANTS:
        coverage = _evaluate(models[variant], observed, heldout)[2]
        assert coverage > base_cov, variant

    content_scores = models["content_based"].scores(observed[0])
    assert np.all(content_scores <= 1.0 + 1e-9)
    assert np.all(content_scores >= -1.0 - 1e-9)
    empty = models["hybrid"].scores(np.array([], dtype=int))
    pure = models["content_based"].scores(np.array([], dtype=int))
    assert np.allclose(empty, pure)
    conservative = ColdStart(variant="hybrid", blend=1e12).fit(R, F)
    near = conservative.scores(observed[0])
    assert np.corrcoef(near, content_scores)[0, 1] > 0.999
    greedy = ColdStart(variant="exploration", beta=0.0).fit(R, F)
    curious = ColdStart(variant="exploration", beta=1.0).fit(R, F)
    assert np.all(
        curious.scores(observed[0]) >= greedy.scores(observed[0])
    )

    identical = ColdStart(variant="content_based").fit(R, np.ones((n_items, 2)))
    flat = identical.scores(observed[0])
    assert np.allclose(flat, flat[0])

    again = ColdStart(variant="hybrid", seed=0).fit(R, F)
    assert np.array_equal(
        models["hybrid"].scores(observed[0]), again.scores(observed[0])
    )
    other = ColdStart(variant="hybrid", seed=7).fit(R, F)
    assert not np.array_equal(
        models["hybrid"].scores(observed[0]), other.scores(observed[0])
    )

    bad_R = R.copy()
    bad_R[0, 0] = -1.0
    bad_F = F.copy()
    bad_F[0, 0] = np.nan
    refused = 0
    bad_calls = [
        lambda: ColdStart(variant="popularity"),
        lambda: ColdStart(factors=0),
        lambda: ColdStart(ridge=0.0),
        lambda: ColdStart(blend=-1.0),
        lambda: ColdStart(beta=-0.1),
        lambda: ColdStart(epochs=0),
        lambda: ColdStart(learning_rate=0.0),
        lambda: ColdStart(reg=-1.0),
        lambda: ColdStart().fit(R[:, :-1], F),
        lambda: ColdStart().fit(R, F[:-1]),
        lambda: ColdStart().fit(bad_R, F),
        lambda: ColdStart().fit(R, bad_F),
        lambda: ColdStart().scores(observed[0]),
        lambda: models["hybrid"].scores([0.5]),
        lambda: models["hybrid"].scores([n_items]),
        lambda: models["hybrid"].scores([0, 0]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  cosine scores bounded: True")
    print("  blend limits match content: True")
    print("  deterministic fit: True")
    print("  seed changes factors: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("cold_start demo passed")


if __name__ == "__main__":
    main()
