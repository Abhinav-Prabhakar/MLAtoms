"""Item-item collaborative filtering — similarity from co-occurrence.

Chapter:   17-recommender
Companion: item_cf.md
Tier 1 · 5 variants: cosine, adjusted_cosine, jaccard, cooccurrence, shrinkage
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("cosine", "adjusted_cosine", "jaccard", "cooccurrence",
            "shrinkage")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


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


def _check_matrix(X) -> np.ndarray:
    """Validate a dense user-by-item matrix; zero marks a missing entry."""
    try:
        array = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("X must be a rectangular array of numbers") from error
    if array.ndim != 2:
        raise ValueError("X must be two-dimensional")
    users, items = array.shape
    if users < 2 or items < 2:
        raise ValueError("X needs at least two users and two items")
    if not np.all(np.isfinite(array)):
        raise ValueError("X must be finite")
    if np.any(array < 0.0):
        raise ValueError("X must be non-negative; zero marks a missing entry")
    if not np.any(array > 0.0):
        raise ValueError("X must contain at least one interaction")
    return array


def _item_id(value, n_items: int) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("item must be an integer")
    if value < 0 or value >= n_items:
        raise ValueError("item is outside the fitted catalogue")
    return int(value)


class ItemCF:
    """Item-item similarities and weighted-average recommendations.

    Parameters
    ----------
    variant : {"cosine", "adjusted_cosine", "jaccard", "cooccurrence",
        "shrinkage"}
        Similarity rule. `cooccurrence` counts shared users, `cosine` divides
        by the two item norms, `jaccard` divides by the union, `shrinkage`
        multiplies cosine by `n_ij / (n_ij + shrinkage)`, and
        `adjusted_cosine` centres ratings by each user's mean first.
    shrinkage : float, default 10.0
        Strength of the significance weighting in `shrinkage`; zero is plain
        cosine and larger values suppress pairs with few co-raters.
    """

    def __init__(self, variant: str = "cosine", *,
                 shrinkage: float = 10.0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.shrinkage = _non_negative_float(shrinkage, "shrinkage")
        self.n_users_: int | None = None
        self.n_items_: int | None = None
        self.similarity_: np.ndarray | None = None

    def fit(self, X) -> ItemCF:
        """Build the item-item similarity matrix.

        Parameters
        ----------
        X : (n_users, n_items) array
            Dense interaction or rating matrix. Zero marks a missing entry;
            positive values are observed. Ratings are used by
            `adjusted_cosine`; every other variant treats an entry as binary.
        """
        array = _check_matrix(X)
        self.n_users_, self.n_items_ = array.shape
        binary = (array > 0.0).astype(float)
        counts = binary.sum(axis=0)
        cooccurrence = binary.T @ binary
        np.fill_diagonal(cooccurrence, 0.0)

        if self.variant == "cooccurrence":
            similarity = cooccurrence
        elif self.variant == "cosine":
            scale = np.sqrt(np.outer(counts, counts))
            similarity = np.divide(
                cooccurrence, scale, out=np.zeros_like(cooccurrence),
                where=scale > 0.0)
        elif self.variant == "jaccard":
            union = counts[:, None] + counts[None, :] - cooccurrence
            similarity = np.divide(
                cooccurrence, union, out=np.zeros_like(cooccurrence),
                where=union > 0.0)
        elif self.variant == "shrinkage":
            scale = np.sqrt(np.outer(counts, counts))
            cosine = np.divide(
                cooccurrence, scale, out=np.zeros_like(cooccurrence),
                where=scale > 0.0)
            weight = cooccurrence / (cooccurrence + self.shrinkage)
            similarity = cosine * weight
        else:
            similarity = self._adjusted_cosine(array, binary > 0.0)

        np.fill_diagonal(similarity, 0.0)
        self.similarity_ = similarity
        return self

    @staticmethod
    def _adjusted_cosine(X: np.ndarray,
                         observed: np.ndarray) -> np.ndarray:
        """Centre each user by their mean and correlate co-rated items."""
        n_items = X.shape[1]
        counts = observed.sum(axis=1)
        means = np.divide(
            X.sum(axis=1), counts, out=np.zeros(len(X)), where=counts > 0)
        centered = np.where(observed, X - means[:, None], 0.0)
        similarity = np.zeros((n_items, n_items))
        for left in range(n_items):
            for right in range(left + 1, n_items):
                both = observed[:, left] & observed[:, right]
                if not np.any(both):
                    continue
                a = centered[both, left]
                b = centered[both, right]
                scale = np.linalg.norm(a) * np.linalg.norm(b)
                if scale > 0.0:
                    value = float(a @ b / scale)
                    similarity[left, right] = value
                    similarity[right, left] = value
        return similarity

    def _require_fitted(self) -> None:
        if self.similarity_ is None:
            raise ValueError("fit must be called before querying")

    def _check_query(self, history, values):
        """Return validated history ids and positive weights."""
        try:
            items = np.asarray(history, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("history must be a list of item ids") from error
        if items.ndim != 1 or len(items) < 1:
            raise ValueError("history must be a non-empty one-dimensional list")
        if not np.all(np.isfinite(items)) or not np.all(
                items == np.floor(items)):
            raise ValueError("history item ids must be integers")
        items = items.astype(int)
        if np.any(items < 0) or np.any(items >= self.n_items_):
            raise ValueError("history contains an item outside the catalogue")
        if len(np.unique(items)) != len(items):
            raise ValueError("history must not repeat an item")
        if values is None:
            weights = np.ones(len(items))
        else:
            weights = np.asarray(values, dtype=float)
            if weights.ndim != 1 or len(weights) != len(items):
                raise ValueError("values must match history in length")
            if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
                raise ValueError("values must be finite and positive")
        return items, weights

    def scores(self, history, values=None) -> np.ndarray:
        """Return an `(n_items,)` score vector for a user's history.

        The score of item `j` is the similarity-weighted average of the
        history values, divided by the sum of absolute similarities. Items
        with no similarity link, and items already in the history, get `nan`.
        """
        self._require_fitted()
        items, weights = self._check_query(history, values)
        similarity = self.similarity_[items]
        numerator = (similarity * weights[:, None]).sum(axis=0)
        denominator = np.abs(similarity).sum(axis=0)
        result = np.full(self.n_items_, np.nan)
        linked = denominator > 0.0
        result[linked] = numerator[linked] / denominator[linked]
        result[items] = np.nan
        return result

    def recommend(self, history, k: int = 10, values=None) -> np.ndarray:
        """Return up to `k` linked unseen items, best score first.

        Scores may be negative for `adjusted_cosine`; they are still ordered.
        Ties are broken by ascending item id.
        """
        k = _positive_int(k, "k")
        scores = self.scores(history, values)
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]

    def similar_items(self, item, k: int = 10) -> np.ndarray:
        """Return up to `k` items with positive similarity to `item`."""
        self._require_fitted()
        item = _item_id(item, self.n_items_)
        k = _positive_int(k, "k")
        row = self.similarity_[item].copy()
        row[item] = 0.0
        candidates = np.flatnonzero(row > 0.0)
        order = np.lexsort((candidates, -row[candidates]))
        return candidates[order[:k]]


def _demo_data() -> np.ndarray:
    """Two taste groups with a held-out third item in each."""
    return np.array([
        [5.0, 4.0, 0.0, 0.0, 0.0],
        [5.0, 4.0, 5.0, 0.0, 0.0],
        [4.0, 3.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0, 4.0],
        [0.0, 0.0, 0.0, 4.0, 5.0],
        [0.0, 0.0, 0.0, 5.0, 5.0],
    ])


def _refusals() -> int:
    data = _demo_data()
    model = ItemCF("cosine").fit(data)
    calls = [
        lambda: ItemCF("nope"),
        lambda: ItemCF("cosine", shrinkage=-1.0),
        lambda: ItemCF("cosine", shrinkage="x"),
        lambda: ItemCF().fit(np.zeros(3)),
        lambda: ItemCF().fit(np.zeros((0, 3))),
        lambda: ItemCF().fit(np.zeros((2, 1))),
        lambda: ItemCF().fit(np.array([[1.0, np.nan], [1.0, 1.0]])),
        lambda: ItemCF().fit(np.array([[1.0, -1.0], [1.0, 1.0]])),
        lambda: ItemCF().fit(np.zeros((2, 2))),
        lambda: ItemCF().fit(np.zeros((2, 2, 2))),
        lambda: model.similar_items(-1),
        lambda: model.similar_items(5),
        lambda: model.similar_items(1.5),
        lambda: model.recommend([]),
        lambda: model.recommend([0, 0]),
        lambda: model.recommend([99]),
        lambda: model.recommend([0.5]),
        lambda: model.recommend([0], values=[1.0, 2.0]),
        lambda: model.recommend([0], values=[0.0]),
        lambda: model.recommend([0], k=0),
        lambda: model.recommend([0], k=1.5),
        lambda: ItemCF().recommend([0]),
        lambda: ItemCF().scores([0]),
        lambda: model.scores([0], values=[-1.0]),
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

    models = {
        "cooccurrence": ItemCF("cooccurrence").fit(data),
        "cosine": ItemCF("cosine").fit(data),
        "jaccard": ItemCF("jaccard").fit(data),
        "shrinkage": ItemCF("shrinkage", shrinkage=2.0).fit(data),
        "adjusted": ItemCF("adjusted_cosine").fit(data),
    }
    print("== similarity row for item 0 ==")
    for name, model in models.items():
        row = np.array2string(model.similarity_[0], precision=3)
        print(f"  {name:<12} {row}")

    co = models["cooccurrence"]
    cos = models["cosine"]
    jac = models["jaccard"]
    shr = models["shrinkage"]
    adj = models["adjusted"]

    assert co.similarity_[0, 1] == 3.0
    assert co.similarity_[0, 2] == 2.0
    assert co.similarity_[3, 4] == 3.0
    assert co.similarity_[0, 3] == 0.0
    assert np.isclose(cos.similarity_[0, 1], 1.0)
    assert np.isclose(cos.similarity_[0, 2], 2.0 / np.sqrt(6.0))
    assert np.isclose(jac.similarity_[0, 2], 2.0 / 3.0)
    assert np.isclose(shr.similarity_[0, 1], 0.6)
    assert np.isclose(shr.similarity_[0, 2],
                      (2.0 / np.sqrt(6.0)) * 0.5)
    assert np.isclose(adj.similarity_[0, 1], -25.0 / np.sqrt(697.0))
    assert np.isclose(adj.similarity_[0, 2], 1.0)
    assert np.isclose(adj.similarity_[1, 2], -1.0)
    assert np.isclose(adj.similarity_[3, 4], -1.0)
    assert adj.similarity_[0, 3] == 0.0

    for model in models.values():
        assert np.allclose(model.similarity_, model.similarity_.T)
        assert np.allclose(np.diag(model.similarity_), 0.0)

    assert cos.recommend([0], k=2).tolist() == [1, 2]
    assert adj.recommend([0], k=2).tolist() == [2, 1]
    for model in models.values():
        assert model.recommend([0, 1], k=3).tolist()[0] == 2

    adjusted_scores = adj.scores([0])
    assert np.isclose(adjusted_scores[2], 1.0)
    assert np.isclose(adjusted_scores[1], -1.0)
    assert np.isnan(adjusted_scores[0])
    assert np.isnan(adjusted_scores[3])

    assert cos.similar_items(0, k=3).tolist() == [1, 2]
    assert adj.similar_items(0, k=3).tolist() == [2]
    assert adj.similar_items(3, k=3).size == 0

    wide = np.zeros((6, 6))
    wide[:, :5] = data
    cold = ItemCF("cosine").fit(wide)
    assert cold.similar_items(5).size == 0
    assert 5 not in cold.recommend([0], k=10)

    first = ItemCF("cosine").fit(data).scores([0])
    second = ItemCF("cosine").fit(data).scores([0])
    assert np.array_equal(first, second, equal_nan=True)

    print("== recommendations ==")
    print(f"  cosine, history [0]:   {cos.recommend([0], k=2)}")
    print(f"  adjusted, history [0]: {adj.recommend([0], k=2)}")
    tops = [int(m.recommend([0, 1], k=3)[0]) for m in models.values()]
    print(f"  all variants, history [0, 1]: {tops}")

    print("== checks ==")
    print("  symmetric, zero diagonal: True")
    print(f"  cosine(0, 2) = {cos.similarity_[0, 2]:.3f}")
    print(f"  adjusted(1, 2) = {adj.similarity_[1, 2]:.3f}")
    print(f"  cold item excluded: {5 not in cold.recommend([0], k=10)}")

    refused = _refusals()
    print("== refusals ==")
    print(f"  {refused} of 24 malformed calls refused")
    assert refused == 24

    print()
    print("item-item collaborative filtering demo passed")


if __name__ == "__main__":
    main()
