"""Popularity baselines — non-personalised ranking from an event log.

Chapter:   17-recommender
Companion: popularity.md
Tier 1 · 4 variants: global, time_decay, bayesian_smoothing, recent
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("global", "time_decay", "bayesian_smoothing", "recent")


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


def _check_events(events) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate an event matrix and split it into items, values and times."""
    try:
        array = np.asarray(events, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("events must be a rectangular array of numbers") from error
    if array.ndim != 2 or array.shape[0] < 1:
        raise ValueError("events must be a non-empty two-dimensional array")
    if array.shape[1] not in (2, 3):
        raise ValueError("events must have two or three columns")
    items = array[:, 0]
    if not np.all(np.isfinite(items)) or not np.all(items == np.floor(items)):
        raise ValueError("item ids must be integers")
    if np.any(items < 0):
        raise ValueError("item ids must be non-negative")
    if array.shape[1] == 3:
        values = array[:, 1]
        times = array[:, 2]
    else:
        values = np.ones(len(array))
        times = array[:, 1]
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("event values must be finite and positive")
    if not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise ValueError("event times must be finite and non-negative")
    return items.astype(int), values, times


class Popularity:
    """Non-personalised item scores from an event log.

    Parameters
    ----------
    variant : {"global", "time_decay", "bayesian_smoothing", "recent"}
        Aggregation rule. `global` sums every value, `recent` keeps the last
        `window` time units, `time_decay` halves a weight every `half_life`
        units, and `bayesian_smoothing` shrinks the mean value towards the
        global mean with `prior_count` pseudo-events.
    half_life : float, default 7.0
        Age in time units at which a `time_decay` weight is halved.
    window : float, default 30.0
        Length in time units of the `recent` window, ending at the latest
        event.
    prior_count : float, default 10.0
        Pseudo-count for the global mean in `bayesian_smoothing`. Zero gives
        the raw item mean; a large value pulls every item to the global mean.
    """

    def __init__(self, variant: str = "global", *, half_life: float = 7.0,
                 window: float = 30.0, prior_count: float = 10.0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.half_life = _positive_float(half_life, "half_life")
        self.window = _positive_float(window, "window")
        self.prior_count = _non_negative_float(prior_count, "prior_count")
        self.n_items_: int | None = None
        self.seen_: np.ndarray | None = None
        self.scores_: np.ndarray | None = None

    def fit(self, events, n_items: int | None = None) -> Popularity:
        """Fit the aggregate scores.

        Parameters
        ----------
        events : (n_events, 2 or 3) array
            Columns are `item`, `[value,] time`. A two-column input uses a
            value of one for every event. Item ids are non-negative integers,
            values are positive, and times are non-negative.
        n_items : int, optional
            Size of the score vector. Defaults to the largest item id plus
            one; a smaller value is refused.
        """
        items, values, times = _check_events(events)
        required = int(items.max()) + 1
        if n_items is None:
            self.n_items_ = required
        else:
            self.n_items_ = _positive_int(n_items, "n_items")
            if self.n_items_ < required:
                raise ValueError("n_items must cover every item id")

        self.seen_ = np.zeros(self.n_items_, dtype=bool)
        self.seen_[items] = True
        counts = np.bincount(items, minlength=self.n_items_).astype(float)
        totals = np.bincount(
            items, weights=values, minlength=self.n_items_)

        if self.variant == "global":
            scores = totals
        elif self.variant == "recent":
            cutoff = times.max() - self.window
            selected = times >= cutoff
            scores = np.bincount(
                items[selected], weights=values[selected],
                minlength=self.n_items_)
        elif self.variant == "time_decay":
            age = times.max() - times
            weights = values * 0.5 ** (age / self.half_life)
            scores = np.bincount(
                items, weights=weights, minlength=self.n_items_)
        else:
            prior = float(totals.sum() / len(values))
            scores = np.zeros(self.n_items_)
            scores[self.seen_] = (
                (totals[self.seen_] + self.prior_count * prior)
                / (counts[self.seen_] + self.prior_count))
        self.scores_ = np.asarray(scores, dtype=float)
        return self

    def _require_fitted(self) -> None:
        if self.scores_ is None or self.seen_ is None:
            raise ValueError("fit must be called before scoring")

    def scores(self) -> np.ndarray:
        """Return an `(n_items,)` float array; unseen items score zero."""
        self._require_fitted()
        return self.scores_.copy()

    def recommend(self, k: int = 10) -> np.ndarray:
        """Return up to `k` seen item ids, best score first.

        Ties are broken by ascending item id, so the result is deterministic.
        Only items with at least one event are eligible.
        """
        self._require_fitted()
        k = _positive_int(k, "k")
        seen = np.flatnonzero(self.seen_)
        order = np.lexsort((seen, -self.scores_[seen]))
        return seen[order[:k]]


def _demo_events() -> np.ndarray:
    """Six items with known totals, means and recency."""
    plan = (
        (0, 4.0, 10, 0.0),
        (1, 5.0, 1, 99.0),
        (2, 3.0, 6, 0.0),
        (3, 1.0, 4, 0.0),
        (4, 2.0, 8, 0.0),
        (5, 5.0, 2, 98.0),
    )
    rows = []
    for item, value, count, start in plan:
        for step in range(count):
            rows.append((item, value, start + step))
    return np.array(rows, dtype=float)


def _refusals() -> int:
    events = _demo_events()
    calls = [
        lambda: Popularity("nope"),
        lambda: Popularity("global", half_life=0.0),
        lambda: Popularity("global", half_life="x"),
        lambda: Popularity("global", window=0.0),
        lambda: Popularity("global", window=-1.0),
        lambda: Popularity("global", prior_count=-1.0),
        lambda: Popularity("global", prior_count="x"),
        lambda: Popularity().fit([]),
        lambda: Popularity().fit(np.zeros((3, 1))),
        lambda: Popularity().fit(np.zeros((1, 4))),
        lambda: Popularity().fit(np.array([[0.5, 1.0]])),
        lambda: Popularity().fit(np.array([[-1.0, 1.0]])),
        lambda: Popularity().fit(np.array([[0.0, -1.0]])),
        lambda: Popularity().fit(np.array([[0.0, np.nan]])),
        lambda: Popularity().fit(np.array([[0.0, 1.0, 0.0],
                                           [1.0, 0.0, 0.0]])),
        lambda: Popularity().fit(np.array([[0.0, np.inf, 0.0]])),
        lambda: Popularity().fit(events, n_items=3),
        lambda: Popularity().fit(events, n_items=6.5),
        lambda: Popularity().fit(events, n_items=True),
        lambda: Popularity().recommend(3),
        lambda: Popularity().scores(),
        lambda: Popularity("global").fit(events).recommend(0),
        lambda: Popularity("global").fit(events).recommend(1.5),
        lambda: Popularity("global").fit(events).recommend(-1),
    ]
    refused = 0
    for call in calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def main() -> None:
    events = _demo_events()
    items = events[:, 0].astype(int)
    values = events[:, 1]
    times = events[:, 2]
    counts = np.bincount(items, minlength=6)
    totals = np.bincount(items, weights=values, minlength=6)

    print("== events ==")
    print(f"  {len(events)} events, 6 items, "
          f"span {times.min():.0f}..{times.max():.0f}")
    print(f"  values {values.min():.1f}..{values.max():.1f}, "
          f"mean {values.mean():.3f}")

    expected = {"global": totals}
    expected["recent"] = np.array([0, 5, 0, 0, 0, 10], dtype=float)
    decay = np.zeros(6)
    for item, value, time in events:
        decay[int(item)] += value * 0.5 ** ((99.0 - time) / 10.0)
    expected["time_decay"] = decay
    expected["bayesian_smoothing"] = (
        (totals + 5.0 * values.mean()) / (counts + 5.0))

    top3 = {}
    for variant in VARIANTS:
        model = Popularity(
            variant, half_life=10.0, window=10.0, prior_count=5.0)
        model.fit(events)
        scores = model.scores()
        assert np.allclose(scores, expected[variant], atol=1e-12)
        top = model.recommend(3)
        top3[variant] = top.tolist()
        print(f"== {variant} ==")
        if variant == "recent":
            selected = times >= times.max() - 10.0
            print(f"  window 10.0, {selected.sum()} of {len(events)} events")
        print("  scores " + np.array2string(scores, precision=3))
        print(f"  top-3 {top}")

    assert top3["global"] == [0, 2, 4]
    assert top3["recent"] == [5, 1, 0]
    assert top3["time_decay"] == [5, 1, 0]
    assert top3["bayesian_smoothing"] == [0, 5, 1]

    half = Popularity("time_decay", half_life=10.0).fit(
        np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 10.0]]))
    assert np.isclose(half.scores()[0], 1.5)

    plain = Popularity("bayesian_smoothing", prior_count=0.0).fit(events)
    assert np.allclose(plain.scores(), totals / counts)
    heavy = Popularity(
        "bayesian_smoothing", prior_count=1e6).fit(events)
    assert np.allclose(heavy.scores(), values.mean(), atol=1e-4)

    wider = Popularity("global").fit(events, n_items=7)
    assert wider.recommend(7).tolist() == [0, 2, 4, 5, 1, 3]
    assert wider.scores()[6] == 0.0
    assert len(wider.recommend(100)) == 6

    first = Popularity(
        "time_decay", half_life=10.0).fit(events).scores()
    second = Popularity(
        "time_decay", half_life=10.0).fit(events).scores()
    assert np.array_equal(first, second)

    print("== checks ==")
    print(f"  half-life weight {half.scores()[0]:.3f}")
    print(f"  prior=0 matches item means: "
          f"{np.allclose(plain.scores(), totals / counts)}")
    print(f"  unseen item excluded: {6 not in wider.recommend(7)}")
    print(f"  deterministic: {np.array_equal(first, second)}")

    refused = _refusals()
    print("== refusals ==")
    print(f"  {refused} of 24 malformed calls refused")
    assert refused == 24

    print()
    print("popularity demo passed")


if __name__ == "__main__":
    main()
