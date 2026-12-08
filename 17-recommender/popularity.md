# Popularity baselines — rank by what everyone else did

The cheapest recommender is a count. Sum the interactions for each item, sort,
and serve the top of the list. It needs no user features, no training loop and
no matrix factorisation, yet it is the baseline every personalised model has to
beat. This atom implements four versions of that idea over one event log:
`global` sums every value, `recent` keeps the last window, `time_decay` halves
a weight every half-life, and `bayesian_smoothing` shrinks an item's mean
towards the global mean.

The demo builds 31 events over 6 items and a 100-unit time span. The global
scores are `[40, 5, 18, 4, 16, 10]`, so the top three are items 0, 2 and 4. A
window of 10 keeps only 3 events and makes items 5 and 1 lead. A half-life of
10 gives item 5 a score of 9.665 and item 0 only 0.058, reversing the global
order. Bayesian smoothing with five pseudo-events ranks items 0, 5 and 1; the
single five-star event on item 1 is no longer enough to beat ten four-star
events on item 0. All 24 malformed calls are refused, and repeated runs are
identical.

## Intuition

Most recommendation traffic is concentrated. A small set of items absorbs a
large share of interactions, and that share is stable enough that a count
predicts the next click better than many elaborate models. The popularity
baseline exploits this: it treats the aggregate behaviour of all users as a
proxy for the preference of one user.

The four variants answer four different questions about that aggregate.

- *How much in total?* The `global` score is the sum of interaction values.
  For binary events it is the interaction count; for ratings or play counts it
  is the total engagement. It is the most stable estimate and the hardest to
  beat on a short horizon.
- *How much lately?* The `recent` score keeps only events inside a window
  ending at the latest timestamp. It reacts immediately to a new release or a
  breaking story, at the cost of discarding almost all the data.
- *How much, weighted by age?* `time_decay` is a soft window: every event
  counts, but its weight falls by half every `half_life` units. It trades the
  stability of the global sum against the reactivity of the window with one
  interpretable knob.
- *How good, with evidence?* `bayesian_smoothing` averages the values rather
  than summing them, then pulls each item's mean towards the global mean in
  proportion to how little evidence it has. A single five-star rating should
  not outrank a hundred four-star ratings, and shrinkage enforces that.

The first three are count models. The fourth is a small empirical-Bayes
estimator: the global mean is the prior, the item's own events are the
likelihood, and the pseudo-count decides how strong the prior is. That is why
it belongs in the same file even though it ranks a different quantity. All
four produce a score per item, and all four are fitted from the same log.

The important property is not accuracy on a benchmark. It is that the baseline
has no user dimension, so it cannot overfit a user's history and it cannot
learn a spurious personal pattern. If a collaborative model cannot beat it, the
collaborative model is not adding value. That makes the baseline a diagnostic
as much as a recommender.

## Variants

| variant | score | needs | strength | weakness |
|:--|:--|:--|:--|:--|
| `global` | sum of values | item, value | stable, cheap | favours old hits |
| `recent` | sum in window | item, value, time | reacts to trends | sparse, volatile |
| `time_decay` | half-life weights | item, value, time | smooth trends | one more knob |
| `bayesian_smoothing` | shrunk mean | item, value | shrinkage | scale-dependent |

- **`global`** — the reference baseline. Sum the values for each item and sort.
  With binary events the score is the interaction count. It is deterministic,
  has no hyperparameters, and is the number every other method is compared
  against. Its weakness is age: an item that was popular two years ago keeps
  its entire count, so the list drifts towards the past. In the demo item 0
  wins with 40 and item 1 is fifth with 5.

- **`recent`** — keep events with `time >= t_max - window` and sum them. The
  window ends at the latest event, not at wall-clock time, so the result is
  reproducible from the log. It is the right choice for news, releases and
  anything where the relevant horizon is days rather than months. It is also
  the noisiest: the demo's window keeps 3 of 31 events, and an item with one
  click can lead. When the window is empty every seen item has score zero, and
  the tie-break decides the list.

- **`time_decay`** — weight each event by `2 ** (-(t_max - time) / half_life)`
  and sum. The half-life is in the same units as the timestamps, so the
  parameter has a direct meaning: after `half_life` units an event counts half
  as much, after two half-lives a quarter. This is the usual choice when the
  data has a smooth trend and the window is too blunt. The demo's decay gives
  item 5 a score of 9.665 from two recent events, while item 0's ten old events
  contribute 0.058.

- **`bayesian_smoothing`** — replace the sum by the smoothed mean
  `(total + m * global_mean) / (count + m)`, where `m` is a pseudo-count. At
  `m = 0` it is the raw item mean; as `m` grows every score approaches the
  global mean. It is the IMDb weighted-rating formula and the right choice when
  events carry a quality score rather than a quantity. The demo's raw means
  would rank item 1 first at 5.0; with `m = 5` it falls to third at 3.333
  behind item 0 at 3.667, because one event is weak evidence.

All variants share `fit(events, n_items=None)`, `scores()` and
`recommend(k)`. The event matrix has two or three columns: `item, time` for
implicit events with value one, or `item, value, time` for weighted ones. Item
ids must be non-negative integers; values must be finite and positive; times
must be finite and non-negative. `scores()` returns an `(n_items,)` vector with
zero for items that never appear, and `recommend(k)` returns only seen items,
best score first, ties by ascending id.

## Derivation

### The global score

Let the log be a set of events \(e=(i_e,v_e,t_e)\), where \(i_e\) is the item,
\(v_e>0\) the value and \(t_e\ge 0\) the time. The global score is the sum of
values per item:

$$
S_i=\sum_{e:\,i_e=i} v_e.
\qquad (1)$$

With binary events \(v_e=1\) this is the interaction count. The score is a
sufficient statistic for the item's share of all events, and it is unbiased for
the total engagement if the log is a complete sample of interactions. It is not
unbiased for the next user's preference: the users who generated the log are
not a random sample of future users.

### Recency and decay

Let \(T=\max_e t_e\) be the latest timestamp and \(W\) the window. The recent
score is

$$
S_i^{(W)}=\sum_{e:\,i_e=i} v_e\,\mathbf{1}\left[t_e\ge T-W\right].
\qquad (2)$$

The indicator is a hard kernel. Replacing it by an exponential gives the
decayed score:

$$
S_i^{(H)}=\sum_{e:\,i_e=i} v_e\,
2^{-(T-t_e)/H},
\qquad (3)$$

where \(H\) is the half-life. The weight has the defining property

$$
w(t+H)=\frac{w(t)}{2},\qquad
w(t+2H)=\frac{w(t)}{4},
\qquad (4)$$

so the parameter is interpretable without a logarithm. If an exponential form
is more convenient, \(2^{-\Delta/H}=\exp(-\lambda\Delta)\) with

$$
\lambda=\frac{\ln 2}{H}.
\qquad (5)$$

The effective sample size of a decayed sum is the sum of the weights, not the
number of events. A window of 10 units with a half-life of 10 keeps about half
the weight of the last 10 units and a quarter of the 10 before that; an event
20 units old still contributes 0.25 of its value. That tail is why decay is
smoother than a window and why an old but massive item can still appear.

### Bayesian smoothing

Let \(\bar v_i\) be the mean value of item \(i\), \(n_i\) its event count, and

$$
\mu=\frac{1}{\lvert E\rvert}\sum_{e\in E} v_e
\qquad (6)$$

the global mean over all events. The smoothed score is

$$
S_i=\frac{\sum_{e:\,i_e=i} v_e + m\mu}{n_i+m},
\qquad (7)$$

where \(m\ge 0\) is the prior count. Equation (7) is a convex combination of
the item mean and the global mean:

$$
S_i=\frac{n_i}{n_i+m}\,\bar v_i+\frac{m}{n_i+m}\,\mu.
\qquad (8)$$

At \(m=0\) the score is the raw mean. As \(m\to\infty\) every score tends to
\(\mu\). The weight on the item's own mean is \(n_i/(n_i+m)\), so an item needs
roughly \(m\) events before its own average dominates the prior. This is the
posterior mean of a normal-normal model. If \(y_i\sim N(\theta_i,\sigma^2/n_i)\)
and \(\theta_i\sim N(\mu,\tau^2)\), the posterior mean is (7) with

$$
m=\frac{\sigma^2}{\tau^2}.
\qquad (9)$$

A noisy value distribution (large \(\sigma^2\)) or a tight prior across items
(small \(\tau^2\)) both increase \(m\) and increase shrinkage. In practice \(m\)
is tuned on a validation split; the demo uses \(m=5\) because it makes the
single-event item visibly move without erasing the signal.

### Ranking and ties

The recommender returns the seen items ordered by score. Define the order

$$
i\prec j \iff S_i>S_j\ \text{or}\
\left(S_i=S_j\ \text{and}\ i<j\right).
\qquad (10)$$

The id tie-break makes the output deterministic. It also creates a small
exposure advantage for low ids when many scores are tied, which is harmless in
a demo and worth randomising in production.

## Code walkthrough

The file has one class, `Popularity`, and no stochastic component, so there is
no seed. The helpers validate the event matrix and the three hyperparameters;
`fit` computes one of four score vectors; `recommend` sorts the seen items.

### Parsing the event log

Two-column input is the common implicit-feedback case.

```python
    if array.shape[1] == 3:
        values = array[:, 1]
        times = array[:, 2]
    else:
        values = np.ones(len(array))
        times = array[:, 1]
```

The branch is decided by width, not by a flag, so a caller with implicit events
writes `(item, time)` and a caller with ratings writes `(item, value, time)`.
The columns are then checked independently: item ids must be integral and
non-negative, values finite and positive, times finite and non-negative. That
ordering matters because `np.bincount` silently accepts negative ids as a
wrapped index on some platforms and because a zero value would make a decayed
event vanish without an error.

```python
    if array.ndim != 2 or array.shape[0] < 1:
        raise ValueError("events must be a non-empty two-dimensional array")
    if array.shape[1] not in (2, 3):
        raise ValueError("events must have two or three columns")
```

The shape check runs before any column is sliced, so a one-dimensional list of
events fails with a message about the matrix rather than an `IndexError`. The
`try` around `np.asarray` catches ragged input and re-raises the same
`ValueError`.

### Counting once

Every variant starts from the same two vectors.

```python
        self.seen_ = np.zeros(self.n_items_, dtype=bool)
        self.seen_[items] = True
        counts = np.bincount(items, minlength=self.n_items_).astype(float)
        totals = np.bincount(
            items, weights=values, minlength=self.n_items_)
```

`np.bincount` is the right primitive: it is linear in the number of events and
returns a dense vector of length `n_items`. The `minlength` argument is what
keeps the output aligned with the item ids; without it an item with the largest
id but no event would shorten the vector. `counts` and `totals` are computed
even for variants that only need one of them, because the cost is negligible
and the code stays uniform. `seen_` is the mask that keeps unseen items out of
the ranking.

### The four scores

The global and recent branches differ by a mask.

```python
        if self.variant == "global":
            scores = totals
        elif self.variant == "recent":
            cutoff = times.max() - self.window
            selected = times >= cutoff
            scores = np.bincount(
                items[selected], weights=values[selected],
                minlength=self.n_items_)
```

The cutoff is relative to the latest event, not to the current clock, which is
what makes the result reproducible from a stored log. `>=` includes an event
exactly at the window boundary; `>` would make the window one unit shorter than
requested. The masked `bincount` keeps the same item axis because `minlength`
is passed again.

The decay branch is one vectorised power.

```python
        elif self.variant == "time_decay":
            age = times.max() - times
            weights = values * 0.5 ** (age / self.half_life)
            scores = np.bincount(
                items, weights=weights, minlength=self.n_items_)
```

`0.5 ** (age / half_life)` is the half-life form of the exponential. Computing
`age` first is not necessary but makes the formula match equation (3) and
avoids repeating `times.max()`. The weights can underflow to zero for events
many half-lives old; that is the intended behaviour, not a bug, because the
contribution is below float precision anyway.

The Bayesian branch only touches seen items.

```python
        else:
            prior = float(totals.sum() / len(values))
            scores = np.zeros(self.n_items_)
            scores[self.seen_] = (
                (totals[self.seen_] + self.prior_count * prior)
                / (counts[self.seen_] + self.prior_count))
```

`totals.sum() / len(values)` is the mean value per event, not the mean of item
means. Those differ when items have different counts, and the event mean is the
correct prior for a new event. The mask `[self.seen_]` avoids a divide by zero
when `prior_count` is zero, since unseen items have `counts == 0`; their score
stays at the initialised zero and `recommend` filters them out.

### Ranking

`np.lexsort` expresses the tie-break in one line.

```python
        seen = np.flatnonzero(self.seen_)
        order = np.lexsort((seen, -self.scores_[seen]))
        return seen[order[:k]]
```

The last key is the primary key, so `-scores` sorts descending and `seen`
breaks ties by ascending id. `flatnonzero` is the list of eligible items; the
scores are gathered in that order, sorted, and mapped back to ids. Slicing
before the gather would be wrong: `order[:k]` indexes positions in the filtered
array, not item ids, which is why the final gather is `seen[order[:k]]`.

### What the demo checks

The demo computes each expected vector independently and compares.

```python
    decay = np.zeros(6)
    for item, value, time in events:
        decay[int(item)] += value * 0.5 ** ((99.0 - time) / 10.0)
    expected["time_decay"] = decay
```

A hand-written loop is the right reference for a vectorised formula: it uses
the same equation but a different code path, so a broadcasting mistake in the
class shows up as a mismatch. The global and recent vectors are written out as
literal arrays, and the Bayesian vector is recomputed from `totals`, `counts`
and the prior mean.

```python
    plain = Popularity("bayesian_smoothing", prior_count=0.0).fit(events)
    assert np.allclose(plain.scores(), totals / counts)
    heavy = Popularity(
        "bayesian_smoothing", prior_count=1e6).fit(events)
    assert np.allclose(heavy.scores(), values.mean(), atol=1e-4)
```

These two limits pin the shrinkage from both ends. With `prior_count=0` the
score must equal the raw item mean, so the formula must reduce to
`total / count`. With a huge prior every score must approach the global event
mean, which checks the direction and normalisation of the prior term. A sign
error or a missing `m` fails one of the two.

## Complexity

Let \(n\) be the number of events and \(I\) the number of items. `fit` is
\(O(n+I)\): one pass over the events for the masks and sums, and one pass over
the items to write the score vector. Memory is \(O(I)\) for the scores, the
counts and the seen mask, plus \(O(n)\) for the validated event matrix that the
caller already owns.

`recommend` is \(O(I\log I)\) for the full sort, which dominates when the
catalogue is large. A top-\(k\) selection can be done in \(O(I)\) expected
time with `np.argpartition`, followed by an \(O(k\log k)\) sort of the
candidates; the current code chooses the simpler full sort because \(I\) is
small in the demo. If `k` is much smaller than \(I\), partition first and sort
only the shortlist.

The demo's counts are 31 events, 6 items, 100 time units, a window of 10, a
half-life of 10, a prior count of 5, 24 malformed calls, and one fit per
variant plus four auxiliary fits. Wall-clock time is machine-dependent and is
not part of the contract.

## Failure modes

1. **Popularity is a feedback loop.** Items that are shown get clicked, and
   clicks raise their score, so they are shown more. The loop is invisible in
   offline logs because the log contains only the exposure the old system
   chose. Diagnose by comparing against randomised traffic, inverse-propensity
   weights, or a holdout where exposure was uniform. A popularity baseline can
   look excellent and still be a poor policy.

2. **Global counts favour the past.** An item with years of accumulated events
   outranks a new item with a burst of interest. The list becomes a museum.
   Check the age distribution of the top items; if the median age is far above
   the catalogue's, switch to `recent` or `time_decay`.

3. **Recency windows are sparse.** A window of one day on a small site can
   contain no events, and then every seen item scores zero. The tie-break
   decides the list, which is arbitrary. Monitor the fraction of events inside
   the window and fall back to `global` when coverage is below a threshold.

4. **Decay behaves badly at the boundaries.** An event exactly at the window
   edge is included by `>=`; a half-life in the wrong units (days versus
   seconds) makes every weight either one or zero. Verify the unit of the
   timestamp column before tuning, and plot the weight of a known event.

5. **Bayesian smoothing is not scale-free.** The pseudo-count \(m\) is in units
   of events, but its effect depends on the spread of values. A prior of 5 is
   aggressive for a 1–5 rating and negligible for a play count in the
   thousands. Standardise the values or choose \(m\) per value scale.

6. **Heavy users and bots dominate the sum.** One account with a million
   events can pin an item to the top. Deduplicate by user and item, cap the
   per-user count, or switch to binary events. The baseline has no notion of a
   user, so it cannot correct this on its own.

7. **Ties create silent exposure bias.** When many items share a score, the
   ascending-id tie-break always shows the same low ids. Shuffle ties with a
   seeded permutation, or add a tiny deterministic hash of the item id, so the
   policy does not entrench an arbitrary subset.

8. **Offline evaluation leaks the future.** A random train/test split puts
   events from the same session on both sides, and popularity computed on the
   full log sees the test period. Use a temporal split: fit on events before a
   cutoff and evaluate on later events. Otherwise the baseline's offline score
   is optimistic and its online performance disappoints.

9. **Cold items never enter the list.** A new item has no events, so no
   popularity variant can rank it. That is correct for the estimator and wrong
   for the business. Add content features, exploration traffic, or a
   deliberate new-item slot; the baseline cannot solve the cold-start problem.

10. **The metric rewards the wrong quantity.** Popularity maximises clicks, not
    satisfaction, diversity or revenue. If the objective is long-term retention,
    a click-optimised baseline can be actively harmful. State the metric before
    choosing the score, and keep a diversity or novelty constraint in the
    re-ranking step.

## Applications

- **The first baseline for every recommender.** Fit it before any collaborative
  model. If matrix factorisation cannot beat it on a temporal holdout, the
  factorisation is not ready.
- **News, releases and trends.** `recent` and `time_decay` are the default
  non-personalised shelves for breaking stories, new albums and seasonal
  products, where the relevant horizon is short.
- **Cold-start fallback.** A new user has no history; popularity is the safest
  prior until enough events arrive. A new item has no interactions; content
  features or exploration take over.
- **Star ratings and reviews.** `bayesian_smoothing` is the IMDb weighted
  rating: it stops a single five-star review from topping the chart and gives
  the ranking a stable ordering.
- **Candidate generation.** Even a personalised ranker often starts from a
  popular pool of a few hundred items, then re-ranks with user features. The
  baseline is the first stage, not the competitor.
- **Sanity checks and monitoring.** A sudden change in the popularity list is
  an incident signal: a bot, a broken logger or a pricing error. The baseline is
  cheap enough to recompute every minute.
- **Where it is a trap.** Personalised feeds, long-tail discovery, marketplaces
  with supply constraints, and any setting where exposure is itself the
  treatment. Popularity reinforces the status quo; it is a baseline, not a
  policy.

## References

- Cremonesi, Koren and Turrin (2010), *Performance of Recommender Algorithms
  on Top-N Recommendation Tasks*. Shows how strong a popularity baseline is on
  top-N metrics, and why many reported gains disappear against it.
- Steck (2011), *Item Popularity and Recommendation Accuracy*. Quantifies the
  popularity bias of collaborative filters and the accuracy cost of correcting
  it.
- Jannach, Lerche and Kameh (2018), *Recommending Based on Implicit Feedback*.
  A survey of implicit-feedback methods that treats popularity as the reference
  point and discusses temporal weighting.
- Abdollahpouri, Burke and Mobasher (2019), *Managing Popularity Bias in
  Recommender Systems with Personalized Re-ranking*. The feedback-loop and
  fairness view of popularity, with re-ranking remedies.
- Ekstrand, Riedl and Konstan (2011), *Collaborative Filtering Recommender
  Systems*. The textbook treatment of non-personalised baselines and evaluation
  protocols.
- Wilson (1927), *Probable Inference, the Law of Succession, and Statistical
  Inference*. The score interval behind the smoothed-rate alternative to the
  Bayesian average.
