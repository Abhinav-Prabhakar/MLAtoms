# Item-item collaborative filtering — recommend what co-occurs

Item-item collaborative filtering scores an unseen item by how similar it is to
the items a user already touched. The similarity is a property of the catalogue,
not of the user, so it can be computed once and reused for every request. Five
variants change only that similarity: raw co-occurrence, cosine, Jaccard,
significance shrinkage, and adjusted cosine on centred ratings.

The demo uses a 6-by-5 rating matrix with two taste groups and one held-out
item per group. There are 14 interactions and density 0.467. Item 0 co-occurs
with item 1 three times and item 2 twice, so its cosine row is
`[0, 1, 0.816, 0, 0]` and its Jaccard row is `[0, 1, 0.667, 0, 0]`.
Shrinkage with strength two gives `[0, 0.6, 0.408, 0, 0]`. Adjusted cosine
gives `[0, -0.947, 1, 0, 0]`: the same support, but a negative sign for item 1
because every user who rated both preferred item 0. With history `[0]`, cosine
recommends `[1, 2]` and adjusted cosine recommends `[2, 1]`. With history
`[0, 1]` every variant recommends item 2, the held-out item. All 24 malformed
calls are refused and the result is deterministic.

## Intuition

A user's history is a set of items. If two items tend to appear in the same
histories, they are similar, and a user who has one is a good candidate for the
other. That is the entire idea. It needs no latent factors and no gradient
descent: count how often each pair co-occurs, normalise the count, and score.

The count alone is a poor similarity. A blockbuster co-occurs with everything
because everyone watches it, so raw co-occurrence mostly measures popularity.
Dividing by the two item frequencies gives cosine, which asks whether the pair
co-occurs *more often than chance under independent margins*. Dividing by the
union gives Jaccard, which asks what fraction of the combined audience the pair
shares. Both remove the trivial effect of a large audience, and both still give
a noisy estimate when the shared audience is tiny.

Shrinkage attacks the noise directly. A pair with two shared users can have a
cosine of one by luck; a pair with two hundred shared users cannot. Multiplying
by `n / (n + lambda)` leaves well-supported pairs almost unchanged and pulls
poorly-supported pairs towards zero. It is the same empirical-Bayes idea as the
popularity prior, applied to a similarity instead of a mean.

Adjusted cosine changes the question from *do the same users touch both items*
to *do the same users feel the same way about both items*. It subtracts each
user's mean rating before correlating, so a user who rates everything four
stars contributes no signal, and a user who rates one item five and another one
one contributes a strong negative signal. That is the right similarity for
rating prediction, and the wrong one for pure co-occurrence: two items can be
touched by exactly the same users and still be opposites if those users
consistently prefer one over the other.

The scoring step is a weighted average. For a history of items, each candidate
gets the average of the history values weighted by similarity. A candidate that
is similar to several history items gets a stable estimate; a candidate linked
by one weak similarity gets a noisy one. That is why the denominator uses
absolute similarities: a negative similarity is evidence too, and it should
count towards the confidence of the estimate rather than cancel a positive one.

Item-item CF survives because it is explainable and cheap at serving time. The
similarity matrix is fixed per catalogue snapshot, so a request is a lookup and
a dot product. The recommendation can be shown as "because you bought X", which
users understand and engineers can debug. The price is memory: the matrix is
quadratic in the catalogue, and it has to be refreshed when the catalogue or
the behaviour changes.

## Variants

| variant | similarity | range | best for |
|:--|:--|:--|:--|
| `cooccurrence` | shared-user count | 0..U | quick baselines |
| `cosine` | count over norms | 0..1 | implicit feedback |
| `jaccard` | count over union | 0..1 | short histories |
| `shrinkage` | damped cosine | 0..1 | sparse co-ratings |
| `adjusted_cosine` | centred correlation | -1..1 | rating prediction |

- **`cooccurrence`** — the number of users who touched both items. It is the
  raw signal every other variant normalises, and it is useful as a diagnostic:
  if a pair has a high score only because both items are popular, the count
  will be high but cosine will not. It is not a good ranker on its own because
  it rewards blockbusters. In the demo item 0 and item 1 share 3 users, item 0
  and item 2 share 2, and items in different taste groups share none.

- **`cosine`** — divide the count by the geometric mean of the two item
  frequencies. This is the default for implicit feedback: it is bounded,
  symmetric, and cheap. It still over-rewards popular items somewhat, because
  the denominator grows only as the square root of the frequency. The demo's
  cosine of item 0 with item 1 is 1 because both appear in exactly the same
  three histories; with item 2 it is 0.816 because item 2 has two users.

- **`jaccard`** — divide the count by the size of the union. This is stricter
  than cosine when the items have very different frequencies: a rare item that
  appears in every history of a popular item gets a score near one under
  cosine but a low score under Jaccard if the popular item has many other
  users. Use it when histories are short and the union is a meaningful
  denominator.

- **`shrinkage`** — multiply cosine by `n / (n + lambda)`, where `n` is the
  co-occurrence count. The parameter is the number of shared users at which
  the similarity is halved. It is the standard significance weighting for
  item-item CF and the first thing to add when the catalogue is sparse. In the
  demo, strength two turns the perfect cosine of items 0 and 1 into 0.6 and
  the 0.816 of items 0 and 2 into 0.408.

- **`adjusted_cosine`** — subtract each user's mean rating, then correlate the
  centred ratings over users who rated both items. It is the only variant that
  uses the rating values rather than the support, so it is the right choice
  when the matrix contains explicit ratings. It can be negative: items 0 and 1
  have similarity -0.947 because the three co-raters all prefer item 0, while
  items 0 and 2 have similarity 1 because the two co-raters like both equally
  relative to their means.

All variants share `fit(X)`, `scores(history, values=None)`,
`recommend(history, k=10, values=None)` and `similar_items(item, k=10)`.
`X` is a dense user-by-item matrix with zero as the missing marker; item and
user counts must both be at least two, and at least one interaction is
required. `history` is a non-empty list of distinct item ids; `values` defaults
to ones, so implicit histories need only the ids. `scores` returns `nan` for
history items and for items with no similarity link. `similar_items` returns
only positive similarities.

## Derivation

### The support matrix

Let \(X\in R^{U\times I}\) be the user-by-item matrix, with \(x_{ui}>0\) when
user \(u\) interacted with item \(i\) and \(x_{ui}=0\) when the entry is
missing. The support matrix is the indicator of an interaction:

$$
b_{ui}=\mathbf{1}\left[x_{ui}>0\right].
\qquad (1)$$

The co-occurrence count of items \(i\) and \(j\) is the dot product of their
support columns:

$$
C_{ij}=\sum_{u=1}^{U} b_{ui}b_{uj},
\qquad (2)$$

and the item frequency is \(n_i=\sum_u b_{ui}\). The diagonal \(C_{ii}=n_i\)
is set to zero because an item is not its own neighbour. The whole matrix is
one product \(C=B^{\top}B\), which is the reason item-item CF is cheap to fit:
a single matrix multiply over a sparse or dense support matrix.

### Cosine and Jaccard

Cosine divides the co-occurrence by the geometric mean of the frequencies:

$$
s_{ij}^{\cos}=\frac{C_{ij}}{\sqrt{n_i n_j}}.
\qquad (3)$$

The denominator is the cosine of the two support vectors, so the score is the
cosine of the angle between the item columns. It is bounded in \([0,1]\) for
non-negative data and equals one when the two items appear in exactly the same
histories. Jaccard divides by the size of the union instead:

$$
s_{ij}^{\mathrm{jac}}=\frac{C_{ij}}{n_i+n_j-C_{ij}}.
\qquad (4)$$

The inclusion-exclusion in the denominator is what makes the range \([0,1]\)
and what makes Jaccard stricter for items of unequal frequency. Both scores
are monotone in \(C_{ij}\) for fixed margins, so they rank pairs similarly;
they differ when the margins differ.

### Shrinkage

A cosine estimated from \(n=C_{ij}\) shared users has variance that grows as
\(n\) shrinks. The significance weight

$$
w(n)=\frac{n}{n+\lambda}
\qquad (5)$$

leaves large-\(n\) pairs near one and sends small-\(n\) pairs towards zero,
with the half-way point at \(n=\lambda\). The shrunk similarity is

$$
s_{ij}^{\mathrm{shr}}=s_{ij}^{\cos}\,w(C_{ij}).
\qquad (6)$$

Equation (6) is not a probability; it is a damped score. The parameter
\(\lambda\) has the interpretation of a pseudo-count of shared users: a pair
needs about \(\lambda\) shared users before its raw cosine is trusted at half
weight. In the demo \(\lambda=2\) halves a pair with two co-raters and keeps
three quarters of a pair with six.

### Adjusted cosine

Adjusted cosine removes the user's global offset before correlating. Let
\(I_u=\{i:x_{ui}>0\}\) be the items user \(u\) rated, and

$$
\mu_u=\frac{1}{\lvert I_u\rvert}\sum_{k\in I_u} x_{uk}
\qquad (7)$$

the user's mean rating. The centred rating is \(a_{ui}=x_{ui}-\mu_u\) for
observed entries and zero otherwise. For a pair \(i,j\), let
\(U_{ij}=\{u:b_{ui}=b_{uj}=1\}\) be the co-raters. Then

$$
s_{ij}^{\mathrm{adj}}=
\frac{\sum_{u\in U_{ij}} a_{ui}a_{uj}}
{\sqrt{\sum_{u\in U_{ij}} a_{ui}^{2}}\,
 \sqrt{\sum_{u\in U_{ij}} a_{uj}^{2}}}.
\qquad (8)$$

The restriction to \(U_{ij}\) matters. If the denominator summed over every
rater of each item separately, two items with disjoint audiences but the same
centred pattern would get similarity one, which is not a co-rating signal.
Restricting both numerator and denominator to the users who rated both items
makes the score a genuine correlation over the shared audience. A pair with no
co-raters gets zero, and a pair whose centred vectors have zero norm (for
example, one user who rated both items identically) also gets zero.

Adjusted cosine is the correlation of deviations, so it answers a different
question from cosine. In the demo, every co-rater of items 0 and 1 prefers item
0, so the deviations point in opposite directions and the similarity is
negative, even though the support overlap is perfect. Items 0 and 2 have a
positive similarity because the users who rated both like both relative to
their means. A negative similarity is informative: it says the items appeal to
opposite tastes.

### Scoring a history

Let \(H_u\) be the items in the user's history and \(v_{ui}\) the value of
history item \(i\) (a rating, or one for implicit feedback). The score of a
candidate \(j\) is the similarity-weighted average

$$
\hat x_{uj}=
\frac{\sum_{i\in H_u} s_{ij}\,v_{ui}}
{\sum_{i\in H_u} \lvert s_{ij}\rvert}.
\qquad (9)$$

The absolute value in the denominator is deliberate. With non-negative
similarities, (9) is an ordinary weighted mean and lies between the smallest
and largest history values. With mixed signs, the denominator still measures
the total evidence, so a candidate with one strong negative link is not
treated as if it had no link at all. The score can then fall outside the
rating range; that is a property of the estimator, not a bug.

A candidate is eligible only if the denominator is positive and the candidate
is not already in the history:

$$
\mathrm{eligible}(j)=
\left[\sum_{i\in H_u}\lvert s_{ij}\rvert>0\right]
\;\text{and}\;[j\notin H_u].
\qquad (10)$$

Ineligible items get `nan` rather than zero, so a caller can distinguish "no
evidence" from "evidence of a low score". The ranking sorts the finite scores
in descending order and breaks ties by ascending item id. That tie-break is
deterministic and, like the popularity baseline, gives a small exposure
advantage to low ids when many candidates are tied.

## Code walkthrough

The file has one class, `ItemCF`. `fit` builds the support matrix once and
dispatches on the variant; `scores` turns a history into a score vector;
`recommend` sorts it; `similar_items` exposes the raw neighbourhood. The
adjusted-cosine branch is the only one with an explicit pair loop.

### The shared support

Every variant starts from the same three lines.

```python
        binary = (array > 0.0).astype(float)
        counts = binary.sum(axis=0)
        cooccurrence = binary.T @ binary
        np.fill_diagonal(cooccurrence, 0.0)
```

`binary` is the support matrix \(B\). `counts` is the per-item frequency
\(n_i\), and `cooccurrence` is \(B^{\top}B\). Zeroing the diagonal before any
normalisation is important: if the diagonal stays, `similar_items` can return
the item itself and the cosine denominator includes the item's own count
twice. The diagonal is zeroed again after the branch for the same reason, but
doing it here keeps every branch on the same footing.

### Cosine and Jaccard

The cosine branch is a guarded elementwise division.

```python
        elif self.variant == "cosine":
            scale = np.sqrt(np.outer(counts, counts))
            similarity = np.divide(
                cooccurrence, scale, out=np.zeros_like(cooccurrence),
                where=scale > 0.0)
```

`np.outer(counts, counts)` is the matrix of \(n_i n_j\), and the square root is
the denominator of (3). The `where` mask is not optional: an item with no
interactions has \(n_i=0\), and `0/0` would produce `nan` that propagates
through every later sum. `out=np.zeros_like` makes those entries zero, which is
the correct similarity for a cold item.

Jaccard uses the same count matrix with a different denominator.

```python
        elif self.variant == "jaccard":
            union = counts[:, None] + counts[None, :] - cooccurrence
            similarity = np.divide(
                cooccurrence, union, out=np.zeros_like(cooccurrence),
                where=union > 0.0)
```

The broadcasting is the whole implementation: `counts[:, None]` is a column,
`counts[None, :]` is a row, and the subtraction of `cooccurrence` applies
inclusion-exclusion elementwise. A pair with no users and no co-occurrence has
union zero and is masked to zero.

### Shrinkage

Shrinkage reuses the cosine and multiplies by the significance weight.

```python
            weight = cooccurrence / (cooccurrence + self.shrinkage)
            similarity = cosine * weight
```

The division is safe because `shrinkage` is validated as positive, so the
denominator is never zero. The weight is computed from the co-occurrence count,
not from the cosine, so it has the pseudo-count interpretation of (5). A pair
with no shared users gets weight zero and similarity zero.

### Adjusted cosine

The adjusted branch centres each user, then correlates co-rated pairs.

```python
        counts = observed.sum(axis=1)
        means = np.divide(
            X.sum(axis=1), counts, out=np.zeros(len(X)), where=counts > 0)
        centered = np.where(observed, X - means[:, None], 0.0)
```

`X.sum(axis=1)` is the sum of observed ratings because missing entries are
zero; dividing by the observed count gives the user mean. The `where` guard
handles a user with no interactions, which cannot occur after `fit` validation
but keeps the helper total. `np.where` writes the centred value only on
observed cells, so a missing entry stays zero instead of becoming
\(-\mu_u\).

The pair loop restricts both sides to the co-raters.

```python
                both = observed[:, left] & observed[:, right]
                if not np.any(both):
                    continue
                a = centered[both, left]
                b = centered[both, right]
                scale = np.linalg.norm(a) * np.linalg.norm(b)
```

`both` is the boolean co-rater mask \(U_{ij}\). Slicing with it gives the two
centred vectors over exactly the shared users, which is the numerator and the
denominators of (8). The `scale > 0` guard skips pairs whose centred vectors
are both zero, such as two items that every co-rater rated identically. The
loop is over the upper triangle only and mirrors the result, so the matrix is
symmetric by construction.

### Scores and ranking

The score method is equation (9) written once for all history items.

```python
        similarity = self.similarity_[items]
        numerator = (similarity * weights[:, None]).sum(axis=0)
        denominator = np.abs(similarity).sum(axis=0)
        result = np.full(self.n_items_, np.nan)
        linked = denominator > 0.0
        result[linked] = numerator[linked] / denominator[linked]
        result[items] = np.nan
```

`similarity` is the `(history, items)` slice of the matrix, so the sum over
axis zero contracts the history. The weight broadcast multiplies each row by
its history value. `np.full(..., np.nan)` is the sentinel for "no evidence";
writing `result[items] = np.nan` after the division removes the history items
even when they have a nonzero self-similarity through other history items.
That line is easy to forget and produces recommendations of items the user
already has.

Ranking filters the finite entries before sorting.

```python
        scores = self.scores(history, values)
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]
```

`np.isfinite` removes both `nan` and any infinite value from a pathological
input. `np.flatnonzero` gives the candidate ids, and `np.lexsort` sorts by
`-scores` first and by id second. The final gather maps positions back to ids;
slicing `order` before the gather would return positions, not items.

### What the demo checks

The similarity assertions are hand-computed from the small matrix.

```python
    assert np.isclose(adj.similarity_[0, 1], -25.0 / np.sqrt(697.0))
    assert np.isclose(adj.similarity_[0, 2], 1.0)
    assert np.isclose(adj.similarity_[1, 2], -1.0)
```

The fraction is the exact adjusted cosine of items 0 and 1: the numerator is
\(-25/36\) and the two squared norms are \(17/36\) and \(41/36\), so the
denominator is \(\sqrt{697}/36\). An exact fraction catches a centring bug that
a tolerance-based comparison with a loose constant would hide. The other two
assertions pin the sign: item 2 is positively correlated with item 0 and
negatively with item 1, which is the taste direction the demo is built around.

The cold-item check makes sure a zero column does not contaminate the ranking.

```python
    wide = np.zeros((6, 6))
    wide[:, :5] = data
    cold = ItemCF("cosine").fit(wide)
    assert cold.similar_items(5).size == 0
    assert 5 not in cold.recommend([0], k=10)
```

The extra column is never observed. Its count is zero, its similarity row is
zero after the `where` guard, and it never appears in a recommendation because
the denominator of (9) is zero. That is the correct behaviour for a cold item
and the reason the `where` masks matter.

## Complexity

Let \(U\) be the number of users and \(I\) the number of items. Building the
support matrix and the co-occurrence matrix costs \(O(UI^2)\) time and
\(O(I^2)\) memory for the similarity matrix, plus \(O(UI)\) for the input.
Cosine, Jaccard and shrinkage add \(O(I^2)\) elementwise work, which is
dominated by the product. Adjusted cosine also costs \(O(UI^2)\) in the worst
case because each of the \(I^2/2\) pairs scans \(U\) users; the Python loop adds
a constant factor that matters only for small \(I\), where the clarity is
worth it.

A query costs \(O(hI)\) for a history of length \(h\): gather the \(h\) rows,
weight them, and sum. Ranking costs \(O(I\log I)\) for the full sort, or
\(O(I)\) expected for a top-\(k\) partition followed by a sort of the
shortlist. `similar_items` costs \(O(I\log I)\) for the same reason. Memory at
serving time is the \(I^2\) matrix, which is the real constraint: at \(10^6\)
items a dense float matrix is \(4\times10^{12}\) bytes, so production systems
keep only the top neighbours per item or use a sparse representation.

The demo's counts are 6 users, 5 items, 14 interactions, density 0.467, five
variants, one fit per variant, and 24 malformed calls. The adjusted-cosine
fit does 10 pair comparisons over 6 users. Wall-clock time is
machine-dependent and is not part of the contract.

## Failure modes

1. **Popular items co-occur with everything.** Raw co-occurrence is mostly a
   popularity score: a blockbuster shares users with every other item. Cosine
   reduces the effect but does not remove it, because the denominator grows
   only as the square root of the frequency. Diagnose by comparing the
   co-occurrence rank with the cosine rank; if the top pairs are all
   blockbusters, switch to Jaccard or shrinkage.

2. **Sparse pairs produce perfect similarities.** A pair with one shared user
   and no other overlap has cosine one and adjusted cosine plus or minus one.
   The estimate is not wrong, it is uninformative. Diagnose by plotting
   similarity against co-occurrence count; if the high-similarity tail is all
   low-count pairs, add shrinkage or require a minimum count.

3. **Adjusted cosine measures taste, not co-occurrence.** Two items can share
   every user and still be opposites if those users consistently prefer one
   over the other. That is the intended behaviour for rating prediction and a
   surprise for implicit ranking. The demo's items 0 and 1 have similarity
   -0.947 despite perfect support overlap. Check the sign before feeding an
   adjusted matrix to a co-occurrence ranker.

4. **Zero is doing double duty.** The matrix uses zero for missing, so a
   genuine zero rating is indistinguishable from an absent one. If the rating
   scale includes zero or negative values, pass a separate observation mask or
   shift the scale. The current API refuses negative entries for exactly this
   reason.

5. **A cold item is invisible.** An item with no interactions has a zero
   similarity row and is never recommended, no matter how good it is. That is
   correct for collaborative filtering and wrong for a launch. Use content
   features, editorial placement, or an exploration slot; item-item CF cannot
   solve cold start.

6. **The user mean is estimated from too few ratings.** Adjusted cosine
   centres by the mean of the observed items. A user with one rating has a
   centred vector of zero and contributes nothing; a user with two ratings
   contributes a vector that is exactly antisymmetric. The similarity is then
   dominated by a handful of users. Require a minimum history length before
   using adjusted cosine, or shrink the user mean towards the global mean.

7. **A weak link wins the ranking.** Equation (9) averages over all history
   items, but a candidate linked by one high similarity and no other evidence
   can beat a candidate linked by many moderate similarities. That is the
   variance of a weighted average, not a bug. Inspect the number of links, and
   consider a minimum-support rule or a prior towards the user's mean.

8. **The similarity matrix goes stale.** The matrix is built from a snapshot.
   New interactions, new items and seasonal drift all change the true
   similarities, and a stale matrix silently serves the old catalogue. Refresh
   on a schedule, keep the fit timestamp, and monitor the fraction of requests
   whose history items are missing from the fitted catalogue.

9. **Popularity feedback entrenches the matrix.** Items recommended by the
   old matrix get more interactions, which raises their co-occurrence with
   everything, which keeps them recommended. The loop is the same as in the
   popularity baseline and is invisible in logs collected under the old
   policy. Evaluate on randomised traffic or with inverse-propensity weights.

10. **Offline evaluation leaks the future.** A random split puts interactions
    from the same session in both train and test, and a matrix fitted on the
    full log has already seen the test items. Use a temporal split: fit on
    interactions before a cutoff, recommend for users at the cutoff, and
    evaluate on later interactions only.

## Applications

- **E-commerce "customers also bought".** The canonical use: precompute item
  neighbours from baskets, then serve a carousel on the product page. The
  explanation is literal and the latency is a lookup.
- **Session-based recommendations.** A short history of item ids is enough for
  (9); no user profile is required. That makes item-item CF a strong baseline
  for anonymous traffic and the first stage of a session ranker.
- **Media and news.** Item-item similarity on co-views or co-reads is cheap to
  refresh and reacts to a new release as soon as it gets traffic. Use
  shrinkage to stop one enthusiastic reader from creating a spurious
  neighbourhood.
- **Explainability and debugging.** The nearest items are a human-readable
  reason for a recommendation. When a personalised model misbehaves, the
  item-item neighbourhood is a quick sanity check on what the catalogue thinks
  is related.
- **Candidate generation.** A two-stage recommender can use item-item CF to
  retrieve a few hundred candidates from the user's history, then rank them
  with a heavier model. The matrix is the retrieval index.
- **Rating prediction.** Adjusted cosine is a competitive neighbourhood
  method for explicit ratings, especially when the catalogue is small and the
  interpretability of the neighbours matters.
- **Where it is a trap.** Catalogues with millions of items and dense matrices,
  pure cold-start settings, and any task where the item's content matters more
  than its audience. Popularity bias and feedback loops also make it a poor
  sole policy for long-tail discovery.

## References

- Sarwar, Karypis, Konstan and Riedl (2001), *Item-Based Collaborative
  Filtering Recommendation Algorithms*. The paper that introduced item-item
  similarity, adjusted cosine and the weighted-average prediction.
- Linden, Smith and York (2003), *Amazon.com Recommendations: Item-to-Item
  Collaborative Filtering*. The industry case study that made the approach
  standard.
- Deshpande and Karypis (2004), *Item-Based Top-N Recommendation Algorithms*.
  The top-N formulation, the cosine and conditional-probability similarities,
  and the effect of neighbourhood size.
- Koren (2008), *Factorization Meets the Neighborhood: A Multifaceted
  Collaborative Filtering Model*. Combines neighbourhood similarities with
  latent factors and analyses the shrinkage of noisy similarities.
- Ning, Desrosiers and Karypis (2015), *A Comprehensive Survey of
  Neighborhood-Based Recommendation Methods*. The survey that places cosine,
  Jaccard, shrinkage and adjusted cosine in one framework.
- Cremonesi, Koren and Turrin (2010), *Performance of Recommender Algorithms
  on Top-N Recommendation Tasks*. The evaluation reminder that a tuned
  item-item baseline is hard to beat on top-N metrics.
