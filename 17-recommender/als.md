# Implicit ALS — confidence-weighted factors for what people actually did

Implicit feedback has no ratings. A click, a play or a purchase is a positive
signal, and everything else is unknown. Implicit ALS treats every missing pair
as a weak negative, gives each observed pair a confidence that grows with its
strength, and factors the resulting preference matrix by alternating least
squares. The model is the same biased-free factor model as explicit MF, but the
loss and the data assumption are different.

This atom implements three variants. `implicit_als` is the Hu-Koren-Volinsky
confidence `1 + alpha * R`. `weighted_als` accepts a separate confidence
matrix for dwell time, play counts or business weights. `bm25_weight` applies
BM25 weighting to the interaction matrix before the same ALS, which downweights
popular items and long user histories.

The demo builds 8 users and 6 items in two taste groups, holds out one item per
group, and fits each variant with two factors. All three recommend the held-out
item first: item 2 for user 2 and item 5 for user 6. The implicit and weighted
variants are identical when the weights equal the counts, with loss falling
from 99.670 to 5.115. BM25 changes the effective weights and lowers its own
loss from 112.770 to 4.448. The BM25 weight of the frequent item 0 is 1.673
against 1.059 for the rarer item 2 for the same user. All 25 malformed calls
are refused, and two runs are identical.

## Intuition

Explicit ratings tell you both what a user likes and what they do not: a
one-star rating is a negative signal. Implicit feedback only tells you what a
user did. A missing click can mean "not interested", "not shown" or "not
noticed", and treating all three as negative is wrong. The confidence trick is
a compromise: every missing pair is a negative with weight one, and every
observed pair is a positive with weight `1 + alpha * strength`. The model
learns to rank observed items above unobserved ones without claiming that
every unobserved item is hated.

The confidence scale `alpha` controls how hard the model works to separate the
two. A large `alpha` makes observed interactions dominate, and the factors fit
the positive pairs closely; a small `alpha` makes the model smoother and more
willing to leave positives misranked. This is the main knob and the one to
tune first. Unlike the explicit model, there is no global mean or bias: the
preference target is zero or one, so the factors themselves encode the
ranking.

The ALS step is the same idea as in explicit MF, but it becomes simpler because
every user-item pair has a target and a confidence. There are no missing
entries in the objective: the zeros are real zeros with weight one. For a fixed
item side, each user's factors solve one weighted ridge regression, and the
normal equations are a `k`-by-`k` system. Alternating the two sides decreases
the objective every sweep.

BM25 enters before the factorisation. Raw counts let a power user with
thousands of plays dominate the factors, and they let a blockbuster dominate
the item side. BM25 applies two corrections from information retrieval: an
inverse-document-frequency term that downweights items that many users touched,
and a length normalisation that downweights users with long histories. The
result is a matrix of weights in a comparable range, which is then fed to the
same ALS. It is a feature transformation, not a different model.

Why does this work at all? The factor model is a low-rank prior on the
preference matrix. If two items are liked by the same users, they share a
direction in factor space, and a user who likes one gets a high score for the
other. The confidence weights decide how much each observation can move the
factors. The missing entries provide the negative pressure that keeps the
factors from collapsing onto the positive pairs.

## Variants

| variant | confidence | extra input | best for |
|:--|:--|:--|:--|
| `implicit_als` | `1 + alpha * R` | none | clicks, plays, counts |
| `weighted_als` | `1 + alpha * W` | weight matrix | dwell time, revenue |
| `bm25_weight` | `1 + alpha * BM25(R)` | none | popularity-heavy data |

- **`implicit_als`** — the reference model. The preference is binary and the
  confidence is linear in the interaction strength. It is the right default
  when the matrix contains counts and no better weight is available. In the
  demo it recovers the held-out item in both taste groups with two factors and
  25 sweeps.

- **`weighted_als`** — the same solver with a separate weight matrix `W`. The
  preference is still `R > 0`; only the confidence changes. Use it when a play
  count is not the right strength: a ten-second preview and a full listen
  should not have the same weight, and a purchase should outweigh a view. The
  demo passes `W = R`, so its scores are identical to `implicit_als`; that
  identity is asserted.

- **`bm25_weight`** — transform `R` with BM25, then run the implicit model on
  the transformed weights. The inverse document frequency downweights items
  that many users touched, and the length normalisation downweights users with
  long histories. It is the standard preprocessing in the `implicit` library
  and a strong defence against popularity bias. The demo's item 0 is touched
  by four users and item 2 by three, but item 0 also has a larger count for
  user 0, so its weight is 1.673 against 1.059.

All variants share `fit(R, weights=None)`, `scores(user)`,
`recommend(user, k=10, exclude_seen=True)` and the attributes `loss_`,
`weights_`, `confidence_`, `preference_`, `observed_`, `user_factors_` and
`item_factors_`. `R` is a dense non-negative matrix with zero marking no
interaction. `weights` is required by `weighted_als`, refused by the others,
and must be zero wherever `R` is zero. Scores are the dot product of the user
and item factors, with no mean or bias.

## Derivation

### Preferences and confidence

Let \(r_{ui}\ge 0\) be the interaction strength and let

$$
p_{ui}=\mathbf{1}\left[r_{ui}>0\right]
\qquad (1)$$

be the binary preference. The confidence is

$$
c_{ui}=1+\alpha r_{ui},
\qquad (2)$$

so an unobserved pair has confidence one and an observed pair has confidence
at least \(1+\alpha\). The constant one is what makes the model well defined
when almost every entry is missing: without it, an unobserved pair would carry
no weight and the objective would have no negative term.

For `weighted_als` the strength in (2) is replaced by \(w_{ui}\), and for
`bm25_weight` it is the BM25 weight derived below. The preference is always
binary; only the confidence changes.

### The objective

The factor model has no biases:

$$
\hat p_{ui}=x_u^{\top}y_i,
\qquad (3)$$

where \(x_u,y_i\in R^k\). The objective is the confidence-weighted squared
error plus a ridge penalty:

$$
L=\sum_{u=1}^{U}\sum_{i=1}^{I}
c_{ui}\left(p_{ui}-x_u^{\top}y_i\right)^2
+\lambda\left(\sum_u\lVert x_u\rVert^2+\sum_i\lVert y_i\rVert^2\right).
\qquad (4)$$

Every pair is in the sum, including the unobserved ones. That is the key
difference from explicit MF, where only the observed entries enter. The
unobserved pairs are not ignored; they are the negative examples, held at a
lower confidence so they do not overwhelm the positives.

### The ALS update

Fix the item factors \(Y\) and let \(C_u=\mathrm{diag}(c_{u1},\dots,c_{uI})\).
The terms involving user \(u\) are

$$
L_u=\left(p_u-Yx_u\right)^{\top}C_u\left(p_u-Yx_u\right)
+\lambda x_u^{\top}x_u.
\qquad (5)$$

Setting the gradient to zero gives the normal equations

$$
\left(Y^{\top}C_uY+\lambda I\right)x_u=Y^{\top}C_up_u.
\qquad (6)$$

The matrix is \(k\times k\) and positive definite because \(\lambda>0\), so
one `np.linalg.solve` per user is enough. The item update is the mirror image:

$$
\left(X^{\top}C_iX+\lambda I\right)y_i=X^{\top}C_ip_i,
\qquad (7)$$

where \(C_i\) is the diagonal of confidences for item \(i\) and \(p_i\) is its
column of preferences.

A useful rearrangement is

$$
Y^{\top}C_uY=Y^{\top}Y
+\alpha\,Y^{\top}\mathrm{diag}(r_u)Y,
\qquad (8)$$

which lets an implementation precompute \(Y^{\top}Y\) once per sweep and add a
per-user correction, instead of forming a new weighted product for every user.
This file uses the direct form \(Y^{\top}(c_u\odot Y)\) because the demo is
small and the direct form is easier to read; at production scale, (8) is the
difference between a dense \(O(Ik^2)\) product per user and a sparse update
over the user's observed items.

Each block solve is exact, so the objective in (4) decreases on every user
sweep and every item sweep. The demo records the objective, not the RMSE, so
the monotone decrease is visible even when the ranking changes.

### BM25 weighting

BM25 borrows two ideas from text retrieval. The inverse document frequency of
item \(i\) is

$$
\mathrm{idf}_i=\log\left(1+\frac{U}{1+n_i}\right),
\qquad (9)$$

where \(n_i\) is the number of users who touched item \(i\). An item touched by
every user has a small idf; a rare item has a large one. The weight for user
\(u\) and item \(i\) is

$$
w_{ui}=\mathrm{idf}_i\,
\frac{(k_1+1)\,r_{ui}}
{k_1\left(1-b+b\,\lvert I_u\rvert/\bar\ell\right)+r_{ui}},
\qquad (10)$$

where \(\lvert I_u\rvert\) is the user's history length, \(\bar\ell\) is the
average history length, \(k_1\) controls term-frequency saturation and
\(b\in(0,1]\) controls length normalisation. The numerator grows with the
count but saturates: doubling a count from one to two matters much more than
doubling it from a hundred to two hundred. The denominator grows with the
user's history length, so a power user's individual interactions count less.

The transformed matrix keeps the support of \(R\): a zero stays zero. That is
important because the preference must remain binary. The weights are then
plugged into (2) in place of \(r_{ui}\), and the rest of the algorithm is
unchanged.

### Scoring and ranking

The score of item \(i\) for user \(u\) is the dot product

$$
s_{ui}=x_u^{\top}y_i.
\qquad (11)$$

There is no global mean or bias to add, and no sigmoid to calibrate the score
to a probability; it is a ranking score. `recommend` sorts the scores in
descending order, excludes items the user touched in training, and breaks ties
by ascending item id. The exclusion is important: without it, the model's
highest scores are usually the items the user already interacted with, which
are not useful recommendations.

## Code walkthrough

The file has one class, `ImplicitALS`, one BM25 helper, and the validation
functions. `fit` builds the preference, confidence and weight matrices, then
runs the alternating solves. `scores` and `recommend` read the factors. There
is no bias, no global mean and no stochastic training loop: the only randomness
is the initial factor matrix.

### BM25 weighting

The helper is a single vectorised expression.

```python
    users = R.shape[0]
    lengths = (R > 0.0).sum(axis=1).astype(float)
    average = lengths.mean()
    frequency = (R > 0.0).sum(axis=0).astype(float)
    idf = np.log(1.0 + users / (1.0 + frequency))
    denominator = (k1 * (1.0 - b + b * lengths[:, None] / average)
                   + R)
    values = idf[None, :] * (k1 + 1.0) * R / denominator
```

`lengths` is \(\lvert I_u\rvert\), `frequency` is \(n_i\), and `average` is
\(\bar\ell\). The `1.0 +` inside the logarithm keeps the idf positive even
when every user touched the item. The denominator broadcasts the user length
down the rows and adds the count elementwise. The final `np.where` masks the
missing entries back to zero, so the support is preserved.

### Confidence

The confidence transform is one line after the weight matrix is chosen.

```python
        self.confidence_ = 1.0 + self.alpha * self.weights_
```

The one is the confidence of an unobserved pair. Without it, the objective
would only see the positives and the factors would grow without bound. The
`weights_` matrix is stored on the object so a caller can inspect what BM25 or
a custom weighting actually produced; `confidence_` is the matrix the solver
uses.

### The user solve

Each user is a weighted ridge regression.

```python
            for user in range(self.n_users_):
                confidence = self.confidence_[user]
                weighted_items = self.item_factors_ * confidence[:, None]
                left = self.item_factors_.T @ weighted_items + identity
                right = self.item_factors_.T @ (
                    confidence * self.preference_[user])
                self.user_factors_[user] = np.linalg.solve(left, right)
```

`weighted_items` is \(C_uY\), formed by scaling each item row by its
confidence. `left` is \(Y^{\top}C_uY+\lambda I\), and `right` is
\(Y^{\top}C_up_u\). The `identity` matrix is built once before the sweep, so
the only per-user allocation is the small normal-equation matrix. `np.linalg.solve`
is preferred over an explicit inverse: it is faster and numerically better
conditioned.

The item solve is the transpose of the same code.

```python
            for item in range(self.n_items_):
                confidence = self.confidence_[:, item]
                weighted_users = self.user_factors_ * confidence[:, None]
                left = self.user_factors_.T @ weighted_users + identity
                right = self.user_factors_.T @ (
                    confidence * self.preference_[:, item])
                self.item_factors_[item] = np.linalg.solve(left, right)
```

The confidence is now a column, and the preference is the item's column of the
binary matrix. The two loops are the only place the algorithm touches the data;
everything else is bookkeeping.

### The objective

The loss is recomputed after each full sweep.

```python
        residual = self.preference_ - self.user_factors_ @ (
            self.item_factors_.T)
        error = float(np.sum(self.confidence_ * residual ** 2))
        penalty = float(self.regularization * (
            np.sum(self.user_factors_ ** 2)
            + np.sum(self.item_factors_ ** 2)))
        return error + penalty
```

The residual is the full \(U\times I\) matrix, including the unobserved pairs.
Multiplying by the confidence matrix weights each squared error before the sum.
The penalty is the same ridge term as (4). This is an \(O(UI)\) computation per
sweep, which is negligible next to the \(O(UIk^2)\) solves for a small \(k\),
but it would be the dominant cost if the matrix were huge and the factors tiny.

### Ranking

The recommendation path excludes seen items before sorting.

```python
        scores = self.scores(user).copy()
        if exclude_seen:
            scores[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]
```

`-np.inf` is the sentinel for an item the user already touched. `np.isfinite`
filters both those and any non-finite score from an ill-conditioned fit, and
`np.lexsort` orders by score descending with the item id as the tie-break. The
final gather maps positions back to item ids; slicing `order` without the
gather would return positions.

### What the demo checks

The weighted invariant is the sharpest test in the file.

```python
    assert np.allclose(models["weighted_als"].scores(2),
                       models["implicit_als"].scores(2))
```

When the custom weights equal the counts, `weighted_als` must reduce exactly to
`implicit_als`: same preference, same confidence, same initial factors, same
solves. A mismatch means the weight path is doing something the implicit path
is not, such as adding a different offset or normalising the weights twice.

The BM25 check uses a crafted matrix to isolate the idf.

```python
    probe = np.array([[1.0, 1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0, 0.0],
                      [0.0, 1.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0, 1.0]])
    probe_weights = _bm25_weights(probe, 1.2, 0.75)
    assert probe_weights[0, 0] > probe_weights[0, 1]
```

In the probe, user 0 touches items 0 and 1 with the same count and the same
history length. Item 0 is touched by one user in total and item 1 by three, so
the idf must make item 0's weight larger. This is a clean test of the
direction of the idf term, independent of the demo's larger counts.

## Complexity

Let \(U\) be users, \(I\) items, \(k\) factors and \(E\) sweeps. One user sweep
costs \(O(UIk^2+Uk^3)\): building \(Y^{\top}C_uY\) for every user is
\(O(UIk^2)\) in the dense form, and each of the \(U\) solves is \(O(k^3)\).
One item sweep is the mirror, \(O(UIk^2+Ik^3)\). A full epoch is therefore
\(O(UIk^2+(U+I)k^3)\), which is linear in the number of pairs and cubic only
in the factor count.

The memory is \(O(UI)\) for the preference and confidence matrices and
\(O((U+I)k)\) for the factors. The dense confidence matrix is the practical
limit: at a million users and a million items it is a terabyte. Production
implementations keep `R` sparse, use the rearrangement in (8), and never
materialise the full confidence matrix; the confidence of an unobserved pair is
known to be one, so only the observed entries need storage.

BM25 adds \(O(UI)\) time and memory for the weighted matrix. Soft-impute and
the explicit MF solvers in the previous atom are not directly comparable: they
optimise a different objective on a different data assumption. Among the three
variants here, `implicit_als` and `weighted_als` have the same cost;
`bm25_weight` adds one pass over the matrix.

The demo's counts are 8 users, 6 items, 22 interactions, density 0.458, two
factors, 25 sweeps, three variants and 25 malformed calls. The implicit loss
falls from 99.670 to 5.115 and the BM25 loss from 112.770 to 4.448. Wall-clock
time is machine-dependent and is not part of the contract.

## Failure modes

1. **Zeros are not dislikes.** Treating every missing pair as a hard negative
   teaches the model that a user hates everything they have not clicked, which
   is false for an item that was never shown. The confidence of one is a soft
   negative, not a label. Diagnose by checking whether the model's scores for
   unshown items are systematically lower than for randomly shown items; if
   so, the exposure process is confounding the fit.

2. **Alpha is doing too much work.** A very large `alpha` makes the observed
   pairs dominate and the factors overfit; a very small one makes the model
   nearly indifferent and the recommendations close to random. Tune it on a
   held-out set of positives, not on the training loss, and report the
   sensitivity rather than a single value.

3. **Popularity bias survives the factors.** Even with confidence weighting,
   popular items have more positive evidence and tend to rank higher. BM25
   reduces the effect but does not remove it. Monitor the popularity
   distribution of the recommended lists and compare with the catalogue; if
   the top decile dominates, add a re-ranking or a coverage constraint.

4. **Power users dominate the factors.** A user with thousands of interactions
   contributes thousands of positive terms and can bend the item factors
   towards their personal taste. BM25's length normalisation is the standard
   remedy; a hard cap on the history length or a per-user weight is a blunter
   alternative.

5. **The confidence matrix does not fit in memory.** The dense \(U\times I\)
   matrix is the first thing to break at scale. Use a sparse representation,
   exploit the fact that unobserved confidence is one, and compute the normal
   equations from the observed entries only.

6. **A cold user or item has no factors.** A new user has no positives, so the
   model has no reason to place them anywhere; a new item has no interactions,
   so its factors are pure initialisation. Fall back to popularity, content
   features, or an exploration policy. Implicit ALS cannot recommend an item
   with no interactions.

7. **The evaluation metric is wrong.** RMSE on a matrix of zeros and ones is
   dominated by the zeros and says little about top-k quality. Use
   precision@k, recall@k, NDCG or mean average precision on held-out
   positives, and hold out by time rather than at random. The demo uses a
   single held-out positive per group as a smoke test, not as a benchmark.

8. **BM25's length normalisation over-corrects.** With `b = 1`, a user with a
   very short history gets a large denominator relative to the average and
   their interactions are downweighted. With `b = 0`, length is ignored and
   power users dominate again. The default 0.75 is a compromise; tune it with
   `k1` on a validation split.

9. **The factors are not identifiable.** As in explicit MF, rotating the
   factor space or scaling a user factor and the matching item factor leaves
   the scores unchanged. The ridge penalty picks one solution, but individual
   coordinates are not interpretable. Do not read a factor as a genre or a
   topic without a separate analysis.

10. **The recommendation filter hides the failure.** Excluding seen items is
    correct for serving and dangerous for debugging: if the model only ranks
    the training items highly, the filtered list can be arbitrary. Evaluate
    with and without the filter, and check that the held-out positive is
    actually in the candidate set before blaming the ranker.

## Applications

- **Clicks and plays.** The canonical use: a music service or video site has
  play counts and no explicit ratings, and implicit ALS turns them into user
  and item embeddings for retrieval and ranking.
- **E-commerce purchases and baskets.** A purchase is a strong positive; a
  view is a weak one. Use `weighted_als` to give the two different confidence,
  and BM25 to stop a few power shoppers from dominating the item factors.
- **News and content feeds.** Clicks are abundant but noisy, and popularity
  bias is severe. BM25 weighting plus a recency filter is a strong baseline
  before a sequence model.
- **Candidate generation.** The item factors are an embedding index; a
  two-stage recommender can retrieve the top few hundred items per user with
  approximate nearest neighbours and then re-rank with a heavier model.
- **Embeddings for downstream tasks.** The factors are a low-dimensional
  representation of users and items that can be used for clustering,
  visualisation or as features in a supervised model.
- **Where it is a trap.** Explicit star ratings, negative feedback, and
  datasets where the missing entries are genuinely negative. A matrix with more
  items than interactions, or a catalogue with heavy cold start, needs a
  different model or a content prior.

## References

- Hu, Koren and Volinsky (2008), *Collaborative Filtering for Implicit Feedback
  Datasets*. The confidence-weighted ALS objective and the original implicit
  model.
- Rendle, Freudenthaler, Gantner and Schmidt-Thieme (2009), *BPR: Bayesian
  Personalized Ranking from Implicit Feedback*. The pairwise alternative that
  samples negatives instead of weighting all of them.
- Robertson and Zaragoza (2009), *The Probabilistic Relevance Framework: BM25
  and Beyond*. The retrieval model behind the BM25 weighting.
- Steck (2019), *Embarrassingly Shallow Autoencoders for Sparse Data*. A strong
  closed-form baseline that often beats implicit ALS on top-k metrics and is
  worth including in any comparison.
- Koren and Bell (2011), *Advances in Collaborative Filtering*. The survey
  chapter that places implicit ALS among the neighbourhood, factor and
  hybrid models.
- Bayer, He, Kanagal and Rendle (2017), *A Generic Coordinate Descent Framework
  for Learning from Implicit Data*. The coordinate-descent view of the same
  objective, useful when the ALS normal equations are too expensive.
