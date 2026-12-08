# Learning to rank — losses that optimise order

A recommender or a search engine does not need a score for each item in
isolation; it needs an order. A pointwise regressor can predict relevance well
and still put the wrong item first, because the metric depends on the whole
list. Learning to rank changes the training signal: compare items inside the
same query, weight the comparison by how much the metric would move, and let
the scorer see the list it is producing.

This atom implements six losses over one interface. `ranknet`, `lambdarank`,
`listnet`, `listmle` and `approx_ndcg` fit a linear scorer by gradient descent;
`lambdamart` fits boosted decision stumps to LambdaRank gradients. The demo
builds 40 queries of 8 items with 4 features and grades the items 4 down to 0.
Random scores reach NDCG@5 0.544. `ranknet` reaches 0.966, `lambdarank` 0.963,
`listnet` 0.965, `listmle` 0.963, `lambdamart` 0.960 and `approx_ndcg` 0.946.
The smooth objectives match a central-difference gradient to $2\times10^{-4}$,
LambdaRank's lambdas sum to zero per query, two runs with the same seed are
identical, and all 7 malformed calls are refused.

## Intuition

A ranking dataset is a collection of queries. Each query has a handful of
items, each item has a feature vector, and each item has a graded label: 0 for
irrelevant, 1 for marginal, up to 4 for the best answer. The labels are
comparable inside a query, not across queries, because one query may have five
relevant items and another none.

The metric is NDCG@k. It gives each position a discount, sums the gains of the
items the model puts in the top k, and divides by the gain of the ideal order.
Only the first k positions matter. Moving an item from position 20 to position
3 changes nothing if k is 10, and moving it from position 2 to position 1
changes a lot. A loss that treats every item independently cannot see either
change.

Pairwise losses compare two items from the same query. If item A is more
relevant than item B, the model should score A higher. RankNet makes that a
logistic classification problem. LambdaRank adds a weight: how much would
NDCG@k change if the two items swapped places? A pair at the top of the list
gets a large weight, a pair at the bottom gets almost none, and the model
spends its capacity where the metric lives.

Listwise losses compare whole lists. ListNet turns the scores and the labels
into distributions over items and minimises the cross-entropy between them.
ListMLE writes the probability of the label ordering under a Plackett-Luce
model and maximises it. ApproxNDCG replaces the non-differentiable sort with a
smooth rank, so the metric itself becomes the loss.

LambdaMART is the odd one out. It keeps the LambdaRank gradient but gives it to
a tree ensemble instead of a linear model. Each boosting round fits a stump to
the current lambdas, adds a shrunken copy to the score, and recomputes the
lambdas. The result can represent interactions that a linear scorer cannot.

The thread through all six is that the gradient has the same shape: one number
per item, positive for items that should move up and negative for items that
should move down. The variants differ in how that number is computed.

## Variants

| Variant | Scorer | Training signal | Main settings |
|:--|:--|:--|:--|
| `ranknet` | linear | logistic loss on discordant pairs | `n_iter`, `learning_rate` |
| `lambdarank` | linear | pair weight $\lvert\Delta_k\rvert$ | `n_iter`, `k` |
| `listnet` | linear | score vs label distributions | `tau`, `n_iter` |
| `listmle` | linear | Plackett-Luce likelihood of the label order | `n_iter` |
| `lambdamart` | boosted | lambdas as targets | `n_rounds`, `shrinkage`, `k` |
| `approx_ndcg` | linear | smooth NDCG with sigmoid ranks | `tau`, `n_iter` |

`ranknet` is the baseline. It ignores the metric and treats every discordant
pair equally, which is reasonable when the labels are clean and the cut-off is
not important. `lambdarank` is the metric-aware version and is usually the first
choice for a linear model. `listnet` and `listmle` use the whole list at once
and tend to be smoother, but they need a temperature or a well-defined label
order; ties in the labels make ListMLE's target ambiguous.

`lambdamart` is the strongest off-the-shelf ranker when features are dense and
interactions matter. It is also the slowest, because every boosting round
recomputes all pairwise deltas. `approx_ndcg` is for when NDCG itself is the
objective and a differentiable surrogate is acceptable; it is the only variant
whose loss is the metric rather than a proxy for it.

The `k` used in training should match the evaluation cut-off. A model trained
with `k=10` will spend effort on positions 6 to 10 even if the product only
shows five results.

## Derivation

### Metric

Let a query have items $1,\dots,m$, scores $s_i$ and gains
$g_i=2^{y_i}-1$. Let $\pi$ sort the items by decreasing score. Then

$$
\mathrm{DCG}_k(s,y)=\sum_{r=1}^{k}
\frac{g_{\pi_r}}{\log_2(1+r)},\qquad
\pi=\mathrm{argsort}(-s).
\qquad (1)$$

The ideal DCG sorts by the labels instead of the scores, and

$$
\mathrm{NDCG}_k(s,y)=
\frac{\mathrm{DCG}_k(s,y)}{\mathrm{IDCG}_k(y)}.
\qquad (2)$$

The exponential gain is why a label of 4 is worth 15 and a label of 1 is worth
1. The discount is why position 1 is worth a full unit and position 10 about
0.29.

### RankNet

For a pair with $y_i>y_j$, RankNet asks for $s_i>s_j$ through the logistic
loss

$$
L_{ij}=\log\left(1+e^{-(s_i-s_j)}\right).
\qquad (3)$$

The derivative with respect to the two scores is

$$
\frac{\partial L_{ij}}{\partial s_i}
=-\frac{1}{1+e^{s_i-s_j}},\qquad
\frac{\partial L_{ij}}{\partial s_j}
=+\frac{1}{1+e^{s_i-s_j}}.
\qquad (4)$$

The full loss sums (3) over every pair with different labels and divides by the
number of queries. Pairs with equal labels are skipped: the data does not say
which one should come first, and inventing an order adds noise.

### LambdaRank

LambdaRank keeps the pairwise logistic shape but multiplies each pair by the
NDCG change its swap would cause. Let $s^{(ij)}$ be the score vector with
$s_i$ and $s_j$ exchanged. Then

$$
\Delta_{ij}=
\frac{\left\lvert
\mathrm{DCG}_k(s^{(ij)},y)-\mathrm{DCG}_k(s,y)
\right\rvert}{\mathrm{IDCG}_k(y)}.
\qquad (5)$$

For $y_i>y_j$, the lambda is

$$
\lambda_{ij}=\Delta_{ij}\,\sigma(s_j-s_i),
\qquad (6)$$

and item $i$ receives $+\lambda_{ij}$ while item $j$ receives
$-\lambda_{ij}$. Summing over pairs gives one lambda per item, and the update
is gradient ascent on the metric:

$$
s\leftarrow s+\eta\lambda.
\qquad (7)$$

The implementation returns $-\lambda$ as the score gradient because the class
minimises its losses. The important difference from RankNet is that
$\Delta_{ij}$ is not differentiated. It is recomputed after every update and
treated as a constant during the step. LambdaRank is therefore not the gradient
of a scalar function; it is a direction field that points uphill on NDCG. That
is why its `loss_` records negative NDCG rather than a decreasing objective.

The swap delta is zero when the two scores are equal, because swapping equal
values leaves the sorted order unchanged. This is the cold-start problem: at
$s=0$ every lambda is zero, so a linear model initialised at zero never moves.
The implementation starts from small random scores for exactly this reason.

### ListNet

ListNet replaces the hard ordering with two distributions. With temperature
$\tau$,

$$
P_i=\frac{e^{s_i/\tau}}{\sum_j e^{s_j/\tau}},\qquad
Q_i=\frac{e^{y_i}}{\sum_j e^{y_j}}.
\qquad (8)$$

The loss is the cross-entropy

$$
L=-\sum_i Q_i\log P_i,
\qquad (9)$$

whose gradient is the difference of the two distributions:

$$
\frac{\partial L}{\partial s_i}
=\frac{P_i-Q_i}{\tau}.
\qquad (10)$$

A low temperature makes $P$ peak on the top-scoring item; a high temperature
flattens it. ListNet is a listwise analogue of softmax classification, with the
labels playing the role of the target distribution.

### ListMLE

ListMLE writes the probability of observing the label order directly. Let
$\pi$ sort the items by decreasing label. The Plackett-Luce likelihood of
that order under the scores is

$$
L=-\sum_{t=1}^{m}\log
\frac{e^{s_{\pi_t}}}{\sum_{u=t}^{m}e^{s_{\pi_u}}}.
\qquad (11)$$

The last term is zero because the final denominator contains one item. For each
position $t$, the suffix contributes a softmax; summed over positions, the
gradient is

$$
p_{t,u}=\frac{e^{s_{\pi_u}}}{\sum_{v=t}^{m}e^{s_{\pi_v}}},\qquad
\frac{\partial L}{\partial s_{\pi_u}}
=\sum_{t=1}^{u}p_{t,u}-1.
\qquad (12)$$

The implementation loops over the first $m-1$ positions, adds the suffix
softmax to every item still in the running, and subtracts one from the item
that actually occurred. That is the same pattern as a sequence model's
next-token loss.

Ties in $y$ are resolved by a stable sort on the original index. The loss is
still well defined, but the target order is arbitrary among tied items, which
is a modelling choice rather than a property of the data.

### ApproxNDCG

The sort in (1) has no derivative. ApproxNDCG replaces the rank of item $j$
with the expected number of items that outrank it under a sigmoid:

$$
\hat r_j=1+\sum_{i\ne j}\sigma\left(\frac{s_i-s_j}{\tau}\right).
\qquad (13)$$

When $s_i\gg s_j$ the sigmoid is 1 and item $i$ contributes a full position;
when $s_i\ll s_j$ it contributes nothing. The surrogate objective is

$$
L=-\frac{1}{\mathrm{IDCG}_k(y)}
\sum_j \frac{g_j}{\log_2(1+\hat r_j)}.
\qquad (14)$$

Write the derivative of the discount as

$$
c_j=\frac{g_j}{\mathrm{IDCG}_k(y)\,(1+\hat r_j)\ln 2\,
\left(\log_2(1+\hat r_j)\right)^2}.
\qquad (15)$$

Then, with $p_{ij}=\sigma_{ij}(1-\sigma_{ij})/\tau$ and
$\sigma_{ij}=\sigma((s_i-s_j)/\tau)$,

$$
\frac{\partial L}{\partial s_i}
=-c_i\sum_{j\ne i}p_{ij}+\sum_{j\ne i}c_j p_{ij}.
\qquad (16)$$

The first term is the effect of moving item $i$ on its own discount; the
second is its effect on everyone else's rank. The implementation builds the
matrix $p$, zeros its diagonal, and evaluates (16) as
`-c * rowsum + p @ c`.

### LambdaMART

LambdaMART uses the same lambdas as (6) but fits a stump instead of taking a
linear step. At round $t$,

$$
s^{(t)}=s^{(t-1)}+\nu h_t,\qquad
h_t=\mathrm{stump}\left(X;\lambda(s^{(t-1)})\right),
\qquad (17)$$

where $\nu$ is the shrinkage. The stump partitions the items on one feature
and predicts a constant in each leaf. This implementation fits the leaf value
as the mean lambda in the leaf,

$$
\gamma_{t,\ell}=\frac{1}{\lvert I_{t,\ell}\rvert}
\sum_{i\in I_{t,\ell}}\lambda_i,
\qquad (18)$$

which is the least-squares solution for a squared-error stump. The paper uses a
Newton ratio of first and second derivatives; the mean is the first-order
version and differs only by a per-leaf scale, which the shrinkage absorbs. The
paper also builds deeper trees, while this implementation uses depth-1 stumps
so the lambda-to-tree path stays visible; the boosting loop is otherwise the
same.

### Linear scorer

All five linear variants share the same parameter update. If $g_s$ is the
per-item score gradient, the chain rule through $s=Xw$ gives

$$
\nabla_w L=X^\top g_s/Q,
\qquad (19)$$

where $Q$ is the number of queries and $g_s$ is already averaged over
queries. The implementation computes `X.T @ grad_scores` after
`_score_gradient` has done the averaging. Forgetting that transpose is the
easiest bug in the file: the score gradient has one entry per row, while the
parameter gradient has one entry per feature.

## Code walkthrough

The file is laid out as metric, losses, stump, model, demo. Every loss returns
either a scalar or a scalar and a per-item gradient; the model only needs those
two shapes.

### Metric

`_dcg` sorts by score, cuts at $k$, and applies the exponential gain and the
log discount.

```python
def _dcg(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    order = np.argsort(-scores, kind="stable")[:k]
    gains = np.power(2.0, y[order]) - 1.0
    return float(np.sum(gains / np.log2(np.arange(2, len(order) + 2))))


def _ndcg(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    ideal = _dcg(y, y, k)
    return _dcg(scores, y, k) / ideal if ideal > 0.0 else 0.0
```

The ideal DCG calls `_dcg` with the labels as the ranking, which is why `y` is
passed twice. The guard against a zero ideal handles a query whose labels are
all zero: NDCG is undefined there, and returning zero is safer than dividing by
zero. The stable sort breaks score ties by index, so the metric is deterministic
even when the model produces equal scores.

### RankNet

The pairwise loop visits each unordered pair once and orients it by label.

```python
def _ranknet_gradient(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(scores)
    m = len(scores)
    for a in range(m):
        for b in range(a + 1, m):
            if y[a] == y[b]:
                continue
            hi, lo = (a, b) if y[a] > y[b] else (b, a)
            p = _sigmoid(scores[lo] - scores[hi])
            grad[hi] -= p
            grad[lo] += p
    return grad
```

`p` is $\sigma(s_{lo}-s_{hi})$, the probability that the less relevant item is
currently winning. When the pair is already ordered correctly and the margin is
large, `p` is near zero and the pair stops contributing. When the pair is
inverted, `p` is near one and the gradient is large. The signs are the ones in
(4): the high-relevance item gets a negative gradient, so gradient descent
raises its score.

### LambdaRank

The lambda loop differs from RankNet in one line: the weight.

```python
def _lambdas(scores: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """LambdaRank ascent direction: positive moves an item up the list."""
    lam = np.zeros_like(scores)
    m = len(scores)
    for a in range(m):
        for b in range(a + 1, m):
            if y[a] == y[b]:
                continue
            hi, lo = (a, b) if y[a] > y[b] else (b, a)
            delta = _swap_delta(scores, y, a, b, k)
            weight = delta * _sigmoid(scores[lo] - scores[hi])
            lam[hi] += weight
            lam[lo] -= weight
    return lam
```

`_swap_delta` computes (5) literally:

```python
    base = _dcg(scores, y, k)
    swapped = scores.copy()
    swapped[first], swapped[second] = swapped[second], swapped[first]
    return abs(_dcg(swapped, y, k) - base)
```

Recomputing the metric is more expensive than the closed-form
$(g_i-g_j)(d_i-d_j)$ used in production, but it is exact when one of the
items is outside the top $k$, and it is short enough to audit. The absolute
value matters: a swap can help or hurt NDCG, and LambdaRank wants the magnitude
of the change, not its sign.

### ListNet

The log-sum-exp form avoids underflow when the scores are large.

```python
def _listnet_loss(scores: np.ndarray, y: np.ndarray, tau: float) -> float:
    z = scores / tau
    q = _softmax(y)
    return float(np.logaddexp.reduce(z) - q @ z)


def _listnet_gradient(scores: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    p = _softmax(scores / tau)
    q = _softmax(y)
    return (p - q) / tau
```

`logaddexp.reduce(z)` is $\log\sum_j e^{z_j}$ without exponentiating the
largest term, and subtracting `q @ z` turns the cross-entropy into that
log-sum-exp minus the expected score. The gradient is the distribution
difference from (10), divided by the temperature. A small `tau` makes `P`
sharper; `Q` is fixed by the labels, so the gradient grows as the two
distributions separate.

### ListMLE

The suffix loop is a softmax over the items that have not been placed yet.

```python
    order = np.argsort(-y, kind="stable")
    loss = 0.0
    grad = np.zeros_like(scores)
    for t in range(len(order) - 1):
        tail = order[t:]
        z = scores[tail]
        lse = float(np.logaddexp.reduce(z))
        loss += lse - scores[order[t]]
        p = np.exp(z - lse)
        grad[tail] += p
        grad[order[t]] -= 1.0
    return loss, grad
```

At step `t`, `tail` is the set of items still eligible. The loss adds
$\log\sum e^s - s_{\pi_t}$, which is the negative log probability of picking
the correct item from the suffix. The gradient is the softmax `p` over the
suffix, with one subtracted from the item that was actually chosen. The loop
stops at `len(order) - 1` because the final suffix has one item: its loss is
zero and its gradient contribution cancels.

### ApproxNDCG

The pairwise sigmoid matrix gives every item a smooth rank.

```python
    diff = (scores[:, None] - scores[None, :]) / tau
    sig = _sigmoid(diff)
    ranks = 0.5 + np.sum(sig, axis=0)  # 1 + sum_{i != j} sigmoid, diagonal 0.5
    logr = np.log2(1.0 + ranks)
    disc = 1.0 / logr
    ideal = np.argsort(-y, kind="stable")
    idcg = float(
        np.sum(gains[ideal] / np.log2(1.0 + np.arange(1, m + 1)))
    )
    if idcg == 0.0:
        return 0.0, np.zeros_like(scores)
    loss = -float(np.sum(gains * disc)) / idcg

    ddisc = 1.0 / ((1.0 + ranks) * np.log(2.0) * logr**2)
    c = gains * ddisc / idcg
    p = sig * (1.0 - sig) / tau
    np.fill_diagonal(p, 0.0)
    grad = -c * np.sum(p, axis=1) + p @ c
    return loss, grad
```

The diagonal of `sig` is $\sigma(0)=0.5$, which is not a real comparison of an
item with itself. Adding 0.5 to the column sum cancels it, leaving
$1+\sum_{i\ne j}\sigma_{ij}$. The `np.fill_diagonal(p, 0.0)` line removes the
same self-comparison from the derivative; without it, every item would receive
a spurious contribution from its own rank. The `idcg == 0.0` guard handles a
query with no relevant items: NDCG is undefined there, and returning a zero
loss keeps the gradient finite. The final line is (16) in matrix form:
`-c * np.sum(p, axis=1)` is the first term, `p @ c` the second.

### Stump

The stump searches every feature and every midpoint, using prefix sums to score
a split in constant time.

```python
        for cut in range(1, n):
            if x[cut] == x[cut - 1]:
                continue
            left_n, right_n = cut, n - cut
            left_s, right_s = csum[cut - 1], total - csum[cut - 1]
            left_ss = csum2[cut - 1] - left_s**2 / left_n
            right_ss = (total2 - csum2[cut - 1]) - right_s**2 / right_n
            sse = left_ss + right_ss
```

`csum` and `csum2` are the prefix sums of the target and its square. For a
candidate cut, `left_s**2 / left_n` is the sum of squares explained by the left
leaf, so `csum2 - left_s**2 / left_n` is the residual sum of squares. Splits
between equal feature values are skipped because they cannot be reproduced at
prediction time. The best split is the one with the smallest total residual;
the leaf values are the two means.

### LambdaMART and the linear fit

LambdaMART recomputes the lambdas after every tree.

```python
        scores = 0.01 * self._rng.normal(size=len(y))
        for _ in range(self.n_rounds):
            lam = np.zeros(len(y))
            for idx in _split(groups):
                lam[idx] = _lambdas(scores[idx], y[idx], self.k)
            tree = _fit_stump(X, lam)
            scores += self.shrinkage * tree.predict(X)
            self.trees_.append(tree)
            self.loss_.append(-_mean_ndcg(scores, y, groups, self.k))
```

The initial `0.01` noise is not cosmetic. With all scores equal, every swap
delta is zero, so the first stump would fit a constant zero and the ensemble
would never leave the tie. The same reasoning applies to the linear variants:

```python
        # Distinct initial scores matter: LambdaRank has zero gradient when
        # every item is tied, because swapping tied items leaves NDCG alone.
        w = 0.01 * self._rng.normal(size=X.shape[1])
        for _ in range(self.n_iter):
            scores = X @ w
            grad_scores = _score_gradient(
                self.variant, scores, y, groups, self.k, self.tau
            )
            w -= self.learning_rate * (X.T @ grad_scores)
            self.loss_.append(
                _objective(self.variant, X @ w, y, groups, self.k, self.tau)
            )
        self.w_ = w
```

The `X.T @ grad_scores` line is (19). `_score_gradient` returns one number per
item, already divided by the number of queries; multiplying by the feature
matrix turns it into one number per feature. The loss is recorded after the
step, so `loss_[0]` is the value after the first update, not the initial value.

### Checks

The demo verifies each smooth objective against a central difference before
training anything.

```python
    for variant in ("ranknet", "listnet", "listmle", "approx_ndcg"):
        analytic = _score_gradient(
            variant, tiny_s, tiny_y, tiny_groups, 3, 0.7
        )
        numeric = _numeric_gradient(
            variant, tiny_s, tiny_y, tiny_groups, 3, 0.7
        )
        assert np.allclose(analytic, numeric, atol=2e-4), variant
```

The tolerance is loose enough for a finite difference with `eps=1e-6` and tight
enough to catch a sign error or a missing diagonal correction. LambdaRank is
not in the list because it has no scalar objective to difference; instead the
demo checks that its lambdas sum to zero and that a badly ordered pair produces
opposite-signed lambdas. The closed-form assertions check RankNet and ListMLE
against `np.logaddexp(0, d)` on a two-item query, and NDCG against the value
one for a perfect ranking.

## Complexity

Let $Q$ be the number of queries, $m$ the items per query (assume equal for
brevity), $n=Qm$ the rows, $d$ the features, $k$ the cut-off, $T$ the
gradient steps and $B$ the boosting rounds. Scoring is $O(nd)$ for the
linear variants and $O(Bn)$ for the stump ensemble.

| Variant | Time per iteration | Memory |
|:--|:--|:--|
| `ranknet` | $O(Qm^2+nd)$ | $O(n)$ |
| `lambdarank` | $O(Qm^2k\log k+nd)$ | $O(n)$ |
| `listnet` | $O(n+nd)$ | $O(n)$ |
| `listmle` | $O(Qm^2+nd)$ | $O(n)$ |
| `approx_ndcg` | $O(Qm^2+nd)$ | $O(m^2)$ per query |
| `lambdamart` | $O(B(Qm^2k\log k+dn\log n))$ | $O(B)$ stumps |

The metric recomputation in `_swap_delta` costs $O(k\log k)$ per pair, and the
LambdaRank row includes it. The standard closed form
$\lvert(g_i-g_j)(d_i-d_j)\rvert/\mathrm{IDCG}$ avoids the sort. For the demo's
$m=8$, the difference is invisible; for $m=1000$, the closed form is the only
viable option.

The linear variants store $d$ weights. LambdaMART stores two leaves and a
feature index per stump, so $O(B)$ parameters regardless of $d$. The
$400$-step linear fits and the $80$-round ensemble are both fast on 320
rows; the cost that matters in production is the pairwise loop, not the matrix
multiply.

## Failure modes

1. **All scores tied at initialisation.** LambdaRank and LambdaMART see zero
   deltas because swapping equal scores does not change the order, so they
   never leave the origin. The symptom is a `loss_` that is constant and a
   `|w|` of exactly zero. The fix is a tiny random initialisation, a pointwise
   warm start, or adding a small tie-breaking feature.

2. **Training cut-off does not match evaluation.** With `k=5`, pairs whose
   swap only affects positions below 5 have zero delta, so those items receive
   no signal. The model can look under-trained on a deeper metric while the
   top-5 NDCG is already saturated. The diagnostic is to count the fraction of
   pairs with a non-zero delta; if it is small, raise `k` or train on the
   metric you actually report.

3. **Treating LambdaRank's number as a loss.** LambdaRank is not the gradient
   of a scalar objective, and `loss_` is just negative NDCG. It can plateau or
   move non-monotonically while the weights are still improving. Early stopping
   on it is unreliable; use a held-out query set and NDCG@k instead. The same
   caution applies to `lambdamart`, whose first recorded loss is already after
   one tree.

A smaller trap is the ListNet temperature. A very small `tau` saturates the
softmax and produces huge gradients; a very large one makes the score
distribution nearly uniform and shrinks the gradient, so the model stops
distinguishing items. The gradient check in the demo uses `tau=0.7`, which is
a reasonable default for the scale of these features.

## Applications

Learning to rank is the last stage of almost every retrieval system. A search
engine retrieves a few hundred candidates with BM25 or an embedding index, then
re-ranks them with a pairwise or listwise model. A recommender does the same
after candidate generation. Ad systems use it to order auctions, and retrieval
augmented generation uses it to order passages before the generator sees them.

Pairwise losses are the right tool when the labels are expensive and the
comparisons are cheap: human preference judgements, click pairs, or A/B tests
that only reveal which of two results won. Listwise losses are better when the
whole list is labelled, because they use the relative order of every item in
one update. LambdaMART is the default when the features already contain
interactions and a linear model underfits.

The trap is the label. Clicks are biased by position, so a model trained on raw
clicks learns to reproduce the old ranking. Impressions that were never shown
cannot be treated as negatives. NDCG also assumes graded relevance; binary
labels work, but the gain function collapses to a constant and the metric
becomes a discounted precision. Finally, queries are not independent: leakage
across train and test queries inflates every listwise metric, so split by query,
never by row.

## References

- Burges, Shaked, Renshaw, Lazier, Deeds, Hamilton and Hullender (2005),
  *Learning to Rank using Gradient Descent*. The RankNet pairwise logistic
  loss.
- Burges (2010), *From RankNet to LambdaRank to LambdaMART: An Overview*. The
  reference for the lambda weight and the MART combination.
- Cao, Qin, Liu, Tsai and Li (2007), *Learning to Rank: From Pairwise Approach
  to Listwise Approach*. ListNet and the top-one probability model.
- Xia, Liu, Wang, Zhang and Li (2008), *Listwise Approach to Learning to
  Rank: Theory and Algorithm*. ListMLE and the Plackett-Luce likelihood.
- Qin, Liu and Li (2010), *A General Approximation Framework for Direct
  Optimization of Information Retrieval Measures*. The smooth-rank idea behind
  ApproxNDCG.
- Wu, Burges, Svore and Gao (2010), *Adapting Boosting for Information
  Retrieval Measures*. LambdaMART as a boosted ranker.
- Chapelle and Chang (2011), *Yahoo! Learning to Rank Challenge Overview*. A
  benchmark and a candid discussion of what generalises.
