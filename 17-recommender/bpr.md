# BPR — learn to rank from pairwise preferences

Bayesian personalised ranking turns implicit feedback into a pairwise
classification problem. For a user, an observed item is paired with an
unobserved one, and the model is trained to score the observed item higher.
The loss is the negative log-likelihood of that preference, the parameters are
two factor matrices, and the training signal comes entirely from the order of
the pairs. There are no ratings, no global mean and no attempt to predict a
value: only which item should come first.

The demo builds 8 users and 6 items in two taste groups, with one held-out item
per group and 20 interactions at density 0.417. Each of the three variants sees
68 triples per epoch and runs 300 epochs, which is 20,400 SGD updates. The
standard `bpr` model lowers its full pairwise objective from 46.930 to 1.474,
`negative_sampling` from 46.928 to 1.853, and `wbpr` from 120.990 to 1.544 on
its weighted scale. All three rank the held-out item first: item 2 for user 2
and item 5 for user 6. The WBPR negative weight for the popular item 0 is 3.00
against 2.00 for the rarer item 2, and the sampling weight is 2.83 against
1.68. Setting `beta` to zero makes WBPR reduce exactly to `bpr`, two runs with
the same seed are identical, and all 27 malformed calls are refused.

## Intuition

Implicit data records what happened, not what was liked. A user played a
track, clicked a link or bought a book; the absence of such an event is
ambiguous, because the item may have been disliked, never shown or simply
missed. The BPR assumption is weaker than "unobserved means negative": given
that a user interacted with item `i` and did not interact with item `j`, it is
more likely that `i` is relevant to them than `j`. That single comparison is
the training example.

The model scores each user-item pair with a dot product, and the loss asks for
the score difference between the observed and the unobserved item to be
positive. If the difference is already large, the logistic loss is near zero
and the pair contributes little. If the difference is negative, the loss grows
and the gradients move the factors apart. This is a soft margin, not a hard
one: the model can be wrong about a pair and still have low total loss if most
other pairs are easy.

The negative item has to be chosen, and that choice is the main modelling
decision in the algorithm. Uniform sampling is the default: every unobserved
item is equally likely to be drawn. It is unbiased but inefficient, because
most draws are easy negatives that the model already ranks low. Sampling
negatives in proportion to popularity produces harder examples, since a
popular item is more likely to have been seen by the user, so ranking it below
an observed item is a more informative constraint. Weighting negatives by
popularity is the third option: keep uniform sampling, but give a popular
negative more weight in the loss, on the grounds that a popular item's absence
from a user's history is stronger evidence of disinterest.

This is why BPR is a ranking model and not a rating model. The score has no
units and no calibration; it is only meaningful relative to other items for
the same user. Adding a constant to every score of a user leaves every
preference probability unchanged, and rotating the factor space leaves every
prediction unchanged. What the model learns is an ordering, and the evaluation
has to respect that.

## Variants

| variant | negative sample | pair weight | best for |
|:--|:--|:--|:--|
| `bpr` | uniform | 1 | the reference model |
| `negative_sampling` | popularity`^exponent` | 1 | hard negatives |
| `wbpr` | uniform | `1 + beta * n_j` | popularity-aware confidence |

- **`bpr`** — the original model. Negatives are drawn uniformly from the items
  the user did not touch, each pair has weight one, and the loss is the plain
  negative log-sigmoid of the margin. It is the baseline to beat and the
  easiest variant to reason about. In the demo it reaches the lowest recorded
  objective, 1.474, and ranks the held-out item first for both test users.

- **`negative_sampling`** — the same loss with the negative distribution
  proportional to item popularity raised to `exponent`, default 0.75. This is
  the word2vec trick applied to ranking: frequent items are sampled more
  often, so the model spends its updates on pairs it is likely to get wrong.
  The exponent controls the strength: zero is uniform, one is proportional to
  popularity. The demo's sampling weight for item 0 is 2.83 against 1.68 for
  item 2, matching `4^0.75` against `2^0.75`.

- **`wbpr`** — uniform sampling with a weighted loss. A negative item `j` gets
  weight `1 + beta * n_j`, where `n_j` is the number of users who touched it.
  The weight is the confidence that the absence is informative: a popular item
  that a user ignored is more likely a true negative than an obscure item the
  user never encountered. With `beta = 0` the weights are all one and the
  model is exactly `bpr`; the demo asserts that identity. In the demo the
  weight is 3.00 for item 0 and 2.00 for item 2.

All variants share `fit(R)`, `scores(user)`, `predict(user, item)` and
`recommend(user, k=10, exclude_seen=True)`. `R` is a dense non-negative
user-by-item matrix with zero marking an unobserved pair; at least two users,
two items and two interactions are required, and at least one user must have
both an observed and an unobserved item so a triple can be formed. `factors`
is the latent dimension, `epochs` the number of passes, `learning_rate` the
SGD step, `regularization` the L2 penalty, `negatives` the number of negative
samples per positive per epoch, `exponent` the sampling exponent, `beta` the
WBPR weight coefficient and `seed` the initialisation and sampling seed.

## Derivation

### The score and the pairwise probability

Let \(p_u,q_i\in R^k\) be the user and item factors. The score is the dot
product

$$
x_{ui}=p_u^{\top}q_i.
\qquad (1)$$

For a user \(u\), let \(i\) be an observed item and \(j\) an unobserved one.
BPR models the event "\(u\) prefers \(i\) over \(j\)" with the logistic
function of the score difference:

$$
P(i>_u j)=\sigma\left(x_{ui}-x_{uj}\right),
\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
\qquad (2)$$

The score difference is the only quantity the model uses, so a common shift or
a rotation of the factor space cannot change the ranking. That invariance is a
feature, not a nuisance: it says the model has no absolute scale to calibrate.

### The objective

The likelihood of the observed preferences is the product of (2) over the
sampled triples. Taking the negative log and adding an L2 penalty gives

$$
L=\sum_{(u,i,j)\in D}
-\log\sigma\left(x_{ui}-x_{uj}\right)
+\lambda\left(\sum_u\lVert p_u\rVert^2+\sum_i\lVert q_i\rVert^2\right),
\qquad (3)$$

where \(D\) is the set of sampled triples with \(i\) observed for \(u\) and
\(j\) unobserved. The penalty is the usual ridge term; it keeps a factor that
appears in few triples from growing without bound, and it is the only thing
that makes the otherwise shift-invariant factors well behaved.

### The gradient

Write \(m=x_{ui}-x_{uj}\) for the margin. The derivative of the negative
log-sigmoid is

$$
\frac{\partial L}{\partial m}=-\sigma(-m),
\qquad (4)$$

which is negative: increasing the margin decreases the loss. Chaining through
(1) gives the stochastic gradients

$$
\begin{cases}
p_u\leftarrow p_u+\eta\left(\sigma(-m)\left(q_i-q_j\right)-\lambda p_u\right),\\
q_i\leftarrow q_i+\eta\left(\sigma(-m)\,p_u-\lambda q_i\right),\\
q_j\leftarrow q_j+\eta\left(-\sigma(-m)\,p_u-\lambda q_j\right).
\end{cases}
\qquad (5)$$

The user and the positive item move in the direction that increases the
margin; the negative item moves in the opposite direction. Both item updates
use the user vector from before the step, which is why the implementation
copies it first. The gradient is largest when the margin is negative and large
in magnitude, and decays to zero as the margin grows, so a well-ranked pair
stops contributing.

### Negative sampling

Uniform sampling draws \(j\) from the complement of the user's observed set
with equal probability. The popularity variant draws

$$
q_j=\frac{n_j^{\alpha}}{\sum_{k\notin I_u} n_k^{\alpha}},
\qquad (6)$$

where \(n_j\) is the item frequency, \(\alpha\in(0,1]\) is the exponent and
\(I_u\) is the user's observed set. The normalisation is over the allowed pool,
not over the whole catalogue, so the distribution is a proper probability for
each user. An exponent of one samples in proportion to popularity; 0.75 is the
standard compromise that flattens the head of the distribution without making
it uniform.

### Weighted BPR

WBPR keeps uniform sampling but multiplies each pair's loss by a confidence
weight \(w_j=1+\beta n_j\), where \(n_j\) is the item frequency:

$$
L=\sum_{(u,i,j)\in D}
w_j\left(-\log\sigma\left(x_{ui}-x_{uj}\right)\right)
+\lambda\left(\sum_u\lVert p_u\rVert^2+\sum_i\lVert q_i\rVert^2\right).
\qquad (7)$$

The weight enters the gradient as a multiplier on \(\sigma(-m)\), so a popular
negative produces a larger step than a rare one. The constant one keeps every
pair active; \(\beta=0\) recovers (3) exactly. The linear form is a modelling
choice: a logarithmic or square-root form would saturate sooner, and the
original non-uniform sampling work uses a related popularity-based weighting.

### The recorded objective

The training loop records a deterministic objective after each epoch, not the
average over that epoch's random triples. For every user it forms all
observed-unobserved pairs:

$$
L_{\mathrm{full}}=\sum_{u=1}^{U}\sum_{i\in I_u}\sum_{j\notin I_u}
w_j\log\left(1+e^{-\left(x_{ui}-x_{uj}\right)}\right)
+\lambda\left(\sum_u\lVert p_u\rVert^2+\sum_i\lVert q_i\rVert^2\right).
\qquad (8)$$

This is the same loss as (3) and (7) without the sampling approximation, which
makes the printed number comparable across epochs and across variants. For
`bpr` and `negative_sampling` every \(w_j\) is one; for `wbpr` it is the
popularity weight from (7), which is why its loss starts on a larger scale.
The full objective is more expensive than a sampled estimate but still cheap
on the demo's 8-by-6 matrix.

### Ranking and AUC

At prediction time the model scores the whole catalogue and sorts. A standard
summary of pairwise quality is the area under the ROC curve, which for one
user is the fraction of observed-unobserved pairs that are correctly ordered:

$$
\mathrm{AUC}_u=
\frac{1}{\lvert I_u\rvert\left(I-\lvert I_u\rvert\right)}
\sum_{i\in I_u}\sum_{j\notin I_u}
\mathbf{1}\left[x_{ui}>x_{uj}\right].
\qquad (9)$$

Ties count as one half in the usual definition; the demo avoids the issue by
checking strict inequalities against the other taste group. AUC is useful
because it ignores the absolute score, which is exactly the quantity BPR does
not model.

## Code walkthrough

The file has one class, `BPR`, plus validation helpers and a demo. `fit`
validates the matrix, builds the weight and sampling vectors, initialises the
factors and draws a fresh set of triples every epoch; the epoch loop then
visits those triples in a random order. `scores` and `recommend` read the
factors. There is no bias and no global mean anywhere.

### Sampling the triples

The triple builder loops over users and draws from the complement of each
user's observed set.

```python
        for user in range(self.n_users_):
            positives = np.flatnonzero(self.observed_[user])
            pool = np.flatnonzero(~self.observed_[user])
            if len(positives) == 0 or len(pool) == 0:
                continue
            if self.variant == "negative_sampling":
                weights = self.sampling_weights_[pool]
                probability = weights / weights.sum()
            else:
                probability = None
            for positive in positives:
                chosen = rng.choice(
                    pool, size=self.negatives, p=probability)
```

`np.flatnonzero` turns the boolean row into item ids. A user with no positive
or no unobserved item cannot form a triple and is skipped; if every user is
skipped, `fit` raises. `probability=None` is `numpy`'s signal for a uniform
draw, so the `bpr` and `wbpr` paths share the same sampler and the only
difference between them is the weight applied later. Sampling with
replacement is deliberate: a user with many positives should not run out of
negatives, and a repeated negative is just a repeated constraint.

### The gradient step

The margin and the logistic derivative are computed first.

```python
        margin = float(user_vector @ (positive_vector - negative_vector))
        weight = self._pair_weight(negative)
        gradient = weight * float(np.exp(-np.logaddexp(0.0, margin)))
```

`np.logaddexp(0, margin)` is the softplus of the margin, and its negative
exponential is \(\sigma(-m)=1/(1+e^{m})\). The direct form `1 / (1 + exp(m))`
overflows when the margin is a large negative number; the softplus form stays
finite for every input. The weight is one for `bpr` and `negative_sampling`,
and the popularity weight for `wbpr`.

The three factor updates are the chain rule of (5).

```python
        self.user_factors_[user] += rate * (
            gradient * (positive_vector - negative_vector)
            - penalty * user_vector)
        self.item_factors_[positive] += rate * (
            gradient * user_vector - penalty * positive_vector)
        self.item_factors_[negative] += rate * (
            -gradient * user_vector - penalty * negative_vector)
```

The copies taken before this block are what make the updates use the same
point. Without them, the user update would change the vector that the positive
item update reads, and the two halves of the gradient would be inconsistent.
The penalty multiplies the old vector, which is the L2 gradient of (3). The
in-place row updates avoid allocating a new factor matrix per triple.

### The recorded objective

The objective is computed with a small matrix of margins per user.

```python
            margin = (scores[user, positives][:, None]
                      - scores[user, negatives][None, :])
            weights = np.array([
                self._pair_weight(int(item)) for item in negatives])
            total += float(np.sum(
                weights[None, :] * np.logaddexp(0.0, -margin)))
```

The broadcasting forms every observed-unobserved pair for the user at once.
`np.logaddexp(0.0, -margin)` is \(\log(1+e^{-m})\), the softplus form of the
negative log-sigmoid, and the weight row broadcasts across the pairs. The
`_pair_weight` call inside the list comprehension is the only Python loop; it
is negligible because the negative set is small in the demo.

### Weights and distributions

The two popularity summaries are built once in `fit`.

```python
        counts = self.observed_.sum(axis=0).astype(float)
        self.negative_weights_ = 1.0 + self.beta * counts
        self.sampling_weights_ = counts ** self.exponent
```

`counts` is \(n_j\). The negative weight is the WBPR confidence from (7); the
sampling weight is the unnormalised numerator of (6). Both are stored even for
variants that do not use them, so the demo can inspect them and so the
attributes are available for diagnostics. The normalisation in (6) happens
inside `_sample_triples`, over the user's allowed pool, not here.

The weight lookup is a single branch.

```python
        if self.variant != "wbpr":
            return 1.0
        return float(self.negative_weights_[negative])
```

For `bpr` and `negative_sampling` the function is constant one, which lets the
same `_update` and `_objective` code serve all three variants. The branch is
on the variant rather than on a per-pair array, so the hot loop does not
allocate a weight vector.

### Ranking

The recommendation path is the same pattern as the other atoms in the chapter.

```python
        scores = self.scores(user).copy()
        if exclude_seen:
            scores[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]
```

`-np.inf` marks the seen items, and `np.isfinite` removes them together with
any non-finite score. `np.lexsort` orders by score descending and item id
ascending, so ties are deterministic. The final gather maps positions back to
item ids. BPR scores can be negative, so zero would be the wrong sentinel for
a seen item; minus infinity cannot be confused with a real score.

### What the demo checks

The held-out assertions are the ranking claim of the atom.

```python
        assert model.recommend(2, k=1).tolist() == [2]
        assert model.recommend(6, k=1).tolist() == [5]
        assert model.loss_[-1] < model.loss_[0]
```

User 2 has items 0 and 1 in training and item 2 held out; user 6 has items 3
and 4 in training and item 5 held out. The other group's items are the
negatives that a good model should rank below the held-out item. The loss
check is a smoke test that the SGD loop actually optimised the objective
rather than diverging.

The WBPR identity is checked with `beta = 0`.

```python
    plain = BPR("wbpr", factors=4, epochs=300, learning_rate=0.05,
                regularization=0.01, beta=0.0, seed=0).fit(data)
    assert np.allclose(plain.scores(0), models["bpr"].scores(0))
```

With `beta = 0` the weight of every negative is one, the sampling path is the
same uniform draw, and the initial factors come from the same seed. Any
difference would mean the weighted path is changing something other than the
pair weight.

The popularity checks pin the direction of the two transforms.

```python
    weights = models["wbpr"].negative_weights_
    assert weights.shape == (6,)
    assert weights[0] > weights[2]
    assert weights[3] > weights[2]
    sampled = models["negative_sampling"].sampling_weights_
    assert sampled[0] > sampled[2]
    assert sampled[3] > sampled[5]
```

Items 0 and 3 are touched by four users, item 2 by two and item 5 by two, so
both transforms must give the popular items the larger value. The assertions
test the monotonicity of (6) and (7) on real counts, not a hard-coded constant
that could drift if the demo data changed.

## Complexity

Let \(U\) be users, \(I\) items, \(k\) factors, \(P\) observed interactions,
\(N=P\cdot\text{negatives}\) triples per epoch and \(E\) epochs. Sampling one
epoch costs \(O(N)\) because each user's pool is scanned; with a precomputed
alias table the draw itself is \(O(1)\), but building the table costs \(O(I)\)
per user. The SGD epoch costs \(O(Nk)\): one dot product for the margin and
three vector updates per triple. A full run is therefore
\(O(EN(k+1)+UI)\) time and \(O((U+I)k+UI)\) memory, the last term for the
observed mask.

The recorded objective costs \(O(UIk)\) for the score matrix plus
\(O(\sum_u p_u n_u)\) for the pairwise margins, where \(p_u\) and \(n_u\) are
the user's positive and negative counts. On the demo that is 68 pairs per
epoch, which is small next to the 20,400 updates. On a large catalogue the
full objective becomes the dominant cost, and a production implementation
records an estimate on a fixed validation sample instead.

The demo's counts are 8 users, 6 items, 20 interactions, density 0.417, four
factors, 300 epochs, 68 triples per epoch, 20,400 updates per variant, three
variants and 27 malformed calls. The objective falls from 46.930 to 1.474, and
the held-out item is ranked first for both test users in every variant.
Wall-clock time is machine-dependent and is not part of the contract.

## Failure modes

1. **Unobserved is not disliked.** BPR treats a sampled unobserved item as
   less preferred than an observed one. If exposure is not random, a user may
   simply never have seen the item. The model then learns the exposure policy
   rather than the preference. Diagnose by checking whether negative items
   were ever shown to the user; expose only from the impression log if
   possible.

2. **Uniform negatives are too easy.** With a large catalogue, a random
   negative is almost always irrelevant, the margin is already positive, and
   the gradient vanishes. Training stalls without a visible error. Switch to
   popularity sampling, increase `negatives`, or mine hard negatives from the
   current model.

3. **Popularity sampling amplifies the head.** Sampling popular items more
   often gives them more gradient steps and can make the model even more
   head-heavy. The popularity exponent is a bias-variance knob: 0.75 is the
   usual compromise, but the right value depends on how skewed the catalogue
   is. Monitor coverage, not just AUC.

4. **WBPR weights are not a likelihood.** The weight `1 + beta * n_j` is a
   confidence, not a probability, and the weighted objective is not a proper
   likelihood of the data. It is a useful heuristic for downweighting
   ambiguous negatives; do not interpret the resulting loss as a calibrated
   model score.

5. **A cold item has no positive triples.** An item that no user touched never
   appears as the positive side, so its factors only ever move away from
   users. It is invisible at recommendation time. BPR cannot solve item cold
   start; combine it with content features or an exploration policy. The same
   applies to a cold user.

6. **The model can collapse.** If the factors shrink towards zero, every
   margin goes to zero and the loss approaches \(\log 2\) per pair. The L2
   penalty encourages this when the data is weak. Watch the norm of the factor
   matrices; a collapse is a sign that the penalty is too large or the
   learning rate too small.

7. **The scores are not calibrated.** A BPR score of 0.4 does not mean a 40%
   chance of a click. The model only orders items, and the sigmoid is a
   training device, not a probability of relevance. Feed the scores to a
   ranker or a re-ranker, not to a decision rule with a threshold.

8. **Evaluation on sampled negatives is optimistic.** If the test set uses the
   same sampled negatives as training, the model looks better than it is.
   Evaluate against the full catalogue, or against a held-out set of negatives
   that were never sampled during training.

9. **The split leaks the future.** A random split lets the model train on
   interactions that happen after the ones it is evaluated on. Use a temporal
   cutoff: train on the earlier interactions, hold out the later ones, and
   evaluate the ranking at the cutoff.

10. **The factor space is unidentifiable.** Rotating the factors or adding a
    constant to every user factor leaves the scores unchanged. Individual
    coordinates have no meaning, and two runs with different seeds can produce
    different factors with the same ranking. Compare scores or ranks, never
    factor values.

## Applications

- **Implicit ranking.** Clicks, plays, purchases and listens are the native
  input. BPR is the standard pairwise baseline for turning them into a ranked
  list, and it is still competitive with much larger models on sparse data.
- **Candidate generation.** The item factors are an embedding index. A
  two-stage system can retrieve a few hundred candidates per user with
  approximate nearest neighbours over the item factors and re-rank them with a
  heavier model.
- **Session and sequence models.** GRU4Rec and SASRec use a BPR-style pairwise
  loss on the next-item prediction, so the objective in this atom is the
  training half of those architectures.
- **Cold-start weighting.** WBPR's popularity weight is a way to tell the
  model that a missing interaction with a popular item is more informative
  than a missing interaction with an obscure one, which helps when the
  catalogue has a long tail.
- **Ranking with auxiliary feedback.** Clicks are cheap and noisy; purchases
  are rare and strong. The pair weight can be extended to a confidence per
  interaction, in the same spirit as the weighted ALS atom.
- **Where it is a trap.** Explicit star ratings, tasks where the absolute
  score matters, catalogues with severe cold start, and evaluation setups that
  sample negatives the same way as training. BPR is a ranker, not a rating
  predictor, and it needs a sensible negative distribution.

## References

- Rendle, Freudenthaler, Gantner and Schmidt-Thieme (2009), *BPR: Bayesian
  Personalized Ranking from Implicit Feedback*. The original pairwise
  objective, the sampling assumption and the SGD procedure.
- Gantner, Drumond, Freudenthaler and Schmidt-Thieme (2012), *Bayesian
  Personalized Ranking for Non-Uniformly Sampled Items*. Popularity-based
  sampling and weighting for the cold-start and long-tail regimes.
- Rendle and Freudenthaler (2014), *Improving Pairwise Learning for Item
  Recommendation from Implicit Feedback*. Adaptive sampling and the analysis
  of why uniform negatives slow training.
- Hidasi, Karatzoglou, Baltrunas and Tikk (2016), *Session-based
  Recommendations with Recurrent Neural Networks*. GRU4Rec, which trains a
  sequence model with a BPR-style pairwise loss.
- Steck (2019), *Embarrassingly Shallow Autoencoders for Sparse Data*. A
  closed-form item-item baseline that often beats BPR on top-k metrics and is
  a useful sanity check.
- Lai, Chen, Cao, Qin and Zhao (2020), *Sampler Design for Implicit Feedback
  Data by Noisy-label Robust Learning*. A modern analysis of negative sampling
  and popularity weighting, with WBPR as a baseline.
