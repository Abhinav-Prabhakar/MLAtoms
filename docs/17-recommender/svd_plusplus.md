# SVD++ — biased factorisation with implicit-feedback factors

Explicit ratings are scarce. A user who has rated three films may have watched
three hundred, and every one of those choices says something about them. SVD++
adds that signal to matrix factorisation by giving each item a second factor
vector, used only to describe the users who interacted with it. A user's
representation is their learned vector plus a normalised sum of those implicit
factors, so a short rating history no longer means a badly estimated user.

This atom implements three flavours over one interface. `svdpp` learns a
per-user factor and adds the implicit sum, `asymmetric` replaces the per-user
factor with a sum over the items the user rated, and `implicit_factors` keeps
only the implicit sum. The demo builds 40 users and 25 items from a rank-3
latent signal, observes 80% of the matrix, and splits 602 ratings for training
and 204 for testing. A global-mean predictor reaches RMSE 1.418. The variants
reach 0.552, 0.653 and 0.674 on the test set with 425, 365 and 265 parameters.
Two fits with the same seed are identical, a different seed changes the
factors, and 12 malformed calls are refused.

## Intuition

Matrix factorisation predicts a rating as a global mean plus a user bias, an
item bias and a dot product:

$$
\hat r_{ui}=\mu+b_u+b_i+q_i^\top p_u.
$$

The vector $p_u$ is the user's taste, learned from the ratings they gave. With
five ratings and eight factors, that is five equations for eight unknowns, and
the solution is mostly regularisation. The model never looks at what else the
user did, so a user with five ratings is estimated from those five alone, even
if their viewing history is long.

SVD++ says that the set of items a user interacted with is itself an
observation. Collect the items into $N(u)$ and average their implicit factor
vectors, scaled by $1/\sqrt{\lvert N(u)\rvert}$:

$$
s_u=\frac{1}{\sqrt{\lvert N(u)\rvert}}\sum_{j\in N(u)}y_j.
$$

Every item now has two vectors. $q_i$ describes what the item is worth to a
user; $y_j$ describes what choosing the item says about the user. The two are
learned separately, although they have the same dimension, because a film can
be a good recommendation for reasons unrelated to why people watch it.

The user representation becomes $p_u+s_u$. A new user with no ratings still
has $s_u$ if their history is known, and a user with a handful of ratings gets
a prior from everything else they touched. The square-root normalisation keeps
the magnitude of $s_u$ from growing with the size of the history; without it,
the dot product would be dominated by activity rather than taste.

The idea is old and stubbornly effective. SVD++ was a key component of the
Netflix Prize winning ensemble, and the same "summarise the history, add it
to the user vector" pattern reappears in two-tower retrieval and session-based
recommenders. The details change; the prior does not.

## Variants

| Variant | User vector | Learned user side | Parameters |
|:--|:--|:--|--:|
| `svdpp` | $p_u+s_u$ | $P$ | $d(n_u+2n_i)+n_u+n_i$ |
| `asymmetric` | $x_u+s_u$ | $X$ | $3dn_i+n_u+n_i$ |
| `implicit_factors` | $s_u$ | none | $2dn_i+n_u+n_i$ |

Here $n_u$ is the number of users, $n_i$ the number of items and $d$ the factor
dimension; the counts include $Q$, $Y$ and the two bias vectors, which every
variant shares.

`svdpp` is the textbook model and the default. It has the most parameters and
the most freedom, and it is the right choice when every user has enough ratings
to estimate $p_u$.

`asymmetric` drops $P$ and builds the explicit part from the rated items
themselves:

$$
x_u=\frac{1}{\sqrt{\lvert R(u)\rvert}}\sum_{j\in R(u)}x_j,
$$

where $R(u)$ is the set of items the user rated. The name comes from the
asymmetry between the two sides: a user is represented by items, while an item
is still represented by its own vector. It has fewer parameters than `svdpp`
and can represent a user who appears in the rating matrix only through a short
history, which is useful when the user count is large and the per-user data is
thin.

`implicit_factors` removes the explicit user side entirely. The prediction is
$\mu+b_u+b_i+q_i^\top s_u$. It is the smallest model and the strongest
implicit prior: the only thing a user can express is the set of items they
touched. On the demo data it still beats the global mean by a wide margin,
which is a useful reminder of how much signal a binary interaction matrix
carries.

All three share `n_factors`, `n_epochs`, `learning_rate`, `reg` and `seed`.
The learning rate and the regularisation are the two settings that need
tuning; the factor count matters less once it is above the true rank.

## Derivation

### Prediction

Let $R$ be the rating matrix, $N(u)$ the implicit set of user $u$, and
$R(u)$ the set of items $u$ rated. The `svdpp` prediction is

$$
\hat r_{ui}=\mu+b_u+b_i+
q_i^\top\left(p_u+\frac{1}{\sqrt{\lvert N(u)\rvert}}
\sum_{j\in N(u)}y_j\right).
\qquad (1)$$

The asymmetric variant replaces $p_u$ with $x_u$, and the implicit variant
drops it. The bias terms absorb the part of the rating that does not depend on
who the user is or which item it is.

### Objective

With squared error and L2 regularisation, the training objective is

$$
L=\sum_{(u,i)\in R}\left(r_{ui}-\hat r_{ui}\right)^2
+\lambda\left(\sum_u\lVert p_u\rVert^2+\sum_i\left(\lVert q_i\rVert^2+
\lVert y_i\rVert^2\right)+\sum_u b_u^2+\sum_i b_i^2\right).
\qquad (2)$$

The last term sums over all items, but the implementation applies the penalty
inside each SGD step, so a factor is regularised once for every update in which
it appears. That is the usual online approximation to (2), and it penalises
popular items more heavily than the batch objective would.

### Gradients

Write $e_{ui}=r_{ui}-\hat r_{ui}$ and $s_u$ for the normalised implicit sum.
The derivatives of the prediction are

$$
\frac{\partial\hat r_{ui}}{\partial b_u}=1,\qquad
\frac{\partial\hat r_{ui}}{\partial b_i}=1,\qquad
\frac{\partial\hat r_{ui}}{\partial p_u}=q_i,\qquad
\frac{\partial\hat r_{ui}}{\partial q_i}=p_u+s_u,
\qquad (3)$$

and, for every $j\in N(u)$,

$$
\frac{\partial\hat r_{ui}}{\partial y_j}
=\frac{q_i}{\sqrt{\lvert N(u)\rvert}}.
\qquad (4)$$

The last line is the whole trick. Every implicit factor in the user's history
moves in the same direction, the direction of the item being rated, scaled by
one over the square root of the history length. A single rating therefore
updates the entire representation of that user, not just one row.

### SGD updates

With step size $\eta$ and regularisation $\lambda$, one rating updates the two
biases,

$$
b_u \leftarrow b_u+\eta\left(e_{ui}-\lambda b_u\right),\qquad
b_i \leftarrow b_i+\eta\left(e_{ui}-\lambda b_i\right).
\qquad (5)$$

The user and item factors move by the error times the other side,

$$
p_u \leftarrow p_u+\eta\left(e_{ui}q_i-\lambda p_u\right),\qquad
q_i \leftarrow q_i+\eta\left(e_{ui}(p_u+s_u)-\lambda q_i\right).
\qquad (6)$$

Every implicit factor in the history receives the same item direction,

$$
y_j \leftarrow y_j+\eta\left(
\frac{e_{ui}q_i}{\sqrt{\lvert N(u)\rvert}}-\lambda y_j\right)
\quad j\in N(u).
\qquad (7)$$

The asymmetric variant swaps the $p_u$ line for an update to every $x_j$ with
$j\in R(u)$,

$$
x_j\leftarrow x_j+\eta\left(
\frac{e_{ui}q_i}{\sqrt{\lvert R(u)\rvert}}-\lambda x_j\right),
\qquad (8)$$

and the implicit variant omits both user-factor lines. The biases are updated
before the factors, and $q_i$ is copied before it is changed so that the
$y_j$ and $p_u$ updates use the factor that produced the error. That ordering
is not essential for convergence, but it makes the step consistent with (3).

### Why the square root

Suppose a user's history has $m$ items and each $y_j$ has norm about one. The
un-normalised sum has norm about $\sqrt{m}$ if the factors are random and about
$m$ if they align. Dividing by $\sqrt{m}$ keeps the expected norm near one in
the random case and prevents the aligned case from exploding. The choice is not
sacred; Koren uses exactly this exponent, and $1/m$ or a learned scalar would
also work. What matters is that the scale does not grow linearly with history,
because then the model would rank users by activity.

### Relation to factorisation machines

Equation (1) is a factorisation machine restricted to one user-item pair, plus
a set aggregate. The pairwise interaction $q_i^\top p_u$ is the FM term for a
user feature and an item feature. The implicit sum adds one more feature per
history item, all sharing the same weight matrix $Y$. Seen this way, SVD++ is a
hand-built feature extractor followed by a bilinear scorer, which is why it
merges naturally with the field-aware and deep models later in this chapter.

## Code walkthrough

The file is laid out as the normalised sum, the model, the demo. The model
keeps one array per factor matrix and caches the user representation after
every epoch.

### The normalised sum

One helper computes $s_u$ for any factor matrix and any mask.

```python
def _normalised_sum(factors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean of the selected rows, scaled by 1/sqrt(count)."""
    count = int(np.sum(mask))
    if count == 0:
        return np.zeros(factors.shape[1])
    return factors[mask].sum(axis=0) / np.sqrt(count)
```

The mask is a boolean row, so `factors[mask]` selects the history in one
indexing operation and `.sum(axis=0)` adds the rows. The zero-count guard
handles a user with an empty history: the model falls back to biases, and
`implicit_factors` produces a zero user vector rather than dividing by zero.
The function is used for both $Y$ and $X$, which is why it takes the matrix as
an argument instead of closing over one.

### The SGD step

The inner loop is the only place the variants differ.

```python
                s = _normalised_sum(self.Y_, implicit[u])
                if self.variant == "svdpp":
                    user_vec = self.P_[u] + s
                elif self.variant == "asymmetric":
                    user_vec = _normalised_sum(self.X_, self.rated_[u]) + s
                else:
                    user_vec = s

                pred = (
                    self.mu_
                    + self.bu_[u]
                    + self.bi_[i]
                    + float(self.Q_[i] @ user_vec)
                )
                error = value - pred
                self.bu_[u] += lr * (error - reg * self.bu_[u])
                self.bi_[i] += lr * (error - reg * self.bi_[i])
                q = self.Q_[i].copy()
                if self.variant == "svdpp":
                    self.P_[u] += lr * (error * q - reg * self.P_[u])
                if self.variant == "asymmetric":
                    for j in np.flatnonzero(self.rated_[u]):
                        self.X_[j] += lr * (
                            error * q / rated_norm[u] - reg * self.X_[j]
                        )
                for j in np.flatnonzero(implicit[u]):
                    self.Y_[j] += lr * (
                        error * q / implicit_norm[u] - reg * self.Y_[j]
                    )
                self.Q_[i] += lr * (error * user_vec - reg * q)
```

`implicit_norm` and `rated_norm` are precomputed once per fit as the square
roots of the row counts, so the inner loop never takes a square root. `q` is a
copy because `self.Q_[i]` is updated at the end; the copy preserves the factor
that produced the error for the other updates. `np.flatnonzero` turns the
boolean row into integer indices so the loop can index any item array it
needs.

The `asymmetric` branch loops over rated items, so its per-step cost depends on
how many ratings the user gave. The `svdpp` branch updates one row of $P$; the
implicit branch has no user-side matrix at all.

### Cached user representation

Prediction uses a cached matrix instead of recomputing the sums per call.

```python
    def _refresh_user_repr(self) -> None:
        d = self.n_factors
        implicit = self.implicit_
        s = np.zeros((self.n_users_, d))
        for u in range(self.n_users_):
            s[u] = _normalised_sum(self.Y_, implicit[u])
        if self.variant == "svdpp":
            self.user_repr_ = self.P_ + s
        elif self.variant == "asymmetric":
            x = np.zeros((self.n_users_, d))
            for u in range(self.n_users_):
                x[u] = _normalised_sum(self.X_, self.rated_[u])
            self.user_repr_ = x + s
        else:
            self.user_repr_ = s
```

This runs after every epoch and once more at the end, so `predict` only needs
one matrix product. The cost is $O(n_u d)$ for `svdpp` and `implicit_factors`,
plus a scan of each user's rated mask for `asymmetric`; all are negligible next
to the epoch's rating loop. `self.user_repr_ is None` is the fitted sentinel;
`predict` calls `_check_fitted` and raises if the model was never trained.

Keeping the cache in sync matters. A model that updates $Y$ after the refresh
would predict from stale vectors, and the train RMSE would disagree with
`predict`. The demo's final loss is computed through `predict`, so the two
would diverge visibly, but the bug is easy to miss mid-epoch.

### Prediction and validation

The prediction is the dot product of the item factor with the cached user
representation.

```python
        out = (
            self.mu_
            + self.bu_[u]
            + self.bi_[i]
            + np.sum(self.Q_[i] * self.user_repr_[u], axis=-1)
        )
        return float(out) if np.ndim(out) == 0 else out
```

The `axis=-1` and the scalar branch let one call score a single pair or a
vector of pairs. `np.sum(self.Q_[i] * self.user_repr_[u], axis=-1)` broadcasts
the indexing over the leading axis, so `predict(users, items)` works without a
Python loop.

Validation rejects non-integer indices before the cast, because `astype(int)`
would silently truncate `0.9` to `0`. It also checks that the pair arrays have
the same shape and that every index is inside the fitted range. These checks
cost one pass over the batch and turn a wrong index into a clear error instead
of a numpy broadcast bug.

`n_parameters` counts the factor arrays and the two bias vectors. It does not
count $\mu$, because a scalar is not a learned vector and adding one would make
the counts in the demo less comparable across variants.

### Demo

The data is synthetic: a rank-3 user-item product, user and item biases,
Gaussian noise, and a clip to the 1-to-5 rating scale. The implicit matrix
marks items above each user's 55th percentile, so every user has a meaningful
history, and 80% of the cells are observed before the 75/25 split. The split is
per user, which keeps every user represented in both halves.

The demo checks that all three variants beat the global-mean RMSE by more than
0.1, that the parameter counts are ordered as expected, and that the fitted
matrices have the right presence: `svdpp` has $P$, `asymmetric` has $X$ but no
$P$, and `implicit_factors` has neither. It then refits `svdpp` with the same
seed and asserts identical predictions, refits with a different seed and
asserts they differ, and runs the malformed-call gauntlet.

## Complexity

Let $n$ be the number of ratings, $d$ the factor dimension, $m_u$ the number of
ratings by user $u$, $h_u=\lvert N(u)\rvert$ and $r_u=\lvert R(u)\rvert$. One
epoch visits each rating once.

| Variant | Time per epoch | Memory |
|:--|:--|:--|
| `svdpp` | $O\left(\sum_u m_u(h_u+2)d\right)$ | $O((n_u+2n_i)d)$ |
| `asymmetric` | $O\left(\sum_u m_u(h_u+r_u+1)d\right)$ | $O(3n_i d)$ |
| `implicit_factors` | $O\left(\sum_u m_u(h_u+1)d\right)$ | $O(2n_i d)$ |

The `svdpp` bound counts the $P$, $Q$ and $Y$ updates; the asymmetric bound
adds the rated-set loop. With an average history $\bar h$ and an average
rated count $\bar r$, the epoch costs $O(n(\bar h+2)d)$ and
$O(n(\bar h+\bar r+1)d)$ respectively.

In the demo, 602 ratings with an average implicit row of about 14 items and 60
epochs means roughly half a million row updates of $Y$ per variant, on top of
36,000 dot products. That is small enough to run in a few seconds in pure
Python. At Netflix scale the pairwise loop would be replaced by a vectorised
batch update or by alternating least squares, because Python-level loops over
hundreds of millions of ratings are not viable.

Memory is dominated by $Q$ and $Y$, which are $n_i\times d$ each. `svdpp`
adds $P$ at $n_u\times d$; `asymmetric` adds $X$ at $n_i\times d$ instead. The
implicit sums themselves are never stored, which is why the memory does not
grow with the number of interactions.

## Failure modes

1. **Temporal leakage in the implicit matrix.** The most common mistake is to
   build $N(u)$ from the full interaction log, including the item being
   predicted. The model then sees the answer and offline metrics look excellent
   while online performance does not move. Build the implicit set from events
   strictly before the rating timestamp, and re-build it per evaluation fold.

2. **Empty or tiny implicit histories.** With $\lvert N(u)\rvert=0$, $s_u$ is
   zero, so `implicit_factors` predicts only $\mu+b_u+b_i$ and `svdpp` falls
   back to $p_u$. That is graceful, but it means the model has no advantage for
   a user with no history. The fix is a content prior or a popularity fallback,
   not a larger factor dimension.

3. **Over-regularising popular items.** Every rating of an item that contains
   $j$ in its history applies $-\lambda y_j$, so a popular item's implicit
   factor is shrunk once per appearance per epoch. With a large $\lambda$ the
   popular items collapse towards zero and the model loses the very signal that
   makes it useful. Production implementations often use a separate, smaller
   regularisation for $Y$, or apply weight decay once per epoch rather than per
   update.

4. **Learning-rate blow-up.** The implicit sum couples many rows, so a step
   that is safe for plain matrix factorisation can be too large here. The
   symptom is a train RMSE that falls and then rises, or factors with norms in
   the hundreds. The demo's learning rate of 0.01 and its 60 epochs are tuned
   for that scale; start lower when the rating count grows.

5. **Treating the rating scale as interval data.** The squared loss assumes
   that the difference between 1 and 2 means the same as between 4 and 5.
   Ratings are usually ordinal. A monotone transform or a ranking loss is
   safer when the scale is coarse.

6. **Optimistic random splits.** A random per-user split lets the model learn
   a user's taste from ratings given at the same time as the test rating. Use
   leave-one-out by time or a global time cut. The demo uses a random split
   because the data is synthetic and has no timestamps; do not copy that choice
   to real logs.

A smaller trap is the cache. If the refresh at the end of `fit` were removed,
`user_repr_` would stay `None` and `predict` would raise rather than return
stale numbers. That is deliberate: a silent stale prediction is worse than a
crash.

## Applications

SVD++ belongs to the explicit-feedback era, but the pattern is everywhere.
Streaming services use it to predict star ratings and to seed a ranker when a
user has rated only a few titles. E-commerce sites use the same model on
product reviews, where the implicit set is the browse or purchase log and the
explicit set is the review score. Music services blend it with play counts,
which are a natural implicit signal and much denser than ratings.

The user-history summary is the part that survived. YouTube's recommendation
model averages embeddings of watched videos into a user vector; session-based
recommenders run a GRU over the click sequence and use the final state as the
user representation; two-tower retrieval does the same with a learned pooling
layer. SVD++ is the linear ancestor of all of them.

It is also a strong baseline. Before a neural model is deployed, an SVD++ fit
on the same features gives a number to beat and a sanity check on the data
pipeline. If a deep model cannot beat it, the problem is usually the features
or the split, not the architecture.

## References

- Koren (2008), *Factorization Meets the Neighborhood: a Multifaceted
  Collaborative Filtering Model*. Introduces SVD++ and the normalised implicit
  sum.
- Koren, Bell and Volinsky (2009), *Matrix Factorization Techniques for
  Recommender Systems*. A survey with the bias model and practical tuning
  advice.
- Paterek (2007), *Improving Regularized Singular Value Decomposition for
  Collaborative Filtering*. The asymmetric user representation.
- Rendle (2010), *Factorization Machines*. Shows the user-item factorisation
  as a special case of a pairwise feature model.
- Hu, Koren and Volinsky (2008), *Collaborative Filtering for Implicit Feedback
  Datasets*. The confidence-weighted alternative when only implicit data is
  available.
- Bell and Koren (2007), *Scalable Collaborative Filtering with Jointly Derived
  Neighborhood Interpolation*. The neighbourhood view that SVD++ blends with
  factorisation.
