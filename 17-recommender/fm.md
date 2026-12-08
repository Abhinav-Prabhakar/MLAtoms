# Factorization machines — interactions without the interaction table

A factorization machine scores a sparse feature vector with a global bias, one
weight per feature, and a pairwise interaction between every pair of active
features. The interaction coefficient is the dot product of two small
embeddings, so a table that would need `F * (F - 1) / 2` parameters needs only
`F * k`. That is the whole idea, and it is why the model can learn from
combinations of features that never appeared together in training.

With a user one-hot block and an item one-hot block, the machine is exactly
biased matrix factorisation: the interaction term is a user-item dot product
and the linear terms are the two biases. With genre, tag or context features in
the vector, it becomes a recommender that shares statistical strength across
feature values. The atom trains the machine three ways — AdaGrad SGD, plain SGD
and alternating least squares — and compares it with an explicit second-order
polynomial that keeps the full pair table as a baseline.

The demo uses 8 users, 10 items, 44 training ratings and 12 test ratings from a
rank-two generator. The global-mean baseline has RMSE 0.516. AdaGrad reaches
0.240 and plain SGD 0.296 with identical hyperparameters, which isolates the
optimiser as the difference. ALS reaches 0.218, the best of the four. The
explicit polynomial has 99 parameters against the machine's 55, fits the
training set to 0.024, and still tests at 0.302: it memorises the observed
cells without learning the low-rank structure. All 24 malformed calls are
refused, and the same seed reproduces the same predictions.

## Intuition

Linear models treat features independently. A recommender that learns a weight
per user and a weight per item can capture who is generous and what is good,
but it cannot represent the fact that a particular user likes a particular
genre. Adding the product of every user indicator and every genre indicator
gives the model that ability, at the cost of one parameter per pair. With ten
thousand users and a thousand tags, that is ten million parameters, most of
which are estimated from a handful of interactions or from none at all.

The factorization machine replaces the pair table with a low-rank product. Each
feature gets a vector of length `k`, and the coefficient for the pair is their
dot product. A user and a tag that never co-occur in training can still get a
sensible score, because the user vector and the tag vector are each estimated
from their own interactions with other features. This is the same sharing
argument as matrix factorisation, applied to arbitrary features instead of only
user and item ids.

The linear part is not optional in practice. The interaction term is zero
whenever a feature is absent, so a feature that appears alone in a vector gets
no signal from the pairwise sum. The linear weight is what carries the
marginal effect, and the interaction is a correction on top. A model with only
interactions can still fit a rating matrix with two one-hot blocks, because the
cross term is present, but it loses the biases that make the baseline strong.

Training is a small variation on the matrix-factorisation loop. For the two
one-hot blocks there are exactly two active features, so the gradient of the
interaction is the other feature's vector. AdaGrad gives each coordinate its
own step size, which matters because rare features receive far fewer updates
than popular ones. ALS solves each feature's weights and vector exactly given
the rest, which is the same alternating ridge idea as before, now with a design
matrix that changes per block. The explicit polynomial is the straw man: it
fits the full pair table with ridge and shows what the low-rank constraint buys.

## Variants

| variant | model | training | interaction |
|:--|:--|:--|:--|
| `fm` | bias + linear + low rank | AdaGrad SGD | factorised |
| `fm_sgd` | bias + linear + low rank | constant-rate SGD | factorised |
| `fm_als` | bias + linear + low rank | alternating ridge | factorised |
| `second_order` | bias + linear + full table | ridge regression | explicit |

- **`fm`** — the full machine with per-coordinate AdaGrad steps. The
  accumulator for each parameter is the sum of its squared gradients, so a
  feature that has been updated many times takes smaller steps and a rare
  feature keeps moving. This is the standard way to train an FM on sparse
  features and the default in this atom. In the demo it reaches 0.240, well
  ahead of the same model with a constant step.

- **`fm_sgd`** — the identical model and the identical initialisation, trained
  with a constant learning rate. With the demo's settings it reaches 0.296,
  which is the price of a single global step size on features with very
  different frequencies. It is useful as an ablation and as the simplest
  possible implementation; on a dense, well-scaled design it can match AdaGrad.

- **`fm_als`** — alternating least squares. Fix the item side, and each user's
  linear weight and factor vector solve one ridge regression with the item
  factors as the design; then fix the user side and do the same for items.
  There is no learning rate, and each solve is exact, so the objective
  decreases every sweep. It reaches 0.218 in the demo, the best of the four,
  at the cost of a normal-equation solve per feature per sweep.

- **`second_order`** — the explicit polynomial baseline. The design row is the
  intercept, the user one-hot, the item one-hot and the user-item cross term,
  and the pair table is fitted by ridge regression. It is the model that the
  FM approximates, with no low-rank constraint. Its 99 parameters on 44
  observations fit the training set almost perfectly and test worse than the
  55-parameter machine, which is the clearest demonstration of what the
  factorisation buys.

All variants share `fit(R)`, `predict(user, item)`, `predict_all(user)`,
`recommend(user, k=10, exclude_seen=True)` and `rmse(R)`. `R` is a dense
non-negative user-by-item matrix with zero marking a missing entry; at least two
users, two items and two rated entries are required. `factors` is the embedding
dimension, `epochs` the number of SGD passes or ALS sweeps, `learning_rate` the
SGD step, `regularization` the L2 or ridge penalty, and `seed` the factor
initialisation and visit order.

## Derivation

### The model

Let \(x\in R^{F}\) be a sparse feature vector and \(v_f\in R^{k}\) the
embedding of feature \(f\). The prediction is

$$
\hat y(x)=w_0+\sum_{f=1}^{F}w_f x_f
+\sum_{f=1}^{F}\sum_{g=f+1}^{F}
\langle v_f,v_g\rangle\,x_f x_g.
\qquad (1)$$

The first sum is the linear part, the second is the pairwise part, and
\(w_0\) is the global bias. For a user-item pair with one-hot blocks of sizes
\(U\) and \(I\), exactly two features are active, say \(u\) and \(U+i\), so
(1) collapses to

$$
\hat y_{ui}=w_0+w_u+w_{U+i}+v_u^{\top}v_{U+i}.
\qquad (2)$$

That is biased matrix factorisation with the user and item biases renamed.
The equivalence is exact, not approximate, which is why an FM on two one-hot
blocks is a sanity check for the implementation rather than a new model.

### The square trick

Evaluating (1) naively costs \(O(F^{2}k)\), because every pair of active
features contributes a dot product. The pairwise sum can be rewritten as

$$
\sum_{f<g}\langle v_f,v_g\rangle x_f x_g
=\frac{1}{2}\left(
\left\lVert\sum_f v_f x_f\right\rVert^2
-\sum_f\left\lVert v_f\right\rVert^2 x_f^2
\right).
\qquad (3)$$

The right-hand side is \(O(Fk)\): one weighted sum of the embeddings, one
squared norm, and one weighted sum of squared norms. For binary features
\(x_f^2=x_f\), so the second term is a sum over active features only. This
identity is what makes FMs practical on wide sparse vectors, and it is why the
model is often described as a linear-time interaction layer.

### The objective

For observed ratings, the regularised squared error is

$$
L=\sum_{n=1}^{N}\left(y_n-\hat y(x_n)\right)^2
+\lambda\left(w_0^2+\sum_f w_f^2+\sum_f\lVert v_f\rVert^2\right).
\qquad (4)$$

Only the observed entries are in the sum; a missing rating is not a zero. The
penalty applies to the linear weights and the embeddings; the intercept is
usually left unpenalised, and this implementation starts it at the observed
mean. The regularisation is what keeps a feature seen once from getting an
arbitrarily large vector.

### SGD

For one example with active features \(u\) and \(i\), let
\(e=y-\hat y\). The gradients of \(\frac{1}{2}e^{2}\) with respect to the
parameters are

$$
\frac{\partial\hat y}{\partial v_u}=v_i,\qquad
\frac{\partial\hat y}{\partial v_i}=v_u,
\qquad
\frac{\partial}{\partial\theta}=-e\,\frac{\partial\hat y}{\partial\theta}
+\lambda\theta.
\qquad (5)$$

The code updates with the negative gradient, \(e\,v_i-\lambda v_u\) and so on,
which is the same direction with the factor of two absorbed into the learning
rate. The two embeddings are copied before either is written, so the user
update and the item update use the same point. For a general sparse vector the
gradient would sum over every other active feature, which is exactly the
\(O(Fk)\) sum in (3).

### AdaGrad

A single learning rate is a poor fit for sparse features: a popular item
receives thousands of updates and a rare one receives three. AdaGrad divides
the step for each coordinate by the square root of its accumulated squared
gradient:

$$
G_t=G_{t-1}+g_t^2,\qquad
\theta_t=\theta_{t-1}+\eta\,g_t/\sqrt{G_t+\epsilon}.
\qquad (6)$$

The accumulator only grows, so the effective step decays over training. That
is deliberate: early updates make large moves, and later updates fine-tune.
The implementation accumulates the regularised gradient, penalty included,
which is a common variant; the alternative is to accumulate only the loss
gradient and apply the penalty separately. Both work, but they are not
identical, and the choice should be fixed when comparing runs.

### ALS

With the item side fixed, the terms for user \(u\) are a ridge regression over
the items they rated. Let \(A_u\) be the matrix whose rows are
\([1,v_{U+i}]\) for \(i\in I_u\), and let
\(t_u=r_{u,I_u}-w_0-w_{I_u}\) be the residual target after the global and item
biases. Then

$$
\begin{bmatrix}w_u\\ v_u\end{bmatrix}
=\left(A_u^{\top}A_u+\lambda I\right)^{-1}A_u^{\top}t_u.
\qquad (7)$$

The item update is the mirror image with the user factors as the design and the
user biases subtracted. Each solve is \((k+1)\times(k+1)\), and the ridge term
makes it positive definite even when a user has fewer than \(k+1\) ratings.
One sweep is a Gauss-Seidel pass over the two blocks, and the objective
decreases at every half-sweep because each block solve is exact.

### The explicit polynomial

The second-order baseline keeps every cross term as a free parameter. Its
design row for an observed pair is

$$
z_{ui}=\left[1,\ e_u,\ e_i,\ e_u\otimes e_i\right]
\in R^{1+U+I+UI},
\qquad (8)$$

and the coefficients solve the ridge system

$$
\beta=\left(Z^{\top}Z+\lambda P\right)^{-1}Z^{\top}y,
\qquad (9)$$

where \(P\) is the identity except for a zero in the intercept position. This
is the full pair table restricted to the two blocks: within-user and
within-item products are always zero for distinct one-hots, and the diagonal
products are the linear terms. In general a polynomial over \(F\) features has
\(1+F+F(F-1)/2\) parameters; the block structure cuts the effective count to
\(1+U+I+UI\).

### Parameter counts

The comparison that matters is

$$
p_{\mathrm{FM}}=1+F+Fk,\qquad
p_{\mathrm{poly}}=1+F+UI,
\qquad (10)$$

with \(F=U+I\). In the demo \(F=18\), \(k=2\), \(U=8\) and \(I=10\), so the
machine has 55 parameters and the polynomial 99. The polynomial has more
parameters than observations once the training set is small, while the machine
has a rank constraint that ties every cell to two vectors. That is the
low-rank prior in its simplest form.

The root-mean-square error on a set of rated entries is

$$
\mathrm{RMSE}=\sqrt{\frac{1}{\lvert\Omega\rvert}
\sum_{(u,i)\in\Omega}\left(r_{ui}-\hat r_{ui}\right)^2},
\qquad (11)$$

which is the metric the demo reports. It measures the rating value, not the
ranking; a model with a good RMSE can still order the unseen items badly.

## Code walkthrough

The file has one class, `FactorizationMachine`, with two storage layouts: the
bias, a linear vector and a factor matrix for the three low-rank variants, and
a coefficient vector for `second_order`. `fit` validates the matrix and
dispatches; `_matrix` turns the parameters into a dense prediction matrix;
`predict`, `recommend` and `rmse` read from it.

### The score

The score is equation (2) written for the two one-hot blocks.

```python
    def _score(self, user: int, item: int) -> float:
        return float(self.bias_ + self.linear_[user]
                     + self.linear_[self.n_users_ + item]
                     + self.factors_[user] @ self.factors_[
                         self.n_users_ + item])
```

`linear_` has one entry per feature, with the user block first and the item
block second, so the item weight is at offset `n_users_ + item`. The factor
matrix has the same layout, and the interaction is the dot product of the two
rows. Writing the score as a method keeps the SGD loop and the prediction path
consistent; a mismatch between them is a classic source of silent training
bugs.

### The prediction matrix

The dense matrix broadcasts the two linear blocks and multiplies the factors.

```python
        matrix = (self.bias_ + self.linear_[:self.n_users_, None]
                  + self.linear_[self.n_users_:][None, :])
        matrix = matrix + (self.factors_[:self.n_users_]
                           @ self.factors_[self.n_users_:].T)
        return matrix
```

`linear_[:U, None]` is a column and `linear_[U:][None, :]` is a row, so the
sum broadcasts to the full user-by-item grid. The factor product is the
`U`-by-`I` interaction table, computed in one matrix multiply. This is the
same shape as the biased MF prediction in the previous atom, which is the
equivalence of (2) in code form.

### The SGD gradients

The gradient block is shared by both SGD variants.

```python
                error = float(values[index] - self._score(user, item))
                offset = self.n_users_ + item

                bias_gradient = error
                user_gradient = error - penalty * self.linear_[user]
                item_gradient = error - penalty * self.linear_[offset]
                user_vector = self.factors_[user].copy()
                item_vector = self.factors_[offset].copy()
                user_factor_gradient = (
                    error * item_vector - penalty * user_vector)
                item_factor_gradient = (
                    error * user_vector - penalty * item_vector)
```

The two factor copies are the important part. Without them, the user update
would change the vector that the item gradient reads, and the pair would no
longer be a simultaneous step. The gradients are the negative of (5), scaled by
the learning rate in the update. The bias has no penalty, matching the usual
convention that the intercept is estimated from every example.

### AdaGrad

The adaptive branch maintains a separate accumulator per coordinate.

```python
                    bias_accumulator += bias_gradient ** 2
                    self.bias_ += rate * bias_gradient / np.sqrt(
                        bias_accumulator)
                    linear_accumulator[user] += user_gradient ** 2
                    linear_accumulator[offset] += item_gradient ** 2
                    self.linear_[user] += rate * user_gradient / np.sqrt(
                        linear_accumulator[user])
                    self.linear_[offset] += rate * item_gradient / np.sqrt(
                        linear_accumulator[offset])
                    factor_accumulator[user] += user_factor_gradient ** 2
                    factor_accumulator[offset] += item_factor_gradient ** 2
                    self.factors_[user] += rate * user_factor_gradient / (
                        np.sqrt(factor_accumulator[user]))
                    self.factors_[offset] += rate * item_factor_gradient / (
                        np.sqrt(factor_accumulator[offset]))
```

Every accumulator is initialised to `1e-8` so the first division is finite. The
factor accumulators are matrices, not scalars, because each coordinate of the
embedding has its own history. Note that the accumulators for the user and item
features are distinct rows of the same array; a feature id appears in only one
block, so there is no collision.

The constant-rate branch is the same update without the division.

```python
                    self.bias_ += rate * bias_gradient
                    self.linear_[user] += rate * user_gradient
                    self.linear_[offset] += rate * item_gradient
                    self.factors_[user] += rate * user_factor_gradient
                    self.factors_[offset] += rate * item_factor_gradient
```

Both branches share the gradient computation, so the demo's comparison isolates
the step-size rule rather than the model or the initialisation.

### The ALS solve

The user half-sweep builds one augmented design per user.

```python
                design = np.column_stack(
                    [np.ones(len(items)), self.factors_[item_rows]])
                target = (R[user, items] - self.bias_
                          - self.linear_[item_rows])
                solution = np.linalg.solve(
                    design.T @ design + identity, design.T @ target)
                self.linear_[user] = solution[0]
                self.factors_[user] = solution[1:]
```

`items` are the items the user rated, `item_rows` are their factor rows, and
the ones column is the bias feature. The target removes the global mean and the
current item biases, which are the terms not being solved for. The solution's
first entry is the user bias and the rest is the factor vector, which is why
the slice starts at one. The `identity` matrix is `(k+1)`-by-`(k+1)` and is
built once per sweep.

### The explicit polynomial

The design rows are sparse by construction: one intercept, one user, one item
and one cell.

```python
        design[:, 0] = 1.0
        design[np.arange(len(values)), 1 + users] = 1.0
        design[np.arange(len(values)),
               1 + self.n_users_ + items] = 1.0
        cell = self.n_users_ + self.n_items_ + 1
        design[np.arange(len(values)),
               cell + users * self.n_items_ + items] = 1.0
        penalty = self.regularization * np.eye(width)
        penalty[0, 0] = 0.0
        self.coefficients_ = np.linalg.solve(
            design.T @ design + penalty, design.T @ values)
```

`np.arange(len(values))` is the row index, so each assignment writes one
nonzero per row. The cell index is the flattened user-item pair, which makes
the cross-term block an `(U * I)`-length slice of the coefficient vector. The
intercept is excluded from the penalty by zeroing its diagonal entry, so the
model can fit the mean without shrinkage.

At prediction time the coefficient vector is unpacked back into the three
blocks.

```python
            user_bias = coefficients[1:1 + users]
            item_bias = coefficients[1 + users:1 + users + items]
            cells = coefficients[1 + users + items:].reshape(users, items)
            return (coefficients[0] + user_bias[:, None]
                    + item_bias[None, :] + cells)
```

The reshape turns the flat cell block into the interaction table, and the
broadcasts add the two bias vectors. This branch is separate from the factor
branch because the parameters mean different things: a cell coefficient is a
free number, not a dot product.

### Ranking

The recommendation path is shared with the other atoms in the chapter.

```python
        scores = self._matrix()[user].copy()
        if exclude_seen:
            scores[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]
```

`-np.inf` marks the items the user rated in training, and `np.isfinite`
removes them together with any non-finite prediction. `np.lexsort` orders by
score descending and item id ascending. The final gather maps positions back to
item ids. For a rating model the predictions are bounded in principle, but the
factor model is unbounded, so a non-finite guard is still cheap insurance.

### What the demo checks

The optimiser comparison uses identical settings.

```python
    assert scores["fm_als"] < scores["second_order"]
    assert scores["fm"] < scores["second_order"]
    assert scores["fm"] < scores["fm_sgd"]
```

The first two say that both low-rank fits beat the explicit polynomial on
held-out data, which is the low-rank claim. The third says that AdaGrad beats
constant-rate SGD when the model, the factors, the epochs and the penalty are
the same; only the step-size rule differs. The `second_order` variant fits the
training set to 0.024, far below the machine's 0.099, and still loses on test:
the comparison is about generalisation, not capacity to memorise.

The parameter counts are printed and asserted by construction, not by a magic
constant.

```python
    parameters_fm = 1 + model.n_users_ + model.n_items_
    parameters_fm += (model.n_users_ + model.n_items_) * model.factors
    parameters_so = 1 + model.n_users_ + model.n_items_
    parameters_so += model.n_users_ * model.n_items_
```

The first count is (10) with \(F=U+I\); the second is the block-structured
polynomial. Printing both next to the RMSE makes the comparison concrete: 55
parameters reach 0.240, 99 parameters reach 0.302. The factor shape assertion
checks that the embedding matrix has one row per feature, which catches an
off-by-one in the block offsets.

## Complexity

Let \(F\) be the number of features, \(k\) the embedding size, \(n\) the number
of observed ratings and \(E\) the number of epochs. A prediction costs
\(O(Fk)\) with the square trick of (3); without it, the pairwise sum would be
\(O(F^{2}k)\). An SGD epoch costs \(O(nk)\) for the two-block case, because
each example touches two embeddings, or \(O(nFk)\) for a general sparse vector
with \(F\) active features. A full run is \(O(Enk)\) time and
\(O(Fk+F)\) memory, the latter for the factors and the linear weights.

ALS costs \(O(E(nk^{2}+Fk^{3}))\): each feature block builds a
\((k+1)\times(k+1)\) normal matrix from its observations, which is
\(O(n_f k^{2})\), and solves it in \(O(k^{3})\). The linear term in \(n\) is
usually the dominant one, and the cubic term matters only for large \(k\). The
memory is the same as SGD plus the temporary design matrix per block.

The explicit polynomial costs \(O(d^{3}+nd^{2})\) time and \(O(d^{2})\) memory
for the normal equations, with \(d=1+U+I+UI\). That is cubic in the number of
cells, which is why it is a baseline for small matrices and not a production
model. The FM's advantage is not only statistical but computational: its
prediction is linear in \(F\) and its parameter count is linear in \(F\) for
fixed \(k\).

The demo's counts are 8 users, 10 items, 18 features, 44 training ratings, 12
test ratings, two factors, 200 epochs per SGD variant, 25 ALS sweeps, 8,800
SGD updates per optimiser, 450 ALS solves and one 99-by-99 ridge solve. The
baseline is 0.516 and the best test RMSE is 0.218. Wall-clock time is
machine-dependent and is not part of the contract.

## Failure modes

1. **One-hot ids alone make this matrix factorisation.** If the only features
   are a user block and an item block, the FM is exactly biased MF and adds no
   information over the previous atom. The model earns its name when side
   features, context or feature crosses are in the vector. Diagnose by
   comparing against the MF baseline; a large gap means the extra features are
   carrying signal.

2. **Dense numeric features need binning.** The pairwise term assumes binary
   or sparse indicators. A raw price or timestamp makes \(x_f x_g\) a product
   of magnitudes, which changes the scale of the interaction and can dominate
   the loss. Bin continuous features into one-hots, or normalise them and
   accept that the interaction is a product of standardised values.

3. **Rare features are under-trained.** A feature seen twice gets two gradient
   steps, and its embedding is close to its initialisation. AdaGrad helps, but
   it cannot invent data. Use a minimum frequency cutoff, share embeddings
   across related features, or fall back to the linear term for rare values.

4. **The factor count is a capacity knob.** Too small and the model cannot
   represent the interactions; too large and it overfits the observed pairs.
   The right value is usually between 4 and 64 for recommender data. Tune it on
   a validation split, and watch the gap between training and test RMSE. The
   demo's rank-two generator needs only two factors, which is why 55
   parameters suffice.

5. **The explicit polynomial is not a fair straw man at every scale.** With
   very few observations and strong ridge, it can be competitive; with many
   observations per cell, the full table is the better model because it has no
   rank constraint. The comparison here is deliberately in the small-data
   regime where the low-rank prior wins. Do not conclude that FMs always beat
   polynomial regression.

6. **AdaGrad's step decays to nothing.** The accumulator only grows, so after
   many epochs the effective learning rate can become too small to move. This
   is usually benign, but a run that stalls early may need a larger initial
   rate, a fresh accumulator, or a different optimiser. Monitor the update norm,
   not just the loss.

7. **ALS is not scalable on wide features.** One normal-equation solve per
   feature per sweep is fine for thousands of features and painful for
   millions. The design matrix also changes as the opposite block moves, so
   the method does not parallelise as cleanly as SGD. Use it on moderate
   feature counts or as a strong baseline.

8. **Missing ratings are not zeros.** Fitting only the observed entries is
   correct for explicit ratings. For implicit data, a zero is not a dislike,
   and the squared-error objective will treat every unobserved pair as a
   negative if it is included. Use a confidence-weighted or pairwise loss
   instead, as in the implicit ALS and BPR atoms.

9. **A cold feature has no weights.** A new user or item has no linear weight
   and no embedding, so the prediction collapses to the global mean and the
   recommendation is arbitrary. Content features can carry a new item, but a
   brand-new id cannot. Plan a fallback rather than fitting a factor for an
   entity with no observations.

10. **The evaluation split can leak.** A random split puts ratings from the
    same session on both sides, and high-cardinality id features can memorise
    the split. Use a temporal split and report both RMSE and a ranking metric;
    the demo's split is random because the generator has no time.

## Applications

- **Click-through rate prediction.** Categorical features such as user id,
  item id, device, hour and context are one-hot encoded, and the FM's pairwise
  term captures the crosses that a linear model misses. This is the setting
  where the model became an industry standard.
- **Recommenders with side information.** Genre, tag, author and price-band
  features join the user and item blocks. A new item with tags but no
  interactions can still be scored through its feature embeddings.
- **Context-aware ranking.** Time of day, location and device interact with
  user taste; an FM can learn that a genre is preferred on a particular device
  without a separate model per context.
- **Feature crosses beyond pairs.** The pairwise model handles two-way
  interactions; higher-order FMs and field-aware FMs extend the same idea to
  three-way and field-specific interactions, at a higher cost.
- **A strong baseline for deep models.** Wide-and-deep, DeepFM and DCN all
  contain an FM-like component. A tuned FM is the baseline that a neural model
  must beat, and often the difference is smaller than expected.
- **Where it is a trap.** Purely dense numeric data with no meaningful
  crosses, catalogues with severe cold start and no side features, and tasks
  where the ranking order matters more than the rating value. Also avoid it
  when the feature count is so large that even one embedding per feature does
  not fit in memory; hashing or a smaller vocabulary is then required.

## References

- Rendle (2010), *Factorization Machines*. The original model, the square
  trick and the equivalence to matrix factorisation on one-hot data.
- Rendle (2012), *Factorization Machines with libFM*. The practical training
  guide, including SGD, ALS and the per-coordinate adaptive steps used here.
- Rendle, Gantner, Freudenthaler and Schmidt-Thieme (2011), *Fast
  Context-Aware Recommendations with Factorization Machines*. The
  context-aware application that made FMs a recommender default.
- Juan, Zhuang, Chin and Lin (2016), *Field-aware Factorization Machines for
  CTR Prediction*. The field-aware extension and the winning solution of the
  Kaggle Criteo challenge.
- Guo, Tang, Ye, Li and He (2017), *DeepFM: A Factorization-Machine based
  Neural Network for CTR Prediction*. The wide-and-deep model that combines an
  FM with an MLP.
- Blondel, Fujino, Ueda and Ishihata (2016), *Higher-Order Factorization
  Machines*. The generalisation from pairs to higher-order interactions.
