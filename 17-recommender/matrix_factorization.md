# Matrix factorisation — predict ratings with low-rank factors

Matrix factorisation replaces a sparse rating matrix with two thin matrices
whose product fills the holes. Each user gets a latent vector, each item gets a
latent vector, and the predicted rating is their dot product plus a global mean
and two biases. The model has no features to engineer and no content to parse;
the ratings themselves are the supervision. Five variants train the same idea
in different ways: plain SGD, biased SGD, alternating least squares, truncated
SVD on a filled matrix, and nuclear-norm soft-impute.

The demo generates an 8-by-10 matrix from a rank-two model with user and item
biases, keeps 44 ratings for training and 12 for testing. The global-mean
baseline has test RMSE 0.516. Plain SGD reaches 0.287, biased MF 0.243, ALS
0.229, truncated SVD 0.482 and soft-impute 0.321. The learned user biases
correlate 0.852 with the generating biases, a held-out rating is predicted as
2.904 with an error of 0.045, and the spectral reconstructions have rank three.
All 24 malformed calls are refused, and the same seed reproduces the same
predictions.

## Intuition

Most of a rating is not personal. A user who rates everything highly gives a
high rating to a new item; an item that everyone likes gets a high rating from
a new user. The global mean captures the scale, a user bias captures the
user's generosity, and an item bias captures the item's quality. Those three
terms alone are a strong baseline, and they are the first thing to fit.

What remains after the biases is the interaction: does *this* user like *this*
item more than the biases predict? A full interaction table has one parameter
per user-item pair, which is exactly the table we are trying to fill, so it
cannot generalise. The low-rank assumption says the interaction is generated
by a small number of latent tastes. A user vector might encode a preference
for quiet films, and an item vector might encode how quiet the film is; the dot
product then predicts the interaction with only `U * k + I * k` parameters
instead of `U * I`.

The rank is the capacity knob. Rank one is a single taste axis; rank fifty can
memorise a small matrix. A good rank is large enough to capture the real
structure and small enough that every factor is supported by many ratings. The
L2 penalty does the same job continuously: it shrinks factors that are
estimated from few observations, which is the matrix-factorisation version of
the shrinkage used by the popularity baseline.

The five variants differ in how they solve the same non-convex least-squares
problem, and in how much of the missing-data structure they respect.

- SGD visits one rating at a time and moves the two factors against the error.
  It scales to large matrices and is the default in practice, but it is
  sensitive to the learning rate and the visit order.
- ALS solves for all user factors with the item factors fixed, then for all
  item factors with the user factors fixed. Each step is a ridge regression
  with a closed-form solution, so the objective decreases every sweep. It is
  easier to tune and trivially parallel across users or items, at the cost of
  materialising the normal equations.
- Truncated SVD fills the missing entries with a user mean and keeps the top
  singular values. It is one matrix decomposition, not an iterative
  completion, and it optimises the wrong objective: it reconstructs the filled
  matrix, not the observed entries. That makes it a fast baseline and a poor
  final model.
- Soft-impute fixes the objective. It minimises squared error on the observed
  entries plus a nuclear-norm penalty, which is the convex relaxation of the
  rank constraint. The proximal step is an SVD with soft-thresholded singular
  values, and missing entries are filled with the current estimate rather than
  a fixed mean.

The last two are spectral methods and share the SVD; the first three are
iterative least-squares methods. Keeping them in one file makes the trade-off
visible: the same predictor, different optimisation, different assumptions
about missingness.

## Variants

| variant | model | training | missing data |
|:--|:--|:--|:--|
| `sgd` | factors only | per-rating SGD | ignored |
| `biased_mf` | biases + factors | per-rating SGD | ignored |
| `als` | biases + factors | alternating ridge | ignored |
| `svd` | filled matrix | truncated SVD | user-mean fill |
| `regularized` | nuclear norm | soft-impute | current estimate |

- **`sgd`** — the plain factor model `p_u . q_i`, trained by stochastic
  gradient descent with L2 on the factors. It has no global mean and no
  biases, so it has to absorb the scale into the factors, which slows
  convergence and wastes capacity. It is the right ablation for asking whether
  the biases matter. In the demo it reaches 0.287 against 0.243 for the biased
  model.

- **`biased_mf`** — the full model `mu + b_u + b_i + p_u . q_i`, trained by
  SGD. The global mean is computed once; the biases and factors move together.
  It is the default choice for explicit ratings and the model the Netflix
  prize made standard. The demo recovers user biases with correlation 0.852
  and reaches the second-best test RMSE.

- **`als`** — the same biased model, trained by alternating least squares.
  With the item side fixed, each user's factors and bias solve one ridge
  regression; with the user side fixed, each item does the same. The objective
  decreases every sweep, there is no learning rate, and the work parallelises
  over users and items. It reaches 0.229 in the demo, the best of the five,
  with 25 sweeps.

- **`svd`** — fill each missing entry with the user's mean rating, take the
  truncated SVD, and use the reconstruction as the prediction. It is one
  decomposition and needs no iterations, but the fill is a modelling
  assumption: a missing rating is treated as equal to the user's average, and
  the SVD spends capacity reconstructing those invented values. The demo's
  0.482 is only slightly better than the global mean and much worse than the
  iterative methods. Use it as a baseline, not as a production model.

- **`regularized`** — soft-impute, the nuclear-norm completion. It minimises
  squared error on the observed entries plus a penalty on the sum of singular
  values. The penalty is the convex surrogate for rank, and the proximal step
  is an SVD whose singular values are reduced by the threshold and clipped at
  zero. Missing entries are filled with the current reconstruction, so the
  model never commits to a fixed imputation. The demo reaches 0.321, better
  than the plain SVD and worse than the biased least-squares models.

All variants share `fit(R)`, `predict(user, item)`, `predict_all(user)`,
`recommend(user, k=10, exclude_seen=True)` and `rmse(R)`. `R` is a dense
user-by-item matrix with zero marking a missing entry; ratings must be
non-negative, with at least two users, two items and two observed entries.
`factors` is the latent dimension, `epochs` the number of passes or sweeps,
`learning_rate` the SGD step, `regularization` the L2 penalty or the
soft-impute threshold, and `seed` the initialisation and visit order. The
`loss_` list stores the training RMSE after each pass; `svd` has a single
entry.

## Derivation

### The biased factor model

Let \(r_{ui}\) be the rating of user \(u\) for item \(i\), observed on the set
\(\Omega\). The model is

$$
\hat r_{ui}=\mu+b_u+b_i+p_u^{\top}q_i,
\qquad (1)$$

where \(\mu\) is the global mean, \(b_u\) and \(b_i\) are scalar biases, and
\(p_u,q_i\in R^k\) are the latent factors. The prediction is linear in each
block, which is what makes both SGD and ALS tractable. The biases are not
identifiable without a constraint: adding a constant to every \(b_u\) and
subtracting it from every \(b_i\) leaves the prediction unchanged. The usual
fix is to centre the biases or to regularise them towards zero, which is what
the L2 term does.

### The objective

The regularised least-squares objective is

$$
L=\sum_{(u,i)\in\Omega}
\left(r_{ui}-\hat r_{ui}\right)^2
+\lambda\left(\sum_u\lVert p_u\rVert^2+\sum_i\lVert q_i\rVert^2
+\sum_u b_u^2+\sum_i b_i^2\right).
\qquad (2)$$

Only observed pairs enter the first sum. The missing entries are not zeros;
they are unknown, and treating them as zeros is the mistake the SVD baseline
makes. The penalty is the same for every parameter in this implementation; a
production system often uses a smaller penalty on the biases, because a bias
is estimated from many ratings and is less prone to overfitting than a factor.

### SGD

For one observed pair, define the error

$$
e_{ui}=r_{ui}-\hat r_{ui}.
\qquad (3)$$

The stochastic gradient step for the factors is

$$
p_u\leftarrow p_u+\eta\left(e_{ui}q_i-\lambda p_u\right),\qquad
q_i\leftarrow q_i+\eta\left(e_{ui}p_u-\lambda q_i\right),
\qquad (4)$$

and for the biases

$$
b_u\leftarrow b_u+\eta\left(e_{ui}-\lambda b_u\right),\qquad
b_i\leftarrow b_i+\eta\left(e_{ui}-\lambda b_i\right).
\qquad (5)$$

The factor update uses the *old* value of the other factor; updating \(p_u\)
before reading \(q_i\) would make the step asymmetric and break the symmetry of
the model. The code copies both vectors before writing either, which is the
same precaution. The global mean is not updated during training; it is fixed
at the mean of the observed ratings.

The learning rate has to be small enough that the factors do not oscillate.
A useful scale is \(1/\sqrt{\text{number of ratings}}\), but the demo uses a
constant \(0.03\) because the matrix is tiny and the factors start near zero.
The regularisation term is applied on every step, so a factor that is never
touched by a rating decays towards zero.

### ALS

ALS fixes one side and solves the other exactly. With the item factors and
item biases fixed, the terms for user \(u\) decouple from every other user:

$$
\min_{p_u,b_u}\sum_{i\in I_u}
\left(r_{ui}-\mu-b_i-p_u^{\top}q_i-b_u\right)^2
+\lambda\left(\lVert p_u\rVert^2+b_u^2\right).
\qquad (6)$$

This is a ridge regression with the design matrix \(Q_u\), whose rows are the
item factors for the items user \(u\) rated. Appending a column of ones to
\(Q_u\) lets the same solve produce the bias:

$$
\begin{bmatrix}p_u\\ b_u\end{bmatrix}
=\left(\tilde Q_u^{\top}\tilde Q_u+\lambda I\right)^{-1}
\tilde Q_u^{\top}\left(r_u-\mu-b_{I_u}\right),
\qquad (7)$$

where \(\tilde Q_u=[Q_u,\mathbf{1}]\). The item solve is the mirror image with
the user factors and user biases. Each sweep decreases the objective because
each block solve is exact; the training RMSE can still fluctuate slightly,
because the objective also includes the penalty and the two are not the same
quantity.

The normal equations are \((k+1)\times(k+1)\), so the cost per user is
\(O(\lvert I_u\rvert k^2+k^3)\). With a positive \(\lambda\) the matrix is
positive definite even when a user has fewer than \(k+1\) ratings; without it,
the system can be singular. That is why this implementation requires a
positive regularisation and adds the ridge to every solve.

### Truncated SVD

The SVD baseline replaces each missing entry with the user's mean rating,
producing a dense matrix \(\tilde R\). The truncated SVD keeps the largest
\(k\) singular values:

$$
\tilde R\approx U_k\Sigma_k V_k^{\top},\qquad
\hat R=U_k\Sigma_k V_k^{\top}.
\qquad (8)$$

The reconstruction is the prediction. This is not the same as solving (2):
the SVD minimises the Frobenius error on the filled matrix, including the
invented entries, and it has no bias terms. It is a linear-algebra baseline
that is useful precisely because it is fast and because its failure shows why
the missing-data objective matters.

### Soft-impute

Soft-impute replaces the rank constraint by a nuclear-norm penalty:

$$
\min_X\ \frac{1}{2}
\left\lVert P_{\Omega}\left(R-\mu-X\right)\right\rVert_F^2
+\lambda\lVert X\rVert_*,
\qquad (9)$$

where \(P_{\Omega}\) keeps the observed entries and zeroes the rest, and
\(\lVert X\rVert_*=\sum_j\sigma_j(X)\) is the nuclear norm. The penalty is the
convex envelope of the rank, so the problem is convex even though the factor
model is not.

The proximal step for the nuclear norm is an SVD followed by soft thresholding:

$$
X\leftarrow U\,\mathrm{diag}\left(
\max(\sigma_j-\lambda,0)\right)V^{\top}.
\qquad (10)$$

The algorithm alternates two steps: fill the missing entries with the current
estimate, then apply (10) to the completed matrix and keep the observed
entries at their true values. Each iteration is one SVD, so the cost is
dominated by the decomposition. A threshold larger than the largest singular
value sends every factor to zero; a threshold of zero reduces to exact
completion and overfits. The demo uses 0.5, which keeps rank three of a
rank-two generator plus noise.

### Evaluation

The root-mean-square error on a set of rated entries is

$$
\mathrm{RMSE}=\sqrt{\frac{1}{\lvert\Omega\rvert}
\sum_{(u,i)\in\Omega}\left(r_{ui}-\hat r_{ui}\right)^2}.
\qquad (11)$$

It is the standard offline metric for rating prediction and the one the demo
reports. It is not a ranking metric: a model can have a good RMSE and a poor
top-k list, because RMSE cares about the absolute value and ranking cares
about the order. The recommender section of the file therefore has its own
`recommend` method that sorts the predictions and excludes the training items.

## Code walkthrough

The file has one class, `MatrixFactorization`. `fit` validates the matrix and
dispatches to one of four training routines; `_matrix` turns the learned
parameters into a dense prediction matrix; `predict`, `recommend` and `rmse`
read from it. The five variants share the storage, so switching the variant
changes only the fitting code and the prediction formula.

### Initialisation

Every iterative variant starts from the same small random factors.

```python
        rng = np.random.default_rng(self.seed)
        scale = 0.1
        self.user_factors_ = rng.normal(
            0.0, scale, (self.n_users_, self.factors))
        self.item_factors_ = rng.normal(
            0.0, scale, (self.n_items_, self.factors))
        self.user_bias_ = np.zeros(self.n_users_)
        self.item_bias_ = np.zeros(self.n_items_)
```

The scale is deliberately small. Large initial factors make the first
predictions far from the ratings, the first gradients huge, and SGD unstable;
small factors start near the global mean and let the biases learn first. The
biases start at zero because the global mean already captures the average
rating. The same generator is returned so the SGD loop can use it for the visit
order without creating a second, differently seeded stream.

### The SGD step

The factor update is the heart of `sgd` and `biased_mf`.

```python
                user_vector = self.user_factors_[user].copy()
                item_vector = self.item_factors_[item].copy()
                self.user_factors_[user] += rate * (
                    error * item_vector - penalty * user_vector)
                self.item_factors_[item] += rate * (
                    error * user_vector - penalty * item_vector)
```

Both vectors are copied before either is written. Without the copies, the user
update would change the vector that the item update reads, and the two halves
of the gradient would use different points. The penalty multiplies the old
vector, not the new one, which is the L2 gradient of (4). The update is
in-place on the row of the factor matrix, so no temporary matrix is allocated
per rating.

The biased variant adds the bias steps before the factors.

```python
                if biased:
                    self.user_bias_[user] += rate * (
                        error - penalty * self.user_bias_[user])
                    self.item_bias_[item] += rate * (
                        error - penalty * self.item_bias_[item])
```

The bias update has no feature to multiply: its gradient is just the error
minus the penalty. That is why the bias can move much faster than a factor and
why a smaller penalty on the biases is often appropriate. In this file the
penalty is shared, which is simple and works on the demo's scale.

### The ALS solve

The ALS user step builds an augmented design matrix once per sweep.

```python
            item_augmented = np.concatenate(
                [self.item_factors_, np.ones((self.n_items_, 1))], axis=1)
```

The extra column of ones is the bias feature. It lets one ridge solve return
both the factors and the bias, which avoids a separate bias update and keeps
the objective monotone. The same augmentation is built for the item side with
the user factors.

The solve itself is a direct linear system.

```python
                design = item_augmented[columns]
                target = (R[user, columns] - self.global_mean_
                          - self.item_bias_[columns])
                solution = np.linalg.solve(
                    design.T @ design + ridge, design.T @ target)
                self.user_factors_[user] = solution[:self.factors]
                self.user_bias_[user] = solution[self.factors]
```

`columns` are the items the user rated, so `design` contains only observed
pairs. The target subtracts the global mean and the current item biases, which
are the terms that are not being solved for. `design.T @ design + ridge` is a
\((k+1)\times(k+1)\) positive-definite matrix; `np.linalg.solve` is the right
primitive because the system is small and dense. The last entry of the
solution is the bias, which is why the slice ends at `self.factors`.

### The SVD baseline

The SVD fill is the assumption that makes the variant weak.

```python
        filled = R.copy()
        counts = observed.sum(axis=1)
        means = np.divide(
            R.sum(axis=1), counts, out=np.full(self.n_users_,
                                               self.global_mean_),
            where=counts > 0)
        for user in range(self.n_users_):
            missing = ~observed[user]
            filled[user, missing] = means[user]
```

The user mean is computed only from observed entries, and a user with no
ratings falls back to the global mean. The loop writes the mean into every
missing cell, so the subsequent SVD sees a complete matrix. That is a choice,
not a property of the data; a different fill gives a different baseline.

The truncation is one line of linear algebra.

```python
        left, singular, right = np.linalg.svd(filled, full_matrices=False)
        rank = min(self.factors, len(singular))
        self.reconstruction_ = (
            (left[:, :rank] * singular[:rank]) @ right[:rank])
```

`full_matrices=False` returns the thin SVD, whose factors are already the
smaller dimension. The rank is capped by the number of singular values, so a
request for more factors than the matrix has does not fail. Multiplying the
left singular vectors by the singular values and then by the right vectors is
the reconstruction of (8); it avoids materialising a diagonal matrix.

### Soft-impute

The soft-impute loop re-estimates the missing entries every iteration.

```python
        for _ in range(self.epochs):
            filled = np.where(observed, centred, estimate)
            left, singular, right = np.linalg.svd(
                filled, full_matrices=False)
            kept = np.maximum(singular - self.regularization, 0.0)
            rank = min(self.factors, len(kept))
            estimate = (left[:, :rank] * kept[:rank]) @ right[:rank]
            self.reconstruction_ = estimate
            self._record_loss(R, observed)
```

`np.where(observed, centred, estimate)` is the fill step: observed entries keep
their true centred rating, missing entries take the current estimate. The
singular values are reduced by the threshold and clipped at zero, which is
(10). `rank` applies the additional factor cap; without it the threshold alone
decides the rank. The loss is recorded after the estimate is stored, so
`_record_loss` can use the same `_matrix` path as every other variant.

### Predictions and ranking

`_matrix` is the single place where the variants diverge at prediction time.

```python
        if self.variant == "sgd":
            return self.user_factors_ @ self.item_factors_.T
        if self.variant in ("biased_mf", "als"):
            return (self.global_mean_ + self.user_bias_[:, None]
                    + self.item_bias_[None, :]
                    + self.user_factors_ @ self.item_factors_.T)
        if self.variant == "svd":
            return self.reconstruction_.copy()
        return self.global_mean_ + self.reconstruction_
```

The biased branch broadcasts the user bias down the rows and the item bias
across the columns, then adds the factor product. The SVD branch returns the
reconstruction as-is because the fill already included the user means; the
soft-impute branch adds the global mean back because it was subtracted before
the completion. Getting that offset wrong is a silent bias in every prediction,
which is why the two spectral branches are kept separate.

Ranking excludes the training items before sorting.

```python
        scores = self._matrix()[user].copy()
        if exclude_seen:
            scores[self.observed_[user]] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]
```

`-np.inf` is used instead of zero so a seen item cannot reappear when all
predictions are negative. `np.isfinite` then filters both the seen items and
any non-finite prediction, and `np.lexsort` sorts by score descending with the
item id as the tie-break. The final gather maps positions back to item ids.

### What the demo checks

The variant assertions are relative, because the absolute RMSE depends on the
random generator.

```python
    assert scores["biased_mf"] < scores["sgd"]
    assert scores["als"] < baseline
    assert scores["regularized"] < scores["svd"]
```

The first compares the model with and without biases on the same split, so it
tests the modelling claim rather than a lucky seed. The second checks that ALS
beats the global mean, which it should by a wide margin on a rank-two
generator. The third compares the two spectral methods: soft-impute respects
the missing-data objective and should beat the user-mean fill. The bias
correlation is checked separately against the generating biases, which is a
stronger claim than a lower RMSE.

## Complexity

Let \(U\) be users, \(I\) items, \(k\) factors, \(n=|\Omega|\) observed
ratings and \(E\) epochs. SGD costs \(O(Enk)\) time and \(O((U+I)k)\) memory
for the factors, plus \(O(n)\) for the coordinate lists. The per-rating work is
two dot products and two vector updates, which is why SGD scales to matrices
with billions of entries.

ALS costs \(O(E(U+I)k^3+nk^2)\) time: each user and item solves a
\((k+1)\times(k+1)\) system, and building the normal equations costs
\(O(nk^2)\) across a sweep. The cubic term is small because \(k\) is usually
between 8 and 128. The memory is the same factor storage plus the dense
observed mask, \(O(UI)\) bits if stored densely, or \(O(n)\) if stored as
coordinates.

The full SVD costs \(O(UI\min(U,I))\) time and \(O(UI)\) memory. A truncated
solver can do better, but `np.linalg.svd` computes the full decomposition, so
the baseline is practical only for small or medium matrices. Soft-impute runs
one SVD per iteration, so its cost is \(O(EUI\min(U,I))\), which is the reason
it is used on moderate matrices or with a randomised truncated SVD.

The demo's counts are 8 users, 10 items, 44 training ratings, 12 test ratings,
four factors, 400 SGD epochs, 25 ALS sweeps, 100 soft-impute iterations, five
variants and 24 malformed calls. The global-mean baseline is 0.516 and the best
test RMSE is 0.229. Wall-clock time is machine-dependent and is not part of the
contract.

## Failure modes

1. **Missing entries are not zeros.** Treating an unobserved rating as zero
   teaches the model that the user hates every item they have not rated. The
   SVD baseline avoids the worst of this by filling with the user mean, but it
   still invents values. Diagnose by checking whether the predicted mean on
   missing entries is far below the observed mean; use a mask or soft-impute.

2. **The model overfits a small matrix.** With 44 ratings and four factors, a
   model can memorise the training set and fail on the 12 held-out cells.
   Watch the gap between training and test RMSE, and increase the L2 penalty
   or reduce the rank. The demo's ALS reaches 0.229 on test, close to the noise
   floor of the generator, which is the regime to aim for.

3. **The biases and factors are not identifiable.** Adding a constant to every
   user bias and subtracting it from every item bias leaves the predictions
   unchanged, and scaling a user factor by \(c\) while scaling the matching
   item factor by \(1/c\) does the same. The L2 penalty picks one solution, but
   the individual parameters are not meaningful. Do not interpret the sign or
   magnitude of a single factor without a constraint.

4. **SGD diverges or oscillates.** A learning rate that is too large makes the
   factors jump past the minimum; a rate that is too small makes the run slow
   and dependent on the epoch count. Diagnose by plotting the loss: a spike or
   a flat line is the signature. Use a rate around \(1/\sqrt{n}\), decay it, or
   switch to ALS when the matrix fits in memory.

5. **The SVD baseline is weak for a reason.** Filling missing entries with the
   user mean optimises the wrong objective, and the reconstruction spends
   capacity on invented values. The demo's 0.482 is close to the 0.516
   baseline, while soft-impute reaches 0.321. If the SVD is the best model in a
   comparison, the comparison is probably missing a stronger baseline.

6. **A cold user or item has no factors.** A new user has no ratings, so the
   model can only predict the global mean; a new item has no factors, so it is
   invisible to `recommend`. Fall back to popularity or content features, and
   do not fit a factor for an entity with no observations.

7. **Predictions leave the rating range.** The factor model is unbounded, so a
   confident pair can score below one or above five. Clipping to the observed
   range often improves RMSE and always improves the user experience. The demo
   does not clip, so the raw model is visible; production code usually should.

8. **The split leaks the future.** A random split puts ratings from the same
   session in both train and test, and the model effectively sees the future.
   Use a temporal split: train on ratings before a cutoff and test on later
   ones. The demo's split is random because the generator has no time, but the
   lesson carries over.

9. **ALS is slow when the catalogue is large.** The per-user normal equations
   are cheap, but the sweep over millions of users and items is not, and the
   dense factor matrices do not fit in one machine's memory. Shard by user or
   item, use a sparse solver, or switch to SGD with a distributed parameter
   server.

10. **The nuclear-norm threshold is a rank knob in disguise.** A threshold
    larger than the top singular value collapses the estimate to zero; a
    threshold near zero keeps every singular value and overfits. Plot the kept
    singular values against the threshold, and tune it on a validation split
    rather than the test set.

## Applications

- **Rating prediction.** The original use: predict stars for films, books,
  music or products. The biased model is still a strong baseline and the
  standard first model for a new explicit-feedback dataset.
- **Implicit feedback.** With confidence weights, the same factor model
  becomes implicit ALS; a click or purchase is a positive signal, and the
  missing entries are down-weighted rather than treated as zeros.
- **Recommendation candidate generation.** The user and item factors are
  embeddings; approximate nearest-neighbour search over item factors turns the
  model into a retrieval system for a two-stage ranker.
- **Cold-start fallback.** The bias terms are defined for a new item as soon as
  it has a few ratings, and the global mean is defined for a new user. The
  factor part can wait until there is enough data.
- **Dimensionality reduction and visualisation.** The item factors are a
  low-dimensional embedding of the catalogue; plotting the first two
  components often reveals genre or taste clusters.
- **Hybrid models.** Content features can be added as extra columns to the
  user or item design matrix, and the same least-squares machinery fits the
  combined model.
- **Where it is a trap.** A catalogue with millions of items and no negative
  sampling, a matrix with more parameters than observations, or a task where
  the ranking order matters more than the rating value. RMSE is not NDCG, and
  a low RMSE does not guarantee a good top-k list.

## References

- Koren, Bell and Volinsky (2009), *Matrix Factorization Techniques for
  Recommender Systems*. The standard reference for biased MF, SGD, ALS and the
  Netflix prize lessons.
- Funk (2006), *Netflix Update: Try This at Home*. The blog post that popularised
  incremental factorisation with SGD.
- Bell and Koren (2007), *Lessons from the Netflix Prize Challenge*. The
  practical account of biases, regularisation and blending that made the
  factor model work.
- Mazumder, Hastie and Tibshirani (2010), *Spectral Regularization Algorithms
  for Learning Large Incomplete Matrices*. Soft-impute, the nuclear-norm
  objective and the singular-value threshold.
- Hu, Koren and Volinsky (2008), *Collaborative Filtering for Implicit
  Feedback Datasets*. The confidence-weighted ALS variant for clicks and
  purchases.
- Mnih and Salakhutdinov (2008), *Probabilistic Matrix Factorization*. The
  probabilistic view that connects the factor model to Gaussian likelihood and
  MAP estimation.
