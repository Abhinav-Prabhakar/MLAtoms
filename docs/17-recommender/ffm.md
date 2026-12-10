# Field-aware FM — one factor per field pair

A factorisation machine gives every feature value one latent vector and uses it
for every interaction that feature takes part in. That is economical, but it
forces "user is male" to mean the same thing when paired with a product
category, a city and a device. Field-aware factorisation machines remove that
constraint: a feature stores one vector per other field, and the interaction
with a feature from field $g$ uses the vector indexed by $g$. The same category
can therefore carry different semantics in different kinds of pairs.

This atom implements one field-aware model with two training procedures.
`ffm` uses full-batch gradient descent, which is easy to audit and check
against a finite difference; `ffm_sgd` uses per-example AdaGrad, the recipe
that made FFM competitive in click-through-rate competitions. The demo builds
2000 rows with 6 categorical fields of 5 categories each, generates labels from
a rank-3 latent field-aware model, and splits 1500 rows for training and 500
for testing. The prior reaches log loss 0.6938. `ffm` reaches 0.5608 with
accuracy 0.722, `ffm_sgd` reaches 0.5734 with accuracy 0.702, and both use 571
parameters. Same-seed fits are identical, a different seed changes the factors,
and 12 malformed calls are refused.

## Intuition

Sparse tabular data is a list of categorical fields: user id, item id, city,
device, hour, and so on. Encoding each field as a one-hot vector makes the
linear model useless for interactions, because a product of two one-hots is
nonzero only for the exact pair that appeared in training. Factorisation
machines fix this by giving every category a small dense vector and scoring a
pair with a dot product. An unseen pair still gets a score, because the two
vectors were learned from other pairs.

The limitation is that the vector is shared across all partners. Consider a
music recommender with a `genre` field. The genre `jazz` should interact
differently with a `user` field than with a `time-of-day` field: one is a taste
match, the other a context effect. A plain FM can only learn one `jazz` vector,
so the two effects are forced through the same coordinates and interfere.

FFM gives each category a vector for each other field. The category `jazz` in
field `genre` stores one vector for pairing with `user` and another for pairing
with `time`, and the interaction with a user category uses the first while the
interaction with a time category uses the second. The tables are not shared:
`v[genre, jazz, user]` and `v[genre, jazz, time]` are independent.

The price is memory. A category stores one vector per field, so the model has
$m$ times as many factor parameters as an FM. In the click-through setting, $m$
is usually between 10 and 40 and
the categories are hashed into a few million buckets, so the multiplier is
acceptable. In a small recommender with thousands of users, it can be too much,
and plain FM or a low-rank hybrid is the safer choice.

Field-aware factors also encode feature type. If the fields are `user`,
`item` and `context`, the factor used for a user-item pair is the one indexed
by "item" on the user side and by "user" on the item side. The model learns a
different interaction for each field pair without an explicit feature
crossing.

## Variants

| Variant | Training | Step | Settings |
|:--|:--|:--|:--|
| `ffm` | full batch | one averaged gradient per epoch | `n_epochs`, `learning_rate` |
| `ffm_sgd` | per example | AdaGrad, shuffled epochs | `n_epochs`, `learning_rate` |

Both variants fit the same model and have the same parameter count. `ffm`
computes the gradient over all rows before touching a parameter, so its update
is the true gradient of the batch objective and its loss curve is smooth. It is
the variant to use when checking a derivation or debugging a data pipeline,
because a finite-difference check applies directly.

`ffm_sgd` visits one row at a time, maintains a squared-gradient accumulator
for every coordinate, and divides the step by the square root of that
accumulator. The effective learning rate is large for rare categories, whose
gradients are sparse, and small for common ones, whose gradients accumulate
quickly. That is the standard optimiser for sparse CTR data and the one used by
the Criteo winning solution.

The demo uses 800 full-batch steps at learning rate 1.0 with L2 1e-3 for `ffm`,
and 10 shuffled passes at learning rate 0.1 with L2 1e-6 for `ffm_sgd`. The
different regularisation reflects the number of effective updates: 800 batch
steps at a large learning rate can overfit, while 10 AdaGrad passes with
per-coordinate decay cannot travel as far. The class exposes both settings so
the comparison is explicit.

## Derivation

### Fields and notation

There are $m$ fields. Field $f$ has $C_f$ categories, and a row is a vector
$x=(x_1,\dots,x_m)$ with $x_f\in\{0,\dots,C_f-1\}$. The model has a global bias
$b$, a linear weight $w_{f,c}$ for each category, and a factor
$v_{f,c,g}\in\mathbb{R}^d$ for each category $c$ of field $f$ and each other
field $g$.

### Prediction

The score of a row is

$$
\hat y(x)=b+\sum_{f=1}^{m}w_{f,x_f}
+\sum_{f<g}\left\langle v_{f,x_f,g},\,v_{g,x_g,f}\right\rangle.
\qquad (1)$$

Each pair appears once, and each side uses the vector indexed by the other
side's field. There is no interaction of a field with itself. The parameter
$v_{f,c,g}$ is used only for pairs between field $f$ and field $g$, which is
the whole difference from an FM: an FM would use one $v_{f,c}$ for every $g$.

### Loss

Labels are binary, so the model is trained with log loss,

$$
L=-\frac{1}{n}\sum_{i=1}^{n}\left[
y_i\log\sigma(\hat y_i)+(1-y_i)\log\left(1-\sigma(\hat y_i)\right)
\right]+\frac{\lambda}{2}\left(\lVert w\rVert^2+\lVert V\rVert^2\right).
\qquad (2)$$

The sigmoid maps the score to a probability. The L2 term keeps the factors
small; without it, a field-aware model with enough capacity can drive the
training loss to zero by memorising individual rows.

### Score gradient

Let $p_i=\sigma(\hat y_i)$ and $e_i=p_i-y_i$. The derivative of the log loss
with respect to the score is $e_i$ for a single example and $e_i/n$ for the
batch mean. The derivatives of the score itself are

$$
\frac{\partial\hat y}{\partial b}=1,\qquad
\frac{\partial\hat y}{\partial w_{f,x_f}}=1,\qquad
\frac{\partial\hat y}{\partial v_{f,x_f,g}}=v_{g,x_g,f},
\qquad (3)$$

and the symmetric term for the other side of the pair. A pair therefore sends
the partner's vector as the gradient to each side, scaled by the error. This is
the same rule as an FM, except that the partner vector is selected from the
field-specific slice.

### Full-batch update

With step size $\eta$, one epoch of `ffm` computes

$$
b\leftarrow b-\eta\sum_i e_i,\qquad
w_{f,c}\leftarrow w_{f,c}-\eta\left(\sum_{i:x_{i,f}=c}e_i+\lambda w_{f,c}\right),
\qquad (4)$$

and, for every pair $f<g$ and every category $c$,

$$
v_{f,c,g}\leftarrow v_{f,c,g}-\eta\left(
\sum_{i:x_{i,f}=c}e_i\,v_{g,x_{i,g},f}+\lambda v_{f,c,g}\right).
\qquad (5)$$

The sum over $i$ is the reason for `np.add.at` in the code: many rows share a
category, and the gradients must accumulate rather than overwrite. The updates
for both sides of a pair use the factors from before the step, so the epoch is
a genuine gradient step on the batch objective.

### AdaGrad update

For `ffm_sgd`, let $g_\theta$ be the gradient of the per-example loss with
respect to a coordinate $\theta$, including the L2 term. AdaGrad keeps

$$
h_\theta\leftarrow h_\theta+g_\theta^2,\qquad
\theta\leftarrow\theta-\eta\frac{g_\theta}{\sqrt{h_\theta+\epsilon}}.
\qquad (6)$$

The accumulator is per coordinate, so a category that appears in every row
gets a rapidly growing $h$ and a small effective step, while a rare category
keeps a large one. This is what makes AdaGrad stable on sparse one-hot data
without a hand-tuned per-field learning rate.

### Parameter count

The linear part has $\sum_f C_f$ weights, the factors have
$d\,m\sum_f C_f$ entries, and there is one global bias. For the demo,
$1+30+3\cdot6\cdot30=571$, which matches the printed count. An FM with the same
$d$ would have $1+30+3\cdot30=121$ parameters, about a fifth as many.

### Relation to FM and SVD++

FM is the special case $v_{f,c,g}=v_{f,c}$ for all $g$. FFM relaxes the tie and
pays with $m$ times the factor memory. The same idea appears in SVD++: an item
has one factor $q_i$ for rating prediction and another $y_i$ for describing a
user's history. FFM generalises that "different role per context" trick to every
field pair, rather than hard-coding two roles for items.

## Code walkthrough

The file is laid out as a stable sigmoid, the model with two training routines,
and the demo. The model stores one factor array per field, each of shape
`(C_f, m, d)`, and a linear weight per category.

### Stable sigmoid

The sigmoid is written in two branches so that large negative scores do not
overflow the exponential.

```python
def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out
```

For a positive score, $e^{-z}$ is at most one and the first branch is safe. For
a negative score, $e^{z}$ is at most one and the second branch avoids the
overflow of $e^{-z}$. The two expressions are algebraically the same sigmoid;
only the numerical range differs.

### One score

The scalar path makes the FFM expression explicit.

```python
    def _score_one(self, x: np.ndarray) -> float:
        m = len(x)
        score = self.b_
        for f in range(m):
            score += self.w_[f][x[f]]
            for h in range(f + 1, m):
                score += float(self.V_[f][x[f], h] @ self.V_[h][x[h], f])
        return score
```

`self.V_[f]` has shape `(C_f, m, d)`, so `self.V_[f][x[f], h]` is the vector
for the observed category of field $f$, indexed by field $h$. Its partner is
`self.V_[h][x[h], f]`, indexed by field $f$. The double loop visits every
unordered pair once, which is $m(m-1)/2$ terms.

The vectorised path computes the same sum for a whole matrix, using fancy
indexing to gather the factors:

```python
        out = np.full(n, self.b_)
        for f in range(m):
            out += self.w_[f][X[:, f]]
            for h in range(f + 1, m):
                out += np.sum(
                    self.V_[f][X[:, f], h] * self.V_[h][X[:, h], f], axis=1
                )
```

`X[:, f]` selects the whole column, so `self.V_[f][X[:, f], h]` is an
`(n, d)` matrix of the field-$f$ vectors for every row. Multiplying the two
gathers and summing over `axis=1` produces one number per row. This is the
form used for prediction and for the batch gradient.

### Full-batch gradient

The batch routine accumulates every coordinate before applying one step.

```python
            p = self.predict_proba(X)
            g = (p - y) / n
            grad_w = [np.zeros_like(w) for w in self.w_]
            grad_V = [np.zeros_like(v) for v in self.V_]
            for f in range(m):
                np.add.at(grad_w[f], X[:, f], g)
                for h in range(f + 1, m):
                    a = self.V_[f][X[:, f], h]
                    b = self.V_[h][X[:, h], f]
                    np.add.at(grad_V[f], (X[:, f], h), g[:, None] * b)
                    np.add.at(grad_V[h], (X[:, h], f), g[:, None] * a)
            self.b_ -= lr * float(np.sum(g))
            for f in range(m):
                self.w_[f] -= lr * (grad_w[f] + reg * self.w_[f])
                penalised = reg * self.V_[f]
                grad_V[f] += penalised
                self.V_[f] -= lr * grad_V[f]
```

`g` is already divided by `n`, so the learning rate does not need to shrink as
the dataset grows. `np.add.at` handles repeated categories: a plain `+=` with
fancy indexing would leave only the last row's contribution. The two gathers
`a` and `b` are read before either is updated, and all gradients are
accumulated before the update loop, so the step uses the parameters at the
start of the epoch. The L2 term is added to the accumulated gradient rather
than folded into the accumulator, which keeps the two variants easy to compare.

### AdaGrad

The per-example path differs in three places: the loop over rows, the scalar
score, and the accumulator.

```python
            for i in rng.permutation(n):
                x = X[i]
                z = self._score_one(x)
                p = float(_sigmoid(np.array([z]))[0])
                g = p - y[i]
                self.b_ -= lr * g
                for f in range(m):
                    xf = x[f]
                    w_grad = g + reg * self.w_[f][xf]
                    acc_w[f][xf] += w_grad * w_grad
                    self.w_[f][xf] -= lr * w_grad / np.sqrt(acc_w[f][xf])
                    for h in range(f + 1, m):
                        xh = x[h]
                        a = self.V_[f][xf, h].copy()
                        b = self.V_[h][xh, f].copy()
                        gf = g * b + reg * a
                        gh = g * a + reg * b
                        acc_V[f][xf, h] += gf * gf
                        acc_V[h][xh, f] += gh * gh
                        self.V_[f][xf, h] -= (
                            lr * gf / np.sqrt(acc_V[f][xf, h])
                        )
                        self.V_[h][xh, f] -= (
                            lr * gh / np.sqrt(acc_V[h][xh, f])
                        )
```

The accumulators are initialised to `1e-8`, not zero, so the first update does
not divide by zero. `a` and `b` are copied because the two updates would
otherwise overwrite the vectors the second gradient needs. The penalty is
inside `gf` and `gh`, so it is also accumulated, which is the standard AdaGrad
treatment of weight decay. Only the off-diagonal slices `[xf, h]` and
`[xh, f]` are touched; the diagonal is never used by a prediction.

The shuffle uses a separate generator seeded with `seed + 1`. That keeps the
initialisation and the ordering independent, so changing the seed changes both
without coupling the two streams.

### Prediction and validation

`predict_proba` checks the column count, the integer categories and every
field's range before calling `_scores`. An out-of-range category is rejected
rather than silently wrapped, which matters because a typo in a categorical
encoder is otherwise invisible. `predict` thresholds at 0.5, and `_log_loss`
clips probabilities away from 0 and 1 before taking logs.

The fitted sentinel is `self.V_ is None`. `fit` is the only method that
allocates `V_`, so a call to `predict_proba` before training raises rather than
returning a bias-only score.

### Demo

`_make_data` generates a ground-truth field-aware model: random factors of
shape `(6, 5, 6, 3)`, random linear weights, and a score assembled with the
same pair structure as (1). Labels are drawn from a Bernoulli with the sigmoid
of that score, so they contain genuine noise and the Bayes log loss is not
zero. The split is a random 75/25.

The demo asserts that both variants beat the prior log loss by more than 0.1,
that the two prediction vectors are close on average, and that the parameter
count equals the closed form. It refits `ffm` with the same seed and checks
bitwise identical probabilities, then refits with a different seed and checks
that they differ. The malformed-call list covers bad variants, factor counts,
epoch counts, learning rates, regularisation, column counts, field sizes,
category ranges and labels, plus prediction before fit and prediction with the
wrong number of columns.

## Complexity

Let $n$ be the number of rows, $m$ the number of fields, $d$ the factor
dimension, and $C=\sum_f C_f$ the total number of categories.

| Quantity | Cost |
|:--|:--|
| Score one row | $O(m^2d)$ |
| Score all rows | $O(nm^2d)$ |
| One `ffm` epoch | $O(nm^2d)$ time, $O(nm+Cmd)$ memory |
| One `ffm_sgd` epoch | $O(nm^2d)$ time, $O(Cmd)$ extra accumulators |
| Parameters | $1+C+dmC$ |

The pair loop dominates. For each of the $m(m-1)/2$ pairs, both the forward
dot product and the two backward updates cost $O(d)$. The FFM and the FM have
the same asymptotic time per row; the field-aware version pays in memory and in
the amount of data needed to estimate its factors, not in the pair count.

In the demo, 1500 rows, 15 pairs and $d=3$ give about 67,500 multiply-adds per
full pass. The 800 batch steps are therefore about 54 million multiply-adds,
spread over vectorised numpy operations, and the whole fit takes a few seconds.
The AdaGrad variant does the same arithmetic per row but in Python loops; it
reaches a similar loss in 10 passes, which also keeps the demo's runtime
reasonable.

## Failure modes

1. **Too many parameters for the data.** FFM has $m$ times the factor
   parameters of an FM. On a small dataset it memorises the training rows and
   the test loss rises while the training loss falls. The demo needs 1500 rows
   for 571 parameters; with 675 rows the same model overfits badly. Cut $d$,
   raise $\lambda$, or fall back to FM when the data is thin.

2. **High-cardinality fields.** A user id with millions of categories gets
   millions of field-aware vectors, most of which are seen once. Hashing the
   categories into a fixed number of buckets, or excluding the field from the
   factor part, is usually necessary. The validation in this file rejects
   unseen categories, so an OOV bucket is a modelling decision the caller must
   make.

3. **Learning rate versus regularisation scale.** The full-batch gradient is
   averaged over $n$, so its magnitude shrinks as the data grows; the
   per-example gradient does not. A learning rate and $\lambda$ tuned for one
   variant will not transfer to the other. Treat them as separate models when
   tuning.

4. **AdaGrad never forgets.** The squared-gradient accumulator only grows, so
   the effective step decays monotonically. On a long stream, the model can
   become too stiff to adapt to a new segment. Variants such as RMSProp or
   Adam add decay to the accumulator; they are outside this atom but are the
   natural next step.

5. **Pairwise only.** FFM captures interactions of order two. A triple such as
   user × item × context is represented only through the sum of its pairs. If
   the third-order effect is real, a deep model or an explicit crossing is
   needed. The next atoms in the chapter take that step.

6. **Miscalibrated probabilities.** Log loss rewards calibration, but a model
   trained on a biased sample (for example, only the impressions that won an
   auction) will produce probabilities on the wrong scale. If the scores feed
   a bid or a budget, calibrate on a held-out sample before deployment.

A subtler issue is field definition. If two fields are functionally dependent,
their field-aware slices receive the same signal and the model wastes
parameters. If a field is an exact row id, FFM will memorise the label. The
field layout is part of the model, not a preprocessing detail.

## Applications

Field-aware factorisation machines are a click-through-rate workhorse. The
Criteo competition had an FFM-based winner, FFM variants placed well in Avazu,
and the model remains a strong baseline for any dataset that is mostly
categorical: ad impressions, search results, app installs, and recommender
re-ranking with user, item and context fields.

The natural feature layout is one field per semantic group. A user field might
hold a hashed user id, an item field a hashed item id, and separate fields the
device, the hour, the country and the publisher. The field-aware factors then
learn a different interaction for each pair of groups, which is exactly the
structure a hand-built feature-crossing pipeline would try to encode.

FFM also serves as a feature transformation. Its factors can be concatenated
with the raw one-hots and fed to a gradient-boosted tree or a small MLP, a
pattern that appears in winning solutions even when the final model is not an
FFM. The next atoms, DeepFM and the neural collaborative models, replace the
pair sum with a learned network while keeping the factor tables as the input
layer.

## References

- Rendle (2010), *Factorization Machines*. The pairwise factorisation that FFM
  extends with field-specific vectors.
- Juan, Zhuang, Chin and Lin (2016), *Field-aware Factorization Machines for
  CTR Prediction*. The Criteo winning recipe, including AdaGrad training.
- Chin, Yuan, Yang, Zhuang, Juan and Lin (2018), *LIBFFM: A Library for
  Field-aware Factorization Machines*. Implementation details for large sparse
  data.
- McMahan et al. (2013), *Ad Click Prediction: a View from the Trenches*.
  AdaGrad and sparse CTR practice.
- He and Chua (2017), *Neural Factorization Machines for Sparse Predictive
  Analytics*. The neural successor to pairwise factorisation.
- Guo, Tang, Ye, Li and He (2017), *DeepFM: A Factorization-Machine based Neural
  Network for CTR Prediction*. The wide-and-deep model that follows this atom.
