# Two-tower retrieval — separate encoders, one shared space

A two-tower model maps a user and an item into the same embedding space with
two separate networks. The score is the cosine similarity between the two
vectors. Because the item tower never reads user features, every item
embedding can be computed offline and indexed; only the user tower runs at
request time. That split is what turns a ranking model into a retrieval system
that can search a catalogue of millions of items.

Training uses a softmax over one positive and a set of negatives. The atom
implements uniform negatives, in-batch negatives and hard negatives, plus a
random-hyperplane locality-sensitive hashing index for serving. The demo holds
out 15 users entirely and asks the model to rank one held-out item for each
from genre features alone. Random negatives reach recall@3 1.000 and MRR 0.800;
hard negatives reach 1.000 and 0.733; in-batch negatives, with one pair per user
per epoch, reach 0.267 and 0.213. Over the 60 stored users the index scans 22.5
of the 48 items and recovers 95.5% of the exact top ten. All 37 malformed calls
are refused, and the same seed reproduces the same scores.

## Intuition

A recommender that scores every user-item pair with a joint network cannot
precompute anything: the network needs both sides of the pair. A two-tower
model removes the interaction from the network and puts it in the dot product.
The user tower sees only user features, the item tower sees only item features,
and the interaction is the inner product of their outputs. The item side can
then be computed once, stored in an index, and reused for every user.

The price is that the two sides never see each other during encoding. A joint
model can learn that a particular user likes a particular item for a reason
that neither side can express alone. The two-tower model forces that
interaction through a single vector space, which is a strong constraint. In
exchange it gets sub-linear retrieval, offline item computation, and a clean
place to add side features.

The shared space is trained with a softmax over one positive and several
negatives. With random negatives the model learns to separate the positive
from arbitrary non-interacted items. With in-batch negatives the other
positives in the batch serve as negatives, which is cheap but biased towards
popular items. With hard negatives the model focuses on the items it currently
confuses with the positive. Each choice changes what the space looks like.

Cosine similarity, not a raw dot product, is the usual score because it removes
the embedding norm. The norm would otherwise grow during training and turn the
softmax into a contest of magnitudes. Dividing by the norm makes every item lie
on the unit sphere, so the only thing the model can learn is direction. The
temperature then controls how sharply the softmax concentrates on the nearest
neighbours.

Retrieval is approximate because exact nearest-neighbour search is linear in
the catalogue. Random hyperplane hashing assigns each item a short code per
table; a query visits the buckets with the same code and scores only those
items. More tables improve recall, more bits shrink the buckets. The candidate
set is a ceiling on the final ranking: an item that the index never returns can
never be recommended.

## Variants

| variant | negatives | serving |
|:--|:--|:--|
| `dual_encoder` | uniform non-interacted items | exact scan |
| `in_batch_negatives` | other positives in the batch | exact scan |
| `hard_negatives` | top-scoring non-interacted items | exact scan |
| `ann_serve` | in-batch, as above | 8-by-6 LSH index |

- **`dual_encoder`** — the baseline. Each positive is paired with `negatives`
  items drawn uniformly from the user's non-interacted set, and the softmax
  sees the positive plus those negatives. It is unbiased with respect to
  popularity and easy to reason about, but most random negatives are trivially
  far from the positive, so the gradient is weak once the easy mistakes are
  gone. In the demo it reaches MRR 0.800.

- **`in_batch_negatives`** — the positives of the other rows in the batch are
  used as negatives, so no separate sampling is needed. The score matrix is
  `B`-by-`B`, and the diagonal is the positive. This is the standard trick in
  contrastive learning and dense retrieval, where large batches provide
  thousands of negatives. The catch is popularity bias: an item that appears in
  many batches is a negative many times, so the model learns to push it down.
  The implementation also masks off-diagonal pairs that the user has already
  interacted with, which avoids training on false negatives. With only 48 pairs
  per epoch in the demo, it reaches MRR 0.213.

- **`hard_negatives`** — before each update the model scores every item for
  each positive and picks the highest-scoring non-interacted items. These are
  the examples the current model gets wrong, so the gradient is larger and the
  decision boundary sharpens. The cost is a full score pass per epoch, and the
  risk is false negatives: an unobserved item may be a true positive that the
  training set never labelled. In the demo hard negatives reach MRR 0.733,
  slightly below random negatives, because the generator leaves most same-genre
  items unlabelled and those are exactly the items the model finds hardest.

- **`ann_serve`** — trains exactly like `in_batch_negatives`, then builds a
  random-hyperplane LSH index over the item embeddings. The demo asserts that
  the loss curve and every user score are identical to the in-batch model, so
  the serving layer changes nothing about the model. The index is what changes:
  a query visits only the matching buckets instead of scoring every item.

All variants share `fit(R, user_features=None, item_features=None)`,
`scores(user)`, `scores_for_features(features)`, `candidates(user, k=10)`,
`retrieve(user, k=10)` and `recommend(user, k=10, exclude_seen=True)`. `R` is a
dense non-negative user-by-item matrix with zero marking no interaction; at
least two users, two items and two interactions are required. Side features are
concatenated after a one-hot identity block for each entity. `factors` is the
output embedding size, `hidden` the width of the tanh layer, `negatives` the
number of sampled negatives, `temperature` the softmax scale, `regularization`
the weight decay, `tables` and `bits` the index geometry, and `seed` the
initialisation, sampling and hash planes.

## Derivation

### The shared space

Let \(x_u\) be the user features, \(x_i\) the item features, and \(f_\theta\)
and \(g_\phi\) the two towers. The embeddings and the score are

$$
u=\frac{f_\theta(x_u)}{\lVert f_\theta(x_u)\rVert},\qquad
v=\frac{g_\phi(x_i)}{\lVert g_\phi(x_i)\rVert},\qquad
s_{ui}=\frac{u^{\top}v}{\tau}.
\qquad (1)$$

Both vectors have unit norm, so \(s_{ui}\in[-1/\tau,1/\tau]\). The temperature
\(\tau\) does not change the ranking of items for a fixed user, because it
scales every score by the same positive constant. It does change the softmax
and therefore the gradient: a small \(\tau\) makes the distribution sharp and
concentrates learning on the closest negatives.

### The sampled softmax

For a user \(u\) with positive item \(i\) and candidate set
\(C_u=\{i\}\cup N_u\), the model assigns

$$
p(j\mid u)=\frac{\exp(s_{uj})}
{\sum_{c\in C_u}\exp(s_{uc})}.
\qquad (2)$$

The negative log-likelihood of the positive, averaged over the \(N\) observed
pairs, is

$$
L=-\frac{1}{N}\sum_{n=1}^{N}\log p(i_n\mid u_n)
=\frac{1}{N}\sum_{n=1}^{N}\left(
\log\sum_{c\in C_n}e^{s_{nc}}-s_{n,i_n}\right).
\qquad (3)$$

The gradient with respect to a logit is the softmax probability minus the
indicator of the positive:

$$
\frac{\partial L}{\partial s_{nj}}
=\frac{1}{N}\left(p(j\mid u_n)-\mathbf{1}[j=i_n]\right).
\qquad (4)$$

The implementation differentiates the cosine score as well, so the factor
\(1/\tau\) appears again in the update. This is the same objective as a
categorical cross-entropy over the candidate set, written for one positive at a
time. The sum over \(C_u\) is what makes the normaliser expensive when the
candidate set is the whole catalogue; sampling replaces it with a small set.

### Backpropagation through cosine

The embedding is \(y=z/\lVert z\rVert\), where \(z=hW_2+b_2\) is the raw tower
output. The Jacobian is the projection onto the tangent plane:

$$
\frac{\partial y}{\partial z}
=\frac{I-yy^{\top}}{\lVert z\rVert},\qquad
dz=\frac{g-y\,(g^{\top}y)}{\lVert z\rVert},
\qquad (5)$$

where \(g=\partial L/\partial y\). The subtraction removes the component of the
gradient that would only change the norm, which is exactly the component that
normalisation discards. The rest of the tower is an ordinary tanh network:

$$
h=\tanh(xW_1+b_1),\qquad z=hW_2+b_2,
\qquad (6)$$

so \(dW_2=h^{\top}dz\), \(db_2=\sum dz\), and the gradient reaches \(W_1\)
through \(dz\,W_2^{\top}\) multiplied by \(1-h^2\). The implementation applies
weight decay to \(W_1\) and \(W_2\) but not to the biases.

### Hard negatives

For each positive \((u,i)\), hard mining selects the highest-scoring items that
the user has not interacted with:

$$
N_u=\mathrm{topk}_{j\notin I_u}\,s_{uj}.
\qquad (7)$$

The selection uses the model at the start of the epoch, so the negatives are
hard for the current parameters. This is a form of online negative mining, and
it is the reason the hard-negative loss starts much higher than the random
baseline in the demo: the initial model already scores some non-interacted
items above the positive. The danger is that an unobserved item is not
necessarily a negative. The demo's three genres and sparse labelling make this
concrete: the hardest same-genre items are often plausible positives that the
generator never sampled.

### In-batch negatives

A batch of \(B\) positive pairs \((u_a,i_a)\) produces a \(B\)-by-\(B\) score
matrix. The diagonal entries are positives and the off-diagonal entries are
negatives, except where user \(u_a\) has already interacted with item \(i_b\).
Let \(m_{ab}=1\) when \(b=a\) or the pair is unobserved, and zero otherwise.
The batch loss is

$$
L_B=-\frac{1}{B}\sum_{a=1}^{B}\left(
s_{aa}-\log\sum_{b:\,m_{ab}=1}e^{s_{ab}}\right).
\qquad (8)$$

This is a sampled softmax whose negative set is the rest of the batch. It costs
one \(B\)-by-\(B\) matrix multiply and needs no separate sampling, but the
effective number of negatives is at most \(B-1\), and popular items appear in
many batches. The mask is important: without it, a known positive in another
row would be pushed down as a negative.

### Locality-sensitive hashing

Each hash table has \(b\) random hyperplanes \(p_{t,1},\ldots,p_{t,b}\). The
code of an item embedding \(v\) in table \(t\) is

$$
c_t(v)=\sum_{r=1}^{b}2^{r-1}\,\mathbf{1}[p_{t,r}^{\top}v>0],
\qquad
C(u)=\bigcup_{t=1}^{T}B_t(c_t(u)),
\qquad (9)$$

where \(B_t\) is the bucket map for table \(t\). Two vectors with a small angle
are more likely to fall on the same side of every plane, so they collide with
higher probability. A query visits one bucket per table and unions the
candidates. The candidate set is then scored exactly and sorted. More tables
raise recall; more bits per table reduce the bucket size and the number of
candidates.

### Ranking metrics

The demo reports recall at three and mean reciprocal rank over the held-out
users:

$$
\mathrm{Recall@}k=\frac{1}{\lvert U\rvert}\sum_{u\in U}
\mathbf{1}[\mathrm{rank}_u(i_u)\le k],
\qquad
\mathrm{MRR}=\frac{1}{\lvert U\rvert}\sum_{u\in U}
\frac{1}{\mathrm{rank}_u(i_u)}.
\qquad (10)$$

Recall@3 ignores the order inside the top three, while MRR rewards putting the
target first. Both are computed after masking the items the user has already
interacted with, so the rank is over unseen items only.

## Code walkthrough

The file has one class, `TwoTower`, with two small MLPs, a negative sampler, a
softmax step and an optional index. `fit` validates the matrix, builds the
one-hot-plus-side-feature blocks and dispatches on the variant. The four
training and serving paths share the tower forward and backward code.

### The tower

Both towers use the same forward function with different parameters.

```python
    def _forward(self, features: np.ndarray, W1, b1, W2, b2):
        hidden = np.tanh(features @ W1 + b1)
        raw = hidden @ W2 + b2
        norm = np.linalg.norm(raw, axis=1, keepdims=True)
        norm = np.maximum(norm, 1e-12)
        return hidden, raw / norm, norm
```

The `keepdims=True` norm is a column vector, so the division broadcasts over
every row. The clamp at `1e-12` only matters for an exactly zero output, which
would otherwise divide by zero and poison the gradients. Returning the hidden
activations and the norm as well as the embedding saves recomputation in the
backward pass.

The backward pass is the cosine projection of (5) followed by the chain rule
through the tanh layer.

```python
        raw_gradient = (gradient - embedding * np.sum(
            gradient * embedding, axis=1, keepdims=True)) / norm
        dW2 = hidden.T @ raw_gradient
        db2 = raw_gradient.sum(axis=0)
        hidden_gradient = (raw_gradient @ W2.T) * (1.0 - hidden ** 2)
        dW1 = features.T @ hidden_gradient
        db1 = hidden_gradient.sum(axis=0)
```

`gradient * embedding` is the row-wise dot product \(g^{\top}y\), and the
subtraction projects the gradient onto the tangent plane. The `1 - hidden ** 2`
factor is the derivative of \(\tanh\). The gradients for the first layer are
dense matrix products because the input features are dense; a production
implementation would use sparse gradients or embedding lookups for the one-hot
blocks.

### Sampling negatives

The uniform sampler draws from the complement of the user's observed set.

```python
    def _random_negatives(self, rng, positives):
        chosen = np.empty((len(positives), self.negatives), dtype=int)
        for row, (user, _) in enumerate(positives):
            pool = np.flatnonzero(~self.observed_[user])
            if len(pool) == 0:
                raise ValueError("a user has no non-interacted items")
            replace = len(pool) < self.negatives
            chosen[row] = rng.choice(pool, self.negatives, replace=replace)
        return chosen
```

`~self.observed_[user]` is the set of items the user has not interacted with.
If that pool is smaller than the requested number of negatives, `replace=True`
allows duplicates; without it, `rng.choice` would fail on small catalogues. A
user with no non-interacted item at all raises a clear error rather than
sampling from the observed set, which would train on a false negative. The
sampler uses one row of negatives per positive, so the candidate matrix has
shape `(n_positives, negatives + 1)` after the positive is prepended.

Hard mining replaces the pool with the current model's top non-interacted
items.

```python
            scores = user_embedding @ item_embedding.T
            negatives = np.empty((len(positives), self.negatives), dtype=int)
            for row, (user, _) in enumerate(positives):
                allowed = np.flatnonzero(~self.observed_[user])
                if len(allowed) == 0:
                    raise ValueError("a user has no non-interacted items")
                ranking = allowed[np.argsort(-scores[user, allowed])]
                if len(ranking) >= self.negatives:
                    negatives[row] = ranking[:self.negatives]
                else:
                    negatives[row] = rng.choice(
                        ranking, self.negatives, replace=True)
```

The score matrix is computed once per epoch, before any update, so every
positive sees the same model. `allowed` filters the observed items before the
sort, which is why the masked items never appear as negatives. The fallback
with replacement is the same small-catalogue guard as in the random sampler.

### The sampled softmax

The positive and its negatives are scored together with one `einsum`.

```python
        candidates = np.column_stack([positives[:, 1], negatives])
        user_vectors = user_embedding[positives[:, 0]]
        item_vectors = item_embedding[candidates]
        logits = np.einsum(
            "bk,bnk->bn", user_vectors, item_vectors) / self.temperature
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        total = exponentials.sum(axis=1, keepdims=True)
        loss = float(np.mean(
            np.log(total[:, 0]) + logits.max(axis=1) - logits[:, 0]))
```

Column zero of `candidates` is the positive, so `logits[:, 0]` is the positive
logit and `logits[:, 1:]` are the negatives. The max subtraction is the usual
log-sum-exp stabiliser: it does not change the softmax, but it keeps the
exponentials finite. The loss is written as `log(sum(exp(shifted))) + max -
positive`, which is the shifted log-sum-exp minus the positive logit.

The gradient is the softmax minus the one-hot, scaled by the batch size and
the temperature.

```python
        gradient = exponentials / total
        gradient[:, 0] -= 1.0
        gradient /= len(positives) * self.temperature

        d_user = np.einsum("bn,bnk->bk", gradient, item_vectors)
        d_item = gradient[:, :, None] * user_vectors[:, None, :]
```

`d_user` sums the weighted item vectors over the candidate axis, and `d_item`
places the weighted user vector at every candidate position. The `1/len` is the
mean over positives and the `1/temperature` is the chain rule through the
scaled cosine. Both towers receive gradients in the same step because the
positive and negative item vectors are read from the same pre-update snapshot.

### In-batch training

The in-batch step first chooses a set of pairs with no repeated user and no
repeated item.

```python
        order = rng.permutation(len(positives))
        used_users: set[int] = set()
        used_items: set[int] = set()
        users: list[int] = []
        items: list[int] = []
        for index in order:
            user, item = int(positives[index, 0]), int(positives[index, 1])
            if user in used_users or item in used_items:
                continue
            used_users.add(user)
            used_items.add(item)
            users.append(user)
            items.append(item)
```

The no-repeat rule keeps the score matrix meaningful: a user appears once, so
the row has exactly one positive, and an item appears once, so the column has
exactly one positive. The batch is at most the smaller of the user and item
counts, which is 48 here. The random permutation makes the choice of which
positive to keep different each epoch.

The score matrix masks the known off-diagonal pairs before the softmax.

```python
        logits = batch_users @ batch_items.T / self.temperature
        known = self.observed_[user_rows][:, item_rows]
        known[np.arange(len(users)), np.arange(len(users))] = False
        logits[known] = -np.inf
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        total = exponentials.sum(axis=1, keepdims=True)
        diagonal = np.diag(logits)
        loss = float(np.mean(
            np.log(total[:, 0]) + logits.max(axis=1) - diagonal))
```

`known` is a batch-by-batch boolean matrix: entry `[a, b]` says whether user
`a` has interacted with item `b`. The diagonal is set to `False` so the
positive stays in the denominator, and the remaining known entries become
`-inf`, which contributes zero after exponentiation. Because the diagonal is
never masked, every row has at least one finite logit.

### The index

The index is built once, after training, from the item tower's outputs.

```python
        self.planes_ = rng.normal(
            0.0, 1.0, (self.tables, self.factors, self.bits))
        self.index_ = []
        powers = 2 ** np.arange(self.bits)
        for table in range(self.tables):
            codes = (embedding @ self.planes_[table] > 0.0).astype(int)
            codes = codes @ powers
            buckets: dict[int, list[int]] = {}
            for item, code in enumerate(codes):
                buckets.setdefault(int(code), []).append(item)
            self.index_.append(buckets)
```

`embedding @ self.planes_[table]` is an `(n_items, bits)` matrix of signed
projections. The comparison to zero turns each row into bits, and the dot
product with `powers` packs those bits into an integer code. Each table has its
own planes and its own bucket dictionary. The planes are stored so a query can
reproduce the code without regenerating the random numbers.

A query computes the user embedding, hashes it in every table and unions the
matching buckets.

```python
        powers = 2 ** np.arange(self.bits)
        found: set[int] = set()
        for table, buckets in enumerate(self.index_):
            code = int((embedding @ self.planes_[table] > 0.0).astype(int)
                       @ powers)
            found.update(buckets.get(code, []))
        if len(found) < k:
            return np.arange(self.n_items_)
        return np.array(sorted(found), dtype=int)
```

The fallback to the full catalogue is a safety net for a new or out-of-distribution
user whose bucket is empty or smaller than `k`. It trades speed for recall
rather than returning too few candidates. The candidate ids are sorted so the
downstream gather and the tie-breaking order are deterministic.

### Cold users

A cold user has no trained id row, so the id block is zeroed and the side
features carry the signal.

```python
        array = np.asarray(features, dtype=float)
        if array.ndim != 2:
            raise ValueError("features must be two-dimensional")
        if array.shape[1] != self.user_features_.shape[1]:
            raise ValueError("features must match the fitted width")
        if not np.all(np.isfinite(array)):
            raise ValueError("features must be finite")
        _, embedding, _ = self._forward(
            array, self.user_W1_, self.user_b1_,
            self.user_W2_, self.user_b2_)
```

The width check is what makes the zeroed id block explicit: the caller must
supply the same number of columns as the fitted user features, with zeros in
the id positions. `scores_for_features` then multiplies the user embeddings by
the item embedding matrix, so a batch of cold users costs one forward pass and
one matrix multiply.

### Serving and ranking

`candidates` exposes the index, `retrieve` scores the candidate set, and
`recommend` additionally removes the items the user has already seen.

```python
    def candidates(self, user, k: int = 10) -> np.ndarray:
        """Return the LSH candidate set for one user, or every item."""
        self._require_fitted()
        user = _check_id(user, self.n_users_, "user")
        k = _positive_int(k, "k")
        if self.index_ is None:
            return np.arange(self.n_items_)
        return self._ann_candidates(user, k)
```

For a non-indexed model the candidate set is the whole catalogue, so
`retrieve` degenerates to an exact top-k. For an indexed model it scores only
the union of the buckets. `recommend` masks the observed items with `-inf`,
removes non-finite scores and orders by score descending with the item id as a
tie-breaker.

### What the demo checks

The cold-start evaluation masks the known items and finds the rank of the
single held-out item.

```python
    scores = model.scores_for_features(test_features)
    ranks = []
    for row, user in enumerate(test_users):
        row_scores = scores[row].copy()
        row_scores[known[user] > 0] = -np.inf
        target = int(np.argmax(held[user]))
        order = np.lexsort((np.arange(len(row_scores)), -row_scores))
        ranks.append(int(np.flatnonzero(order == target)[0]) + 1)
    return np.asarray(ranks)
```

`known` excludes the target, so the mask hides the four interactions the model
is allowed to know about but not the answer. `np.lexsort` sorts by score
descending and item id ascending, matching `recommend`. The rank is one-based,
so a perfect first place contributes 1 to the MRR.

The index is checked against an exact top-ten, not against the model's own
retrieval.

```python
    for user in range(train.shape[0]):
        exact = set(np.argsort(-serving.scores(user))[:10].tolist())
        candidate = set(serving.candidates(user, 10).tolist())
        sizes.append(len(candidate))
        hits.append(len(exact & candidate) / 10.0)
```

This separates two questions that are easy to conflate: whether the index can
find the true neighbours at all, and whether the ranking inside the candidate
set is good. The demo reports both the mean candidate count and the fraction of
the exact top ten that the index recovers. A perfect retriever with a bad index
would still look good on the first metric and bad on the second.

The demo also asserts that `ann_serve` and `in_batch_negatives` produce
identical losses and scores, which is the invariant that the index is purely a
serving layer.

```python
    assert np.allclose(serving.loss_, batch.loss_)
    assert all(np.allclose(serving.scores(user), batch.scores(user))
               for user in range(train.shape[0]))
```

If those arrays diverged, the training path would be reading the index or the
hash planes, which it must not. The check is cheap and catches accidental
coupling between the two concerns.

## Complexity

Let \(U\) and \(I\) be the numbers of users and items, \(d_u\) and \(d_i\) the
side-feature widths, \(H\) the hidden width, \(d\) the embedding size, \(P\)
the number of observed interactions, \(N\) the negatives per positive and
\(E\) the epochs. A tower forward pass for one entity costs \(O((U+d_u)H)\) for
the user side and \(O((I+d_i)H)\) for the item side, because this
implementation multiplies a dense one-hot block by the first weight matrix.
That is quadratic in the number of entities. A production implementation uses
an embedding lookup for the id block, which reduces the first layer to
\(O(H)\) per entity plus the cost of the side features.

One sampled epoch computes all embeddings, scores \(P(N+1)\) candidates, and
backpropagates through the towers. With dense one-hot inputs the cost is
dominated by the first-layer products, \(O((U+d_u)UH+(I+d_i)IH)\), plus
\(O(PN(H+d))\) for the sampled gradients. With sparse id gradients the first
term becomes \(O((U+I)H)\). The demo's 225 positives, 8 negatives and 200
epochs produce 405,000 scored candidate logits, and the two towers have 2,128
parameters between them.

An in-batch epoch builds a batch of at most \(\min(U,I)\) pairs, forms a
\(B\)-by-\(B\) score matrix and backpropagates through it. The score and
gradient work is \(O(B^2(H+d))\), plus the same tower cost. The demo's batch
has at most 48 pairs, so a full epoch scores 2,304 logits and 200 full epochs
score 460,800. That is more logits than the sampled path but far fewer
positives: at most 48 per epoch against 225, which is why the in-batch model
needs larger batches to catch up.

Building the index costs \(O(ITbd)\) for the projections and \(O(I)\) for the
bucket inserts. A query costs \(O(Tbd)\) for the hash codes plus the cost of
scoring the candidate set, which is \(O(Cd+C\log C)\) including the sort. The
demo's index performs 2,304 sign evaluations at build time and 48 per query,
and the mean candidate set is 22.5 of 48 items. Exact retrieval would score all
48 items, so the saving is modest at this scale; it grows with the catalogue.

## Failure modes

1. **An unobserved item is not a negative.** Hard mining picks the model's
   current favourites among the items the user has not touched, and some of
   those are true positives that the training data never labelled. The demo's
   hard-negative MRR (0.733) is below the random-negative MRR (0.800), which
   is consistent with this failure mode: the generator labels only five of the
   top six items per genre, so the hardest same-genre candidates are plausible
   false negatives. Correct with logQ correction, a mixed negative pool, or
   explicit negative labels.

2. **In-batch negatives carry a popularity bias.** An item that appears in many
   batches is pushed down many times, so the learned space under-represents
   popular items. The correction is to subtract \(\log q(j)\), where \(q\) is
   the item's sampling probability, from the logit. The demo does not apply it;
   its items are nearly uniform in popularity, so the bias is small there, but
   it dominates on real catalogues.

3. **Small batches starve in-batch training.** The in-batch variant uses one
   positive per user and one per item per epoch, so a 48-item catalogue yields
   a 48-by-48 matrix. Against 225 sampled positives with eight negatives each,
   that is a small fraction of the gradient signal. Use large batches, gradient
   accumulation, or a queue of recent negatives.

4. **The temperature is a real hyperparameter.** At \(\tau=0.1\) the logits are
   ten times the cosine, so a similarity difference of 0.05 becomes a logit
   difference of 0.5. Too high a temperature flattens the softmax and weakens
   the gradient; too low a temperature saturates it and focuses on a handful of
   negatives. Monitor the logit range and the gradient norm.

5. **Normalisation does not prevent dimensional collapse.** Unit vectors cannot
   shrink to zero, but they can all crowd into a narrow cone. The model then
   has a small effective rank and poor retrieval. Hard negatives, a spread-out
   regulariser, or decorrelation penalties help; a single seed with a good
   recall number is not evidence that the space is healthy.

6. **ANN recall is a ceiling.** The candidate recall in the demo is 0.955, so
   at least 4.5% of the exact top ten are unreachable no matter how good the
   ranker is. Measure candidate recall separately, tune `tables` and `bits`,
   and use exact search when the catalogue is small enough. A larger index is
   not automatically a better one.

7. **Dense one-hot blocks do not scale.** This implementation materialises an
   identity matrix per entity, which is fine for 60 users and impossible for
   ten million. Production two-tower models use embedding tables, sparse
   gradients and distributed lookups. The same warning applies to the item
   side and to any wide categorical feature.

8. **Training and serving can drift.** The user features at request time must
   match the features used in training: same history window, same
   normalisation, same missing-value policy. The item embeddings and the index
   must be rebuilt together after a model update. A stale index returns items
   that no longer exist or misses items added since the last rebuild.

9. **Cold users need side features.** A new user with an all-zero id block and
   no side features gets the same embedding as every other featureless user, so
   the ranking is arbitrary. The demo's genre block is enough to place a user
   in the right part of the space, but a real system needs content features,
   demographics or a learned prior.

10. **The evaluation split can leak.** A random interaction split lets future
    events appear in training and inflates retrieval metrics. Use a temporal
    split, hold out entire users for cold-start tests, and report both
    candidate recall and final ranking quality. The demo holds out users, which
    is clean for cold start but says nothing about temporal drift.

## Applications

- **Candidate generation.** The retrieval stage of a large recommender narrows
  millions of items to hundreds for a heavier ranker. The two-tower split is the
  standard architecture for this stage because item embeddings are offline and
  the user tower is cheap.
- **Semantic search and dense retrieval.** A query encoder and a document
  encoder are trained with in-batch negatives, and the document index is served
  with an approximate nearest-neighbour library. The same objective as the demo,
  with text towers instead of id-and-genre towers.
- **Cold-start recommendations.** Side features let a new user or item enter
  the space before any interaction exists. The demo's genre feature is a
  miniature version; real systems use content embeddings, categories and
  demographics.
- **Image-text retrieval.** Two encoders map images and captions into a shared
  space, and in-batch negatives provide the training signal. This is the
  contrastive dual-encoder pattern behind large vision-language models.
- **Related-item and nearest-neighbour features.** The item tower alone gives a
  vector per item, which can power "more like this", deduplication and
  clustering without a user in the loop.
- **Ads, video and music retrieval.** User context, watch history and item
  metadata are split across the towers, and the index is refreshed as the
  catalogue changes.
- **Where it is a trap.** On a small catalogue, exact scoring is simpler and
  more accurate than an index. For explicit ratings with a dense user-item
  matrix, biased matrix factorisation is a better fit. And if the interaction
  needs fine-grained cross-features that neither tower can see, a joint ranker
  will beat the two-tower constraint.

## References

- Covington, Adams and Sargin (2016), *Deep Neural Networks for YouTube
  Recommendations*. The two-tower retrieval architecture and the candidate
  generation stage.
- Yi, Yang, Hong, Cheng and Heldt (2019), *Sampling-Bias-Corrected Neural
  Modeling for Large Corpus Item Recommendations*. In-batch negatives, the
  logQ correction and the popularity bias.
- Huang, Sharma, Sun, Xia, Zhang, Pronin and Padmanabhan (2020),
  *Embedding-based Retrieval in Facebook Search*. Hard negatives and the
  retrieval-ranking split in a production search system.
- Karpukhin, Oğuz, Min, Lewis, Wu, Edunov, Chen and Yih (2020), *Dense Passage
  Retrieval for Open-Domain Question Answering*. Dual encoders trained with
  in-batch negatives for retrieval.
- Radford, Kim, Hallacy, Ramesh, Goh, Agarwal, Sastry, Askell, Mishkin, Clark,
  Krueger and Sutskever (2021), *Learning Transferable Visual Models From
  Natural Language Supervision*. Contrastive dual encoders at scale.
- Reimers and Gurevych (2019), *Sentence-BERT: Sentence Embeddings using
  Siamese BERT-Networks*. Siamese encoders and cosine scoring for retrieval.
- Charikar (2002), *Similarity Estimation Techniques from Rounding Algorithms*.
  Random hyperplane hashing and the connection between angle and collision
  probability.
- Andoni and Indyk (2006), *Near-Optimal Hashing Algorithms for Approximate
  Nearest Neighbor in High Dimensions*. The locality-sensitive hashing
  framework used by the index.
- Johnson, Douze and Jégou (2019), *Billion-scale Similarity Search with
  GPUs*. The FAISS library and the engineering of large-scale nearest-neighbour
  search.
- Gutmann and Hyvärinen (2010), *Noise-Contrastive Estimation: A New Estimation
  Principle for Unnormalized Statistical Models*. The sampled-softmax view of
  training with negatives.
