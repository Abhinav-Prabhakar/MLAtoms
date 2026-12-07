# Sentence embeddings — one vector per sentence

A sentence encoder turns a variable-length sequence of token vectors into one
fixed-length vector. That vector is the input to semantic search, clustering,
deduplication and sentence classification. The simplest encoders are pooling
rules: mean, max, or a designated first token. The interesting part is what
each rule assumes, what it ignores, and what has to be fitted before it works.

This atom implements six variants behind two classes. `SentenceEncoder` covers
`mean_pool`, `cls_pool`, `max_pool`, `weighted_mean` and `whitening`;
`SBertEncoder` covers `sbert`. `mean_pool`, `cls_pool` and `max_pool` are
training-free; `weighted_mean` and `whitening` fit corpus statistics. `sbert`
is a siamese network trained on pairs with in-batch negatives, the recipe
behind Sentence-BERT.

The demo builds a synthetic topic corpus: 100 training sentences and 50 test
sentences, five topics, content words that share a topic direction, noisy
function words, and a shared bias that makes every sentence look similar. On
nearest-neighbour retrieval, mean pooling reaches 0.620, max pooling 0.640,
first-token pooling 0.320, SIF-weighted pooling 1.000, and whitening 0.760.
Removing the first principal component from the SIF vectors lowers accuracy to
0.940. A corpus with a topic-bearing sentence-initial marker lifts first-token
pooling to 1.000, and SBERT reaches 1.000 on both train and test. The demo also
checks a sample of analytic gradients, the whitening covariance, the SIF
weight formula, determinism and 42 malformed calls.

## Intuition

A token embedding table maps each word to a point. A sentence is a set of
points, and a set has no single natural representative. Mean pooling takes the
centroid: every token contributes equally, so a sentence is the average of its
parts. That is stable and length-aware, but it gives the same weight to a
topic word and to "the". If five of eight tokens are function words, the
centroid is mostly function words.

Max pooling takes the coordinatewise envelope. It keeps the largest value in
each dimension, which is a crude form of feature detection: a dimension that
fires strongly for a topic survives even if most tokens are noise. The cost is
that the maximum is also the largest noise draw, and longer sentences have
more chances to produce a large value. Max pooling is not length-normalised.

First-token pooling, or CLS pooling, bets that one token has been trained to
summarise the sentence. In BERT the CLS token is a special vector whose output
attends to the whole sequence; after pretraining it is a usable sentence
summary. In a static embedding table there is no such token, so taking the
first token is just taking the first word. The demo makes the difference
visible: on unmarked sentences, first-token pooling reaches 0.320; on sentences
that begin with a topic marker, it reaches 1.000. The marker is a stand-in for
a trained CLS vector, not evidence that first-token pooling works in general.

SIF pooling borrows the idea of inverse document frequency. A word that appears
everywhere carries little information about the topic, so weight it down. The
weight is a smooth function of the corpus frequency, and the sentence vector is
the weighted average. The original SIF recipe also removes the first principal
component of the sentence matrix, on the theory that the first component
captures a common syntactic direction rather than meaning. On this corpus the
first component carries topic signal as well, so removal costs 0.060 accuracy.
That is a useful reminder that a published default is a hypothesis about the
data, not a law.

Whitening attacks the same problem from the covariance side. Sentence vectors
from a small embedding table are anisotropic: they share a mean and correlated
directions, so every pair has a high cosine similarity. Whitening centres the
vectors and rescales the covariance to the identity, which makes the cosine
similarity depend on direction rather than on the shared offset. On this
corpus it improves mean pooling from 0.620 to 0.760. It can also amplify rare
directions, especially when the covariance is estimated from few sentences.

SBERT learns the encoder instead of fixing the pooling rule. A siamese network
encodes the anchor and the positive with shared weights, projects both through
the same linear map, and normalises them. The loss is a softmax over the batch:
the paired positive should have the highest similarity, and every other
positive in the batch is a negative. The encoder therefore learns to put
same-topic sentences close together and different-topic sentences far apart.
The demo fine-tunes the token table and a linear projection from the same
initial vectors the pooling baselines use, and reaches perfect retrieval.

The synthetic corpus is deliberately kind to these methods: topics are
well separated, sentences are short, and the nuisances are noisy function
words and a shared bias. That is what makes the differences legible. On real
text the same methods still apply, but the gap between mean pooling and a
fine-tuned encoder is usually smaller, and the choice of negative pairs
matters more than the choice of pooling.

## Variants

| variant | vector | fitted on | strength | weakness |
|:--|:--|:--|:--|:--|
| `mean_pool` | average | nothing | stable | function words dominate |
| `cls_pool` | first token | nothing | cheap | needs a trained CLS |
| `max_pool` | max | nothing | keeps peaks | noise and length |
| `sbert` | trained mean | pairs | task-specific | false negatives |
| `whitening` | centred mean | corpus | removes bias | amplifies noise |
| `weighted_mean` | SIF average | frequencies | downweights stops | needs statistics |

- **`mean_pool`** — the default baseline. Average the token vectors, then use
  cosine similarity. It is hard to beat when the embedding table is strong and
  the sentences are short, and it is the pooling inside SBERT itself. The demo
  reaches 0.620, which is well above chance (0.200) but far below the weighted
  variant because five of eight tokens are function words.

- **`cls_pool`** — take the first token's vector. In BERT this is a special
  token trained end-to-end; in a static table it is the first word. The demo
  reports 0.320 on unmarked sentences and 1.000 on sentences with a topic
  marker. Use it when the encoder has a dedicated summary token and you have
  verified that the token carries sentence-level information; otherwise mean
  pooling is the safer default.

- **`max_pool`** — take the coordinatewise maximum. It preserves strong
  features and ignores how often a feature occurs. The demo reaches 0.640,
  slightly above mean pooling, but the maximum is also the largest noise draw
  and is not length-normalised. It is most useful when a single token tends to
  determine the label, such as a negation or a named entity.

- **`sbert`** — a siamese mean-pool encoder trained with a softmax over
  in-batch positives; select it on `SBertEncoder` with `variant="sbert"`.
  The demo fine-tunes the token table, a linear projection and a bias on
  same-topic pairs, and reaches 1.000 train and 1.000 test. Use
  it when you have pairs and a retrieval or similarity objective; the cost is
  the pair construction and the risk of false negatives inside a batch.

- **`whitening`** — mean-pool, centre by the corpus mean, and multiply by the
  inverse square root of the covariance. It removes the shared offset and
  decorrelates the dimensions. The demo improves from 0.620 to 0.760. It is a
  good post-processing step for static embeddings, but it needs a
  representative corpus and a regularised covariance.

- **`weighted_mean`** — the SIF weighting. Weight each token by
  \(a/(a+p(w))\), where \(p(w)\) is its corpus frequency, and average. The
  demo reaches 1.000, the best of the training-free variants. The optional
  `remove_component=True` switch also subtracts the first principal component;
  on this corpus that lowers accuracy to 0.940, because the first component
  carries topic signal as well as the shared bias.

All six produce one vector per sentence and are compared with cosine
similarity. They differ in what they assume about the token vectors and in
how much data they need before they are useful.

## Derivation

### Pooling as a map from tokens to one vector

Let a sentence be a sequence of token ids \(x=(x_1,\dots,x_T)\) and let
\(E\in R^{V\times d}\) be the embedding table. Mean pooling is

$$
\bar{e}=\frac{1}{T}\sum_{t=1}^{T}E_{x_t}.
\qquad (1)$$

The gradient with respect to each token vector is \(1/T\) times the gradient
with respect to the sentence vector. Every token receives the same share, and
a token that appears twice receives two shares. That is why the backward pass
has to scatter-add rather than assign: repeated tokens are common in text.

Max pooling is

$$
s_j=\max_{1\le t\le T}E_{x_t,j},
\qquad (2)$$

for each coordinate \(j\). The gradient routes only to the argmax:
\(\partial s_j/\partial E_{x_t,j}=1\) at the first token that attains the
maximum and zero elsewhere. NumPy's `max` returns the first maximum, so ties
are broken deterministically to the left. Max pooling has no \(1/T\) factor,
which is the formal reason it is length-sensitive.

CLS pooling is

$$
s=E_{x_0},
\qquad (3)$$

where \(x_0\) is a designated summary token. The gradient reaches only that
token. In BERT, \(E_{x_0}\) is not an input embedding but the output of a
Transformer layer that attends to the whole sequence; in this file the token
table is the only representation, so the summary has to be built into the
token itself.

### SIF weighting and the common component

Let \(c(w)\) be the number of times token \(w\) appears in the fitting corpus
and \(N=\sum_w c(w)\). The unigram probability is \(p(w)=c(w)/N\). SIF assigns

$$
\mathrm{weight}(w)=\frac{a}{a+p(w)},
\qquad (4)$$

with \(a\) a small smoothing constant, \(10^{-3}\) in the code. The weight is
bounded by one and decreases with frequency; \(a\) sets the frequency at which
the weight is half of its maximum. The sentence vector is the weighted average

$$
s=\frac{\sum_{t=1}^{T}\mathrm{weight}(x_t)E_{x_t}}
{\sum_{t=1}^{T}\mathrm{weight}(x_t)}.
\qquad (5)$$

The denominator keeps the scale independent of sentence length. A token that
never appeared in the fitting corpus has \(p(w)=0\) and therefore weight one;
that is the formula's behaviour, and it is why the fitting corpus should cover
the vocabulary you intend to encode.

The published SIF recipe also removes the first principal component. Stack the
fitted sentence vectors into a matrix \(S\in R^{n\times d}\), take the first
right singular vector \(u\), and project it out:

$$
s'=s-(s^\top u)u.
\qquad (6)$$

The motivation is that the direction of largest variance is often a shared
syntactic or frequency direction rather than a semantic one. On the demo
corpus it is partly semantic, so removal lowers retrieval accuracy from 1.000
to 0.940. The switch is exposed as `remove_component`, and the default is off.

### Whitening

Let \(s_1,\dots,s_n\) be the mean-pooled training vectors, with mean
\(\mu\) and covariance \(\Sigma\). Write the eigendecomposition
\(\Sigma=V\Lambda V^\top\), where the columns of \(V\) are orthonormal
eigenvectors and \(\Lambda\) is diagonal. The whitening transform is

$$
W=V\Lambda^{-1/2}V^\top,
\qquad
s'_i=(s_i-\mu)W.
\qquad (7)$$

Because \(W\) is symmetric and
\(W\Sigma W=V\Lambda^{-1/2}\Lambda\Lambda^{-1/2}V^\top=I\), the transformed
training vectors have identity covariance. The code clamps each eigenvalue
at `eps` before taking the inverse square root, which keeps a nearly singular
direction from producing an enormous weight. Whitening is fitted on the
training corpus and applied unchanged to test sentences; fitting it on the
test corpus would leak the test distribution.

### The SBERT objective

SBERT encodes both sides of a pair with the same network. For a sentence
\(x_i\), let

$$
s_i=\frac{1}{T_i}\sum_{t=1}^{T_i}E_{x_{i,t}},
\qquad
z_i=s_iW+b,
\qquad
u_i=\frac{z_i}{\lVert z_i\rVert}.
\qquad (8)$$

The anchor and positive are encoded separately, \(u_i\) for the anchor and
\(v_i\) for the positive, with the same \(E\), \(W\) and \(b\). For a batch of
\(B\) pairs, the loss is a row-wise softmax over the positives:

$$
L=-\frac{1}{B}\sum_{i=1}^{B}
\log\frac{\exp(u_i^\top v_i/\tau)}
{\sum_{j=1}^{B}\exp(u_i^\top v_j/\tau)},
\qquad (9)$$

where \(\tau\) is the temperature. The positive for anchor \(i\) is \(v_i\);
every other \(v_j\) is a negative. The diagonal target is what makes this a
retrieval objective rather than a classification objective: the model is not
learning a fixed label per sentence, it is learning a geometry in which the
paired sentence is the nearest one.

Let \(S_{ij}=u_i^\top v_j/\tau\) and let \(P_{ij}\) be the softmax of row
\(i\). The gradient with respect to the scores is the predicted distribution
minus the one-hot target:

$$
\frac{\partial L}{\partial S_{ij}}
=\frac{P_{ij}-\delta_{ij}}{B}.
\qquad (10)$$

The \(1/B\) is the mean in equation (9). Differentiating the bilinear score
gives the gradients with respect to the two normalised vectors:

$$
\frac{\partial L}{\partial u_i}
=\frac{1}{\tau}\sum_{j=1}^{B}
\frac{\partial L}{\partial S_{ij}}v_j,
\qquad
\frac{\partial L}{\partial v_j}
=\frac{1}{\tau}\sum_{i=1}^{B}
\frac{\partial L}{\partial S_{ij}}u_i.
\qquad (11)$$

The normalisation is the next chain link. If \(u=z/\lVert z\rVert\), then

$$
\frac{\partial L}{\partial z}
=\frac{1}{\lVert z\rVert}
\left(
\frac{\partial L}{\partial u}
-u\left(u^\top\frac{\partial L}{\partial u}\right)
\right).
\qquad (12)$$

The subtraction removes the component of the gradient along \(u\), which is
the direction that does not change the unit vector. The code applies this
separately to the anchor and positive branches, then sums the parameter
gradients because the two branches share \(E\), \(W\) and \(b\).

The projection and the mean pool are linear. With the row-vector convention
\(z=sW+b\),

$$
\frac{\partial L}{\partial s}
=\frac{\partial L}{\partial z}W^\top,
\qquad
\frac{\partial L}{\partial E_{x_{i,t}}}
=\frac{1}{T_i}\frac{\partial L}{\partial s_i}.
\qquad (13)$$

A token that occurs several times in the same sentence receives one copy of
this gradient per occurrence. In code that is `np.add.at`, not `+=` on a
fancy-indexed array.

### Retrieval accuracy

The demo compares sentence vectors by cosine similarity. For each test
sentence \(i\), the nearest neighbour is the highest-scoring other sentence:

$$
\mathrm{nn}(i)=\mathrm{argmax}_{j\ne i}
\frac{s_i^\top s_j}{\lVert s_i\rVert\lVert s_j\rVert},
\qquad
\mathrm{acc}=\frac{1}{n}\sum_{i=1}^{n}
\mathbf{1}[y_{\mathrm{nn}(i)}=y_i].
\qquad (14)$$

Excluding \(j=i\) is essential: a sentence is always its own nearest
neighbour, so including it would make every method look perfect. The code
fills the diagonal with \(-\infty\) before the argmax.

## Code walkthrough

The file has two layers: `SentenceEncoder` for the training-free and
corpus-fitted poolings, and `SBertEncoder` for the trained siamese encoder.
Read the pooling layer first; the SBERT layer reuses its mean pool.

### Fitting SIF weights and whitening

`SentenceEncoder.fit` is the only place where corpus statistics enter. The
weighted branch counts tokens and builds the frequency weights; the whitening
branch estimates the mean and covariance.

```python
        if self.variant == "weighted_mean":
            tokens = np.concatenate([np.asarray(row) for row in rows])
            counts = np.bincount(tokens, minlength=self.vocab_).astype(float)
            probabilities = counts / counts.sum()
            self.weights_ = self.a / (self.a + probabilities)
            if self.remove_component:
                vectors = np.stack(
                    [self._weighted(row, remove=False) for row in rows])
                _, _, right = np.linalg.svd(vectors, full_matrices=False)
                self.component_ = right[0]
        elif self.variant == "whitening":
            vectors = np.stack(
                [self.embeddings[row].mean(axis=0) for row in rows])
            self.mean_ = vectors.mean(axis=0)
            covariance = np.cov(vectors.T, bias=True)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.maximum(eigenvalues, self.eps)
            self.whitening_ = ((eigenvectors / np.sqrt(eigenvalues))
                               @ eigenvectors.T)
```

`minlength=self.vocab_` is what keeps the weight vector aligned with the
embedding table when some token never appears in the fitting corpus. Without
it, `np.bincount` returns a shorter array and indexing by token id silently
reads the wrong weight. The `remove_component` branch computes the sentence
matrix without the projection, takes its first right singular vector, and
stores it; `_weighted` applies the projection at encode time. The whitening
branch is the eigendecomposition of equation (7): `eigh` returns ascending
eigenvalues and orthonormal eigenvectors, the clamp keeps the inverse square
root finite, and the sandwich
`(eigenvectors / sqrt(eigenvalues)) @ eigenvectors.T` is
\(V\Lambda^{-1/2}V^\top\).

### The weighted average and the projection

`_weighted` is short because the two operations are independent: a weighted
mean, then an optional projection.

```python
        weights = self.weights_[row]
        vector = (self.embeddings[row] * weights[:, None]).sum(axis=0)
        vector = vector / weights.sum()
        if remove and self.component_ is not None:
            vector = vector - (vector @ self.component_) * self.component_
        return vector
```

`weights[:, None]` broadcasts the per-token weight across the embedding
dimensions. The division by `weights.sum()` is the denominator in equation
(5). The projection is equation (6); note that it is subtracted, not added,
and that the component is a unit vector, so no extra norm is needed.

### The pooling dispatch

`_pool` is the whole variant switch for the five static poolings. The final
branch is whitening because every other variant has already returned.

```python
        if self.variant == "mean_pool":
            return self.embeddings[row].mean(axis=0)
        if self.variant == "cls_pool":
            return self.embeddings[row[0]]
        if self.variant == "max_pool":
            return self.embeddings[row].max(axis=0)
        if self.variant == "weighted_mean":
            return self._weighted(row)
        vector = self.embeddings[row].mean(axis=0)
        return (vector - self.mean_) @ self.whitening_
```

`row[0]` is the first token, which is the CLS stand-in. The whitening branch
is the only one that touches fitted state, and `encode` checks `fitted_`
before it gets here. The mean-pool branch appears twice on purpose: once as
the `mean_pool` variant and once as the first step of whitening. Keeping the
two separate makes the order of operations explicit.

### SBERT encoding

`SBertEncoder.encode` pools, projects and normalises. The output is always a
unit vector, which is what the cosine loss expects.

```python
        pooled = np.stack(
            [self.embeddings[row].mean(axis=0) for row in rows])
        projected = pooled @ self.projection + self.bias
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        if np.any(norms < 1e-12):
            raise FloatingPointError("a sentence vector has zero norm")
        return projected / norms
```

The zero-norm guard is not decoration: a zero vector has no direction, and
dividing by it would produce NaNs that propagate silently through the loss.
If training ever collapses a sentence to zero, the error points at the
sentence rather than at a later `nan` in the gradient.

### The softmax loss and its gradient

The core of `_loss_and_grads` is the score matrix, the stable softmax and the
diagonal target.

```python
        scores = u @ v.T / self.temperature
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        size = len(rows)
        loss = float(-np.mean(np.log(np.diag(probabilities) + 1e-12)))

        d_scores = probabilities.copy()
        d_scores[np.arange(size), np.arange(size)] -= 1.0
        d_scores /= size
```

`u @ v.T` is the \(B\times B\) matrix of anchor-positive similarities, not a
self-similarity matrix: the anchors and positives are different sentences.
That is what prevents the trivial solution in which every sentence matches
itself. The row max is subtracted before exponentiation for numerical
stability; it cancels in the softmax and does not change the gradient. The
diagonal target is subtracted after the copy, and the division by `size` is
the mean in equation (9).

### Normalisation backward

The gradient through a unit vector is a projection, not a plain division.

```python
        d_z_anchor = ((d_u - u * np.sum(d_u * u, axis=1, keepdims=True))
                      / norm_anchor)
        d_z_positive = ((d_v - v * np.sum(d_v * v, axis=1, keepdims=True))
                        / norm_positive)
```

`np.sum(d_u * u, axis=1, keepdims=True)` is the row-wise dot product
\(u^\top\partial L/\partial u\). Subtracting `u` times that dot product
removes the radial component; dividing by the norm converts the derivative
with respect to the unit vector into the derivative with respect to the
pre-normalised vector. If you skip the subtraction, the model receives a
gradient that tries to change the length of \(z\), which the loss cannot see.

### Scatter-add into the token table

The last step of the backward pass distributes each sentence gradient over
its tokens.

```python
        d_embeddings = np.zeros_like(self.embeddings)
        for sentence, gradient in zip(anchors, d_s_anchor, strict=True):
            np.add.at(d_embeddings, sentence, gradient / len(sentence))
        for sentence, gradient in zip(positives, d_s_positive, strict=True):
            np.add.at(d_embeddings, sentence, gradient / len(sentence))
```

`np.add.at` is required because a sentence can repeat a token. The more
natural-looking `d_embeddings[sentence] += gradient / len(sentence)` performs
one buffered assignment per index, so a token that appears three times gets
one third of its due gradient. The gradient check catches this immediately:
the analytic gradient is exactly \(1/3\) of the finite-difference gradient for
the repeated tokens. The `strict=True` on `zip` turns a length mismatch into
an exception rather than silently dropping the tail.

### Building clean batches

`_pairs_by_topic` is a demo helper, but it encodes an important choice about
negatives.

```python
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    rng = np.random.default_rng(seed)
    for group in groups:
        rng.shuffle(group)
    rounds = min(len(group) // 2 for group in groups)
    batches = []
    for round_index in range(rounds):
        batch = [(sentences[group[2 * round_index]],
                  sentences[group[2 * round_index + 1]]) for group in groups]
        batches.append(batch)
    return batches
```

Each batch contains one pair per topic. Every in-batch negative therefore
comes from a different topic, which is the correct label for this corpus. If a
batch contained two pairs from the same topic, the second pair would be a
false negative: the model would be pushed to separate two sentences that share
the topic, and it would learn to ignore the very signal the retrieval task
measures. The demo has ten batches of five pairs, so 3,000 updates over 300
epochs.

### Retrieval with the diagonal removed

`_retrieval_accuracy` is the measurement used for every variant.

```python
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.maximum(norms, 1e-12)
    scores = unit @ unit.T
    np.fill_diagonal(scores, -np.inf)
    predicted = labels[scores.argmax(axis=1)]
    return float(np.mean(predicted == labels))
```

`np.fill_diagonal(scores, -np.inf)` is the line that makes the number honest.
Without it, the nearest neighbour of every sentence is itself, the predicted
label is always correct, and every variant scores 1.000. The `np.maximum` in
the denominator protects against a zero vector; the demo never produces one,
but the guard makes the helper safe to reuse.

### The claim in one place

The demo's central comparison is that a good pooling rule can beat a bad one
without any training, and that training beats both when pairs are available.

```python
    assert weighted_accuracy >= 0.95
    assert removed_accuracy >= 0.85
    assert whitening_accuracy > mean_accuracy + 0.05
```

The weighted variant is the strongest training-free method on this corpus;
whitening is a post-processing step that helps mean pooling but does not
close the gap. The next block makes the CLS point.

```python
    assert marked_cls_accuracy == 1.0
    assert marked_cls_accuracy > cls_accuracy + 0.5
```

The same pooling rule scores 0.320 and 1.000 depending on whether the first
token carries topic information. That is not a property of the pooling rule;
it is a property of the representation. The final block is the trained model.

```python
    assert sbert_train == 1.0
    assert sbert_test >= 0.95
```

SBERT fits the training set perfectly, but the claim that matters is the test
number. A model that memorised the training pairs would fail it.

## Complexity

Let \(n\) be the number of sentences, \(T\) the average sentence length,
\(d\) the embedding dimension, \(V\) the vocabulary size and \(E\) the number
of training epochs. Encoding with mean, max, CLS or SIF pooling is
\(O(nTd)\): each token is read once, and the reduction is linear. Memory is
\(O(nd)\) for the output plus \(O(Vd)\) for the table.

Fitting SIF weights is \(O(nT)\) for the counts and \(O(nTd)\) for the optional
principal component. The SVD of the \(n\times d\) sentence matrix costs
\(O(nd^2)\) when \(n>d\), which is the usual case. Fitting whitening is
\(O(nd^2+d^3)\): the covariance is \(d\times d\), and the eigendecomposition
is cubic in \(d\). Applying whitening is \(O(nd^2)\), which is more expensive
than mean pooling when \(d\) is large.

SBERT has \(Vd+d^2+d\) parameters: the token table, the projection and the
bias. A forward pass over a batch of \(B\) pairs costs \(O(BTd+Bd^2+B^2d)\)
for the pooling, the projection and the score matrix. The backward pass is
the same order. Training is
\(O(E n_{\mathrm{pairs}}(Td+d^2+Bd))\) when the pairs are spread over batches
of average size \(B\); the \(Bd\) term is the in-batch negative cost per pair.
Memory is \(O(Vd+d^2)\) for the parameters and gradients, plus \(O(Bd)\) for
the activations.

The demo trains 300 epochs over 10 batches of five pairs, which is 3,000
updates. The gradient check evaluates 14 entries with two perturbed losses
each. The refusal suite runs 42 malformed calls. Those are the operation
counts that matter for reproducing the run; wall-clock time depends on the
machine.

## Failure modes

1. **Function words dominate mean pooling.** A sentence is mostly stopwords,
   so the centroid is mostly stopwords. The diagnostic is to compare mean
   pooling with SIF or with a stopword-filtered baseline. The demo's gap,
   0.620 to 1.000, is the size of the effect when five of eight tokens are
   function words.

2. **CLS pooling without a trained CLS token.** Taking the first token of a
   static table is taking the first word. The demo scores 0.320 on unmarked
   sentences and 1.000 on marked ones. The diagnostic is to check whether the
   first token is a dedicated summary vector trained end-to-end; if it is not,
   use mean pooling or train the encoder.

3. **Whitening amplifies noise.** The inverse covariance gives the largest
   weight to the directions with the smallest variance, which are often noise.
   With a small fitting corpus the covariance is poorly estimated and the
   transform can make retrieval worse. The diagnostic is to compare whitened
   and unwhitened accuracy on held-out data, and to regularise the eigenvalues
   or reduce the rank. The demo's `eps` clamp is the minimal safeguard.

4. **The SIF common component is not always common.** Removing the first
   principal component helps when it encodes frequency or syntax, and hurts
   when it encodes topic. The demo measures 0.940 with removal against 1.000
   without. The diagnostic is a validation set and a comparison of both
   settings; do not assume the published default transfers.

5. **Max pooling is length-sensitive.** A longer sentence has more chances to
   produce a large coordinate, so its vector is systematically larger. Cosine
   similarity removes the scale, but the direction is still biased towards the
   longest or noisiest sentence. The demo's 0.640 is only slightly above mean
   pooling. Normalise by length or use mean pooling when sentence lengths vary.

6. **SBERT false negatives.** In-batch negatives are assumed to be from
   different classes. If two pairs share a topic, the second pair is a false
   negative and the model is pushed to separate sentences that should be
   close. The demo avoids this by putting one pair per topic in each batch.
   On real data, use hard-negative mining, debiasing, or a larger batch with
   a careful sampling scheme.

7. **Anisotropy.** Static sentence vectors occupy a narrow cone: every pair
   has a high cosine similarity, and the ranking is dominated by the shared
   offset. The shared bias in the synthetic corpus is the toy version.
   Whitening, mean centring, or L2 normalisation are the usual remedies, but
   each changes the geometry and should be validated on the retrieval task.

## Applications

- **Semantic search.** Encode the corpus once, encode the query, and return
  the nearest vectors. SBERT-style models are the standard choice when pairs
  or labelled similarities are available; mean pooling over a strong
  pretrained table is the baseline to beat.
- **Clustering and topic discovery.** Mean or SIF vectors plus k-means give a
  cheap first pass over a document collection. Whitening often helps because
  it removes the shared offset that makes all documents look similar.
- **Deduplication and near-duplicate detection.** Cosine similarity over
  sentence vectors catches paraphrases that lexical overlap misses. Max
  pooling is useful when a single distinctive phrase determines the match.
- **Feature extraction for classifiers.** A sentence vector is a compact
  feature for a logistic regression or a small MLP, especially when labelled
  data is scarce and the embedding table is pretrained.
- **Cross-lingual retrieval.** Multilingual sentence encoders map sentences
  from different languages into one space; the pooling and training recipe is
  the same, only the tokeniser and the pretraining corpus change.
- **Where it is a trap.** Long documents lose structure under pooling;
  negation and word order are invisible to a bag-of-tokens average; and a
  static embedding table is not a fine-tuned transformer. If the task depends
  on syntax or on a single clause in a long document, a sentence vector is the
  wrong representation.

## References

- Reimers and Gurevych (2019), *Sentence-BERT: Sentence Embeddings using
  Siamese BERT-Networks*. The siamese objective and the in-batch softmax.
- Arora, Liang and Ma (2017), *A Simple but Tough-to-Beat Baseline for
  Sentence Embeddings*. SIF weighting and common-component removal.
- Su, Lan, Wang, Xu, Xu and Chen (2021), *Whitening Sentence Representations
  for Better Semantics and Faster Retrieval*. The covariance whitening
  transform and its effect on anisotropy.
- Conneau, Kiela, Schwenk, Barrault and Bordes (2017), *Supervised Learning of
  Universal Sentence Representations from Natural Language Inference Data*.
  The InferSent baseline and the NLI-pair training recipe.
- Cer, Yang, Kong, Hua, Limtiaco, St. John, Constant, Guajardo-Céspedes,
  Yuan, Tar, Sung, Strope and Kurzweil (2018), *Universal Sentence Encoder*.
  A production encoder trained on multiple tasks.
- Ethayarajh (2019), *How Contextual are Contextualized Word
  Representations?* The anisotropy measurement that motivates whitening.
- Muennighoff, Tazi, Magne and Reimers (2022), *MTEB: Massive Text Embedding
  Benchmark*. The evaluation suite to use before trusting a sentence encoder.
