# GloVe — count globally, factorise once

GloVe learns one vector per word by fitting the log of its co-occurrence
counts with a weighted least-squares objective. The counts carry the
statistics of the whole corpus; the factorisation turns those statistics into
a dense table. Unlike word2vec, the training objective is not a prediction
task over sampled pairs: it is one weighted least-squares problem over the
whole co-occurrence matrix. The two factor matrices are the analogue of
word2vec's input and output tables, but the output table survives only as the
second term of the final sum.

This atom implements three variants behind one `GloVe` class. `glove` is the
published objective with distance-weighted counts, the \(f(x)\) weighting and
AdaGrad. `glove_tfidf` keeps the objective but multiplies each pair's weight
by the geometric mean of the two words' inverse document frequencies, a
hybrid that stops ubiquitous words from dominating a small corpus.
`cooccurrence` skips gradient training and factorises the PPMI matrix with a
truncated SVD; it is the count-based baseline that GloVe's weighting softens.

The demo builds a 30-document, 25-word synthetic corpus with three topics. It
checks the co-occurrence counts on a three-token sentence, the weighting
function, the IDF formula, the loss at a known parameter setting, all four
analytic gradients against finite differences, the loss trajectory of the two
trained variants, the topic geometry, the PPMI reconstruction, determinism,
and 28 malformed calls. It is deterministic: the only randomness is the seeded
initialisation.

## Intuition

Co-occurrence counts answer a simple question: how often does word \(j\)
appear near word \(i\)? The answer is noisy for a single sentence and stable
over a corpus. The distributional hypothesis says that this stability is
meaning: words used in similar contexts have similar vectors. GloVe takes the
hypothesis literally and asks the vectors to reproduce the counts.

Raw counts are the wrong scale. The useful quantity is a ratio of
probabilities. Consider the words "ice" and "steam" and four probe words. The
following numbers are from the GloVe paper:

| probe \(k\) | \(P(k\mid\text{ice})\) | \(P(k\mid\text{steam})\) | ratio |
|:--|--:|--:|--:|
| solid | \(1.9\times10^{-4}\) | \(2.2\times10^{-5}\) | 8.9 |
| gas | \(6.6\times10^{-5}\) | \(7.8\times10^{-4}\) | 0.085 |
| water | \(3.0\times10^{-3}\) | \(2.2\times10^{-3}\) | 1.36 |
| fashion | \(1.7\times10^{-5}\) | \(1.8\times10^{-5}\) | 0.96 |

"Solid" is much more likely near ice than near steam; "gas" is the reverse;
"water" is common near both; "fashion" is irrelevant to both. The ratio is
near one exactly when the probe does not distinguish the two words, and far
from one when it does. A vector representation should preserve that
distinction.

A ratio becomes a difference after a logarithm:

$$
\log\frac{P(k\mid i)}{P(k\mid j)}
= \log P(k\mid i) - \log P(k\mid j).
\qquad (1)$$

If each log probability is a dot product, the ratio is a difference of dot
products, and the probe with the largest projection difference is the most
discriminative one. This is why word vectors support analogies approximately:
the linear structure in the vectors mirrors the linear structure of log
ratios.

Why least squares rather than exact factorisation? The matrix is large,
sparse and noisy. Exact factorisation would memorise every count, including
the singleton pairs that are mostly chance. The weighted objective spends its
capacity on counts that are reliable, and the weighting function caps the
influence of the very frequent pairs. The result is a low-rank summary that
shares evidence across words: a pair seen rarely borrows structure from words
with similar contexts.

The relation to word2vec is direct. Levy and Goldberg showed that skip-gram
with negative sampling implicitly factorises a shifted pointwise mutual
information matrix. GloVe makes that factorisation explicit: the target is
\(\log X_{ij}\), the weight is \(f(X_{ij})\), and the biases absorb the
marginal frequencies. Much of the difference between the two families is in
the estimator — sampled prediction versus weighted least squares — rather
than in the statistics they use.

## Variants

- **`glove`** — the published objective. Counts are distance-weighted inside
  a symmetric window, the loss is weighted least squares, and AdaGrad sets a
  per-parameter step from the accumulated squared gradient. Pick this when
  the corpus is large enough that the counts are meaningful and you want the
  standard recipe.
- **`glove_tfidf`** — the same objective with a different pair weight. Each
  weight is multiplied by the geometric mean of the two words' smoothed
  inverse document frequencies, divided by the mean IDF. Words such as "the"
  appear in almost every document and therefore in a large share of pairs;
  without the correction their residuals dominate the loss and the vectors
  mostly encode frequency. The geometric mean keeps the weight symmetric. This
  is a hybrid, not a paper variant, but it is the right default for small
  corpora with function words. In the demo it widens the within-minus-across
  topic gap from 0.79 to 0.90.
- **`cooccurrence`** — no gradient training. The code computes the positive
  part of pointwise mutual information and keeps the top `dim` singular
  components. It is the classical count-based embedding, and it is useful as
  a baseline: if GloVe does not beat it on a task, the extra machinery is not
  earning its keep. It is also exactly deterministic apart from the sign
  convention, which the code fixes.

All three variants share the same vocabulary, the same co-occurrence matrix
and the same inspection API. `glove` and `glove_tfidf` share the training loop
and differ only in `weights_`; `cooccurrence` replaces the loop with an SVD.

## Derivation

### Co-occurrence counts

Let \(D\) be the corpus, \(d_p\) the token at position \(p\) of document \(d\),
and \(w\) the window radius. The count of word \(j\) in the context of word
\(i\) is

$$
X_{ij}
= \sum_{d\in D}\ \sum_{p:\,d_p=i}\ \sum_{q:\,0<|q-p|\le w}
\frac{1}{|q-p|}.
\qquad (2)$$

Each occurrence of \(i\) looks left and right up to \(w\) positions. A context
at distance one contributes 1, at distance two contributes \(1/2\), and so on.
The \(1/|q-p|\) factor is GloVe's choice: nearer words are more informative,
but a distant word is not ignored. The demo's three-token sentence with
\(w=2\) gives counts 1 for the adjacent pairs and \(1/2\) for the pair at
distance two.

Because the window is symmetric, every pair \((p,q)\) contributes to
\(X_{ij}\) and to \(X_{ji}\) with the same weight, so \(X=X^\top\). The
published model allows a directional window, in which case the matrix need
not be symmetric; this implementation uses the symmetric form because it makes
the factorisation and the PPMI baseline easier to compare. The demo asserts
the symmetry directly.

Only nonzero entries enter the loss. A zero count has no defined logarithm
and carries no evidence that the two words are unrelated; it only means the
corpus did not show them together. This is a deliberate omission, and it is
also a failure mode: the objective leaves the dot product of an unobserved
pair unconstrained.

### From ratios to a log-bilinear model

Start with the bias-free idealisation, which asks the vectors to reproduce
the conditional probabilities:

$$
w_i^\top \tilde w_j = \log P(j\mid i) = \log X_{ij} - \log X_i.
\qquad (3)$$

Subtracting the equation for \((i,l)\) from the equation for \((i,k)\)
cancels the row marginal:

$$
w_i^\top(\tilde w_k-\tilde w_l)
= \log\frac{P(k\mid i)}{P(l\mid i)}
= \log\frac{X_{ik}}{X_{il}}.
\qquad (4)$$

Subtracting the equation for \((j,k)\) from the equation for \((i,k)\) gives
the ratio of ratios:

$$
(w_i-w_j)^\top \tilde w_k
= \log\frac{P(k\mid i)}{P(k\mid j)}
= \log\frac{X_{ik}\,X_j}{X_{jk}\,X_i}.
\qquad (5)$$

The right side is the log of the quantity in the ice/steam table. Vectors that
satisfy it place "solid" on one side of the ice–steam axis and "gas" on the
other. Note that the raw count ratio \(X_{ik}/X_{jk}\) is not enough here:
the two row marginals \(X_i\) and \(X_j\) are part of the comparison, so the
model needs a row-dependent term as well as the vectors.

The row marginal \(\log X_i\) is a per-word constant, so a bias \(b_i\) can
absorb it. A second bias \(\tilde b_j\) makes the model symmetric and gives
\(w_i^\top\tilde w_j+b_i+\tilde b_j\approx\log X_{ij}\). With both biases
the identities (4) and (5) become approximate: the bias terms carry the
marginals, and they do not cancel exactly across every pair. The fitted
geometry still separates the topics in the demo, but the identities should be
read as motivation, not as exact consequences of the trained model.

In practice (3) cannot hold exactly for a low-dimensional embedding. The
objective measures the residual, and the next section makes the residual the
thing being minimised.

### The weighted least-squares objective

Collect the parameters into \(W\in R^{V\times d}\), \(\tilde W\in
R^{V\times d}\), \(b\in R^V\) and \(\tilde b\in R^V\). The loss is

$$
J
= \sum_{i,j:\,X_{ij}>0} f(X_{ij})
\left(w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij}\right)^2.
\qquad (6)$$

The sum runs over observed pairs only. A model with \(d\ge V\) could drive
each residual to zero; the interesting regime is \(d\ll V\), where the
factorisation must share directions across words.

The weighting function is

$$
f(x)
= \min\left(1,\left(\frac{x}{x_{\max}}\right)^{\alpha}\right),
\qquad \alpha=\frac{3}{4}.
\qquad (7)$$

The paper uses \(x_{\max}=100\) and \(\alpha=0.75\); the demo uses
\(x_{\max}=10\) because its counts are small. For \(x\ge x_{\max}\) the weight
is one, so a very frequent pair cannot dominate the loss by sheer count. For
small \(x\) the weight falls as \(x^{3/4}\), which downweights the noisy
singleton pairs without deleting them. The value \(f(0)=0\) is a convention;
zero entries are excluded before \(f\) is evaluated.

### Gradients

Write \(r_{ij}=w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij}\) and
\(g_{ij}=2f(X_{ij})r_{ij}\). Differentiating (6) gives

$$
\frac{\partial J}{\partial w_i}=\sum_{j}g_{ij}\tilde w_j,
\qquad
\frac{\partial J}{\partial \tilde w_j}=\sum_{i}g_{ij}w_i,
\qquad
\frac{\partial J}{\partial b_i}=\sum_{j}g_{ij},
\qquad
\frac{\partial J}{\partial \tilde b_j}=\sum_{i}g_{ij}.
\qquad (8)$$

Every observed pair contributes one \(g_{ij}\) to four places. The sums are
scatter-adds: several pairs share a row or a column, and their contributions
must be accumulated, not overwritten. This is the line that a naive
implementation gets wrong by assigning instead of adding. The demo checks all
four gradients on a three-word corpus; the worst error is \(5.2\times10^{-10}\)
over 24 entries.

### AdaGrad

The optimiser is AdaGrad, the same one used in the paper:

$$
h_t=h_{t-1}+g_t^2,
\qquad
\theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{h_t+\epsilon}}\,g_t.
\qquad (9)$$

Each parameter has its own accumulator \(h\). A coordinate that has received
large gradients gets a smaller effective step; a coordinate that has barely
moved gets a larger one. This matters for embeddings because rare words have
sparse, large gradients and frequent words have dense, small ones. The
accumulator is never reset, so the effective learning rate decays over epochs.
The demo's \(1/\sqrt{h+10^{-12}}\) is the same rule with a guard against
division by zero.

The published implementation samples nonzero pairs and updates after each
one. This implementation is full-batch: it sums all pairs, then updates once
per epoch. On a 144-pair corpus the difference is negligible, and the
full-batch gradient is easier to check. On a real corpus, full-batch would be
too slow and too memory-hungry; the sampled form is the one to use.

### The TF-IDF weighting

The smoothed inverse document frequency of word \(j\) is

$$
\mathrm{idf}_j
= \log\frac{1+N}{1+df_j}+1,
\qquad (10)$$

where \(N\) is the number of documents and \(df_j\) is the number of documents
containing \(j\). The \(+1\) in the numerator and denominator is the usual
smoothing: it keeps the IDF finite when a word appears in every document. A
word in every document has \(\mathrm{idf}=1\); a word in one of thirty
documents has \(\mathrm{idf}=\log(31/2)+1\approx3.74\).

The variant replaces \(f(X_{ij})\) in (6) by

$$
f_{ij}
= f(X_{ij})\,
\frac{\sqrt{\mathrm{idf}_i\,\mathrm{idf}_j}}
{\overline{\mathrm{idf}}},
\qquad (11)$$

where \(\overline{\mathrm{idf}}\) is the mean over the vocabulary. The
geometric mean is symmetric in \(i\) and \(j\), so the weight does not depend
on which word is the centre. Dividing by the mean keeps the overall scale of
the loss comparable to the base variant. In the demo, the mean weight of a
pair touching "the" is 0.36 of the mean weight of a pair touching "cat", which
is the intended effect: the model still sees "the", but it no longer spends
most of its capacity reproducing "the".

This is not a published GloVe variant. It is a principled hybrid: here
\(X_{ij}\) plays the role of the term frequency and \(\mathrm{idf}_j\) the
role of the inverse document frequency, so the weight is a tf-idf weighting
applied to co-occurrence pairs rather than to a term-document matrix. IDF is
the standard remedy for the same problem in tf-idf, and the geometric mean is
the natural symmetric extension to a pair weight.

### PPMI and truncated SVD

The count-based baseline starts from pointwise mutual information. With
\(X_{\cdot\cdot}=\sum_{ij}X_{ij}\), \(X_{i\cdot}=\sum_j X_{ij}\) and
\(X_{\cdot j}=\sum_i X_{ij}\),

$$
\mathrm{PPMI}_{ij}
= \max\left(0,\,
\log\frac{X_{ij}\,X_{\cdot\cdot}}{X_{i\cdot}\,X_{\cdot j}}
\right).
\qquad (12)$$

PMI compares the observed count with the count expected if \(i\) and \(j\)
were independent. A positive value means the pair appears more often than
chance; a negative value means less often. The positive part is used because
negative PMI is unreliable when counts are sparse, and because the embedding
only needs the association directions. Zero counts get zero, and the diagonal
is zero because a token is not its own context in this corpus.

The matrix \(M=\mathrm{PPMI}(X)\) is symmetric and nonnegative. Its truncated
singular value decomposition is

$$
M\approx U_k\Sigma_k V_k^\top,
\qquad
E=U_k\Sigma_k^{1/2},
\qquad (13)$$

and the rows of \(E\) are the embeddings. Because \(M\) is symmetric,
\(V_k\approx U_k\), so \(EE^\top\approx M\): the dot product of two rows
approximates their PPMI. The square root distributes the singular values
evenly between the two factors, which is the standard choice when only one
side is kept.

The truncation is lossy. In the demo the top eight components capture 63% of
the squared Frobenius energy, and the relative reconstruction error is 0.61;
the spectrum is nearly flat because 25 words with three distinct context
distributions span many directions. The cosine geometry still separates the
topics because the within-topic directions survive, but the residual is a
reminder that a rank-8 summary of a 25-word matrix is not a compression
miracle.

The SVD is defined up to a sign flip per component: if \((u,s,v)\) is a
solution, so is \((-u,s,-v)\). The code fixes the sign by making the largest
absolute loading in each component positive. Without that step, two runs on
the same matrix could return embeddings that are mirror images, and a
nearest-neighbour comparison across runs would be meaningless.

### The final embedding

The trained model keeps

$$
e_i=w_i+\tilde w_i.
\qquad (14)$$

The input and output vectors estimate the same word's position from two roles,
so summing them averages the estimates. Concatenation would double the
dimension and preserve the role distinction, but the role distinction is an
artefact of the factorisation, not a property of the word. The biases
\(b_i\) and \(\tilde b_i\) are also discarded: they absorb marginal frequency,
which is not part of the semantic vector. The demo's cosine inspection uses
\(e_i\), not \(w_i\) alone.

## Code walkthrough

### Validation and co-occurrence counts

`fit` starts with `_check_docs`, which rejects a bare string, non-list
documents, non-string tokens and empty tokens. A bare string is the common
mistake: iterating it gives characters, and every character becomes a word.

```python
def _check_docs(docs) -> list:
    """Validate a corpus of token lists and return plain Python lists."""
    if not isinstance(docs, (list, tuple)):
        raise ValueError("docs must be a list of token lists")
    if not docs:
        raise ValueError("docs must contain at least one document")
    out = []
    for doc in docs:
        if not isinstance(doc, (list, tuple)):
            raise ValueError("each document must be a list of tokens")
        row = []
        for token in doc:
            if not isinstance(token, str):
                raise ValueError("tokens must be strings")
            if token == "":
                raise ValueError("tokens must be non-empty")
            row.append(token)
        out.append(row)
    return out
```

`_cooccurrence` is where raw text becomes counts. It maps each token to its
vocabulary index, then walks every position and every offset up to the window:

```python
    counts = np.zeros((len(vocab), len(vocab)))
    for doc in docs:
        ids = [vocab[token] for token in doc]
        for position, centre in enumerate(ids):
            for offset in range(1, window + 1):
                right = position + offset
                if right < len(ids):
                    counts[centre, ids[right]] += 1.0 / offset
                left = position - offset
                if left >= 0:
                    counts[centre, ids[left]] += 1.0 / offset
    return counts
```

The left and right branches are separate because the window is centred on the
token. The `1.0 / offset` is equation (2). The matrix is symmetric because
each ordered pair is visited from both ends; there is no need to symmetrise
afterwards. An implementation that only looks right would produce a
triangular matrix and a different objective.

`_weight` is equation (7), vectorised over all observed counts:

```python
def _weight(counts: np.ndarray, x_max: float, alpha: float) -> np.ndarray:
    """GloVe's weighting function f(x), elementwise on positive counts."""
    scaled = np.minimum(1.0, (counts / x_max) ** alpha)
    return np.where(counts > 0.0, scaled, 0.0)
```

The `np.where` is redundant for the training path, which passes only positive
counts, but it makes the helper safe to call on a full matrix. The demo uses
that property to check \(f(0)=0\).

### Building the vocabulary and the IDF table

The first half of `fit` builds a sorted vocabulary, counts document frequency
and computes the smoothed IDF. Sorting makes the row order reproducible and
gives `most_similar` a stable tie-break.

```python
        docs = _check_docs(docs)
        words = sorted({token for doc in docs for token in doc})
        if len(words) < 2:
            raise ValueError("glove needs at least two distinct words")
        self.words_ = words
        self.vocabulary_ = {word: i for i, word in enumerate(words)}
        self.n_words_ = len(words)

        n_docs = len(docs)
        seen = np.zeros(self.n_words_)
        for doc in docs:
            for token in set(doc):
                seen[self.vocabulary_[token]] += 1.0
        self.document_frequency_ = seen
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + seen)) + 1.0
```

The inner `set(doc)` is the document-frequency definition: a word counts once
per document no matter how often it appears. Using the token count instead
would turn IDF into a frequency weight and make the variant far more
aggressive than intended. The vocabulary must contain at least two words
because a one-word corpus has no pairs and no factorisation to learn.

The branch that follows separates the two trained variants from the SVD
baseline:

```python
        counts = _cooccurrence(docs, self.vocabulary_, self.window)
        if counts.sum() == 0.0:
            raise ValueError("corpus has no co-occurring pairs")
        self.cooccurrence_ = counts
        self.loss_ = []

        if self.variant == "cooccurrence":
            if self.dim > self.n_words_:
                raise ValueError("dim must not exceed the vocabulary size")
            self.vectors_ = _ppmi_svd(counts, self.dim)
            return self
```

A corpus of single-token documents passes `_check_docs` but has no pairs; the
sum check turns that into a clear error instead of an all-zero SVD. The
`cooccurrence` branch returns early, so the training attributes `rows_`,
`cols_`, `targets_` and `weights_` stay `None`. The inspection API only reads
`vectors_`, so that is safe, and the demo's `_objective` checks use a `glove`
model.

### Targets, weights and the training loop

For the trained variants, the nonzero entries become four parallel arrays:
row indices, column indices, log counts and weights. The TF-IDF variant
rescales only the weights.

```python
        rows, cols = np.nonzero(counts)
        observed = counts[rows, cols]
        targets = np.log(observed)
        weights = _weight(observed, self.x_max, self.alpha)
        if self.variant == "glove_tfidf":
            scale = np.sqrt(self.idf_[rows] * self.idf_[cols])
            weights = weights * scale / float(self.idf_.mean())
        self.rows_ = rows
        self.cols_ = cols
        self.targets_ = targets
        self.weights_ = weights
```

`np.nonzero` returns the coordinates in row-major order, which is
deterministic. The targets are \(\log X_{ij}\), not \(X_{ij}\): the model is
linear in log space, and using raw counts would make the loss dominated by the
largest pairs even after the \(f\) cap. The scale in the TF-IDF branch is
equation (11); dividing by the mean keeps the first loss values of the two
trained variants within a few percent of each other, as the demo output shows.

The training loop initialises both matrices uniformly in
\([-0.5/d,0.5/d]\), keeps four AdaGrad accumulators and updates every
parameter once per epoch:

```python
        rng = np.random.default_rng(self.seed)
        scale = 0.5 / self.dim
        w = rng.uniform(-scale, scale, (self.n_words_, self.dim))
        wt = rng.uniform(-scale, scale, (self.n_words_, self.dim))
        b = np.zeros(self.n_words_)
        bt = np.zeros(self.n_words_)
        history = [np.zeros_like(w), np.zeros_like(wt),
                   np.zeros_like(b), np.zeros_like(bt)]
        for _ in range(self.epochs):
            loss, grads = self._objective(w, wt, b, bt)
            self.loss_.append(loss)
            params = (w, wt, b, bt)
            updates = (grads["w"], grads["wt"], grads["b"], grads["bt"])
            for index, (param, grad) in enumerate(
                    zip(params, updates, strict=True)):
                history[index] += grad * grad
                param -= self.learning_rate * grad / np.sqrt(
                    history[index] + 1e-12)
        self.vectors_ = w + wt
```

The `param -= ...` line is in-place on the array object, which is why the
tuple of references works: `params` and `updates` are not copies. The
accumulators are separate arrays with the same shapes as the parameters.
Initialising \(b\) and \(\tilde b\) to zero is safe because the biases receive
gradients from the first step. Initialising both embedding matrices to zero
would not be safe: the gradient for \(w\) is proportional to \(\tilde w\) and
vice versa, so both would stay zero and only the biases would fit. That is why
the two matrices are random, and why the final `w + wt` is equation (14).

### The vectorised objective

`_objective` computes all four gradients in one pass over the observed pairs:

```python
        rows, cols = self.rows_, self.cols_
        prediction = (np.einsum("ij,ij->i", w[rows], wt[cols])
                      + b[rows] + bt[cols])
        residual = prediction - self.targets_
        loss = float(np.sum(self.weights_ * residual * residual))
        scaled = 2.0 * self.weights_ * residual
        grad_w = np.zeros_like(w)
        grad_wt = np.zeros_like(wt)
        np.add.at(grad_w, rows, scaled[:, None] * wt[cols])
        np.add.at(grad_wt, cols, scaled[:, None] * w[rows])
        grad_b = np.zeros_like(b)
        grad_bt = np.zeros_like(bt)
        np.add.at(grad_b, rows, scaled)
        np.add.at(grad_bt, cols, scaled)
        return loss, {"w": grad_w, "wt": grad_wt, "b": grad_b, "bt": grad_bt}
```

`np.einsum("ij,ij->i", a, b)` is the row-wise dot product: it multiplies
corresponding entries and sums the second axis, giving one score per pair.
The `scaled` array is \(g_{ij}\) from equation (8), including the factor two
from differentiating a square. `np.add.at` is the scatter-add that equation
(8) requires: when several pairs share row \(i\), their contributions are
summed. Replacing it with `grad_w[rows] += ...` would silently keep only one
of the duplicate contributions, because advanced indexing with repeated
indices does not accumulate. That is the single most common bug in a
hand-written GloVe.

### PPMI and the SVD baseline

`_ppmi` computes equation (12) for the whole matrix. The `errstate` suppresses
the divide-by-zero warning for zero counts; the `np.where` then sets those
entries to zero before the maximum.

```python
def _ppmi(counts: np.ndarray) -> np.ndarray:
    """Positive pointwise mutual information of a count matrix."""
    total = counts.sum()
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((counts * total) / (row * col))
    pmi = np.where(counts > 0.0, pmi, 0.0)
    return np.maximum(pmi, 0.0)
```

The outer product of marginals is the independence model. Because the matrix
is symmetric, `row` and `col` are equal, but the code keeps both so the helper
is correct for a rectangular count matrix as well. The `keepdims=True` is
essential: without it, broadcasting would divide by a shape-`(V,)` vector and
align it with the wrong axis.

`_ppmi_svd` truncates and fixes the signs:

```python
    matrix = _ppmi(counts)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    u = u[:, :dim]
    s = s[:dim]
    for component in range(u.shape[1]):
        pivot = int(np.argmax(np.abs(u[:, component])))
        if u[pivot, component] < 0.0:
            u[:, component] *= -1.0
    return u * np.sqrt(s)
```

`full_matrices=False` skips the null-space columns that would be discarded
anyway. For this square matrix it returns \(U\) of shape \(V\times V\), a
length-\(V\) vector of singular values and a \(V\times V\) right factor; the
slices keep the first `dim` components. The sign loop uses the largest
absolute loading as the pivot; flipping a component when the pivot is negative
makes the representation canonical. Flipping \(U\) alone is enough here
because only \(U\) is kept; in a two-sided factorisation both factors must
flip together.

### Similarity and nearest neighbours

The inspection API is deliberately small: a vector lookup, a cosine, and a
ranking. `similarity` delegates to `_cosine`, which returns zero for a zero
vector instead of dividing by zero. An isolated word can have a zero row in
the PPMI baseline, so this is a real case, not a defensive nicety.

```python
    def similarity(self, word_a: str, word_b: str) -> float:
        """Cosine similarity between two word vectors."""
        if self.vectors_ is None:
            raise ValueError("call fit before similarity")
        return _cosine(self.vector(word_a), self.vector(word_b))
```

`most_similar` ranks the whole table, sets the query's own score to
\(-\infty\), and takes the top `k`:

```python
        query = self.vector(word)
        norms = np.linalg.norm(self.vectors_, axis=1)
        denominator = norms * float(np.linalg.norm(query))
        scores = np.divide(self.vectors_ @ query, denominator,
                           out=np.zeros(self.n_words_, dtype=float),
                           where=denominator > 0.0)
        scores[self.vocabulary_[word]] = -np.inf
        order = np.argsort(-scores, kind="stable")[:int(k)]
        return [(self.words_[i], float(scores[i])) for i in order]
```

The `where=` argument is what prevents a zero row from producing `nan`; the
`out=` array supplies zeros in those positions. `np.argsort(..., kind="stable")`
breaks ties by vocabulary order, so the output is reproducible. Sorting the
negated scores is equivalent to sorting the scores descending and avoids a
separate reversal. The `-np.inf` self-score cannot be returned because `k` is
validated to be at most \(V-1\).

## Complexity

Let \(V\) be the vocabulary size, \(N\) the number of tokens, \(w\) the window
radius, \(P\) the number of nonzero co-occurrence pairs, \(d\) the embedding
dimension and \(E\) the number of epochs. The count matrix is dense in this
implementation, so its memory is \(O(V^2)\); the trained variants add
\(O(Vd)\) parameters and \(O(Vd+P)\) working memory.

- Co-occurrence construction: each token visits at most \(2w\) positions, so
  \(O(Nw)\) time and \(O(V^2)\) memory. With \(V=25\) and \(N=240\), the demo
  visits at most 960 contexts.
- One GloVe epoch: \(P\) dot products of length \(d\), hence \(O(Pd)\) time,
  plus the four scatter-adds. With \(P=144\), \(d=8\) and \(E=250\), the
  demo does about \(2.9\times10^{5}\) multiply-adds, which is why it finishes
  quickly.
- AdaGrad: one accumulator and one division per parameter per epoch, \(O(Vd)\)
  extra time and memory.
- PPMI: \(O(V^2)\) time and memory. The dense SVD is \(O(V^3)\) time and
  \(O(V^2)\) memory with LAPACK; a truncated solver can reduce the time to
  \(O(V^2d)\) per iteration. The demo's \(25\times25\) SVD is negligible.
- The score vector in `most_similar` has length \(V\); computing it is
  \(O(Vd)\) time.

The dominant term in a real run is \(Pd\), not \(V^2\), because the count
matrix is sparse: a vocabulary of \(4\times10^{5}\) words has \(1.6\times
10^{11}\) possible pairs, but a corpus of \(10^{9}\) tokens has at most
\(2wN\) observed pairs. Storing the dense matrix would be impossible; a
production implementation stores the nonzero triples and samples them. The
demo uses a dense matrix because \(25^2=625\) entries fit in a glance.

## Failure modes

**Frequency masquerading as meaning.** A word such as "the" co-occurs with
almost everything. The \(f\) cap limits any single pair's weight, but it does
not remove the word from the objective, and the first principal directions of
the count matrix often encode frequency rather than semantics. The diagnostic
is to inspect the nearest neighbours of the most frequent words: if they look
like an arbitrary sample of the vocabulary, the model is fitting frequency.
The fixes are the `glove_tfidf` variant, a stop-word list, or a larger corpus
where the topical counts overwhelm the function-word counts.

**Rare pairs are noise.** A pair seen once has target \(\log 1=0\), while a
pair seen a hundred times has target \(\log 100\approx4.6\). The targets are
far apart, but the count of one is a poor estimate of the true association.
The \(f\) weight is small for such a pair, not zero, so a single accidental
adjacency can still move a vector on a small corpus. The diagnostic is to hold
out pairs and compare the reconstruction error on medium-count pairs with the
training error; if the gap is large, the model is memorising. More data, a
minimum-count filter before building the matrix, or a stronger weight floor
are the remedies.

**Unobserved pairs are unconstrained.** The loss ignores \(X_{ij}=0\), so the
dot product of two words that never co-occur is free to be large. Cosine
similarity can therefore rank an unrelated pair highly, especially in a
low-dimensional fit. The diagnostic is to compare the cosine with the
co-occurrence support: a high cosine and a zero count is a red flag. The
`cooccurrence` baseline has the same issue, because PPMI also sets zero counts
to zero. Do not read a similarity as evidence of a relation the corpus never
showed.

**Overfitting a small vocabulary.** With \(d\) close to \(V\), the model can
drive the training loss to zero and still have arbitrary geometry. The demo's
\(d=8\), \(V=25\), \(P=144\) keeps the loss at 0.047 rather than zero, which
is a healthy sign, but a smaller corpus or a larger \(d\) would not. The
diagnostic is a held-out-pair loss and a nearest-neighbour stability check
across seeds. Use \(d\ll V\), more documents, or the SVD baseline.

**Sign ambiguity in the SVD.** Singular vectors are defined up to a sign. If
the sign is not fixed, two fits on the same matrix can return embeddings that
are mirror images, and a downstream classifier trained on one is not
interchangeable with the other. The diagnostic is to refit and compare; the
fix is the canonical sign loop in `_ppmi_svd`. GloVe's random initialisation
has an analogous non-identifiability: different seeds can land in different
factorisations of the same matrix, so compare similarities rather than raw
coordinates.

**A symmetric window erases direction.** "Cat chases dog" and "dog chases
cat" contribute the same counts. The resulting vectors capture topical
relatedness but not argument order. For syntax-sensitive tasks, use a
directional window, dependency-based contexts, or a contextual model. The
diagnostic is a task that depends on order, such as subject/object
classification; if the representation cannot distinguish the two, the window
is the cause.

**AdaGrad with a full batch.** The full-batch gradient sums over all \(P\)
pairs rather than one, so its scale is much larger than a single-pair
gradient, and a learning rate tuned for sampled updates can diverge here. The
accumulator also never resets, so a late spike in the loss leaves a permanent
mark on the step size. The diagnostic is the loss curve: it should fall
quickly and then flatten. The demo's curve goes from 189.69 to 0.047 in 250
epochs; a curve that oscillates or grows needs a smaller learning rate or
gradient clipping.

## Applications

**Static word embeddings.** GloVe is a standard baseline for semantic
similarity, word analogy and intrinsic evaluation. It is cheap to train on a
corpus of a few hundred million tokens and produces vectors that transfer to
downstream classifiers. The `glove` variant is the one to cite; the other two
are for small-corpus experiments and ablations.

**Initialisation and features.** The vectors are a useful initialisation for
a task-specific embedding layer, and an average of word vectors is a strong
bag-of-words baseline for text classification. The average loses word order;
that is acceptable when the task is topical and not when it is syntactic.

**Recommendation and graphs.** The same objective applies to any co-occurrence
matrix. Users and items, nodes and their neighbours, or products and their
co-purchases can be factorised with the same weighted least squares. The
`cooccurrence` variant is often enough for a small graph; the trained variants
help when the graph is large and noisy. Chapter 17's item-item collaborative
filtering is the recommendation-specific counterpart.

**Distributional semantics and bias probing.** The geometry of the vectors
reflects the corpus, including its stereotypes. GloVe is a common substrate
for measuring gender and ethnic bias in embeddings, and for studying semantic
change across historical corpora. The method is descriptive: a direction in
the vector space is not a causal claim about language.

**Where it is a trap.** Do not train GloVe on a few thousand tokens and expect
meaningful neighbours; the counts are too sparse. Do not use it for sentence
similarity without a pooling and normalisation step; the atom's vectors are
per word. Do not compare raw dot products across corpora; the scale depends on
the corpus size and the training schedule. Cosine on a fixed vocabulary is the
safer comparison.

## References

- Pennington, Socher and Manning (2014), "GloVe: Global Vectors for Word
  Representation", EMNLP. The objective, the weighting function and the
  ice/steam table.
- Levy and Goldberg (2014), "Neural Word Embedding as Implicit Matrix
  Factorization", NeurIPS. Shows that skip-gram with negative sampling
  factorises a shifted PMI matrix.
- Levy, Goldberg and Dagan (2015), "Improving Distributional Similarity with
  Lessons Learned from Word Embeddings", TACL. The systematic comparison of
  count-based and prediction-based embeddings.
- Church and Hanks (1990), "Word Association Norms, Mutual Information, and
  Lexicography", Computational Linguistics. The origin of PMI for word
  association.
- Bullinaria and Levy (2007), "Extracting Semantic Representations from Word
  Co-occurrence Statistics: A Computational Study", Behavior Research
  Methods. The PPMI and SVD baseline in detail.
- Deerwester, Dumais, Furnas, Landauer and Harshman (1990), "Indexing by
  Latent Semantic Analysis", JASIS. The SVD-of-counts ancestor.
