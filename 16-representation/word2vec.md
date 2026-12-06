# word2vec — predict the neighbours, keep the centre

word2vec learns a vector per word by training the word to predict its
neighbours. The prediction task is a throwaway: the useful object is the input
weight matrix, whose rows are the embeddings. Everything else — the output
matrix, the negative samples, the Huffman tree — exists to make that training
objective cheap enough to run on a large corpus.

This atom implements six variants. Skip-gram and CBOW are the two architectures
with a full softmax over the vocabulary. Negative sampling replaces the softmax
with logistic decisions against sampled noise. Hierarchical softmax replaces it
with a path of binary decisions in a Huffman tree. Subsampling drops frequent
tokens before training. `sg_negative` combines negative sampling with
subsampling, which is the recipe from the second word2vec paper.

The demo trains on a synthetic two-topic corpus, twelve sentences per topic. It
checks the softmax, the subsampling formula, finite-difference gradients for
four objectives, the fact that the hierarchical probabilities sum to one, the
loss decrease of all six variants, the topic geometry of the learned vectors,
and 25 malformed calls. It is deterministic: the only randomness is a seeded
`numpy` generator.

## Intuition

The distributional hypothesis says that words which appear in similar contexts
have similar meanings. You do not need a definition of "cat" if you know that
it appears near "dog", "cow" and "horse" and never near "bus" or "train". The
prediction task turns that sentence into a training signal: given a word,
predict which words are likely to be nearby.

```text
        sentence:  the  cat  sat  on  the  mat
                        |    |    |    |
       centre "cat" ->  [dog? cow? sat? ...]   skip-gram predicts each
                        ^
                        |
       contexts "sat", "on" -> [cat?]          CBOW predicts the centre
                        |
                  input matrix V  (kept)
                        |
                  output matrix U (discarded)
```

Two matrices are needed because a word plays two roles. As a centre it is an
input vector \(v_w\); as a neighbour it is an output vector \(u_w\). Sharing one
matrix would make a word's score against itself \(\|v_w\|^2\), which is large
and would be reinforced by every training pair. Keeping the roles separate
breaks that symmetry. At the end, only the input matrix is used; the output
matrix is a scaffold.

The full softmax is the natural objective, and it is expensive: every update
touches all \(m\) words. Negative sampling avoids the normalisation by asking
a different question — is this pair real, or is it noise? — and training a
binary classifier to tell the difference. Hierarchical softmax keeps a proper
probability distribution but organises the vocabulary into a tree, so a word's
probability is a product of \(O(\log m)\) binary decisions. Subsampling attacks
a different cost: frequent words such as "the" appear in almost every window
and contribute little, so it drops them with a probability that rises with
frequency.

## Variants

- **`skipgram`** — full softmax, one context word at a time. The objective from
  the first word2vec paper. It is slower per epoch than CBOW and usually better
  for rare words because every occurrence of a rare word updates its vector
  separately.
- **`cbow`** — full softmax, centre predicted from the mean of its context
  vectors. It averages the context, so word order inside the window disappears.
  It is faster than skip-gram and a strong baseline on frequent words.
- **`negative_sampling`** — skip-gram with \(K\) noise words per positive pair,
  logistic loss, no subsampling. The standard SGNS objective without the
  preprocessing step.
- **`hierarchical_softmax`** — skip-gram with a Huffman tree. Each internal node
  stores a vector; the probability of a word is the product of the binary
  decisions on its root-to-leaf path.
- **`subsampling`** — skip-gram with full softmax after dropping frequent tokens
  with probability \(1-P_{\text{keep}}(w)\). The subsampling variant isolates
  the preprocessing effect.
- **`sg_negative`** — negative sampling plus subsampling, the full word2vec
  recipe from Mikolov et al. (2013b). This is the default.

All variants use the same vocabulary, the same window, the same input
initialisation, and constant-learning-rate SGD. The differences are the
objective and the preprocessing; the embedding table and the inspection API are
shared.

## Derivation

### The skip-gram softmax

Let \(m\) be the vocabulary size, \(d\) the embedding dimension, \(v_c\in R^d\)
the input vector of centre word \(c\), and \(u_w\in R^d\) the output vector of
word \(w\). The score of context word \(o\) given centre \(c\) is the bilinear
form \(u_o^\top v_c\), and the softmax turns scores into a distribution:

$$
p(o\mid c)
= \frac{\exp(u_o^\top v_c)}
{\sum_{w=1}^{m}\exp(u_w^\top v_c)}.
\\qquad (1)$$

For one observed pair the loss is \(-\log p(o\mid c)\). Writing
\(p\in R^m\) for the softmax vector and \(e_o\) for the one-hot vector at
\(o\), the gradients are

$$
\frac{\partial L}{\partial v_c}
= \sum_{w=1}^{m} p(w\mid c)\,u_w - u_o
= U^\top(p-e_o),
\\qquad (2)$$

$$
\frac{\partial L}{\partial u_w}
= \bigl(p(w\mid c) - \mathbf{1}[w=o]\bigr)\,v_c.
\\qquad (3)$$

Equation (2) is the average output vector under the model's prediction minus
the observed output vector. Equation (3) moves every output vector in
proportion to how surprised the model was by the observation. These are exactly
the two lines in `_softmax_pair`.

### CBOW

CBOW reverses the arrow. Given a context set \(C\), it averages the input
vectors and predicts the centre \(o\):

$$
h = \frac{1}{|C|}\sum_{c\in C} v_c,
\qquad
p(o\mid C) = \frac{\exp(u_o^\top h)}
{\sum_{w=1}^{m}\exp(u_w^\top h)}.
\\qquad (4)$$

The gradient with respect to \(h\) is again \(U^\top(p-e_o)\), and because
\(h\) is a mean, each context vector receives \(1/|C|\) of that gradient.
Averaging is what makes CBOW order-blind inside the window: the sentence
"dog bites man" and "man bites dog" produce the same context representation if
the window is the whole sentence.

### Negative sampling

The softmax denominator is the expensive part. Negative sampling replaces the
\(m\)-way classification with \(K+1\) binary decisions: the observed pair is
positive, and \(K\) sampled words are negative. With \(\sigma(x)=1/(1+e^{-x})\),
the loss is

$$
L
= -\log\sigma(u_o^\top v_c)
- \sum_{k=1}^{K}\log\sigma(-u_{n_k}^\top v_c).
\\qquad (5)$$

Let \(g_o=\sigma(u_o^\top v_c)-1\) and \(g_k=\sigma(u_{n_k}^\top v_c)\). The
gradients are

$$
\frac{\partial L}{\partial v_c}
= g_o\,u_o + \sum_{k=1}^{K} g_k\,u_{n_k},
\qquad
\frac{\partial L}{\partial u_o} = g_o\,v_c,
\qquad
\frac{\partial L}{\partial u_{n_k}} = g_k\,v_c.
\\qquad (6)$$

The positive term wants \(u_o^\top v_c\) large; the negative terms want each
\(u_{n_k}^\top v_c\) small. The logistic loss is a smooth surrogate for the
softmax, and it never computes the partition function.

Negatives are drawn from the unigram distribution raised to the \(3/4\) power:

$$
P_n(w)
= \frac{f(w)^{3/4}}{\sum_{w'=1}^{m} f(w')^{3/4}}.
\\qquad (7)$$

The exponent flattens the distribution: rare words are sampled more often than
their raw frequency would suggest, frequent words less often. The word2vec
papers report this as an empirical improvement; it is not derived from the
softmax. This implementation also removes the positive word from the sampling
distribution before drawing negatives, so the same word cannot be both the
target and its own negative in one update.

### Hierarchical softmax

A full binary tree over the vocabulary defines a distribution without a sum
over all words. Each internal node \(n\) has a vector \(u_n\), and each edge is
a binary decision. For a word \(o\), let its root-to-leaf path be
\((n_1,b_1),\dots,(n_L,b_L)\), where \(b_l\in\{0,1\}\) is the bit taken at
node \(n_l\). Then

$$
p(o\mid c)
= \prod_{l=1}^{L}
\sigma(u_{n_l}^\top v_c)^{b_l}
\bigl(1-\sigma(u_{n_l}^\top v_c)\bigr)^{1-b_l}.
\\qquad (8)$$

The loss is the sum of \(L\) binary cross-entropies:

$$
L
= -\sum_{l=1}^{L}
\left[
b_l\log\sigma(z_l) + (1-b_l)\log(1-\sigma(z_l))
\right],
\qquad z_l = u_{n_l}^\top v_c.
\\qquad (9)$$

Differentiating each term gives the same factor for every node on the path:

$$
\frac{\partial L}{\partial z_l} = \sigma(z_l)-b_l,
\qquad
\frac{\partial L}{\partial v_c}
= \sum_{l=1}^{L} \bigl(\sigma(z_l)-b_l\bigr)u_{n_l},
\qquad
\frac{\partial L}{\partial u_{n_l}}
= \bigl(\sigma(z_l)-b_l\bigr)v_c.
\\qquad (10)$$

The distribution sums to one because the tree is a full binary tree and each
internal node splits its probability mass into \(\sigma\) and \(1-\sigma\). The
demo checks that directly: it computes the probability of every leaf for one
input vector and asserts that the sum is one to \(10^{-12}\).

The tree is built by Huffman's algorithm: repeatedly merge the two least
frequent nodes. Frequent words therefore sit near the root and have short
paths, so the average number of binary decisions is small. For a vocabulary
with a very skewed frequency distribution the deepest path can still have
\(m-1\) edges; Huffman minimises the weighted average, not the worst case.

### Subsampling

Frequent words dominate the training pairs. The word2vec fix is to drop each
token occurrence with probability \(1-P_{\text{keep}}(w)\), where

$$
P_{\text{keep}}(w)
= \left(\sqrt{\frac{f(w)}{t}} + 1\right)\frac{t}{f(w)},
\\qquad (11)$$

clipped at one, and \(f(w)\) is the token frequency. For a word much rarer than
the threshold \(t\), the expression exceeds one and the word is always kept; for
a word much more frequent than \(t\), the keep probability falls roughly as
\(\sqrt{t/f}\), so the most frequent words are dropped often. The threshold is
corpus-dependent; the demo uses \(t=0.02\) because its corpus has only 120
tokens and the default \(10^{-3}\) would delete almost everything.

### SGD and the embedding table

Every variant minimises its loss by stochastic gradient descent on the observed
pairs:

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta L,
\\qquad (12)$$

where \(\theta\) collects the input rows, the output rows, and (for
hierarchical softmax) the internal-node rows. The implementation shuffles the
pairs once per epoch with the seeded generator, uses a constant learning rate,
and records the mean loss. There is no momentum, no weight decay, and no
learning-rate schedule: the atom is about the objective, not the optimiser.

Only the input matrix is kept. The output matrix is discarded after training
because the prediction task is not the product; the geometry of the input rows
is.

### Cosine similarity

The learned vectors are not normalised, and their lengths depend on frequency
and on the training path. The inspection API therefore ranks by cosine:

$$
\cos(v_a,v_b)
= \frac{v_a^\top v_b}{\|v_a\|\,\|v_b\|}.
\\qquad (13)$$

Cosine removes the radial component and compares directions. It is the usual
intrinsic evaluation for word embeddings, and it is also the reason
`most_similar` can return plausible neighbours from a model whose raw dot
products are dominated by vector length.

## Code walkthrough

### Corpus and numerical helpers

The input is already tokenised. `_check_sentences` enforces that shape, drops
empty sentences, and rejects a bare string, which would otherwise be iterated
into characters:

```python
def _check_sentences(sentences) -> list:
    """Validate a corpus of token lists and drop empty sentences."""
    if not isinstance(sentences, (list, tuple)):
        raise ValueError("sentences must be a non-empty list of token lists")
    if not sentences:
        raise ValueError("sentences must be a non-empty list of token lists")
    out = []
    for sentence in sentences:
        if not isinstance(sentence, (list, tuple)):
            raise ValueError("each sentence must be a list of tokens")
        row = []
        for token in sentence:
            if not isinstance(token, str):
                raise ValueError("tokens must be strings")
            if token == "":
                raise ValueError("tokens must be non-empty")
            row.append(token)
        if row:
            out.append(row)
    if not out:
        raise ValueError("sentences contain no tokens")
    return out
```

The two numerical primitives are a stable softmax and a stable sigmoid:

```python
def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a one-dimensional array."""
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def _sigmoid(x: float) -> float:
    """Overflow-safe logistic function for a scalar."""
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    exp = np.exp(x)
    return exp / (1.0 + exp)
```

Subtracting the maximum before exponentiating is the standard softmax guard:
the largest score becomes zero, so the largest exponential is one and the
others cannot overflow. The sigmoid has the same concern at both ends, so it
uses a different algebra for positive and negative inputs. The branch is not
micro-optimisation; `np.exp(1000)` is infinity, and an infinity in a gradient
destroys the run.

### Subsampling

`_keep_probability` is equation (11) in one line, and `_subsample` applies it
independently to every token:

```python
def _keep_probability(freq: float, threshold: float) -> float:
    """word2vec subsampling keep probability for one word frequency."""
    ratio = freq / threshold
    return min(1.0, (np.sqrt(ratio) + 1.0) * threshold / freq)


def _subsample(sentences, counts, threshold: float, rng) -> list:
    """Drop frequent tokens with the word2vec keep probability."""
    frequencies = counts / counts.sum()
    keep = np.array([_keep_probability(f, threshold) for f in frequencies])
    out = []
    for sentence in sentences:
        kept = [word for word in sentence if rng.random() < keep[word]]
        if kept:
            out.append(kept)
    return out
```

The clip matters for correctness, not just speed: without `min(1.0, ...)`, a
rare word would have a keep probability above one, and comparing
`rng.random() < keep` would still keep it, but the function would no longer be a
probability. Empty filtered sentences are dropped so the pair generator never
sees a sentence with no centre.

### The Huffman tree

`_huffman_tree` builds the tree and, more importantly, the path for each word.
The path is the list of `(internal_node, bit)` pairs that the loss needs, so the
training loop never traverses the tree:

```python
def _huffman_tree(counts: np.ndarray):
    """Build a deterministic Huffman tree over word frequencies.

    Leaves are word ids `0..V-1`; internal nodes are `V..2V-2`. Left edges
    carry bit 0 and right edges bit 1. Ties are broken by node id, so the
    tree is identical across runs.
    """
    n = len(counts)
    left = np.full(2 * n - 1, -1, dtype=int)
    right = np.full(2 * n - 1, -1, dtype=int)
    freq = np.zeros(2 * n - 1)
    freq[:n] = counts
    heap = [(float(counts[i]), i) for i in range(n)]
    heapq.heapify(heap)
    node = n
    while len(heap) > 1:
        f1, a = heapq.heappop(heap)
        f2, b = heapq.heappop(heap)
        left[node] = a
        right[node] = b
        freq[node] = f1 + f2
        heapq.heappush(heap, (freq[node], node))
        node += 1
    root = node - 1
    paths = [None] * n
    stack = [(root, [])]
    while stack:
        current, path = stack.pop()
        if current < n:
            paths[current] = path
        else:
            stack.append((left[current], path + [(current, 0)]))
            stack.append((right[current], path + [(current, 1)]))
    return root, paths, left, right
```

The heap entries are `(frequency, node_id)` tuples. Python compares the
frequency first and the id second, so equal frequencies are resolved by the
smaller id and the tree is reproducible. The traversal is iterative because a
recursive version would hit the recursion limit on a vocabulary with a very
skewed frequency distribution.

### Pairs and examples

Skip-gram and CBOW need different training data. Skip-gram emits one
(centre, context) pair per position and offset; CBOW emits one (centre,
context-list) example per position:

```python
def _skipgram_pairs(sentences, window: int) -> list:
    """All (center, context) pairs inside a sliding window."""
    pairs = []
    for sentence in sentences:
        for i, center in enumerate(sentence):
            low = max(0, i - window)
            high = min(len(sentence), i + window + 1)
            for j in range(low, high):
                if j != i:
                    pairs.append((center, sentence[j]))
    return pairs


def _cbow_examples(sentences, window: int) -> list:
    """All (center, context list) examples for CBOW."""
    examples = []
    for sentence in sentences:
        for i, center in enumerate(sentence):
            low = max(0, i - window)
            high = min(len(sentence), i + window + 1)
            context = [sentence[j] for j in range(low, high) if j != i]
            if context:
                examples.append((center, context))
    return examples
```

The window is symmetric and includes both directions. A window of two on a
five-token sentence gives each centre up to four contexts, fewer at the edges.
CBOW's context list is never empty because `window >= 1`, but the guard is
kept so a future asymmetric window cannot produce a division by zero in the
mean.

### The full-softmax gradients

`_softmax_pair` and `_cbow_pair` are the two full-softmax objectives. Both
return the loss, the gradient with respect to the hidden vector, and the
gradient with respect to the output matrix:

```python
    def _softmax_pair(self, center: int, context: int):
        """Full-softmax skip-gram loss and gradients for one pair."""
        h = self.w_in[center]
        probs = _softmax(self.w_out @ h)
        loss = -np.log(probs[context] + 1e-12)
        grad_logits = probs.copy()
        grad_logits[context] -= 1.0
        grad_h = self.w_out.T @ grad_logits
        grad_out = np.outer(grad_logits, h)
        return float(loss), grad_h, grad_out

    def _cbow_pair(self, contexts, center: int):
        """Full-softmax CBOW loss and gradients for one example."""
        h = self.w_in[contexts].mean(axis=0)
        probs = _softmax(self.w_out @ h)
        loss = -np.log(probs[center] + 1e-12)
        grad_logits = probs.copy()
        grad_logits[center] -= 1.0
        grad_h = self.w_out.T @ grad_logits
        grad_out = np.outer(grad_logits, h)
        return float(loss), grad_h, grad_out
```

The only difference is the hidden vector: a single row for skip-gram, a mean of
rows for CBOW. The `grad_out` is a full \(m\times d\) matrix, not just the row
at the observed word, because every output row appears in the softmax
denominator and therefore receives a gradient. That dense allocation is fine
for the demo and wasteful for a real vocabulary; a production implementation
would update the matrix in place.

The `+ 1e-12` inside the logarithm protects against a probability that
underflows to zero. With a stable softmax and a reasonable learning rate it
should not happen, but a logarithm of zero would turn the loss into infinity
and the diagnostics into a wall of `nan`.

### Negative sampling gradients

`_sgns_pair` implements equations (5) and (6). The positive and negative
gradients accumulate into the same `grad_h`, which is the key line:

```python
    def _sgns_pair(self, center: int, context: int, negatives):
        """Negative-sampling loss and gradients for one pair."""
        h = self.w_in[center]
        positive = float(self.w_out[context] @ h)
        loss = float(np.logaddexp(0.0, -positive))
        g = _sigmoid(positive) - 1.0
        grad_h = g * self.w_out[context]
        grad_out = np.zeros_like(self.w_out)
        grad_out[context] = g * h
        for word in negatives:
            score = float(self.w_out[word] @ h)
            loss += float(np.logaddexp(0.0, score))
            g = _sigmoid(score)
            grad_h += g * self.w_out[word]
            grad_out[word] += g * h
        return loss, grad_h, grad_out
```

`np.logaddexp(0, x)` computes \(\log(1+e^x)\) without overflow, which is the
stable form of the softplus losses in (5). The positive update uses
\(g=\sigma(s)-1\), which is negative; the negative updates use
\(g=\sigma(s)\), which is positive. Both push the observed pair apart from the
noise.

The negative rows are sampled by `_draw_negatives`, which copies the \(3/4\)
distribution, zeroes the positive word, and renormalises. That copy costs
\(O(m)\) per pair. Standard word2vec samples without this exclusion; the demo
pays the cost because a positive word appearing as its own negative makes the
gradient check ambiguous.

### Hierarchical softmax gradients

`_hs_pair` follows the path once, updates one hidden vector and one row per
internal node. `_hs_probabilities` is the inspection counterpart that walks the
whole tree to produce a distribution:

```python
    def _hs_pair(self, center: int, context: int):
        """Hierarchical-softmax loss and gradients for one pair."""
        h = self.w_in[center]
        loss = 0.0
        grad_h = np.zeros(self.dim)
        grad_w = np.zeros_like(self.w_hs)
        for node, bit in self.paths_[context]:
            index = node - self.n_words_
            score = float(self.w_hs[index] @ h)
            sig = _sigmoid(score)
            probability = sig if bit == 1 else 1.0 - sig
            loss -= np.log(probability + 1e-12)
            g = sig - bit
            grad_h += g * self.w_hs[index]
            grad_w[index] += g * h
        return float(loss), grad_h, grad_w

    def _hs_probabilities(self, h: np.ndarray) -> np.ndarray:
        """Probability of every word under the Huffman tree."""
        probabilities = np.zeros(self.n_words_)
        stack = [(self.root_, 1.0)]
        while stack:
            node, probability = stack.pop()
            if node < self.n_words_:
                probabilities[node] = probability
            else:
                sig = _sigmoid(float(self.w_hs[node - self.n_words_] @ h))
                stack.append((self.left_[node], probability * sig))
                stack.append((self.right_[node], probability * (1.0 - sig)))
        return probabilities
```

The factor `sig - bit` is equation (10) in one expression: for a 1-bit it is
\(\sigma-1\), for a 0-bit it is \(\sigma\). The probability walk multiplies the
same factors without the logarithms, which makes it a direct check on the
tree's normalisation.

### Fitting

The first half of `fit` builds the vocabulary, filters by `min_count`, applies
subsampling when the variant asks for it, and constructs the training data:

```python
        sentences = _check_sentences(sentences)
        counts = {}
        for sentence in sentences:
            for token in sentence:
                counts[token] = counts.get(token, 0) + 1
        words = sorted(token for token, count in counts.items()
                       if count >= self.min_count)
        if not words:
            raise ValueError("min_count removed every word")
        if len(words) < 2:
            raise ValueError("word2vec needs at least two distinct words")
        self.words_ = words
        self.vocabulary_ = {word: i for i, word in enumerate(words)}
        self.n_words_ = len(words)
        self.counts_ = np.array([counts[word] for word in words], dtype=float)

        ids = [[self.vocabulary_[token] for token in sentence
                if token in self.vocabulary_] for sentence in sentences]
        ids = [sentence for sentence in ids if sentence]
        if not ids:
            raise ValueError("no tokens survive min_count")
        rng = np.random.default_rng(self.seed)
        if self.variant in ("subsampling", "sg_negative"):
            ids = _subsample(ids, self.counts_, self.subsample, rng)
            if not ids:
                raise ValueError("subsampling removed every token")
```

The vocabulary is sorted, so the column order and the Huffman tie-breaks are
reproducible. `min_count` is applied before the id mapping; a word that is
dropped never receives a vector, and a token that maps to it is removed from
the sentence. If a sentence loses every token it disappears, which is why the
code checks `ids` again after filtering.

The second half initialises the matrices and runs the epochs:

```python
        scale = 0.5 / self.dim
        self.w_in = rng.uniform(-scale, scale, (self.n_words_, self.dim))
        self.w_out = np.zeros((self.n_words_, self.dim))
        if self.variant == "hierarchical_softmax":
            (self.root_, self.paths_, self.left_,
             self.right_) = _huffman_tree(self.counts_)
            self.w_hs = np.zeros((self.n_words_ - 1, self.dim))
        if self.variant in ("negative_sampling", "sg_negative"):
            powered = self.counts_ ** 0.75
            self.negative_probabilities_ = powered / powered.sum()

        self.loss_ = []
        for _ in range(self.epochs):
            total = 0.0
            if self.variant == "cbow":
                order = rng.permutation(len(examples))
                for index in order:
                    center, contexts = examples[index]
                    loss, grad_h, grad_out = self._cbow_pair(contexts, center)
                    self.w_out -= self.learning_rate * grad_out
                    self.w_in[contexts] -= (
                        self.learning_rate * grad_h / len(contexts))
                    total += loss
            else:
                order = rng.permutation(len(pairs))
                for index in order:
                    center, context = pairs[index]
                    if self.variant in ("skipgram", "subsampling"):
                        loss, grad_h, grad_out = self._softmax_pair(
                            center, context)
                        self.w_out -= self.learning_rate * grad_out
                        self.w_in[center] -= self.learning_rate * grad_h
                    elif self.variant in ("negative_sampling", "sg_negative"):
                        negatives = self._draw_negatives(context, rng)
                        loss, grad_h, grad_out = self._sgns_pair(
                            center, context, negatives)
                        self.w_out -= self.learning_rate * grad_out
                        self.w_in[center] -= self.learning_rate * grad_h
                    else:
                        loss, grad_h, grad_w = self._hs_pair(center, context)
                        self.w_hs -= self.learning_rate * grad_w
                        self.w_in[center] -= self.learning_rate * grad_h
                    total += loss
            self.loss_.append(total / data_size)
        self.embeddings_ = self.w_in
        return self
```

The input matrix is uniform in \([-0.5/d, 0.5/d]\); the output matrix starts at
zero. Zero output vectors are not a symmetry problem because the input vectors
already differ, so the first softmax is not uniform across pairs. They do mean
that the very first update leaves `w_in` unchanged (its gradient is
\(U^\top(p-e_o)\) and \(U=0\)); after one output update the input starts
moving. The demo's gradient checks use a model trained for one epoch, so both
matrices are non-zero.

The `self.w_in[contexts] -= ...` line uses advanced indexing. It is a
read-modify-write on the selected rows, and the context list has no duplicates,
so every context row is updated once. `self.w_out -= ...` and `self.w_hs -= ...`
are ordinary in-place updates.

### Similarity and nearest neighbours

`similarity` is the cosine of two vectors, and `most_similar` ranks the whole
table against one word:

```python
    def similarity(self, word_a: str, word_b: str) -> float:
        """Cosine similarity between two word vectors."""
        a = self.vector(word_a)
        b = self.vector(word_b)
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator == 0.0:
            return 0.0
        return float(a @ b / denominator)

    def most_similar(self, word: str, k: int = 3) -> list:
        """The `k` nearest words and their cosine similarities."""
        if self.w_in is None:
            raise ValueError("call fit before most_similar")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise ValueError("k must be an integer")
        if k < 1 or k >= self.n_words_:
            raise ValueError(f"k must lie in [1, {self.n_words_ - 1}]")
        target = self.vector(word)
        norms = np.linalg.norm(self.w_in, axis=1)
        denominator = norms * np.linalg.norm(target)
        scores = np.divide(self.w_in @ target, denominator,
                           out=np.zeros(self.n_words_),
                           where=denominator > 0.0)
        scores[self.vocabulary_[word]] = -np.inf
        order = np.argsort(-scores, kind="stable")[:int(k)]
        return [(self.words_[i], float(scores[i])) for i in order]
```

Excluding the query word by setting its score to negative infinity is simpler
than deleting a row from both arrays. The stable sort makes ties deterministic,
and the `where` mask handles a zero vector without a division warning. A word
that is genuinely identical to the query still cannot appear, because there is
one vector per word and its own entry is removed.

### What the demo checks

The first block pins the two primitives. A uniform softmax over five words is
\(0.2\), a word at the threshold is kept with probability one, and a word two
hundred times above the threshold is kept with probability \(0.0757\):

```text
== softmax and subsampling ==
  uniform probabilities 0.20; keep frequent 0.0757
```

The gradient block compares each analytic input gradient with a central
finite difference on a model trained for one epoch. Four objectives, four
errors around \(10^{-11}\):

```text
== gradient checks ==
  skipgram             input-gradient error 7.3e-11
  cbow                 input-gradient error 5.3e-11
  negative_sampling    input-gradient error 6.1e-11
  hierarchical_softmax input-gradient error 5.3e-11
```

The hierarchy block walks the tree and sums the leaf probabilities. It also
checks that the first two leaves have two-edge paths in the tiny three-word
tree. The sum is one to machine precision:

```text
== hierarchical probabilities ==
  sum over words 1.000000000000
```

The training block is the end-to-end check. The full-softmax variants start
near \(\ln 8 = 2.079\), the negative-sampling variants start near
\((K+1)\ln 2 = 4.159\), and every variant ends lower:

```text
== training loss ==
  skipgram             2.0708 -> 1.1731
  cbow                 2.0782 -> 0.3665
  negative_sampling    4.0035 -> 1.7805
  hierarchical_softmax 2.0708 -> 1.1427
  subsampling          2.0791 -> 1.2143
  sg_negative          4.1556 -> 1.9095
```

CBOW reaches the lowest loss because it averages four context vectors into one
prediction; the task is easier than predicting each context separately. The
negative-sampling losses are larger because they include the \(K\) noise terms,
not because the embeddings are worse.

The geometry block is the qualitative check that matters. It computes the mean
cosine between words of the same topic and between words of different topics.
The gap is large, and the nearest neighbour of `cat` is another animal:

```text
== topic geometry ==
  mean within 0.5621, across 0.1046
  nearest to cat: cow
```

The subsampling block uses a controlled sequence of 40 tokens with counts
\(24, 8, 8\) and threshold \(0.02\). The two rare words survive; the frequent
word is dropped often enough that only ten tokens remain:

```text
== subsampling ==
  10 tokens kept of 40
```

The refusals cover an unknown variant, zero dimension, zero window, zero
negatives, zero epochs, zero learning rate, zero subsample threshold, zero
`min_count`, a negative seed, an empty corpus, non-list sentences, non-list
tokens, non-string tokens, empty tokens, `min_count` deleting every word, a
one-word vocabulary, sentences too short to produce a pair, inspection before
fit, unknown words, and invalid `k`. The output is

```text
== refusals ==
  25 of 25 malformed calls refused
```

and the script ends with `word2vec demo passed`.

## Complexity

Let \(n\) be the number of tokens, \(m\) the vocabulary size, \(d\) the
embedding dimension, \(W\) the window radius, \(K\) the number of negative
samples, and \(L\) the depth of a word's Huffman path.

| Variant | Time per epoch | Memory |
|:--|:--|:--|
| `skipgram` | \(O(nWmd)\) | \(O(md + nW)\) |
| `cbow` | \(O(nmd + nWd)\) | \(O(md + n)\) |
| `negative_sampling` | \(O(nWKd)\) | \(O(md + nW)\) |
| `hierarchical_softmax` | \(O(nWLd)\) | \(O(md + nW)\) |
| `subsampling` | \(O(n' Wmd)\) | \(O(md + n'W)\) |
| `sg_negative` | \(O(n'WKd)\) | \(O(md + n'W)\) |

The full-softmax variants touch every output row on every pair, which is the
\(m\) factor. Negative sampling replaces it with \(K+1\) rows, and hierarchical
softmax with the path length \(L\), which is \(O(\log m)\) on average for a
Huffman tree. CBOW's per-example cost has an extra \(Wd\) for averaging the
context, but it has one example per token instead of \(2W\) pairs.

Subsampling reduces \(n\) to \(n'\). The reduction depends on the threshold and
the frequency distribution; on a corpus with a few very frequent words it can
remove a large fraction of the tokens while keeping the vocabulary intact.

The implementation allocates a dense \(m\times d\) gradient matrix in
`_sgns_pair` and `_hs_pair` on every update. That adds an \(O(md)\) allocation
per pair, which is invisible for the demo and unacceptable for a real
vocabulary. A production version updates only the positive row, the \(K\)
negative rows, or the \(L\) node rows in place. The asymptotic time above
assumes that row-wise implementation; the code's constant factor is worse by
design, because the dense form is easier to read.

The pairwise data itself is \(O(nW)\): every token appears as a centre and up
to \(2W\) contexts. For a corpus of \(10^9\) tokens and a window of five, that
is \(10^{10}\) pairs, which is why real implementations stream the pairs instead
of materialising them.

## Failure modes

**A small corpus produces arbitrary geometry.** With a few hundred tokens, the
model has too little signal to separate topics, and the vectors are dominated
by initialisation and by the last few updates. The diagnostic is the gap
between within-topic and across-topic cosine: if it is near zero, the corpus is
too small or the window is wrong. The demo uses 120 tokens and 12 sentences per
topic because anything smaller gives a flat geometry. Increase the corpus or
reduce the dimension before trusting nearest neighbours.

**Frequent words dominate the updates.** A word that appears in every sentence
is a positive example for almost every centre, so its output vector is pulled
towards everything and its input vector is pulled towards the mean of
everything. The result is a hub: it becomes the nearest neighbour of many
words without being informative. Subsampling is the direct fix; the diagnostic
is to list the most frequent words and check whether they appear at the top of
`most_similar` for unrelated queries.

**The full softmax does not scale.** Time per epoch is linear in the vocabulary,
so a million-word vocabulary makes one pass over a billion tokens impossible.
Negative sampling and hierarchical softmax are the two standard escapes. The
diagnostic is the cost of a single update: if it grows with \(m\), the objective
is the bottleneck. A related trap is to keep the full softmax but shrink the
vocabulary until the loss looks good; the embeddings then cover only the
frequent words.

**Negative sampling is not the softmax.** The logistic objective has a different
gradient and a different notion of probability. The noise distribution, the
number of negatives \(K\), and whether the positive word is excluded all change
the result. A model trained with \(K=2\) is not a cheap approximation to a model
trained with \(K=15\); it is a different model. Tune \(K\) on the downstream
task, and keep the sampling distribution fixed when comparing runs.

**Hierarchical softmax has a long tail.** Huffman coding minimises the average
path length, not the maximum. A vocabulary with one extremely frequent word and
many rare ones can produce a path of length \(m-1\) for the rarest word, so the
worst-case update is as expensive as the full softmax. The diagnostic is the
maximum path length, not the mean. For a flat frequency distribution the tree
gives little benefit over negative sampling.

**CBOW erases order inside the window.** The context is a mean, so all
permutations of the same words are identical. This is fine for topical
similarity and wrong for syntax. Skip-gram sees each context separately and is
usually better on small corpora and rare words; CBOW is faster and smoother on
frequent words. The diagnostic is a task that depends on order, such as
predicting a verb's object; if CBOW and skip-gram disagree, the task is telling
you which inductive bias it needs.

**A large learning rate produces `nan`.** The softmax and the sigmoid both
saturate, and a saturated probability makes the logarithm or the gradient
explode. The diagnostic is the loss curve: a sudden jump to `nan` or a loss
that increases for several epochs means the step is too large. The demo uses a
constant \(0.05\); a production run usually decays the rate and clips the
gradient.

**Cosine similarity has hubs.** In high dimensions, a few vectors can be close
to many others, so `most_similar` returns the same words for unrelated queries.
This is the anisotropy/hubness problem, not a bug in the cosine. The
diagnostics are the score distribution (a few very high scores) and the overlap
between neighbour lists. Normalising the vectors, removing the mean, or using
CSLS reduces it; none of them changes the training objective.

**One vector per word cannot represent polysemy.** "Bank" has one vector that
mixes the river and the finance senses. The model will place it between the two
clusters, and every downstream use inherits the ambiguity. Contextual
embeddings (ELMo, BERT) solve this by producing a vector per occurrence; the
static table is the right tool only when a single sense dominates or when the
downstream model can disambiguate from context.

**Seed variance is a rotation, not just noise.** Different seeds give different
coordinates, and even the same seed with a different negative-sampling order
changes the geometry. Comparing raw vectors across runs is meaningless; compare
cosine neighbourhoods or align the spaces first. The demo fixes the seed so its
printed numbers are stable, but that stability is a property of the demo, not
of the algorithm.

**Loss decrease is not quality.** A model can reduce its training loss by
memorising frequency effects while learning a geometry that is useless for
similarity. The diagnostic is an intrinsic or extrinsic evaluation:
word-similarity correlations, analogy accuracy, or the downstream classifier.
The training loss is a sanity check, not a metric.

## Applications

**Word similarity and analogy.** The original word2vec demonstrations were
similarity judgements ("cat" is close to "dog") and vector arithmetic
("king" - "man" + "woman" ≈ "queen"). The arithmetic is a heuristic, not a
guarantee, but it made the geometry visible and is still a useful diagnostic.

**Features for downstream models.** Before contextual embeddings, word2vec
vectors were the default input to classifiers, taggers and parsers. They are
still a cheap, strong baseline for small datasets and a useful initialisation
when training a task-specific embedding table from scratch.

**Graph embeddings.** DeepWalk and node2vec in the previous chapter are
word2vec applied to random walks: the "words" are nodes, the "sentences" are
walks, and the same skip-gram objective produces node vectors. The negative
sampling and subsampling code here is the same machinery.

**Recommendation and item2vec.** Treat a user's basket or session as a
sentence and the items as words; skip-gram then places co-purchased items near
each other. The approach is simple and surprisingly strong for sequential
recommendation, especially when the catalogue is large and interactions are
sparse.

**Semantic search over a fixed vocabulary.** A query and a document can be
compared by the average of their word vectors, or by the closest word pair.
This is weaker than a trained sentence encoder, but it needs no labelled data
and runs on a CPU. It is a reasonable first baseline for topic-level search.

**Cross-lingual and multilingual embeddings.** Training on concatenated
parallel corpora, or aligning two monolingual spaces with a small dictionary,
produces vectors that place translations near each other. The same objective
is used; the alignment step is the new part.

**Where it is a trap.** Polysemy, negation, word order, out-of-vocabulary
words, and small corpora all break the static-vector assumption. A word2vec
table is also a snapshot of its corpus: it encodes the biases and stereotypes
of the text it was trained on, and those biases show up in nearest neighbours
and analogies. For a user-facing system, evaluate the embedding for disparate
impact before shipping it.

## References

1. Mikolov, T., Chen, K., Corrado, G., and Dean, J. *Efficient Estimation of
   Word Representations in Vector Space.* ICLR Workshop, 2013. Skip-gram and
   CBOW with the full softmax.
2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., and Dean, J.
   *Distributed Representations of Words and Phrases and their
   Compositionality.* NeurIPS, 2013. Negative sampling, subsampling, and
   phrase detection.
3. Morin, F. and Bengio, Y. *Hierarchical Probabilistic Neural Network Language
   Model.* AISTATS, 2005. The hierarchical softmax with a word tree.
4. Mnih, A. and Hinton, G. *A Scalable Hierarchical Distributed Language
   Model.* ACL, 2009. The Huffman-tree version used by word2vec.
5. Goldberg, Y. and Levy, O. *word2vec Explained: Deriving Mikolov et al.'s
   Negative-Sampling Word-Embedding Method.* arXiv:1402.3722, 2014. Shows that
   SGNS is implicit matrix factorisation of shifted PMI.
6. Levy, O., Goldberg, Y., and Dagan, I. *Improving Distributional Similarity
   with Lessons Learned from Word Embeddings.* TACL, 3:211–225, 2015. The
   hyperparameter study that made the defaults less mysterious.
7. Baroni, M., Dinu, G., and Kruszewski, G. *Don't Count, Predict! A
   Systematic Comparison of Context-Counting vs. Context-Predicting Semantic
   Vectors.* ACL, 2014. The empirical case for prediction.
8. Bolukbasi, T., Chang, K.-W., Zou, J., Saligrama, V., and Kalai, A. *Man is
   to Computer Programmer as Woman is to Homemaker? Debiasing Word
   Embeddings.* NeurIPS, 2016. The bias audit that every embedding deployment
   should read.
9. Arora, S., Li, Y., Liang, Y., Ma, T., and Risteski, A. *A Latent Variable
   Model Approach to Word Embeddings.* TACL, 4:385–399, 2016. A generative
   explanation of the geometry that word2vec produces.
