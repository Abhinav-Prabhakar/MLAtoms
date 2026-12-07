# fastText — words are sums of their pieces

fastText keeps word2vec's prediction objectives but changes the unit of
representation. A word is no longer an atomic row in a table; it is the sum of
the rows of its character n-grams. The sum is composed at lookup time, so a
word that was never in the training corpus still receives a vector from the
pieces it shares with words that were.

This atom implements three variants behind one `FastText` class.
`skipgram_subword` predicts context words from a centre word's subword sum;
`cbow_subword` predicts a centre word from the mean of its context words'
subword sums; `supervised_fasttext` averages hashed word, character n-gram and
bigram features and puts a linear softmax on top. The first two are the
unsupervised fastText of Bojanowski et al.; the third is the fastText
classifier of Joulin et al.

The demo builds a 24-document, 92-token morphology corpus. It holds out
`walked` from a six-stem, four-suffix paradigm and checks what the two
unsupervised variants do with it. Skip-gram puts `walked` closest to
`walking`, `walker` and `walks`, with a mean cosine of 0.848 to the walk-stem
prototype against 0.474 for the runner-up. CBOW puts it closest to `helped`,
`jumped` and `played`, with a mean of 0.620 to the `-ed` group against 0.405
for `-ing`. The classifier trains on `-ing`, `-er` and `-s` forms and tests on
unseen `-ed` forms: 18 training bags, 6 held-out bags, loss 0.7188 to 0.0032,
and 6/6 correct. The demo also checks the subword set, the FNV-1a mapping,
closed-form losses, all analytic gradients, determinism and 39 malformed
calls.

## Intuition

An atomic vocabulary has a hard boundary. If `walking` is in the table and
`walked` is not, the model has no vector for `walked` at all, and no amount of
morphological intuition can recover one. fastText removes the boundary by
representing every word as a bag of character n-grams. The word `walking`,
with boundary markers, is:

```
< w a l k i n g >
```

With \(n_{\min}=3\) and \(n_{\max}=6\), its pieces include `<wa`, `<wal`,
`<walk`, `alk`, `alki`, `walkin`, `ing`, `ing>` and the full word `walking`.
The vector is the sum of the bucket vectors for those pieces. `walked` shares
`<wa`, `<wal`, `<walk`, `alk`, `alke` and `lke` with `walking` or `walker`,
even though the complete strings differ. That overlap is the whole mechanism:
the unseen word is assembled from pieces the model has seen.

The pieces are hashed into a fixed number of buckets rather than stored in a
subword vocabulary. With \(B=2048\) buckets and 32-bit FNV-1a, the table has
\(B \times d\) floats no matter how many distinct n-grams the corpus contains.
Collisions are accepted: two unrelated n-grams that land in the same bucket
share a row and blur each other slightly. A larger \(B\) reduces collisions at
the cost of memory; the original fastText uses two million buckets by default.
The hash is deterministic, so the same corpus produces the same table on every
machine.

```
word ──▶ <word> ──▶ n-grams ──▶ FNV-1a mod B ──▶ sum of rows
```

Two properties follow immediately. First, morphological similarity is free:
`walking`, `walked` and `walker` share most of their pieces, so their vectors
start close and are pulled together by training. Second, an out-of-vocabulary
word is not a special case in the code. `vector("walked")` calls the same
`_indices` and `_compose` functions as `vector("walking")`; the only difference
is that the bucket rows for the unseen pieces may be less well trained.

The supervised variant applies the same idea to documents. Each token becomes
a word feature plus its character n-grams; adjacent tokens become bigram
features. The features are hashed, averaged, and passed to a linear softmax.
Averaging keeps the representation independent of document length, and the
character n-grams let a classifier score a misspelled or inflected token that
never appeared in training. This is why fastText was a strong baseline for
topic classification and language identification: it is a linear model on a
very large, cheap feature space.

## Variants

| Variant | Prediction | Learns | Demo signature |
|:--|:--|:--|:--|
| `skipgram_subword` | centre to context | subword rows | walk-stem OOV |
| `cbow_subword` | context to centre | subword rows | `-ed` OOV |
| `supervised_fasttext` | features to label | linear head | held-out bags |

**`skipgram_subword`** is the default for word vectors. Each training pair
uses the centre word's subword sum as the input and the context word's row as
the positive output, with \(K\) negative words. Because every context of every
form contributes to the centre's pieces, a stem that appears in several
inflections receives a consistent pull. On the demo corpus it recovers the
lexical class of the held-out word: `walked` is closest to `walking`, `walker`
and `walks`.

**`cbow_subword`** is faster per token because one context window produces one
prediction instead of \(2m\) predictions. It averages the subword sums of the
context words, then predicts the centre. On a corpus where the forms of a stem
are freely interchangeable, this average is nearly the same at every position
in a document; it carries the stem but almost no information about which
inflection is the centre. The input side therefore encodes the shared
syntactic role, and the held-out `walked` lands among other `-ed` forms rather
than among other walk forms. That is a property of the data, not a bug: CBOW
has less incentive to keep form-specific information when the context does not
distinguish forms.

**`supervised_fasttext`** replaces the prediction objective with
cross-entropy over labels. It hashes word features (`w:` prefix), character
n-grams (`s:` prefix) and adjacent-token bigrams (`b:` prefix) into the same
bucket space, averages the rows of a document's feature multiset, and applies
a linear softmax. The prefixes keep the three feature families textually
distinct before hashing; they cannot prevent two different prefixed strings
from landing in the same bucket. Pick this
variant for short-text classification with many rare or misspelt tokens, not
for tasks that need word order beyond a bigram or long-range context.

The three variants share the bucket table and the subword extraction. They
differ in what the table is asked to predict and in how the prediction is
pooled. The class refuses `predict` on an unsupervised model and `vector` on a
supervised one, so a variant mismatch fails at the call site instead of
returning a plausible-looking but meaningless array.

## Derivation

### Subwords and hashing

Write \(m(w)=\langle w\rangle\) for the word with boundary markers. The
subword set is the full word plus every character n-gram in the requested
range:

$$
G(w) = \{w\} \cup
\{\, m(w)[i:i+n] : 1 \le i,\ i+n \le \lvert m(w)\rvert,\
n_{\min} \le n \le n_{\max} \,\}
\qquad (1)$$

The full word is always present, so a one-letter word still has a feature.
Duplicates are removed; if the same string occurs at two positions it
contributes once. The vector is the sum of the bucket rows:

$$
v_w = \sum_{g \in G(w)} T[h(g)] \in R^d
\qquad (2)$$

where \(T\) has shape \(B \times d\) and \(h\) is the hash:

$$
h(s) = \mathrm{FNV1a}(s) \bmod B
\qquad (3)$$

FNV-1a is a byte-at-a-time multiply-and-xor hash. It is not cryptographic and
does not need to be: it only has to spread strings evenly enough that
collisions are rare at the chosen \(B\). The mask \(2^{32}-1\) keeps the
arithmetic in 32 bits, which makes the mapping independent of Python's
arbitrary-precision integers.

If two grams \(g_1 \ne g_2\) collide, \(h(g_1)=h(g_2)\), both terms in
Equation 2 use the same row. The collision is invisible to the optimiser; it
simply receives the sum of two gradients. This is the standard hashing trick,
and it is why the table size is a hyperparameter rather than a property of the
corpus.

### Skip-gram with negative sampling

For a centre word \(w\) and a context word \(c\), the positive score is
\(u_c^\top v_w\), where \(u_c\) is the output row for \(c\). With \(K\)
negatives \(n_1,\dots,n_K\), the loss is

$$
L(w,c) = -\log \sigma(u_c^\top v_w)
- \sum_{k=1}^{K} \log \sigma(-u_{n_k}^\top v_w)
\qquad (4)$$

The gradient with respect to the composed input is

$$
\frac{\partial L}{\partial v_w}
= (\sigma(u_c^\top v_w) - 1) u_c
+ \sum_{k=1}^{K} \sigma(u_{n_k}^\top v_w) u_{n_k}
\qquad (5)$$

and the output rows receive

$$
\frac{\partial L}{\partial u_j} =
\begin{cases}
(\sigma(u_c^\top v_w) - 1) v_w, & j = c,\\
\sigma(u_j^\top v_w) v_w, & j \in \{n_1,\dots,n_K\}.
\end{cases}
\qquad (6)$$

The bucket rows are updated by scattering Equation 5 to every \(g \in G(w)\):
each subword row gets the same gradient because \(v_w\) is their sum. If a
bucket occurs twice in \(G(w)\) through a collision, the scatter adds the
gradient twice, matching the forward pass. The code uses `np.add.at` for this
reason; plain fancy-index assignment would overwrite instead of accumulate.

Negatives are drawn without replacement from

$$
q(w) \propto f(w)^{0.75}, \qquad
p_{\mathrm{neg}}(w) = \frac{q(w)}{\sum_{w' \ne c} q(w')}
\qquad (7)$$

where \(f(w)\) is the token count. The \(0.75\) exponent flattens the
distribution so that frequent words are sampled less often than their raw
frequency would suggest, but still more often than rare words. Drawing without
replacement is a small deviation from the original sampler, which draws
independently and may repeat a negative; it makes the tiny demo less noisy and
requires \(K < V\). The class refuses a larger \(K\).

### CBOW

For a window of radius \(m\), let \(C\) be the context word ids around the
centre. CBOW averages their composed vectors:

$$
v_C = \frac{1}{2m} \sum_{j \in C} v_j
\qquad (8)$$

and uses the same negative-sampling loss with \(v_C\) in place of \(v_w\).
The gradient with respect to each context word's bucket rows is
\((1/\lvert C\rvert)\) times the gradient with respect to \(v_C\), because the
average distributes the derivative equally. The code scatters that share to
every context word's subwords. A context word that occurs twice in the window
is counted twice in the average, as it should be.

### Supervised fastText

For a document \(d=(w_1,\dots,w_T)\), the feature multiset is

$$
F(d) = \bigcup_{t=1}^{T} \left( \{\phi(w_t)\} \cup
\{\phi(g) : g \in G(w_t)\} \right)
\cup \bigcup_{t=1}^{T-1} \{\phi(w_t,w_{t+1})\}
\qquad (9)$$

where \(\phi\) prefixes the feature family and the last set is present only
when `ngram=2`. The document vector is the mean of the hashed rows:

$$
x_d = \frac{1}{\lvert F(d)\rvert} \sum_{f \in F(d)} T[h(f)]
\qquad (10)$$

The classifier is a linear softmax:

$$
p(y \mid d) = \mathrm{softmax}(W^\top x_d + b)_y
\qquad (11)$$

with cross-entropy loss \(L=-\log p(y\mid d)\). For a one-hot target \(e_y\),

$$
\frac{\partial L}{\partial x_d} = W(p - e_y), \qquad
\frac{\partial L}{\partial T[h(f)]}
= \frac{1}{\lvert F(d)\rvert} \frac{\partial L}{\partial x_d}
\qquad (12)$$

The last expression is the contribution of one feature. If several features
collide in the same bucket, their contributions add, exactly as in the
unsupervised scatter.

The mean is why the gradient is divided by the number of features: a long
document with many repeated tokens should not take a larger step than a short
one. The same `np.add.at` scatter handles repeated features.

### Why an unseen word has a vector

For a word \(w^\ast\) outside the vocabulary, nothing in Equation 2 refers to
a word id:

$$
v_{w^\ast} = \sum_{g \in G(w^\ast)} T[h(g)]
\qquad (13)$$

The vector exists as long as the table exists. Its quality depends on whether
the pieces were trained in useful contexts. A word made entirely of unseen
character n-grams gets a sum of near-initial rows and is effectively random;
a word made of a seen stem and a seen suffix gets a sensible composition. This
is the honest boundary of the method: subword composition generalises over
pieces, not over meanings it has never observed.

## Code walkthrough

The entry point is `FastText.fit`. It validates the corpus, builds a sorted
vocabulary, constructs the training examples, and dispatches on `variant`.
The three details that matter are the hash, the subword set, and the scatter
updates.

### The hash

```python
    value = _FNV_OFFSET
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * _FNV_PRIME) & 0xFFFFFFFF
    return value % buckets
```

The mask is the non-obvious line. Without `& 0xFFFFFFFF`, Python integers grow
without bound and the hash is no longer the 32-bit FNV-1a that fastText uses.
With it, every intermediate value fits in a machine word and the result is
portable. `buckets` is applied once at the end, so the same string always maps
to the same row.

### The subword set

```python
    marked = f"<{word}>"
    grams = {word}
    for size in range(min_n, max_n + 1):
        for start in range(len(marked) - size + 1):
            grams.add(marked[start:start + size])
    return sorted(grams)
```

The set removes duplicates and `sorted` fixes the order. The order does not
change the sum in exact arithmetic, but it does change the order of
floating-point additions and the order of `np.add.at` updates. Sorting makes
the demo reproducible and makes two runs with the same seed bit-identical.
The boundary markers are what let `<wa` and `ing>` be different features from
`wa` and `ing`: a prefix is not the same evidence as an infix.

### The supervised feature bag

```python
    out = []
    for token in doc:
        out.append(_bucket("w:" + token, buckets))
        for gram in _subwords(token, min_n, max_n):
            out.append(_bucket("s:" + gram, buckets))
    if ngram >= 2:
        for left, right in zip(doc, doc[1:], strict=False):
            out.append(_bucket("b:" + left + "\x1f" + right, buckets))
    return np.array(out, dtype=int)
```

The prefixes keep the feature families distinct before hashing: a word
feature and a subword feature with the same text are hashed as different
strings, so they do not share a bucket by construction (they can still collide
by chance). The `\x1f` separator prevents the bigram `("ab", "c")` from
colliding with `("a", "bc")` before hashing. `strict=False` is correct because
`doc[1:]` is one element shorter than `doc` by construction.

### The negative-sampling core

```python
        score = float(output[positive] @ hidden)
        loss = float(np.logaddexp(0.0, -score))
        g = _sigmoid(score) - 1.0
        grad_hidden = g * output[positive]
        grad_output = {positive: g * hidden}
        for word in negatives:
            score = float(output[word] @ hidden)
            loss += float(np.logaddexp(0.0, score))
            g = _sigmoid(score)
            grad_hidden += g * output[word]
            value = g * hidden
            if word in grad_output:
                grad_output[word] = grad_output[word] + value
            else:
                grad_output[word] = value
        return loss, grad_hidden, grad_output
```

`np.logaddexp(0, -x)` computes \(\log(1+e^{-x})\) without overflowing, and
`np.logaddexp(0, x)` computes \(\log(1+e^{x})\). The positive term is a
negative log-sigmoid; the negative terms are log-sigmoids of the negated
score. The output gradient is a dictionary rather than a dense matrix, so a
step touches only the positive row and the \(K\) negative rows. On a
million-word vocabulary that difference is the difference between a practical
model and an unusable one.

### Composing a word

```python
        indices = _indices(self.words_[centre], self.buckets,
                           self.min_n, self.max_n)
        hidden = table[indices].sum(axis=0)
        loss, grad_hidden, grad_output = self._negative_terms(
            output, hidden, context, negatives)
        return loss, grad_hidden, grad_output, indices
```

This is the skip-gram composition. `table[indices]` has shape
\((\lvert G(w)\rvert,d)\); summing over the first axis gives the word vector.
The indices are returned so the caller can scatter the input gradient back to
the same rows. `_cbow_terms` has the same shape of return value but averages
over the context words before calling `_negative_terms`.

### The scatter update

```python
                    for word, gradient in grad_output.items():
                        self.output_[word] -= self.learning_rate * gradient
                    np.add.at(self.table_, indices,
                              -self.learning_rate * grad_hidden)
```

`np.add.at` is the line a naive implementation gets wrong. If `indices`
contains the same bucket twice, `table[indices] -= ...` applies the update once
per unique index, while `np.add.at` applies it once per occurrence. The forward
pass summed both occurrences, so the backward pass must accumulate both. The
CBOW branch uses the same call with a pre-divided `share`:

```python
                    share = -self.learning_rate * grad_hidden / len(contexts)
                    for indices in context_indices:
                        np.add.at(self.table_, indices, share)
```

### The classifier update

```python
                features = self.features_[position]
                hidden = self.table_[features].mean(axis=0)
                probabilities = _softmax(self.weights_.T @ hidden + self.bias_)
                target = targets[position]
                total -= float(np.log(probabilities[target] + 1e-12))
                grad_logits = probabilities.copy()
                grad_logits[target] -= 1.0
                grad_hidden = self.weights_ @ grad_logits
                self.weights_ -= self.learning_rate * np.outer(
                    hidden, grad_logits)
                self.bias_ -= self.learning_rate * grad_logits
                np.add.at(self.table_, features,
                          -self.learning_rate * grad_hidden / len(features))
```

The `copy()` keeps the forward probabilities intact for the gradient check
and for debugging; the in-place form is equivalent here because the loss has
already been accumulated. The weight gradient is the outer product of the
hidden vector and the logit gradient, and the bucket rows receive the hidden
gradient divided by the number of features, matching Equation 12.

### Looking up an unseen word

```python
        index = self.vocabulary_.get(word)
        if index is not None:
            return self.vectors_[index]
        return self._compose(word)
```

The cached row is only an optimisation for vocabulary words. The out-of-
vocabulary branch runs exactly the same `_compose` as training does, so there
is no special OOV path to get wrong. `most_similar` scores the query against
`vectors_` and never returns the query itself when it is in the vocabulary.

## Complexity

Let \(V\) be the vocabulary size, \(B\) the number of buckets, \(d\) the
embedding dimension, \(L\) the number of tokens, \(W=2m\) the window width,
\(K\) the number of negatives, \(T\) the number of epochs, \(G\) the average
number of subwords per word, \(F\) the average number of features per document,
\(N\) the number of documents, and \(C\) the number of classes.

- **Subword extraction:** \(O(\lvert w\rvert (n_{\max}-n_{\min}+1))\) per
  token, plus the bytes hashed. It is linear in the word length.
- **Memory:** \(O(Bd + Vd)\) floats for the bucket table and the output
  table, plus the corpus. The subword table does not grow with the number of
  distinct n-grams; that is the point of hashing.
- **Skip-gram:** \(O(LW)\) pairs per epoch, each costing
  \(O((G+K+1)d)\) for the sum, the negative terms and the scatter. Total
  \(O(TLW(G+K)d)\).
- **CBOW:** \(O(L)\) examples per epoch, each costing
  \(O((WG+K+1)d)\) because every context word's subwords are composed.
  Total \(O(TL(WG+K)d)\).
- **Supervised:** \(O(N)\) documents per epoch, each costing
  \(O((F+C)d)\). Total \(O(TN(F+C)d)\).
- **Inference:** \(O(Gd)\) for one word vector, \(O(Vd)\) for a full
  `most_similar` scan, \(O((F+C)d)\) for one document classification.

The hash table is the dominant memory term when \(B\) is large; the output
table is the dominant term when \(V\) is large. The original fastText uses
two million buckets by default, which is roughly 8 GB at \(d=100\) in float32.
This implementation stores float64 by default because it is a teaching
implementation, not a production encoder.

## Failure modes

**The OOV word is made of unseen pieces.** If every character n-gram of a
query is also absent from training, the composed vector is a sum of rows that
never received a gradient. The result is numerically valid and semantically
arbitrary. *Diagnostic:* count how many of the query's bucket indices occur in
the training feature set; if the count is zero, do not trust the neighbour
list. A one-letter token with \(n_{\min}=3\) falls back to its whole-word
feature, which is often untrained.

**Hash collisions blur unrelated words.** With \(B\) too small, `walking` and
`talking` may share enough buckets that their vectors converge. The model does
not report an error; it simply becomes less discriminative. *Diagnostic:*
train with \(B\) and \(4B\), and compare the nearest-neighbour lists on a
held-out set. If they change materially, the smaller table is too small for
the corpus.

**Free variation collapses form distinctions.** If every inflection of a stem
appears in exactly the same contexts, CBOW has no signal that distinguishes
the inflections; it learns the shared role and the stem, not the form. The
demo shows this deliberately: skip-gram recovers the stem of `walked`, CBOW
recovers its `-ed` class. *Diagnostic:* measure within-stem and within-suffix
similarity separately. A model that is good at one can be poor at the other,
and which one matters depends on the downstream task.

**The classifier memorises frequent bigrams.** On small labelled corpora, the
bigram features can fit the training set while the character n-grams do the
generalisation. Test accuracy is the only honest measure. *Diagnostic:* run
the same split with `ngram=1` and compare; if the bigrams add nothing on held-
out documents, they are memorising.

**The negative sampler runs out of distinct words.** Drawing without
replacement requires \(K < V\). A tiny vocabulary with the default \(K=5\)
is refused at fit time rather than silently sampling with replacement.
*Diagnostic:* the error message names the constraint; lower `negative` or use
a larger corpus.

## Applications

**Morphologically rich languages.** Finnish, Turkish, Hungarian and German
compound nouns produce many forms per lemma. Subword composition gives a
vector to an inflected form that never appeared in the training corpus, which
is exactly the case an atomic vocabulary handles worst. The same property
helps with spelling variants, social-media spellings and hashtags.

**Rare and unseen entities in retrieval.** In search and entity matching, the
query often contains a product code, a name or a misspelling that is absent
from the index vocabulary. A subword encoder can still score it against
candidates that share character n-grams. This is a recall tool, not a
precision tool: character overlap can be spurious, so combine it with a
lexical filter.

**Short-text classification.** The supervised variant is a strong, cheap
baseline for topic labelling, spam detection, intent classification and
language identification. It trains in seconds on a CPU and handles rare tokens
better than a bag-of-words linear model. It is not the right tool for long
documents, negation, or any task where the label depends on word order beyond
a local bigram.

**Where it is a trap.** Character n-grams encode form, not meaning. Two
antonyms with similar morphology (`happy` / `unhappy`) share pieces, and two
synonyms with different roots share almost none. For semantic similarity on
well-resourced text, a contextual transformer or a co-occurrence method such
as GloVe is usually better. For languages without whitespace, tokenisation
still matters; fastText composes whatever tokens it is given.

## References

- Bojanowski, Grave, Joulin and Mikolov, *Enriching Word Vectors with Subword
  Information*, TACL 2017. The skip-gram and CBOW subword objectives.
- Joulin, Grave, Bojanowski and Mikolov, *Bag of Tricks for Efficient Text
  Classification*, EACL 2017. The supervised fastText classifier.
- Mikolov, Sutskever, Chen, Corrado and Dean, *Distributed Representations of
  Words and Phrases and their Compositionality*, NeurIPS 2013. Negative
  sampling and the \(0.75\) noise distribution.
- Grave, Bojanowski, Gupta, Joulin and Mikolov, *Learning Word Vectors for 157
  Languages*, LREC 2018. The practical recipe at scale.
