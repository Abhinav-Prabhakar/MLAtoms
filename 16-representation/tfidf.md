# TF-IDF and BM25 — weighing terms by how surprising they are

Search engines ranked documents long before they learned embeddings. The
classical answer is a bag-of-words model with a weight per term: a term is
informative when it is frequent in one document but rare in the collection.
TF-IDF turns that sentence into a product of two numbers. BM25 keeps the idea
and fixes its two worst habits — unbounded term frequency and a crude length
correction — with a saturating function and a document-length prior.

This atom implements seven weighting schemes behind one vectoriser: raw term
frequency, binary IDF, TF-IDF, sublinear TF-IDF, BM25, BM25+, and the SMART
`ltc` scheme. All seven share the same vocabulary, document frequencies and
dense count matrix; only the weighting function changes. The demo uses three
short documents and four terms so every number can be checked by hand. It
verifies the exact count matrix, the smoothed and classic IDF values, the
cosine norms, the sublinear ratio, one BM25 score from its formula, the BM25+
offset, and the `ltc` ratio, then refuses 23 malformed calls.

## Intuition

A raw count confuses two different things: importance and length. A long
document mentions every term more often, so it wins every query by being long.
A common word such as "the" appears everywhere, so it wins every query by
being common. The fix is to divide the first effect out and multiply the
second effect in.

```text
             term t in document d
                     |
          +----------+----------+
          |                     |
   how often here?       how rare everywhere?
     tf(t, d)                idf(t)
          |                     |
          +----------+----------+
                     |
                 tf * idf
                     |
          length normalisation (cosine)
                     |
              score(q, d) = w_q . w_d
```

The IDF factor is the surprise of seeing the term at all. If every document
contains it, it tells you nothing and its weight should be zero (or one, with
smoothing). If one document in a million contains it, it is almost a
fingerprint. The logarithm is there because probabilities multiply while
weights add: `-log P(t)` is the information content, and summing information
over independent terms is the natural score.

TF-IDF still lets a term's weight grow without bound. Ten occurrences are
twice as strong as five under a linear TF, even though the tenth occurrence
adds little evidence that the document is about the term. BM25 replaces the
linear TF with a curve that rises quickly and then flattens. The flattening
point is controlled by `k1`; the length correction is controlled by `b`. The
result is the ranking function that Lucene, Elasticsearch, OpenSearch and
SQLite's full-text search still use as their default.

## Variants

- **`tf`** — the raw count \(X_{td}\), with no IDF and no normalisation. This
  is the `nnn` SMART scheme. It is the baseline that shows why the other six
  exist: long documents and common words dominate.
- **`idf`** — binary presence times the smoothed IDF. A term contributes once
  no matter how often it occurs, and rare terms contribute more. It isolates
  the IDF half of TF-IDF.
- **`tfidf`** — raw TF times the smoothed IDF, with each row scaled to unit
  L2 norm. The query is weighted the same way, so the score is a cosine
  similarity.
- **`sublinear_tf`** — \((1+\ln \mathrm{tf})\) times the smoothed IDF, with
  cosine normalisation. The logarithm dampens repeated terms; one occurrence
  still has weight one, so the first occurrence is free.
- **`bm25`** — the probabilistic retrieval score with term saturation
  \(k_1=1.5\) and length normalisation \(b=0.75\) by default. The query is a
  raw term-count vector; the document matrix already contains the IDF.
- **`bm25_plus`** — BM25 with \(\delta\) times the term's IDF added for
  every present query term. \(\delta=0\) recovers BM25 exactly. The default
  is \(\delta=1\).
- **`ltc`** — \((1+\ln \mathrm{tf})\) times the classic unsmoothed
  \(\ln(N/\mathrm{df})\), with cosine normalisation. The name is the SMART
  code: logarithmic TF, IDF, cosine.

The first six variants differ only in the weight matrix; `ltc` is the one that
uses an unsmoothed IDF, so a term that appears in every document gets weight
zero rather than one. That is a feature for visualising the scheme and a bug
for a ranking system with a small vocabulary.

## Derivation

### Counts and document frequency

Let \(N\) be the number of documents, \(V\) the vocabulary size, and
\(X_{td}\) the number of times term \(t\) occurs in document \(d\). The
document length is the row sum:

$$
L_d = \sum_{t=1}^{V} X_{td}.
\\qquad (1)$$

The document frequency counts documents, not occurrences:

$$
\mathrm{df}(t) = \left|\{d : X_{td} > 0\}\right|,
\\qquad (2)$$

so a term repeated ten times in one document has \(\mathrm{df}=1\), not ten.
That distinction is the whole point: repetition inside a document is captured
by TF, repetition across documents by IDF.

### Three inverse document frequencies

The smoothed IDF used by `tfidf` and `sublinear_tf` is

$$
\mathrm{idf}(t) = \ln\frac{1+N}{1+\mathrm{df}(t)} + 1.
\\qquad (3)$$

Adding one to numerator and denominator is Laplace smoothing of the document
frequency; the outer \(+1\) guarantees that even a term in every document has
weight one rather than zero. The classic form used by `ltc` is

$$
\mathrm{idf}_{\mathrm{ltc}}(t) = \ln\frac{N}{\mathrm{df}(t)},
\\qquad (4)$$

which is zero for a term in every document and largest for a term in only
one. The BM25 form is

$$
\mathrm{idf}_{\mathrm{BM25}}(t)
= \ln\left(1 + \frac{N - \mathrm{df}(t) + 0.5}{\mathrm{df}(t) + 0.5}\right).
\\qquad (5)$$

The \(+0.5\) terms are the Robertson–Spärck Jones correction for unobserved
relevance; the \(+1\) inside the logarithm keeps the weight non-negative even
when a term appears in more than half the collection. Without it, the raw RSJ
weight changes sign at \(\mathrm{df}=N/2\), which makes common terms actively
harmful rather than merely uninformative.

For the demo corpus, \(N=3\) and the document frequencies are
\(\mathrm{df}(a)=\mathrm{df}(b)=\mathrm{df}(c)=2\), \(\mathrm{df}(d)=1\).
Equation (3) gives \(1.287682\) for \(a,b,c\) and \(1.693147\) for \(d\);
equation (4) gives \(0.405465\) and \(1.098612\); equation (5) gives
\(0.470004\) and \(0.980829\).

### TF-IDF and cosine similarity

The TF-IDF weight multiplies the two factors:

$$
w_{td} = X_{td}\,\mathrm{idf}(t).
\\qquad (6)$$

The row is then scaled to unit length:

$$
\hat{w}_{td} = \frac{w_{td}}{\sqrt{\sum_{t'=1}^{V} w_{t'd}^{2}}}.
\\qquad (7)$$

A query is a short document, weighted by the same rule. Its score against a
document is the dot product of the two unit vectors, which is their cosine:

$$
\mathrm{score}(q,d)
= \frac{\sum_{t} w_{tq}\,w_{td}}{\|w_q\|\,\|w_d\|}
= \hat{w}_q \cdot \hat{w}_d.
\\qquad (8)$$

Because both sides carry \(\mathrm{idf}(t)\), a matching term contributes
\(\mathrm{idf}(t)^2\) to the numerator. That is the standard cosine TF-IDF,
not an accident: the IDF is part of the representation on both sides.

Cosine normalisation removes document length. Two documents with the same term
proportions but different lengths receive the same score, which is usually
what a similarity query wants and occasionally what a ranking query does not.
The `tf` and `idf` variants deliberately skip this step so the demo can show
the difference.

### Sublinear term frequency

The logarithm replaces \(X_{td}\) with

$$
\mathrm{logtf}(t,d) = 1 + \ln X_{td}
\quad\text{for } X_{td} > 0,
\\qquad (9)$$

and zero when the term is absent. The \(+1\) makes the first occurrence worth
one; the second is worth \(1+\ln 2 = 1.693\), the tenth is worth
\(1+\ln 10 = 3.303\). The growth is unbounded but slow, so a term mentioned
ten times is three times as strong as a term mentioned once rather than ten
times.

The demo checks the ratio directly. For document 0, \(a\) occurs twice and
\(b\) occurs once, and both have the same IDF, so the ratio of their weights
after normalisation is exactly \(1+\ln 2 = 1.693147\). That number is a
useful fingerprint: a linear TF would give 2, and a binary scheme would
give 1.

### BM25: saturation and length normalisation

BM25 starts from the probabilistic relevance model. The Robertson–Spärck Jones
weight for a term, assuming no relevance judgements are available, is

$$
\Delta(t) = \ln\frac{N - \mathrm{df}(t) + 0.5}{\mathrm{df}(t) + 0.5}.
\\qquad (10)$$

This is negative for \(\mathrm{df}(t) > N/2\), which is why practical systems
use the shifted form (5). The remaining question is how to turn term frequency
into evidence. The 2-Poisson model treats a document as a mixture of an elite
and a non-elite population for each term; the odds that a document is relevant
rise with the count but approach a ceiling, because after a few occurrences the
document has already shown what it is about.

BM25 encodes that ceiling with a rational function:

$$
s(t,d)
= \frac{X_{td}\,(k_1+1)}
{X_{td} + k_1\left(1-b+b\,\frac{L_d}{\bar L}\right)},
\\qquad (11)$$

where \(\bar L = \frac{1}{N}\sum_d L_d\) is the mean document length. The
score of a query is the sum over its terms:

$$
\mathrm{score}(q,d)
= \sum_{t\in q}
\mathrm{idf}_{\mathrm{BM25}}(t)\, s(t,d).
\\qquad (12)$$

A repeated query term multiplies its contribution, which is why the
implementation passes raw query counts rather than a binary vector:

$$
\mathrm{score}(q,d)
= \sum_{t\in q}
\mathrm{qtf}_{tq}\,\mathrm{idf}_{\mathrm{BM25}}(t)\, s(t,d).
\\qquad (13)$$

Two limits explain the parameters. As \(X_{td}\to\infty\),

$$
s(t,d) \to k_1+1,
\\qquad (14)$$

so no amount of repetition can push a single term past a fixed ceiling. With
\(b=0\) the denominator loses the length term and long documents are not
penalised; with \(b=1\) the penalty is fully proportional to
\(L_d/\bar L\). The default \(b=0.75\) is a compromise that treats length as
weak evidence rather than a crime.

The demo's BM25 check is a direct substitution into (12). For query `["a"]`
and document 0, \(X_{td}=2\), \(L_d=3\), \(\bar L=8/3\), \(k_1=1.5\),
\(b=0.75\), so the denominator is

$$
2 + 1.5\left(0.25 + 0.75\cdot\frac{3}{8/3}\right) = 3.640625,
\\qquad (15)$$

and the score is \(0.470004\cdot 2\cdot 2.5/3.640625 = 0.645499\). The
implementation prints this closed form next to the computed value.

### BM25+

BM25+ adds a floor to the saturation term:

$$
\mathrm{score}^{+}(q,d)
= \sum_{t\in q}
\mathrm{idf}_{\mathrm{BM25}}(t)
\left[
\frac{X_{td}(k_1+1)}
{X_{td} + k_1\left(1-b+b\,\frac{L_d}{\bar L}\right)}
+ \delta
\right].
\\qquad (16)$$

The motivation is that a long document with one occurrence of a query term can
still receive a very small BM25 contribution, because the length denominator
is large. The constant \(\delta\) guarantees that every matching term
contributes at least \(\delta\,\mathrm{idf}(t)\). The price is that a document
matching many query terms collects \(\delta\) many times, so \(\delta\) has to
be tuned rather than assumed. Setting \(\delta=0\) recovers (12) exactly; the
demo asserts that the two matrices agree.

### LTC: the SMART scheme

SMART names a weighting by three letters: term frequency, IDF, and
normalisation. `ltc` is logarithmic TF, IDF, cosine. The weight is

$$
w_{td} = (1+\ln X_{td})\,\ln\frac{N}{\mathrm{df}(t)}
\\qquad (17)$$

for a present term, followed by the same L2 normalisation as (7). The IDF is
the classic unsmoothed one, so a term in every document has weight zero. For
the demo, \(\mathrm{idf}_{\mathrm{ltc}}(a)=\ln(3/2)=0.405465\) and
\(\mathrm{idf}_{\mathrm{ltc}}(d)=\ln 3=1.098612\). In document 2, both \(b\)
and \(d\) occur once, so the ratio of their weights is exactly
\(\ln 3/\ln(3/2)=2.709511\), which the demo prints.

### From weights to a ranking

Every variant produces a document matrix \(W\in R^{N\times V}\). A query
produces a vector \(w_q\in R^{V}\), and the score vector is

$$
s = W w_q.
\\qquad (18)$$

The top-\(k\) documents are the \(k\) largest entries of \(s\). The
implementation uses a stable argsort of \(-s\), so ties keep corpus order;
that makes the demo deterministic and the output reproducible.

## Code walkthrough

### Validating the corpus

The input is already tokenised. `_check_docs` enforces that shape and copies
the rows, because the vectoriser stores the training corpus and should not
hold a reference to a caller's mutable list:

```python
def _check_docs(docs, *, require_nonempty: bool = False) -> list:
    """Validate a corpus of token lists and return plain Python lists."""
    if not isinstance(docs, (list, tuple)):
        raise ValueError("docs must be a list of token lists")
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
    if require_nonempty and not out:
        raise ValueError("docs must contain at least one document")
    return out
```

Rejecting an empty string is not pedantry: it would become a vocabulary entry
that every tokeniser can produce by accident, and its IDF would be meaningless.
A bare string is rejected as a document because iterating it would silently
turn `"cat"` into three one-character tokens.

### Counts and the three transforms

`_counts` is the only place where tokens become numbers. Unseen tokens are
skipped, which is what gives the vectoriser its fixed vocabulary:

```python
def _counts(docs, vocab: dict) -> np.ndarray:
    """Raw term counts, shape (len(docs), len(vocab)); unseen tokens drop."""
    x = np.zeros((len(docs), len(vocab)))
    for i, doc in enumerate(docs):
        for token in doc:
            j = vocab.get(token)
            if j is not None:
                x[i, j] += 1.0
    return x
```

The count matrix is dense. That is the right call for a three-document demo
and the wrong call for a real collection, where a sparse matrix is essential;
the arithmetic is identical, but the zero entries cost memory. The doc's
complexity section returns to this point.

The two transforms are one line each, but both have a zero-handling detail
that a naive implementation gets wrong:

```python
def _log_tf(x: np.ndarray) -> np.ndarray:
    """1 + log(tf) where tf > 0, and 0 elsewhere."""
    return np.where(x > 0.0, 1.0 + np.log(np.maximum(x, 1.0)), 0.0)


def _l2(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0.0)
```

`np.log(0)` is negative infinity, and an absent term must have weight zero, not
minus infinity. Raising the argument to one before the logarithm and masking
afterwards is the safe form. In `_l2`, `np.divide` with a `where` mask avoids a
division by zero for an empty document or a row whose every term has zero IDF;
the `out` argument keeps the masked entries at zero.

### Fitting the statistics

`fit` builds the vocabulary, counts, document frequencies and mean length,
then computes the three IDF vectors. One dictionary is shared by every
variant, so `a` is column 0 whether the model is `tf` or `bm25`:

```python
    def fit(self, docs) -> TfidfVectorizer:
        """Learn the vocabulary and corpus statistics, then weight `docs`."""
        docs = _check_docs(docs, require_nonempty=True)
        vocab = sorted({token for doc in docs for token in doc})
        if not vocab:
            raise ValueError("training corpus has no tokens")
        self.vocabulary_ = {token: i for i, token in enumerate(vocab)}
        self.n_features_ = len(vocab)
        self.n_documents_ = len(docs)

        counts = _counts(docs, self.vocabulary_)
        self.document_frequency_ = (counts > 0.0).sum(axis=0).astype(float)
        lengths = np.array([len(doc) for doc in docs], dtype=float)
        self.average_length_ = float(lengths.mean())

        n = float(self.n_documents_)
        df = self.document_frequency_
        if self.smooth_idf:
            self.idf_ = np.log((1.0 + n) / (1.0 + df)) + 1.0
        else:
            self.idf_ = np.log(n / df)
        self.ltc_idf_ = np.log(n / df)
        self.bm25_idf_ = np.log(1.0 + (n - df + 0.5) / (df + 0.5))

        self.matrix_ = self.transform(docs)
        return self
```

Sorting the vocabulary is what makes the output deterministic: a Python set
would give the same columns in a different order on a different run, and the
dense matrix printed by the demo would change. The document frequency is
`(counts > 0).sum(axis=0)`, not `counts.sum(axis=0)`, because it counts
documents.

The last line is a second pass: `transform` recomputes the counts and applies
`_weigh`. That costs an extra \(O(L)\) scan, which is negligible next to the
matrix allocation, and it keeps one code path for training and test documents.
`fit_transform` is the same call with the stored matrix returned.

### The weighting switch

All seven variants meet in `_weigh`. The first five branches are closed forms;
the fall-through is the BM25 family, which needs the document lengths:

```python
    def _weigh(self, counts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """Apply the selected variant to a count matrix."""
        if self.variant == "tf":
            return counts.copy()
        if self.variant == "idf":
            return (counts > 0.0) * self.idf_
        if self.variant == "tfidf":
            return _l2(counts * self.idf_)
        if self.variant == "sublinear_tf":
            return _l2(_log_tf(counts) * self.idf_)
        if self.variant == "ltc":
            return _l2(_log_tf(counts) * self.ltc_idf_)

        denominator = counts + self.k1 * (
            1.0 - self.b + self.b * lengths[:, None] / self.average_length_
        )
        denominator = np.where(denominator > 0.0, denominator, 1.0)
        weights = self.bm25_idf_ * counts * (self.k1 + 1.0) / denominator
        if self.variant == "bm25_plus":
            weights = weights + (counts > 0.0) * self.delta * self.bm25_idf_
        return weights
```

The denominator is positive for every non-empty document: the first term is
non-negative and the second is at least \(k_1(1-b)\ge 0\). It can be zero for
an empty document when \(b=1\), because \(L_d=0\) removes the length term too.
The `np.where` guard replaces that zero with one; the numerator is zero there,
so the row stays zero rather than becoming \(0/0\). For an absent term the
numerator is zero as well, so absent terms stay absent without a special case.

The BM25+ line indexes `self.bm25_idf_` rather than `self.idf_`. That matters:
the two IDFs are different functions, and mixing them is an easy way to get a
model that looks almost right and ranks slightly wrong.

`transform` computes the length from the original token list, not from the
count row, so unknown tokens still count towards a document's length:

```python
    def transform(self, docs) -> np.ndarray:
        """Weight new documents against the fitted vocabulary.

        Unknown tokens are ignored; they contribute nothing to the row.
        """
        if self.vocabulary_ is None:
            raise ValueError("call fit before transform")
        docs = _check_docs(docs)
        counts = _counts(docs, self.vocabulary_)
        lengths = np.array([len(doc) for doc in docs], dtype=float)
        return self._weigh(counts, lengths)
```

That distinction only shows up for out-of-vocabulary tokens, but it is the
correct length for BM25: a document with 100 unknown tokens and one known one
is a long document, even though its count row is sparse.

### Querying and top-k

`score` special-cases the query weighting. BM25 uses raw query counts, `idf`
uses binary presence, and the cosine variants reuse `transform` so the query
is weighted and normalised like a document:

```python
    def score(self, query) -> np.ndarray:
        """Similarity of `query` to every training document, shape (N,)."""
        if self.vocabulary_ is None:
            raise ValueError("call fit before score")
        query = _check_docs([query])[0]
        if self.variant in ("bm25", "bm25_plus"):
            q = _counts([query], self.vocabulary_)[0]
            return self.matrix_ @ q
        if self.variant == "idf":
            q = (_counts([query], self.vocabulary_)[0] > 0.0).astype(float)
            return self.matrix_ @ q
        q = self.transform([query])[0]
        return self.matrix_ @ q
```

Why the special cases? For `tfidf`, weighting the query by IDF is standard
cosine TF-IDF: both vectors live in the same space. For `idf`, the document
side is already binary-times-IDF; weighting the query the same way would square
the IDF and turn the score into a sum of \(\mathrm{idf}^2\). The score would
still rank, but it would no longer be the quantity the name suggests. The
special case makes the variant's arithmetic match its definition.

`top_k` is a stable sort, so a zero-score query returns the corpus in order and
a tie between two documents is broken by position:

```python
    def top_k(self, query, k: int = 3) -> np.ndarray:
        """Indices of the `k` highest-scoring training documents."""
        if self.vocabulary_ is None:
            raise ValueError("call fit before top_k")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise ValueError("k must be an integer")
        if k < 1 or k > self.n_documents_:
            raise ValueError(f"k must lie in [1, {self.n_documents_}]")
        scores = self.score(query)
        return np.argsort(-scores, kind="stable")[:int(k)]
```

The `isinstance(k, bool)` guard is not decorative: `True` is an integer in
Python, and a caller who passes `k=True` almost certainly meant something
else. The default `k=3` matches the demo corpus size.

### What the demo checks

The raw count block is the identity check: with `variant="tf"` the matrix must
be the corpus in numeric form. The vocabulary is sorted, so the columns are
`a, b, c, d`:

```text
== raw term frequency ==
[[2. 1. 0. 0.]
 [1. 0. 1. 0.]
 [0. 1. 1. 1.]]
  query ['a', 'b'] scores [3. 1. 1.]
```

The `idf` block checks both the values and the fact that the score of a query
term is not squared. Document 2 contains `d` once and has unit presence there:

```text
== idf ==
  idf of a, b, c [1.28768207 1.28768207 1.28768207], of d 1.6931471805599454
  query ['d'] scores [0.         0.         1.69314718]
```

The TF-IDF block checks a row against equation (7) and then the ranking. The
query `["a"]` scores document 0 highest because it contains `a` twice; document
1 contains it once; document 2 does not contain it at all:

```text
== tf-idf ==
  query ['a'] scores [0.8944 0.7071 0.    ]
```

The sublinear block checks the exact ratio predicted by equation (9). Both
terms have the same IDF in this corpus, so the ratio isolates the TF transform:

```text
== sublinear tf ==
  weight ratio for a over b 1.693147
```

The BM25 block substitutes the demo numbers into equation (12), then checks
that a shorter document beats a longer one when both contain the query term
once. With `b=0.75`, length is a penalty, not a tie-breaker:

```text
== BM25 ==
  query ['a'] doc 0 score 0.645499 (closed form 0.645499)
  query ['c'] scores [0.     0.5296 0.445 ]
```

The BM25+ block verifies the offset and the limiting case. The score
difference is exactly \(\delta\,\mathrm{idf}(a)\), and setting \(\delta=0\)
reproduces the BM25 matrix:

```text
== BM25+ ==
  delta=1 adds 0.470004 (closed form 0.470004)
```

The `ltc` block checks the classic IDF and the weight ratio in document 2,
where `b` and `d` both occur once. The ratio is the ratio of their IDFs:

```text
== ltc ==
  weight ratio for d over b in doc 2 2.709511
```

The invariant block refits the same corpus, checks that the matrix is
identical, checks that an all-unknown query scores zero, checks that every
variant produces a finite \(3\times 4\) matrix, and checks that `b=1` with an
empty document stays finite:

```text
== invariants ==
  refit is identical; unseen query scores zero
  all 7 variants produce finite (3, 4) matrices
  b=1 with an empty document stays finite
```

The refusals cover an unknown variant, a non-bool `smooth_idf`, non-positive
`k1`, `b` outside \([0,1]\), negative `delta`, an empty corpus, a corpus with
no tokens, non-list documents, non-string tokens, empty tokens, calling
`transform`, `score` or `top_k` before `fit`, and invalid `k`. The output is

```text
== refusals ==
  23 of 23 malformed calls refused
```

and the script ends with `tfidf demo passed`.

## Complexity

Let \(N\) be the number of documents, \(V\) the vocabulary size, \(L\) the
total number of tokens, and \(L_q\) the query length.

| Operation | Time | Memory |
|:--|:--|:--|
| Fit statistics | \(O(L + V)\) | \(O(V)\) |
| Weight training matrix | \(O(L + NV)\) | \(O(NV)\) |
| Transform new documents | \(O(L' + N'V)\) | \(O(N'V)\) |
| Score a query | \(O(L_q + NV)\) | \(O(V)\) |
| Top-\(k\) | \(O(N\log N)\) | \(O(N)\) |

The dense count matrix dominates both time and memory. Building it costs one
pass over the tokens, but multiplying it by IDF and normalising every row
touches all \(NV\) entries. Scoring is a dense matrix-vector product for the
same reason: even though a query has a handful of terms, the implementation
does not exploit the sparsity.

That is the honest trade-off. For a vocabulary of \(10^4\) terms and \(10^4\)
documents, the matrix has \(10^8\) entries, which is already 800 MB in float64.
A real vectoriser stores the counts sparsely (CSR), scores with a sparse
matrix-vector product, and never materialises the zeros. The arithmetic in
`_weigh` is unchanged; only the storage changes. The demo and the atom keep the
dense form because the code stays short enough to read.

`top_k` sorts all \(N\) scores. A heap or `np.argpartition` would reduce it to
\(O(N + k\log k)\); the stable full sort is used because it gives deterministic
tie-breaking and the demo's \(N\) is three.

## Failure modes

**Raw term frequency rewards length.** A document that repeats every term
twice beats a document that says the same thing once, even though the second
is not less relevant. The diagnostic is a scatter plot of score against
document length for a fixed query: if the correlation is strongly positive,
the model is measuring length. The fixes are cosine normalisation, sublinear
TF, or BM25's length prior. The demo's `tf` block shows the raw counts before
any of these corrections.

**Unsmoothed IDF is zero or negative.** The classic \(\ln(N/\mathrm{df})\)
is zero for a term in every document, and the raw Robertson–Spärck Jones form
is negative for \(\mathrm{df}>N/2\). A negative weight means that a document
containing the term is penalised, which can invert the ranking. The diagnostic
is to inspect `idf_` on a corpus with a stopword-like term. This atom uses the
smoothed form (3) for TF-IDF and the shifted form (5) for BM25, so every weight
is non-negative; `ltc` deliberately keeps the zero-at-\(N\) behaviour as part
of the scheme.

**Out-of-vocabulary queries score zero.** The vectoriser drops unknown tokens.
A query whose every term is unseen produces an all-zero score vector, and
`top_k` returns the corpus in its original order — a result that looks like a
ranking but carries no information. The diagnostic is to check
`np.count_nonzero(score(query))`; zero means the query was not understood. The
fix is subword tokenisation, stemming, or a dense retriever that generalises
across surface forms.

**A bag of words cannot see order or negation.** `"not good"` and `"good"`
share the token `good`; `"dog bites man"` and `"man bites dog"` share every
token. The model also cannot distinguish a phrase from the same words scattered
through a document. If order matters, add n-gram features, use a sequence model,
or keep a phrase index alongside the term index.

**Cosine normalisation erases length.** Two documents with the same term
distribution but different lengths receive the same cosine score. That is
usually desired for similarity, but it is wrong when length is part of
relevance — a one-line stub and a full article about the same topic are not
equally useful. The diagnostic is to compare the cosine ranking with a raw
BM25 ranking on the same query; a large disagreement often means length is
carrying signal.

**BM25 parameters are corpus-dependent.** `k1` controls how quickly term
frequency saturates and `b` controls the length penalty. The defaults
\(k_1=1.5\), \(b=0.75\) are a reasonable starting point, not a universal
answer; a corpus of short queries and long documents often wants a smaller
\(b\), and a corpus of repeated boilerplate wants a smaller \(k_1\). The
diagnostic is a sweep on a held-out query set; report the metric, not the
parameter.

**BM25+ can let the offset dominate.** The constant \(\delta\) is added for
every present query term, so a long document that matches many terms collects
many offsets even when each saturated term is small. Setting \(\delta\) too
high turns BM25+ into a coverage counter. The diagnostic is to compare the
BM25+ ranking with BM25 at \(\delta=0\); if the top-10 changes completely, the
offset is doing more work than the term frequencies.

**IDF fitted on the test set leaks information.** In a classification pipeline,
fitting the vectoriser on all documents lets the test documents influence the
document frequencies, which is a subtle but real leak. The fix is to fit on
the training split and call `transform` on the test split; unknown test terms
are dropped, which is the correct behaviour for a fixed vocabulary. In a search
engine the collection is the corpus, so fitting on all documents is intended;
the distinction is the task, not the code.

**The dense matrix does not scale.** \(N=10^5\) documents and \(V=10^6\) terms
is \(10^{11}\) entries, which no machine will hold. The diagnostic is the
allocation itself: if `np.zeros((N, V))` fails or swaps, the design is wrong.
Use a sparse matrix, hashing tricks, or a two-stage retriever that first prunes
documents with an inverted index.

## Applications

**Full-text search.** BM25 is the default ranking function in Lucene,
Elasticsearch, OpenSearch and SQLite's FTS5. The implementation here is the
same formula those systems use, with the same two knobs. A search engine adds
an inverted index, compression, phrase queries and distributed scoring around
it; the core score is equation (12).

**Hybrid retrieval for RAG.** A dense embedding retriever is good at paraphrase
and bad at exact names, identifiers and rare tokens; BM25 is the reverse.
Production retrieval-augmented generation systems run both and fuse the ranked
lists with reciprocal rank fusion or a learned re-ranker. The BM25 half is
often this atom plus an inverted index.

**Document similarity and deduplication.** Cosine TF-IDF is a strong baseline
for near-duplicate detection, clustering and topic labelling. It is cheap,
interpretable, and does not need a GPU. The failure mode is vocabulary
mismatch: two documents about the same thing in different words score low, so
deduplication usually combines it with shingling or embeddings.

**Text classification baselines.** TF-IDF plus a linear classifier is still the
first baseline on most text-classification tasks, and on small datasets it is
often within a few points of a fine-tuned transformer. The vectoriser is fitted
on the training split; the classifier sees a fixed sparse representation.

**Keyword extraction.** Ranking terms by TF-IDF within a document, or by
BM25 against the rest of the collection, surfaces characteristic words. The
method is unsupervised and language-independent given a tokeniser, which makes
it useful for a first pass over an unfamiliar corpus.

**Content-based recommendation.** A user profile and an item description can
both be term vectors; cosine similarity ranks items for a user. The approach
ignores collaborative signal, so it is a cold-start or hybrid feature rather
than a complete recommender.

**Where it is a trap.** Synonyms, morphological variants, multilingual text,
negation and word order all break the bag-of-words assumption. A query for
"physician" will not match a document that only says "doctor" unless stemming
or subword features bridge the gap. The right tool there is a dense retriever or
a hybrid, not a larger IDF exponent.

## References

1. Spärck Jones, K. *A Statistical Interpretation of Term Specificity and Its
   Application in Retrieval.* Journal of Documentation, 28(1):11–21, 1972.
   The origin of inverse document frequency.
2. Salton, G. and Buckley, C. *Term-Weighting Approaches in Automatic Text
   Retrieval.* Information Processing & Management, 24(5):513–523, 1988. The
   TF-IDF family and the cosine framework.
3. Robertson, S. and Zaragoza, H. *The Probabilistic Relevance Framework:
   BM25 and Beyond.* Foundations and Trends in Information Retrieval,
   3(4):333–389, 2009. The definitive derivation and parameter discussion.
4. Lv, Y. and Zhai, C. *Lower-Bounding Term Frequency Normalization.*
   Proceedings of CIKM, 2011. BM25+ and the \(\delta\) term.
5. Manning, C., Raghavan, P., and Schütze, H. *Introduction to Information
   Retrieval.* Cambridge University Press, 2008. Chapters 6 and 11 cover
   vector-space scoring and probabilistic retrieval.
6. Trotman, A., Puurula, A., and Burgess, B. *Improvements to BM25 and
   Language Models in Terrier 4.0.* Proceedings of TREC, 2014. Empirical
   comparisons of BM25, BM25L and BM25+.
7. Zhai, C. and Lafferty, J. *A Study of Smoothing Methods for Language Models
   Applied to Information Retrieval.* SIGIR, 2001. The language-model
   alternative that motivates much of the BM25 smoothing discussion.
