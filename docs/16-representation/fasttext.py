"""fastText — subword n-grams for morphology and unseen words.

Chapter:   16-representation
Companion: fasttext.md
Tier 2 · 3 variants: skipgram_subword, cbow_subword, supervised_fasttext
"""

from __future__ import annotations

from functools import partial

import numpy as np

VARIANTS = ("skipgram_subword", "cbow_subword", "supervised_fasttext")

_FNV_OFFSET = 2166136261
_FNV_PRIME = 16777619


def _check_docs(docs) -> list[list[str]]:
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


def _bucket(text: str, buckets: int) -> int:
    """FNV-1a hash of a UTF-8 string, reduced modulo `buckets`.

    The 32-bit FNV-1a constants are fixed, so the mapping is identical on
    every platform and every run.
    """
    value = _FNV_OFFSET
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * _FNV_PRIME) & 0xFFFFFFFF
    return value % buckets


def _subwords(word: str, min_n: int, max_n: int) -> list[str]:
    """Character n-grams of `word` inside boundary markers `<` and `>`.

    The full word is always included, so even a one-letter word has a
    feature. Duplicate strings are removed and the result is sorted, which
    makes the bucket index list deterministic.
    """
    marked = f"<{word}>"
    grams = {word}
    for size in range(min_n, max_n + 1):
        for start in range(len(marked) - size + 1):
            grams.add(marked[start:start + size])
    return sorted(grams)


def _indices(word: str, buckets: int, min_n: int,
             max_n: int) -> list[int]:
    """Bucket ids of every subword of `word`, in sorted subword order."""
    return [_bucket(gram, buckets) for gram in _subwords(word, min_n, max_n)]


def _features(doc: list[str], buckets: int, min_n: int, max_n: int,
              ngram: int) -> np.ndarray:
    """Hashed bag-of-ngrams for one document, shape `(n_features,)`.

    Each token contributes a word feature and its character n-grams.
    Adjacent token pairs contribute a bigram feature when `ngram >= 2`.
    Repeated features are kept: the bag is a multiset.
    """
    out = []
    for token in doc:
        out.append(_bucket("w:" + token, buckets))
        for gram in _subwords(token, min_n, max_n):
            out.append(_bucket("s:" + gram, buckets))
    if ngram >= 2:
        for left, right in zip(doc, doc[1:], strict=False):
            out.append(_bucket("b:" + left + "\x1f" + right, buckets))
    return np.array(out, dtype=int)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a one-dimensional array."""
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def _sigmoid(value: float) -> float:
    """Overflow-safe logistic function for a scalar."""
    if value >= 0.0:
        return 1.0 / (1.0 + np.exp(-value))
    exp = np.exp(value)
    return exp / (1.0 + exp)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; a zero vector scores zero against everything."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(a @ b / denominator)


def _positive_int(value, name: str, minimum: int = 1) -> int:
    """Validate an integer argument and return a plain `int`."""
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, bool) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class FastText:
    """Subword embeddings and a subword bag-of-ngrams classifier.

    `fit(docs)` trains an unsupervised variant; `fit(docs, labels)` trains
    `supervised_fasttext`. The vocabulary is sorted, so indices and
    tie-breaking are reproducible.

    Variants:

    - `skipgram_subword`: predict each context word from the sum of the
      centre word's subword vectors, with negative sampling.
    - `cbow_subword`: predict the centre word from the mean of the context
      words' subword vectors, with negative sampling.
    - `supervised_fasttext`: average the hashed word, character n-gram and
      bigram features of a document, then a linear softmax over labels.

    Unsupervised fits expose `vectors_`, shape `(n_words_, dim)`, the
    subword sum for every word in the vocabulary. `vector` also composes
    a vector for a word outside it, because every non-empty string has
    subwords.
    """

    def __init__(self, *, variant: str = "skipgram_subword", dim: int = 16,
                 window: int = 2, negative: int = 5, epochs: int = 100,
                 learning_rate: float = 0.05, buckets: int = 2048,
                 min_n: int = 3, max_n: int = 6, ngram: int = 2,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.dim = _positive_int(dim, "dim")
        self.window = _positive_int(window, "window")
        self.negative = _positive_int(negative, "negative")
        self.epochs = _positive_int(epochs, "epochs")
        self.buckets = _positive_int(buckets, "buckets")
        self.min_n = _positive_int(min_n, "min_n")
        self.max_n = _positive_int(max_n, "max_n")
        if self.min_n > self.max_n:
            raise ValueError("min_n must not exceed max_n")
        if (not isinstance(ngram, (int, np.integer))
                or isinstance(ngram, bool) or ngram not in (1, 2)):
            raise ValueError("ngram must be 1 or 2")
        self.ngram = int(ngram)
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        self.learning_rate = float(learning_rate)
        self.seed = _positive_int(seed, "seed", minimum=0)

        self.variant = variant
        self.words_ = None
        self.vocabulary_ = None
        self.counts_ = None
        self.n_words_ = None
        self.table_ = None
        self.output_ = None
        self.noise_ = None
        self.vectors_ = None
        self.loss_ = []
        self.classes_ = None
        self.class_to_index_ = None
        self.weights_ = None
        self.bias_ = None
        self.features_ = None

    # -- shared helpers ----------------------------------------------------- #
    def _require_fit(self) -> None:
        if self.table_ is None:
            raise ValueError("fit must be called before inspection")

    def _require_unsupervised(self) -> None:
        if self.variant == "supervised_fasttext":
            raise ValueError("word vectors belong to unsupervised variants")

    def _compose(self, word: str) -> np.ndarray:
        """Sum the subword bucket rows of `word`."""
        indices = _indices(word, self.buckets, self.min_n, self.max_n)
        return self.table_[indices].sum(axis=0)

    def _draw_negatives(self, target: int, rng) -> np.ndarray:
        """Draw distinct noise words, excluding the positive target."""
        probabilities = self.noise_.copy()
        probabilities[target] = 0.0
        probabilities /= probabilities.sum()
        return rng.choice(self.n_words_, size=self.negative,
                          replace=False, p=probabilities)

    def _negative_terms(self, output: np.ndarray, hidden: np.ndarray,
                        positive: int, negatives: np.ndarray):
        """Logistic loss and gradients for one positive and its negatives."""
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

    def _skipgram_terms(self, table: np.ndarray, output: np.ndarray,
                        centre: int, context: int, negatives: np.ndarray):
        """Subword skip-gram loss and gradients for one pair."""
        indices = _indices(self.words_[centre], self.buckets,
                           self.min_n, self.max_n)
        hidden = table[indices].sum(axis=0)
        loss, grad_hidden, grad_output = self._negative_terms(
            output, hidden, context, negatives)
        return loss, grad_hidden, grad_output, indices

    def _cbow_terms(self, table: np.ndarray, output: np.ndarray,
                    centre: int, contexts: list[int],
                    negatives: np.ndarray):
        """Subword CBOW loss and gradients for one example."""
        context_indices = [
            _indices(self.words_[word], self.buckets, self.min_n, self.max_n)
            for word in contexts
        ]
        hidden = np.mean([table[index].sum(axis=0)
                          for index in context_indices], axis=0)
        loss, grad_hidden, grad_output = self._negative_terms(
            output, hidden, centre, negatives)
        return loss, grad_hidden, grad_output, context_indices

    # -- fitting ------------------------------------------------------------ #
    def fit(self, docs, labels=None) -> FastText:
        """Build the vocabulary and train the selected variant.

        `docs` is a list of token lists, shape `(n_docs, n_tokens)` in
        ragged form. Supervised training also needs `labels`, one string
        per document.
        """
        docs = _check_docs(docs)
        if self.variant == "supervised_fasttext":
            return self._fit_supervised(docs, labels)
        if labels is not None:
            raise ValueError("labels are only used by supervised_fasttext")
        docs = [doc for doc in docs if doc]
        if not docs:
            raise ValueError("docs contain no tokens")

        counts = {}
        for doc in docs:
            for token in doc:
                counts[token] = counts.get(token, 0) + 1
        self.words_ = sorted(counts)
        if len(self.words_) < 2:
            raise ValueError("fastText needs at least two distinct words")
        if self.negative >= len(self.words_):
            raise ValueError("negative must be smaller than the vocabulary")
        self.vocabulary_ = {word: i for i, word in enumerate(self.words_)}
        self.n_words_ = len(self.words_)
        self.counts_ = np.array([counts[word] for word in self.words_],
                                dtype=float)

        ids = [[self.vocabulary_[token] for token in doc] for doc in docs]
        if self.variant == "skipgram_subword":
            data = []
            for doc in ids:
                for position, centre in enumerate(doc):
                    low = max(0, position - self.window)
                    high = min(len(doc), position + self.window + 1)
                    for other in range(low, high):
                        if other != position:
                            data.append((centre, doc[other]))
            if not data:
                raise ValueError("no training pairs; use longer documents")
        else:
            data = []
            for doc in ids:
                for position, centre in enumerate(doc):
                    low = max(0, position - self.window)
                    high = min(len(doc), position + self.window + 1)
                    contexts = [doc[other] for other in range(low, high)
                                if other != position]
                    if contexts:
                        data.append((centre, contexts))
            if not data:
                raise ValueError("no training examples; use longer documents")

        rng = np.random.default_rng(self.seed)
        scale = 0.5 / self.dim
        self.table_ = rng.uniform(-scale, scale, (self.buckets, self.dim))
        self.output_ = np.zeros((self.n_words_, self.dim))
        powered = self.counts_ ** 0.75
        self.noise_ = powered / powered.sum()

        self.loss_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(data))
            total = 0.0
            for position in order:
                if self.variant == "skipgram_subword":
                    centre, context = data[position]
                    negatives = self._draw_negatives(context, rng)
                    loss, grad_hidden, grad_output, indices = (
                        self._skipgram_terms(self.table_, self.output_,
                                             centre, context, negatives))
                    for word, gradient in grad_output.items():
                        self.output_[word] -= self.learning_rate * gradient
                    np.add.at(self.table_, indices,
                              -self.learning_rate * grad_hidden)
                else:
                    centre, contexts = data[position]
                    negatives = self._draw_negatives(centre, rng)
                    loss, grad_hidden, grad_output, context_indices = (
                        self._cbow_terms(self.table_, self.output_,
                                         centre, contexts, negatives))
                    for word, gradient in grad_output.items():
                        self.output_[word] -= self.learning_rate * gradient
                    share = -self.learning_rate * grad_hidden / len(contexts)
                    for indices in context_indices:
                        np.add.at(self.table_, indices, share)
                total += loss
            self.loss_.append(total / len(data))

        self.vectors_ = np.stack([self._compose(word) for word in self.words_])
        return self

    def _fit_supervised(self, docs: list[list[str]], labels) -> FastText:
        """Train the hashed bag-of-ngrams classifier."""
        if labels is None:
            raise ValueError("supervised_fasttext needs one label per document")
        if not isinstance(labels, (list, tuple)):
            raise ValueError("labels must be a list of strings")
        if len(labels) != len(docs):
            raise ValueError("labels must match docs in length")
        pairs = []
        for doc, label in zip(docs, labels, strict=False):
            if not isinstance(label, str):
                raise ValueError("labels must be strings")
            if label == "":
                raise ValueError("labels must be non-empty")
            if doc:
                pairs.append((doc, label))
        if not pairs:
            raise ValueError("docs contain no tokens")
        docs = [doc for doc, _ in pairs]
        labels = [label for _, label in pairs]
        self.classes_ = sorted(set(labels))
        if len(self.classes_) < 2:
            raise ValueError("supervised_fasttext needs at least two classes")
        self.class_to_index_ = {
            label: i for i, label in enumerate(self.classes_)
        }

        counts = {}
        for doc in docs:
            for token in doc:
                counts[token] = counts.get(token, 0) + 1
        self.words_ = sorted(counts)
        self.vocabulary_ = {word: i for i, word in enumerate(self.words_)}
        self.n_words_ = len(self.words_)
        self.counts_ = np.array([counts[word] for word in self.words_],
                                dtype=float)
        self.features_ = [
            _features(doc, self.buckets, self.min_n, self.max_n, self.ngram)
            for doc in docs
        ]
        targets = np.array([self.class_to_index_[label] for label in labels])

        rng = np.random.default_rng(self.seed)
        scale = 0.5 / self.dim
        self.table_ = rng.uniform(-scale, scale, (self.buckets, self.dim))
        self.weights_ = rng.uniform(-scale, scale,
                                    (self.dim, len(self.classes_)))
        self.bias_ = np.zeros(len(self.classes_))

        self.loss_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(docs))
            total = 0.0
            for position in order:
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
            self.loss_.append(total / len(docs))
        return self

    # -- inspection --------------------------------------------------------- #
    def vector(self, word: str) -> np.ndarray:
        """Subword vector of `word`, shape `(dim,)`. Works for OOV words."""
        self._require_fit()
        self._require_unsupervised()
        if not isinstance(word, str):
            raise ValueError("word must be a string")
        if word == "":
            raise ValueError("word must be non-empty")
        index = self.vocabulary_.get(word)
        if index is not None:
            return self.vectors_[index]
        return self._compose(word)

    def similarity(self, word_a: str, word_b: str) -> float:
        """Cosine similarity between two words, including unseen words."""
        return _cosine(self.vector(word_a), self.vector(word_b))

    def most_similar(self, word: str, k: int = 3) -> list[tuple[str, float]]:
        """The `k` nearest vocabulary words to `word`, best first."""
        self._require_fit()
        self._require_unsupervised()
        if not isinstance(word, str):
            raise ValueError("word must be a string")
        if word == "":
            raise ValueError("word must be non-empty")
        k = _positive_int(k, "k")
        available = self.n_words_ - (1 if word in self.vocabulary_ else 0)
        if k > available:
            raise ValueError(f"k must be at most {available}")
        query = self.vector(word)
        denominator = np.linalg.norm(self.vectors_, axis=1) * np.linalg.norm(
            query)
        scores = np.divide(self.vectors_ @ query, denominator,
                           out=np.zeros(self.n_words_, dtype=float),
                           where=denominator > 0.0)
        if word in self.vocabulary_:
            scores[self.vocabulary_[word]] = -np.inf
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.words_[i], float(scores[i])) for i in order]

    def document_vector(self, doc: list[str]) -> np.ndarray:
        """Mean hashed-feature vector of one document, shape `(dim,)`."""
        self._require_fit()
        if self.variant != "supervised_fasttext":
            raise ValueError("document vectors belong to supervised_fasttext")
        row = _check_docs([doc])[0]
        if not row:
            raise ValueError("document must contain at least one token")
        features = _features(row, self.buckets, self.min_n, self.max_n,
                             self.ngram)
        return self.table_[features].mean(axis=0)

    def predict_proba(self, doc: list[str]) -> np.ndarray:
        """Class probabilities for one document, shape `(n_classes,)`."""
        self._require_fit()
        if self.variant != "supervised_fasttext":
            raise ValueError("predict_proba belongs to supervised_fasttext")
        hidden = self.document_vector(doc)
        return _softmax(self.weights_.T @ hidden + self.bias_)

    def predict(self, doc: list[str]) -> str:
        """The most likely label for one document."""
        probabilities = self.predict_proba(doc)
        return self.classes_[int(np.argmax(probabilities))]


def _morphology_corpus() -> list[list[str]]:
    """Four copies of each stem's paradigm; `walked` is held out."""
    stems = ["walk", "jump", "play", "talk", "read", "help"]
    suffixes = ["ing", "ed", "er", "s"]
    docs = []
    for stem in stems:
        forms = [stem + suffix for suffix in suffixes]
        if stem == "walk":
            forms = [form for form in forms if form != "walked"]
        for _ in range(4):
            docs.append(forms)
    return docs


def _classification_corpus():
    """Training bags from three suffixes; test bags from held-out `ed`."""
    groups = {
        "motion": ["walk", "jump", "play"],
        "thought": ["read", "talk", "learn"],
    }
    suffixes = ["ing", "er", "s"]
    docs, labels = [], []
    for label, stems in groups.items():
        for shift in range(9):
            words = [stems[(shift + j) % 3] + suffixes[(shift + j) % 3]
                     for j in range(4)]
            docs.append(words)
            labels.append(label)
    test_docs, test_labels = [], []
    for label, stems in groups.items():
        for stem in stems:
            test_docs.append([stem + "ed"])
            test_labels.append(label)
    return docs, labels, test_docs, test_labels


def _numerical_grad(loss, matrix: np.ndarray, i: int, j: int = 0,
                    eps: float = 1e-6) -> float:
    """Central difference of `loss` in one entry of a 1-D or 2-D array."""
    if matrix.ndim == 1:
        old = matrix[i]
        matrix[i] = old + eps
        plus = loss()
        matrix[i] = old - eps
        minus = loss()
        matrix[i] = old
    else:
        old = matrix[i, j]
        matrix[i, j] = old + eps
        plus = loss()
        matrix[i, j] = old - eps
        minus = loss()
        matrix[i, j] = old
    return (plus - minus) / (2.0 * eps)


def demo() -> None:
    print("== subword geometry ==")
    grams = _subwords("walking", 3, 4)
    print(f"  <walking> has {len(grams)} unique n-grams")
    print(f"  first few {grams[:6]}")
    assert "walking" in grams
    assert "wal" in grams and "alk" in grams
    assert "<wa" in grams and "ing>" in grams
    assert all(len(gram) in (3, 4) or gram == "walking" for gram in grams)
    assert grams == sorted(set(grams))
    assert _subwords("walking", 3, 4) == grams
    low = _subwords("a", 7, 9)
    assert low == ["a"]
    print(f"  short word 'a' with min_n 7 falls back to {low}")

    buckets = 101
    first = _bucket("walking", buckets)
    second = _bucket("walking", buckets)
    assert first == second and 0 <= first < buckets
    assert _bucket("walk", buckets) != _bucket("walking", buckets)
    indices = _indices("walking", buckets, 3, 4)
    assert min(indices) >= 0 and max(indices) < buckets
    print(f"  'walking' maps to {len(indices)} buckets, first {indices[0]}")
    collided = _indices("walking", 8, 3, 4)
    print(f"  with 8 buckets, {len(collided)} features share "
          f"{len(set(collided))} slots")
    assert len(set(collided)) < len(collided)

    print("\n== negative-sampling loss ==")
    tiny = [["abc", "abd", "abe"], ["abc", "abd", "abe"]]
    check = FastText(variant="skipgram_subword", dim=3, window=1,
                     negative=2, epochs=1, buckets=64, seed=3).fit(tiny)
    centre = check.vocabulary_["abc"]
    context = check.vocabulary_["abd"]
    negatives = np.array([check.vocabulary_["abe"]])
    loss, grad_hidden, grad_output, indices = check._skipgram_terms(
        check.table_, check.output_, centre, context, negatives)
    hidden = check.table_[indices].sum(axis=0)
    expected = (float(np.logaddexp(0.0, -check.output_[context] @ hidden))
                + float(np.logaddexp(0.0,
                                     check.output_[negatives[0]] @ hidden)))
    print(f"  pair loss {loss:.6f} (closed form {expected:.6f})")
    assert abs(loss - expected) < 1e-12
    assert grad_hidden.shape == (3,)
    assert set(grad_output) == {context, int(negatives[0])}

    def pair_loss():
        return check._skipgram_terms(check.table_, check.output_, centre,
                                     context, negatives)[0]

    positive_error = abs(_numerical_grad(pair_loss, check.output_, context, 0)
                         - grad_output[context][0])
    negative = int(negatives[0])
    negative_error = abs(_numerical_grad(pair_loss, check.output_, negative, 0)
                         - grad_output[negative][0])
    print(f"  output-row gradient errors {positive_error:.1e}, "
          f"{negative_error:.1e}")
    assert max(positive_error, negative_error) < 1e-6

    print("\n== gradient checks ==")
    checks = {
        "skipgram_subword": lambda: check._skipgram_terms(
            check.table_, check.output_, centre, context, negatives),
        "cbow_subword": lambda: check._cbow_terms(
            check.table_, check.output_, centre, [context], negatives),
    }
    errors = []
    for name, terms in checks.items():
        loss_value, grad_hidden, _, index_lists = terms()
        grad_table = np.zeros_like(check.table_)
        if name == "skipgram_subword":
            np.add.at(grad_table, index_lists, grad_hidden)
            lookup = index_lists
        else:
            share = grad_hidden / 1
            for index in index_lists:
                np.add.at(grad_table, index, share)
            lookup = index_lists[0]
        loss_fn = partial(lambda terms=terms: terms()[0])
        for j in range(check.dim):
            errors.append(abs(_numerical_grad(loss_fn, check.table_,
                                              lookup[0], j)
                              - grad_table[lookup[0], j]))
        print(f"  {name:20s} first-bucket error "
              f"{errors[-check.dim]:.1e}")
    worst = float(max(errors))
    print(f"  worst subword-table error {worst:.1e} over {len(errors)} "
          "entries")
    assert worst < 1e-6

    print("\n== supervised loss and gradient ==")
    sup_docs = [["walking", "plays"], ["reading", "talks"]]
    sup_labels = ["motion", "thought"]
    clf = FastText(variant="supervised_fasttext", dim=4, epochs=1,
                   buckets=64, seed=2).fit(sup_docs, sup_labels)
    features = clf.features_[0]
    target = clf.class_to_index_["motion"]
    hidden = clf.table_[features].mean(axis=0)
    probabilities = _softmax(clf.weights_.T @ hidden + clf.bias_)
    expected = -float(np.log(probabilities[target] + 1e-12))
    grad_logits = probabilities.copy()
    grad_logits[target] -= 1.0
    grad_hidden = clf.weights_ @ grad_logits
    grad_table = np.zeros_like(clf.table_)
    np.add.at(grad_table, features, grad_hidden / len(features))
    print(f"  cross-entropy {expected:.6f} for a two-class bag")
    assert abs(expected + float(np.log(probabilities[target]))) < 1e-9

    def softmax_loss():
        hidden_now = clf.table_[features].mean(axis=0)
        probs = _softmax(clf.weights_.T @ hidden_now + clf.bias_)
        return -float(np.log(probs[target] + 1e-12))

    errors = [abs(_numerical_grad(softmax_loss, clf.table_, features[0], j)
                  - grad_table[features[0], j]) for j in range(clf.dim)]
    errors += [abs(_numerical_grad(softmax_loss, clf.weights_, i, 0)
                   - np.outer(hidden, grad_logits)[i, 0])
               for i in range(clf.dim)]
    errors.append(abs(_numerical_grad(softmax_loss, clf.bias_, target)
                      - grad_logits[target]))
    worst = float(max(errors))
    print(f"  worst classifier error {worst:.1e} over {len(errors)} entries")
    assert worst < 1e-6

    print("\n== training loss ==")
    docs = _morphology_corpus()
    models = {}
    for variant in ("skipgram_subword", "cbow_subword"):
        model = FastText(variant=variant, dim=16, window=2, negative=5,
                         epochs=200, learning_rate=0.05, buckets=2048,
                         seed=0).fit(docs)
        models[variant] = model
        first, last = model.loss_[0], model.loss_[-1]
        print(f"  {variant:20s} {first:.4f} -> {last:.4f}")
        assert len(model.loss_) == 200
        assert last < 0.6 * first
        assert np.isfinite(model.vectors_).all()
    assert models["skipgram_subword"].n_words_ == 23

    print("\n== out-of-vocabulary geometry ==")
    stems = ["walk", "jump", "play", "talk", "read", "help"]
    suffixes = ["ing", "ed", "er", "s"]
    skipgram = models["skipgram_subword"]
    cbow = models["cbow_subword"]
    assert "walked" not in skipgram.vocabulary_
    assert "walked" not in cbow.vocabulary_

    def prototype(model, stem):
        forms = [stem + suffix for suffix in suffixes
                 if not (stem == "walk" and suffix == "ed")]
        return np.mean([model.vector(form) for form in forms], axis=0)

    query = skipgram.vector("walked")
    stem_scores = {
        stem: _cosine(query, prototype(skipgram, stem)) for stem in stems
    }
    print("  skip-gram OOV stem scores "
          + " ".join(f"{stem} {score:.3f}"
                     for stem, score in stem_scores.items()))
    assert max(stem_scores, key=stem_scores.get) == "walk"
    assert stem_scores["walk"] - max(
        score for stem, score in stem_scores.items() if stem != "walk") > 0.2
    nearest = skipgram.most_similar("walked", 3)
    print(f"  nearest to OOV 'walked': "
          f"{[(word, round(score, 3)) for word, score in nearest]}")
    assert all(word in ("walking", "walker", "walks") for word, _ in nearest)

    query = cbow.vector("walked")
    suffix_scores = {}
    for suffix in suffixes:
        group = [stem + suffix for stem in stems
                 if not (stem == "walk" and suffix == "ed")]
        suffix_scores[suffix] = float(np.mean(
            [_cosine(query, cbow.vector(word)) for word in group]))
    print("  CBOW OOV suffix scores "
          + " ".join(f"{suffix} {score:.3f}"
                     for suffix, score in suffix_scores.items()))
    assert max(suffix_scores, key=suffix_scores.get) == "ed"
    nearest = cbow.most_similar("walked", 3)
    print(f"  nearest to OOV 'walked': "
          f"{[(word, round(score, 3)) for word, score in nearest]}")
    assert all(word.endswith("ed") for word, _ in nearest)

    print("\n== supervised classification ==")
    train_docs, train_labels, test_docs, test_labels = (
        _classification_corpus())
    classifier = FastText(variant="supervised_fasttext", dim=16, epochs=200,
                          learning_rate=0.1, buckets=2048, seed=0).fit(
        train_docs, train_labels)
    print(f"  {len(train_docs)} training bags, "
          f"{len(test_docs)} held-out bags")
    print(f"  loss {classifier.loss_[0]:.4f} -> {classifier.loss_[-1]:.4f}")
    assert classifier.loss_[-1] < 0.02
    train_accuracy = float(np.mean([
        classifier.predict(doc) == label
        for doc, label in zip(train_docs, train_labels, strict=False)
    ]))
    test_accuracy = float(np.mean([
        classifier.predict(doc) == label
        for doc, label in zip(test_docs, test_labels, strict=False)
    ]))
    print(f"  train accuracy {train_accuracy:.3f}, "
          f"test accuracy {test_accuracy:.3f}")
    assert train_accuracy == 1.0 and test_accuracy == 1.0
    for doc in test_docs:
        assert doc[0] not in classifier.vocabulary_
    example = test_docs[0]
    probabilities = classifier.predict_proba(example)
    print(f"  {example} -> {classifier.classes_} "
          f"{np.round(probabilities, 3)}")
    assert np.isclose(probabilities.sum(), 1.0)
    assert classifier.predict(example) == test_labels[0]

    print("\n== determinism ==")
    again = FastText(variant="skipgram_subword", dim=16, window=2,
                     negative=5, epochs=200, learning_rate=0.05,
                     buckets=2048, seed=0).fit(docs)
    assert np.array_equal(again.table_, skipgram.table_)
    assert np.array_equal(again.vectors_, skipgram.vectors_)
    other = FastText(variant="skipgram_subword", dim=16, window=2,
                     negative=5, epochs=200, learning_rate=0.05,
                     buckets=2048, seed=1).fit(docs)
    assert not np.array_equal(other.table_, skipgram.table_)
    again_clf = FastText(variant="supervised_fasttext", dim=16, epochs=200,
                         learning_rate=0.1, buckets=2048, seed=0).fit(
        train_docs, train_labels)
    assert np.array_equal(again_clf.weights_, classifier.weights_)
    print("  same seed is identical; a different seed is not")

    print("\n== refusals ==")
    bad = [
        lambda: FastText(variant="fasttext"),
        lambda: FastText(dim=0),
        lambda: FastText(dim=1.5),
        lambda: FastText(window=0),
        lambda: FastText(negative=0),
        lambda: FastText(epochs=0),
        lambda: FastText(learning_rate=0.0),
        lambda: FastText(buckets=0),
        lambda: FastText(min_n=0),
        lambda: FastText(min_n=4, max_n=3),
        lambda: FastText(ngram=3),
        lambda: FastText(seed=-1),
        lambda: FastText(negative=5).fit([["a", "b"]]),
        lambda: FastText().fit([]),
        lambda: FastText().fit("abc"),
        lambda: FastText().fit(["abc"]),
        lambda: FastText().fit([["a", 1]]),
        lambda: FastText().fit([[""]]),
        lambda: FastText().fit([[], []]),
        lambda: FastText().fit([["a"]]),
        lambda: FastText().fit([["a"], ["b"]]),
        lambda: FastText().fit([["a", "b"]], labels=["x", "y"]),
        lambda: FastText().vector("a"),
        lambda: FastText().fit([["a", "b"]]).vector(""),
        lambda: FastText().fit([["a", "b"]]).vector(3),
        lambda: FastText().fit([["a", "b"]]).similarity("a", 3),
        lambda: FastText().fit([["a", "b"]]).most_similar("a", 0),
        lambda: FastText().fit([["a", "b"]]).most_similar("a", 2),
        lambda: FastText().fit([["a", "b"]]).most_similar("a", 1.5),
        lambda: FastText(variant="supervised_fasttext").fit([["a", "b"]]),
        lambda: FastText(variant="supervised_fasttext").fit(
            [["a"], ["b"]], labels=["x"]),
        lambda: FastText(variant="supervised_fasttext").fit(
            [["a"], ["b"]], labels=["x", 1]),
        lambda: FastText(variant="supervised_fasttext").fit(
            [["a"], ["b"]], labels=["", ""]),
        lambda: FastText(variant="supervised_fasttext").fit(
            [["a"], ["b"]], labels=["x", "x"]),
        lambda: FastText(variant="supervised_fasttext").predict([["a"]]),
        lambda: FastText().predict([["a"]]),
        lambda: FastText().fit([["a", "b"]]).document_vector([["a"]]),
        lambda: FastText(variant="supervised_fasttext").fit(
            [["a"], ["b"]], labels=["x", "y"]).vector("a"),
        lambda: FastText(variant="supervised_fasttext").fit(
            [["a"], ["b"]], labels=["x", "y"]).predict([]),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\nfasttext demo passed")


if __name__ == "__main__":
    demo()
