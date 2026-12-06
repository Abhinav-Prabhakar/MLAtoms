"""GloVe — global co-occurrence counts, factorised by weighted least squares.

Chapter:   16-representation
Companion: glove.md
Tier 2 · 3 variants: glove, glove_tfidf, cooccurrence
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("glove", "glove_tfidf", "cooccurrence")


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


def _cooccurrence(docs, vocab: dict, window: int) -> np.ndarray:
    """Distance-weighted co-occurrence counts, shape (V, V).

    A context `offset` positions away contributes ``1 / offset``; the
    window is symmetric, so the matrix is symmetric.
    """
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


def _weight(counts: np.ndarray, x_max: float, alpha: float) -> np.ndarray:
    """GloVe's weighting function f(x), elementwise on positive counts."""
    scaled = np.minimum(1.0, (counts / x_max) ** alpha)
    return np.where(counts > 0.0, scaled, 0.0)


def _ppmi(counts: np.ndarray) -> np.ndarray:
    """Positive pointwise mutual information of a count matrix."""
    total = counts.sum()
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((counts * total) / (row * col))
    pmi = np.where(counts > 0.0, pmi, 0.0)
    return np.maximum(pmi, 0.0)


def _ppmi_svd(counts: np.ndarray, dim: int) -> np.ndarray:
    """Truncated PPMI factorisation, shape (V, dim).

    The embedding is ``U[:, :dim] * sqrt(S[:dim])``. Signs are fixed so
    the largest absolute loading in each component is positive.
    """
    matrix = _ppmi(counts)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    u = u[:, :dim]
    s = s[:dim]
    for component in range(u.shape[1]):
        pivot = int(np.argmax(np.abs(u[:, component])))
        if u[pivot, component] < 0.0:
            u[:, component] *= -1.0
    return u * np.sqrt(s)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; a zero vector scores zero against everything."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(a @ b / denominator)


class GloVe:
    """Global vectors from a weighted factorisation of co-occurrence counts.

    ``docs`` is a list of token lists. `fit` builds a sorted vocabulary,
    a symmetric distance-weighted co-occurrence matrix of shape
    ``(n_words_, n_words_)``, and a vector table of shape
    ``(n_words_, dim)``.

    Variants:

    - ``glove``: the published objective, with the weighting function
      and AdaGrad.
    - ``glove_tfidf``: the same objective with each pair's weight
      multiplied by the geometric mean of the two words' inverse
      document frequencies, normalised by the mean IDF. This is a
      hybrid, not a paper variant; it stops ubiquitous words from
      dominating a small corpus.
    - ``cooccurrence``: no gradient training. The PPMI matrix is
      truncated to ``dim`` components by SVD; this is the count-based
      baseline that GloVe's objective softens.
    """

    def __init__(self, *, variant: str = "glove", dim: int = 8,
                 window: int = 2, x_max: float = 10.0,
                 alpha: float = 0.75, learning_rate: float = 0.05,
                 epochs: int = 250, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(dim, (int, np.integer)) or isinstance(dim, bool):
            raise ValueError("dim must be a positive integer")
        if dim < 1:
            raise ValueError("dim must be a positive integer")
        if not isinstance(window, (int, np.integer)) or isinstance(
                window, bool):
            raise ValueError("window must be a positive integer")
        if window < 1:
            raise ValueError("window must be a positive integer")
        if not np.isfinite(x_max) or x_max <= 0.0:
            raise ValueError("x_max must be positive and finite")
        if not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must lie in (0, 1]")
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if not isinstance(epochs, (int, np.integer)) or isinstance(
                epochs, bool):
            raise ValueError("epochs must be a positive integer")
        if epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be a non-negative integer")
        if seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.dim = int(dim)
        self.window = int(window)
        self.x_max = float(x_max)
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.words_ = None
        self.vocabulary_ = None
        self.n_words_ = None
        self.document_frequency_ = None
        self.idf_ = None
        self.cooccurrence_ = None
        self.weights_ = None
        self.rows_ = None
        self.cols_ = None
        self.targets_ = None
        self.loss_ = []
        self.vectors_ = None

    # -- fitting ------------------------------------------------------------ #
    def fit(self, docs) -> GloVe:
        """Build the co-occurrence statistics and learn one vector per word."""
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
        return self

    def _objective(self, w: np.ndarray, wt: np.ndarray, b: np.ndarray,
                   bt: np.ndarray):
        """Weighted least-squares loss and its four gradients."""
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

    # -- inspection --------------------------------------------------------- #
    def vector(self, word: str) -> np.ndarray:
        """The learned vector of `word`, shape (dim,)."""
        if self.vectors_ is None:
            raise ValueError("call fit before vector")
        index = self.vocabulary_.get(word)
        if index is None:
            raise ValueError(f"unknown word {word!r}")
        return self.vectors_[index]

    def similarity(self, word_a: str, word_b: str) -> float:
        """Cosine similarity between two word vectors."""
        if self.vectors_ is None:
            raise ValueError("call fit before similarity")
        return _cosine(self.vector(word_a), self.vector(word_b))

    def most_similar(self, word: str, k: int = 3) -> list:
        """The `k` nearest words by cosine, excluding `word` itself."""
        if self.vectors_ is None:
            raise ValueError("call fit before most_similar")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise ValueError("k must be an integer")
        if k < 1 or k > self.n_words_ - 1:
            raise ValueError(f"k must lie in [1, {self.n_words_ - 1}]")
        query = self.vector(word)
        norms = np.linalg.norm(self.vectors_, axis=1)
        denominator = norms * float(np.linalg.norm(query))
        scores = np.divide(self.vectors_ @ query, denominator,
                           out=np.zeros(self.n_words_, dtype=float),
                           where=denominator > 0.0)
        scores[self.vocabulary_[word]] = -np.inf
        order = np.argsort(-scores, kind="stable")[:int(k)]
        return [(self.words_[i], float(scores[i])) for i in order]


def _corpus() -> list:
    topics = [
        ["cat", "dog", "horse", "cow", "pet", "fur", "bark", "grass"],
        ["car", "bus", "train", "plane", "road", "wheel", "drive",
         "travel"],
        ["bread", "cake", "rice", "soup", "oven", "flour", "bake", "eat"],
    ]
    sentences = []
    for shift in range(10):
        for topic in topics:
            words = [topic[(3 * shift + j) % len(topic)] for j in range(7)]
            sentences.append(["the"] + words)
    return sentences


def _topic_groups() -> list:
    return [
        ["cat", "dog", "horse", "cow", "pet", "fur", "bark", "grass"],
        ["car", "bus", "train", "plane", "road", "wheel", "drive",
         "travel"],
        ["bread", "cake", "rice", "soup", "oven", "flour", "bake", "eat"],
    ]


def _separation(model: GloVe) -> tuple:
    """Mean within-topic and across-topic cosine similarity."""
    groups = _topic_groups()
    within = [model.similarity(a, b) for group in groups
              for i, a in enumerate(group) for b in group[i + 1:]]
    across = [model.similarity(a, b) for i, first in enumerate(groups)
              for second in groups[i + 1:] for a in first for b in second]
    return float(np.mean(within)), float(np.mean(across))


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
    print("== co-occurrence counts ==")
    tiny = [["a", "b", "c"]]
    vocab = {"a": 0, "b": 1, "c": 2}
    counts = _cooccurrence(tiny, vocab, 2)
    print(np.array2string(counts, precision=1))
    expected = np.array([[0.0, 1.0, 0.5],
                         [1.0, 0.0, 1.0],
                         [0.5, 1.0, 0.0]])
    assert np.array_equal(counts, expected)
    assert np.array_equal(counts, counts.T)
    assert np.array_equal(np.diag(counts), np.zeros(3))
    print(f"  row sums {counts.sum(axis=1)}; symmetric {np.allclose(counts, counts.T)}")

    docs = _corpus()
    model = GloVe(variant="glove", dim=8, window=2, epochs=1).fit(docs)
    assert model.n_words_ == 25
    assert model.cooccurrence_.shape == (25, 25)
    assert np.array_equal(model.cooccurrence_, model.cooccurrence_.T)
    print(f"  corpus: {len(docs)} documents, {model.n_words_} words, "
          f"{np.count_nonzero(model.cooccurrence_)} pairs")

    print("\n== weighting function ==")
    values = np.array([0.0, 0.5, 2.0, 10.0, 50.0])
    weights = _weight(values, 10.0, 0.75)
    print(f"  f(0.5, 2, 10, 50) = {np.round(weights[1:], 6)}")
    assert weights[0] == 0.0
    assert abs(weights[2] - 0.2 ** 0.75) < 1e-12
    assert weights[3] == 1.0 and weights[4] == 1.0
    assert np.all(np.diff(weights) >= 0.0)
    assert np.all(np.diff(weights[:4]) > 0.0)

    print("\n== inverse document frequency ==")
    expected_idf = np.log((len(docs) + 1.0) / (1.0 + model.document_frequency_))
    expected_idf += 1.0
    assert np.allclose(model.idf_, expected_idf)
    the = model.vocabulary_["the"]
    cat = model.vocabulary_["cat"]
    print(f"  idf(the) {model.idf_[the]:.6f}, idf(cat) {model.idf_[cat]:.6f}")
    assert model.idf_[the] == 1.0
    assert model.idf_[cat] > model.idf_[the]
    weighted = GloVe(variant="glove_tfidf", dim=8, window=2,
                     epochs=1).fit(docs)
    rows, cols = weighted.rows_, weighted.cols_
    base = _weight(weighted.cooccurrence_[rows, cols], weighted.x_max,
                   weighted.alpha)
    assert np.allclose(weighted.weights_, base * np.sqrt(
        weighted.idf_[rows] * weighted.idf_[cols]) / weighted.idf_.mean())
    touched = (rows == the) | (cols == the)
    other = (rows == cat) | (cols == cat)
    ratio = weighted.weights_[touched].mean() / weighted.weights_[other].mean()
    print(f"  mean pair weight touching 'the' vs 'cat' {ratio:.4f}")
    assert ratio < 1.0

    print("\n== loss closed form ==")
    shape = GloVe(variant="glove", dim=3, window=2, epochs=1,
                  seed=4).fit(tiny)
    zeros = np.zeros((shape.n_words_, shape.dim))
    loss, _ = shape._objective(zeros, zeros, np.zeros(3), np.zeros(3))
    expected_loss = float(np.sum(shape.weights_ * shape.targets_ ** 2))
    print(f"  zero-parameter loss {loss:.6f} (closed form {expected_loss:.6f})")
    assert abs(loss - expected_loss) < 1e-12
    assert np.isfinite(loss)

    print("\n== gradient checks ==")
    check = GloVe(variant="glove", dim=3, window=1, epochs=1,
                  seed=2).fit([["a", "b", "c"], ["b", "a", "b"]])
    rng = np.random.default_rng(0)
    w = rng.normal(size=(check.n_words_, check.dim))
    wt = rng.normal(size=(check.n_words_, check.dim))
    b = rng.normal(size=check.n_words_)
    bt = rng.normal(size=check.n_words_)
    _, grads = check._objective(w, wt, b, bt)

    def loss_fn():
        return check._objective(w, wt, b, bt)[0]

    errors = []
    for i in range(check.n_words_):
        for j in range(check.dim):
            errors.append(abs(_numerical_grad(loss_fn, w, i, j)
                              - grads["w"][i, j]))
            errors.append(abs(_numerical_grad(loss_fn, wt, i, j)
                              - grads["wt"][i, j]))
        errors.append(abs(_numerical_grad(loss_fn, b, i)
                          - grads["b"][i]))
        errors.append(abs(_numerical_grad(loss_fn, bt, i)
                          - grads["bt"][i]))
    worst = float(max(errors))
    print(f"  worst finite-difference error {worst:.1e} over {len(errors)} entries")
    assert worst < 1e-7

    print("\n== training loss ==")
    models = {}
    for variant in ("glove", "glove_tfidf"):
        trained = GloVe(variant=variant, dim=8, window=2, epochs=250,
                        learning_rate=0.05, seed=0).fit(docs)
        models[variant] = trained
        first, last = trained.loss_[0], trained.loss_[-1]
        assert last < first
        assert len(trained.loss_) == 250
        assert np.isfinite(trained.vectors_).all()
        print(f"  {variant:12s} {first:.4f} -> {last:.4f}")
    assert models["glove"].loss_[-1] < 0.1

    print("\n== topic geometry ==")
    gaps = {}
    for variant, trained in models.items():
        within, across = _separation(trained)
        gaps[variant] = within - across
        print(f"  {variant:12s} within {within:.4f}  across {across:.4f}")
        assert within > 0.6
        assert across < 0.2
        assert within > across
        assert abs(trained.similarity("cat", "cat") - 1.0) < 1e-12
        nearest = trained.most_similar("cat", 1)[0][0]
        print(f"               nearest to cat: {nearest}")
        assert nearest in _topic_groups()[0]
    assert gaps["glove_tfidf"] > gaps["glove"]
    print(f"  IDF weighting widens the gap by "
          f"{gaps['glove_tfidf'] - gaps['glove']:.4f}")

    print("\n== PPMI and truncated SVD ==")
    svd = GloVe(variant="cooccurrence", dim=8, window=2).fit(docs)
    ppmi = _ppmi(svd.cooccurrence_)
    assert np.isfinite(ppmi).all() and np.all(ppmi >= 0.0)
    assert np.array_equal(np.diag(ppmi), np.zeros(svd.n_words_))
    u, s, vt = np.linalg.svd(ppmi, full_matrices=False)
    approximation = (u[:, :8] * s[:8]) @ vt[:8]
    relative = np.linalg.norm(ppmi - approximation) / np.linalg.norm(ppmi)
    energy = (s[:8] ** 2).sum() / (s ** 2).sum()
    within, across = _separation(svd)
    print(f"  rank-8 error {relative:.4f}, energy {energy:.4f}, "
          f"within {within:.4f}, across {across:.4f}")
    assert relative < 0.65
    assert energy > 0.6
    assert within > 0.4 and within > across
    assert svd.most_similar("cat", 1)[0][0] in _topic_groups()[0]

    print("\n== determinism ==")
    again = GloVe(variant="glove", dim=8, window=2, epochs=250,
                  learning_rate=0.05, seed=0).fit(docs)
    assert np.array_equal(again.vectors_, models["glove"].vectors_)
    other = GloVe(variant="glove", dim=8, window=2, epochs=250,
                  learning_rate=0.05, seed=1).fit(docs)
    assert not np.array_equal(other.vectors_, models["glove"].vectors_)
    print("  same seed is identical; a different seed is not")
    for trained in (models["glove"], svd, again):
        nearest = trained.most_similar("cat", 3)
        assert len(nearest) == 3
        assert all(word != "cat" for word, _ in nearest)
    print("  most_similar never returns the query")

    print("\n== refusals ==")
    bad = [
        lambda: GloVe(variant="glove_adagrad"),
        lambda: GloVe(dim=0),
        lambda: GloVe(dim=1.5),
        lambda: GloVe(window=0),
        lambda: GloVe(x_max=0.0),
        lambda: GloVe(x_max=np.inf),
        lambda: GloVe(alpha=0.0),
        lambda: GloVe(alpha=1.5),
        lambda: GloVe(learning_rate=0.0),
        lambda: GloVe(epochs=0),
        lambda: GloVe(seed=-1),
        lambda: GloVe().fit([]),
        lambda: GloVe().fit("abc"),
        lambda: GloVe().fit(["abc"]),
        lambda: GloVe().fit([["a", 1]]),
        lambda: GloVe().fit([[""]]),
        lambda: GloVe().fit([[], []]),
        lambda: GloVe().fit([["a"], ["a"]]),
        lambda: GloVe().fit([["a"], []]),
        lambda: GloVe(variant="cooccurrence", dim=9).fit(
            [["a", "b"], ["b", "c"], ["c", "a"]]),
        lambda: GloVe().vector("a"),
        lambda: GloVe().similarity("a", "b"),
        lambda: GloVe().most_similar("a"),
        lambda: GloVe().fit([["a", "b"]]).vector("z"),
        lambda: GloVe().fit([["a", "b"]]).similarity("a", "z"),
        lambda: GloVe().fit([["a", "b"]]).most_similar("a", 0),
        lambda: GloVe().fit([["a", "b"]]).most_similar("a", 2),
        lambda: GloVe().fit([["a", "b"]]).most_similar("a", 1.5),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\nglove demo passed")


if __name__ == "__main__":
    demo()
