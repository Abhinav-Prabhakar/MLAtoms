"""TF-IDF and BM25 — term weighting for search and similarity.

Chapter:   16-representation
Companion: tfidf.md
Tier 1 · 7 variants: tf, idf, tfidf, sublinear_tf, bm25, bm25_plus, ltc
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("tf", "idf", "tfidf", "sublinear_tf", "bm25", "bm25_plus",
            "ltc")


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


def _counts(docs, vocab: dict) -> np.ndarray:
    """Raw term counts, shape (len(docs), len(vocab)); unseen tokens drop."""
    x = np.zeros((len(docs), len(vocab)))
    for i, doc in enumerate(docs):
        for token in doc:
            j = vocab.get(token)
            if j is not None:
                x[i, j] += 1.0
    return x


def _log_tf(x: np.ndarray) -> np.ndarray:
    """1 + log(tf) where tf > 0, and 0 elsewhere."""
    return np.where(x > 0.0, 1.0 + np.log(np.maximum(x, 1.0)), 0.0)


def _l2(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0.0)


class TfidfVectorizer:
    """Weight a tokenised corpus and score queries with seven schemes.

    `docs` is a list of token lists, e.g. ``[["a", "b"], ["b", "c"]]``.
    `fit` builds a sorted vocabulary, document frequencies, inverse
    document frequencies, and the mean document length. `transform`
    returns a dense matrix of shape ``(len(docs), len(vocabulary_))``.

    Variants select the document weighting:

    - ``tf``: raw counts, no idf, no normalisation.
    - ``idf``: binary presence times ``idf_``.
    - ``tfidf``: counts times ``idf_``, rows L2 normalised.
    - ``sublinear_tf``: ``(1 + log tf)`` times ``idf_``, rows L2
      normalised.
    - ``bm25``: BM25 saturation and document-length normalisation.
    - ``bm25_plus``: BM25 plus ``delta`` for every present query term.
    - ``ltc``: ``(1 + log tf)`` times ``log(N / df)``, rows L2 normalised.

    ``score`` returns one similarity per training document. For the BM25
    family the query is a raw term-count vector; for ``idf`` it is a
    binary presence vector; for the cosine-style variants the query is
    weighted and normalised exactly like a document, so the score is a
    cosine similarity.
    """

    def __init__(self, *, variant: str = "tfidf", smooth_idf: bool = True,
                 k1: float = 1.5, b: float = 0.75,
                 delta: float = 1.0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(smooth_idf, bool):
            raise ValueError("smooth_idf must be a bool")
        if not np.isfinite(k1) or k1 <= 0.0:
            raise ValueError("k1 must be positive and finite")
        if not np.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must lie in [0, 1]")
        if not np.isfinite(delta) or delta < 0.0:
            raise ValueError("delta must be non-negative and finite")
        self.variant = variant
        self.smooth_idf = smooth_idf
        self.k1 = float(k1)
        self.b = float(b)
        self.delta = float(delta)
        self.vocabulary_ = None
        self.n_features_ = None
        self.n_documents_ = None
        self.document_frequency_ = None
        self.idf_ = None
        self.ltc_idf_ = None
        self.bm25_idf_ = None
        self.average_length_ = None
        self.matrix_ = None

    # -- fitting ------------------------------------------------------------ #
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

    def fit_transform(self, docs) -> np.ndarray:
        """Fit and return the weighted training matrix."""
        return self.fit(docs).matrix_

    # -- weighting ---------------------------------------------------------- #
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

    # -- querying ----------------------------------------------------------- #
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


def _corpus() -> list:
    return [
        ["a", "a", "b"],
        ["a", "c"],
        ["b", "c", "d"],
    ]


def demo() -> None:
    docs = _corpus()

    print("== raw term frequency ==")
    model = TfidfVectorizer(variant="tf").fit(docs)
    expected = np.array([[2.0, 1.0, 0.0, 0.0],
                         [1.0, 0.0, 1.0, 0.0],
                         [0.0, 1.0, 1.0, 1.0]])
    print(np.array2string(model.matrix_, precision=0))
    assert model.vocabulary_ == {"a": 0, "b": 1, "c": 2, "d": 3}
    assert np.array_equal(model.matrix_, expected)
    scores = model.score(["a", "b"])
    print(f"  query ['a', 'b'] scores {scores}")
    assert np.array_equal(scores, [3.0, 1.0, 1.0])
    assert np.array_equal(model.top_k(["a", "b"], 2), [0, 1])

    print("\n== idf ==")
    model = TfidfVectorizer(variant="idf").fit(docs)
    idf = model.idf_
    print(f"  idf of a, b, c {idf[:3]}, of d {idf[3]}")
    smoothed = np.log(4.0 / 3.0) + 1.0
    assert np.allclose(idf[:3], smoothed)
    assert abs(idf[3] - (np.log(2.0) + 1.0)) < 1e-12
    assert idf[3] > idf[0]
    assert np.array_equal(model.matrix_[0], [idf[0], idf[1], 0.0, 0.0])
    match = model.score(["d"])
    print(f"  query ['d'] scores {match}")
    assert match[2] == idf[3]
    assert np.array_equal(match[:2], [0.0, 0.0])

    print("\n== tf-idf ==")
    model = TfidfVectorizer(variant="tfidf").fit(docs)
    row = model.matrix_[0]
    norm = np.sqrt((2.0 * idf[0]) ** 2 + idf[1] ** 2)
    assert np.allclose(row, [2.0 * idf[0] / norm, idf[1] / norm, 0.0, 0.0])
    assert np.allclose(np.linalg.norm(model.matrix_, axis=1), 1.0)
    ranking = model.score(["a"])
    print(f"  query ['a'] scores {np.round(ranking, 4)}")
    assert ranking[0] > ranking[1] > ranking[2]
    assert model.top_k(["a"], 1)[0] == 0
    assert model.top_k(["d"], 1)[0] == 2

    print("\n== sublinear tf ==")
    model = TfidfVectorizer(variant="sublinear_tf").fit(docs)
    row = model.matrix_[0]
    logged = np.array([1.0 + np.log(2.0), 1.0])
    norm = np.sqrt((logged[0] * idf[0]) ** 2 + (logged[1] * idf[1]) ** 2)
    assert np.allclose(row[:2], logged * idf[:2] / norm)
    assert abs(row[0] / row[1] - logged[0] * idf[0]
               / (logged[1] * idf[1])) < 1e-12
    print(f"  weight ratio for a over b {row[0] / row[1]:.6f}")
    assert np.allclose(np.linalg.norm(model.matrix_, axis=1), 1.0)

    print("\n== BM25 ==")
    model = TfidfVectorizer(variant="bm25", k1=1.5, b=0.75).fit(docs)
    avgdl = 8.0 / 3.0
    denominator = 2.0 + 1.5 * (0.25 + 0.75 * 3.0 / avgdl)
    expected = model.bm25_idf_[0] * 2.0 * 2.5 / denominator
    got = model.score(["a"])[0]
    print(f"  query ['a'] doc 0 score {got:.6f} (closed form {expected:.6f})")
    assert abs(got - expected) < 1e-12
    by_c = model.score(["c"])
    print(f"  query ['c'] scores {np.round(by_c, 4)}")
    assert by_c[1] > by_c[2]
    assert model.score(["a", "a"])[0] == 2.0 * got

    print("\n== BM25+ ==")
    plus = TfidfVectorizer(variant="bm25_plus", k1=1.5, b=0.75,
                           delta=1.0).fit(docs)
    grown = plus.score(["a"])[0] - got
    print(f"  delta=1 adds {grown:.6f} (closed form {model.bm25_idf_[0]:.6f})")
    assert abs(grown - model.bm25_idf_[0]) < 1e-12
    zero = TfidfVectorizer(variant="bm25_plus", k1=1.5, b=0.75,
                           delta=0.0).fit(docs)
    assert np.allclose(zero.matrix_, model.matrix_)

    print("\n== ltc ==")
    model = TfidfVectorizer(variant="ltc").fit(docs)
    classic = np.log(3.0 / model.document_frequency_)
    assert np.allclose(model.ltc_idf_, classic)
    assert abs(model.ltc_idf_[3] - np.log(3.0)) < 1e-12
    row = model.matrix_[2]
    assert abs(row[3] / row[1] - np.log(3.0) / np.log(1.5)) < 1e-12
    print(f"  weight ratio for d over b in doc 2 {row[3] / row[1]:.6f}")
    assert np.allclose(np.linalg.norm(model.matrix_, axis=1), 1.0)

    print("\n== invariants ==")
    again = TfidfVectorizer(variant="tfidf").fit(docs)
    assert np.array_equal(again.matrix_, TfidfVectorizer(
        variant="tfidf").fit(docs).matrix_)
    unseen = again.score(["z"])
    assert np.array_equal(unseen, np.zeros(3))
    print("  refit is identical; unseen query scores zero")
    for variant in VARIANTS:
        weighted = TfidfVectorizer(variant=variant).fit(docs)
        assert weighted.matrix_.shape == (3, 4)
        assert np.isfinite(weighted.matrix_).all()
    print(f"  all {len(VARIANTS)} variants produce finite (3, 4) matrices")
    short = TfidfVectorizer(variant="bm25", b=1.0).fit([["a"], []])
    assert np.isfinite(short.matrix_).all()
    assert np.array_equal(short.matrix_[1], [0.0])
    print("  b=1 with an empty document stays finite")

    print("\n== refusals ==")
    bad = [
        lambda: TfidfVectorizer(variant="tfidf_plus"),
        lambda: TfidfVectorizer(smooth_idf="yes"),
        lambda: TfidfVectorizer(k1=0.0),
        lambda: TfidfVectorizer(k1=-1.0),
        lambda: TfidfVectorizer(b=-0.1),
        lambda: TfidfVectorizer(b=1.1),
        lambda: TfidfVectorizer(delta=-0.1),
        lambda: TfidfVectorizer().fit([]),
        lambda: TfidfVectorizer().fit([[]]),
        lambda: TfidfVectorizer().fit("abc"),
        lambda: TfidfVectorizer().fit(["abc"]),
        lambda: TfidfVectorizer().fit([["a", 1]]),
        lambda: TfidfVectorizer().fit([[""]]),
        lambda: TfidfVectorizer().transform([["a"]]),
        lambda: TfidfVectorizer().score(["a"]),
        lambda: TfidfVectorizer().top_k(["a"]),
        lambda: TfidfVectorizer().fit(docs).top_k(["a"], 0),
        lambda: TfidfVectorizer().fit(docs).top_k(["a"], 4),
        lambda: TfidfVectorizer().fit(docs).top_k(["a"], 1.5),
        lambda: TfidfVectorizer().fit(docs).score("a"),
        lambda: TfidfVectorizer().fit(docs).score([1]),
        lambda: TfidfVectorizer().fit(docs).transform(["a"]),
        lambda: TfidfVectorizer().fit(docs).transform([["a", 2]]),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\ntfidf demo passed")


if __name__ == "__main__":
    demo()
