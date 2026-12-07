"""Sentence embeddings — one vector per sentence, six ways to build it.

Chapter:   16-representation
Companion: sentence_embeddings.md
Tier 2 · 6 variants: mean_pool, cls_pool, max_pool, sbert, whitening, weighted_mean
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("mean_pool", "cls_pool", "max_pool", "sbert", "whitening",
            "weighted_mean")


def _check_embeddings(embeddings) -> np.ndarray:
    """Validate an embedding table and return a float copy."""
    try:
        array = np.array(embeddings, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError("embeddings must be a rectangular array of numbers") from error
    if array.ndim != 2:
        raise ValueError("embeddings must be two-dimensional")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("embeddings need at least two rows and two columns")
    if not np.all(np.isfinite(array)):
        raise ValueError("embeddings must be finite")
    return array


def _check_sentences(sentences, vocab: int,
                     name: str = "sentences") -> list[list[int]]:
    """Validate token-id sentences and return plain Python lists."""
    if not isinstance(sentences, (list, tuple)):
        raise ValueError(f"{name} must be a list of token lists")
    if not sentences:
        raise ValueError(f"{name} must contain at least one sentence")
    out = []
    for sentence in sentences:
        if not isinstance(sentence, (list, tuple)):
            raise ValueError("each sentence must be a list of token ids")
        if not sentence:
            raise ValueError("sentences must be non-empty")
        row = []
        for token in sentence:
            if (not isinstance(token, (int, np.integer))
                    or isinstance(token, bool)
                    or token < 0 or token >= vocab):
                raise ValueError(f"token ids must be integers in [0, {vocab})")
            row.append(int(token))
        out.append(row)
    return out


def _check_positive_float(value, name: str) -> float:
    """Validate a positive finite scalar and return a plain `float`."""
    if (isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError(f"{name} must be a positive number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _check_positive_int(value, name: str) -> int:
    """Validate an integer greater than or equal to one."""
    if (isinstance(value, bool)
            or not isinstance(value, (int, np.integer)) or value < 1):
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def _check_seed(value) -> int:
    """Validate a non-negative integer seed."""
    if (isinstance(value, bool)
            or not isinstance(value, (int, np.integer)) or value < 0):
        raise ValueError("seed must be a non-negative integer")
    return int(value)


def _check_pairs(batches, vocab: int) -> list[list[tuple[list[int], list[int]]]]:
    """Validate batches of `(anchor, positive)` pairs."""
    if not isinstance(batches, (list, tuple)):
        raise ValueError("batches must be a list of batches")
    if not batches:
        raise ValueError("batches must contain at least one batch")
    out = []
    for batch in batches:
        if not isinstance(batch, (list, tuple)):
            raise ValueError("each batch must be a list of pairs")
        if len(batch) < 2:
            raise ValueError("each batch must contain at least two pairs")
        rows = []
        for pair in batch:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each pair must be (anchor, positive)")
            anchor = _check_sentences([pair[0]], vocab, "anchor")[0]
            positive = _check_sentences([pair[1]], vocab, "positive")[0]
            rows.append((anchor, positive))
        out.append(rows)
    return out


class SentenceEncoder:
    """Pool a sentence's token vectors into one vector.

    `variant` selects the pooling rule. `weighted_mean` and `whitening` learn
    corpus statistics in `fit`; the others need no fitting. `sbert` is trained
    by `SBertEncoder`, not here.
    """

    _variants = ("mean_pool", "cls_pool", "max_pool", "whitening",
                 "weighted_mean")

    def __init__(self, embeddings, *, variant: str = "mean_pool",
                 a: float = 1e-3, remove_component: bool = False,
                 eps: float = 1e-8):
        if variant == "sbert":
            raise ValueError("use SBertEncoder for the sbert variant")
        if not isinstance(variant, str) or variant not in self._variants:
            raise ValueError(f"variant must be one of {self._variants}")
        self.embeddings = _check_embeddings(embeddings)
        self.variant = variant
        self.a = _check_positive_float(a, "a")
        if not isinstance(remove_component, bool):
            raise ValueError("remove_component must be a bool")
        self.remove_component = remove_component
        self.eps = _check_positive_float(eps, "eps")
        self.vocab_ = self.embeddings.shape[0]
        self.dim_ = self.embeddings.shape[1]
        self.fitted_ = False
        self.weights_ = None
        self.component_ = None
        self.mean_ = None
        self.whitening_ = None

    def fit(self, sentences):
        """Estimate SIF weights or whitening statistics from `n` sentences."""
        rows = _check_sentences(sentences, self.vocab_)
        if self.variant == "whitening" and len(rows) < 2:
            raise ValueError("whitening needs at least two sentences")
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
        self.fitted_ = True
        return self

    def _weighted(self, row, *, remove: bool = True) -> np.ndarray:
        """SIF-weighted average of a sentence's token vectors."""
        weights = self.weights_[row]
        vector = (self.embeddings[row] * weights[:, None]).sum(axis=0)
        vector = vector / weights.sum()
        if remove and self.component_ is not None:
            vector = vector - (vector @ self.component_) * self.component_
        return vector

    def _pool(self, row) -> np.ndarray:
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

    def encode(self, sentences) -> np.ndarray:
        """Return an `(n, d)` array, one row per sentence.

        `fit` is required for the `weighted_mean` and `whitening` variants.
        """
        rows = _check_sentences(sentences, self.vocab_)
        if self.variant in ("weighted_mean", "whitening") and not self.fitted_:
            raise RuntimeError("fit must be called before encode")
        return np.stack([self._pool(row) for row in rows])


class SBertEncoder:
    """A siamese mean-pool encoder trained with in-batch negatives.

    The token table, the linear projection and the bias are all trainable.
    `fit` takes a list of batches; each batch is a list of `(anchor,
    positive)` pairs, and every positive in the batch is a negative for the
    other anchors. `variant` is always `sbert`; the argument exists so every
    catalog variant is selected by a `variant=` keyword.
    """

    def __init__(self, embeddings, *, variant: str = "sbert",
                 temperature: float = 0.1, learning_rate: float = 0.2,
                 epochs: int = 300, seed: int = 0):
        if variant != "sbert":
            raise ValueError("SBertEncoder only implements variant 'sbert'")
        self.variant = variant
        self.embeddings = _check_embeddings(embeddings)
        self.vocab_, self.dim_ = self.embeddings.shape
        self.temperature = _check_positive_float(temperature, "temperature")
        self.learning_rate = _check_positive_float(learning_rate,
                                                   "learning_rate")
        self.epochs = _check_positive_int(epochs, "epochs")
        self.seed = _check_seed(seed)
        rng = np.random.default_rng(self.seed)
        self.projection = rng.normal(
            scale=1.0 / np.sqrt(self.dim_), size=(self.dim_, self.dim_))
        self.bias = np.zeros(self.dim_)
        self.loss_ = []

    def encode(self, sentences) -> np.ndarray:
        """Return an `(n, d)` array of L2-normalised sentence vectors."""
        rows = _check_sentences(sentences, self.vocab_)
        pooled = np.stack(
            [self.embeddings[row].mean(axis=0) for row in rows])
        projected = pooled @ self.projection + self.bias
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        if np.any(norms < 1e-12):
            raise FloatingPointError("a sentence vector has zero norm")
        return projected / norms

    def _loss_and_grads(self, rows):
        anchors = [row[0] for row in rows]
        positives = [row[1] for row in rows]
        s_anchor = np.stack(
            [self.embeddings[row].mean(axis=0) for row in anchors])
        s_positive = np.stack(
            [self.embeddings[row].mean(axis=0) for row in positives])
        z_anchor = s_anchor @ self.projection + self.bias
        z_positive = s_positive @ self.projection + self.bias
        norm_anchor = np.linalg.norm(z_anchor, axis=1, keepdims=True)
        norm_positive = np.linalg.norm(z_positive, axis=1, keepdims=True)
        if np.any(norm_anchor < 1e-12) or np.any(norm_positive < 1e-12):
            raise FloatingPointError("a projected sentence has zero norm")
        u = z_anchor / norm_anchor
        v = z_positive / norm_positive

        scores = u @ v.T / self.temperature
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        size = len(rows)
        loss = float(-np.mean(np.log(np.diag(probabilities) + 1e-12)))

        d_scores = probabilities.copy()
        d_scores[np.arange(size), np.arange(size)] -= 1.0
        d_scores /= size
        d_u = d_scores @ v / self.temperature
        d_v = d_scores.T @ u / self.temperature

        d_z_anchor = ((d_u - u * np.sum(d_u * u, axis=1, keepdims=True))
                      / norm_anchor)
        d_z_positive = ((d_v - v * np.sum(d_v * v, axis=1, keepdims=True))
                        / norm_positive)

        d_projection = (s_anchor.T @ d_z_anchor
                        + s_positive.T @ d_z_positive)
        d_bias = d_z_anchor.sum(axis=0) + d_z_positive.sum(axis=0)
        d_s_anchor = d_z_anchor @ self.projection.T
        d_s_positive = d_z_positive @ self.projection.T

        d_embeddings = np.zeros_like(self.embeddings)
        for sentence, gradient in zip(anchors, d_s_anchor, strict=True):
            np.add.at(d_embeddings, sentence, gradient / len(sentence))
        for sentence, gradient in zip(positives, d_s_positive, strict=True):
            np.add.at(d_embeddings, sentence, gradient / len(sentence))
        grads = {"embeddings": d_embeddings, "projection": d_projection,
                 "bias": d_bias}
        return loss, grads

    def loss_and_grads(self, batch):
        """Return the batch loss and a gradient dict without updating.

        Each gradient has the same shape as its parameter.
        """
        rows = _check_pairs([batch], self.vocab_)[0]
        return self._loss_and_grads(rows)

    def fit(self, batches):
        """Train on `m` batches of `(anchor, positive)` pairs and return self."""
        validated = _check_pairs(batches, self.vocab_)
        self.loss_ = []
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            total = 0.0
            order = rng.permutation(len(validated))
            for index in order:
                loss, grads = self._loss_and_grads(validated[index])
                self.embeddings -= self.learning_rate * grads["embeddings"]
                self.projection -= self.learning_rate * grads["projection"]
                self.bias -= self.learning_rate * grads["bias"]
                total += loss
            self.loss_.append(total / len(validated))
        return self


def _corpus(count: int = 100, *, topics: int = 5, content: int = 5,
            function: int = 6, dim: int = 8, markers: bool = False,
            bias_scale: float = 0.6, content_noise: float = 0.35,
            function_noise: float = 0.9, seed: int = 0):
    """Build a synthetic topic corpus and its token embeddings.

    Content words of a topic share a direction; function words are noise; a
    shared bias makes every sentence look similar until it is removed. When
    `markers` is true, each sentence starts with a topic marker that plays the
    role of a trained CLS token.
    """
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(topics, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    bias = rng.normal(size=dim)
    bias /= np.linalg.norm(bias)

    n_content = topics * content
    n_function = function
    n_marker = topics if markers else 0
    embeddings = np.zeros((n_content + n_function + n_marker, dim))
    for topic in range(topics):
        for offset in range(content):
            embeddings[topic * content + offset] = (
                directions[topic]
                + rng.normal(scale=content_noise, size=dim))
    for offset in range(function):
        embeddings[n_content + offset] = rng.normal(
            scale=function_noise, size=dim)
    if markers:
        for topic in range(topics):
            embeddings[n_content + n_function + topic] = (
                1.2 * directions[topic]
                + rng.normal(scale=0.2, size=dim))
    embeddings += bias_scale * bias

    sentences = []
    labels = []
    for index in range(count):
        topic = index % topics
        words = [topic * content + int(rng.integers(content))
                 for _ in range(3)]
        words += [n_content + int(rng.integers(function)) for _ in range(5)]
        rng.shuffle(words)
        if markers:
            words = [n_content + n_function + topic] + words
        sentences.append(words)
        labels.append(topic)
    order = rng.permutation(count)
    sentences = [sentences[index] for index in order]
    labels = np.array([labels[index] for index in order], dtype=int)
    return sentences, labels, embeddings


def _retrieval_accuracy(vectors, labels) -> float:
    """Fraction of sentences whose nearest neighbour shares their label."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.maximum(norms, 1e-12)
    scores = unit @ unit.T
    np.fill_diagonal(scores, -np.inf)
    predicted = labels[scores.argmax(axis=1)]
    return float(np.mean(predicted == labels))


def _pairs_by_topic(sentences, labels, seed: int = 0):
    """Build batches with one same-topic pair per topic.

    Every batch therefore has one positive per topic, and every in-batch
    negative comes from a different topic. This avoids labelling a same-topic
    sentence as negative, which would teach the encoder to ignore the topic.
    """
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


def _refusals() -> None:
    """Check that malformed inputs are rejected rather than silently accepted."""
    embeddings = np.eye(4)
    sentences = [[0, 1], [1, 2]]

    cases = [
        lambda: SentenceEncoder(np.zeros(4)),
        lambda: SentenceEncoder(np.zeros((1, 2))),
        lambda: SentenceEncoder(np.zeros((2, 1))),
        lambda: SentenceEncoder(np.array([[0.0, np.nan], [1.0, 2.0]])),
        lambda: SentenceEncoder(embeddings, variant="nope"),
        lambda: SentenceEncoder(embeddings, variant=3),
        lambda: SentenceEncoder(embeddings, variant="sbert"),
        lambda: SentenceEncoder(embeddings, a=0.0),
        lambda: SentenceEncoder(embeddings, a=-1.0),
        lambda: SentenceEncoder(embeddings, a=float("nan")),
        lambda: SentenceEncoder(embeddings, remove_component=1),
        lambda: SentenceEncoder(embeddings, eps=0.0),
        lambda: SBertEncoder(embeddings, variant="mean_pool"),
        lambda: SBertEncoder(embeddings, temperature=0.0),
        lambda: SBertEncoder(embeddings, temperature="hot"),
        lambda: SBertEncoder(embeddings, learning_rate=-0.1),
        lambda: SBertEncoder(embeddings, epochs=0),
        lambda: SBertEncoder(embeddings, epochs=1.5),
        lambda: SBertEncoder(embeddings, seed=-1),
        lambda: SentenceEncoder(embeddings).encode("bad"),
        lambda: SentenceEncoder(embeddings).encode([]),
        lambda: SentenceEncoder(embeddings).encode([0, 1]),
        lambda: SentenceEncoder(embeddings).encode([[]]),
        lambda: SentenceEncoder(embeddings).encode([["a"]]),
        lambda: SentenceEncoder(embeddings).encode([[True]]),
        lambda: SentenceEncoder(embeddings).encode([[-1]]),
        lambda: SentenceEncoder(embeddings).encode([[4]]),
        lambda: SentenceEncoder(
            embeddings, variant="weighted_mean").encode(sentences),
        lambda: SentenceEncoder(
            embeddings, variant="whitening").encode(sentences),
        lambda: SentenceEncoder(embeddings).fit([]),
        lambda: SentenceEncoder(embeddings).fit([[-1]]),
        lambda: SentenceEncoder(
            embeddings, variant="whitening").fit(sentences[:1]),
        lambda: SBertEncoder(embeddings).fit([]),
        lambda: SBertEncoder(embeddings).fit([[]]),
        lambda: SBertEncoder(embeddings).fit([[(sentences[0],
                                                sentences[1])]]),
        lambda: SBertEncoder(embeddings).fit(
            [[(sentences[0], sentences[1], sentences[0]),
              (sentences[0], sentences[1])]]),
        lambda: SBertEncoder(embeddings).fit(
            [[(sentences[0], [[9]]), (sentences[1], sentences[0])]]),
        lambda: SBertEncoder(embeddings).loss_and_grads([]),
        lambda: SBertEncoder(embeddings).encode([]),
        lambda: SBertEncoder(embeddings).encode([[9]]),
        lambda: SBertEncoder(embeddings).fit("bad"),
        lambda: SBertEncoder(embeddings).fit([["bad", "bad"]]),
    ]

    refused = 0
    for case in cases:
        try:
            case()
        except (ValueError, RuntimeError, FloatingPointError):
            refused += 1
    assert refused == len(cases), f"{refused} of {len(cases)} refused"
    print(f"  {refused} of {len(cases)} malformed calls refused")


def demo() -> None:
    print("== corpus ==")
    train_sentences, train_labels, embeddings = _corpus(100, seed=0)
    test_sentences, test_labels, _ = _corpus(50, seed=99)
    print(f"  {len(train_sentences)} train and {len(test_sentences)} test "
          f"sentences, {embeddings.shape[0]} tokens, "
          f"{embeddings.shape[1]} dims")
    print(f"  topics per split: {np.bincount(train_labels).tolist()} / "
          f"{np.bincount(test_labels).tolist()}")
    assert len(train_sentences) == 100 and len(test_sentences) == 50
    assert np.all(np.bincount(train_labels) == 20)
    assert np.all(np.bincount(test_labels) == 10)

    print("== pooling ==")
    mean_encoder = SentenceEncoder(embeddings, variant="mean_pool")
    max_encoder = SentenceEncoder(embeddings, variant="max_pool")
    cls_encoder = SentenceEncoder(embeddings, variant="cls_pool")
    mean_accuracy = _retrieval_accuracy(
        mean_encoder.encode(test_sentences), test_labels)
    max_accuracy = _retrieval_accuracy(
        max_encoder.encode(test_sentences), test_labels)
    cls_accuracy = _retrieval_accuracy(
        cls_encoder.encode(test_sentences), test_labels)

    weighted_encoder = SentenceEncoder(
        embeddings, variant="weighted_mean").fit(train_sentences)
    weighted_accuracy = _retrieval_accuracy(
        weighted_encoder.encode(test_sentences), test_labels)
    removed_encoder = SentenceEncoder(
        embeddings, variant="weighted_mean",
        remove_component=True).fit(train_sentences)
    removed_accuracy = _retrieval_accuracy(
        removed_encoder.encode(test_sentences), test_labels)
    whitening_encoder = SentenceEncoder(
        embeddings, variant="whitening").fit(train_sentences)
    whitening_accuracy = _retrieval_accuracy(
        whitening_encoder.encode(test_sentences), test_labels)

    print(f"  mean_pool              {mean_accuracy:.3f}")
    print(f"  max_pool               {max_accuracy:.3f}")
    print(f"  cls_pool               {cls_accuracy:.3f}")
    print(f"  weighted_mean          {weighted_accuracy:.3f}")
    print(f"  weighted_mean -pc      {removed_accuracy:.3f}")
    print(f"  whitening              {whitening_accuracy:.3f}")
    assert 0.5 < mean_accuracy < 0.8
    assert max_accuracy > 0.55
    assert cls_accuracy < 0.5
    assert weighted_accuracy >= 0.95
    assert removed_accuracy >= 0.85
    assert whitening_accuracy > mean_accuracy + 0.05

    print("== cls token ==")
    marked_train, marked_train_labels, marked_embeddings = _corpus(
        100, seed=0, markers=True)
    marked_test, marked_test_labels, _ = _corpus(50, seed=99, markers=True)
    marked_mean = SentenceEncoder(marked_embeddings, variant="mean_pool")
    marked_cls = SentenceEncoder(marked_embeddings, variant="cls_pool")
    marked_mean_accuracy = _retrieval_accuracy(
        marked_mean.encode(marked_test), marked_test_labels)
    marked_cls_accuracy = _retrieval_accuracy(
        marked_cls.encode(marked_test), marked_test_labels)
    print(f"  marked mean_pool       {marked_mean_accuracy:.3f}")
    print(f"  marked cls_pool        {marked_cls_accuracy:.3f}")
    print(f"  plain  cls_pool        {cls_accuracy:.3f}")
    assert marked_cls_accuracy == 1.0
    assert marked_cls_accuracy > cls_accuracy + 0.5

    print("== sbert ==")
    batches = _pairs_by_topic(train_sentences, train_labels, seed=3)
    sbert = SBertEncoder(embeddings, epochs=300, seed=0).fit(batches)
    sbert_train = _retrieval_accuracy(
        sbert.encode(train_sentences), train_labels)
    sbert_test = _retrieval_accuracy(
        sbert.encode(test_sentences), test_labels)
    print(f"  loss {sbert.loss_[0]:.4f} -> {sbert.loss_[-1]:.4f}")
    print(f"  train {sbert_train:.3f}  test {sbert_test:.3f}")
    assert sbert_train == 1.0
    assert sbert_test >= 0.95

    print("== gradient check ==")
    probe = SBertEncoder(embeddings, epochs=1, seed=7)
    batch = batches[0]
    _, grads = probe.loss_and_grads(batch)
    epsilon = 1e-6
    worst = 0.0
    entries = 0

    def relative(parameter, index, analytic):
        original = parameter[index]
        parameter[index] = original + epsilon
        plus = probe.loss_and_grads(batch)[0]
        parameter[index] = original - epsilon
        minus = probe.loss_and_grads(batch)[0]
        parameter[index] = original
        numeric = (plus - minus) / (2.0 * epsilon)
        return abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-12)

    used = sorted({token for pair in batch for sentence in pair
                   for token in sentence})
    for token in used[:4]:
        for column in (0, 3):
            error = relative(probe.embeddings, (token, column),
                             grads["embeddings"][token, column])
            worst = max(worst, error)
            entries += 1
    for index in [(0, 0), (2, 3), (5, 6), (7, 7)]:
        error = relative(probe.projection, index,
                         grads["projection"][index])
        worst = max(worst, error)
        entries += 1
    for index in [(0,), (4,)]:
        error = relative(probe.bias, index, grads["bias"][index])
        worst = max(worst, error)
        entries += 1
    print(f"  worst relative error {worst:.1e} over {entries} entries")
    assert worst < 1e-6

    print("== invariants ==")
    sentence = train_sentences[0]
    token = sentence[0]
    count = sum(row.count(token) for row in train_sentences)
    probability = count / sum(len(row) for row in train_sentences)
    expected_weight = 1e-3 / (1e-3 + probability)
    assert np.isclose(weighted_encoder.weights_[token], expected_weight)
    assert (weighted_encoder.weights_[25:31].mean()
            < weighted_encoder.weights_[:25].mean())
    whitened_train = whitening_encoder.encode(train_sentences)
    covariance = np.cov(whitened_train.T, bias=True)
    assert np.max(np.abs(covariance - np.eye(embeddings.shape[1]))) < 1e-6
    projected = removed_encoder.encode(train_sentences) @ removed_encoder.component_
    assert np.max(np.abs(projected)) < 1e-9
    unit = sbert.encode(test_sentences)
    scores = unit @ unit.T
    same = []
    different = []
    for left in range(len(test_sentences)):
        for right in range(left + 1, len(test_sentences)):
            if test_labels[left] == test_labels[right]:
                same.append(scores[left, right])
            else:
                different.append(scores[left, right])
    print(f"  sbert same-topic {np.mean(same):.3f} vs "
          f"different {np.mean(different):.3f}")
    assert np.mean(same) > np.mean(different) + 0.2
    assert np.allclose(mean_encoder.encode([sentence])[0],
                       embeddings[sentence].mean(axis=0))
    assert np.allclose(max_encoder.encode([sentence])[0],
                       embeddings[sentence].max(axis=0))
    assert np.allclose(cls_encoder.encode([sentence])[0],
                       embeddings[sentence[0]])

    print("== determinism ==")
    again_sentences, again_labels, again_embeddings = _corpus(100, seed=0)
    assert again_sentences == train_sentences
    assert np.array_equal(again_labels, train_labels)
    assert np.array_equal(again_embeddings, embeddings)
    other_sentences, _, other_embeddings = _corpus(100, seed=1)
    assert other_sentences != train_sentences
    assert not np.array_equal(other_embeddings, embeddings)
    first = SBertEncoder(embeddings, epochs=5, seed=11).fit(batches)
    second = SBertEncoder(embeddings, epochs=5, seed=11).fit(batches)
    third = SBertEncoder(embeddings, epochs=5, seed=12).fit(batches)
    assert np.array_equal(first.embeddings, second.embeddings)
    assert np.array_equal(first.projection, second.projection)
    assert not np.array_equal(first.embeddings, third.embeddings)
    print("  same seed is identical; a different seed is not")

    print("== refusals ==")
    _refusals()

    print("\nsentence_embeddings demo passed")


if __name__ == "__main__":
    demo()
