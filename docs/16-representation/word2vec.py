"""word2vec — predict context, keep the input vectors.

Chapter:   16-representation
Companion: word2vec.md
Tier 1 · 6 variants: skipgram, cbow, negative_sampling,
hierarchical_softmax, subsampling, sg_negative
"""

from __future__ import annotations

import heapq
from functools import partial

import numpy as np

VARIANTS = ("skipgram", "cbow", "negative_sampling", "hierarchical_softmax",
            "subsampling", "sg_negative")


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


class Word2Vec:
    """Train word embeddings with one of six word2vec objectives.

    `sentences` is a list of token lists. `fit` builds a sorted
    vocabulary, initialises two embedding matrices, and trains with SGD.
    The learned input vectors are `embeddings_`, shape `(V, dim)`; the
    output or context vectors are `w_out`, same shape.

    - `skipgram`: predict each context word from the centre with a full
      softmax over the vocabulary.
    - `cbow`: predict the centre from the mean of its context vectors,
      full softmax.
    - `negative_sampling`: skip-gram with logistic loss against `negative`
      sampled words, no subsampling.
    - `hierarchical_softmax`: skip-gram with a Huffman tree of binary
      logistic decisions, one per internal node on the path.
    - `subsampling`: skip-gram with full softmax after dropping frequent
      tokens with probability `(sqrt(f/t)+1) * t/f`.
    - `sg_negative`: negative sampling plus subsampling, the recipe from
      the word2vec paper.

    All variants use a constant learning rate and a seeded `numpy`
    generator, so a demo is reproducible.
    """

    def __init__(self, *, variant: str = "sg_negative", dim: int = 16,
                 window: int = 2, negative: int = 5,
                 epochs: int = 5, learning_rate: float = 0.05,
                 subsample: float = 1e-3, min_count: int = 1,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(dim, (int, np.integer)) or isinstance(dim, bool):
            raise ValueError("dim must be an integer >= 1")
        if dim < 1:
            raise ValueError("dim must be an integer >= 1")
        if not isinstance(window, (int, np.integer)) or isinstance(window, bool):
            raise ValueError("window must be an integer >= 1")
        if window < 1:
            raise ValueError("window must be an integer >= 1")
        if not isinstance(negative, (int, np.integer)) or isinstance(
                negative, bool):
            raise ValueError("negative must be an integer >= 1")
        if negative < 1:
            raise ValueError("negative must be an integer >= 1")
        if not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool):
            raise ValueError("epochs must be an integer >= 1")
        if epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if not np.isfinite(subsample) or subsample <= 0.0:
            raise ValueError("subsample must be positive and finite")
        if not isinstance(min_count, (int, np.integer)) or isinstance(
                min_count, bool):
            raise ValueError("min_count must be an integer >= 1")
        if min_count < 1:
            raise ValueError("min_count must be an integer >= 1")
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be an integer >= 0")
        if seed < 0:
            raise ValueError("seed must be an integer >= 0")

        self.variant = variant
        self.dim = int(dim)
        self.window = int(window)
        self.negative = int(negative)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.min_count = int(min_count)
        self.seed = int(seed)

        self.vocabulary_ = None
        self.words_ = None
        self.counts_ = None
        self.n_words_ = None
        self.w_in = None
        self.w_out = None
        self.w_hs = None
        self.root_ = None
        self.paths_ = None
        self.left_ = None
        self.right_ = None
        self.negative_probabilities_ = None
        self.loss_ = []
        self.embeddings_ = None

    # -- helpers ------------------------------------------------------------ #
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

    def _draw_negatives(self, context: int, rng) -> np.ndarray:
        """Sample negatives without replacing the positive word."""
        probabilities = self.negative_probabilities_.copy()
        probabilities[context] = 0.0
        probabilities /= probabilities.sum()
        return rng.choice(self.n_words_, size=self.negative,
                          p=probabilities)

    # -- fitting ------------------------------------------------------------ #
    def fit(self, sentences) -> Word2Vec:
        """Build the vocabulary and train the embeddings."""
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

        if self.variant == "cbow":
            examples = _cbow_examples(ids, self.window)
            if not examples:
                raise ValueError("no training pairs; use longer sentences")
            data_size = len(examples)
        else:
            pairs = _skipgram_pairs(ids, self.window)
            if not pairs:
                raise ValueError("no training pairs; use longer sentences")
            data_size = len(pairs)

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

    # -- inspection --------------------------------------------------------- #
    def vector(self, word: str) -> np.ndarray:
        """Input embedding of `word`, shape (dim,)."""
        if self.w_in is None:
            raise ValueError("call fit before vector")
        if word not in self.vocabulary_:
            raise ValueError(f"unknown word {word!r}")
        return self.w_in[self.vocabulary_[word]].copy()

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


def _topic_corpus() -> list:
    animals = ["cat", "dog", "horse", "cow"]
    vehicles = ["car", "bus", "train", "plane"]
    sentences = []
    for shift in range(12):
        sentences.append([animals[(shift + j) % 4] for j in range(5)])
        sentences.append([vehicles[(shift + j) % 4] for j in range(5)])
    return sentences


def _loss(fn, *args) -> float:
    return fn(*args)[0]


def _numerical_grad(loss, matrix, i, j, eps=1e-6) -> float:
    old = matrix[i, j]
    matrix[i, j] = old + eps
    plus = loss()
    matrix[i, j] = old - eps
    minus = loss()
    matrix[i, j] = old
    return (plus - minus) / (2.0 * eps)


def demo() -> None:
    print("== softmax and subsampling ==")
    uniform = _softmax(np.zeros(5))
    assert np.allclose(uniform, 0.2)
    assert abs(_keep_probability(0.001, 0.001) - 1.0) < 1e-12
    frequent = _keep_probability(0.2, 0.001)
    print(f"  uniform probabilities {uniform[0]:.2f}; keep frequent "
          f"{frequent:.4f}")
    assert 0.0 < frequent < 1.0
    assert _keep_probability(0.0005, 0.001) == 1.0

    print("\n== gradient checks ==")
    tiny = [["a", "b", "c"], ["b", "c", "a"]]
    for variant in ("skipgram", "cbow", "negative_sampling",
                    "hierarchical_softmax"):
        model = Word2Vec(variant=variant, dim=4, window=1, negative=2,
                         epochs=1, seed=3).fit(tiny)
        center = model.vocabulary_["a"]
        context = model.vocabulary_["b"]
        if variant == "cbow":
            contexts = [model.vocabulary_["b"], model.vocabulary_["c"]]
            loss_fn = partial(_loss, model._cbow_pair, contexts, center)
            loss, grad_h, _ = model._cbow_pair(contexts, center)
            error = abs(_numerical_grad(loss_fn, model.w_in, contexts[0], 0)
                        - grad_h[0] / len(contexts))
        elif variant == "negative_sampling":
            negatives = np.array([model.vocabulary_["c"]])
            loss_fn = partial(_loss, model._sgns_pair, center, context,
                              negatives)
            loss, grad_h, _ = model._sgns_pair(center, context, negatives)
            error = abs(_numerical_grad(loss_fn, model.w_in, center, 0)
                        - grad_h[0])
        elif variant == "hierarchical_softmax":
            loss_fn = partial(_loss, model._hs_pair, center, context)
            loss, grad_h, _ = model._hs_pair(center, context)
            error = abs(_numerical_grad(loss_fn, model.w_in, center, 0)
                        - grad_h[0])
        else:
            loss_fn = partial(_loss, model._softmax_pair, center, context)
            loss, grad_h, _ = model._softmax_pair(center, context)
            error = abs(_numerical_grad(loss_fn, model.w_in, center, 0)
                        - grad_h[0])
        assert error < 1e-6
        print(f"  {variant:20s} input-gradient error {error:.1e}")

    print("\n== hierarchical probabilities ==")
    tree = Word2Vec(variant="hierarchical_softmax", dim=4, window=1,
                    epochs=1, seed=1).fit(tiny)
    probabilities = tree._hs_probabilities(tree.w_in[0])
    print(f"  sum over words {probabilities.sum():.12f}")
    assert abs(probabilities.sum() - 1.0) < 1e-12
    assert np.all(probabilities > 0.0)
    assert len(tree.paths_[0]) == len(tree.paths_[1]) == 2

    print("\n== training loss ==")
    corpus = _topic_corpus()
    models = {}
    for variant in VARIANTS:
        model = Word2Vec(variant=variant, dim=8, window=2, negative=5,
                         epochs=120, learning_rate=0.05, subsample=0.02,
                         seed=0).fit(corpus)
        models[variant] = model
        first, last = model.loss_[0], model.loss_[-1]
        assert last < first
        print(f"  {variant:20s} {first:.4f} -> {last:.4f}")
    assert all(len(model.loss_) == 120 for model in models.values())

    print("\n== topic geometry ==")
    model = models["sg_negative"]
    animal = ["cat", "dog", "horse", "cow"]
    vehicle = ["car", "bus", "train", "plane"]
    within = [model.similarity(a, b) for a in animal for b in animal
              if a < b]
    within += [model.similarity(a, b) for a in vehicle for b in vehicle
               if a < b]
    across = [model.similarity(a, b) for a in animal for b in vehicle]
    within_mean = float(np.mean(within))
    across_mean = float(np.mean(across))
    print(f"  mean within {within_mean:.4f}, across {across_mean:.4f}")
    assert within_mean > across_mean
    assert abs(model.similarity("cat", "cat") - 1.0) < 1e-12
    nearest = model.most_similar("cat", 1)[0][0]
    print(f"  nearest to cat: {nearest}")
    assert nearest in animal

    print("\n== subsampling ==")
    filtered = _subsample([[0, 0, 0, 1, 2]] * 8,
                          np.array([24.0, 8.0, 8.0]), 0.02,
                          np.random.default_rng(0))
    kept = sum(len(sentence) for sentence in filtered)
    print(f"  {kept} tokens kept of 40")
    assert kept < 40
    assert any(1 in sentence or 2 in sentence for sentence in filtered)

    print("\n== refusals ==")
    bad = [
        lambda: Word2Vec(variant="nope"),
        lambda: Word2Vec(dim=0),
        lambda: Word2Vec(window=0),
        lambda: Word2Vec(negative=0),
        lambda: Word2Vec(epochs=0),
        lambda: Word2Vec(learning_rate=0.0),
        lambda: Word2Vec(subsample=0.0),
        lambda: Word2Vec(min_count=0),
        lambda: Word2Vec(seed=-1),
        lambda: Word2Vec().fit([]),
        lambda: Word2Vec().fit("abc"),
        lambda: Word2Vec().fit(["abc"]),
        lambda: Word2Vec().fit([["a", 1]]),
        lambda: Word2Vec().fit([[""]]),
        lambda: Word2Vec(min_count=99).fit([["a", "b"]]),
        lambda: Word2Vec().fit([["a"]]),
        lambda: Word2Vec().fit([["a"], ["b"]]),
        lambda: Word2Vec().vector("a"),
        lambda: Word2Vec().similarity("a", "b"),
        lambda: Word2Vec().most_similar("a"),
        lambda: Word2Vec().fit([["a", "b"]]).vector("z"),
        lambda: Word2Vec().fit([["a", "b"]]).similarity("a", "z"),
        lambda: Word2Vec().fit([["a", "b"]]).most_similar("a", 0),
        lambda: Word2Vec().fit([["a", "b"]]).most_similar("a", 2),
        lambda: Word2Vec().fit([["a", "b"]]).most_similar("a", 1.5),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\nword2vec demo passed")


if __name__ == "__main__":
    demo()
