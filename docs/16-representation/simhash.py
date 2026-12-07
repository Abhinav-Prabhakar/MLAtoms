"""SimHash — random-hyperplane signatures and Hamming retrieval.

Chapter:   16-representation
Companion: simhash.md
Tier 3 · 3 variants: simhash, random_hyperplane, hamming
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("simhash", "random_hyperplane", "hamming")
MASK64 = (1 << 64) - 1


def _stable_hash(text: str) -> int:
    """FNV-1a over the UTF-8 bytes; independent of Python's salted `hash`."""
    value = 14_695_981_039_346_656_037
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 1_099_511_628_211) & MASK64
    return value


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _non_negative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _check_vectors(vectors) -> np.ndarray:
    """Validate a dense matrix and return row-normalised directions."""
    try:
        array = np.asarray(vectors, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("vectors must be a rectangular array of numbers") from error
    if array.ndim != 2:
        raise ValueError("vectors must be two-dimensional")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("vectors need at least one row and one column")
    if not np.all(np.isfinite(array)):
        raise ValueError("vectors must be finite")
    norms = np.linalg.norm(array, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("vectors must not contain a zero row")
    return array / norms[:, None]


def _check_weighted_documents(documents) -> list[dict[str, float]]:
    """Validate a non-empty list of non-empty feature-weight dictionaries."""
    if not isinstance(documents, (list, tuple)) or not documents:
        raise ValueError("documents must be a non-empty list of dictionaries")
    cleaned = []
    for document in documents:
        if not isinstance(document, dict) or not document:
            raise ValueError("each document must be a non-empty dictionary")
        row = {}
        for feature, weight in document.items():
            if not isinstance(feature, str) or not feature:
                raise ValueError("features must be non-empty strings")
            try:
                value = float(weight)
            except (TypeError, ValueError) as error:
                raise ValueError("weights must be numbers") from error
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("weights must be finite and positive")
            row[feature] = value
        cleaned.append(row)
    return cleaned


def _check_signature(signature, bits: int) -> np.ndarray:
    array = np.asarray(signature)
    if array.ndim != 1 or len(array) != bits:
        raise ValueError("a signature must be one-dimensional and `bits` long")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError("signatures must contain only zeros and ones")
    return array.astype(np.uint8)


def _check_signatures(signatures, bits: int) -> np.ndarray:
    array = np.asarray(signatures)
    if array.ndim != 2 or array.shape[1] != bits or len(array) < 1:
        raise ValueError("signatures must be a non-empty `(n, bits)` matrix")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError("signatures must contain only zeros and ones")
    return array.astype(np.uint8)


class SimHash:
    """Random hyperplanes, with a feature-hashed path for sparse documents.

    `random_hyperplane` and `hamming` project dense vectors. `simhash` builds
    the same projection lazily from weighted features, so the vocabulary does
    not have to be materialised.
    """

    def __init__(self, variant: str = "simhash", *, bits: int = 64,
                 seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.bits = _positive_int(bits, "bits")
        self.seed = _non_negative_int(seed, "seed")
        self._rng = np.random.default_rng(self.seed)
        self._hyperplanes = None
        self._feature_cache: dict[str, np.ndarray] = {}

    def _feature_weights(self, feature: str) -> np.ndarray:
        cached = self._feature_cache.get(feature)
        if cached is None:
            rng = np.random.default_rng([self.seed, _stable_hash(feature)])
            cached = rng.standard_normal(self.bits)
            self._feature_cache[feature] = cached
        return cached

    def _project(self, vectors) -> np.ndarray:
        array = _check_vectors(vectors)
        if self._hyperplanes is None:
            self._hyperplanes = self._rng.standard_normal(
                (array.shape[1], self.bits))
        elif self._hyperplanes.shape[0] != array.shape[1]:
            raise ValueError("vectors must keep the same dimension")
        return (array @ self._hyperplanes >= 0).astype(np.uint8)

    def signature(self, vectors) -> np.ndarray:
        """Return an `(n, bits)` signature for dense vectors."""
        if self.variant == "simhash":
            raise ValueError("the simhash variant takes signature_documents()")
        return self._project(vectors)

    def signature_documents(self, documents) -> np.ndarray:
        """Return an `(n, bits)` signature for weighted feature dictionaries."""
        if self.variant != "simhash":
            raise ValueError("signature_documents() requires variant 'simhash'")
        rows = _check_weighted_documents(documents)
        votes = np.zeros((len(rows), self.bits))
        for index, document in enumerate(rows):
            for feature, weight in document.items():
                votes[index] += weight * self._feature_weights(feature)
        return (votes >= 0).astype(np.uint8)

    def hamming(self, left, right) -> int:
        """Exact Hamming distance between two signatures."""
        first = _check_signature(left, self.bits)
        second = _check_signature(right, self.bits)
        return int(np.count_nonzero(first != second))

    def similarity(self, left, right) -> float:
        """Cosine estimate, or agreement for the `hamming` variant."""
        distance = self.hamming(left, right)
        if self.variant == "hamming":
            return 1.0 - distance / self.bits
        angle = np.pi * distance / self.bits
        return float(np.clip(np.cos(angle), -1.0, 1.0))

    def nearest(self, query, signatures, *, k: int = 1,
                exclude: int | None = None) -> np.ndarray:
        """Return the `k` indices with the smallest Hamming distance."""
        query = _check_signature(query, self.bits)
        rows = _check_signatures(signatures, self.bits)
        k = _positive_int(k, "k")
        available = len(rows) - (exclude is not None)
        if k > available:
            raise ValueError("k is larger than the number of candidates")
        distances = np.count_nonzero(rows != query, axis=1)
        if exclude is not None:
            if not isinstance(exclude, (int, np.integer)) or isinstance(
                    exclude, bool):
                raise ValueError("exclude must be an integer index")
            if not 0 <= exclude < len(rows):
                raise ValueError("exclude is out of range")
            distances[exclude] = self.bits + 1
        order = np.argsort(distances, kind="stable")[:k]
        return order


def _vector_corpus(seed: int = 0, clusters: int = 6, per_cluster: int = 20,
                   dimensions: int = 16):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dimensions))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    vectors, labels = [], []
    for cluster in range(clusters):
        for _ in range(per_cluster):
            noise = rng.standard_normal(dimensions) / np.sqrt(dimensions)
            vectors.append(centers[cluster] + 0.55 * noise)
            labels.append(cluster)
    order = rng.permutation(len(vectors))
    return np.asarray(vectors)[order], np.asarray(labels)[order]


def _document_corpus(seed: int = 0, count: int = 60, topics: int = 6,
                     base: int = 20, noise: int = 5, vocabulary: int = 200):
    rng = np.random.default_rng(seed)
    words = [f"t{i}" for i in range(vocabulary)]
    bases = [rng.choice(words, size=base, replace=False).tolist()
             for _ in range(topics)]
    documents, labels = [], []
    for index in range(count):
        label = index % topics
        row = {word: 1.0 for word in bases[label]}
        for word in rng.choice(words, size=noise, replace=False):
            row[word] = row.get(word, 0.0) + 0.5
        documents.append(row)
        labels.append(label)
    order = rng.permutation(count)
    return ([documents[i] for i in order],
            np.asarray([labels[i] for i in order]))


def _document_matrix(documents) -> np.ndarray:
    vocabulary = sorted({feature for row in documents for feature in row})
    index = {feature: position for position, feature in enumerate(vocabulary)}
    matrix = np.zeros((len(documents), len(vocabulary)))
    for row, document in enumerate(documents):
        for feature, weight in document.items():
            matrix[row, index[feature]] = weight
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / norms


def _hamming_matrix(signatures: np.ndarray) -> np.ndarray:
    return np.count_nonzero(signatures[:, None, :] != signatures[None, :, :],
                            axis=2)


def _pair_mae(estimate: np.ndarray, exact: np.ndarray) -> float:
    upper = np.triu_indices(len(exact), 1)
    return float(np.mean(np.abs(estimate[upper] - exact[upper])))


def _nn_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = scores.copy()
    np.fill_diagonal(scores, -np.inf)
    return float(np.mean(labels[scores.argmax(axis=1)] == labels))


def _refusals(vectors, documents, dense, sparse) -> tuple[int, int]:
    def mismatched_dimensions():
        model = SimHash("random_hyperplane", bits=8, seed=0)
        model.signature([[1.0, 0.0]])
        model.signature([[1.0, 0.0, 0.0]])

    candidate_signatures = dense.signature(vectors)

    bad_calls = [
        lambda: SimHash("nope"),
        lambda: SimHash("random_hyperplane", bits=0),
        lambda: SimHash("random_hyperplane", seed=-1),
        lambda: sparse.signature(vectors),
        lambda: dense.signature_documents(documents),
        lambda: dense.signature([1.0, 2.0, 3.0]),
        lambda: dense.signature([[0.0, 0.0, 0.0]]),
        lambda: dense.signature([[1.0, np.nan]]),
        mismatched_dimensions,
        lambda: sparse.signature_documents([]),
        lambda: sparse.signature_documents([[]]),
        lambda: sparse.signature_documents([{}]),
        lambda: sparse.signature_documents([{"a": -1.0}]),
        lambda: sparse.signature_documents([{"a": 0.0}]),
        lambda: sparse.signature_documents([{1: 1.0}]),
        lambda: sparse.signature_documents([{"a": np.inf}]),
        lambda: dense.similarity([0] * (dense.bits - 1), [0] * dense.bits),
        lambda: dense.similarity([0] * dense.bits, [2] + [0] * (dense.bits - 1)),
        lambda: dense.hamming([0] * 8, [0] * 8),
        lambda: dense.nearest([0] * dense.bits, [0] * dense.bits),
        lambda: dense.nearest([0] * dense.bits, candidate_signatures, k=0),
        lambda: dense.nearest([0] * dense.bits, candidate_signatures,
                              k=len(vectors) + 1),
        lambda: dense.nearest([0] * dense.bits, candidate_signatures,
                              exclude=len(vectors)),
    ]
    refused = 0
    for call in bad_calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused, len(bad_calls)


def demo() -> None:
    vectors, vector_labels = _vector_corpus()
    documents, document_labels = _document_corpus()
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    exact_vectors = unit @ unit.T
    document_matrix = _document_matrix(documents)
    exact_documents = document_matrix @ document_matrix.T

    print("== corpus ==")
    print(f"  {len(vectors)} vectors, 16 dimensions, 6 clusters")
    print(f"  {len(documents)} documents, 6 topics, 20 base + 5 noise features")

    print("== known angle ==")
    pair = SimHash("random_hyperplane", bits=512, seed=3)
    left = np.array([[1.0, 0.0]])
    right = np.array([[0.5, np.sqrt(3.0) / 2.0]])
    pair_signature = pair.signature(np.vstack([left, right]))
    disagreement = float(np.mean(pair_signature[0] != pair_signature[1]))
    estimate = pair.similarity(pair_signature[0], pair_signature[1])
    print(f"  60 degrees: disagreement {disagreement:.3f} "
          f"(theory 0.333), cosine {estimate:.3f} (theory 0.500)")
    assert abs(disagreement - 1 / 3) < 0.05
    assert abs(estimate - 0.5) < 0.08

    print("== random hyperplane ==")
    dense = SimHash("random_hyperplane", bits=256, seed=0)
    dense_signature = dense.signature(vectors)
    dense_distance = _hamming_matrix(dense_signature)
    dense_estimate = np.cos(np.pi * dense_distance / dense.bits)
    dense_error = _pair_mae(dense_estimate, exact_vectors)
    exact_accuracy = _nn_accuracy(exact_vectors, vector_labels)
    dense_accuracy = _nn_accuracy(dense_estimate, vector_labels)
    print(f"  mean absolute cosine error {dense_error:.4f}")
    print(f"  top-1 retrieval: exact {exact_accuracy:.3f}  "
          f"simhash {dense_accuracy:.3f}")
    assert dense_error < 0.09
    assert dense_accuracy >= 0.95

    print("== simhash documents ==")
    sparse = SimHash("simhash", bits=128, seed=1)
    document_signature = sparse.signature_documents(documents)
    document_distance = _hamming_matrix(document_signature)
    document_estimate = np.cos(np.pi * document_distance / sparse.bits)
    document_error = _pair_mae(document_estimate, exact_documents)
    exact_document_accuracy = _nn_accuracy(exact_documents, document_labels)
    document_accuracy = _nn_accuracy(document_estimate, document_labels)
    print(f"  mean absolute cosine error {document_error:.4f}")
    print(f"  top-1 retrieval: exact {exact_document_accuracy:.3f}  "
          f"simhash {document_accuracy:.3f}")

    known = SimHash("simhash", bits=512, seed=4)
    known_signature = known.signature_documents([
        {"a": 1.0, "b": 1.0},
        {"a": 1.0, "c": 1.0},
    ])
    known_estimate = known.similarity(known_signature[0], known_signature[1])
    print(f"  known pair: exact 0.500  estimate {known_estimate:.3f}")
    assert document_error < 0.10
    assert document_accuracy >= 0.90
    assert abs(known_estimate - 0.5) < 0.10

    print("== hamming retrieval ==")
    binary = SimHash("hamming", bits=256, seed=2)
    binary_signature = binary.signature(vectors)
    binary_distance = _hamming_matrix(binary_signature)
    binary_similarity = 1.0 - binary_distance / binary.bits
    upper = np.triu_indices(len(vectors), 1)
    same = vector_labels[upper[0]] == vector_labels[upper[1]]
    within_hamming = float(binary_similarity[upper][same].mean())
    across_hamming = float(binary_similarity[upper][~same].mean())
    within_cosine = float(exact_vectors[upper][same].mean())
    across_cosine = float(exact_vectors[upper][~same].mean())
    binary_accuracy = _nn_accuracy(binary_similarity, vector_labels)
    nearest_hits = 0
    for index in range(len(vectors)):
        neighbour = int(binary.nearest(binary_signature[index],
                                       binary_signature, k=1,
                                       exclude=index)[0])
        nearest_hits += int(vector_labels[neighbour] == vector_labels[index])
    nearest_accuracy = nearest_hits / len(vectors)
    print(f"  Hamming agreement: within {within_hamming:.3f}  "
          f"across {across_hamming:.3f}")
    print(f"  exact cosine:      within {within_cosine:.3f}  "
          f"across {across_cosine:.3f}")
    print(f"  top-1 retrieval {binary_accuracy:.3f}; nearest() "
          f"{nearest_accuracy:.3f} over "
          f"{len(vectors) * (len(vectors) - 1)} comparisons")
    assert binary_accuracy >= 0.90
    assert nearest_accuracy == binary_accuracy
    assert within_hamming > across_hamming + 0.2

    print("== invariants ==")
    scaled = SimHash("random_hyperplane", bits=64, seed=5)
    signatures = scaled.signature([vectors[0], 5.0 * vectors[0]])
    orthogonal = np.array([[1.0, 0.0], [0.0, 1.0]])
    orthogonal_signature = pair.signature(orthogonal)
    orthogonal_estimate = pair.similarity(orthogonal_signature[0],
                                          orthogonal_signature[1])
    complement = 1 - dense_signature[0]
    complement_distance = dense.hamming(dense_signature[0], complement)
    print(f"  scaling invariance: {np.array_equal(signatures[0], signatures[1])}  "
          f"orthogonal cosine {orthogonal_estimate:+.3f}  "
          f"complement distance {complement_distance}")
    assert np.array_equal(signatures[0], signatures[1])
    assert abs(orthogonal_estimate) < 0.10
    assert complement_distance == dense.bits
    assert dense.similarity(dense_signature[0], complement) == -1.0

    print("== determinism ==")
    left_signature = SimHash("random_hyperplane", bits=32, seed=6)
    right_signature = SimHash("random_hyperplane", bits=32, seed=6)
    other_signature = SimHash("random_hyperplane", bits=32, seed=7)
    first = left_signature.signature(vectors[:5])
    second = right_signature.signature(vectors[:5])
    third = other_signature.signature(vectors[:5])
    print(f"  same seed identical: {np.array_equal(first, second)}  "
          f"different seed differs: {not np.array_equal(first, third)}")
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)

    print("== refusals ==")
    refused, total = _refusals(vectors, documents, dense, sparse)
    print(f"  {refused} of {total} malformed calls refused")
    assert refused == total

    print("\nsimhash demo passed")


if __name__ == "__main__":
    demo()
