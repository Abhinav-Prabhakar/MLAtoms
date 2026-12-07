"""MinHash — estimate Jaccard similarity from a tiny sketch.

Chapter:   16-representation
Companion: minhash.md
Tier 3 · 4 variants: minhash, lsh_banding, one_permutation, b_bit
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("minhash", "lsh_banding", "one_permutation", "b_bit")

# The largest 32-bit prime. Every hash below is a modular linear map over it.
PRIME = 4_294_967_291
MASK64 = (1 << 64) - 1


def _stable_hash(token: str) -> int:
    """FNV-1a over the UTF-8 bytes; independent of Python's salted `hash`."""
    value = 14_695_981_039_346_656_037
    for byte in token.encode("utf-8"):
        value ^= byte
        value = (value * 1_099_511_628_211) & MASK64
    return value % PRIME


def _check_documents(documents) -> list[frozenset[str]]:
    """Validate a sequence of non-empty token sets and copy it."""
    if not isinstance(documents, (list, tuple)) or not documents:
        raise ValueError("documents must be a non-empty list of token sets")
    cleaned = []
    for document in documents:
        if not isinstance(document, (set, frozenset)):
            raise ValueError("each document must be a set or frozenset")
        if not document:
            raise ValueError("documents must not be empty")
        for token in document:
            if not isinstance(token, str) or not token:
                raise ValueError("tokens must be non-empty strings")
        cleaned.append(frozenset(document))
    return cleaned


def jaccard(left, right) -> float:
    """Exact Jaccard similarity of two non-empty token sets."""
    if not isinstance(left, (set, frozenset)):
        raise ValueError("left must be a set or frozenset")
    if not isinstance(right, (set, frozenset)):
        raise ValueError("right must be a set or frozenset")
    if not left or not right:
        raise ValueError("jaccard is undefined for an empty set")
    return len(left & right) / len(left | right)


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


class MinHash:
    """A MinHash sketch with four ways to build or use the signature.

    `minhash` and `lsh_banding` use `num_hashes` independent linear hashes.
    `one_permutation` splits one hash into `num_hashes` bins; `b_bit` keeps
    only the low `bits` bits of each independent hash.
    """

    def __init__(self, variant: str = "minhash", *, num_hashes: int = 64,
                 bands: int = 12, rows: int = 5, bits: int = 8,
                 densify: bool = True, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.num_hashes = _positive_int(num_hashes, "num_hashes")
        self.densify = bool(densify)
        if variant == "lsh_banding":
            self.bands = _positive_int(bands, "bands")
            self.rows = _positive_int(rows, "rows")
            if self.bands * self.rows > self.num_hashes:
                raise ValueError("bands * rows must not exceed num_hashes")
        else:
            self.bands, self.rows = 0, 0
        if variant == "b_bit":
            self.bits = _positive_int(bits, "bits")
            if self.bits > 16:
                raise ValueError("bits must be at most 16")
        else:
            self.bits = 0

        rng = np.random.default_rng(seed)
        if variant == "one_permutation":
            self._a1 = int(rng.integers(1, PRIME))
            self._b1 = int(rng.integers(0, PRIME))
            self._a2 = rng.integers(1, PRIME, size=self.num_hashes,
                                    dtype=np.uint64)
            self._b2 = rng.integers(0, PRIME, size=self.num_hashes,
                                    dtype=np.uint64)
        else:
            self._a = rng.integers(1, PRIME, size=self.num_hashes,
                                   dtype=np.uint64)
            self._b = rng.integers(0, PRIME, size=self.num_hashes,
                                   dtype=np.uint64)

    def _hashes(self, document: frozenset[str]) -> np.ndarray:
        return np.fromiter((_stable_hash(token) for token in document),
                           dtype=np.uint64)

    def _minhash(self, hashes: np.ndarray) -> np.ndarray:
        values = (self._a[:, None] * hashes[None, :]
                  + self._b[:, None]) % np.uint64(PRIME)
        return values.min(axis=1)

    def _one_permutation(self, hashes: np.ndarray) -> np.ndarray:
        first = (np.uint64(self._a1) * hashes
                 + np.uint64(self._b1)) % np.uint64(PRIME)
        bins = (first % np.uint64(self.num_hashes)).astype(np.intp)
        values = first // np.uint64(self.num_hashes)
        signature = np.full(self.num_hashes, PRIME, dtype=np.uint64)
        np.minimum.at(signature, bins, values)
        empty = np.flatnonzero(signature == PRIME)
        if self.densify and len(empty):
            second = (self._a2[empty, None] * hashes[None, :]
                      + self._b2[empty, None]) % np.uint64(PRIME)
            signature[empty] = second.min(axis=1)
        return signature

    def signature(self, documents) -> np.ndarray:
        """Return an `(n, num_hashes)` uint64 sketch, one row per document."""
        rows = _check_documents(documents)
        signatures = np.empty((len(rows), self.num_hashes), dtype=np.uint64)
        for index, document in enumerate(rows):
            hashes = self._hashes(document)
            if self.variant == "one_permutation":
                signatures[index] = self._one_permutation(hashes)
            else:
                signatures[index] = self._minhash(hashes)
        if self.variant == "b_bit":
            signatures &= np.uint64((1 << self.bits) - 1)
        return signatures

    def similarity(self, left, right) -> float:
        """Estimate Jaccard similarity from two signature rows."""
        left = np.asarray(left)
        right = np.asarray(right)
        if left.ndim != 1 or right.ndim != 1:
            raise ValueError("signatures must be one-dimensional")
        if left.shape != right.shape:
            raise ValueError("signatures must have the same length")
        if len(left) != self.num_hashes:
            raise ValueError("signature length does not match num_hashes")
        matches = float(np.mean(left == right))
        if self.variant == "b_bit":
            chance = 2.0 ** (-self.bits)
            return float(np.clip((matches - chance) / (1.0 - chance), 0.0, 1.0))
        return matches

    def candidates(self, documents) -> list[tuple[int, int]]:
        """Return index pairs that collide in at least one LSH band."""
        if self.variant != "lsh_banding":
            raise ValueError("candidates() requires variant 'lsh_banding'")
        signatures = self.signature(documents)
        pairs = set()
        for band in range(self.bands):
            start = band * self.rows
            block = signatures[:, start:start + self.rows].tolist()
            buckets: dict[tuple, list[int]] = {}
            for index, key in enumerate(map(tuple, block)):
                bucket = buckets.setdefault(key, [])
                for other in bucket:
                    pairs.add((other, index))
                bucket.append(index)
        return sorted(pairs)


def _corpus(seed: int = 0, count: int = 80, clusters: int = 8,
            base: int = 32, noise: int = 8, vocabulary: int = 400):
    """Eight topics with a shared base and eight random extra words each."""
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(vocabulary)]
    bases = [set(rng.choice(words, size=base, replace=False).tolist())
             for _ in range(clusters)]
    documents, labels = [], []
    for index in range(count):
        label = index % clusters
        extra = set(rng.choice(words, size=noise, replace=False).tolist())
        documents.append(bases[label] | extra)
        labels.append(label)
    order = rng.permutation(count)
    return ([documents[i] for i in order],
            np.asarray([labels[i] for i in order]))


def _pairs(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _estimate(sketch: MinHash, signatures: np.ndarray,
              pairs: list[tuple[int, int]]) -> np.ndarray:
    return np.array([sketch.similarity(signatures[i], signatures[j])
                     for i, j in pairs])


def _refusals(sketch) -> int:
    documents = [{"a", "b"}, {"b", "c"}]
    bad_calls = [
        lambda: MinHash("nope"),
        lambda: MinHash("minhash", num_hashes=0),
        lambda: MinHash("lsh_banding", num_hashes=8, bands=3, rows=3),
        lambda: MinHash("lsh_banding", bands=0),
        lambda: MinHash("b_bit", bits=0),
        lambda: MinHash("b_bit", bits=17),
        lambda: sketch.signature([]),
        lambda: sketch.signature(["ab"]),
        lambda: sketch.signature([set()]),
        lambda: sketch.signature([{1, 2}]),
        lambda: sketch.signature([{"a"}, {""}]),
        lambda: sketch.similarity([1, 2], [1, 2, 3]),
        lambda: sketch.similarity([[1, 2]], [1, 2]),
        lambda: jaccard(set(), {"a"}),
        lambda: MinHash("minhash").candidates(documents),
        lambda: MinHash("lsh_banding", num_hashes=16).candidates([]),
    ]
    refused = 0
    for call in bad_calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def demo() -> None:
    documents, labels = _corpus()
    pairs = _pairs(len(documents))
    exact = np.array([jaccard(documents[i], documents[j])
                      for i, j in pairs])

    print("== corpus ==")
    sizes = [len(document) for document in documents]
    print(f"  {len(documents)} documents, {len(pairs)} pairs, "
          f"{min(sizes)}-{max(sizes)} tokens")
    print(f"  exact jaccard: mean {exact.mean():.3f}  "
          f"pairs >= 0.5: {int(np.sum(exact >= 0.5))}")

    print("== minhash ==")
    sketch = MinHash("minhash", num_hashes=64, seed=0)
    signatures = sketch.signature(documents)
    estimate = _estimate(sketch, signatures, pairs)
    error = np.abs(estimate - exact)
    self_similarity = min(sketch.similarity(signatures[i], signatures[i])
                          for i in range(len(documents)))
    print(f"  mean absolute error {error.mean():.4f}  "
          f"max {error.max():.4f}")
    print(f"  signed bias {np.mean(estimate - exact):+.4f}  "
          f"self similarity {self_similarity:.3f}")
    assert error.mean() < 0.04
    assert error.max() < 0.20
    assert self_similarity == 1.0

    known_left = {"a", "b", "c", "d"}
    known_right = {"a", "b", "e", "f"}
    known = MinHash("minhash", num_hashes=512, seed=3)
    known_signature = known.signature([known_left, known_right])
    known_estimate = known.similarity(known_signature[0], known_signature[1])
    print(f"  known pair: exact {jaccard(known_left, known_right):.3f}  "
          f"estimate {known_estimate:.3f}  (512 hashes)")
    assert abs(known_estimate - 1 / 3) < 0.08

    print("== lsh banding ==")
    lsh = MinHash("lsh_banding", num_hashes=60, bands=12, rows=5, seed=1)
    candidates = set(lsh.candidates(documents))
    truth = {pair for pair, value in zip(pairs, exact, strict=True)
             if value >= 0.5}
    total = len(pairs)
    recall = len(candidates & truth) / len(truth)
    false_positives = len(candidates - truth) / (total - len(truth))
    threshold = (1.0 - 0.5 ** (1.0 / lsh.bands)) ** (1.0 / lsh.rows)
    mean_positive = float(exact[exact >= 0.5].mean())
    collision = 1.0 - (1.0 - mean_positive ** lsh.rows) ** lsh.bands
    print(f"  {len(candidates)} candidates for {total} pairs  "
          f"true {len(truth)}")
    print(f"  recall {recall:.3f}  false-positive rate "
          f"{false_positives:.3f}")
    print(f"  threshold {threshold:.3f}  predicted recall at mean "
          f"positive {collision:.3f}")
    assert recall > 0.75
    assert false_positives < 0.01
    assert 0.55 < threshold < 0.57

    print("== one permutation ==")
    one = MinHash("one_permutation", num_hashes=64, seed=2)
    one_estimate = _estimate(one, one.signature(documents), pairs)
    one_error = float(np.mean(np.abs(one_estimate - exact)))
    one_bias = float(np.mean(one_estimate - exact))
    raw = MinHash("one_permutation", num_hashes=64, densify=False, seed=2)
    raw_estimate = _estimate(raw, raw.signature(documents), pairs)
    raw_bias = float(np.mean(raw_estimate - exact))
    print(f"  densified mean absolute error {one_error:.4f}  bias "
          f"{one_bias:+.4f}")
    print(f"  empty bins left as a sentinel: bias {raw_bias:+.3f}")
    assert one_error < 0.05
    assert abs(one_bias) < 0.02
    assert raw_bias > 0.20
    assert one_error < abs(raw_bias)

    print("== b-bit ==")
    for bits in (4, 8, 16):
        b_sketch = MinHash("b_bit", num_hashes=64, bits=bits, seed=0)
        b_signature = b_sketch.signature(documents)
        raw_matches = np.array([
            np.mean(b_signature[i] == b_signature[j]) for i, j in pairs])
        corrected = _estimate(b_sketch, b_signature, pairs)
        raw_bias = float(np.mean(raw_matches - exact))
        corrected_bias = float(np.mean(corrected - exact))
        raw_error = float(np.mean(np.abs(raw_matches - exact)))
        corrected_error = float(np.mean(np.abs(corrected - exact)))
        print(f"  {bits:2d} bits: raw mae {raw_error:.4f} bias "
              f"{raw_bias:+.4f}  corrected mae {corrected_error:.4f} bias "
              f"{corrected_bias:+.4f}")
        assert corrected_error <= raw_error + 0.002
        assert abs(corrected_bias) < abs(raw_bias) + 0.005

    print("== invariants ==")
    duplicate = MinHash("minhash", num_hashes=32, seed=4)
    first, second = duplicate.signature([documents[0], documents[0]])
    disjoint = duplicate.signature([{"x"}, {"y"}])
    print(f"  duplicate signatures equal: {np.array_equal(first, second)}  "
          f"disjoint sketch similarity "
          f"{duplicate.similarity(disjoint[0], disjoint[1]):.3f}")
    assert np.array_equal(first, second)
    assert duplicate.similarity(disjoint[0], disjoint[1]) == 0.0

    print("== determinism ==")
    left = MinHash("minhash", num_hashes=32, seed=5).signature(documents[:4])
    right = MinHash("minhash", num_hashes=32, seed=5).signature(documents[:4])
    other = MinHash("minhash", num_hashes=32, seed=6).signature(documents[:4])
    print(f"  same seed identical: {np.array_equal(left, right)}  "
          f"different seed differs: {not np.array_equal(left, other)}")
    assert np.array_equal(left, right)
    assert not np.array_equal(left, other)

    print("== refusals ==")
    refused = _refusals(sketch)
    print(f"  {refused} of 16 malformed calls refused")
    assert refused == 16

    print("\nminhash demo passed")


if __name__ == "__main__":
    demo()
