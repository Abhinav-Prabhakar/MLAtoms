"""Embeddings — discrete ids to vectors, from one-hot to rotary positions.

Chapter:   00-primitives
Companion: embeddings.md
Tier 2 · 9 variants: one_hot, hashing, sinusoidal, learned, rope, alibi,
relative_bias, factorized, binary

Three channels, mirroring how the variants are used. `encode(ids)` maps
integer ids to vectors (one_hot, hashing, sinusoidal-as-positions, learned,
factorized, binary). `rotate(x)` applies the rotary transform to already
projected queries/keys (rope only; identity otherwise). `bias(length)`
returns an additive attention bias (alibi, relative_bias; zeros otherwise).
"""

from __future__ import annotations

import os as _os
import sys as _sys

# random.py in this chapter shadows the stdlib `random` module when the
# chapter directory is sys.path[0] (script runs), which breaks numpy's
# lazy `np.random` import. Drop this directory before importing numpy.
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path = [_p for _p in _sys.path
             if _os.path.abspath(_p or _os.getcwd()) != _here]

import numpy as np  # noqa: E402

VARIANTS = (
    "one_hot", "hashing", "sinusoidal", "learned", "rope", "alibi",
    "relative_bias", "factorized", "binary",
)
TOKEN_VARIANTS = (
    "one_hot", "hashing", "sinusoidal", "learned", "factorized", "binary",
)
BIAS_VARIANTS = ("alibi", "relative_bias")

_MASK64 = (1 << 64) - 1
_SPLITMIX = 0x9E3779B97F4A7C15


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _seed_value(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _finite_positive(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _check_ids(ids, name: str = "ids") -> np.ndarray:
    array = np.asarray(ids)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be integers")
    if array.ndim == 0 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty array")
    if int(array.min()) < 0:
        raise ValueError(f"{name} must be non-negative")
    return array.astype(int)


def _hash64(ids: np.ndarray, seed: int) -> np.ndarray:
    """splitmix64 finaliser on (id + seed * golden): deterministic on every
    platform, unlike Python's salted `hash`. Returns uint64 buckets/signs."""
    state = ids.astype(np.uint64) + np.uint64(seed * _SPLITMIX & _MASK64)
    state = state + np.uint64(_SPLITMIX)
    state = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    state = (state ^ (state >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state ^ (state >> np.uint64(31))


def _frequencies(dim: int, base: float) -> np.ndarray:
    return base ** (-np.arange(0, dim, 2) / dim)


def _sinusoidal_table(length: int, dim: int, base: float) -> np.ndarray:
    angles = np.arange(length)[:, None] * _frequencies(dim, base)[None, :]
    table = np.zeros((length, dim))
    table[:, 0::2] = np.sin(angles)
    table[:, 1::2] = np.cos(angles)
    return table


def _rotate_pairs(x: np.ndarray, angles: np.ndarray) -> np.ndarray:
    shape = x.shape
    pairs = x.reshape(shape[:-1] + (shape[-1] // 2, 2))
    cosine = np.cos(angles)
    sine = np.sin(angles)
    lead = (1,) * (x.ndim - 2) if x.ndim > 2 else ()
    if lead:
        cosine = cosine.reshape(lead + cosine.shape[-2:])
        sine = sine.reshape(lead + sine.shape[-2:])
    out = np.empty_like(pairs)
    out[..., 0] = pairs[..., 0] * cosine - pairs[..., 1] * sine
    out[..., 1] = pairs[..., 0] * sine + pairs[..., 1] * cosine
    return out.reshape(shape)


class Embedder:
    """Discrete-to-vector encoding behind one `variant=` selector.

    Parameters
    ----------
    variant : one of VARIANTS
    vocab : int, default 64
        Number of token ids for learned/factorized/one_hot tables.
    dim : int, default 16
        Output width (hashing buckets and binary bits default from it).
    max_distance : int, default 32
        Clip for relative_bias distances.
    heads : int, default 4
        Heads for alibi slopes and the per-head relative bias table.
    rank : int, default 4
        Bottleneck rank of the factorized variant.
    seed : int, default 0
        Seed for learned/relative-bias tables and the hash mixer.
    """

    def __init__(
        self,
        variant: str = "learned",
        *,
        vocab: int = 64,
        dim: int = 16,
        base: float = 10000.0,
        max_distance: int = 32,
        heads: int = 4,
        rank: int = 4,
        buckets: int | None = None,
        bits: int | None = None,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.vocab = _positive_int(vocab, "vocab")
        self.dim = _positive_int(dim, "dim")
        self.base = _finite_positive(base, "base")
        self.max_distance = _positive_int(max_distance, "max_distance")
        self.heads = _positive_int(heads, "heads")
        self.rank = _positive_int(rank, "rank")
        self.seed = _seed_value(seed)
        if variant == "rope" and self.dim % 2:
            raise ValueError("rope needs an even dim (coordinate pairs)")
        if variant == "sinusoidal" and self.dim % 2:
            raise ValueError("sinusoidal needs an even dim (sin/cos pairs)")
        self.buckets = (
            self.dim if buckets is None else _positive_int(buckets, "buckets")
        )
        if bits is None:
            bits = max(1, int(np.ceil(np.log2(max(self.vocab, 2)))))
        self.bits = _positive_int(bits, "bits")
        rng = np.random.default_rng(self.seed)
        self.table_: np.ndarray | None = None
        self.left_: np.ndarray | None = None
        self.right_: np.ndarray | None = None
        self.bias_table_: np.ndarray | None = None
        if variant == "learned":
            scale = 1.0 / np.sqrt(self.dim)
            self.table_ = rng.normal(0.0, scale, (self.vocab, self.dim))
        elif variant == "factorized":
            self.left_ = rng.normal(
                0.0, 1.0 / np.sqrt(self.dim), (self.vocab, self.rank))
            self.right_ = rng.normal(
                0.0, 1.0 / np.sqrt(self.rank), (self.rank, self.dim))
        elif variant == "relative_bias":
            self.bias_table_ = rng.normal(
                0.0, 0.02, (self.heads, 2 * self.max_distance + 1))

    @property
    def output_dim(self) -> int:
        if self.variant == "hashing":
            return self.buckets
        if self.variant == "binary":
            return self.bits
        if self.variant == "one_hot":
            return self.vocab
        return self.dim

    @property
    def n_parameters(self) -> int:
        if self.variant == "learned":
            return int(self.table_.size)
        if self.variant == "factorized":
            return int(self.left_.size + self.right_.size)
        if self.variant == "relative_bias":
            return int(self.bias_table_.size)
        return 0

    @property
    def effective_table(self) -> np.ndarray:
        """The (vocab, dim) matrix a variant behaves as, where one exists."""
        if self.variant == "learned":
            return self.table_
        if self.variant == "factorized":
            return self.left_ @ self.right_
        raise ValueError(f"{self.variant} has no token table")

    # -- token / position channel ------------------------------------------- #
    def encode(self, ids) -> np.ndarray:
        """Map integer ids to vectors. ids: (...,) -> (..., output_dim).

        sinusoidal treats ids as positions (any non-negative int). rope,
        alibi and relative_bias have no per-id vector: use rotate/bias.
        """
        if self.variant in ("rope", "alibi", "relative_bias"):
            raise ValueError(
                f"{self.variant} encodes no per-id vector; "
                "use rotate(x) or bias(length)")
        checked = _check_ids(ids)
        if self.variant == "sinusoidal":
            flat = checked.ravel()
            table = _sinusoidal_table(int(flat.max()) + 1, self.dim, self.base)
            return table[flat].reshape(checked.shape + (self.dim,))
        limit = self.vocab
        if self.variant in ("learned", "factorized"):
            if int(checked.max()) >= limit:
                raise ValueError("an id is out of vocabulary")
            if self.variant == "learned":
                return self.table_[checked]
            return self.left_[checked] @ self.right_
        if self.variant == "one_hot":
            if int(checked.max()) >= self.vocab:
                raise ValueError("an id is out of vocabulary")
            out = np.zeros(checked.shape + (self.vocab,))
            np.put_along_axis(out, checked[..., None], 1.0, axis=-1)
            return out
        if self.variant == "hashing":
            hashed = _hash64(checked, self.seed)
            bucket = (hashed % np.uint64(self.buckets)).astype(int)
            out = np.zeros(checked.shape + (self.buckets,))
            sign = np.where(hashed >> np.uint64(63), -1.0, 1.0)
            np.put_along_axis(out, bucket[..., None], 1.0, axis=-1)
            return out * sign[..., None]
        # binary: bits of the id, +/-1 scaled to unit norm
        if int(checked.max()) >= (1 << self.bits):
            raise ValueError("an id needs more bits than the binary code holds")
        shifts = np.arange(self.bits)
        bits = (checked[..., None] >> shifts) & 1
        return (2.0 * bits - 1.0) / np.sqrt(self.bits)

    # -- rotary channel ------------------------------------------------------ #
    def rotate(self, x) -> np.ndarray:
        """Apply RoPE along the second-last axis. x: (..., L, dim) -> same.

        Identity (a copy) for every non-rope variant, so callers can apply
        it unconditionally. Angle of position p in plane j is p * theta_j.
        """
        values = np.asarray(x, dtype=float)
        if values.ndim < 2 or values.shape[-1] != self.dim:
            raise ValueError(f"x must end in dim={self.dim} and have a length axis")
        if self.variant != "rope":
            return values.copy()
        length = values.shape[-2]
        angles = (
            np.arange(length)[:, None] * _frequencies(self.dim, self.base)[None, :]
        )
        return _rotate_pairs(values, angles)

    # -- attention-bias channel ---------------------------------------------- #
    def bias(self, length: int) -> np.ndarray:
        """Additive attention bias, shape (heads, L, L); zeros if unused."""
        size = _positive_int(length, "length")
        if self.variant == "alibi":
            slopes = 2.0 ** (-8.0 * np.arange(1, self.heads + 1) / self.heads)
            distance = np.abs(
                np.arange(size)[:, None] - np.arange(size)[None, :])
            return -slopes[:, None, None] * distance[None]
        if self.variant == "relative_bias":
            signed = np.arange(size)[:, None] - np.arange(size)[None, :]
            signed = np.clip(signed, -self.max_distance, self.max_distance)
            return self.bias_table_[:, signed + self.max_distance]
        return np.zeros((self.heads, size, size))

    def slopes(self) -> np.ndarray:
        """ALiBi slopes per head; only meaningful for the alibi variant."""
        if self.variant != "alibi":
            raise ValueError("slopes exist only for the alibi variant")
        return 2.0 ** (-8.0 * np.arange(1, self.heads + 1) / self.heads)


def main() -> None:
    rng = np.random.default_rng(0)

    # 1. one_hot: identity Gram, unit rows, argmax recovers the id.
    vocab = 12
    model = Embedder("one_hot", vocab=vocab, dim=4)
    codes = model.encode(np.arange(vocab))
    assert np.allclose(codes @ codes.T, np.eye(vocab))
    assert np.array_equal(codes.argmax(axis=1), np.arange(vocab))
    print("one_hot: Gram is the identity, argmax recovers every id")

    # 2. hashing: one signed bucket per id; collisions forced by pigeonhole.
    hashed = Embedder("hashing", vocab=64, dim=16, seed=3)
    vecs = hashed.encode(np.arange(64))
    assert np.allclose(np.abs(vecs).sum(axis=1), 1.0)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    packed = Embedder("hashing", vocab=64, dim=16, seed=3)
    assert np.array_equal(vecs, packed.encode(np.arange(64)))
    spread = np.zeros(16, dtype=int)
    buckets_hit = np.abs(vecs).argmax(axis=1)
    for bucket in buckets_hit:
        spread[bucket] += 1
    assert spread.max() >= 4, spread  # 64 ids into 16 buckets
    print(f"hashing: 64 ids in 16 buckets, busiest bucket holds {spread.max()}")

    # 3. sinusoidal: Gram counts cos((p-q) theta), rows have norm sqrt(d/2).
    sine = Embedder("sinusoidal", dim=8, base=10000.0)
    table = sine.encode(np.arange(16))
    theta = _frequencies(8, 10000.0)
    gaps = np.arange(16)[:, None] - np.arange(16)[None, :]
    expected = np.cos(gaps[..., None] * theta).sum(axis=-1)
    assert np.allclose(table @ table.T, expected, atol=1e-12)
    row_norms = np.linalg.norm(table, axis=1)
    assert np.allclose(row_norms, np.sqrt(4.0), atol=1e-12)
    assert np.allclose(table[0], [0.0, 1.0] * 4)
    print(f"sinusoidal: Gram error <1e-12, every row norm {row_norms[0]:.6f}")

    # 4. learned: a gather; same seed reproduces, edits stay in their row.
    learned = Embedder("learned", vocab=10, dim=4, seed=1)
    twin = Embedder("learned", vocab=10, dim=4, seed=1)
    assert np.array_equal(learned.table_, twin.table_)
    ids = np.array([[1, 2, 1], [3, 0, 1]])
    gathered = learned.encode(ids)
    assert np.allclose(gathered, learned.table_[ids])
    before = learned.table_.copy()
    learned.table_[2] += 1.0
    moved = learned.encode(ids) - gathered
    assert np.allclose(moved[0, 1], 1.0)
    others = np.ones_like(moved)
    others[0, 1] = 0.0
    assert np.allclose(moved * others, 0.0)
    learned.table_[...] = before
    print("learned: encode is table[ids]; edits move only their own row")

    # 5. rope: norms kept, scores depend only on the distance.
    rotary = Embedder("rope", dim=8, base=10000.0)
    query = rng.normal(size=8)
    key = rng.normal(size=8)
    length = 16
    rq = rotary.rotate(np.tile(query, (length, 1)))
    rk = rotary.rotate(np.tile(key, (length, 1)))
    assert np.allclose(np.linalg.norm(rq, axis=1), np.linalg.norm(query))
    assert np.allclose(rq[0], query)
    for gap in (1, 3, 7):
        scores = [float(rq[p] @ rk[p + gap]) for p in range(length - gap)]
        assert np.allclose(scores, scores[0], atol=1e-12), gap
    print("rope: score depends only on gap (1, 3, 7), rotation keeps norms")

    # 6. alibi: geometric slopes, linear distance penalty.
    alibi = Embedder("alibi", dim=8, heads=4)
    penalty = alibi.bias(12)
    slopes = alibi.slopes()
    distance = np.abs(np.arange(12)[:, None] - np.arange(12)[None, :])
    assert np.allclose(penalty, -slopes[:, None, None] * distance[None])
    assert np.allclose(slopes[1:] / slopes[:-1], 2.0 ** -2.0)
    assert penalty[0, 0, 0] == 0.0 and penalty[0, 0, 5] < 0.0
    print(f"alibi: slopes {np.round(slopes, 4).tolist()}, row0[:6] "
          f"{np.round(penalty[0, 0, :6], 3).tolist()}")

    # 7. relative_bias: constant on diagonals, clipped beyond max_distance.
    relative = Embedder("relative_bias", dim=8, heads=3, max_distance=4, seed=2)
    rb = relative.bias(10)
    assert rb.shape == (3, 10, 10)
    for gap in range(-4, 5):
        entries = [rb[:, row, row + gap] for row in range(10)
                   if 0 <= row + gap < 10]
        assert np.allclose(entries, entries[0])
    clipped = relative.bias(12)
    assert np.allclose(clipped[:, 0, 11], clipped[:, 0, 10])
    assert np.allclose(clipped[:, 0, 11], clipped[:, 5, 10])
    print(f"relative_bias: {relative.n_parameters} params, clipped at +/-4")

    # 8. factorized: rank-deficient table, fewer parameters than learned.
    wide = Embedder("factorized", vocab=50, dim=16, rank=4, seed=4)
    plain = Embedder("learned", vocab=50, dim=16, seed=4)
    assert np.allclose(wide.encode(np.arange(50)), wide.effective_table)
    singular = np.linalg.svd(wide.effective_table, compute_uv=False)
    assert np.allclose(singular[4:], 0.0, atol=1e-10)
    assert wide.n_parameters == 50 * 4 + 4 * 16 < plain.n_parameters
    print(f"factorized: {wide.n_parameters} params vs {plain.n_parameters}, "
          f"rank <= 4 (5th singular value {singular[4]:.1e})")

    # 9. binary: unit rows, distinct codes, inner product counts bit flips.
    binary = Embedder("binary", vocab=32, dim=8)
    assert binary.bits == 5
    codes_b = binary.encode(np.arange(32))
    assert np.allclose(np.linalg.norm(codes_b, axis=1), 1.0)
    assert len({tuple(row) for row in codes_b}) == 32
    for small in (0, 1, 5, 17, 31):
        for other in (0, 2, 7, 31):
            flips = bin(small ^ other).count("1")
            want = 1.0 - 2.0 * flips / 5.0
            assert abs(float(codes_b[small] @ codes_b[other]) - want) < 1e-12
    print("binary: 32 distinct unit codes, <a,b> = 1 - 2*Hamming/5 exactly")

    # 10. Non-rope rotate and non-bias bias are inert channels.
    plain_rot = Embedder("learned", vocab=8, dim=8, seed=0)
    probe = rng.normal(size=(4, 8))
    assert np.array_equal(plain_rot.rotate(probe), probe)
    assert not np.any(plain_rot.bias(4))
    print("channels: rotate/bias are identity/zeros off-variant")

    refused = 0
    bad_calls = [
        lambda: Embedder("byte_pair"),
        lambda: Embedder("learned", vocab=0),
        lambda: Embedder("learned", dim=0),
        lambda: Embedder("rope", dim=7),
        lambda: Embedder("sinusoidal", dim=7),
        lambda: Embedder("alibi", heads=0),
        lambda: Embedder("learned", seed=-1),
        lambda: Embedder("learned", base=0.0),
        lambda: Embedder("learned", vocab=4).encode(np.array([4])),
        lambda: Embedder("learned", vocab=4).encode(np.array([-1])),
        lambda: Embedder("learned", vocab=4).encode(np.array([1.5])),
        lambda: Embedder("rope", dim=8).encode(np.array([1])),
        lambda: Embedder("alibi", dim=8).encode(np.array([1])),
        lambda: Embedder("learned", dim=8).slopes(),
        lambda: Embedder("learned", dim=8).rotate(np.zeros((3, 7))),
        lambda: Embedder("binary", vocab=8, bits=2).encode(np.array([4])),
        lambda: Embedder("one_hot", vocab=4).encode(np.array([9])),
        lambda: Embedder("hashing", dim=8).effective_table,
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("embeddings demo passed")


if __name__ == "__main__":
    main()
