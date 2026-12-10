# Embeddings — ids to vectors, positions to rotations and biases

`embeddings.py` · Primitives · Tier 2 · 9 variants

Measured in the demo (seeded, deterministic): sinusoidal rows all have norm
exactly $2.0$ at dim 8 and the Gram matrix matches
$\sum_j \cos((p-q)\theta_j)$ to below $10^{-12}$; rope attention scores
depend only on the gap for gaps 1, 3 and 7; hashing puts 64 ids into 16
buckets with the busiest bucket holding 8; the factorized table uses 264
parameters against 800 for a full table and its 5th singular value is
$5.6 \times 10^{-16}$; binary codes give $\langle a, b \rangle =
1 - 2\,d_H(a,b)/5$ exactly on all 32 vocab entries; 18 of 18 malformed
calls are refused.

## Intuition

An embedding is a contract about what similarity means. A learned table says
similarity is whatever training makes it: two ids are close when the loss
wanted them close. One-hot says similarity is identity — every pair is
equally unlike every other. Hashing and binary codes say similarity must be
cheap to store, and pay for it with collisions or with a rigid Hamming
geometry. Positional schemes answer a different question: they make the
*position* of a token visible to attention, either by adding a vector
(sinusoidal), by rotating the projected queries and keys (rope), or by
biasing the attention scores directly (alibi, relative bias). The class
exposes three channels — `encode`, `rotate`, `bias` — so a caller can apply
all three unconditionally and each variant only implements the channels
where it is non-trivial.

## Variants

| Variant | Channel | Geometry / notes |
|:--|:--|:--|
| `one_hot` | encode | identity Gram; width is the vocab |
| `hashing` | encode | one signed bucket per id; collisions expected |
| `sinusoidal` | encode (positions) | fixed sin/cos pairs, no parameters |
| `learned` | encode | gather from a $(V, d)$ table |
| `rope` | rotate | per-plane rotation by $p\,\theta_j$ |
| `alibi` | bias | $-m_h \lvert p-q\rvert$ per head |
| `relative_bias` | bias | learned table over clipped signed distance |
| `factorized` | encode | $E = AB$ with rank at most `rank` |
| `binary` | encode | $\pm 1$ id bits, unit norm |

## Derivation

Sinusoidal positions pair sine and cosine at geometrically spaced
frequencies $\theta_j = \mathrm{base}^{-2j/d}$:

$$
\mathrm{PE}(p, 2j) = \sin(p\,\theta_j),\quad
\mathrm{PE}(p, 2j + 1) = \cos(p\,\theta_j),\qquad (1)$$

so the inner product between two position rows collapses each pair to a
cosine of the offset — position information enters attention scores through
relative distance even before any learning:

$$
\langle \mathrm{PE}(p), \mathrm{PE}(q) \rangle =
\sum_j \cos\left((p - q)\,\theta_j\right).\qquad (2)$$

RoPE rotates each coordinate pair of queries and keys by an angle
proportional to position. Rotations in a plane compose by adding angles,
and the inverse rotation is the transpose, so a query at $p$ scoring a key
at $q$ sees only the gap $q - p$:

$$
\langle R_p a,\ R_q b \rangle = \langle a,\ R_{q-p}\, b \rangle.\qquad (3)$$

ALiBi keeps the geometry in the bias instead: head $h$ of $H$ gets a
geometric slope $m_h = 2^{-8h/H}$ multiplying the distance,

$$
B_{h,p,q} = -m_h \, \lvert p - q \rvert.\qquad (4)$$

The factorized variant stores a vocab-by-dim table as a product through a
narrow bottleneck of width $r$:

$$
E = A B,\quad \mathrm{rank}(E) \le r.\qquad (5)$$

Binary codes are the bit patterns of the id, mapped to $\pm 1$ and scaled to
unit norm. Agreeing bits contribute $+1/B$ and disagreeing bits $-1/B$, so
the inner product counts Hamming distance $d_H$ exactly:

$$
\langle a, b \rangle = 1 - \frac{2\, d_H(a, b)}{B}.\qquad (6)$$

## Code walkthrough

The sinusoidal table fills even columns with sine and odd columns with
cosine at the shared angles:

```python
    angles = np.arange(length)[:, None] * _frequencies(dim, base)[None, :]
    table = np.zeros((length, dim))
    table[:, 0::2] = np.sin(angles)
    table[:, 1::2] = np.cos(angles)
    return table
```

RoPE is a paired rotation: read both coordinates of each pair, then write
the rotated pair, which preserves every row norm by construction:

```python
    out = np.empty_like(pairs)
    out[..., 0] = pairs[..., 0] * cosine - pairs[..., 1] * sine
    out[..., 1] = pairs[..., 0] * sine + pairs[..., 1] * cosine
    return out.reshape(shape)
```

ALiBi builds the distance matrix once and scales it per head; the negative
sign means distant keys are penalised before softmax ever sees them:

```python
        if self.variant == "alibi":
            slopes = 2.0 ** (-8.0 * np.arange(1, self.heads + 1) / self.heads)
            distance = np.abs(
                np.arange(size)[:, None] - np.arange(size)[None, :])
            return -slopes[:, None, None] * distance[None]
```

Binary encoding is three lines: bits of the id, remapped to $\pm 1$,
normalised to unit length:

```python
        shifts = np.arange(self.bits)
        bits = (checked[..., None] >> shifts) & 1
        return (2.0 * bits - 1.0) / np.sqrt(self.bits)
```

## Complexity

| Variant | Parameters | Encode cost |
|:--|:--|:--|
| `one_hot` | 0 | $O(V)$ output per id, dense |
| `hashing` | 0 | $O(1)$ per id plus output width |
| `sinusoidal` | 0 | table built to max position, then gather |
| `learned` | $V \cdot d$ | $O(d)$ gather per id |
| `rope` | 0 | $O(L \cdot d)$ rotation |
| `alibi` | 0 | $O(H L^2)$ bias materialisation |
| `relative_bias` | $H(2D+1)$ | $O(H L^2)$ bias lookup |
| `factorized` | $r(V + d)$ | $O(r \cdot d)$ per id |
| `binary` | 0 | $O(B)$ per id |

## Failure modes

1. **No out-of-vocabulary handling.** `learned` and `factorized` refuse ids
   at or beyond `vocab` rather than mapping them to an unknown token. Byte
   level or subword front-ends must own that policy.
2. **Hash collisions are structural.** 64 ids into 16 buckets forces a
   busiest bucket of at least 4 (the demo measures 8). The signed bucket
   keeps collisions unbiased in expectation but any single collision merges
   two tokens' gradients whenever they share a bucket and sign.
3. **Sinusoidal precision at large positions.** Angles $p\,\theta_j$ are
   computed in float64 here; at very large $p$ the sine and cosine lose
   relative precision, and the Gram identity in (2) degrades first.
4. **RoPE only guarantees the relative property.** Equation (3) holds at any
   gap, but behaviour at gaps beyond those seen in training is an
   extrapolation question the demo does not test — the usual length
   generalisation caveat applies.
5. **ALiBi's slope is a hard prior.** The geometric slopes are fixed, not
   learned; a head that needs long-range attention must fight its bias.
6. **Clipped relative bias plateaus.** Distances beyond `max_distance` all
   share one table entry (the demo asserts the plateau), so order
   information past the clip is discarded by design. This atom's
   `relative_bias` is a clipped learned table in the T5 style, not Shaw
   et al.'s per-edge representations.
7. **Binary capacity is exact but rigid.** Default bits are
   $\lceil \log_2 V \rceil$, so ids needing more bits are refused; and the
   Hamming geometry of (6) is fixed by the id numbering, not learned.

## Applications

Token and patch embeddings in transformers (`learned`, `factorized` when the
vocab is huge). Long-context position handling via `rope` or `alibi`.
Feature hashing for unbounded vocabularies in streaming settings. Binary
codes for fast Hamming-distance retrieval and deduplication. One-hot as the
whitened baseline every learned table is implicitly compared against.

## References

- Vaswani et al. (2017), *Attention Is All You Need*. Sinusoidal positions
  and learned embeddings.
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position
  Embedding*. RoPE and equation (3).
- Press, Smith and Lewis (2022), *Train Short, Test Long: Attention with
  Linear Biases Enables Input Length Generalization*. ALiBi, equation (4).
- Shaw, Uszkoreit and Vaswani (2018), *Self-Attention with Relative Position
  Representations*. Relative-position biases.
- Lan et al. (2020), *ALBERT: A Lite BERT for Self-supervised Learning of
  Language Representations*. Factorised embedding parameters, equation (5).
- Weinberger et al. (2009), *Feature Hashing for Large Scale Multitask
  Learning*. Signed hashing trick.
- Charikar (2002), *Similarity Estimation Techniques from Rounding
  Algorithms*. Binary codes and Hamming geometry behind (6).
