# Tensor ops — index bookkeeping with exact adjoints

`tensor_ops.py` · Primitives · Tier 2 · 10 variants

Measured in the demo (seeded, deterministic): `im2col` maps
$(2, 3, 5, 5)$ to $(2, 16, 12)$ and the resulting matrix product matches a
quadruple loop convolution exactly; the `im2col`/`col2im` adjoint identity
holds to $1.8 \times 10^{-15}$ and the gather/scatter adjoint to
$2.2 \times 10^{-16}$; `logsumexp` and `softmax_stable` stay finite and
shift-invariant at $+1000$; 21 of 21 malformed calls are refused.

## Intuition

Most tensor code is not arithmetic, it is index bookkeeping: which entries
meet, in which order, and whether the map can be run backwards. The ten ops
here are the vocabulary for that bookkeeping. Three ideas recur. First,
expanding an image into patch columns turns convolution — a sliding,
overlapping operation — into one dense matrix product that BLAS can eat.
Second, gather and scatter are adjoints: selecting entries one way and adding
them back the other way, so gradients, histograms and pooled embeddings all
come from the same pair of operations run in opposite directions. Third,
reductions like softmax and log-sum-exp overflow in their naive form and are
made safe by factoring out the maximum, which changes nothing mathematically
and everything numerically.

## Variants

| Variant | Computes | Output |
|:--|:--|:--|
| `einsum` | Einstein summation over named axes | subscript-defined shape |
| `im2col` | sliding patches as columns | $(N, L, C \cdot kh \cdot kw)$ |
| `col2im` | scatter columns back to an image | original $(N, C, H, W)$ |
| `gather` | select slices along an axis | broadcast index shape |
| `scatter_add` | add updates at indices | zero array of `shape` |
| `segment_sum` | sum rows sharing a segment id | $(S, \ldots)$ |
| `logsumexp` | $\log \sum \exp(x)$, max-factored | reduced shape |
| `softmax_stable` | softmax with max subtracted | probabilities, rows sum to 1 |
| `one_hot` | integer index to indicator vector | shape $+$ (`depth`,) |
| `pad_unfold` | `im2col` with default "same" padding | $(N, L, C \cdot kh \cdot kw)$ |

## Derivation

Einstein summation names axes instead of positions. The matrix product is
the entry $C_{ik}$ summed over the shared index $j$:

$$
C_{ik} = \sum_j A_{ij} B_{jk}.\qquad (1)$$

Patch extraction is the same idea with a sliding window. For output position
$p$ and flattened patch coordinate $q$, convolution becomes an inner product
between a column of patches and a flattened filter:

$$
Y_{n,o,p} = \sum_q \mathrm{col}_{n,p,q}\, W_{o,q}.\qquad (2)$$

Gather is a linear map $G$ that copies entries; scatter-add is its transpose.
The adjoint identity is what makes the pair usable for gradients — the
backward pass of a gather is a scatter-add, exactly, not approximately:

$$
\langle Gx, y \rangle = \langle x, G^{\mathrm{T}} y \rangle.\qquad (3)$$

Segment sum is a scatter-add against the row axis: segment $s$ collects every
row whose id equals $s$,

$$
S_{s,:} = \sum_{i:\ \mathrm{seg}_{i} = s} v_i.\qquad (4)$$

The stable reductions factor out the slice maximum $m = \max_j x_j$. Since
$m$ is constant within the slice it cancels in the softmax ratio, and for
log-sum-exp it comes back out as an additive term:

$$
\mathrm{softmax}_i(x) =
\frac{\exp(x_i - m)}{\sum_j \exp(x_j - m)},\qquad (5)$$

$$
\mathrm{logsumexp}(x) = m + \log \sum_j \exp(x_j - m).\qquad (6)$$

Equation (5) is invariant to adding any constant to the slice, which is why
the demo can add $+500$ and get bit-for-bit the same probabilities.

## Code walkthrough

Patch extraction uses a strided view rather than a copy loop: one view
creation, one transpose to channel-major patch order, one reshape:

```python
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kh, kw), axis=(2, 3)
    )
    windows = windows[:, :, ::step, ::step, :, :]
    n, c, ho, wo = windows.shape[:4]
    cols = windows.transpose(0, 2, 3, 1, 4, 5)
    return cols.reshape(n, ho * wo, c * kh * kw)
```

The `(c, kh, kw)` flattening order is a contract: it is what lets a weight
flattened as `W.reshape(Cout, -1)` multiply the columns directly in (2).
Segment sum needs no loop of its own — it broadcasts the ids over the row
payload and reuses `scatter_add`:

```python
    tail = (1,) * (vals.ndim - 1)
    idx_full = np.broadcast_to(ids.reshape((-1,) + tail), vals.shape)
    return scatter_add((count,) + vals.shape[1:], idx_full, vals, axis=0)
```

The stable log-sum-exp factors the maximum out before exponentiating, with a
guard so an all-`-inf` slice returns `-inf` instead of `nan`:

```python
    arr = np.asarray(x, dtype=float)
    peak = np.max(arr, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(peak), peak, 0.0)
    summed = np.sum(np.exp(arr - safe), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = safe + np.log(summed)
```

## Complexity

| Operation | Time | Extra memory |
|:--|:--|:--|
| `einsum` | cost of the induced contraction | operand-sized, path-dependent |
| `im2col` | $O(N L C\, kh\, kw)$ to materialise | $kh \cdot kw$ times the input |
| `col2im` | $O(N C H W\, kh\, kw)$ worst case | output-sized |
| `gather` | $O(\mathrm{output})$ | output-sized |
| `scatter_add` | $O(\mathrm{size} + \mathrm{updates})$ | output-sized |
| `segment_sum` | $O(n \cdot d)$ | $(S, d)$ output |
| `logsumexp`, `softmax_stable` | $O(n)$ | $O(n)$ |
| `one_hot` | $O(n \cdot \mathrm{depth})$ | output-sized |

## Failure modes

1. **Im2col memory blow-up.** The column matrix is $kh \cdot kw$ times larger
   than the input, and `sliding_window_view` savings end at the `reshape`
   copy. At image scale a direct or FFT convolution wins; this atom is for
   demo and small-tensor shapes, where the BLAS product dominates.
2. **Stride drops a border.** $H_{out}$ uses floor division, so a stride that
   does not divide the padded size silently crops the trailing edge. The
   shape contract is the defence, but callers trained on frameworks with
   explicit output padding will be surprised.
3. **`col2im` is not an inverse under overlap.** With stride smaller than the
   kernel the round trip multiplies $x$ by the per-pixel coverage count
   (the demo asserts exactly that). Exact inversion needs stride equal to
   kernel size.
4. **Gather contract differs from fancy indexing.** `gather` follows
   `take_along_axis`: indices pair elementwise with the other axes, so
   `gather(x, idx, axis=0)` is not `x[idx]`. The demo pins the contract with
   an explicit per-column index grid.
5. **All-`-inf` slices.** `softmax_stable` returns `nan` there (0/0) rather
   than inventing a uniform distribution; `logsumexp` returns `-inf`. Callers
   masking attention rows must handle the masked-all case themselves.
6. **Everything is cast to float.** Integer inputs become `float64`, so
   indices-as-values are fine but exact large-integer arithmetic is not this
   atom's job.

## Applications

Convolution stems and patch embeddings in vision models. Embedding-bag
pooling and grouped means via `segment_sum`. Histogram and count features via
the gather/scatter pair run in the scatter direction. Log-likelihoods, CTC
and attention normalisation via `logsumexp` and `softmax_stable`. One-hot
targets for from-scratch cross-entropy implementations, where
`one_hot @ table` doubles as a gather.

## References

- Chellapilla, Puri and Rubinfield (2006), *Best Practices for Convolutional
  Neural Networks Applied to Visual Document Analysis*. The
  matrix-multiply formulation of convolution behind `im2col`.
- van der Walt, Colbert and Varoquaux (2011), *The NumPy Array: A Structure
  for Efficient Numerical Computation*. `einsum`, `take_along_axis` and the
  strided-view machinery used throughout.
- Goodfellow, Bengio and Courville (2016), *Deep Learning*. Convolution,
  softmax and log-sum-exp in textbook form.
- Bishop (2006), *Pattern Recognition and Machine Learning*. One-hot
  encodings and the exponential-family view of softmax.
