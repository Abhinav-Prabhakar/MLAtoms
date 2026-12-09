"""Tensor ops — einsum, im2col/col2im, gather/scatter, segments, reductions.

Chapter:   00-primitives
Companion: tensor_ops.md
Tier 2 · 10 variants: einsum, im2col, col2im, gather, scatter_add, segment_sum,
logsumexp, softmax_stable, one_hot, pad_unfold

Every op states its shape contract in its docstring. `tensor_op(variant, ...)`
dispatches to the ten operations; each is also importable under its variant
name. Layout convention: im2col produces `(N, L, C*kh*kw)` patches in
`(c, kh, kw)` order (channel-major) so a convolution weight flattened as
`W.reshape(Cout, -1)` multiplies the columns directly.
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
    "einsum", "im2col", "col2im", "gather", "scatter_add", "segment_sum",
    "logsumexp", "softmax_stable", "one_hot", "pad_unfold",
)


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _pair(value, name: str) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        size = _positive_int(value, name)
        return size, size
    try:
        first, second = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an int or a pair of ints") from error
    return _positive_int(first, name), _positive_int(second, name)


def _pad_pair(value, name: str = "pad") -> tuple[int, int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        size = _nonnegative_int(value, name)
        return size, size
    try:
        first, second = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an int or a pair of ints") from error
    return (
        _nonnegative_int(first, name),
        _nonnegative_int(second, name),
    )


def _axis_index(axis, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise ValueError("axis must be an integer")
    index = int(axis)
    if index < 0:
        index += ndim
    if index < 0 or index >= ndim:
        raise ValueError(f"axis {axis} out of range for {ndim} dimensions")
    return index


def _check_integer_array(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be integers")
    return array


# --------------------------------------------------------------------------- #
# Einstein summation
# --------------------------------------------------------------------------- #
def einsum(subscripts: str, *operands) -> np.ndarray:
    """Einstein summation over explicitly named axes. Shape follows the
    subscripts: summed labels vanish, output labels keep their operand order.

    Wraps `np.einsum` (which owns the optimiser and the C loops) and turns its
    errors into one `ValueError` house message.
    """
    if not isinstance(subscripts, str) or not subscripts.strip():
        raise ValueError("subscripts must be a non-empty string")
    if not operands:
        raise ValueError("einsum needs at least one operand")
    arrays = [np.asarray(operand, dtype=float) for operand in operands]
    try:
        return np.einsum(subscripts, *arrays)
    except (ValueError, TypeError) as error:
        raise ValueError(f"invalid einsum {subscripts!r}: {error}") from error


# --------------------------------------------------------------------------- #
# Unfolding: images to columns and back
# --------------------------------------------------------------------------- #
def im2col(x, kernel, stride=1, pad=0) -> np.ndarray:
    """Extract sliding patches. x: (N, C, H, W) -> (N, L, C*kh*kw).

    L = Hout*Wout in row-major order; each patch is flattened `(c, kh, kw)`.
    Hout = floor((H + 2*ph - kh) / stride) + 1 (likewise Wout), so a stride
    that does not divide the padded size simply drops a trailing border.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 4:
        raise ValueError(f"x must be (N, C, H, W), got shape {x.shape}")
    kh, kw = _pair(kernel, "kernel")
    step = _positive_int(stride, "stride")
    ph, pw = _pad_pair(pad)
    if kh > x.shape[2] + 2 * ph or kw > x.shape[3] + 2 * pw:
        raise ValueError("kernel is larger than the padded input")
    padded = x
    if ph or pw:
        padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kh, kw), axis=(2, 3)
    )
    windows = windows[:, :, ::step, ::step, :, :]
    n, c, ho, wo = windows.shape[:4]
    cols = windows.transpose(0, 2, 3, 1, 4, 5)
    return cols.reshape(n, ho * wo, c * kh * kw)


def col2im(cols, shape, kernel, stride=1, pad=0) -> np.ndarray:
    """Scatter columns back into an image. cols: (N, L, C*kh*kw) -> shape.

    Exact inverse of `im2col` when patches do not overlap (stride == kernel);
    with overlap it sums the contributions, so the round trip multiplies x by
    the per-pixel coverage count.
    """
    cols = np.asarray(cols, dtype=float)
    if len(shape) != 4:
        raise ValueError("shape must be (N, C, H, W)")
    dims = tuple(_nonnegative_int(size, "shape") for size in shape)
    if any(size < 1 for size in dims):
        raise ValueError("every entry of shape must be positive")
    n, c, height, width = dims
    kh, kw = _pair(kernel, "kernel")
    step = _positive_int(stride, "stride")
    ph, pw = _pad_pair(pad)
    if kh > height + 2 * ph or kw > width + 2 * pw:
        raise ValueError("kernel is larger than the padded output")
    if cols.ndim != 3 or cols.shape[0] != n or cols.shape[2] != c * kh * kw:
        raise ValueError(
            "cols must be (N, L, C*kh*kw) matching shape and kernel")
    ho = (height + 2 * ph - kh) // step + 1
    wo = (width + 2 * pw - kw) // step + 1
    if cols.shape[1] != ho * wo:
        raise ValueError("cols length L does not match the output grid")
    patches = cols.reshape(n, ho, wo, c, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    padded = np.zeros((n, c, height + 2 * ph, width + 2 * pw))
    for di in range(kh):
        for dj in range(kw):
            block = padded[:, :, di:di + step * ho:step, dj:dj + step * wo:step]
            block += patches[:, :, :, :, di, dj]
    return padded[:, :, ph:ph + height, pw:pw + width]


def pad_unfold(x, kernel, stride=1, pad=None) -> np.ndarray:
    """Unfold with explicit padding. Default pad is 'same' (kh//2, kw//2).

    Same output contract as `im2col`; the difference is the default: an odd
    kernel at stride 1 with the default pad preserves H and W, which is the
    convolution-stem behaviour most code assumes.
    """
    kh, kw = _pair(kernel, "kernel")
    if pad is None:
        pad = (kh // 2, kw // 2)
    return im2col(x, kernel, stride=stride, pad=pad)


# --------------------------------------------------------------------------- #
# Gather and scatter
# --------------------------------------------------------------------------- #
def gather(x, indices, axis=0) -> np.ndarray:
    """Select slices along `axis`. x: any shape; indices: integer array whose
    shape matches x on every axis except `axis` (the `take_along_axis`
    contract). Output shape is indices.shape with x's other dims filled in.
    """
    x = np.asarray(x, dtype=float)
    idx = _check_integer_array(indices, "indices")
    index = _axis_index(axis, x.ndim)
    try:
        return np.take_along_axis(x, idx, axis=index)
    except (ValueError, IndexError) as error:
        raise ValueError(
            "indices must broadcast with x off the gather axis and be in "
            f"range: {error}") from error


def scatter_add(shape, indices, updates, axis=0) -> np.ndarray:
    """Add `updates` into a zero array of `shape` at `indices` along `axis`.

    indices and updates have the same shape; entry i contributes
    updates[i] to out[..., indices[i], ...] along `axis`. Duplicate indices
    accumulate (that accumulation is the point of the op).
    """
    if not isinstance(shape, tuple) or not shape:
        raise ValueError("shape must be a non-empty tuple")
    dims = tuple(_positive_int(size, "shape") for size in shape)
    idx = _check_integer_array(indices, "indices")
    upd = np.asarray(updates, dtype=float)
    if idx.shape != upd.shape:
        raise ValueError("indices and updates must have the same shape")
    index = _axis_index(axis, len(dims))
    if upd.size:
        low, high = int(idx.min()), int(idx.max())
        if low < 0 or high >= dims[index]:
            raise ValueError(
                f"indices must lie in [0, {dims[index]}), got [{low}, {high}]")
    work = np.zeros(dims)
    moved = np.moveaxis(work, index, 0)
    idx_m = np.moveaxis(idx, index, 0)
    upd_m = np.moveaxis(upd, index, 0)
    flat = moved.reshape(moved.shape[0], -1)
    rows = idx_m.reshape(idx_m.shape[0], -1)
    vals = upd_m.reshape(upd_m.shape[0], -1)
    cols = np.arange(flat.shape[1])[None, :]
    np.add.at(flat, (rows, cols), vals)
    return np.moveaxis(flat.reshape(moved.shape), 0, index)


def segment_sum(values, segment_ids, n_segments=None) -> np.ndarray:
    """Sum rows of `values` (n, ...) sharing a segment id -> (S, ...).

    The grouped-sum primitive behind embedding-pooling, histogram means and
    GRU sequence packing reductions. S defaults to max(segment_ids) + 1;
    segments with no rows return zeros.
    """
    vals = np.asarray(values, dtype=float)
    if vals.ndim == 0:
        raise ValueError("values must have a leading row axis")
    ids = _check_integer_array(segment_ids, "segment_ids")
    if ids.ndim != 1 or ids.size != vals.shape[0]:
        raise ValueError("segment_ids must be 1-D with one entry per row")
    if ids.size and int(ids.min()) < 0:
        raise ValueError("segment_ids must be non-negative")
    if n_segments is None:
        count = int(ids.max()) + 1 if ids.size else 0
    else:
        count = _nonnegative_int(n_segments, "n_segments")
        if ids.size and int(ids.max()) >= count:
            raise ValueError("n_segments must exceed every segment id")
    if count == 0 and vals.size:
        raise ValueError("n_segments must be positive for non-empty values")
    tail = (1,) * (vals.ndim - 1)
    idx_full = np.broadcast_to(ids.reshape((-1,) + tail), vals.shape)
    return scatter_add((count,) + vals.shape[1:], idx_full, vals, axis=0)


# --------------------------------------------------------------------------- #
# Stable reductions
# --------------------------------------------------------------------------- #
def logsumexp(x, axis=None, keepdims=False) -> np.ndarray:
    """log(sum(exp(x))) computed by factoring out the max. Same shape as the
    reduction of x over `axis`. All -inf slices return -inf, +inf returns inf.
    """
    arr = np.asarray(x, dtype=float)
    peak = np.max(arr, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(peak), peak, 0.0)
    summed = np.sum(np.exp(arr - safe), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = safe + np.log(summed)
    if axis is None:
        out = out.reshape(()) if not keepdims else out
        return out
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def softmax_stable(x, axis=-1) -> np.ndarray:
    """Softmax with the max subtracted first: exp(x - max) / sum(exp(x - max)).

    Invariant to adding a constant along `axis`, and finite for inputs like
    1000 where the naive form overflows. A slice that is entirely -inf
    returns nan (0/0) rather than a fabricated uniform distribution.
    """
    arr = np.asarray(x, dtype=float)
    index = _axis_index(axis, arr.ndim) if arr.ndim else 0
    peak = np.max(arr, axis=index, keepdims=True)
    weights = np.exp(arr - peak)
    return weights / np.sum(weights, axis=index, keepdims=True)


def one_hot(indices, depth) -> np.ndarray:
    """One-hot encode integer indices. indices: any shape -> (+shape, depth).

    Entry i, g is 1 when indices[i] == g, else 0. Multiplying by a table
    undoes the encoding: `one_hot(idx, V) @ table == table[idx]`.
    """
    depth = _positive_int(depth, "depth")
    idx = _check_integer_array(indices, "indices")
    if idx.size:
        low, high = int(idx.min()), int(idx.max())
        if low < 0 or high >= depth:
            raise ValueError(
                f"indices must lie in [0, {depth}), got [{low}, {high}]")
    out = np.zeros(idx.shape + (depth,))
    if idx.size:
        np.put_along_axis(out, idx[..., None], 1.0, axis=-1)
    return out


_DISPATCH = {
    "einsum": einsum,
    "im2col": im2col,
    "col2im": col2im,
    "gather": gather,
    "scatter_add": scatter_add,
    "segment_sum": segment_sum,
    "logsumexp": logsumexp,
    "softmax_stable": softmax_stable,
    "one_hot": one_hot,
    "pad_unfold": pad_unfold,
}


def tensor_op(variant: str, *args, **kwargs) -> np.ndarray:
    """Dispatch to an operation by variant name; same args as the function."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return _DISPATCH[variant](*args, **kwargs)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)

    # 1. einsum agrees with loops and with the dedicated BLAS calls.
    a = rng.normal(size=(4, 3))
    b = rng.normal(size=(3, 5))
    assert np.allclose(einsum("ij,jk->ik", a, b), a @ b)
    assert np.allclose(einsum("ij,ji->", a, a.T), float(np.sum(a * a)))
    batched = rng.normal(size=(2, 3, 4))
    other = rng.normal(size=(2, 4, 5))
    looped = np.stack([batched[i] @ other[i] for i in range(2)])
    assert np.allclose(einsum("bij,bjk->bik", batched, other), looped)
    print("einsum: matmul, Frobenius inner product and batched matmul match")

    # 2. im2col turns a convolution into one matrix product.
    x = rng.normal(size=(2, 3, 5, 5))
    weight = rng.normal(size=(4, 3, 2, 2))
    cols = im2col(x, 2)
    assert cols.shape == (2, 16, 12), cols.shape
    got = cols @ weight.reshape(4, -1).T
    want = np.empty((2, 4, 4, 4))
    for ni in range(2):
        for co in range(4):
            for i in range(4):
                for j in range(4):
                    patch = x[ni, :, i:i + 2, j:j + 2]
                    want[ni, co, i, j] = np.sum(patch * weight[co])
    got_img = got.reshape(2, 4, 4, 4).transpose(0, 3, 1, 2)
    assert np.allclose(got_img, want)
    print(f"im2col: {x.shape} -> {cols.shape}, conv matches the loop form")

    # 3. col2im inverts im2col exactly without overlap, and is its adjoint.
    big = rng.normal(size=(2, 3, 6, 6))
    blocks = im2col(big, 3, stride=3)
    assert np.allclose(col2im(blocks, big.shape, 3, stride=3), big)
    over = im2col(big, 3, stride=1)
    coverage = col2im(np.ones_like(over), big.shape, 3, stride=1)
    assert np.allclose(col2im(over, big.shape, 3, stride=1), big * coverage)
    grad = rng.normal(size=over.shape)
    left = float(np.sum(over * grad))
    right = float(np.sum(big * col2im(grad, big.shape, 3, stride=1)))
    assert abs(left - right) < 1e-10, (left, right)
    print(f"im2col/col2im: exact round trip, adjoint error {abs(left - right):.1e}")

    # 4. pad_unfold keeps the spatial size under 'same' padding.
    same = pad_unfold(x, 3, stride=1)
    assert same.shape == (2, 25, 27), same.shape
    manual = im2col(np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))), 3)
    assert np.array_equal(same, manual)
    print("pad_unfold: 'same' padding preserves 5x5, matches manual padding")

    # 5. gather and scatter_add are adjoints: <Gx, y> == <x, G^T y>.
    base = rng.normal(size=(5, 3))
    idx = rng.integers(0, 5, size=(4, 3))
    picked = gather(base, idx, axis=0)
    expected = base[idx, np.arange(3)[None, :]]
    assert np.array_equal(picked, expected)
    y = rng.normal(size=(4, 3))
    scattered = scatter_add((5, 3), idx, y, axis=0)
    pair_left = float(np.sum(picked * y))
    pair_right = float(np.sum(base * scattered))
    assert abs(pair_left - pair_right) < 1e-12, (pair_left, pair_right)
    gap = abs(pair_left - pair_right)
    print(f"gather/scatter_add: adjoint identity holds to {gap:.1e}")

    # 6. segment_sum equals looping, and equals the incidence product.
    vals = rng.normal(size=(6, 2))
    segs = np.array([0, 2, 0, 1, 2, 2])
    grouped = segment_sum(vals, segs, n_segments=4)
    looped_seg = np.zeros((4, 2))
    for row, seg in enumerate(segs):
        looped_seg[seg] += vals[row]
    assert np.allclose(grouped, looped_seg)
    incidence = one_hot(segs, 4)
    assert np.allclose(grouped, incidence.T @ vals)
    assert np.allclose(grouped.sum(axis=0), vals.sum(axis=0))
    print("segment_sum: loop, incidence product and total all agree")

    # 7. logsumexp and softmax_stable: naive agreement, shift invariance.
    z = rng.normal(scale=2.0, size=(3, 4))
    naive = np.log(np.exp(z).sum(axis=1))
    assert np.allclose(logsumexp(z, axis=1), naive)
    assert np.allclose(logsumexp(z + 500.0, axis=1), naive + 500.0)
    huge = logsumexp(np.array([1000.0, 1000.0]))
    assert np.isfinite(huge) and abs(huge - (1000.0 + np.log(2.0))) < 1e-9
    probs = softmax_stable(z, axis=1)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs, softmax_stable(z + 500.0, axis=1))
    rebuilt = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    assert np.allclose(probs, rebuilt)
    assert np.allclose(softmax_stable(np.array([1000.0, 999.0])),
                       [1.0 / (1.0 + np.exp(-1.0)), 1.0 / (1.0 + np.exp(1.0))])
    print("logsumexp/softmax: shift invariant, finite at +1000 (log 2 offset)")

    # 8. one_hot is a gather in disguise: one_hot @ table == table[idx].
    table = rng.normal(size=(7, 3))
    ids = np.array([0, 3, 3, 6])
    codes = one_hot(ids, 7)
    assert np.allclose(codes.sum(axis=1), 1.0)
    assert np.array_equal(codes.argmax(axis=1), ids)
    assert np.allclose(codes @ table, table[ids])
    print("one_hot: rows sum to 1, argmax recovers ids, table product gathers")

    # 9. The dispatcher routes every variant.
    assert np.allclose(tensor_op("einsum", "ij,jk->ik", a, b), a @ b)
    assert tensor_op("im2col", x, 2).shape == cols.shape
    assert np.allclose(tensor_op("logsumexp", z, axis=1), naive)
    print("tensor_op dispatcher: einsum, im2col and logsumexp routed")

    refused = 0
    bad_calls = [
        lambda: tensor_op("conv2d", x, 2),
        lambda: einsum("ij->ik", a),
        lambda: einsum("", a),
        lambda: im2col(np.zeros((3, 3)), 2),
        lambda: im2col(x, 0),
        lambda: im2col(x, 2, stride=0),
        lambda: im2col(x, 2, pad=-1),
        lambda: im2col(x, 9),
        lambda: col2im(np.zeros((2, 5, 12)), x.shape, 2),
        lambda: gather(base, np.array([[0.5, 1.0, 2.0]]), axis=0),
        lambda: gather(base, np.array([[9, 0, 0]]), axis=0),
        lambda: gather(base, idx, axis=5),
        lambda: scatter_add((5, 3), idx, np.zeros((4, 2)), axis=0),
        lambda: scatter_add((5, 3), np.array([[9, 0, 0]]),
                            np.zeros((1, 3)), axis=0),
        lambda: segment_sum(vals, np.array([0, 1])),
        lambda: segment_sum(vals, np.array([0, -1, 0, 1, 2, 2])),
        lambda: segment_sum(vals, segs, n_segments=2),
        lambda: one_hot(np.array([7]), 7),
        lambda: one_hot(np.array([-1]), 7),
        lambda: one_hot(ids, 0),
        lambda: pad_unfold(x, 0),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("tensor_ops demo passed")


if __name__ == "__main__":
    main()
