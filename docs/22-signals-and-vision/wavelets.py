"""Wavelets — Haar and Daubechies DWT, CWT, denoising and wavelet packets.

Chapter:   22-signals-and-vision
Companion: wavelets.md
Tier 2 · 6 variants: dwt, cwt, haar, daubechies, denoising, wavelet_packet

Filters (published coefficients, stated here so the file is self-contained):
Haar low-pass is `[1/sqrt(2), 1/sqrt(2)]`. Daubechies-4 (db2, four taps,
two vanishing moments) low-pass is
`[(1+sqrt(3))/(4*sqrt(2)), (3+sqrt(3))/(4*sqrt(2)),
  (3-sqrt(3))/(4*sqrt(2)), (1-sqrt(3))/(4*sqrt(2))]`
= `[0.48296, 0.83652, 0.22414, -0.12941]`, with the high-pass obtained by
quadrature mirror `g[k] = (-1)^k h[L-1-k]`. Transforms use periodic
extension, which makes each one-level matrix orthogonal and the transpose
its exact inverse.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("dwt", "cwt", "haar", "daubechies", "denoising", "wavelet_packet")
WAVELETS = ("haar", "db2")


def _check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return variant


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _check_signal(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    if arr.size < 4 or arr.size % 2 != 0:
        raise ValueError("x must have even length at least 4")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must be finite")
    return arr


def wavelet_filters(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal low/high-pass pairs `(h, g)` for `haar` or `db2`."""
    if name not in WAVELETS:
        raise ValueError(f"wavelet must be one of {WAVELETS}, got {name!r}")
    if name == "haar":
        low = np.array([1.0, 1.0]) / np.sqrt(2.0)
    else:
        root3 = np.sqrt(3.0)
        denom = 4.0 * np.sqrt(2.0)
        low = np.array(
            [
                (1.0 + root3) / denom,
                (3.0 + root3) / denom,
                (3.0 - root3) / denom,
                (1.0 - root3) / denom,
            ]
        )
    signs = np.array([(-1.0) ** k for k in range(low.size)])
    high = signs * low[::-1]
    return low, high


def _level_matrix(n: int, wavelet: str) -> np.ndarray:
    """Periodic one-level transform matrix `(n, n)`: first `n//2` rows are
    low-pass, the rest high-pass, each row shifted by 2 samples."""
    low, high = wavelet_filters(wavelet)
    half = n // 2
    matrix = np.zeros((n, n))
    for row in range(half):
        for tap, coef in enumerate(low):
            matrix[row, (2 * row + tap) % n] += coef
        for tap, coef in enumerate(high):
            matrix[half + row, (2 * row + tap) % n] += coef
    return matrix


def dwt1(x, wavelet: str = "haar") -> np.ndarray:
    """One-level DWT: `[approx, detail]`, each `n // 2`. Input `(n,)`."""
    arr = _check_signal(x)
    return _level_matrix(arr.size, wavelet) @ arr


def idwt1(coeffs, wavelet: str = "haar") -> np.ndarray:
    """Inverse one-level DWT (the transpose, exact for periodic data)."""
    arr = np.asarray(coeffs, dtype=float)
    if arr.ndim != 1 or arr.size < 4 or arr.size % 2 != 0:
        raise ValueError("coeffs must be 1-D with even length at least 4")
    if not np.all(np.isfinite(arr)):
        raise ValueError("coeffs must be finite")
    return _level_matrix(arr.size, wavelet).T @ arr


def _forward(arr: np.ndarray, wavelet: str, levels: int) -> np.ndarray:
    if levels == 0:
        return arr.copy()
    out = dwt1(arr, wavelet)
    half = arr.size // 2
    out[:half] = _forward(out[:half], wavelet, levels - 1)
    return out


def _inverse(coeffs: np.ndarray, wavelet: str, levels: int) -> np.ndarray:
    if levels == 0:
        return coeffs.copy()
    half = coeffs.size // 2
    restored = _inverse(coeffs[:half], wavelet, levels - 1)
    joined = np.concatenate([restored, coeffs[half:]])
    return idwt1(joined, wavelet)


def dwt(x, wavelet: str = "haar", levels: int = 3) -> np.ndarray:
    """Multilevel DWT, layout `[a_L, d_L, ..., d_1]`. Input `(n,)`, output
    `(n,)`. `n` must be divisible by `2**levels`."""
    arr = _check_signal(x)
    levels = _positive_int(levels, "levels")
    if arr.size % (2**levels) != 0:
        raise ValueError("n must be divisible by 2**levels")
    return _forward(arr, wavelet, levels)


def idwt(coeffs, wavelet: str = "haar", levels: int = 3) -> np.ndarray:
    """Exact inverse of `dwt` for the same `wavelet` and `levels`."""
    arr = np.asarray(coeffs, dtype=float)
    if arr.ndim != 1 or arr.size < 4 or arr.size % 2 != 0:
        raise ValueError("coeffs must be 1-D with even length at least 4")
    levels = _positive_int(levels, "levels")
    if arr.size % (2**levels) != 0:
        raise ValueError("n must be divisible by 2**levels")
    return _inverse(arr, wavelet, levels)


def _soft_threshold(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def denoise(x, wavelet: str = "haar", levels: int = 3) -> np.ndarray:
    """Universal-threshold wavelet denoising. Detail coefficients are
    soft-thresholded at `sigma * sqrt(2 log n)` with `sigma` estimated from
    the finest detail band by the MAD rule. Returns the reconstructed `(n,)`
    signal."""
    arr = _check_signal(x)
    coeffs = dwt(arr, wavelet=wavelet, levels=levels)
    half = arr.size // 2
    finest = coeffs[half:]
    sigma = float(np.median(np.abs(finest))) / 0.6745
    threshold = sigma * float(np.sqrt(2.0 * np.log(arr.size)))
    kept = coeffs.copy()
    kept[half:] = _soft_threshold(coeffs[half:], threshold)
    return idwt(kept, wavelet=wavelet, levels=levels)


def wavelet_packet(x, wavelet: str = "haar", depth: int = 2) -> np.ndarray:
    """Full wavelet-packet decomposition to `depth`: every node is split, so
    the output holds all `2**depth` terminal bands concatenated in reading
    order. Input `(n,)`, output `(n,)`."""
    arr = _check_signal(x)
    depth = _positive_int(depth, "depth")
    if arr.size % (2**depth) != 0:
        raise ValueError("n must be divisible by 2**depth")
    if depth == 1:
        return dwt1(arr, wavelet)
    bands = []

    def split(segment: np.ndarray, remaining: int) -> None:
        if remaining == 0:
            bands.append(segment)
            return
        pieces = dwt1(segment, wavelet)
        half = segment.size // 2
        split(pieces[:half], remaining - 1)
        split(pieces[half:], remaining - 1)

    split(arr, depth)
    return np.concatenate(bands)


def cwt(x, scales) -> np.ndarray:
    """Continuous wavelet transform with a Morlet wavelet (omega0 = 6).

    `x` is `(n,)`; `scales` is a positive sequence. Returns complex
    `(len(scales), n,)` where row `s`, column `t` correlates the signal
    with `psi((u - t) / s) / sqrt(s)` over sample offsets `u - t`."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size < 4 or not np.all(np.isfinite(arr)):
        raise ValueError("x must be a finite 1-D signal of length at least 4")
    scales = np.asarray(scales, dtype=float)
    if scales.ndim != 1 or scales.size == 0:
        raise ValueError("scales must be a non-empty 1-D sequence")
    if np.any(scales <= 0.0) or not np.all(np.isfinite(scales)):
        raise ValueError("scales must be positive and finite")
    omega0 = 6.0
    n = arr.size
    offsets = np.arange(n) - n // 2
    out = np.zeros((scales.size, n), dtype=complex)
    for row, scale in enumerate(scales):
        t = offsets / scale
        psi = np.pi**-0.25 * np.exp(1j * omega0 * t) * np.exp(-0.5 * t**2)
        kernel = np.conj(psi[::-1]) / np.sqrt(scale)
        padded = np.concatenate([arr, arr, arr])
        conv = np.convolve(padded, kernel, mode="same")
        out[row] = conv[n : 2 * n]
    return out


class Wavelets:
    """Wavelet transform selected by `variant`.

    `haar`/`daubechies` give one level; `dwt` gives `levels`; `cwt` gives
    `(len(scales), n,)` complex; `denoising` reconstructs a cleaned `(n,)`
    signal; `wavelet_packet` gives all depth-`depth` bands, length `(n,)`.
    """

    def __init__(
        self,
        variant: str = "dwt",
        *,
        wavelet: str = "haar",
        levels: int = 3,
        depth: int = 2,
        scales=(2.0, 4.0, 8.0, 16.0, 32.0),
    ) -> None:
        self.variant = _check_variant(variant)
        if wavelet not in WAVELETS:
            raise ValueError(f"wavelet must be one of {WAVELETS}, got {wavelet!r}")
        self.wavelet = wavelet
        self.levels = _positive_int(levels, "levels")
        self.depth = _positive_int(depth, "depth")
        scales_arr = np.asarray(scales, dtype=float)
        if scales_arr.ndim != 1 or scales_arr.size == 0 or np.any(scales_arr <= 0):
            raise ValueError("scales must be a positive non-empty sequence")
        self.scales = tuple(float(s) for s in scales_arr)

    def transform(self, x) -> np.ndarray:
        """Apply the selected variant to 1-D signal `x`."""
        arr = _check_signal(x)
        if self.variant == "haar":
            return dwt1(arr, "haar")
        if self.variant == "daubechies":
            return dwt1(arr, "db2")
        if self.variant == "dwt":
            return dwt(arr, wavelet=self.wavelet, levels=self.levels)
        if self.variant == "cwt":
            return cwt(arr, self.scales)
        if self.variant == "denoising":
            return denoise(arr, wavelet=self.wavelet, levels=self.levels)
        return wavelet_packet(arr, wavelet=self.wavelet, depth=self.depth)


def main() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(64)

    for name in ("haar", "db2"):
        err = float(np.max(np.abs(idwt1(dwt1(x, name), name) - x)))
        assert err < 1e-12, (name, err)
    assert np.array_equal(Wavelets(variant="haar").transform(x), dwt1(x, "haar"))
    db = Wavelets(variant="daubechies").transform(x)
    assert np.array_equal(db, dwt1(x, "db2"))
    assert np.array_equal(Wavelets(variant="dwt", levels=3).transform(x),
                          dwt(x, levels=3))
    energy_err = abs(float(np.sum(dwt(x, levels=3) ** 2) - np.sum(x**2)))
    assert energy_err < 1e-10, energy_err
    recon_err = float(np.max(np.abs(idwt(dwt(x, levels=3), levels=3) - x)))
    assert recon_err < 1e-12, recon_err

    const = np.ones(32)
    haar_const = dwt1(const, "haar")
    assert np.allclose(haar_const[16:], 0.0, atol=1e-12)
    assert np.allclose(haar_const[:16], np.sqrt(2.0), atol=1e-12)

    packet = Wavelets(variant="wavelet_packet", depth=3).transform(x)
    assert packet.shape == (64,)
    packet_err = abs(float(np.sum(packet**2) - np.sum(x**2)))
    assert packet_err < 1e-10, packet_err

    # Denoising: piecewise-smooth signal plus known noise.
    t = np.arange(256)
    clean = np.where(t < 128, 0.0, 1.0) + 0.3 * np.sin(2.0 * np.pi * t / 64.0)
    noisy = clean + 0.2 * rng.standard_normal(256)
    cleaned = Wavelets(variant="denoising", levels=4).transform(noisy)
    mse_noisy = float(np.mean((noisy - clean) ** 2))
    mse_clean = float(np.mean((cleaned - clean) ** 2))
    assert mse_clean < mse_noisy, (mse_clean, mse_noisy)

    # CWT: a tone of period 16 peaks near scale omega0 / (2*pi*f).
    scales = np.geomspace(2.0, 64.0, 13)
    sig = np.sin(2.0 * np.pi * np.arange(256) / 16.0)
    scalogram = Wavelets(variant="cwt", scales=scales).transform(sig)
    assert scalogram.shape == (13, 256)
    best = int(np.argmax(np.mean(np.abs(scalogram), axis=1)))
    expected_scale = 6.0 / (2.0 * np.pi / 16.0)
    assert abs(np.log2(scales[best] / expected_scale)) <= 1.0, scales[best]

    impulse = np.zeros(129)
    impulse[64] = 1.0
    imp = cwt(impulse, [4.0, 8.0])
    assert int(np.argmax(np.abs(imp[0]))) == 64

    refused = 0
    bad_calls = [
        lambda: Wavelets(variant="dwt2"),
        lambda: Wavelets(wavelet="coif1"),
        lambda: Wavelets(levels=0),
        lambda: Wavelets(scales=()),
        lambda: Wavelets().transform(np.ones(63)),
        lambda: Wavelets().transform(np.ones((4, 4))),
        lambda: dwt(np.ones(64), levels=7),
        lambda: cwt(np.ones(64), [-1.0]),
        lambda: wavelet_packet(np.ones(64), depth=7),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print("  haar/db2 1-level recon err  < 1e-12 (periodic)")
    print(f"  dwt energy residual         {energy_err:.2e}")
    print(f"  dwt 3-level recon max err   {recon_err:.2e}")
    print(f"  packet energy residual      {packet_err:.2e}")
    print(f"  denoise mse noisy/cleaned   {mse_noisy:.4f} / {mse_clean:.4f}")
    print(f"  cwt best scale              {scales[best]:.1f}")
    print(f"  cwt theory scale            {expected_scale:.1f}")
    print(f"  malformed calls refused     {refused}/{len(bad_calls)}")
    print("wavelets demo passed")


if __name__ == "__main__":
    main()
