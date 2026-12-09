"""Fourier features — DFT, FFT, periodogram, centroid, filter bank and STFT.

Chapter:   22-signals-and-vision
Companion: fft_features.md
Tier 2 · 6 variants: dft, fft, periodogram, spectral_centroid, filter_bank, stft
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("dft", "fft", "periodogram", "spectral_centroid", "filter_bank", "stft")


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


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _check_signal(x, name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError(f"{name} must hold at least 2 samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def dft(x) -> np.ndarray:
    """Direct DFT matrix product. Input `(n,)`, output `(n,)` complex."""
    arr = _check_signal(x)
    n = arr.size
    idx = np.arange(n)
    matrix = np.exp(-2j * np.pi * np.outer(idx, idx) / n)
    return matrix @ arr.astype(complex)


def _fft_recursive(arr: np.ndarray) -> np.ndarray:
    n = arr.size
    if n == 1:
        return arr.copy()
    even = _fft_recursive(arr[0::2])
    odd = _fft_recursive(arr[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])


def fft(x) -> np.ndarray:
    """Cooley-Tukey FFT, implemented here (no `np.fft`).

    Input `(n,)`, output `(n,)` complex. Powers of two use the recursive
    radix-2 split; other lengths fall back to the direct DFT sum defined
    above, so the length never changes silently by zero-padding.
    """
    arr = _check_signal(x).astype(complex)
    n = arr.size
    if n & (n - 1) == 0:
        return _fft_recursive(arr)
    return dft(arr.real) if np.all(arr.imag == 0) else dft(arr)


def _rfft_bins(n: int, fs: float) -> np.ndarray:
    return np.arange(n // 2 + 1) * (fs / n)


def periodogram(x, fs: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """One-sided periodogram. `x` is `(n,)`; returns freqs and power, each
    `(n // 2 + 1,)`, with freqs in units of 1/sample times `fs`."""
    arr = _check_signal(x)
    fs = _positive_float(fs, "fs")
    spectrum = fft(arr)
    power = (np.abs(spectrum) ** 2 / arr.size)[: arr.size // 2 + 1]
    return _rfft_bins(arr.size, fs), power


def spectral_centroid(x, fs: float = 1.0) -> float:
    """Power-weighted mean frequency in Hz (scalar) for signal `x` `(n,)`."""
    freqs, power = periodogram(x, fs=fs)
    total = float(power.sum())
    if total <= 0.0:
        raise ValueError("a zero signal has no spectral centroid")
    return float(np.sum(freqs * power) / total)


def filter_bank(x, fs: float = 1.0, n_filters: int = 8) -> np.ndarray:
    """Log-spaced triangular filter-bank energies for `x` `(n,)`.

    Returns `(n_filters,)` energies: each row of the triangular bank is
    normalised to unit sum, then applied to the one-sided periodogram.
    """
    arr = _check_signal(x)
    fs = _positive_float(fs, "fs")
    n_filters = _positive_int(n_filters, "n_filters")
    if n_filters < 2:
        raise ValueError("n_filters must be at least 2")
    freqs, power = periodogram(arr, fs=fs)
    top = freqs[-1]
    if top <= 0.0:
        raise ValueError("fs must be positive")
    edges = np.geomspace(max(top / 2.0**n_filters, 1e-9), top, n_filters + 2)
    bank = np.zeros((n_filters, freqs.size))
    for row in range(n_filters):
        lo, centre, hi = edges[row], edges[row + 1], edges[row + 2]
        rising = (freqs - lo) / max(centre - lo, 1e-12)
        falling = (hi - freqs) / max(hi - centre, 1e-12)
        bank[row] = np.maximum(0.0, np.minimum(rising, falling))
        norm = bank[row].sum()
        if norm > 0.0:
            bank[row] /= norm
    return bank @ power


def stft(x, window_size: int = 64, hop: int = 32) -> np.ndarray:
    """Short-time Fourier transform. `x` is `(n,)`; returns complex
    `(n_frames, window_size // 2 + 1,)` using a periodic Hann window."""
    arr = _check_signal(x)
    window_size = _positive_int(window_size, "window_size")
    hop = _positive_int(hop, "hop")
    if window_size < 2:
        raise ValueError("window_size must be at least 2")
    idx = np.arange(window_size)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / window_size)
    starts = range(0, arr.size - window_size + 1, hop)
    frames = [arr[s : s + window_size] * window for s in starts]
    if not frames:
        raise ValueError("window_size must not exceed the signal length")
    spec = np.array([fft(frame)[: window_size // 2 + 1] for frame in frames])
    return spec


class FFTFeatures:
    """Fourier feature extractor selected by `variant`.

    Shapes for input `x` of length `n`: `dft`/`fft` give `(n,)` complex;
    `periodogram` gives `(n // 2 + 1,)` power; `spectral_centroid` gives a
    float in Hz; `filter_bank` gives `(n_filters,)`; `stft` gives complex
    `(n_frames, window_size // 2 + 1,)`.
    """

    def __init__(
        self,
        variant: str = "fft",
        *,
        fs: float = 1.0,
        window_size: int = 64,
        hop: int = 32,
        n_filters: int = 8,
    ) -> None:
        self.variant = _check_variant(variant)
        self.fs = _positive_float(fs, "fs")
        self.window_size = _positive_int(window_size, "window_size")
        self.hop = _positive_int(hop, "hop")
        self.n_filters = _positive_int(n_filters, "n_filters")

    def transform(self, x) -> np.ndarray | float:
        """Apply the selected variant to 1-D signal `x`."""
        arr = _check_signal(x)
        if self.variant == "dft":
            return dft(arr)
        if self.variant == "fft":
            return fft(arr)
        if self.variant == "periodogram":
            return periodogram(arr, fs=self.fs)[1]
        if self.variant == "spectral_centroid":
            return spectral_centroid(arr, fs=self.fs)
        if self.variant == "filter_bank":
            return filter_bank(arr, fs=self.fs, n_filters=self.n_filters)
        return stft(arr, window_size=self.window_size, hop=self.hop)


def main() -> None:
    fs, n = 256.0, 256
    t = np.arange(n) / fs
    tone = np.sin(2.0 * np.pi * 32.0 * t)
    rng = np.random.default_rng(0)
    probe = rng.standard_normal(64)

    err = float(np.max(np.abs(fft(probe) - dft(probe))))
    assert err < 1e-10, err
    lhs = float(np.sum(probe**2))
    rhs = float(np.sum(np.abs(fft(probe)) ** 2) / probe.size)
    parseval = abs(lhs - rhs)
    assert parseval < 1e-10, parseval

    freqs, power = periodogram(tone, fs=fs)
    peak = float(freqs[int(np.argmax(power))])
    assert peak == 32.0, peak
    centroid = spectral_centroid(tone, fs=fs)
    assert abs(centroid - 32.0) < 1.0, centroid

    bank = filter_bank(tone, fs=fs, n_filters=8)
    assert bank.shape == (8,) and np.all(bank >= 0.0)
    expected = FFTFeatures(variant="dft").transform(probe)
    assert np.max(np.abs(expected - dft(probe))) < 1e-12
    assert FFTFeatures(variant="fft").transform(probe).shape == (64,)
    assert FFTFeatures(variant="periodogram", fs=fs).transform(tone).shape == (129,)
    centroid_obj = FFTFeatures(variant="spectral_centroid", fs=fs)
    assert isinstance(centroid_obj.transform(tone), float)
    assert FFTFeatures(variant="filter_bank", fs=fs).transform(tone).shape == (8,)

    # Chirp localisation: low early, high late.
    chirp = np.sin(2.0 * np.pi * (10.0 * t + 25.0 * t**2))
    spec = FFTFeatures(variant="stft", window_size=64, hop=16).transform(chirp)
    frame_freqs = np.arange(33) * (fs / 64)
    early = float(frame_freqs[int(np.argmax(np.abs(spec[1])))])
    late = float(frame_freqs[int(np.argmax(np.abs(spec[-2])))])
    assert early < 25.0 < late, (early, late)

    refused = 0
    bad_calls = [
        lambda: FFTFeatures(variant="welch"),
        lambda: FFTFeatures(fs=0.0),
        lambda: FFTFeatures(window_size=0),
        lambda: FFTFeatures().transform(np.ones((4, 4))),
        lambda: FFTFeatures().transform(np.array([1.0])),
        lambda: FFTFeatures().transform(np.array([np.inf, 1.0])),
        lambda: spectral_centroid(np.zeros(16)),
        lambda: stft(np.ones(16), window_size=32),
        lambda: filter_bank(np.ones(16), n_filters=1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print(f"  fft vs dft max error       {err:.2e}  (tol 1e-10)")
    print(f"  parseval residual          {parseval:.2e}")
    print(f"  periodogram peak           {peak:.1f} Hz (planted 32 Hz)")
    print(f"  spectral centroid          {centroid:.3f} Hz (tol 1 Hz)")
    print(f"  filter bank energies sum   {bank.sum():.3f}")
    print(f"  chirp stft early/late peak {early:.1f} / {late:.1f} Hz")
    print(f"  malformed calls refused    {refused}/{len(bad_calls)}")
    print("fft_features demo passed")


if __name__ == "__main__":
    main()
