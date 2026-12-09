"""MFCC — mel filterbank, DCT, deltas and log-mel front-end stages.

Chapter:   22-signals-and-vision
Companion: mfcc.md
Tier 2 · 5 variants: mel_filterbank, dct, delta, delta_delta, log_mel

Frame spectra use `np.fft.rfft` (this atom is about the cepstral stages
after the spectrum, not the transform itself).
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("mel_filterbank", "dct", "delta", "delta_delta", "log_mel")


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


def _check_signal(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError("x must hold at least 2 samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must be finite")
    return arr


def _check_matrix(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def hz_to_mel(freqs) -> np.ndarray:
    """HTK mel scale `2595 * log10(1 + f / 700)`."""
    arr = np.asarray(freqs, dtype=float)
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("freqs must be finite and non-negative")
    return 2595.0 * np.log10(1.0 + arr / 700.0)


def mel_to_hz(mels) -> np.ndarray:
    """Inverse HTK mel scale."""
    arr = np.asarray(mels, dtype=float)
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("mels must be finite and non-negative")
    return 700.0 * (10.0 ** (arr / 2595.0) - 1.0)


def mel_filterbank(
    fs: float, size: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """Triangular mel bank, `(n_mels, size // 2 + 1,)`, rows peak at 1."""
    fs = _positive_float(fs, "fs")
    size = _positive_int(size, "size")
    n_mels = _positive_int(n_mels, "n_mels")
    if size < 2:
        raise ValueError("size must be at least 2")
    fmin = float(fmin)
    fmax = fs / 2.0 if fmax is None else float(fmax)
    if not (np.isfinite(fmin) and np.isfinite(fmax)):
        raise ValueError("fmin and fmax must be finite")
    if fmin < 0.0 or fmax <= fmin or fmax > fs / 2.0:
        raise ValueError("require 0 <= fmin < fmax <= fs/2")
    lo_mel = float(hz_to_mel(np.array([fmin]))[0])
    hi_mel = float(hz_to_mel(np.array([fmax]))[0])
    points = mel_to_hz(np.linspace(lo_mel, hi_mel, n_mels + 2))
    freqs = np.arange(size // 2 + 1) * (fs / size)
    bank = np.zeros((n_mels, freqs.size))
    for row in range(n_mels):
        lo, centre, hi = points[row], points[row + 1], points[row + 2]
        rising = (freqs - lo) / max(centre - lo, 1e-12)
        falling = (hi - freqs) / max(hi - centre, 1e-12)
        bank[row] = np.maximum(0.0, np.minimum(rising, falling))
    return bank


def dct_ii(values, n_coeffs: int | None = None) -> np.ndarray:
    """Orthonormal DCT-II along axis 1 of `(frames, bands)`.

    Returns `(frames, n_coeffs)`; `n_coeffs=None` keeps every coefficient.
    """
    arr = _check_matrix(values, "values")
    bands = arr.shape[1]
    keep = bands if n_coeffs is None else _positive_int(n_coeffs, "n_coeffs")
    if keep > bands:
        raise ValueError("n_coeffs must not exceed the number of bands")
    idx = np.arange(bands)
    basis = np.cos(np.pi * idx[:, None] * (2.0 * idx + 1.0) / (2.0 * bands))
    basis *= np.sqrt(2.0 / bands)
    basis[0] *= 1.0 / np.sqrt(2.0)
    return (arr @ basis.T)[:, :keep]


def delta_features(values, width: int = 2) -> np.ndarray:
    """Regression-slope deltas along time for `(frames, dim)` input.

    Slope at frame `t` is `sum_n n*(c[t+n]-c[t-n]) / (2*sum_n n^2)` over
    `n = 1..width`, with edge replication. Same shape out.
    """
    arr = _check_matrix(values, "values")
    width = _positive_int(width, "width")
    padded = np.pad(arr, ((width, width), (0, 0)), mode="edge")
    numerator = np.zeros_like(arr)
    for shift in range(1, width + 1):
        future = padded[width + shift : width + shift + arr.shape[0]]
        past = padded[width - shift : width - shift + arr.shape[0]]
        numerator += shift * (future - past)
    denom = 2.0 * float(sum(n * n for n in range(1, width + 1)))
    return numerator / denom


class MFCC:
    """Cepstral front-end selected by `variant`.

    For signal `x` framed with window `W` and hop `H`: `mel_filterbank`
    returns the bank itself `(n_mels, W // 2 + 1,)`; `log_mel` returns
    `(n_frames, n_mels,)` log powers; `dct` returns `(n_frames, n_coeffs,)`
    MFCCs; `delta`/`delta_delta` return the first/second temporal
    differences of those MFCCs, same shape.
    """

    def __init__(
        self,
        variant: str = "dct",
        *,
        fs: float = 8000.0,
        window_size: int = 256,
        hop: int = 128,
        n_mels: int = 26,
        n_coeffs: int = 13,
        delta_width: int = 2,
        eps: float = 1e-10,
        pre_emphasis: float = 0.97,
    ) -> None:
        self.variant = _check_variant(variant)
        self.fs = _positive_float(fs, "fs")
        self.window_size = _positive_int(window_size, "window_size")
        self.hop = _positive_int(hop, "hop")
        self.n_mels = _positive_int(n_mels, "n_mels")
        self.n_coeffs = _positive_int(n_coeffs, "n_coeffs")
        if self.n_coeffs > self.n_mels:
            raise ValueError("n_coeffs must not exceed n_mels")
        self.delta_width = _positive_int(delta_width, "delta_width")
        self.eps = _positive_float(eps, "eps")
        if isinstance(pre_emphasis, bool) or not np.isfinite(float(pre_emphasis)):
            raise ValueError("pre_emphasis must be a finite number")
        if abs(float(pre_emphasis)) >= 1.0:
            raise ValueError("pre_emphasis must lie in (-1, 1)")
        self.pre_emphasis = float(pre_emphasis)
        self.bank_ = mel_filterbank(fs, window_size, n_mels)

    def _log_mel(self, arr: np.ndarray) -> np.ndarray:
        emphasized = arr.copy()
        emphasized[1:] = arr[1:] - self.pre_emphasis * arr[:-1]
        idx = np.arange(self.window_size)
        window = 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / self.window_size)
        starts = range(0, arr.size - self.window_size + 1, self.hop)
        frames = [emphasized[s : s + self.window_size] * window for s in starts]
        if not frames:
            raise ValueError("window_size must not exceed the signal length")
        power = np.abs(np.fft.rfft(np.array(frames), axis=1)) ** 2
        return np.log10(power @ self.bank_.T + self.eps)

    def transform(self, x) -> np.ndarray:
        """Apply the selected cepstral stage to 1-D signal `x`."""
        arr = _check_signal(x)
        if self.variant == "mel_filterbank":
            return self.bank_
        log_mel = self._log_mel(arr)
        if self.variant == "log_mel":
            return log_mel
        coeffs = dct_ii(log_mel, self.n_coeffs)
        if self.variant == "dct":
            return coeffs
        first = delta_features(coeffs, self.delta_width)
        if self.variant == "delta":
            return first
        return delta_features(first, self.delta_width)


def main() -> None:
    fs = 8000.0
    t = np.arange(4000) / fs
    # Two formant-like tones plus a falling pitch, a stand-in vowel.
    pitch = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t))
    signal = (
        np.sin(2.0 * np.pi * (120.0 + 40.0 * pitch) * t)
        + 0.6 * np.sin(2.0 * np.pi * 500.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 1500.0 * t)
    )
    kw = {"fs": fs, "window_size": 256, "hop": 128, "n_mels": 26, "n_coeffs": 13}

    bank = MFCC(variant="mel_filterbank", **kw).transform(signal)
    assert bank.shape == (26, 129), bank.shape
    log_mel = MFCC(variant="log_mel", **kw).transform(signal)
    coeffs = MFCC(variant="dct", **kw).transform(signal)
    delta = MFCC(variant="delta", **kw).transform(signal)
    delta_delta = MFCC(variant="delta_delta", **kw).transform(signal)
    frames = log_mel.shape[0]
    assert log_mel.shape == (frames, 26)
    assert coeffs.shape == delta.shape == delta_delta.shape == (frames, 13)
    assert np.allclose(delta_delta,
                       delta_features(delta, 2), atol=1e-12)
    assert np.allclose(coeffs, dct_ii(log_mel, 13), atol=1e-12)
    assert np.allclose(10.0**log_mel - 1e-10,
                       np.maximum(10.0**log_mel - 1e-10, 0.0))
    assert float(np.max(log_mel)) > float(np.min(log_mel))

    # Delta correctness against the analytic slope of a known matrix.
    frames_idx = np.arange(20, dtype=float)
    ramp = np.outer(frames_idx, np.array([1.0, -2.0, 0.5]))
    ramp_delta = delta_features(ramp, width=2)
    interior = ramp_delta[2:-2]
    assert np.allclose(interior, np.array([1.0, -2.0, 0.5]), atol=1e-12)
    ramp_err = float(np.max(np.abs(interior - np.array([1.0, -2.0, 0.5]))))
    quad = np.outer(frames_idx**2, np.array([1.0, 0.0, -1.0]))
    quad_delta = delta_features(quad, width=2)
    expected = np.outer(2.0 * frames_idx[2:-2], np.array([1.0, 0.0, -1.0]))
    quad_err = float(np.max(np.abs(quad_delta[2:-2] - expected)))
    assert quad_err < 1e-12, quad_err

    # Orthonormal DCT preserves energy when all coefficients are kept.
    probe = np.random.default_rng(0).standard_normal((5, 26))
    full = dct_ii(probe)
    energy_err = abs(float(np.sum(full**2) - np.sum(probe**2)))
    assert energy_err < 1e-10, energy_err

    refused = 0
    bad_calls = [
        lambda: MFCC(variant="plp"),
        lambda: MFCC(fs=0.0),
        lambda: MFCC(window_size=0),
        lambda: MFCC(hop=0),
        lambda: MFCC(n_mels=0),
        lambda: MFCC(n_coeffs=0),
        lambda: MFCC(n_mels=26, n_coeffs=30),
        lambda: MFCC(delta_width=0),
        lambda: MFCC(eps=0.0),
        lambda: MFCC(pre_emphasis=1.0),
        lambda: MFCC().transform(np.ones((2, 2))),
        lambda: MFCC().transform(np.array([np.nan, 1.0])),
        lambda: delta_features(np.ones(9)),
        lambda: dct_ii(np.ones((3, 4)), n_coeffs=9),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print(f"  frames x mels              {frames} x 26")
    print(f"  mfcc shape                 {coeffs.shape}")
    print(f"  delta ramp max error       {ramp_err:.2e} (interior)")
    print(f"  delta quad max error       {quad_err:.2e} (tol 1e-12)")
    print(f"  dct energy residual        {energy_err:.2e}")
    print(f"  malformed calls refused    {refused}/{len(bad_calls)}")
    print("mfcc demo passed")


if __name__ == "__main__":
    main()
