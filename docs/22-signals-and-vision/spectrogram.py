"""Spectrograms — STFT, mel filterbanks, log-mel and windowing.

Chapter:   22-signals-and-vision
Companion: spectrogram.md
Tier 2 · 4 variants: stft, mel, log_mel, windowing

This atom uses `np.fft.rfft` for frame spectra (unlike `fft_features`,
which implements its own FFT).
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("stft", "mel", "log_mel", "windowing")
WINDOWS = ("hann", "hamming", "rectangular")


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


def make_window(name: str, size: int) -> np.ndarray:
    """Window of length `size`: periodic Hann, Hamming or rectangular."""
    if name not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}, got {name!r}")
    size = _positive_int(size, "size")
    if size < 2:
        raise ValueError("size must be at least 2")
    idx = np.arange(size)
    if name == "rectangular":
        return np.ones(size)
    phase = 2.0 * np.pi * idx / size
    if name == "hann":
        return 0.5 - 0.5 * np.cos(phase)
    return 0.54 - 0.46 * np.cos(phase)


def _freqs(size: int, fs: float) -> np.ndarray:
    return np.arange(size // 2 + 1) * (fs / size)


def hz_to_mel(freqs) -> np.ndarray:
    """HTK mel scale: `2595 * log10(1 + f / 700)`."""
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
    """Triangular mel filterbank, shape `(n_mels, size // 2 + 1)`.

    Each row peaks at 1.0 at its centre frequency.
    """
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
    points = mel_to_hz(np.linspace(hz_to_mel(np.array([fmin]))[0],
                                   hz_to_mel(np.array([fmax]))[0],
                                   n_mels + 2))
    freqs = _freqs(size, fs)
    bank = np.zeros((n_mels, freqs.size))
    for row in range(n_mels):
        lo, centre, hi = points[row], points[row + 1], points[row + 2]
        rising = (freqs - lo) / max(centre - lo, 1e-12)
        falling = (hi - freqs) / max(hi - centre, 1e-12)
        bank[row] = np.maximum(0.0, np.minimum(rising, falling))
    return bank


def stft_power(x, window_size: int, hop: int, window: str = "hann") -> np.ndarray:
    """Power STFT via `np.fft.rfft`. `x` is `(n,)`; returns
    `(n_frames, window_size // 2 + 1,)` of squared magnitudes."""
    arr = _check_signal(x)
    window_size = _positive_int(window_size, "window_size")
    hop = _positive_int(hop, "hop")
    win = make_window(window, window_size)
    starts = range(0, arr.size - window_size + 1, hop)
    frames = [arr[s : s + window_size] * win for s in starts]
    if not frames:
        raise ValueError("window_size must not exceed the signal length")
    spec = np.fft.rfft(np.array(frames), axis=1)
    return np.abs(spec) ** 2


class Spectrogram:
    """Spectrogram extractor selected by `variant`.

    For a 1-D signal and window `W`: `stft` gives power
    `(n_frames, W // 2 + 1,)`; `mel` gives `(n_frames, n_mels,)`;
    `log_mel` gives `log10(mel + eps)` with the same shape; `windowing`
    gives the length-`W` window itself.
    """

    def __init__(
        self,
        variant: str = "stft",
        *,
        fs: float = 8000.0,
        window_size: int = 256,
        hop: int = 128,
        n_mels: int = 26,
        window: str = "hann",
        eps: float = 1e-10,
    ) -> None:
        self.variant = _check_variant(variant)
        self.fs = _positive_float(fs, "fs")
        self.window_size = _positive_int(window_size, "window_size")
        self.hop = _positive_int(hop, "hop")
        self.n_mels = _positive_int(n_mels, "n_mels")
        if window not in WINDOWS:
            raise ValueError(f"window must be one of {WINDOWS}, got {window!r}")
        self.window = window
        self.eps = _positive_float(eps, "eps")
        self.bank_ = mel_filterbank(fs, window_size, n_mels)

    def transform(self, x) -> np.ndarray:
        """Apply the selected variant to 1-D signal `x`."""
        arr = _check_signal(x)
        if self.variant == "windowing":
            return make_window(self.window, self.window_size)
        power = stft_power(arr, self.window_size, self.hop, self.window)
        if self.variant == "stft":
            return power
        mel = power @ self.bank_.T
        if self.variant == "mel":
            return mel
        return np.log10(mel + self.eps)


def main() -> None:
    fs = 8000.0
    n = 2048
    t = np.arange(n) / fs
    tone = np.sin(2.0 * np.pi * 1000.0 * t)
    kw = {"fs": fs, "window_size": 256, "hop": 128, "n_mels": 26}

    power = Spectrogram(variant="stft", **kw).transform(tone)
    assert power.shape[1] == 129, power.shape
    peak_bin = int(np.argmax(power.mean(axis=0)))
    peak_hz = peak_bin * fs / 256
    assert abs(peak_hz - 1000.0) <= fs / 256, peak_hz

    mel = Spectrogram(variant="mel", **kw).transform(tone)
    log_mel = Spectrogram(variant="log_mel", **kw).transform(tone)
    assert mel.shape == log_mel.shape == (power.shape[0], 26)
    assert np.allclose(log_mel, np.log10(mel + 1e-10), atol=1e-12)
    bank = mel_filterbank(fs, 256, 26)
    assert bank.shape == (26, 129)
    assert float(bank.max(axis=1).min()) > 0.75
    # nearest mel centre to 1000 Hz
    centres = mel_to_hz(np.linspace(hz_to_mel(np.array([0.0]))[0],
                                    hz_to_mel(np.array([fs / 2]))[0], 28))[1:-1]
    expected_row = int(np.argmin(np.abs(centres - 1000.0)))
    assert int(np.argmax(mel.mean(axis=0))) == expected_row, expected_row

    hann = Spectrogram(variant="windowing", **kw).transform(tone)
    assert hann.shape == (256,) and hann[0] == 0.0
    assert abs(float(hann.max()) - 1.0) < 1e-12
    assert abs(float(hann.sum()) - 128.0) < 1e-9, hann.sum()
    rect = make_window("rectangular", 16)
    assert np.all(rect == 1.0)
    hamming = make_window("hamming", 256)
    assert abs(float(hamming[0]) - 0.08) < 1e-12

    # Chirp: early frames peak low, late frames high.
    chirp = np.sin(2.0 * np.pi * (200.0 * t + 600.0 * t**2))
    cspec = Spectrogram(variant="stft", **kw).transform(chirp)
    fbins = np.arange(129) * fs / 256
    early = float(fbins[int(np.argmax(cspec[1]))])
    late = float(fbins[int(np.argmax(cspec[-2]))])
    assert early < 400.0 < late, (early, late)

    refused = 0
    bad_calls = [
        lambda: Spectrogram(variant="cqt"),
        lambda: Spectrogram(fs=0.0),
        lambda: Spectrogram(window_size=0),
        lambda: Spectrogram(hop=0),
        lambda: Spectrogram(n_mels=0),
        lambda: Spectrogram(window="blackman"),
        lambda: Spectrogram(eps=0.0),
        lambda: Spectrogram().transform(np.ones((3, 3))),
        lambda: Spectrogram().transform(np.array([np.nan, 1.0])),
        lambda: mel_filterbank(8000.0, 256, 26, fmax=9000.0),
        lambda: make_window("kaiser", 32),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print(f"  stft peak                  {peak_hz:.1f} Hz (planted 1000 Hz)")
    print(f"  mel peak row               {expected_row} (nearest centre)")
    print(f"  hann sum / max             {hann.sum():.6f} / {hann.max():.6f}")
    print(f"  chirp early/late peak      {early:.1f} / {late:.1f} Hz")
    print(f"  malformed calls refused    {refused}/{len(bad_calls)}")
    print("spectrogram demo passed")


if __name__ == "__main__":
    main()
