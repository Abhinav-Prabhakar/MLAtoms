"""Sampling theory — Nyquist limits, (anti-)aliasing and resampling.

Chapter:   22-signals-and-vision
Companion: sampling_theory.md
Tier 3 · 5 variants: nyquist, downsampling, upsampling, anti_aliasing, resampling

The FFT-based resampler and the spectrum estimates use `np.fft`; the
filter design (windowed sinc) and alias folding are derived in code.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("nyquist", "downsampling", "upsampling", "anti_aliasing", "resampling")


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
    if arr.size < 4:
        raise ValueError("x must hold at least 4 samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must be finite")
    return arr


def nyquist_rate(fmax: float) -> float:
    """Minimum sampling rate `2 * fmax` for bandwidth `fmax`."""
    return 2.0 * _positive_float(fmax, "fmax")


def alias_frequency(freq: float, fs_new: float) -> float:
    """Frequency a tone at `freq` appears at after sampling at `fs_new`:
    folded into `[0, fs_new / 2]` by the sampling replicas."""
    freq = _positive_float(freq, "freq")
    fs_new = _positive_float(fs_new, "fs_new")
    folded = freq % fs_new
    if folded > fs_new / 2.0:
        folded = fs_new - folded
    return float(folded)


def fir_lowpass(fs: float, cutoff: float, taps: int = 129) -> np.ndarray:
    """Windowed-sinc (Hamming) low-pass FIR, unit DC gain, centred."""
    fs = _positive_float(fs, "fs")
    cutoff = float(cutoff)
    if not np.isfinite(cutoff) or cutoff <= 0.0 or cutoff >= fs / 2.0:
        raise ValueError("cutoff must lie in (0, fs/2)")
    taps = _positive_int(taps, "taps")
    if taps < 3 or taps % 2 == 0:
        raise ValueError("taps must be odd and at least 3")
    idx = np.arange(taps) - taps // 2
    hamming = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(taps) / (taps - 1))
    kernel = (2.0 * cutoff / fs) * np.sinc(2.0 * cutoff * idx / fs) * hamming
    return kernel / kernel.sum()


def apply_fir(x, kernel: np.ndarray) -> np.ndarray:
    """Centred filtering with edge replication; output length = len(x)."""
    arr = _check_signal(x)
    ker = np.asarray(kernel, dtype=float)
    if ker.ndim != 1 or ker.size < 1 or not np.all(np.isfinite(ker)):
        raise ValueError("kernel must be a finite non-empty 1-D array")
    radius = ker.size // 2
    padded = np.pad(arr, radius, mode="edge")
    flipped = ker[::-1]
    out = np.zeros_like(arr)
    for tap, coef in enumerate(flipped):
        out += coef * padded[tap : tap + arr.size]
    return out


def resample_fft(x, p: int, q: int) -> np.ndarray:
    """Rational resampling by `p/q` in the frequency domain.

    `len(x) * p` must be divisible by `q`. The spectrum is truncated or
    zero-padded (splitting the Nyquist bin when present), which assumes a
    periodic, band-limited signal; non-periodic ends ring.
    """
    arr = _check_signal(x)
    p = _positive_int(p, "p")
    q = _positive_int(q, "q")
    n_out = arr.size * p // q
    if n_out < 1 or arr.size * p % q != 0:
        raise ValueError("len(x) * p must be divisible by q with n_out >= 1")
    spectrum = np.fft.fft(arr)
    out_spec = np.zeros(n_out, dtype=complex)
    n_in = arr.size
    if n_out >= n_in:
        keep = n_in // 2
        out_spec[:keep] = spectrum[:keep]
        out_spec[n_out - keep :] = spectrum[n_in - keep :]
        if n_in % 2 == 0:
            mid = spectrum[keep]
            out_spec[keep] += mid / 2.0
            out_spec[n_out - keep] += mid / 2.0
        else:
            out_spec[keep] = spectrum[keep]
    else:
        keep = n_out // 2
        out_spec[:keep] = spectrum[:keep]
        out_spec[n_out - keep :] = spectrum[n_in - keep :]
        if n_out % 2 == 0:
            out_spec[keep] = (
                spectrum[keep] + spectrum[n_in - keep]
            ) / 2.0
    return np.fft.ifft(out_spec).real * (n_out / n_in)


class SamplingTheory:
    """Sampling operation selected by `variant`.

    `nyquist` returns `2 * fmax` (scalar). `downsampling` returns
    `x[::factor]`. `upsampling` zero-stuffs by `factor`.
    `anti_aliasing` low-passes at `fs / (2 * factor)` then decimates.
    `resampling` applies the FFT rational resampler with `p/q`.
    """

    def __init__(
        self,
        variant: str = "nyquist",
        *,
        fs: float = 100.0,
        fmax: float = 10.0,
        factor: int = 4,
        p: int = 3,
        q: int = 2,
        taps: int = 129,
    ) -> None:
        self.variant = _check_variant(variant)
        self.fs = _positive_float(fs, "fs")
        self.fmax = _positive_float(fmax, "fmax")
        self.factor = _positive_int(factor, "factor")
        self.p = _positive_int(p, "p")
        self.q = _positive_int(q, "q")
        self.taps = _positive_int(taps, "taps")
        if self.taps < 3 or self.taps % 2 == 0:
            raise ValueError("taps must be odd and at least 3")

    def transform(self, x) -> np.ndarray | float:
        """Apply the selected sampling operation to 1-D signal `x`."""
        arr = _check_signal(x)
        if self.variant == "nyquist":
            return nyquist_rate(self.fmax)
        if self.variant == "downsampling":
            return arr[:: self.factor]
        if self.variant == "upsampling":
            out = np.zeros(arr.size * self.factor)
            out[:: self.factor] = arr
            return out
        if self.variant == "anti_aliasing":
            cutoff = self.fs / (2.0 * self.factor)
            kernel = fir_lowpass(self.fs, cutoff, self.taps)
            return apply_fir(arr, kernel)[:: self.factor]
        return resample_fft(arr, self.p, self.q)


def _peak_freq(signal: np.ndarray, fs: float) -> float:
    spectrum = np.abs(np.fft.rfft(signal))
    bins = np.arange(spectrum.size) * (fs / signal.size)
    return float(bins[int(np.argmax(spectrum))])


def main() -> None:
    fs = 100.0
    n = 400
    t = np.arange(n) / fs
    tone = np.sin(2.0 * np.pi * 30.0 * t)
    factor = 4
    fs_new = fs / factor

    rate = SamplingTheory(variant="nyquist", fmax=30.0).transform(tone)
    assert rate == 60.0
    assert alias_frequency(30.0, fs_new) == 5.0

    naive = SamplingTheory(variant="downsampling", factor=factor).transform(tone)
    assert naive.shape == (100,)
    naive_peak = _peak_freq(naive, fs_new)
    assert naive_peak == 5.0, naive_peak

    guarded = SamplingTheory(
        variant="anti_aliasing", fs=fs, factor=factor
    ).transform(tone)
    assert guarded.shape == (100,)
    # Compare interior energy: the FIR has a transient at both ends.
    interior = slice(20, 80)
    e_naive = float(np.mean(naive[interior] ** 2))
    e_guarded = float(np.mean(guarded[interior] ** 2))
    ratio = e_guarded / e_naive if e_naive > 0 else 0.0
    assert ratio < 0.02, ratio

    up = SamplingTheory(variant="upsampling", factor=3).transform(tone[:100])
    assert up.shape == (300,)
    assert np.allclose(up[::3], tone[:100])
    assert np.count_nonzero(up[1::3]) == 0

    # A low tone below the new Nyquist rate survives anti-aliased
    # downsampling; compare against the analytic decimated samples.
    low = np.sin(2.0 * np.pi * 5.0 * t)
    low_guarded = SamplingTheory(
        variant="anti_aliasing", fs=fs, factor=factor
    ).transform(low)
    expected = np.sin(2.0 * np.pi * 5.0 * np.arange(100) / fs_new)
    low_err = float(np.max(np.abs(low_guarded[10:-10] - expected[10:-10])))
    assert low_err < 0.05, low_err

    # FFT resampling of a bin-centred tone is exact at the new rate.
    base_t = np.arange(256) / 128.0
    base = np.sin(2.0 * np.pi * 8.0 * base_t)
    resampled = SamplingTheory(variant="resampling", p=3, q=2).transform(base)
    assert resampled.shape == (384,)
    resampled_peak = _peak_freq(resampled, 192.0)
    assert resampled_peak == 8.0, resampled_peak
    exact_t = np.arange(384) / 192.0
    exact = np.sin(2.0 * np.pi * 8.0 * exact_t)
    resample_err = float(np.max(np.abs(resampled - exact)))
    assert resample_err < 1e-10, resample_err

    refused = 0
    bad_calls = [
        lambda: SamplingTheory(variant="quantise"),
        lambda: SamplingTheory(fs=0.0),
        lambda: SamplingTheory(fmax=0.0),
        lambda: SamplingTheory(factor=0),
        lambda: SamplingTheory(p=0),
        lambda: SamplingTheory(q=0),
        lambda: SamplingTheory(taps=64),
        lambda: SamplingTheory().transform(np.ones((3, 3))),
        lambda: SamplingTheory().transform(np.array([np.inf, 1.0, 2.0, 3.0])),
        lambda: alias_frequency(-1.0, 25.0),
        lambda: fir_lowpass(100.0, 50.0),
        lambda: resample_fft(np.ones(10), p=1, q=3),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print(f"  nyquist rate for 30 Hz       {rate:.1f} Hz")
    print(f"  alias of 30 Hz at 25 Hz      {alias_frequency(30.0, fs_new):.1f} Hz")
    print(f"  naive decimation peak        {naive_peak:.1f} Hz")
    print(f"  anti-alias energy ratio      {ratio:.2e} (tol 0.02)")
    print(f"  low tone passband max error  {low_err:.2e}")
    print(f"  resample max error           {resample_err:.2e} (tol 1e-10)")
    print(f"  malformed calls refused      {refused}/{len(bad_calls)}")
    print("sampling_theory demo passed")


if __name__ == "__main__":
    main()
