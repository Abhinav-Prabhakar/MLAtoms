# Fourier features — DFT, FFT, periodogram, centroid, filter bank, STFT

`fft_features.py` · Signals & vision · Tier 2 · 6 variants

## Intuition

The recursive FFT in this file agrees with the direct DFT to a maximum
error of $2.0\times10^{-13}$ on 64 random samples, and Parseval's identity
holds to $0$ at printed precision, so the fast transform is the same
transform, not an approximation of it. A bin-centred 32 Hz sinusoid sampled
at 256 Hz for 256 samples puts its periodogram peak in exactly the 32 Hz
bin and its spectral centroid at 32.000 Hz. A chirp sweeping upward peaks
at 20 Hz in an early short-time frame and 52 Hz in a late one with a
64-sample window, which is the time-frequency localisation the STFT buys.

The one idea underneath all six variants is a change of basis: samples in
time become coefficients of complex exponentials in frequency. The DFT
defines that basis directly and costs $O(n^2)$; the FFT computes the same
coefficients in $O(n\log n)$ by splitting even and odd samples; everything
else here is a reading of those coefficients — power, its centre of mass,
band energies, or the same reading localised in time.

## Variants

| Variant | Returns | Cost | Use when |
|:--|:--|:--|:--|
| `dft` | complex spectrum `(n,)` | $O(n^2)$ | teaching, tiny $n$, reference |
| `fft` | complex spectrum `(n,)` | $O(n\log n)$ | the default; identical values |
| `periodogram` | power `(n//2+1,)` | $O(n\log n)$ | locating tonal energy |
| `spectral_centroid` | scalar Hz | $O(n\log n)$ | brightness of a sound |
| `filter_bank` | energies `(K,)` | $O(n\log n + K n)$ | coarse band features |
| `stft` | complex `(frames, W//2+1)` | $O(n W)$ frames | non-stationary signals |

`dft` and `fft` return the same mathematical object; they differ only in
how the sum is grouped, and the demo asserts agreement to $10^{-10}$.
`periodogram` discards phase and keeps $|X_k|^2/n$ on the non-negative
frequencies. `spectral_centroid` compresses that spectrum to its
power-weighted mean. `filter_bank` compresses it to $K$ log-spaced
triangular bands with unit-sum rows. `stft` repeats the FFT on windowed
frames so frequency can move with time.

## Derivation

### The DFT and its cost

For samples $x_1,\ldots,x_n$ (1-based in equations, 0-based in code), the
discrete Fourier transform is

$$
X_k=\sum_{j=1}^{n} x_j\,e^{-2\pi i (j-1)(k-1)/n},
\qquad k=1,\ldots,n,
\qquad (1)$$

computed directly by a matrix of roots of unity — $n$ outputs, each a sum
of $n$ terms, hence $O(n^2)$. Parseval's identity says energy is preserved
up to the normalisation:

$$
\sum_{j=1}^{n}|x_j|^2=\frac{1}{n}\sum_{k=1}^{n}|X_k|^2.
\qquad (2)$$

### Cooley-Tukey factorisation

Split the sum into even and odd indices. With $W_n=e^{-2\pi i/n}$ and even
and odd sub-transforms $E_k$, $O_k$ of length $n/2$,

$$
X_k=E_k+W_n^{k}O_k,
\qquad
X_{k+n/2}=E_k-W_n^{k}O_k,
\qquad (3)$$

so one $n$-transform is two half-transforms plus $O(n)$ twiddle
multiplications. Recursing gives $T(n)=2T(n/2)+O(n)$, hence
$T(n)=O(n\log n)$. This file implements (3) recursively for powers of two
and falls back to the direct sum (1) otherwise, so lengths never change
by silent zero-padding.

### Periodogram and centroid

The one-sided periodogram keeps the non-redundant half of the power
spectrum, $P_k=|X_k|^2/n$ for $k=0,\ldots,n/2$, at frequencies
$f_k=k\,f_s/n$. Its centre of mass is the spectral centroid,

$$
\bar{f}=\frac{\sum_k f_k P_k}{\sum_k P_k},
\qquad (4)$$

a brightness measure: a pure 32 Hz tone scores 32.000 Hz in the demo,
while broadband noise scores near the middle of the band. Note (2) makes
$\sum_k P_k$ a one-sided energy, so the normalisations here are stated in
code rather than assumed.

### Filter bank and STFT

Triangular filters $B_{r,k}$ on log-spaced edges give band energies
$y_r=\sum_k B_{r,k}P_k$ with rows normalised to unit sum. The STFT applies
the FFT to Hann-windowed frames $x_t w$ at hop $H$, trading frequency
resolution (set by the window length) against temporal localisation (set
by the hop). The demo chirp, instantaneous frequency rising linearly,
shows early-frame peaks near 20 Hz and late-frame peaks near 52 Hz.

## Code walkthrough

### Recursive FFT (the variant that must not call `np.fft`)

```python
    even = _fft_recursive(arr[0::2])
    odd = _fft_recursive(arr[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])
```

Equation (3): the second half subtracts because $W_n^{k+n/2}=-W_n^k$. The
non-obvious line is the twiddle exponent: it runs over $n/2$ values, not
$n$, because the two halves share it.

### Direct DFT fallback

```python
    idx = np.arange(n)
    matrix = np.exp(-2j * np.pi * np.outer(idx, idx) / n)
    return matrix @ arr.astype(complex)
```

This is (1) as a single product. It is $O(n^2)$ and proud of it: for
non-power-of-two lengths an honest slow answer beats a silently
zero-padded one of a different length.

### Periodogram and centroid

```python
    spectrum = fft(arr)
    power = (np.abs(spectrum) ** 2 / arr.size)[: arr.size // 2 + 1]
    return _rfft_bins(arr.size, fs), power
```

The slice to $n/2+1$ is the one-sided convention; using the full spectrum
would double-count every frequency except DC and Nyquist.

### STFT framing

```python
    starts = range(0, arr.size - window_size + 1, hop)
    frames = [arr[s : s + window_size] * window for s in starts]
```

Frames that would run past the end are dropped rather than padded, so
`n_frames` is exactly `floor((n - W)/H) + 1` and the mapping from frame
index to time stays elementary.

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `dft` | $O(n^2)$ | $O(n^2)$ for the matrix |
| `fft` | $O(n\log n)$ | $O(n)$ recursion |
| `periodogram`, `spectral_centroid` | $O(n\log n)$ | $O(n)$ |
| `filter_bank` | $O(n\log n + Kn)$ | $O(Kn)$ bank |
| `stft` | $O(n \cdot W)$ worst case | $O(n \cdot W/H)$ |

The FFT is the only superlinear win that matters here: at $n=256$ the
demo is instant either way, but the direct matrix at $n=10^5$ would need
$10^{10}$ entries while the recursion needs $n\log n$ operations.

## Failure modes

1. **Spectral leakage.** A tone that does not complete an integer number
   of cycles in the window smears across bins, and the periodogram peak
   still lands near the true frequency but the centroid shifts. The demo
   uses a bin-centred tone deliberately; real tones need a window and a
   longer record.
2. **Zero signal.** The centroid of silence is $0/0$; this file raises
   rather than returning 0 Hz, which would look like a measured low tone.
3. **Non-periodic ends in the STFT.** Dropping partial frames means a
   short final burst can vanish entirely if it fits in no full window.
4. **The DFT matrix memory.** `dft` materialises an $(n,n)$ complex
   matrix; at $n=10^4$ that is 1.6 GB. Use `fft`.
5. **Centroid sensitivity to noise floor.** Broadband low-level noise
   pulls (4) toward the band middle regardless of the tone; subtract a
   noise estimate or window the spectrum before reading brightness.

## Applications

Periodograms are the front end of pitch and fault detection (a bearing
fault adds a tone at a characteristic frequency). Spectral centroids feed
timbre classification in music and speech. Filter banks are the linear-
frequency ancestor of the mel bank in `spectrogram.py`. STFTs underlie
noise suppression, source separation masks, and every spectrogram plot;
the chirp localisation in the demo is the same measurement a bat-chirp
analysis makes.

## References

- Cooley, J. W. and Tukey, J. W. (1965), *An algorithm for the machine
  calculation of complex Fourier series*. The factorisation in (3).
- Shannon, C. E. (1949), *Communication in the presence of noise*.
  Sampling and the frequency interpretation of the coefficients.
- Oppenheim, A. V. and Schafer, R. W. (2010), *Discrete-Time Signal
  Processing*. Periodogram normalisation and windowing practice.
