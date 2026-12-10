# Spectrograms — STFT, mel filterbanks, log-mel and windowing

`spectrogram.py` · Signals & vision · Tier 2 · 4 variants

## Intuition

A planted 1000 Hz tone at a sampling rate of 8000 Hz with a 256-sample
window peaks in exactly the 1000 Hz STFT bin, its mel energy peaks in row
12 (the triangular filter whose centre is nearest 1000 Hz), and a chirp
rises from a 250 Hz early peak to a 468.8 Hz late peak. A periodic Hann
window of length 256 sums to exactly 128.000000 and peaks at 1.000000,
the two numbers that make windowed spectra comparable across window
choices.

The spectrogram answers one question the whole-signal spectrum in
`fft_features.py` cannot: what frequencies are present *when*? Framing,
windowing, and a perceptually warped frequency axis are the whole
method; the FFT inside each frame is borrowed from the standard library.

## Variants

| Variant | Returns | Shape | Reading |
|:--|:--|:--|:--|
| `stft` | power | `(frames, W//2+1)` | energy per bin per frame |
| `mel` | mel power | `(frames, n_mels)` | energy on a perceptual axis |
| `log_mel` | `log10(mel+eps)` | `(frames, n_mels)` | compressed dynamic range |
| `windowing` | window values | `(W,)` | the taper itself |

`stft` is the measurement; `mel` warps its frequency axis; `log_mel`
compresses its range so quiet structure is not swamped by the loudest
frame; `windowing` exposes the taper so its normalisation can be checked
directly. Window choice is a parameter (`hann`, `hamming`,
`rectangular`), not a variant: rectangular is a valid window with the
worst leakage, included so the trade-off is measurable.

## Derivation

### Framing and windowing

Frames start at multiples of the hop $H$ and are tapered by a periodic
window $w_j$, $j=0,\ldots,W-1$:

$$
X_{t,k}=\sum_{j=0}^{W-1} x_{tH+j}\,w_j\,e^{-2\pi i jk/W},
\qquad
w_j=\tfrac12-\tfrac12\cos\frac{2\pi j}{W}\ \text{(Hann)}.
\qquad (1)$$

The periodic form (denominator $W$, not $W-1$) is what makes the Hann
window sum to exactly $W/2$ — 128.000000 at $W=256$ in the demo — and
what makes adjacent frames at 50% overlap tile to a constant. A symmetric
window would break both.

### Power and the mel warp

The STFT variant returns power $P_{t,k}=|X_{t,k}|^2$. The mel scale
compresses frequency perceptually,

$$
m(f)=2595\log_{10}\!\left(1+\frac{f}{700}\right),
\qquad (2)$$

with inverse $f=700(10^{m/2595}-1)$. Triangular filters evenly spaced in
$m$ become dense at low frequencies and sparse at high ones; applying
them gives mel power $M_{t,r}=\sum_k B_{r,k}P_{t,k}$, and the log variant
returns $\log_{10}(M_{t,r}+\varepsilon)$. Row peaks are 1.0 at each
centre frequency in the continuous triangle; sampled bins may miss the
peak, which is why the demo asserts a sampled maximum above 0.75 rather
than equality.

### Resolution trade-off

Frequency resolution is $f_s/W$ (31.25 Hz in the demo) and temporal
resolution is the hop. A chirp sweeping 200→500 Hz smears within one
frame if its frequency moves by more than a bin width during $W/f_s$
seconds; the early/late peak measurement (250.0/468.8 Hz) is exactly the
residual smear workable at this hop.

## Code walkthrough

### Periodic Hann window

```python
    idx = np.arange(size)
    if name == "rectangular":
        return np.ones(size)
    phase = 2.0 * np.pi * idx / size
```

Equation (1): `idx / size`, not `idx / (size - 1)`. The symmetric form
zeroes both ends and breaks the exact sum; the periodic form zeroes only
the (shared) first sample, which is correct for framing.

### STFT power via the library FFT

```python
    spec = np.fft.rfft(np.array(frames), axis=1)
    return np.abs(spec) ** 2
```

This atom deliberately uses `np.fft.rfft` — the algorithm under study is
framing and warping, not the transform, which `fft_features.py` already
implements by hand.

### Mel filterbank construction

```python
    points = mel_to_hz(np.linspace(hz_to_mel(np.array([fmin]))[0],
                                   hz_to_mel(np.array([fmax]))[0],
                                   n_mels + 2))
```

Spacing is uniform after the warp (2), then unwarped, so filters are
wide and sparse where hearing is coarse and narrow where it is fine. The
naive bug is spacing the *points* linearly in Hz and warping afterwards,
which inverts the intended density.

### Log compression

```python
        mel = power @ self.bank_.T
        if self.variant == "mel":
            return mel
        return np.log10(mel + self.eps)
```

The epsilon is inside the log and is a constructor parameter, because
silence would otherwise produce $-\infty$ features that poison any
downstream mean or normalisation.

## Complexity

Let $n$ be the signal length, $W$ the window, $H$ the hop, $F\approx n/H$
frames, $B=W/2+1$ bins and $M$ mel bands.

| Operation | Time | Memory |
|:--|:--|:--|
| `windowing` | $O(W)$ | $O(W)$ |
| `stft` | $O(F\,W\log W)$ | $O(FB)$ stored |
| `mel` | $+\,O(FBM)$ | $O(FM)$ |
| `log_mel` | same as `mel` | $O(FM)$ |

At the demo size (2048 samples, 256 window, 26 mel bands) the spectrogram
is $15\times129$ and the mel output $15\times26$; everything is trivial
until $W$ grows, when the $W\log W$ per frame dominates.

## Failure modes

1. **Too-short windows smear tones; too-long windows smear time.** A
   30 ms phoneme inside a 100 ms window is diluted by its neighbours.
   There is no correct $W$ independent of the signal's time scale.
2. **Rectangular leakage.** Without a taper, a tone between bins leaks
   across the spectrum with slowly decaying sidelobes; the rectangular
   window is here so that failure is reproducible.
3. **Mel bins above the signal band.** Filters centred above the
   microphone's useful range sum near-zero power and their log is
   $\log_{10}\varepsilon$, a constant that looks like a feature.
4. **Log of silence.** $\varepsilon$ choice sets the floor of every quiet
   band; changing it changes distances between quiet frames more than
   $f_{min}$ or $n_{mels}$ do.
5. **Hop aliasing of modulation.** Amplitude modulation faster than
   $1/(2H)$ in frame units aliases in the frame sequence; the spectrogram
   can look structured where the signal is merely undersampled in time.

## Applications

Log-mel spectrograms are the standard input representation for speech
recognition, keyword spotting, and environmental sound classification on
edge hardware (`mfcc.py` compresses them further). Power spectrograms
drive noise suppression and beamforming masks. Windowed STFTs are also
the diagnostic of choice for machinery vibration, where a fault tone
appears in exactly one bin of exactly the frames after onset.

## References

- Davis, S. and Mermelstein, P. (1980), *Comparison of parametric
  representations for spoken language recognition*. The mel cepstral
  lineage this front end shares with `mfcc.py`.
- Rabiner, L. and Schafer, R. (2007), *Theory and Applications of Digital
  Speech Processing*. Framing, overlap, and periodic windows.
- Harris, F. J. (1978), *On the use of windows for harmonic analysis with
  the discrete Fourier transform*. Window sidelobe behaviour.
