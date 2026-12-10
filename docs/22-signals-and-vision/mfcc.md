# MFCC — mel filterbank, DCT, deltas and log-mel stages

`mfcc.py` · Signals & vision · Tier 2 · 5 variants

## Intuition

On a 4000-sample synthetic vowel-like mixture at 8000 Hz the pipeline
produces 30 frames of log-mel spectra, then 13 MFCCs per frame, with
deltas that reproduce analytic slopes exactly: a ramp input yields its
slope to $0.00\times10^{0}$, a quadratic input yields $2t$ with maximum
error $0.00\times10^{0}$ in the interior, and the orthonormal DCT
preserves energy to $7.11\times10^{-14}$. Delta-delta is exactly the
delta operator applied twice (asserted to $10^{-12}$), not a second
finite-difference stencil.

The cepstrum separates what filtering did to a sound from what excited
it. Mel energies are smooth and redundant across neighbouring bands;
the DCT decorrelates them into a few coefficients, of which the first
carry overall level and spectral tilt while later ones carry fine
detail usually discarded. Deltas then encode how the coefficients move,
which is where consonant/vowel and manner information lives.

## Variants

| Variant | Returns | Shape | Content |
|:--|:--|:--|:--|
| `mel_filterbank` | triangular bank | `(n_mels, W//2+1)` | the matrix itself |
| `log_mel` | log mel power | `(frames, n_mels)` | pre-cepstral features |
| `dct` | MFCCs | `(frames, n_coeffs)` | decorrelated cepstra |
| `delta` | temporal slope | `(frames, n_coeffs)` | rate of change |
| `delta_delta` | slope of slope | `(frames, n_coeffs)` | acceleration |

`mel_filterbank` exposes the bank so its rows can be inspected (each row
peaks at 1); the other four run the framing pipeline. `dct` is the MFCC
proper. `delta` and `delta_delta` compose the same regression operator,
so delta-delta needs no separate derivation and the demo asserts the
composition equals the direct application.

## Derivation

### Log-mel energies

Frames are pre-emphasised ($x_j-\alpha x_{j-1}$, $\alpha=0.97$ by
default), Hann-windowed, and their power spectra are summed through
triangular mel filters $B_{r,k}$:

$$
M_{t,r}=\sum_k B_{r,k}|X_{t,k}|^2,
\qquad
L_{t,r}=\log_{10}(M_{t,r}+\varepsilon).
\qquad (1)$$

The logarithm matches the roughly logarithmic loudness response and
turns multiplicative channel effects into additive ones, which the DCT
then concentrates into the first coefficient.

### DCT-II cepstra

With $R$ mel bands, the orthonormal DCT-II coefficients are

$$
c_{t,q}=\sqrt{\frac{2}{R}}\sum_{r=1}^{R} L_{t,r}
\cos\frac{\pi(q-1)(2r-1)}{2R},
\qquad q=1,\ldots,n_{\mathrm{coeffs}},
\qquad (2)$$

with the $q=1$ row scaled by $1/\sqrt{2}$. Keeping all $R$ coefficients
preserves energy exactly (measured residual $7.11\times10^{-14}$);
truncation to 13 of 26 keeps the slowly varying part of (2), i.e. the
spectral envelope, and discards pitch harmonics that live in the tail.

### Regression deltas

The delta at frame $t$ is the least-squares slope over a window of
half-width $N$ frames:

$$
\Delta c_t=
\frac{\sum_{n=1}^{N} n\,(c_{t+n}-c_{t-n})}
{2\sum_{n=1}^{N} n^2}.
\qquad (3)$$

For a linear ramp (3) returns the slope exactly; for a quadratic
$c_t=t^2$ it returns $2t$ exactly, because the odd part of
$\sum_n n(t+n)^2$ cancels. Both are asserted in the demo with maximum
error printed as $0.00\times10^{0}$ at the interior (edges replicate and
are biased, by design). Delta-delta applies (3) to $\Delta c$.

## Code walkthrough

### Orthonormal DCT basis

```python
    basis = np.cos(np.pi * idx[:, None] * (2.0 * idx + 1.0) / (2.0 * bands))
    basis *= np.sqrt(2.0 / bands)
    basis[0] *= 1.0 / np.sqrt(2.0)
```

Equation (2): the coefficient index is the *row* (`idx[:, None]`).
Transposing the two indices is the classic silent bug — the output still
has the right shape and still decorrelates approximately, but rows are no
longer orthonormal and the energy check ($7.11\times10^{-14}$) is what
catches it.

### Delta regression

```python
    for shift in range(1, width + 1):
        future = padded[width + shift : width + shift + arr.shape[0]]
        past = padded[width - shift : width - shift + arr.shape[0]]
        numerator += shift * (future - past)
```

Loops run over positive shifts only: including negative shifts would
double-count, since $n(c_{t+n}-c_{t-n})$ is already even in $n$. That
double-count is a factor-of-two slope error that shape checks cannot
see; the ramp/quadratic assertions exist for exactly this reason.

### Pre-emphasis and framing

```python
        emphasized = arr.copy()
        emphasized[1:] = arr[1:] - self.pre_emphasis * arr[:-1]
```

Voiced spectra fall roughly 6 dB/octave; pre-emphasis flattens that so
high mel bands are not numerically invisible. The first sample is left
unchanged, an $O(1)$ boundary effect irrelevant after framing drops it
into the first window's taper.

### Variant dispatch

```python
        coeffs = dct_ii(log_mel, self.n_coeffs)
        if self.variant == "dct":
            return coeffs
        first = delta_features(coeffs, self.delta_width)
```

`delta_delta` falls through to a second application of the same
operator — composition, not a new stencil, matching the asserted
identity in the demo.

## Complexity

| Stage | Time | Memory |
|:--|:--|:--|
| framing + `rfft` | $O(F\,W\log W)$ | $O(FW)$ |
| mel bank | $O(F\,B\,R)$ | $O(RB)$ bank |
| DCT | $O(F\,R\,K)$ | $O(RK)$ basis |
| delta (each) | $O(F\,K\,N)$ | $O(FK)$ |

$F$ frames, $W$ window, $B=W/2+1$ bins, $R$ mel bands, $K$ coefficients,
$N$ delta half-width. At demo sizes ($F=30$, $R=26$, $K=13$) every stage
is negligible; the DCT matrix is the only $O(RK)$ object worth noting.

## Failure modes

1. **Discarding $c_0$ or keeping it blindly.** $c_0$ is mostly channel
   gain; cepstral mean normalisation removes it per utterance. This file
   returns it and leaves the choice to the caller — silently dropping it
   would be a modelling decision disguised as code.
2. **Delta edge bias.** Edge replication makes slopes at the first and
   last $N$ frames systematically too small for trending signals; the
   demo asserts interior exactness only, and consumers should trim or
   down-weight utterance edges.
3. **Truncation removes speaker detail.** Keeping 13 of 26 coefficients
   discards fine spectral structure that may carry speaker identity;
   that is the point for recognition and a bug for biometric matching.
4. **Log floor.** $\log_{10}(M+\varepsilon)$ with $\varepsilon=10^{-10}$
   sets the silence floor; a mismatch between training and test
   $\varepsilon$ shifts every quiet frame's features.
5. **Window shorter than a pitch period.** At very low fundamental
   frequencies a 25 ms window may hold a fraction of a cycle, and mel
   energies become phase-dependent rather than spectral.

## Applications

MFCCs with deltas and delta-deltas are the classic front end for speech
recognition, keyword spotting, and speaker verification features. They
remain useful where learned front ends are too expensive: the whole
pipeline here is a handful of matrix products per frame. The log-mel
variant (`spectrogram.py`) is the modern neural-network input; MFCCs are
its decorrelated compression.

## References

- Davis, S. and Mermelstein, P. (1980), *Comparison of parametric
  representations for spoken language recognition*. Mel cepstra as in
  (1)–(2).
- Furui, S. (1986), *On the reliability of cepstral analysis for speaker
  verification*. Cepstral mean normalisation and $c_0$ handling.
- Hermansky, H. (1990), *Perceptual linear predictive techniques*. The
  perceptual rationale behind mel weighting.
