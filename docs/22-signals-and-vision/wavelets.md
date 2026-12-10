# Wavelets — Haar, Daubechies, DWT, CWT, denoising, packets

`wavelets.py` · Signals & vision · Tier 2 · 6 variants

## Intuition

Haar and Daubechies-4 transforms here invert to a reconstruction error
below $10^{-12}$ on random signals, the three-level DWT preserves energy
to $7.11\times10^{-15}$, and the full wavelet packet to $2.13\times10^{-14}$:
these are orthogonal changes of basis, exact in both directions. A step
plus a sine buried in noise of standard deviation 0.2 denoises from a
mean squared error of 0.0439 to 0.0228 by soft-thresholding detail bands.
A Morlet CWT of a period-16 tone peaks at scale 15.1 against a theoretical
15.3. No variant here is approximate where the mathematics says exact;
the only approximation is the denoising threshold, and the demo measures
exactly what it buys.

The idea is multiresolution: filter, keep every second sample, repeat on
the low-pass output. Low frequencies get fine temporal localisation of
*change* at coarse scales and long windows at fine scales — the opposite
trade of the STFT, and the reason a step edge concentrates into a few
large detail coefficients.

## Variants

| Variant | Filter / output | Length | Pick when |
|:--|:--|:--|:--|
| `haar` | Haar, one level | $n$ | steps, piecewise constant |
| `daubechies` | db2 (4 taps), one level | $n$ | smooth signals, 2 vanishing moments |
| `dwt` | multilevel, chosen wavelet | $n$ | features at several scales |
| `cwt` | Morlet, `scales` | $(S, n)$ complex | scale localisation, chirps |
| `denoising` | threshold + inverse | $n$ | sparse detail in white noise |
| `wavelet_packet` | full tree to `depth` | $n$ | custom band splits |

`haar` and `daubechies` are the one-level transforms with fixed filters;
`dwt` recurses on the approximation with the configured wavelet and
`levels`. `wavelet_packet` recurses on *both* children, giving all
$2^{\mathrm{depth}}$ terminal bands. `cwt` does not decimate: it correlates
at every shift, which is why its output is $(S,n)$ rather than $(n,)$.

## Derivation

### Filter banks

One level applies low-pass $h$ and high-pass $g$ and decimates by two.
Haar uses $h=[1,1]/\sqrt{2}$ and $g=[1,-1]/\sqrt{2}$. Daubechies-4 (db2,
four taps) uses the published coefficients

$$
h=\left[\frac{1+\sqrt{3}}{4\sqrt{2}},\frac{3+\sqrt{3}}{4\sqrt{2}},
\frac{3-\sqrt{3}}{4\sqrt{2}},\frac{1-\sqrt{3}}{4\sqrt{2}}\right]
\approx[0.4830,\,0.8365,\,0.2241,\,-0.1294],
\qquad (1)$$

stated in the code so the file needs no external table. The high-pass
comes from $h$ by quadrature mirror, $g_k=(-1)^k h_{L-1-k}$, which makes
the periodic one-level matrix orthogonal: rows are shifts by two of
$h$ and $g$, mutually orthogonal for these QMF pairs. Orthogonality is
what licenses the inverse as a transpose — exact reconstruction to
$8.88\times10^{-16}$ over three levels in the demo — and energy
conservation $\|c\|^2=\|x\|^2$ at every level.

### Multilevel and packet layouts

Multilevel DWT layout is $[a_L, d_L, \ldots, d_1]$: recurse on $a$ only.
Packet layout splits every band, so at depth $d$ the output concatenates
$2^d$ bands of length $n/2^d$ in reading order; total length stays $n$
and energy is preserved because every split is orthogonal.

### Denoising

White noise of standard deviation $\sigma$ spreads evenly over all
detail coefficients, while signal detail is sparse. Estimate $\sigma$
from the finest band by $\hat\sigma=\mathrm{median}|d_1|/0.6745$ (the
median absolute deviation normalised for Gaussians; most finest details
are noise) and soft-threshold every detail coefficient at
$\lambda=\hat\sigma\sqrt{2\log n}$:

$$
\hat{c}=\mathrm{sign}(c)\max(|c|-\lambda,\,0).
\qquad (2)$$

The universal threshold is the largest maximum of $n$ standard normals
with high probability, so pure-noise bands are zeroed wholesale. In the
demo this halves the mean squared error (0.0439→0.0228) without touching
the approximation band.

### Continuous wavelet transform

With a Morlet wavelet $\psi(t)=\pi^{-1/4}e^{i\omega_0 t}e^{-t^2/2}$,
$\omega_0=6$,

$$
W(s,\tau)=\frac{1}{\sqrt{s}}\sum_u x_u\,
\overline{\psi\!\left(\frac{u-\tau}{s}\right)},
\qquad (3)$$

computed by periodic correlation. A tone of angular frequency $\omega$
maximises $|W|$ near $s=\omega_0/\omega$ (15.3 for a period-16 tone;
measured 15.1 on the geometric scale grid), and an impulse peaks at its
own location in every scale row — the localisation the demo asserts.

## Code walkthrough

### Published filters and quadrature mirror

```python
        root3 = np.sqrt(3.0)
        denom = 4.0 * np.sqrt(2.0)
        low = np.array(
```

followed in the file by the four coefficients of (1). Computing them
from $\sqrt{3}$ rather than typing decimals means the orthonormality the
inverse relies on holds to machine precision, not to printed precision.

### One-level matrix and its transpose inverse

```python
    for row in range(half):
        for tap, coef in enumerate(low):
            matrix[row, (2 * row + tap) % n] += coef
```

Rows are the filters shifted by two, wrapped periodically. The modulo is
load-bearing: without it the last rows fall off the end and the matrix
stops being orthogonal, which silently breaks perfect reconstruction at
the boundaries first.

### Soft thresholding

```python
    kept = coeffs.copy()
    kept[half:] = _soft_threshold(coeffs[half:], threshold)
```

Everything after the first half is detail at some level (layout above),
so one slice thresholds all bands; the approximation coefficients are
never touched, which is why the step's height survives denoising intact.

### Morlet correlation

```python
        psi = np.pi**-0.25 * np.exp(1j * omega0 * t) * np.exp(-0.5 * t**2)
        kernel = np.conj(psi[::-1]) / np.sqrt(scale)
```

The $1j$ (not $0.5j$) sets the carrier frequency: with the wrong factor
the measured peak scale halves, which the demo's 15.1-versus-15.3 check
exists to catch. Reversal plus conjugation turns convolution into the
correlation (3).

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `haar` / `daubechies` (1 level) | $O(n)$ | $O(n)$ coefficients |
| `dwt` (`levels` $L$) | $O(n)$ total, geometric series | $O(n)$ |
| `wavelet_packet` depth $d$ | $O(n)$ | $O(n)$ |
| `denoising` | $O(n)$ | $O(n)$ |
| `cwt` ($S$ scales) | $O(S\,n^2)$ naive convolution here | $O(Sn)$ |

The DWT is linear because each level halves the working length; the CWT
as written correlates a length-$n$ kernel at $n$ shifts per scale and is
the quadratic outlier — acceptable at demo sizes, the first thing to
replace with an FFT convolution at scale.

## Failure modes

1. **Periodic boundary artefacts.** The orthogonality that makes the
   transpose an exact inverse requires periodic extension; a signal whose
   ends differ creates a spurious large detail coefficient at the seam.
   Reflect extension would soften this but break exact orthogonality.
2. **Length divisibility.** Multilevel and packet transforms require
   $n$ divisible by $2^L$ ($2^d$); this file raises instead of padding,
   because padding changes coefficients near the boundary.
3. **Haar on smooth signals.** Haar has one vanishing moment: a linear
   ramp produces detail at every scale, wasting coefficients db2 spends
   on smoothness. The demo's constant-signal check (zero Haar detail)
   holds only because constants are exactly in Haar's null space.
4. **Threshold kills real small detail.** Universal thresholding at
   $\sqrt{2\log n}$ also removes genuine detail below $\lambda$; faint
   texture in noise is traded for a clean background, measurably
   (mean squared error halves) but not free.
5. **CWT scale sampling.** Peak scale is only as precise as the geometric
   grid; with ratio $\sqrt{2}$ steps the answer is quantised to one
   octave, which the 15.1/15.3 agreement reflects rather than hides.

## Applications

Wavelet denoising remains the baseline for audio clicks, seismic traces,
and ECG artefact removal where the signal is sparse in scale. Packet
decompositions drive texture features and fault diagnosis bands. The CWT
localises transient chirps (bat echolocation, gravitational-wave
chirps rendered as scalograms) in a way no single-window STFT can,
because its window length follows the scale being measured.

## References

- Daubechies, I. (1988), *Orthonormal bases of compactly supported
  wavelets*. The four-tap filters in (1).
- Mallat, S. (1989), *A theory for multiresolution signal decomposition:
  the wavelet representation*. The filter-bank recursion.
- Donoho, D. L. and Johnstone, I. M. (1994), *Ideal spatial adaptation by
  wavelet shrinkage*. Universal thresholding and the MAD estimate.
- Torrence, C. and Compo, G. P. (1998), *A practical guide to wavelet
  analysis*. Morlet CWT usage and its failure modes.
