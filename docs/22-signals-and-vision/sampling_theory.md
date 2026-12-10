# Sampling theory — Nyquist, aliasing, anti-aliasing, resampling

`sampling_theory.py` · Signals & vision · Tier 3 · 5 variants

## Intuition

A 30 Hz tone sampled at 100 Hz and decimated by 4 (new rate 25 Hz)
reappears at exactly 5.0 Hz: naive decimation produces a confident,
completely wrong tone. With the anti-aliasing prefilter the same tone's
interior energy ratio falls to $7.76\times10^{-9}$ of the aliased
version, while a 5 Hz tone below the new Nyquist limit passes with
maximum interior error $1.51\times10^{-3}$. FFT resampling of a
bin-centred tone by $3/2$ is exact to $6.00\times10^{-15}$. Sampling
theory in one paragraph: spectra replicate every $f_s$, anything above
$f_s/2$ folds back disguised as a lower frequency, and the only defence
is removing it *before* the rate drops.

## Variants

| Variant | Returns | Formula | Demo check |
|:--|:--|:--|:--|
| `nyquist` | scalar rate | $2f_{\max}$ | 30 Hz → 60.0 Hz |
| `downsampling` | `x[::q]` | decimate | 30 Hz at 25 Hz → peak 5.0 Hz |
| `upsampling` | zero-stuffed | insert $q-1$ zeros | length $\times q$, samples kept |
| `anti_aliasing` | prefiltered | FIR at $f_s/(2q)$ | energy ratio $7.76\times10^{-9}$ |
| `resampling` | FFT rational $p/q$ | truncate/pad | max err $6.00\times10^{-15}$ |

`downsampling` and `upsampling` are the raw operations with no spectral
hygiene; `anti_aliasing` is downsampling done responsibly;
`resampling` changes rate by a rational factor in the frequency domain
rather than by integer decimation.

## Derivation

### Nyquist rate

Sampling a band-limited signal at rate $f_s$ replicates its spectrum at
every multiple of $f_s$. Replicas overlap (alias) unless

$$
f_s\ge 2f_{\max},
\qquad (1)$$

the Nyquist rate. At equality the folding is exact at a single
frequency and phase information at $f_{\max}$ is fragile; practice
keeps a guard band, which is why the anti-alias filter below cuts off
at $f_s/(2q)$ with a transition band rather than at the new Nyquist
frequency itself.

### Aliasing arithmetic

A tone at $f$ sampled at $f_s'$ appears at

$$
f_{\mathrm{alias}}=\big|\,((f\bmod f_s')-f_s'/2)\,\big|
\ \text{folded into }[0,f_s'/2],
\qquad (2)$$

concretely $30\bmod25=5$ in the demo. The folded tone is
indistinguishable from a genuine 5 Hz tone in the decimated samples —
no post-filter can separate them, because they are the same samples.

### Windowed-sinc anti-alias filter

The prefilter is a Hamming-windowed sinc with cutoff $f_c=f_s/(2q)$
(12.5 Hz in the demo), unit DC gain:

$$
h_j=\frac{2f_c}{f_s}\,\mathrm{sinc}\!\left(\frac{2f_c j}{f_s}\right)w_j,
\qquad
\sum_j h_j=1.
\qquad (3)$$

Decimation after (3) removes everything that would fold. The 129-tap
filter has transients at both ends, which is why the demo compares
*interior* energy (samples 20–80 of 100): ratio $7.76\times10^{-9}$ for
the rejected 30 Hz tone, and passband error $1.51\times10^{-3}$ for the
kept 5 Hz tone.

### Zero-stuffing and FFT resampling

Upsampling by $q$ inserts zeros, creating $q-1$ spectral images of the
original spectrum — correctable by the same low-pass idea, and the
operation `resampling` performs cleanly in the frequency domain:
truncate or zero-pad the DFT, splitting the Nyquist bin when the length
parity changes, and invert. For a periodic bin-centred tone this is
exact (measured $6.00\times10^{-15}$); for non-periodic signals the
assumed wrap-around rings at the ends.

## Code walkthrough

### Alias folding

```python
    folded = freq % fs_new
    if folded > fs_new / 2.0:
        folded = fs_new - folded
    return float(folded)
```

Equation (2): first reduce modulo the new rate, then reflect the upper
half. Reflection is the step most often forgotten, turning a 20 Hz tone
at 25 Hz sampling into a reported 20 Hz instead of the correct 5 Hz.

### Windowed-sinc design

```python
    kernel = (2.0 * cutoff / fs) * np.sinc(2.0 * cutoff * idx / fs) * hamming
    return kernel / kernel.sum()
```

Equation (3): `np.sinc` is $\sin(\pi x)/(\pi x)$, so the argument carries
the factor 2 that converts cycles to the sinc convention. Normalising
by the sum forces exactly unit DC gain, so a passed tone keeps its
amplitude and the passband error stays at $1.51\times10^{-3}$ rather
than drifting with tap count.

### FFT resampler Nyquist handling

```python
        if n_in % 2 == 0:
            mid = spectrum[keep]
            out_spec[keep] += mid / 2.0
            out_spec[n_out - keep] += mid / 2.0
```

Splitting the real Nyquist bin in half between positive and negative
frequencies conserves energy when parity changes; assigning it whole
to one side doubles that bin's contribution and is the standard silent
bug. The measured $6.00\times10^{-15}$ error certifies this path exists.

### Zero-stuff upsampling

```python
            out = np.zeros(arr.size * self.factor)
            out[:: self.factor] = arr
            return out
```

The zeros are the point, not a placeholder: they are what creates the
spectral images a subsequent interpolation filter must remove.

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `nyquist`, `alias_frequency` | $O(1)$ | $O(1)$ |
| `downsampling` / `upsampling` | $O(n)$ / $O(nq)$ | output size |
| `anti_aliasing` | $O(n\cdot\text{taps})$ naive + $O(n)$ | $O(\text{taps})$ |
| `resampling` | $O(n\log n)$ FFT pair | $O(n)$ |

The naive FIR convolution is quadratic in tap count only through the
per-sample loop over taps; an FFT convolution would fix long filters
but dominates nothing at demo sizes.

## Failure modes

1. **Filtering after decimation is useless.** Once 30 Hz has folded to
   5 Hz it is sample-identical to a true 5 Hz tone; the prefilter must
   precede the rate drop, which is the variant's whole design.
2. **FFT resampling assumes periodicity.** A signal whose ends do not
   match rings across the whole resampled output; the demo's bin-centred
   tone is periodic by construction and flatters the method. Non-periodic
   work needs windowed-sinc interpolation at arbitrary positions.
3. **Cutoff at exactly Nyquist.** (3) places the transition band across
   $f_s/(2q)$; energy just below the new Nyquist rate is attenuated by
   the Hamming window's roll-off, so "kept" tones near the edge shrink.
4. **Edge transients.** The 129-tap FIR corrupts roughly 64 samples at
   each end with replicated-edge filtering; energy comparisons that
   include the ends measure the filter's edges, not its stopband.
5. **Equality at Nyquist is degenerate.** A tone at exactly $f_s/2$
   samples to alternating $\pm A$ with phase information lost; (1)
   states the bound, not a safe operating point.

## Applications

Anti-aliased decimation is the front end of every audio pipeline,
software radio, and image pyramid (`sift.py`'s octave blur is the same
idea). Rational FFT resampling suits periodic laboratory signals and
spectral work where the DFT grid is the object of study. The alias
formula (2) is the diagnostic for the classic bug of a mysterious tone
at $f_s' - f$ reappearing after a rate change.

## References

- Shannon, C. E. (1949), *Communication in the presence of noise*. The
  sampling theorem in (1).
- Nyquist, H. (1928), *Certain topics in telegraph transmission theory*.
  The original bandwidth–rate relation.
- Oppenheim, A. V. and Schafer, R. W. (2010), *Discrete-Time Signal
  Processing*. Decimation, interpolation, and windowed-sinc design.
