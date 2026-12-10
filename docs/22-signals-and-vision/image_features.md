# Image descriptors — HOG, LBP, Gabor, colour histograms, Haralick

`image_features.py` · Signals & vision · Tier 2 · 5 variants

## Intuition

On a $32\times32$ vertical step edge, the central HOG block peaks in
orientation bin 0 (gradient pointing right); on the transposed horizontal
edge it peaks in bin 4 of 9 (90 degrees) — the descriptor reads the edge
orientation off correctly with no training. A constant image puts all
LBP mass in bin 8 and Haralick energy at exactly 1.000000000 with entropy
0. Gabor means peak at angle index 0 for vertical-period stripes and
index 2 ($\pi/2$) for horizontal-period stripes. A pure red field puts
histogram mass 1.0 in the top red bin. Checkerboard contrast (112.500)
exceeds a smooth ramp's (0.363) by two orders of magnitude. Every
descriptor here is a histogram of something local, and each demo number
above is that histogram landing exactly where the planted structure says
it should.

## Variants

| Variant | Input | Output | Invariance bought |
|:--|:--|:--|:--|
| `hog` | gray `[0,1]` | flat vector | local contrast (block norm) |
| `lbp` | gray | `(10,)` | monotonic gray changes |
| `gabor` | gray `[0,1]` | `(n_freq*n_ang,)` | oriented texture energy |
| `color_hist` | `(H,W,3)` `[0,1]` | `(3*n_bins,)` | position of colour masses |
| `haralick` | gray `[0,1]` | `(6,)` | second-order gray statistics |

`hog` summarises edge orientation per cell, block-normalised. `lbp`
thresholds neighbours against the centre pixel, invariant to any
monotonic remapping of grey levels. `gabor` measures oriented
frequency energy with a bank of complex kernels. `color_hist` keeps only
per-channel marginals — joint colour correlations are discarded
deliberately and stated. `haralick` keeps six statistics of the grey-
level co-occurrence matrix averaged over four directions.

## Derivation

### HOG

Gradients $(g_x,g_y)$ vote with weight $\|g\|$ into unsigned orientation
bins on $[0,180)$ per cell; blocks of $2\times2$ cells are normalised,

$$
\hat{v}=\frac{v}{\sqrt{\|v\|^2+\epsilon}},
\qquad (1)$$

with $\epsilon=10^{-12}$ here. A vertical step has gradient along $x$,
hence bin 0 (or bin 8 at the wrap); a horizontal step along $y$, hence
the middle bin 4 of 9. Block normalisation makes the descriptor respond
to *relative* orientation structure, not absolute contrast.

### LBP

For centre pixel $c$ and eight neighbours $p_i$, bits
$b_i=\mathbf{1}[p_i\ge c]$ form a code. Uniform patterns (at most two
$0\!\to\!1$ transitions around the ring) are binned by popcount (0–8);
all others share bin 9. A constant neighbourhood has all bits 1,
popcount 8, zero transitions — bin 8 with mass 1.0, as measured.

### Gabor bank

A Gabor kernel is a Gaussian-windowed complex sinusoid along a rotated
axis,

$$
G(x,y)=e^{-(x'^2+\gamma^2 y'^2)/(2\sigma^2)}\,
e^{2\pi i f x'},
\qquad (2)$$

$x'=x\cos\theta+y\sin\theta$. The descriptor keeps the mean magnitude
of each filter's response; a stripe pattern of period $1/f$ varying
along $x$ maximises the $\theta=0$ filters, transposed stripes the
$\theta=\pi/2$ ones — angle indices 0 and 2 of 4 in the demo.

### Colour histogram

Per channel $c$ and bin $b$, $h_{c,b}$ is the normalised count of pixels
with values in bin $b$, concatenated over channels. Marginals ignore
correlations between channels (a purple pixel and a mixture of red and
blue pixels with the same marginals are indistinguishable), which is
both the descriptor's weakness and its robustness.

### Haralick features

Quantise grey levels to $L$ levels, count co-occurrences at distance 1
in four directions, symmetrise and average into a GLCM $P_{ij}$. Six
statistics are kept: contrast $\sum (i-j)^2P_{ij}$, correlation,
energy $\sqrt{\sum P_{ij}^2}$, homogeneity $\sum P_{ij}/(1+(i-j)^2)$,
entropy $-\sum P_{ij}\log P_{ij}$, and dissimilarity
$\sum|i-j|P_{ij}$, i.e.

$$
\mathrm{contrast}=\sum_{i,j}(i-j)^2P_{ij},
\qquad
\mathrm{energy}=\sqrt{\sum_{i,j}P_{ij}^2}.
\qquad (3)$$

A constant image concentrates $P$ on one diagonal cell: energy 1,
entropy 0, contrast 0. The checkerboard spreads $P$ to off-diagonal
corners, hence contrast 112.500 against the ramp's 0.363.

## Code walkthrough

### HOG cell voting

```python
            cells[r, c] = np.bincount(block_bin.ravel(),
                                      weights=block_mag.ravel(),
                                      minlength=n_bins)
```

Magnitude-weighted voting via `bincount` is the whole cell accumulator;
the non-obvious part is that `bin_index` is computed once for the whole
image and sliced per cell, so orientation wrap (`% 180`) happens in
exactly one place.

### LBP transitions

```python
    transitions = np.sum(bits_arr != np.roll(bits_arr, 1, axis=0), axis=0)
    popcount = np.sum(bits_arr, axis=0)
    bins = np.where(transitions <= 2, popcount, 9)
```

Uniformity is a property of the *circular* bit ring, hence `roll`: the
transition between the last and first neighbour counts. Linearising the
ring would misclassify patterns that wrap, silently inflating bin 9.

### Gabor kernel

```python
    xp = xx * np.cos(theta) + yy * np.sin(theta)
    yp = -xx * np.sin(theta) + yy * np.cos(theta)
    envelope = np.exp(-(xp**2 + (gamma * yp) ** 2) / (2.0 * sigma**2))
```

Equation (2): coordinates rotate, the carrier does not — the same
rotation applied to the axes generates every orientation from one
formula, and `gamma = 0.5` elongates the envelope across the stripes.

### GLCM pair extraction

```python
        r0, r1 = max(0, -dy), min(height, height - dy)
        c0, c1 = max(0, -dx), min(width, width - dx)
        first = quantised[r0:r1, c0:c1]
        second = quantised[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
```

Generic offset slicing handles the $(1,-1)$ direction without a special
case; slicing with a negative stop (`[:-1]` style) is the bug this
replaces, included here as a warning because it fails silently by
producing a one-column-wide pair array.

## Complexity

| Descriptor | Time | Memory |
|:--|:--|:--|
| `hog` | $O(HW)$ votes $+$ blocks | $O(\text{cells}\times\text{bins})$ |
| `lbp` | $O(HW)$ | $O(10)$ |
| `gabor` | $O(K H W S^2)$, $K$ filters, $S$ kernel | $O(HW)$ per filter |
| `color_hist` | $O(HW)$ | $O(3B)$ |
| `haralick` | $O(HW + L^2)$ | $O(L^2)$ GLCM |

Gabor dominates by the kernel area factor; at $15\times15$ kernels and
12 filters on $32\times32$ images the demo is still instant, but it is
the only variant whose cost grows quadratically in a parameter.

## Failure modes

1. **HOG cell size is a scale commitment.** Cells of 8 px cannot see
   structure finer than 8 px as orientation; they alias it into the
   dominant local gradient. There is no multiscale HOG here.
2. **LBP loses contrast magnitude.** Any monotonic grey remapping —
   including a near-flat noisy patch amplified to full range — gives
   identical codes. Uniform bin 8 collects both genuine flat regions
   and quantisation noise.
3. **Gabor frequency grid.** Stripes at a frequency between bank filters
   respond in two adjacent channels; the mean-magnitude summary also
   discards phase and position, so two textures with identical frequency
   content but different arrangement collide.
4. **Colour marginals collide.** Per-channel histograms cannot separate
   (red+blue) pixels from purple pixels with matched marginals; a joint
   histogram would cost $B^3$ bins instead of $3B$.
5. **Haralick quantisation.** Features depend on the grey-level count
   $L$ and on distance 1 only; correlation is defined as 0 for a constant
   image (the $0/0$ case), a convention stated here rather than derived.
6. **Border windows.** HOG requires dimensions divisible by the cell
   size and raises otherwise; LBP ignores a one-pixel border. Cropping
   to fit changes content, so the choice should be conscious.

## Applications

HOG powered pedestrian detection before learned features; it remains the
right tool for shape-from-orientation problems on small data. LBP is a
standard texture descriptor for face and material classification under
uncontrolled illumination. Gabor banks suit fingerprint and fabric
inspection. Colour marginals are the baseline for skin detection and
image retrieval by dominant colour. Haralick features appear in medical
texture grading where interpretability matters more than accuracy.

## References

- Dalal, N. and Triggs, B. (2005), *Histograms of oriented gradients for
  human detection*. The HOG construction in (1).
- Ojala, T., Pietikäinen, M. and Mäenpää, T. (2002), *Multiresolution
  gray-scale and rotation invariant texture classification with local
  binary patterns*. Uniform LBP.
- Gabor, D. (1946), *Theory of communication*. The kernels in (2).
- Haralick, R. M., Shanmugam, K. and Dinstein, I. (1973), *Textural
  features for image classification*. The GLCM in (3).
