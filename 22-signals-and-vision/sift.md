# SIFT — DoG keypoints, orientation and 128-d descriptors

`sift.py` · Signals & vision · Tier 3 · 4 variants

## Intuition

On a $96\times96$ smoothed-random image the pipeline finds 88 keypoints;
their descriptors all have unit norm to $10^{-9}$; orientation assignment
on a constant $30^\circ$ gradient field returns $35.0^\circ$ (the centre
of the peak bin, exactly as a histogram must); and under an integer
translation of $(5,7)$ pixels, six interior keypoints match their shifted
counterparts with a maximum descriptor distance of $4.60\times10^{-4}$.
That last number is the whole point of SIFT: the descriptor is
translation invariant by construction and rotation tolerant by design,
and here both are measured rather than asserted.

Scope, stated plainly: this is faithful-core toy SIFT. It has a real
Gaussian/DoG pyramid, 3×3×3 extrema, contrast and edge-ratio rejection,
histogram orientations, and Lowe's normalise–clamp–renormalise
descriptor. It has no subpixel extremum localisation, only one
orientation per keypoint (no secondary peaks), and nearest-neighbour
descriptor sampling instead of trilinear interpolation. The translation
number above is achieved *despite* those simplifications because integer
translations align the sampling grids; rotated or rescaled matches will
be worse, and the failure section says by how much to expect.

## Variants

| Variant | Returns | Content |
|:--|:--|:--|
| `dog` | list of `(H_o, W_o, 5)` stacks | DoG pyramid layers |
| `keypoint` | `(K, 5)` locs + `responses_` | `[row, col, sigma, octave, layer]` |
| `orientation` | `(K, 6)` | locs plus dominant angle (deg) |
| `descriptor` | `(K, 128)` (+ `oriented_`) | rotation-normalised histograms |

Stages share one pyramid in a single fit: `keypoint`, `orientation` and
`descriptor` calls recompute the same detections deterministically, and
the fitted attributes `keypoints_`, `oriented_`, `responses_` expose the
shared intermediate results regardless of variant.

## Derivation

### Gaussian and DoG pyramids

Each octave blurs successively with incremental
$\sigma_{\mathrm{inc}}=\sigma_0 k^i\sqrt{1-k^{-2}}$, $k=2^{1/s}$, giving
$s+3$ Gaussian layers ($s$ scales per octave) and $s+2$ DoG layers
$D_i=G_{i+1}-G_i$; the next octave downsamples layer $s$ by two. With the
defaults ($s=3$) the demo stacks are $(96,96,5)$, $(48,48,5)$, $(24,24,5)$.

### Extrema, contrast, edge rejection

A candidate is a strict extremum (ties allowed as $\ge/\le$ here) over
its $3\times3\times3$ neighbourhood in scale-space:

$$
|D(\mathbf{x})|>\mathrm{contrast},
\qquad
\frac{\mathrm{tr}(H)^2}{\det(H)}<
\frac{(r+1)^2}{r},
\qquad (1)$$

where $H$ is the $2\times2$ Hessian of the DoG layer at the candidate and
$r=10$ is Lowe's edge-ratio parameter (limit 12.1). The ratio test
rejects edge-like extrema (one large eigenvalue) in favour of blob-like
ones (comparable eigenvalues), at the cost of the subpixel refinement
Lowe applies next — omitted here, so locations are integer pixels in
their octave frame, scaled back by $2^{\mathrm{octave}}$.

### Orientation

Gradients in the candidate's octave layer vote into 36 bins over a
window of radius $4.5\sigma$, weighted by magnitude and a Gaussian of
$\sigma_w=1.5\sigma$. The histogram is smoothed twice with
$[\tfrac14,\tfrac12,\tfrac14]$, and the peak is refined parabolically:

$$
\theta=\left((p+\delta)\cdot10+5\right)\bmod 360,
\qquad
\delta=\frac{h_{p-1}-h_{p+1}}{2(h_{p-1}-2h_p+h_{p+1})}
\ \text{clipped to }[-1,1].
\qquad (2)$$

On the constant $30^\circ$ field the peak bin is centred at $35^\circ$
with zero neighbours, so $\delta=0$ and the answer is exactly 35.0 —
bin-width accuracy, honestly reported.

### Descriptor

Sample a $16\times16$ grid rotated by $-\theta$ with spacing
$\max(1,\sigma)$ in the layer frame; each sample votes its gradient
magnitude, Gaussian-weighted, into a $4\times4$ cell and an orientation
bin relative to $\theta$ (8 bins of $45^\circ$): 128 dimensions. Then
Lowe's steps: normalise, clamp entries above 0.2, renormalise. A
rotated image rotates both the sampling grid and the relative bins, so
the histogram is (up to resampling) unchanged; an integer translation
changes nothing at all in the interior, which is the measured
$4.60\times10^{-4}$.

## Code walkthrough

### Incremental pyramid blur

```python
        for level in range(1, scales + 3):
            sigma_incr = sigma0 * ratio**level * np.sqrt(1.0 - ratio**-2)
            layers.append(gaussian_blur(layers[-1], sigma_incr))
```

From $\sigma_i^2=\sigma_{i-1}^2+\sigma_{\mathrm{inc}}^2$: blurring the
previous layer by the increment reaches exactly $\sigma_0 k^i$ without
re-blurring the original. Blurring from scratch each time would drift
the effective scales and with them every reported $\sigma$.

### Scale-space extremum test

```python
                        window = dog[1 + dy : 1 + dy + height,
                                     1 + dx : 1 + dx + width, layer + dl]
                        is_max &= centre >= window
                        is_min &= centre <= window
```

One shifted slice per neighbour offset $(dl,dy,dx)$ over the 26
neighbours; the centre cell itself is skipped. Using $\ge/\le$ rather
than strict inequality keeps plateau extrema, at the price of possible
duplicate detections on perfectly flat-topped blobs — rare in Gaussian
pyramids, and the contrast test removes the flat cases.

### Edge-ratio rejection

```python
                det = dxx * dyy - dxy**2
                if det <= 0.0:
                    continue
                if (dxx + dyy) ** 2 / det >= ratio_limit:
                    continue
```

The Hessian is built from the four neighbours in the DoG layer; the
trace/determinant ratio bounds the eigenvalue ratio without an
eigendecomposition — the cheapest form of Lowe's curvature test.

### Descriptor voting

```python
            rel = (float(ang[sample_r, sample_c]) - float(orientation)) % 360.0
            bin_index = min(7, int(rel // 45.0))
```

Relative orientation is the rotation-normalising step: absolute angles
never enter the histogram. Sampling is nearest-neighbour, so a sample
crossing a cell or bin boundary between two views votes discretely
differently — the known accuracy cost of the stated simplification.

## Complexity

| Stage | Time | Memory |
|:--|:--|:--|
| pyramid | $O(HW)$ per octave, sum $O(HW)$ total | $O(HW\,L)$ stacks |
| extrema + Hessian | $O(26\,HW)$ | $O(HW)$ masks |
| orientation | $O(K\sigma^2)$ | $O(36)$ per point |
| descriptor | $O(K\cdot256)$ samples | $O(128)$ per point |

$K$ keypoints: 88 in the demo on $96\times96$. The pyramid dominates at
$O(HW)$ with a constant near $4/3$ from the octave sum; everything else
is per-keypoint and embarrassingly small.

## Failure modes

1. **No subpixel localisation.** Integer locations quantise matching:
   a true keypoint between pixels reports the nearer one, and under
   non-integer shifts descriptor distances grow accordingly. The demo
   uses integer shifts precisely where this is exact.
2. **Single orientation.** A keypoint at an X-junction has two dominant
   orientations; Lowe duplicates the point, this code keeps the larger
   peak only, so one of the two views fails to match.
3. **Nearest-neighbour sampling.** Trilinear interpolation in Lowe's
   original spreads each sample over neighbouring cells/bins, making
   descriptors continuous under small rotations/scales. Here a sample
   near a boundary flips bins discretely; distances under rotation are
   correspondingly lumpier than the translation number suggests.
4. **Contrast threshold is absolute.** On images scaled to $[0,1]$,
   $\mathrm{contrast}=0.01$ is a DoG-unit threshold; a low-contrast
   image yields few or no keypoints rather than rescaled ones.
5. **Octave sampling aliasing.** Downsampling by taking every second
   pixel of a heavily blurred layer is safe (the blur anti-aliases), but
   parity flips under odd translations shift higher-octave grids by half
   a coarse pixel, degrading those matches.
6. **Descriptor window vs borders.** Samples outside the image are
   skipped; keypoints within ~$8\sigma$ of a border get truncated,
   renormalised descriptors that weakly match their interior twins.

## Applications

SIFT descriptors remain the reference for wide-baseline image matching,
panorama stitching, and object recognition under scale/rotation change
where learned features are unavailable or unauditable. The DoG pyramid
and orientation machinery also underlie scale-space blob detection and
the gradient histograms in `image_features.py`.

## References

- Lowe, D. G. (2004), *Distinctive image features from scale-invariant
  features*. The pyramid, extrema tests (1), orientation (2), and
  descriptor normalisation.
- Mikolajczyk, K. and Schmid, C. (2005), *A performance evaluation of
  local descriptors*. Where the descriptor breaks (rotation/resampling
  sensitivity) as measured comparatively.
- Bay, H., Tuytelaars, T. and Van Gool, L. (2006), *SURF: sped up robust
  features*. The Hessian-ratio idea reused at speed.
