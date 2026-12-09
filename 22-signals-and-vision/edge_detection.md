# Edge detection — Sobel, Prewitt, Scharr, Canny, Laplacian, NMS

`edge_detection.py` · Signals & vision · Tier 2 · 6 variants

## Intuition

On a $32\times32$ step with the boundary between columns 15 and 16, all
three gradient operators peak at column 15, the Sobel peak magnitude is
exactly 4.0, the Laplacian changes sign between columns 15 and 16, and
the Canny map occupies exactly columns 15–16 as a single 8-connected
component. Those five numbers are the whole contract: locate the edge to
within one pixel, never hallucinate structure away from it, and keep the
edge connected. The raw operators differ only in their smoothing weights
and hence their response scale; Canny adds thinning and hysteresis on
top of Sobel to enforce the connectivity contract.

## Variants

| Variant | Returns | Kernel idea | Scale |
|:--|:--|:--|:--|
| `sobel` | magnitude | derivative $\times$ $[1,2,1]$ | peak 4.0 on the demo step |
| `prewitt` | magnitude | derivative $\times$ $[1,1,1]$ smooth | peak 3.0 |
| `scharr` | magnitude | derivative $\times$ $[3,10,3]$ smooth | peak 16.0 |
| `laplacian` | signed response | second derivative | zero crossing at the edge |
| `nms` | Sobel magnitude, thinned | sector suppression | ridges 1–2 px wide |
| `canny` | 0/1 map | blur + Sobel + NMS + hysteresis | connected thin edges |

Kernels are raw and unnormalised, stated in code: Sobel, Prewitt and
Scharr magnitudes are therefore not comparable across variants without
dividing by their kernel sums. `nms` exposes the thinning stage alone;
`canny` composes all stages.

## Derivation

### Gradient operators

Each operator is a separable product of a smoothing differentiator and a
derivative along one axis, e.g. Sobel $G_x$ with kernel
$[[1,0,-1],[2,0,-2],[1,0,-1]]$ acting by convolution. Magnitude and
orientation are

$$
M=\sqrt{G_x^2+G_y^2},
\qquad
\theta=\arctan2(G_y,G_x)\bmod 180^\circ.
\qquad (1)$$

On the demo step (0 left of the boundary, 1 right), the Sobel response
at columns 15–16 is the column sum $1+2+1=4$ times the unit step, hence
exactly 4.0; Prewitt's column sum is 3; Scharr's is 16. Scharr's
$[3,10,3]$ weights approximate the derivative more accurately in the
frequency response, at the cost of that larger scale.

### Laplacian

The 4-neighbour Laplacian kernel $[[0,1,0],[1,-4,1],[0,1,0]]$
approximates $\nabla^2 I$. Across a step it is positive on the dark side
and negative on the bright side, crossing zero at the edge itself —
measured here as opposite signs at columns 15 and 16, both with
magnitude above 0.5. Zero crossings localise edges to subpixel positions
in principle; in practice noise makes the raw Laplacian unusable alone.

### Non-maximum suppression

Quantise $\theta$ to sectors $\{0^\circ,45^\circ,90^\circ,135^\circ\}$ and
keep a pixel only if its magnitude is at least both neighbours along the
sector direction. A step's magnitude profile is a plateau two pixels
wide; NMS with the $\ge$ rule keeps the plateau (both pixels are local
maxima along the gradient), and the Gaussian blur inside Canny breaks
the tie toward the nearer column. On a crafted ridge (centre column 9,
flanks 3) only the centre survives, as asserted.

### Hysteresis

Seeds are pixels with $M\ge T_{\mathrm{high}}$; candidates with
$M\ge T_{\mathrm{low}}$ survive iff 8-connected through candidates to a
seed:

$$
\mathrm{keep}(p)=
\begin{cases}
1 & M_p\ge T_{\mathrm{high}},\\
1 & M_p\ge T_{\mathrm{low}}\ \text{and connected to a seed},\\
0 & \text{otherwise}.
\end{cases}
\qquad (2)$$

The demo invariant is exact: a weak chain of value 2 bridging to a seed
of 10 survives whole, an isolated weak pixel of value 2 does not. Flood
fill from seeds, not thresholding, is what guarantees connectivity.

## Code walkthrough

### Sector suppression

```python
    neighbours = {
        0: (mag[1:-1, :-2], mag[1:-1, 2:]),
        1: (mag[:-2, 2:], mag[2:, :-2]),
        2: (mag[:-2, 1:-1], mag[2:, 1:-1]),
        3: (mag[:-2, :-2], mag[2:, 2:]),
    }
```

Offsets are along the gradient direction (perpendicular to the edge):
sector 0 compares left/right neighbours. Comparing across the edge
instead is the classic sign error — it thins along the edge and leaves
the ridge fat.

### Hysteresis flood fill

```python
    stack = [tuple(p) for p in np.argwhere(strong)]
    rows, cols = mag.shape
    while stack:
        r, c = stack.pop()
```

Equation (2) as a depth-first flood: weak pixels are admitted only from
the stack, which starts at seeds, so connectivity-through-weak-pixels is
enforced by construction rather than by a post-hoc component filter.

### Canny composition

```python
    blurred = gaussian_blur(arr, sigma)
    mag, ang = magnitude_angle(blurred, "sobel")
    thinned = non_max_suppression(mag, ang)
    return hysteresis(thinned, low, high)
```

The order — blur, differentiate, thin, threshold — is Canny's argument:
smoothing trades localisation for noise immunity before any hard
decision is taken. Thresholds apply to the *thinned* magnitude, so
`low`/`high` are in post-blur Sobel units for this implementation.

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| gradient operators | $O(HW)$ per kernel tap set ($3\times3$) | $O(HW)$ |
| `laplacian` | $O(HW)$ | $O(HW)$ |
| `nms` | $O(HW)$ | $O(HW)$ |
| `hysteresis` | $O(HW)$ worst case flood | $O(HW)$ stack worst |
| `canny` (total) | $O(HW)$ with small constants | several $O(HW)$ maps |

Everything is linear in pixels; the only superlinear risk is the
hysteresis stack on pathological weak regions, bounded by the image size.

## Failure modes

1. **Thresholds are in raw kernel units.** Sobel peaks at 4.0 on a unit
   step where Scharr peaks at 16.0; a fixed `high` that works for one
   operator silently changes meaning for another. Normalise or
   recalibrate per operator.
2. **Plateau edges stay two pixels wide.** On an ideal step the
   magnitude profile is flat-topped and the $\ge$ rule keeps both
   columns (measured: Canny occupies 15 and 16). Strict comparison would
   keep neither; subpixel localisation needs interpolation, not done here.
3. **Blur shifts corners.** Gaussian smoothing rounds corners and can
   disconnect junctions at high $\sigma$; hysteresis then drops the
   weaker branch entirely because no seed survives past the corner.
4. **Laplacian noise amplification.** Second derivatives amplify pixel
   noise by construction; the signed response is a localisation device,
   not a detector, and needs smoothing it does not include.
5. **Hysteresis connects what it should not.** A weak bridge to a strong
   seed is kept however long it is — textured regions connected to a
   true edge become false edge extensions. That is the price of the
   connectivity guarantee, stated in (2).

## Applications

Canny edges feed contour extraction, lane detection, and feature
matching pipelines where connectedness matters more than subpixel
accuracy. Sobel/Prewitt/Scharr magnitudes are the gradient stage inside
HOG (`image_features.py`) and inside SIFT orientation assignment
(`sift.py`). The Laplacian zero crossing underlies scale-space blob
detection (difference-of-Gaussians in `sift.py` is its band-pass cousin).

## References

- Canny, J. (1986), *A computational approach to edge detection*. The
  pipeline and hysteresis in (2).
- Sobel, I. and Feldman, G. (1968), *A 3x3 isotropic gradient operator
  for image processing*. The operator and its smoothing rationale.
- Scharr, H. (2000), *Optimal operators in digital image processing*.
  The $[3,10,3]$ weights.
- Marr, D. and Hildreth, E. (1980), *Theory of edge detection*. Laplacian
  zero crossings and scale.
