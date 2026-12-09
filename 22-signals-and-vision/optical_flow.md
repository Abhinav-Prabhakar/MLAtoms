# Optical flow — Lucas-Kanade, pyramidal LK, Horn-Schunck, Farneback

`optical_flow.py` · Signals & vision · Tier 3 · 4 variants

## Intuition

On a smoothed random texture translated by a planted $(u,v)=(2,-1)$
pixels, the median interior errors are: Lucas-Kanade 0.3582 px,
pyramidal LK 0.1369 px, Horn-Schunck 0.4869 px, and the simplified
Farneback 0.3357 px (its mean error, 0.6925 px, exposes singular-patch
outliers the median hides). Pyramidal refinement improves on one-shot LK
by a factor of 2.6 because it linearises a 2.24 px displacement that the
single-scale Taylor expansion can only approximate. Zero motion returns
a median flow below 0.05 px for every variant, so none of them invents
motion in a still scene at this tolerance.

All four variants solve the same constraint — brightness constancy,
$I_2(\mathbf{x}+\mathbf{d})\approx I_1(\mathbf{x})$ — with different
regularisers for the underdetermined points: a local window (LK), a
pyramid (pyramidal LK), global smoothness (Horn-Schunck), or a local
polynomial signal model (Farneback). Flow is reported as
$(u,v)$ = (column, row) displacement from frame 1 to frame 2, and the
planted translation is recovered with the sign convention that a feature
moving right by 2 and up by 1 yields $(2,-1)$.

## Variants

| Variant | Regulariser | Iterations | Median err (demo) |
|:--|:--|:--|:--|
| `lucas_kanade` | window structure tensor | 1 | 0.3582 px |
| `pyramidal_lk` | window + coarse-to-fine warp | 2 warps/level | 0.1369 px |
| `horn_schunck` | global smoothness $\alpha$ | 300 sweeps | 0.4869 px |
| `farneback` | polynomial expansion, averaged | 1 shot (clipped) | 0.3357 px |

`lucas_kanade` trusts a window; `pyramidal_lk` trusts the same window at
reduced resolution where large motion looks small; `horn_schunck`
distrusts windows entirely and fills ambiguous regions by diffusion;
`farneback` (simplified, see below) fits a quadratic signal model per
pixel and reads displacement off the coefficient difference.

## Derivation

### Brightness constancy

Linearising $I_2(\mathbf{x}+\mathbf{d})$ about $\mathbf{x}$,

$$
I_x u+I_y v+I_t=0,
\qquad I_t=I_2-I_1,
\qquad (1)$$

one equation per pixel for two unknowns — the aperture problem. Every
variant is a way of supplying the missing equations.

### Lucas-Kanade normal equations

Over a window $W$, least squares on (1) gives the structure tensor
system

$$
\begin{bmatrix}S_{xx}&S_{xy}\\S_{xy}&S_{yy}\end{bmatrix}
\begin{bmatrix}u\\v\end{bmatrix}
=-
\begin{bmatrix}S_{xt}\\S_{yt}\end{bmatrix},
\qquad
S_{xx}=\sum_W I_x^2,\ \text{etc.}
\qquad (2)$$

solved here with a ridge $\lambda I$ added to the diagonal; the ridge
sets the minimum-norm answer exactly where the window is an edge (one
eigenvalue near zero). Window sums use integral images.

### Pyramidal Lucas-Kanade

At the coarsest level the displacement is a fraction of a pixel, where
(1) is accurate. Upsampling the flow (vectors scaled by the size ratio)
and warping frame 2 to frame 1 turns the remaining motion into a small
residual solved by (2) again:

$$
\mathbf{d}\leftarrow\mathbf{d}+
\mathrm{LK}\big(I_1,\ I_2(\mathbf{x}+\mathbf{d})\big).
\qquad (3)$$

Motion of 2.24 px becomes subpixel at any level shrunk by $\ge4\times$;
the demo's 3 levels take the median error from 0.3582 to 0.1369 px.

### Horn-Schunck

Minimise $\iint [(1)]^2+\alpha^2(\|\nabla u\|^2+\|\nabla v\|^2)$ by
Gauss-Seidel-style sweeps. Each sweep projects the neighbour average
$(\bar u,\bar v)$ onto the constraint plane:

$$
u=\bar{u}-\frac{I_x\big(I_x\bar{u}+I_y\bar{v}+I_t\big)}
{\alpha^2+I_x^2+I_y^2},
\qquad (4)$$

and similarly for $v$. Smoothness propagates information from textured
to flat regions at diffusion speed — 300 sweeps on $48\times48$ in the
demo, median error 0.4869 px, worst of the four here because the planted
motion is uniform and windows already see enough texture.

### Farneback (simplified)

Fit a quadratic $f(\mathbf{x})=c+\mathbf{b}^\top\mathbf{x}+
\mathbf{x}^\top A\mathbf{x}$ by least squares over a window in each
frame. If frame 2 is frame 1 displaced by $\mathbf{d}$, then
$\mathbf{b}_2-\mathbf{b}_1=-2A\mathbf{d}$, so with
$A_{\mathrm{avg}}=(A_1+A_2)/2$ neighbourhood-averaged,

$$
A_{\mathrm{avg}}\,\mathbf{d}=-\frac{\mathbf{b}_2-\mathbf{b}_1}{2}.
\qquad (5)$$

The implementation is deliberately one-shot: no pyramid (displacements
beyond the polynomial window are out of scope), and each update is
clipped to 5 px so near-singular $A_{\mathrm{avg}}$ patches cannot
explode — without the clip, single outliers reach hundreds of pixels
(mean error on the demo rises from 0.69 to over 1.5 px) while the median
barely moves. The original Farneback (2003) adds a pyramid,
Gaussian-weighted polynomial fits, and analytic coefficient shifting
between iterations; none of that is claimed here.

## Code walkthrough

### LK normal equations

```python
    u = (-(d * sxt) + sxy * syt) / det
    v = (sxy * sxt - a * syt) / det
    return np.stack([u, v], axis=2)
```

Equation (2) solved by Cramer's rule on the ridged tensor. The flat
 $|\det|<10^{-18}$ guard is not cosmetic: in textureless windows both
eigenvalues vanish and the ridge alone decides the answer, which is the
intended minimum-norm behaviour.

### Warp-and-refine step

```python
        for _ in range(warp_iterations):
            warped = warp(pyr2[level], flow)
            delta = lucas_kanade(pyr1[level], warped, window, ridge)
            flow = flow + delta
```

Equation (3): after warping, the residual motion is small enough for
(1) to hold, which is the entire pyramidal argument in three lines.

### Horn-Schunck projection

```python
        residual = ix * ubar + iy * vbar + it
        u = ubar - ix * residual / denom
        v = vbar - iy * residual / denom
```

Equation (4): the neighbour average is projected along
$(I_x,I_y)$ onto the constraint line $I_xu+I_yv+I_t=0$; the component
perpendicular to the gradient is left untouched, which is exactly the
aperture warning made operational.

### Farneback coefficient solve

```python
        du = (a22 * dbx - a12 * dby) / det
        dv = (-a12 * dbx + a11 * dby) / det
        delta = np.stack([du, dv], axis=2)
```

Equation (5) with $A_{12}$ the averaged cross term (the quadratic basis
stores $c_{xy}=2A_{12}$, hence the factor in the averaging above).
Clipping follows immediately in the file.

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `lucas_kanade` | $O(HW)$ integral-image sums | $O(HW)$ maps |
| `pyramidal_lk` | $O(HW\cdot\text{levels}\cdot\text{warps})$ | pyramid $O(HW)$ |
| `horn_schunck` | $O(T\,HW)$, $T$ sweeps | $O(HW)$ |
| `farneback` | $O(P^2HW)$ poly fits, $P$ window | $O(HW)$ coeff maps |

Horn-Schunck is the only variant whose cost is a free parameter times
pixels with a large constant (300 sweeps); Farneback's polynomial fits
cost $P^2$ per pixel before the solve.

## Failure modes

1. **Aperture problem.** A translating barber pole or a single straight
   edge constrains only the gradient-parallel component. LK's ridge
   returns the minimum-norm (normal-only) flow; Horn-Schunck invents
   tangential flow by diffusion. Neither can recover tangential motion
   from brightness alone — the demo's random texture has none of this
   ambiguity, which is why errors are subpixel here.
2. **Brightness violations.** Occlusion, illumination change, or
   specularities break (1) directly; the estimates above are
   best-case numbers for a shading-constant synthetic pair.
3. **Large displacement in `farneback`.** One shot assumes
   $|\mathbf{d}|$ within the polynomial window's trustworthy radius;
   beyond it, (5) extrapolates a quadratic that no longer models the
   signal. The clip bounds the damage, not the error.
4. **Horn-Schunck diffusion speed.** Information crosses flat regions
   one pixel per sweep; 300 sweeps cannot fill a 48 px frame from its
   textured border inward, only smooth what local constraints say.
5. **Pyramid aliasing.** Halving by block mean is a crude anti-alias
   filter; fine texture at coarse levels aliases into spurious motion
   that finer levels must then undo.

## Applications

LK tracking (pyramidal in practice) is the workhorse for feature-point
tracking in visual odometry and camera stabilisation. Horn-Schunck is
the textbook global method still used where a dense, smooth field is
required (fluid-adjacent PIV-style problems, medical motion). Farneback
dense flow is the OpenCV default for background subtraction motion masks
and video summarisation — the full version, with pyramid and weighting,
not the one-shot simplification measured here.

## References

- Lucas, B. D. and Kanade, T. (1981), *An iterative image registration
  technique with an application to stereo vision*. Equations (1)–(2).
- Horn, B. K. P. and Schunck, B. G. (1981), *Determining optical flow*.
  The global smoothness formulation in (4).
- Farneback, G. (2003), *Two-frame motion estimation based on polynomial
  expansion*. Equation (5) and the full pyramidal method.
- Bouguet, J.-Y. (2001), *Pyramidal implementation of the affine Lucas
  Kanade feature tracker*. The coarse-to-fine scheme in (3).
