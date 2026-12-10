# Splines — B-splines, natural, P-splines, smoothing, tensor

`splines.py` · Linear models · Tier 2 · 7 variants

Cubic reproduction is exact to $3.1 \times 10^{-14}$ for the
truncated-power basis and $5.1 \times 10^{-15}$ for B-splines; the
natural cubic is exactly linear outside its boundary knots
(second differences 0.0); the $\lambda = 0$ smoothing spline
interpolates to 0.00e+00 while $\lambda = 1$ cuts roughness from
$1.58 \times 10^{6}$ to 1.227 at test RMSE 0.0474 to $\sin x$; the
cyclic fit's endpoint value and derivative gaps are 0.00e+00
(the derivative to four decimals); and the tensor product recovers
$\sin(\pi x_1 x_2)$ at RMSE 0.0148 against noise sd 0.05.

| Variant | Demo result |
|:--|:--|
| `natural_cubic` | exact linear tails (2nd diffs 0.0) |
| `b_spline` | cubic reproduction error $5.1\text{e-}15$ |
| `p_spline` | roughness 0.0253 vs 0.4379 unpenalised |
| `truncated_power` | cubic reproduction error $3.1\text{e-}14$ |
| `smoothing_spline` | interpolation 0.00e+00 at $\lambda = 0$ |
| `cyclic` | endpoint gaps 0, RMSE 0.0255 |
| `tensor_product` | interaction surface RMSE 0.0148 |

## Intuition

### Pieces of cubic, glued smoothly

A spline is a piecewise cubic polynomial whose pieces join with
continuous first and second derivatives at knots. The variants
differ in which basis spans the same space (B-spline,
truncated-power, natural) or in how the fit is restrained
(P-spline penalty, smoothing penalty) or restricted (natural
linear tails, cyclic periodicity). Same function space, very
different conditioning.

### Penalty instead of knot placement

Knot hunting is brittle; penalising roughness over a rich basis
is not. P-splines put many knots down and penalise second
differences of coefficients. The smoothing spline takes the limit
of knots at every data point and penalises integrated squared
curvature directly, trading fidelity against smoothness with one
$\lambda$.

## Variants

| Variant | Mechanism |
|:--|:--|
| `natural_cubic` | natural basis, linear outside boundary |
| `b_spline` | clamped B-splines, Cox-de Boor recursion |
| `p_spline` | B-splines plus $\lambda\lVert D_2 b\rVert^2$ |
| `truncated_power` | $[1, x, x^2, x^3, (x-t_j)_+^3]$ basis |
| `smoothing_spline` | Reinsch form, knot at every unique $x$ |
| `cyclic` | natural basis under periodicity constraints |
| `tensor_product` | products of marginal B-splines in 2D |

Univariate variants take `X` with one column; `tensor_product`
takes two. For the basis variants, a positive `lam` where no
structured penalty applies acts as a plain ridge on the basis
coefficients.

## Derivation

### B-spline basis

The Cox-de Boor recursion builds each basis function from
lower-degree ones over a knot vector $t$ (with boundary repeats
for the clamped form used here):

$$
B_{i,p}(x) = \frac{x - t_i}{t_{i+p} - t_i} B_{i,p-1}(x)
+ \frac{t_{i+p+1} - x}{t_{i+p+1} - t_{i+1}} B_{i+1,p-1}(x),
\qquad (1)$$

with $B_{i,0}$ the indicator of $[t_i, t_{i+1})$. Rows sum to 1
(partition of unity), which the demo asserts on 21 points; the
right endpoint is handled by clipping to the last open interval.

### Natural cubic basis

For knots $\xi_1 < \cdots < \xi_K$ define

$$
d_k(x) = \frac{(x - \xi_k)_+^3 - (x - \xi_K)_+^3}{\xi_K - \xi_k},
\qquad (2)$$

then $\lbrace 1, x, d_k - d_{K-1} \rbrace$ spans the natural cubic
space: cubic between knots, exactly linear (zero second
derivative) outside the boundary knots. The demo's second
differences beyond the boundary are 0.0 to ten decimals.

### Truncated power

The raw spanning set $[1, x, x^2, x^3, (x - t_j)_+^3]$ contains
every cubic, hence reproduces the demo cubic exactly — but its
columns grow like $x^3$ and become nearly collinear, which is why
B-splines displaced it in practice.

### P-spline penalty

With B-spline coefficients $b$, penalise second differences:

$$
\min_b \|y - Bb\|^2 + \lambda \|D_2 b\|^2,
\qquad (3)$$

solved as one augmented least-squares system. The demo's
coefficient roughness $\|D_2 b\|^2$ falls from 0.4379
unpenalised to 0.0253 at $\lambda = 10$, with test RMSE to
$\sin x$ of 0.0185.

### Smoothing spline

The smoothing spline minimises

$$
\sum_i (y_i - f(x_i))^2 + \lambda \int \left(f''(x)\right)^2 dx,
\qquad (4)$$

over all twice-differentiable $f$; the solution is a natural
cubic with knots at the unique training $x$'s. In Reinsch form,
with $T$ the tridiagonal moment system and $S$ the
second-derivative operator, values solve
$(W + \lambda A^{\mathrm{T}} W_p A) f = W \bar y$ for counts $W$,
mapped second derivatives $A = T^{-1}S$, and the $W_p$ quadrature
weights. At $\lambda = 0$ it interpolates exactly; as
$\lambda \to \infty$ it tends to the least-squares line (demo:
roughness $4.3 \times 10^{-13}$ at $\lambda = 10^7$, max deviation
from linear 0.0000). Cost is $O(K^3)$ in unique knots $K$, and
$K > 600$ is refused rather than endured.

### Cyclic restriction

Cyclic splines impose $f(a) = f(b)$ and $f'(a) = f'(b)$ (second
derivatives already vanish at natural boundaries). The basis is
the natural basis post-multiplied by the null space of the
$2 \times K$ constraint matrix of endpoint differences, and inputs
are wrapped into $[a, b]$ — so predictions are reflections-safe
outside the range, and 1.25 wraps to the same value as its
in-range representative at the fitted boundary knots.

### Tensor product

For $f(x_1, x_2)$ use products of marginal B-spline bases with
grid second-difference penalties along each axis,

$$
\Phi = B^{(1)} \otimes B^{(2)},
\qquad
\lambda \left(\|D_2^{(1)} \otimes I\|^2 + \|I \otimes D_2^{(2)}\|^2\right),
\qquad (5)$$

which lets the surface bend differently in each direction and
captures the demo's $\sin(\pi x_1 x_2)$ interaction at RMSE
0.0148.

## Code walkthrough

The natural basis is equation (2) verbatim:

```python
    cols = [np.ones_like(xx), xx]
    for j in range(len(t) - 2):
        cols.append(_dk(xx, t[j], t) - _dk(xx, t[-2], t))
    return np.column_stack(cols)
```

Truncated power is the raw spanning set:

```python
    cols = [np.ones_like(xx), xx, xx**2, xx**3]
    for tj in t:
        cols.append(np.maximum(xx - tj, 0.0) ** 3)
```

The smoothing-spline penalty matrix is assembled from the
tridiagonal operators:

```python
        A = np.linalg.solve(T, S)
        Wp = np.zeros((K, K))
```

followed by the weighted normal equations:

```python
        values = np.linalg.solve(
            np.diag(counts) + self.lam * P, counts * ybar
        )
```

Penalised fits stack the penalty as pseudo-observations:

```python
        if penalty.shape[0]:
            A_aug = np.vstack([design, penalty])
            y_aug = np.concatenate([y, np.zeros(penalty.shape[0])])
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| basis variants | $O(n m^2)$, $m$ basis columns | $O(nm)$ |
| `p_spline` | $O(n m^2)$ augmented | $O(nm)$ |
| `smoothing_spline` | $O(K^3)$ | $O(K^2)$ |
| `tensor_product` | $O(n m_1^2 m_2^2)$ | $O(n m_1 m_2)$ |

## Failure modes

1. **Truncated power ill-conditioning.** The basis that reproduces
   cubics most transparently also degrades fastest; large knot
   counts or wide $x$ ranges lose digits the demo's small cases
   never see. Prefer B-splines off the blackboard.
2. **Smoothing spline is $O(K^3)$.** Knots at every unique $x$
   means dense $K \times K$ solves; $K > 600$ is refused. Bin or
   subsample first, or use a P-spline with fewer knots.
3. **Cyclic means the domain wraps.** Data near the boundary are
   inferred to continue across it. For day-of-year effects that is
   right; for growth curves it quietly invents data.
4. **Natural tails cannot curve.** Outside the boundary knots the
   fit is a straight line by construction. Extrapolation demands
   beyond that are refused by the mathematics, however the demo
   asserts it.
5. **Tensor products multiply.** Basis size is $m_1 m_2$ and the
   normal equations square that again. Beyond two dimensions this
   file offers nothing, by design.

## Applications

Dose-response and growth curves with linear tails, calibration
with periodic components (time of day, annual seasonality),
smoothing noisy measurements with a principled $\lambda$, and
low-dimensional surface fitting where interactions matter more
than parametric form.

## References

- de Boor (1978), *A Practical Guide to Splines*. Springer.
- Eilers and Marx (1996), *Flexible Linear Modelling with
  P-splines*. Statistical Science.
- Green and Silverman (1994), *Nonparametric Regression and
  Generalized Linear Models*. Chapman and Hall.
- Hastie, Tibshirani and Friedman (2009), *The Elements of
  Statistical Learning*, Springer, chapter 5.
- Wood (2017), *Generalized Additive Models: An Introduction
  with R*, CRC Press, chapter 4.
