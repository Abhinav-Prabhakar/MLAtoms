# Regression discontinuity

`regression_discontinuity.py` · Causality · Tier 3 · 5 variants

## Intuition

The true jump at the cutoff is 2.000 and the plug-in-bandwidth estimate is
1.958 at $h = 0.187$; bias correction moves it to 1.988 with an estimated
bias of −0.031 subtracted. At a fixed wide bandwidth $h = 0.400$ the same
estimator gives 1.915, visibly pulled by curvature away from the cutoff.
For the fuzzy design the compliance jump is 0.6 and the ratio estimate is
2.973 against a true LATE of 3.000.

## Variants

| Variant | Estimand | Bandwidth | When to pick it |
|:--|:--|:--|:--|
| `sharp` | outcome jump at assignment | plug-in if unset | treatment is exactly the cutoff rule |
| `local_linear` | same jump, with side slopes reported | plug-in if unset | slopes near the cutoff are themselves informative |
| `bandwidth_selection` | jump at the plug-in MSE-optimal bandwidth | plug-in, reported | the bandwidth choice needs defending |
| `bias_corrected` | curvature-corrected jump | plug-in if unset | curvature bias is a first-order concern |
| `fuzzy` | ratio of outcome jump to treatment jump (LATE) | plug-in if unset | the cutoff shifts treatment probability imperfectly |

`sharp`, `local_linear` and `bandwidth_selection` are the same point
estimate here; they differ in what is reported alongside it. That overlap
is stated rather than disguised.

## Derivation

Let $X$ be the running variable and $c$ the cutoff. The sharp estimand is
the discontinuity of the conditional expectation at $c$,

$$
\tau_{\mathrm{sharp}} = \lim_{x\downarrow c}\mathbb{E}[Y\mid X=x] -\lim_{x\uparrow c}\mathbb{E}[Y\mid X=x].
\qquad (1)$$

Each limit is estimated by a separate weighted local-linear fit on one side
of the cutoff, with triangular weights $K(u) = \max(1-\lvert u\rvert, 0)$ on
$u = (x-c)/h$:

$$
Y = a_- + b_-(X-c) + \text{error}\quad (X<c), \qquad
Y = a_+ + b_+(X-c) + \text{error}\quad (X\ge c),
\qquad (2)$$

and $\hat\tau = \hat a_+ - \hat a_-$. Fitting separate slopes on each side
is what makes the estimator robust to curvature the two sides do not share;
a global polynomial would impose one smooth shape across the cutoff.
Bias of order $h^2$ comes from the quadratic term each side omits.
`bias_corrected` estimates that curvature from a local quadratic fit and
subtracts $h^2$ times a design-dependent factor times the second
derivatives,

$$
\widehat{\mathrm{bias}} = \frac{h^2}{2}\bigl(\kappa_+ m_+'' -\kappa_- m_-''\bigr),
\qquad (3)$$

where $m_\pm''$ are the quadratic coefficients rescaled to the original
units and $\kappa_\pm$ are intercept bias factors of the local-linear
design (computed here from the linear design moments even though curvature
comes from the quadratic fit; the quadratic-design factor is numerically
degenerate in this implementation). The MSE-optimal bandwidth balances
this squared bias against variance of order $1/(nh)$,

$$
h_{\mathrm{MSE}} \propto \left(\frac{\sigma^2}{f(c)\,B^2}\right)^{1/5} n^{-1/5},
\qquad (4)$$

implemented as a plug-in heuristic: curvature and residual variance come
from wider pilot fits ($n^{-1/9}$ scaling), density $f(c)$ from a small
window around the cutoff. For fuzzy designs the estimand is the ratio of
the outcome jump to the treatment-received jump,

$$
\tau_{\mathrm{fuzzy}} = \frac{\tau_Y}{\tau_D},
\qquad (5)$$

a Wald ratio at the cutoff, interpreted as the effect for compliers whose
treatment status the cutoff changes.

## Code walkthrough

One side of the cutoff is a weighted least squares problem; the intercept
is the limit that equation (1) needs:

```python
    u = rel[mask] / bandwidth
    weights = np.maximum(1.0 - np.abs(u), 0.0)
    cols = [np.ones(mask.sum()), u]
    if degree >= 2:
        cols.append(u**2)
    design = np.column_stack(cols)
    root_w = np.sqrt(weights)
```

The jump is just the difference of the two intercepts, with variances added
since the sides use disjoint data:

```python
    def _jump(self, x, values, bandwidth, degree=1):
        left = _side_fit(x, values, self.cutoff, bandwidth, False, degree)
        right = _side_fit(x, values, self.cutoff, bandwidth, True, degree)
        jump = right["intercept"] - left["intercept"]
        var = right["cov"][0, 0] + left["cov"][0, 0]
        return float(jump), float(np.sqrt(max(var, 0.0))), left, right
```

Bias correction refits quadratics and applies equation (3):

```python
            bias = float(bandwidth**2 * 0.5
                         * (factors[1] * curv[1] - factors[0] * curv[0]))
            self.bias_estimate_ = bias
            self.effect_ = float(jump - bias)
```

The plug-in bandwidth is equation (4) with pilot-estimated quantities:

```python
    const = 3.44
    h = const * (variance_term / (density * curvature_term)) ** 0.2 * n ** (-0.2)
    return float(np.clip(h, span * 0.02, span * 0.75))
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `_side_fit` on $m$ window points | $O(m p^2)$ at degree $p\in\{1,2\}$ | $O(m)$ |
| `sharp`/`local_linear`/`bandwidth_selection` | pilot fits plus final jump | $O(n)$ |
| `bias_corrected` | sharp cost plus two quadratic refits | $O(n)$ |
| `fuzzy` | two jumps (outcome and treatment) | $O(n)$ |

All variants are linear in $n$ for fixed bandwidth; the pilot fits use
wider windows, so they touch a constant multiple more points.

## Failure modes

1. **Manipulation of the running variable.** If units sort around the
   cutoff, the limits in (1) compare different populations. Nothing here
   tests density continuity at $c$; a bunching spike invalidates the design
   silently.
2. **Bandwidth is a bias–variance dial, not a nuisance detail.** The demo
   shows the symptom: $h = 0.400$ gives 1.915 against 1.958 at the plug-in
   $h = 0.187$, because curvature inside a wide window leaks into the
   intercept. The plug-in rule is a heuristic constant (3.44) fitted to
   this exercise, not the full Imbens–Kalyanaraman or Calonico–Cattaneo–Titiunik
   machinery.
3. **Bias correction is only as good as the quadratic.** Equation (3)
   subtracts an estimated $h^2$ term; if the true function has cubic
   structure inside the window, the correction undershoots. Here it moves
   the estimate from 1.958 to 1.988, near the truth of 2.000.
4. **Local, by construction.** The estimand is the effect at the cutoff
   (or for cutoff compliers). It says nothing about units far from $c$,
   and the fuzzy denominator makes it a LATE, not an average effect.
5. **Too few points near the cutoff.** Narrow bandwidths starve the side
   fits; the code refuses windows with fewer than degree+3 points, but a
   merely small window gives very noisy intercepts.

## Applications

- **Eligibility thresholds.** Scholarships, pensions and programme entry
  decided by a score cutoff are the canonical sharp designs.
- **Fuzzy compliance.** When the cutoff only probabilistically assigns
  treatment, equation (5) recovers the complier effect.
- **Local policy effects.** Effects exactly at a threshold — where the
  policy margin actually binds — are what RD identifies credibly.
- **Bandwidth honesty.** `bandwidth_selection` plus `bias_corrected`
  report sensitivity to the window instead of hiding it.

## References

- Imbens, G. W. & Lemieux, T. (2008). Regression discontinuity designs: a
  guide to practice. *Journal of Econometrics* 142(2) — local-linear
  estimation, bandwidth choice and manipulation concerns.
- Calonico, S., Cattaneo, M. D. & Titiunik, R. (2014). Robust
  nonparametric confidence intervals for regression-discontinuity designs.
  *Econometrica* 82(6) — bias-corrected inference motivating (3).
- Lee, D. S. & Lemieux, T. (2010). Regression discontinuity designs in
  economics. *Journal of Economic Literature* 48(2) — fuzzy designs and
  the Wald ratio at a cutoff.
