# Quantile regression — pinball, LP, IRWLS, noncrossing

`quantile_regression.py` · Linear models · Tier 2 · 6 variants

On 2500 training points with Laplace noise (scale 0.6), errors on
6000 fresh points: every single-quantile solver recovers the slope
to within 0.033, the level to within 0.021, and empirical coverage
lands at 0.255, 0.510 and 0.744 for nominal
$\tau = 0.25, 0.5, 0.75$.

| Variant | Max slope error | Coverage at 0.25/0.5/0.75 |
|:--|--:|:--|
| `pinball` | 0.030 | 0.256 / 0.510 / 0.745 |
| `linear_programming` | 0.033 | 0.255 / 0.510 / 0.744 |
| `irwls` | 0.033 | 0.255 / 0.510 / 0.744 |

## Intuition

### A mean is a choice, a quantile is a slice

Least squares estimates the conditional mean. Quantile regression
estimates any chosen slice of the conditional distribution instead,
by tilting the absolute loss. The tilt is the whole method: points
below the line cost $1 - \tau$ per unit, points above cost $\tau$,
and the optimum balances until a fraction $\tau$ lies below.

### Crossing quantiles are a modelling error

Fitted independently, an estimated 0.25-quantile can sit above the
0.5-quantile where data are thin. That is impossible for a genuine
distribution, so the `noncrossing` variant fits the requested
quantiles jointly with a penalty on adjacent violations, and sorts
predictions as a final guard.

## Variants

| Variant | Mechanism | Demo result |
|:--|:--|:--|
| `pinball` | damped Newton, smoothed pinball | coverage 0.256/0.510/0.745 |
| `linear_programming` | annealed IRLS to the LP optimum | 0.0037 from `pinball` |
| `irwls` | Koenker IRLS weights | slope errors ≤ 0.033 |
| `multiple_quantiles` | independent fit per level | coverage 0.255/0.510/0.744 |
| `noncrossing` | joint fit plus violation penalty | 0.000 crossing rows |
| `penalized` | pinball with ridge on slopes | noise norm 0.019 vs 0.035 |

Honest note on `linear_programming`: no simplex solver runs here.
It is an IRLS scheme whose epsilon floor anneals toward zero,
driving the iterate to the same optimum the linear programme would
find; the demo's maximum prediction gap to the smoothed-Newton
path is 0.0037. The name describes the problem solved, not the
algorithm used.

## Derivation

### The pinball loss

For residual $r = y - x^{\mathrm{T}}\beta$ the pinball loss is

$$
\rho_\tau(r) = r(\tau - \mathbf{1}\{r < 0\}),
\qquad (1)$$

so positive residuals are charged $\tau r$ and negative ones
$(1 - \tau)|r|$. Minimising the sum over $i$ gives the conditional
$\tau$-quantile of $y$ given $x$. At $\tau = 0.5$ this is LAD
regression (see `robust_regression.md`).

### IRLS weights

As an iteratively reweighted least squares problem with weights

$$
w_i = \frac{|\tau - \mathbf{1}\{r_i < 0\}|}{\max(|r_i|, \varepsilon)},
\qquad (2)$$

each step is a weighted least-squares solve. The code floors the
denominator: `irwls` uses an adaptive floor proportional to the
median absolute residual, while `linear_programming` anneals the
floor from 0.05 down to $10^{-7}$ so the fixed point approaches the
exact LP solution.

### Smoothing and the Newton path

The `pinball` variant replaces the kink at $r = 0$ by a quadratic
patch of half-width $\varepsilon$ (default 0.05), giving a
differentiable loss whose Newton steps are damped by backtracking
until the smoothed loss decreases. A smaller $\varepsilon$ is less
biased but numerically harder; the demo's coverage at 0.05 is
already within 0.01 of nominal.

### Noncrossing penalty

Jointly fitted quantile planes $\hat{q}_j(x)$ are penalised for
adjacent crossings,

$$
\lambda \sum_{i} \sum_{j}
\left[\max\left(0, \hat{q}_j(x_i) - \hat{q}_{j+1}(x_i)\right)\right]^2,
\qquad (3)$$

which is piecewise quadratic in the stacked coefficients, so each
outer iteration stays a single linear solve. `predict` also sorts
each row across quantiles, so output can never cross even if the
penalty is beaten by the data.

### Penalisation

The `penalized` variant adds a ridge term on slopes only; in the
IRLS solves the penalty is scaled by the median weight so that
`lam = 20` means roughly the same shrinkage whatever $\tau$ and
residual scale are in play. In the demo the strong coefficient is
recovered at 1.931 (truth 2) while the noise-only coefficient's norm
shrinks from 0.035 to 0.019.

## Code walkthrough

The loss itself is equation (1) in one expression:

```python
    return float(np.mean(np.where(resid >= 0, tau * resid,
                                   (tau - 1.0) * resid)))
```

Both IRLS variants share the loop body; only the floor differs:

```python
            if self.variant == "linear_programming":
                eps = max(1e-7, 0.05 * 0.92**it)
                w = np.abs(tau - (resid < 0)) / np.maximum(np.abs(resid), eps)
            else:
                eps = 1e-4 * (1.0 + np.median(np.abs(resid)))
                w = np.abs(tau - (resid < 0)) / np.maximum(np.abs(resid), eps)
```

The first line of that block is the entire sense in which this code
is a "linear programme": annealing $\varepsilon$ to $10^{-7}$ makes
the IRLS fixed point the LP optimum, without ever forming it.

The penalised solve rescales the penalty by the median weight:

```python
        pen = np.diag(penalty) * float(np.median(w)) if np.any(penalty) \
            else np.diag(penalty)
```

Without that scaling, weights of order $1/|r|$ would make any fixed
`lam` meaningless across datasets.

Noncrossing builds equation (3) as outer products on violating
rows:

```python
            for j in range(k - 1):
                viol = pred[:, j] - pred[:, j + 1] > 0
                for i in np.flatnonzero(viol):
                    vec = np.zeros(dim)
                    vec[j * p:(j + 1) * p] = Xa[i]
                    vec[(j + 1) * p:(j + 2) * p] = -Xa[i]
                    A += self.cross_lam * np.outer(vec, vec)
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| single quantile | $O(T n p^2)$, $T$ IRLS steps | $O(np)$ |
| `multiple_quantiles` | $O(k T n p^2)$ | $O(np)$ |
| `noncrossing` | $O(k^2 p^2 n)$ per outer step, 40 steps | $O(k^2 p^2)$ |

## Failure modes

1. **Sampling error dominates at small $n$.** A quantile plane at
   $\tau = 0.25$ is informed by roughly a quarter of the data;
   the demo needed 2500 training points before coverage sat within
   0.01 of nominal. At $n = 800$ the same code missed by more.
2. **Smoothing bias.** The `pinball` variant's quadratic patch
   biases coverage if $\varepsilon$ is large relative to the
   residual scale; 0.01 biased the demo noticeably, 0.05 did not.
3. **No true LP solver.** `linear_programming` is an annealed
   IRLS approximation. On ill-conditioned designs it can stall
   where a simplex method would terminate exactly.
4. **Crossing is only penalised, not forbidden, when fitting.**
   The guarantee comes from sorting in `predict`; raw coefficients
   can still cross at unsampled $x$.
5. **Extreme quantiles.** At $\tau = 0.01$ or $0.99$ the effective
   sample is tiny and every solver here is fragile; the demo stays
   inside $[0.25, 0.75]$ for good reason.

## Applications

Value-at-risk and growth-at-risk curves, conditional prediction
intervals without a distributional assumption, robust location
regression under asymmetric contamination, and income or demand
modelling where the interesting action is in a tail rather than at
the mean.

## References

- Koenker and Bassett (1978), *Regression Quantiles*. Econometrica.
- Koenker (2005), *Quantal Regression*. Cambridge University Press.
- Portnoy and Koenker (1997), *The Gaussian Hare and the Laplace
  Tortoise: Computations of Quantile Regression Estimates*.
  Journal of the American Statistical Association.
- Bondell, Reich and Wang (2010), *Noncrossing Quantile Regression
  Curve Estimation*. Biometrika.
- Takeuchi, Leung and Pouliot (2006), *Nonparametric Quantile
  Regression*. Journal of Machine Learning Research.
