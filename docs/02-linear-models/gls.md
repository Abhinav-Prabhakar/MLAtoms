# Generalised least squares — WLS, FGLS, AR(1), sandwich

`gls.py` · Linear models · Tier 2 · 5 variants

Under heteroscedastic noise with log-variance slope 1.2 in $x$,
feasible GLS (FGLS) recovers a slope MSE of 0.0017 against OLS's
0.0124 over 60 draws; under AR(1) errors with $\rho = 0.7$ it
reaches total coefficient MSE 0.0008 against 0.0022. With a
misspecified classical covariance, 95% intervals cover at 0.747
whereas the HC3 sandwich covers at 0.907.

| Variant | Demo result |
|:--|:--|
| `wls` | matches direct weighted solve |
| `fgls` | slope MSE 0.0017 vs OLS 0.0124 |
| `gls_cholesky` | matches direct dense GLS solve |
| `ar1_correlation` | $\hat\rho = 0.765$ (truth 0.7); MSE 0.0008 vs 0.0022 |
| `robust_sandwich` | coverage 0.907 vs classical 0.747 |

## Intuition

### Weight what you trust, whiten what correlates

OLS pretends every error has the same variance and no correlation.
GLS makes the pretence explicit and removable: divide each row by
its error sd (WLS), or rotate the whole system by the inverse
Cholesky factor of the error covariance so the rotated errors are
iid and OLS is correct again.

### Estimate the covariance or confess to it

`fgls` and `ar1_correlation` estimate the error structure from
residuals and iterate. `robust_sandwich` takes the opposite
stance: keep the OLS point estimate, but compute standard errors
that stay honest under arbitrary heteroscedasticity.

## Variants

| Variant | Mechanism |
|:--|:--|
| `wls` | supplied weights, weighted normal equations |
| `fgls` | log-variance regression on $X_a$, iterated |
| `gls_cholesky` | supplied $\Omega$, Cholesky whitening |
| `ar1_correlation` | $\rho$ from lag-1 residuals, iterated |
| `robust_sandwich` | OLS estimate, HC3 sandwich covariance |

## Derivation

### The GLS estimator

For $y = X_a\beta + \varepsilon$ with
$\mathrm{Cov}(\varepsilon) = \sigma^2 \Omega$,

$$
\hat\beta = (X_a^{\mathrm{T}}\Omega^{-1}X_a)^{-1}
X_a^{\mathrm{T}}\Omega^{-1}y,
\qquad (1)$$

reducing to WLS when $\Omega$ is diagonal with entries
$1/w_i$, and to OLS when $\Omega = I$.

### Cholesky whitening

Write $\Omega = LL^{\mathrm{T}}$. Premultiplying by $L^{-1}$ gives
iid errors, so

$$
L^{-1}y = (L^{-1}X_a)\beta + L^{-1}\varepsilon,
\qquad (2)$$

an ordinary least-squares problem whose classical covariance is
$\sigma^2 (X_a^{\mathrm{T}}\Omega^{-1}X_a)^{-1}$. This is the
`gls_cholesky` path; the demo checks it against a direct dense
solve with $\Omega^{-1}$ formed explicitly.

### FGLS variance model

Regress log squared residuals on the augmented design,

$$
\log \hat\varepsilon_i^{\,2} \approx x_{a,i}^{\mathrm{T}}\gamma,
\qquad (3)$$

clip the fitted log-variances to $[-12, 12]$ for stability, set
$w_i = 1/\hat\sigma_i^2$ (normalised to mean 1), refit, and
iterate. The demo's fitted slope is 1.283 against a truth of 1.2,
and the iteration is what buys the sevenfold MSE improvement over
OLS. The clip is load-bearing: an early bad fit can otherwise send
a variance to $e^{30}$ and hand one point the entire fit.

### AR(1) correlation

Errors follow $\Omega_{ij} = \rho^{|i-j|}$. Estimate $\rho$ by the
lag-1 correlation of current residuals, clipped to
$\pm 0.95$, rebuild $\Omega$, whiten, refit, iterate. The demo
recovers $\hat\rho = 0.765$ for a truth of 0.7. Ordering is
assumed meaningful: permuting rows silently changes the model.

### Sandwich covariance

The HC3 estimator keeps OLS $\hat\beta$ but replaces the assumed
covariance by the empirical meat,

$$
\mathrm{Cov}(\hat\beta) = B M B,
\qquad
M = \sum_i \frac{\hat\varepsilon_i^{\,2}}{(1 - h_i)^2}
x_{a,i} x_{a,i}^{\mathrm{T}},
\qquad (4)$$

with $B = (X_a^{\mathrm{T}}X_a)^{-1}$ and $h_i$ the leverage. Point
estimates are unchanged — only the uncertainty statement is
repaired, which is exactly what the coverage numbers show.

## Code walkthrough

The weighted solve behind `wls` and (for its covariance) `fgls`:

```python
def _solve_weighted(Xa, y, w):
    XtW = Xa.T * w
    A = XtW @ Xa
    beta = np.linalg.solve(A, XtW @ y)
```

Cholesky whitening is equation (2) in three lines:

```python
            Xw = np.linalg.solve(L, Xa)
            yw = np.linalg.solve(L, y)
            beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
```

The FGLS variance regression, with its safety clip:

```python
                log_var = np.clip(Xa @ gamma, -12.0, 12.0)
                var = np.exp(log_var)
                var = var / var.mean()
                w = 1.0 / var
```

Estimating $\rho$ from lag-1 residual correlation:

```python
                    est = 0.0 if denom <= 0 else float((a @ b) / denom)
                    rho = float(np.clip(est, -0.95, 0.95))
```

The sandwich meat is equation (4), leverage from the QR factor:

```python
    bread = np.linalg.inv(Xa.T @ Xa)
    meat = (Xa.T * (adj * resid**2)) @ Xa
    cov = bread @ meat @ bread
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `wls` | $O(np^2)$ | $O(np)$ |
| `fgls` | $O(\text{iter} \cdot np^2)$ | $O(np)$ |
| `gls_cholesky` / `ar1_correlation` | $O(n^3)$ factor plus $O(n^2 p)$ | $O(n^2)$ |
| `robust_sandwich` | $O(np^2)$ | $O(np)$ |

## Failure modes

1. **Wrong covariance, confidently wrong intervals.** Classical
   GLS intervals assume $\Omega$ after whitening is identity; if
   the supplied or estimated $\Omega$ is wrong, coverage collapses
   (0.747 in the demo) while point estimates look fine.
2. **FGLS variance model can be silly.** Regressing
   $\log \hat\varepsilon^{\,2}$ on $X_a$ assumes log-variance is
   linear in the same features. The clip prevents explosions,
   not misspecification.
3. **AR(1) assumes row order.** Shuffled time series break the
   correlation model silently; there is no warning to give.
4. **Sandwich does not improve point estimates.** HC3 repairs
   standard errors only. The demo's OLS slope MSE stays the OLS
   one; efficiency gains in `ar1_correlation` come from
   reweighting, not from the sandwich.
5. **Dense $\Omega$ costs $O(n^3)$.** `gls_cholesky` and
   `ar1_correlation` form and factor $n \times n$ matrices; they
   are for modest $n$, not streaming data.

## Applications

Panel and time-series regression with autocorrelated errors,
meta-analysis with known per-study variances, survey weighting,
and any linear model where the interesting output is an honest
interval rather than a point estimate alone.

## References

- Aitken (1936), *On Least Squares and Linear Combination of
  Observations*. Proceedings of the Royal Society of Edinburgh.
- Cochrane and Orcutt (1949), *Application of Least Squares
  Regression to Relationships Containing AutoCorrelated Error
  Terms*. Journal of the American Statistical Association.
- White (1980), *A Heteroskedasticity-Consistent Covariance
  Matrix Estimator and a Direct Test for Heteroskedasticity*.
  Econometrica.
- MacKinnon and White (1985), *Some Heteroskedasticity-Consistent
  Covariance Matrix Estimators with Improved Finite Sample
  Properties*. Journal of Econometrics.
- Zellner (1962), *An Efficient Method of Estimating Seemingly
  Unrelated Regressions*. Journal of the American Statistical
  Association.
