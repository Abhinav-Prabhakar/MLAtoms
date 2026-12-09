# Tobit regression — censored normal ML, two limits, IV

`tobit.py` · Linear models · Tier 3 · 3 variants

With latent $y^{*} = 0.5 + 1.5x_1 - x_2 + \varepsilon$,
$\sigma = 0.8$, right-censored at 2.0 (20.4% censored), the Tobit
fit's maximum coefficient error is 0.085 against OLS's 0.290, and
$\hat\sigma = 0.812$. Adding a left limit at $-1.0$ (44.6%
censored in total) keeps the error at 0.085. In the IV design the
control-function fit halves the plain Tobit error: 0.146 against
0.359.

| Variant | Demo result |
|:--|:--|
| `tobit` | max coef error 0.085 (OLS 0.290), $\hat\sigma$ 0.812 |
| `two_limit` | max coef error 0.085, $\hat\sigma$ 0.852 |
| `iv_tobit` | max coef error 0.146 vs plain 0.359 |

## Intuition

### A pile-up at the limit is a statement, not data

When observed $y$ heaps at a ceiling, those points say only
$y^{*} \ge c$. Treating them as equalities (OLS) biases every
slope toward zero. Tobit likelihood instead charges each censored
point the probability of exceeding the limit, which is exactly
the information it carries — no more, no less.

### Endogeneity needs an instrument, not a tweak

If a regressor correlates with the error, Tobit ML is consistently
wrong in the same direction OLS is. The control-function route
regresses the endogenous column on instruments, inserts the
stage-1 residual as an extra regressor, and lets its coefficient
absorb the offending correlation; the remaining coefficients are
then consistent.

## Variants

| Variant | Mechanism |
|:--|:--|
| `tobit` | right-censoring at `upper`, normal ML |
| `two_limit` | censoring at both `lower` and `upper` |
| `iv_tobit` | control-function two-step Tobit |

`tobit` refuses a `lower` limit (that is `two_limit`'s job, and
both limits must be supplied there). A missing `upper` for the
one-sided variants is inferred as the maximum observed $y$ — only
sensible when a mass of points sits exactly there, which the fit
checks.

## Derivation

### Likelihood

With latent mean $\mu_i = b + x_i^{\mathrm{T}}\beta$,

$$
\ell = \sum_{i \in U} \log \phi\!\left(\frac{y_i - \mu_i}{\sigma}\right)
- \log\sigma
+ \sum_{i \in R} \log\left(1 - \Phi\!\left(\frac{c_U - \mu_i}{\sigma}\right)\right)
+ \sum_{i \in L} \log \Phi\!\left(\frac{c_L - \mu_i}{\sigma}\right),
\qquad (1)$$

where $U$, $R$, $L$ index uncensored, right- and left-censored
points. The demo's fitted log-likelihood is at least the
log-likelihood at the true parameters, as a maximiser's must be.

### Score contributions

Censored points contribute through the Mills ratio
$m(a) = \phi(a)/(1 - \Phi(a))$:

$$
\frac{\partial \log P(y^{*} > c)}{\partial \mu} = \frac{m(a)}{\sigma},
\qquad
\frac{\partial \log P(y^{*} > c)}{\partial \log\sigma} = a\, m(a),
\quad a = \frac{c - \mu}{\sigma},
\qquad (2)$$

with mirror signs at the left limit. The code evaluates these in
log space (`normal_log_cdf` via `erfc`, with an asymptotic series
below $-10$) and clips Mills exponents to $\pm 50$ so far-tail
points cannot overflow the gradient.

### Optimisation

Parameters are $(\beta, \log\sigma)$; the $\log\sigma$
parameterisation keeps $\sigma > 0$ unconstrained. A hand-rolled
BFGS with Armijo backtracking maximises (1) from the OLS start.
The gradient tolerance is on the per-observation scale.

### Control function IV

Stage 1 regresses the endogenous column $x_e$ on the exogenous
regressors plus instruments $Z$; the residual $\hat v$ enters
stage 2:

$$
y^{*} = b + x^{\mathrm{T}}\beta + \tau \hat v + u,
\qquad (3)$$

so $\hat\tau$ estimates the endogeneity loading
($\rho\sigma$ in the demo's design: fitted 0.684 against the
expected 0.56). Stage-1 $R^2$ here is 0.349; near-zero $R^2$ is
refused outright, since weak instruments would make the whole
correction meaningless. The reported $\sigma$ is the conditional
(stage-2) scale, and `predict` returns the latent mean.

## Code walkthrough

Equation (1)'s three sums, in the likelihood helper:

```python
    z = (y[unc] - mu[unc]) / sigma
    ll += float(np.sum(_logpdf(z) - math.log(sigma)))
    if np.any(right):
        ll += float(np.sum(normal_log_cdf((mu[right] - upper) / sigma)))
    if np.any(left):
        ll += float(np.sum(normal_log_cdf((lower - mu[left]) / sigma)))
```

The Mills-ratio score terms of equation (2):

```python
            mills = np.exp(np.clip(_logpdf(a) - log_surv, -50, 50))
            g_mu[right] = mills / sigma
            g_s[right] = a * mills
```

Stage 1 of the control function:

```python
            gamma, *_ = np.linalg.lstsq(Z1, X[:, idx], rcond=None)
            v = X[:, idx] - Z1 @ gamma
```

Far-tail log-CDF without underflow:

```python
        else:
            out[i] = math.log(max(0.5 * math.erfc(-zi / root2), 1e-300))
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| all variants | $O(\text{iter} \cdot nd)$ per gradient | $O(nd)$ |

BFGS iterations are capped at `max_iter` (default 300); the
$n$-vector loop in `normal_log_cdf` is the practical bottleneck at
very large $n$.

## Failure modes

1. **Wrong limit, wrong answer.** Censoring is detected by exact
   equality with the limit (`np.isclose`). Rounded or jittered
   ceilings silently become uncensored points and bias the fit
   back toward OLS.
2. **Normality is load-bearing.** Tobit ML is inconsistent under
   non-normal or heteroscedastic latent errors, unlike OLS under
   censoring-free designs. Powell's censored LAD exists for
   exactly this worry; it is not implemented here.
3. **Weak instruments are refused, strong-but-invalid ones are
   not.** Stage-1 $R^2$ near zero raises `RuntimeError`, but an
   instrument correlated with the structural error passes every
   check and corrupts the correction.
4. **Heavy censoring thins identification.** At 44.6% censoring
   the two-limit demo still recovers well; push past roughly two
   thirds and the likelihood flattens enough that BFGS stops are
   start-dependent.
5. **Limits are inferred, not discovered.** One-sided fits assume
   the pile at the extreme is censoring. A genuine mass point
   (zero-inflated demand at exactly 0) fits the machinery just as
   happily and means something else.

## Applications

Expenditure and demand with top-coded or zero-censored outcomes,
credit-limit and insurance-claims modelling, labour supply with
hours censored at zero, and any latent-variable regression where
the pile-up at a boundary is the phenomenon, not a nuisance.

## References

- Tobin (1958), *Estimation of Relationships for Limited
  Dependent Variables*. Econometrica.
- Amemiya (1973), *Generalized Least Squares with Inequalitied
  Dependent Variables by Maximum Likelihood Methods*.
  Journal of Econometrics.
- Powell (1984), *Least Absolute Deviations Estimation for the
  Censored Regression Model*. Journal of Econometrics.
- Newey (1987), *Efficient Estimation of Limited Dependent
  Variable Models with Endogenous Explanatory Variables*.
  Journal of Econometrics.
- Wooldridge (2010), *Econometric Analysis of Cross Section and
  Panel Data*, MIT Press, chapter 16.
