# Instrumental variables

`instrumental_variables.py` · Causality · Tier 2 · 5 variants

## Intuition

Ordinary least squares gives 2.798 against a true effect of 2.000, because the
confounder drives both the endogenous treatment and the outcome. Every
variant here gives 1.980 with a first-stage $F$ of 2859.1: the instrument
moves treatment without touching the outcome except through treatment, so
only the instrument-driven variation in treatment is used. When the instrument
is made weak instead, $F$ falls to 3.10 and the estimator is flagged.

## Variants

| Variant | Estimator | Headline | When to pick it |
|:--|:--|:--|:--|
| `2sls` | two-stage least squares | structural coefficient | the standard just-identified linear IV estimate |
| `control_function` | outcome regression plus first-stage residual | structural coefficient | a residual-inclusion interpretation is wanted, or an endogeneity test |
| `weak_instruments` | 2SLS with first-stage diagnostics | coefficient, `is_weak_` flag | always as a companion; $F < 10$ warns of bias toward OLS |
| `late` | Wald ratio of reduced-form to first-stage contrasts | local average treatment effect | a binary instrument and treatment; effects for compliers only |
| `gmm_iv` | two-step GMM, heteroskedasticity-robust weighting | structural coefficient | heteroskedastic errors make 2SLS weighting inefficient |

All five are closed-form and share the same first stage. Exogenous covariates
enter every equation and are partialled out by including them throughout.

## Derivation

Write the structural and first-stage equations as

$$
Y = \alpha + \tau D + X\beta + \varepsilon,
\qquad (1)$$

$$
D = \pi_0 + \pi_1 Z + X\gamma + v,
\qquad (2)$$
$$

with $Z$ exogenous and uncorrelated with $\varepsilon$ given $X$. Two-stage
least squares replaces $D$ by its first-stage fitted values $\hat D$ in (1);
equivalently the just-identified estimator is the ratio of the reduced-form
to first-stage coefficients,

$$
\hat\tau_{\mathrm{2SLS}} =
\frac{\widehat{\mathrm{cov}}(Z,Y\mid X)}
{\widehat{\mathrm{cov}}(Z,D\mid X)},
\qquad (3)$$

which for binary $Z$ and $D$ is the Wald ratio. Under relevance, exclusion
and monotonicity (no defiers) that ratio is not the average effect but the
local average treatment effect for compliers,

$$
\tau_{\mathrm{LATE}} =
\frac{\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]}
{\mathbb{E}[D\mid Z=1]-\mathbb{E}[D\mid Z=0]}.
\qquad (4)$$

The control function instead adds the first-stage residual $\hat v$ to (1):
if $\varepsilon$ and $v$ are correlated through the confounder, conditioning
on $\hat v$ absorbs that correlation and the coefficient on $D$ is consistent.
GMM chooses coefficients to make the sample moments
$\sum_i Z_i\hat\varepsilon_i$ as close to zero as possible under a weighting
matrix; the second step estimates that matrix heteroskedasticity-robustly from
first-step residuals. Instrument strength is summarised by the first-stage
partial $F$ statistic; the conventional warning threshold is $F < 10$.

## Code walkthrough

The first stage returns the fitted values, residuals and the $F$ statistic
that every variant reuses:

```python
    df1, df2 = 1, n - k
    partial_r2 = 1.0 - rss_u / rss_r if rss_r > 0 else 0.0
    f_stat = (np.inf if partial_r2 >= 1.0 else
              (partial_r2 / df1) / ((1.0 - partial_r2) / df2))
    return coef, fitted, resid, se, float(f_stat), float(partial_r2)
```

2SLS is a literal second regression on the fitted treatment, with the
standard error computed from the structural residuals, not the second-stage
residuals:

```python
        second = _with_const(d_hat.reshape(-1, 1), x)
        coef = _ols(second, y)
        self.coef_ = coef
        self.effect_ = float(coef[1])
        resid = y - endog @ coef
```

The LATE variant is equation (4) as a division of two OLS coefficients:

```python
            reduced = _ols(z_design, y)[1]
            first = _ols(z_design, d)[1]
            if first == 0.0:
                raise ValueError("first stage is exactly zero; Wald ratio undefined")
            self.effect_ = float(reduced / first)
```

The control function is the same outcome regression with one extra column —
the first-stage residual — appended:

```python
            design = np.column_stack([endog, d_resid])
            coef = _ols(design, y)
            self.coef_ = coef
            self.effect_ = float(coef[1])
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| First stage (`_first_stage`) | $O(nk^2)$ normal equations | $O(nk)$ |
| `2sls`, `weak_instruments`, `control_function` | one extra OLS each | $O(nk)$ |
| `late` | two OLS fits at $O(nk^2)$ | $O(nk)$ |
| `gmm_iv` | two weighted solves at $O(nk^2 + k^3)$ | $O(nk)$ |

Here $k$ is the number of regressors including the constant; with a single
instrument everything is linear in $n$ for fixed $k$.

## Failure modes

1. **Weak instruments.** With $F = 3.10$ in the demo's weak data the 2SLS
   estimate is pulled toward the confounded OLS value and its normal
   approximation fails. `is_weak_` flags $F < 10$, but the flag is a warning,
   not a fix; report weak-instrument-robust intervals instead of trusting
   the point estimate.
2. **Exclusion violations.** Nothing here tests whether $Z$ affects $Y$
   through any path other than $D$. A direct effect of $Z$ on $Y$ is absorbed
   into $\hat\tau$ silently, scaled by $1/\pi_1$.
3. **LATE is not the ATE.** The binary demo gives 1.361, asserted only against
   the sample Wald ratio, because logistic compliance means the complier
   effect differs from the structural coefficient 1.5 used to generate $Y$.
   Reporting a LATE as a population effect is an estimand error.
4. **Monotonicity.** The LATE interpretation needs no defiers. With defiers
   the Wald ratio weights some units negatively and can fall outside the
   range of individual effects.
5. **Just identification only.** There is one instrument. Overidentified
   models would allow an overidentification test; this file cannot refute
   its own exclusion restriction.

## Applications

- **Confounded treatment with a natural experiment.** Lottery offers,
  draft lotteries and distance-to-provider instruments are the classic cases.
- **Returns to schooling.** Compulsory-schooling and quarter-of-birth
  instruments estimate effects for those whose schooling the law moved.
- **Policy encouragement designs.** Randomised encouragement with imperfect
  take-up gives a LATE via the Wald ratio.
- **Endogeneity diagnostics.** The `control_function` residual coefficient
  doubles as a Hausman-style test of whether $D$ is exogenous after all.

## References

- Angrist, J. D., Imbens, G. W. & Rubin, D. B. (1996). Identification of
  causal effects using instrumental variables. *Journal of the American
  Statistical Association* 91 — the LATE theorem and monotonicity.
- Stock, J. H. & Yogo, M. (2005). Testing for weak instruments in linear IV
  regression. In *Identification and Inference for Econometric Models*,
  Cambridge University Press — the first-stage $F$ thresholds.
- Hansen, L. P. (1982). Large sample properties of generalized method of
  moments estimators. *Econometrica* 50(4) — the GMM variant's foundation.
