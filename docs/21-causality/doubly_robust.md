# Doubly robust

`doubly_robust.py` · Causality · Tier 2 · 5 variants

## Intuition

The naive difference in means is 2.693 against a true ATE of 2.000, while every
variant here lands between 2.002 and 2.004 with SE about 0.024. The reason is
double robustness: the augmented inverse-probability score is consistent if
either the outcome regressions or the propensity model is correct, and its
estimating function is Neyman orthogonal, so first-stage estimation error in
the nuisances does not leak into the effect at first order.

## Variants

| Variant | Nuisance fitting | Headline | When to pick it |
|:--|:--|:--|:--|
| `aipw` | once, on all data | mean of AIPW scores | parametric nuisances, no overfitting concern |
| `tmle` | once, plus a targeted fluctuation | plug-in mean after fluctuation | bounded/binary outcomes where a plug-in estimate is wanted |
| `dml` | $K$-fold cross-fitting | mean of cross-fitted scores | flexible or regularised nuisances |
| `cross_fitting` | $K$-fold cross-fitting | same estimate, with `fold_id_` and `scores_` exposed | auditing the fold-wise computation |
| `orthogonal_scores` | $K$-fold cross-fitting | same estimate; SE from the scores | reporting the orthogonal-score variance calculation |

All five share the same nuisances — logistic propensity and per-arm ridge
outcome regressions on the basis $[1, x, x^2]$ over standardised covariates —
and differ only in how the scores are formed and averaged.

## Derivation

Write $e(x) = P(T=1 \mid X=x)$ and $\mu_t(x) = \mathbb{E}[Y \mid X=x, T=t]$.
Under ignorability and overlap,

$$
\tau = \mathbb{E}[\mu_1(X) - \mu_0(X)].
\qquad (1)$$

The AIPW pseudo-outcome augments each arm regression with its inverse-weighted
residual,

$$
\phi_i = \mu_1(X_i) - \mu_0(X_i)
+ \frac{T_i\bigl(Y_i - \mu_1(X_i)\bigr)}{e_i}
- \frac{(1-T_i)\bigl(Y_i - \mu_0(X_i)\bigr)}{1-e_i},
\qquad (2)$$

and $\hat{\tau} = \bar{\phi}$. If $\hat{\mu}$ is right, the residual terms have
mean zero; if $\hat{e}$ is right, the score recentres the plug-in bias — that
is the double robustness. The remainder after both fits is a product of errors,

$$
\mathbb{E}[\hat{\phi}] - \tau =
\mathbb{E}\!\left[
\frac{(\hat{e}-e)(\hat{\mu}_1-\mu_1)}{\hat{e}}
-
\frac{(\hat{e}-e)(\hat{\mu}_0-\mu_0)}{1-\hat{e}}
\right],
\qquad (3)$$

so the bias is second order: one nuisance may converge slowly if the other is
fast. TMLE instead fluctuates the scaled outcome regression along the clever
covariate $H = T/e - (1-T)/(1-e)$,

$$
\mathrm{logit}\,\bar{Q}_{\varepsilon} =
\mathrm{logit}\,\bar{Q} + \varepsilon H,
\qquad (4)$$

choosing $\varepsilon$ by Newton steps on the log-likelihood, then plugs the
fluctuated regressions into (1). Cross-fitting fits the nuisances on the
complement folds and evaluates scores out of fold, which removes the
own-observation bias term that orthogonality alone does not handle for
regularised learners.

## Code walkthrough

The basis is the whole nuisance model class — standardised linear and clipped
quadratic terms, no interactions:

```python
def _basis(x: np.ndarray, centre: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = (x - centre) / scale
    return np.column_stack([np.ones(len(z)), z, np.clip(z**2, 0.0, 25.0)])
```

Equation (2) is three lines:

```python
def _aipw_scores(t, y, e, mu1, mu0) -> np.ndarray:
    score1 = mu1 + t * (y - mu1) / e
    score0 = mu0 + (1.0 - t) * (y - mu0) / (1.0 - e)
    return score1 - score0
```

Cross-fitting is the loop that makes `dml` honest: nuisances are refit on
train folds only and predicted on the held-out fold:

```python
        for fold in range(self.n_folds):
            test = fold_id == fold
            train = ~test
            model = _fit_nuisances(x[train], t[train], y[train])
            e, mu1, mu0 = _predict_nuisances(model, x[test])
            e_all[test], mu1_all[test], mu0_all[test] = e, mu1, mu0
```

The TMLE fluctuation targets the observed-data regression first, then applies
the same $\varepsilon$ shift arm-wise with $1/e$ and $-1/(1-e)$:

```python
    q1 = np.clip((mu1 - lo) / span, 1e-4, 1.0 - 1e-4)
    q0 = np.clip((mu0 - lo) / span, 1e-4, 1.0 - 1e-4)
    star1 = _sigmoid(np.log(q1 / (1 - q1)) + eps / e)
    star0 = _sigmoid(np.log(q0 / (1 - q0)) - eps / (1.0 - e))
    return float((star1.mean() - star0.mean()) * span)
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| Nuisance fit (logistic 250 steps + 2 ridges) | $Ond)$ per step, $O(nd^2)$ ridges | $O(nd)$ |
| `aipw` | one nuisance fit | $O(n)$ scores |
| `tmle` | one fit plus 20 Newton steps at $O(n)$ | $O(n)$ |
| Cross-fitted variants | $K$ nuisance fits | $O(n)$ plus fold store |

Here $d$ is the basis width ($2d_x + 1$ in the original covariates). Cross-fitting
multiplies the nuisance cost by the number of folds; everything after that is
linear in $n$.

## Failure modes

1. **Both nuisances wrong.** Double robustness is not triple robustness: if
   both $\hat{e}$ and $\hat{\mu}$ are misspecified, equation (3) is not small.
   The demo truth is quadratic, which the basis spans exactly — a harder truth
   would separate the variants.
2. **Limited basis.** $[1, x, x^2]$ has no interactions and clips $z^2$ at 25.
   Assignment or outcome surfaces with interaction structure are approximated,
   and the product remainder in (3) stops being negligible.
3. **Propensity clipping.** Scores are clipped to $[0.02, 0.98]$. That bounds
   the weights but silently changes the estimand's weighting under poor
   overlap; inspect $\hat{e}$ before trusting the clip.
4. **TMLE scaling fragility.** The fluctuation rescales $Y$ by the sample
   min/max. With heavy-tailed continuous outcomes the scaled regression is
   dominated by extremes, and on this demo $\varepsilon \approx 0$, so TMLE
   and AIPW coincide at 2.004 — the targeting step has nothing to correct.
5. **Score standard errors.** The reported SE is the empirical scale of the
   scores divided by $\sqrt{n}$. It is justified by orthogonality plus
   cross-fitting; with slow nuisances it understates uncertainty.

## Applications

- **Observational ATE with measured confounders.** AIPW/DML is the default
  when both nuisance models are plausible but neither is trusted.
- **Binary and bounded outcomes.** TMLE's plug-in-after-fluctuation respects
  outcome bounds by construction.
- **Machine-learned nuisances.** Cross-fitting (`dml`) is what licenses
  regularised or ensemble nuisance fits without own-observation bias.
- **Honest reporting.** `orthogonal_scores` exposes the per-unit scores whose
  mean and spread are the estimate and its SE — nothing hidden.

## References

- Robins, J. M., Rotnitzky, A. & Zhao, L. P. (1994). Estimation of regression
  coefficients when some regressors are not always observed. *Journal of the
  American Statistical Association* 89 — augmented IPW and double robustness.
- Bang, H. & Robins, J. M. (2005). Doubly robust estimation in missing data and
  causal inference models. *Biometrika* 92(4) — TMLE's targeted fluctuation.
- Chernozhukov, V. et al. (2018). Double/debiased machine learning for
  treatment and structural parameters. *The Econometrics Journal* 21(1) —
  Neyman orthogonality and cross-fitting.
