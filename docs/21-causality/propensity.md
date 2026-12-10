# Propensity scores

`propensity.py` · Causality · Tier 1 · 5 variants

## Intuition

The naive difference in means is 3.719 against a true ATE of 2.000, but
inverse-probability weighting gives 2.029 and matching 2.017: reweighting the
sample to look like a randomised trial removes almost all of the bias. The
propensity score $e(x) = P(T=1 \mid X=x)$ is a one-dimensional summary of the
confounders, and once units are compared at equal $e(x)$, or weighted by
$1/e(x)$ and $1/(1-e(x))$, the assignment behaves as if randomised.

## Variants

| Variant | Estimator | Extra state | When to pick it |
|:--|:--|:--|:--|
| `ipw` | Hajék self-normalised inverse-probability weighting | — | overlap is good and weights are tame |
| `matching` | 1-nearest-neighbour on the logit score, with replacement, both directions | matched pairs | an auditable comparison set is wanted |
| `stratification` | within-quintile differences weighted by stratum size | stratum edges | a simple, transparent adjustment |
| `trimming` | IPW after dropping $e \notin [0.05, 0.95]$ | `n_trimmed_` | extreme weights dominate; accept a changed estimand |
| `balance_check` | IPW headline plus SMDs before and after weighting | `smd_before_`, `smd_after_` | always, as a diagnostic companion to any score method |

## Derivation

The score is modelled by logistic regression on standardised covariates,

$$
e(x) = \frac{1}{1+\exp(-(\alpha + x^{\top}\beta))},
\qquad (1)$$

fitted here by full-batch gradient descent with a tiny $L_2$ penalty. Its
balancing property is that treated and control units with the same score have
the same covariate distribution, which licenses two estimators. The Hájek
(self-normalised) IPW estimator is

$$
\hat{\tau}_{\mathrm{IPW}} =
\frac{\sum_i T_iY_i/e_i}{\sum_i T_i/e_i}
-
\frac{\sum_i (1-T_i)Y_i/(1-e_i)}{\sum_i (1-T_i)/(1-e_i)},
\qquad (2)$$

where self-normalisation divides by the realised weight sums rather than $n$,
which stabilises the estimate when some weights are large. Stratification
partitions by score quintiles and averages within-stratum differences,

$$
\hat{\tau}_{\mathrm{strat}} = \sum_{s=1}^{5} \frac{n_s}{n}
\left(\bar{Y}_{s1} - \bar{Y}_{s0}\right),
\qquad (3)$$

leaving residual confounding inside each stratum. Balance is measured by the
standardised mean difference per covariate,

$$
\mathrm{SMD}_j =
\frac{\bar{X}_{1j} - \bar{X}_{0j}}
{\sqrt{\tfrac{1}{2}\left(\mathrm{Var}_1(X_j) + \mathrm{Var}_0(X_j)\right)}},
\qquad (4)$$

computed with and without the IPW weights; in the demo the largest absolute
SMD falls from 0.766 to 0.019.

## Code walkthrough

The score model is deliberately plain: logistic regression by gradient descent
on standardised covariates, with scores clipped away from 0 and 1:

```python
def _fit_logistic(design: np.ndarray, target: np.ndarray, steps: int) -> np.ndarray:
    """L2-light logistic regression by full-batch gradient descent."""
    coef = np.zeros(design.shape[1])
    for _ in range(steps):
        grad = design.T @ (_sigmoid(design @ coef) - target) / len(target)
        grad[1:] += 1e-4 * coef[1:]
        coef -= 0.5 * grad
    return coef
```

IPW is equation (2) verbatim — note both normalising sums, not $n$:

```python
    @staticmethod
    def _ipw(e: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
        mean1 = np.sum(t * y / e) / np.sum(t / e)
        mean0 = np.sum((1.0 - t) * y / (1.0 - e)) / np.sum((1.0 - t) / (1.0 - e))
        return float(mean1 - mean0)
```

Matching works on the logit of the score, in both directions, with
replacement — the mean of the two one-directional effects:

```python
        for idx in treated:
            nearest = control[np.argmin(np.abs(logit[control] - logit[idx]))]
            effects.append(y[idx] - y[nearest])
        for idx in control:
            nearest = treated[np.argmin(np.abs(logit[treated] - logit[idx]))]
            effects.append(y[nearest] - y[idx])
        return float(np.mean(effects))
```

`np.abs(logit[control] - logit[idx])` is the whole matching rule: distance on
the logit scale, no caliper. A caliper would refuse bad matches instead of
silently accepting the least-bad one; that refusal is exactly what
`trimming` does at the score level.

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| Logistic fit (300 steps) | $O(300\,nd)$ | $O(nd)$ |
| `ipw`, `trimming`, `balance_check` | $O(nd)$ after the fit | $O(n)$ |
| `stratification` | $O(n \log n)$ for the quantiles | $O(n)$ |
| `matching` | $O(n^2)$ worst case (all pairs scanned) | $O(n)$ |

Matching dominates: each of $n$ units scans the opposite arm for its nearest
logit neighbour. The logistic fit is a fixed 300 full-batch steps regardless
of $n$.

## Failure modes

1. **Misspecified score model.** The score here is linear-logistic only. If
   assignment depends on interactions or thresholds, balance on the fitted
   score does not imply balance on $X$. The SMD diagnostic checks the fitted
   covariates' means, not the true assignment mechanism.
2. **Extreme weights.** Near $e=0$ or $e=1$ a handful of units carry the
   estimate. Scores are clipped to $[10^{-6}, 1-10^{-6}]$ here, which bounds
   the damage but can hide a genuine overlap failure; `trimming` makes the
   exclusion explicit and changes the estimand to the trimmed population —
   its 2.059 is not quite the same target as the IPW 2.029.
3. **Residual within-stratum confounding.** Stratification gives 2.211,
   visibly worse than IPW's 2.029, because quintiles are wide and $X$ still
   varies inside them. More strata reduce the bias and raise the variance.
4. **Matching without a caliper.** Every unit gets a match, however distant.
   With poor overlap the nearest neighbour can be far away on the logit
   scale, and the pair difference is then confounded. Inspect match distances.
5. **Balance is necessary, not sufficient.** SMDs near zero (0.019 here) show
   the weighted means agree; they say nothing about an unmeasured confounder,
   which is what `sensitivity.py` is for.

## Applications

- **Observational treatment effects.** IPW and matching are the standard first
  adjustment when the confounders are measured but assignment is selective.
- **Design before analysis.** Matching on the score, before looking at
  outcomes, mimics the design stage of a randomised trial.
- **Overlap diagnosis.** The `trimming` count (58 units here) and the weight
  distribution reveal where the data cannot support a population ATE.
- **Marketing and uplift.** Propensity weighting debiases campaign reach
  effects when exposure was targeted rather than random.

## References

- Rosenbaum, P. R. & Rubin, D. B. (1983). The central role of the
  propensity score in observational studies for causal effects.
  *Biometrika* 70(1) — the balancing property and the score as a design tool.
- Stuart, E. A. (2010). Matching methods for causal inference: a review and a
  look at some recent work. *Statistical Science* 25(1) — the survey of
  matching, weighting and stratification variants.
