# Difference-in-differences

`diff_in_diff.py` · Causality · Tier 2 · 5 variants

## Intuition

The two-way fixed-effects estimate is 2.839 (SE 0.116) against a true effect
of 3.000, and the event study's pre-treatment coefficients are 0.125 and
−0.310 while its post-treatment mean is 2.808. Subtracting each unit's own
baseline and the common time path removes the level differences between
units; what remains is identified if treated and control units would have
followed parallel trends without treatment. A panel with a deliberate
differential trend (slope 0.6) gives a pre-trend statistic of 20.47 with
$p = 3.58\times10^{-5}$, so the test in this file does catch the violation
it is meant to catch.

## Variants

| Variant | Design | Extra state | When to pick it |
|:--|:--|:--|:--|
| `twfe` | unit and time fixed effects plus a treated-after indicator | `standard_error_` | a single adoption time, or a first pass |
| `event_study` | relative-time dummies, reference period −1 | `event_coefs_` | dynamics and pre-trends need inspecting |
| `parallel_trends_test` | TWFE point estimate plus a joint Wald test of pre-treatment coefficients | `pretrend_stat_`, `pretrend_p_` | a formal check of the identifying assumption |
| `staggered` | Callaway–Sant'Anna-style group-time effects against not-yet-treated controls | `group_time_effects_` | cohorts adopt at different times and effects may differ by cohort |
| `synthetic_did` | simplex unit and time weights around the DiD contrast | `unit_weights_`, `time_weights_` | a balanced panel with a common adoption time and a good donor pool |

## Derivation

The canonical estimator compares the treated group's change from before to
after adoption with the control group's change over the same periods,

$$
\hat\tau_{\mathrm{DiD}} =
\bigl(\bar{Y}_{T,\mathrm{post}}-\bar{Y}_{T,\mathrm{pre}}\bigr)
-\bigl(\bar{Y}_{C,\mathrm{post}}-\bar{Y}_{C,\mathrm{pre}}\bigr).
\qquad (1)$$

The regression form absorbs unit and time intercepts $\alpha_i$ and
$\lambda_t$ and estimates one coefficient on the treated-after indicator
$D_{it}$,

$$
Y_{it} = \alpha_i + \lambda_t + \tau D_{it} + \varepsilon_{it},
\qquad (2)$$

which is (1) on a balanced panel. The event study replaces $D_{it}$ by
relative-time dummies $\mathbf{1}[t - g_i = k]$ for relative period $k$,
with $k=-1$ omitted as the reference,

$$
Y_{it} = \alpha_i + \lambda_t +
\sum_{k\ne -1} \beta_k\,\mathbf{1}[t-g_i=k]
+ \varepsilon_{it},
\qquad (3)$$

so $\beta_k$ for $k<0$ are placebo effects that should be zero under
parallel trends. For staggered adoption the group-time effect for cohort
$g$ at time $t$ compares that cohort's change since the last pre period
with the same change for units not yet treated at $t$,

$$
\mathrm{ATT}(g,t) =
\mathbb{E}[Y_t - Y_{g-1}\mid G=g]
- \mathbb{E}[Y_t - Y_{g-1}\mid \text{not yet treated at } t],
\qquad (4)$$

and the headline effect averages these over group-times weighted by cohort
size. Synthetic DiD first reweights control units so their pre-treatment
average matches the treated units', and reweights pre periods so the donors'
post-minus-pre change is comparable, then applies (1) to the reweighted
panel.

## Code walkthrough

The fixed-effects design is built by hand: a constant, unit dummies, time
dummies, then the treatment (or event) columns appended last so the
coefficient of interest is the final entry:

```python
        parts = [np.ones(len(codes))]
        for j in range(1, n_units):
            parts.append((codes == j).astype(float))
        for s in range(1, n_times):
            parts.append((t_idx == s).astype(float))
        if extra is not None and extra.shape[1]:
            parts.extend(extra[:, k] for k in range(extra.shape[1]))
        return np.column_stack(parts)
```

TWFE therefore reads its effect off `coef[-1]`:

```python
            design = self._fe_design(codes, t_idx, n_units, n_times,
                                     d_col.reshape(-1, 1))
            coef, _, cov = self._ols(design, y)
            self.effect_ = float(coef[-1])
            self.standard_error_ = float(np.sqrt(max(cov[-1, -1], 0.0)))
```

The group-time estimator is equation (4) with not-yet-treated controls —
the non-obvious choice, since already-treated units are excluded from the
control pool:

```python
                controls = np.flatnonzero(
                    (adopt_unit > value) | (treated_unit == 0.0))
                if len(controls) == 0:
                    continue
                delta_treated = np.mean(
                    [cell[(j, value)] - cell[(j, pre)] for j in members])
                delta_control = np.mean(
                    [cell[(j, value)] - cell[(j, pre)] for j in controls])
```

Simplex weights are fitted by projected gradient descent with the exact
Lipschitz step from the Gram matrix, projected back onto
$w \ge 0$, $\sum_j w_j = 1$ after every step:

```python
    for _ in range(800):
        grad = 2.0 * (gram @ weights - rhs)
        weights = _project_simplex(weights - grad / lipschitz)
    return weights
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `_fe_design` construction | $O(n(U+T))$ dense dummies | $O(n(U+T))$ |
| `twfe`, `event_study` OLS | $O(n(U+T)^2)$ normal equations | $O(n(U+T))$ |
| `parallel_trends_test` | one event-study fit plus a $O(p^3)$ Wald quadratic form | $O(n(U+T))$ |
| `staggered` | $O(UT)$ cell lookups after a balanced-panel check | $O(UT)$ |
| `synthetic_did` | 800 projected-gradient steps at $O(U^2 + T^2)$ each | $O(UT)$ |

$U$ is the number of units and $T$ the number of periods. The dense dummy
design is the scaling bottleneck: it is fine for tens of units and is the
wrong tool for ten thousand.

## Failure modes

1. **Parallel trends is untestable where it matters.** Pre-treatment
   coefficients near zero (0.125, −0.310 here, joint $p = 0.188$) support
   the assumption but cannot prove post-treatment counterfactual trends
   would have matched. The violated-trend panel is caught ($p = 3.58\times10^{-5}$)
   because its violation starts before adoption.
2. **TWFE under staggered adoption with heterogeneous effects.** On the
   demo's homogeneous-effect staggered panel TWFE gives 3.024 against the
   group-time estimator's 3.008, so they agree here. With cohort-varying
   effects TWFE can weight some cohort comparisons negatively and leave the
   convex hull of the true effects; that is exactly what `staggered` avoids
   by never using already-treated units as controls.
3. **Balanced-panel and common-adoption restrictions.** `staggered` needs
   exactly one observation per unit-period and `synthetic_did` needs a
   balanced panel with a single adoption time; both refuse otherwise rather
   than silently imputing.
4. **Anticipation and spillovers.** If units react before adoption or
   treatment leaks to controls, $D_{it}$ mistimes the effect and pre-trend
   coefficients absorb the leakage. Neither is detectable from the regression.
5. **Few clusters.** Standard errors here are classical OLS errors on the
   dummy design, not cluster-robust. With few units they understate
   uncertainty; cluster by unit before quoting them.

## Applications

- **Policy rollouts.** Minimum-wage, smoking-ban and training-programme
  evaluations with staggered regional adoption are the canonical use.
- **Event-study plots.** `event_study` coefficients show dynamics and
  anticipation directly, and are the standard first diagnostic figure.
- **Few treated units.** With one treated state or firm, `synthetic_did`
  reweights donors instead of trusting the raw control average.
- **Assumption auditing.** `parallel_trends_test` turns the identifying
  assumption into a reported statistic rather than a footnote.

## References

- Bertrand, M., Duflo, E. & Mullainathan, S. (2004). How much should we
  trust differences-in-differences estimates? *Quarterly Journal of
  Economics* 119(1) — serial correlation and the need for cluster-robust
  inference.
- Callaway, B. & Sant'Anna, P. H. C. (2021). Difference-in-differences with
  multiple time periods. *Journal of Econometrics* 225(2) — group-time
  effects that motivate the `staggered` variant.
- Arkhangelsky, D. et al. (2021). Synthetic difference-in-differences.
  *American Economic Review* 111(12) — the unit- and time-weighted
  estimator behind `synthetic_did`.
- Goodman-Bacon, A. (2021). Difference-in-differences with variation in
  treatment timing. *Journal of Econometrics* 225(2) — what TWFE averages
  under staggered adoption.
