# Synthetic control

`synthetic_control.py` · Causality · Tier 3 · 4 variants

## Intuition

The true post-treatment effect is 5.000 and synthetic control gives 4.821
with pre-treatment RMSPE 0.121; the top fitted donor weights are 0.374,
0.149, 0.130, 0.125 against true weights 0.5/0.3/0.2 on the first three
donors. One treated unit has no twin, so the counterfactual is built as a
weighted average of donor series that tracks the treated unit before
treatment, and the effect is the post-treatment gap. Re-running the method
on every donor as a placebo gives $p = 0.077$, and the conformal interval
at 90% is (3.671, 6.323).

## Variants

| Variant | Weights fitted | Inference | When to pick it |
|:--|:--|:--|:--|
| `synthetic_control` | simplex donor weights on the pre period | pre-RMSPE reported | one treated unit, good pre-treatment tracking |
| `synthetic_did` | simplex donor weights plus simplex time weights | reweighted DiD contrast | donor levels differ but changes are comparable |
| `placebo` | synthetic control refit on every donor | rank of the treated post/pre RMSPE ratio | a permutation-style significance statement is wanted |
| `conformal_inference` | synthetic control plus donor placebo gaps | placebo-gap quantile interval | an interval without asymptotic assumptions |

## Derivation

Let $Y_{1t}$ be the treated series and $Y_{jt}$ the donor series, $j\ge 2$,
over pre periods $t \le T_0$. Simplex weights $w_j \ge 0$ with
$\sum_j w_j = 1$ minimise the pre-treatment rehearsal error,

$$
\min_{w}\ \sum_{t\le T_0}\left(Y_{1t} -\sum_{j\ge2} w_jY_{jt}\right)^2
\qquad (1)$$

subject to the simplex constraints — a convex quadratic programme solved
here by projected gradient descent with the exact Lipschitz step. The
effect is the mean post-treatment gap between the treated series and its
synthetic twin,

$$
\hat\tau = \frac{1}{T-T_0}\sum_{t>T_0}\left(Y_{1t} -\sum_{j\ge2} w_jY_{jt}\right).
\qquad (2)$$

Synthetic DiD additionally fits time weights $\lambda_t$ (also on the
simplex) so that donor pre-periods resemble donor post-periods, and applies
the DiD contrast to the doubly reweighted panel,

$$
\hat\tau_{\mathrm{SDiD}} =
\bigl(\bar{Y}_{1,\mathrm{post}}^{(\lambda)} -\bar{Y}_{\mathrm{donor},\mathrm{post}}^{(\lambda)}\bigr)
-\bigl(\bar{Y}_{1,\mathrm{pre}}^{(\lambda)} -\bar{Y}_{\mathrm{donor},\mathrm{pre}}^{(\lambda)}\bigr),
\qquad (3)$$

with donor averages taken under the unit weights. Inference is exact-rank
by construction: refitting on each donor gives placebo post/pre RMSPE
ratios, and the treated unit's ratio is ranked among them,

$$
p = \frac{1+\#\{\text{placebo ratios} \ge \text{treated ratio}\}}{1+J-1},
\qquad (4)$$

while the conformal variant takes quantiles of the placebo post-period
gaps and shifts the effect by them to form an interval.

## Code walkthrough

Weights are projected gradient descent on the simplex, vectorised through
the Gram matrix — the projection is what keeps weights interpretable as a
convex combination:

```python
    gram = features @ features.T
    lipschitz = 2.0 * float(np.linalg.eigvalsh(gram).max()) + 1e-12
    weights = np.full(features.shape[0], 1.0 / features.shape[0])
    rhs = features @ target
    for _ in range(steps):
        grad = 2.0 * (gram @ weights - rhs)
        weights = _project_simplex(weights - grad / lipschitz)
    return weights
```

The synthetic series, its gap and the headline effect are equation (2):

```python
        weights = self._sc_weights(arr[:, treated_index], donor_matrix, n_pre)
        synthetic = donor_matrix @ weights
        gap = arr[:, treated_index] - synthetic
        full = np.zeros(arr.shape[1])
        full[donors] = weights
        return full, gap
```

Placebo inference refits every donor and ranks ratios; the conformal
interval shifts the effect by the 5% and 95% quantiles of placebo gaps:

```python
        self.placebo_p_ = float(
            (1.0 + np.sum(ratios_arr >= treated_ratio))
            / (1.0 + len(ratios_arr))
        )
        if self.variant == "conformal_inference":
            gaps = np.array(placebo_gaps)
            low_q, high_q = np.quantile(gaps, [0.05, 0.95])
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| One simplex fit (800 steps) | $O(800 \cdot J^2)$ Gram applications after an $O(TJ^2)$ Gram build | $O(J^2)$ |
| `synthetic_control`, `synthetic_did` | one or two simplex fits | $O(TJ)$ |
| `placebo`, `conformal_inference` | $J$ refits, so $O(J)$ times the base cost | $O(TJ)$ |
| Simplex projection per step | $O(J\log J)$ sort | $O(J)$ |

Placebo cost grows quadratically in the donor count in practice, since
each refit re-solves a $J$-dimensional programme.

## Failure modes

1. **Poor pre-treatment fit invalidates the gap.** If no convex combination
   tracks the treated unit (pre-RMSPE 0.121 here, against noise scale
   about 0.4 in the donor series), the post gap mixes effect with
   approximation error. There is no extrapolation outside the convex hull:
   a treated unit outside the donors' span cannot be matched.
2. **Few donors, coarse $p$-values.** With $J-1$ placebos the smallest
   attainable rank $p$ is $1/J$. Here $p = 0.077$ from 12 donors reflects
   that granularity, not weak evidence.
3. **Spillovers contaminate donors.** If treatment affects donor units,
   the synthetic twin moves with the treated series and the gap shrinks.
   Donor eligibility is an assumption the regression cannot test.
4. **Conformal interval assumes exchangeable placebos.** The quantile
   interval treats donor gaps as draws from the same law as the treated
   gap under no effect. Heterogeneous donor volatility makes it
   conservative for some units and anti-conservative for others.
5. **Optimiser tolerance.** Projected gradient with a fixed 800 steps is
   not an exact QP solve; near-degenerate donor pools can leave weights
   slightly off the optimum, which shows up as a small pre-RMSPE floor.

## Applications

- **Single-unit interventions.** A treated state, firm or hospital with a
  donor pool of untreated peers is the canonical design.
- **Policy case studies.** Smoking bans and regional reforms with one
  treated jurisdiction and many controls.
- **Few-treated panels.** `synthetic_did` extends the idea to several
  treated units sharing an adoption time.
- **Permutation evidence.** Placebo ranks give a finite-sample statement
  when asymptotics on one treated unit are meaningless.

## References

- Abadie, A., Diamond, A. & Hainmueller, J. (2010). Synthetic control
  methods for comparative case studies. *Journal of the American Statistical
  Association* 105 — the donor-weight estimator and placebo ranks.
- Arkhangelsky, D. et al. (2021). Synthetic difference-in-differences.
  *American Economic Review* 111(12) — the doubly weighted variant.
- Chernozhukov, V., Wüthrich, K. & Zhu, Y. (2021). An conformal approach to
  nonparametric inference. *Proceedings of AISTATS* — conformal intervals
  from placebo gaps.
