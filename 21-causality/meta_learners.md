# Meta-learners

`meta_learners.py` · Causality · Tier 2 · 6 variants

## Intuition

Every variant recovers ATE 1.016–1.018 and CATE probes near 1.000 / 3.000 /
−1.000 against the truth $\tau(x) = 1 + 2x_1$, and they nearly coincide because
the truth is linear in the basis spans used here. That coincidence is itself
the lesson of this atom: meta-learners differ in *which regression problem
they construct* for $\tau(x)$, and the differences only bite when the outcome
or effect surfaces are nonlinear, the overlap is poor, or the arm sizes are
unbalanced. The target throughout is

$$
\tau(x) = \mu_1(x) - \mu_0(x),
\qquad (1)$$

with the same ridge/logistic base learners on the basis $[1, x, x^2]$.

## Variants

| Variant | Regression constructed | Needs propensity? | When to pick it |
|:--|:--|:--|:--|
| `s_learner` | one model $\mu(x,t)$, contrasted at $t=1,0$ | no | large $n$, effect likely smooth and shared |
| `t_learner` | two models $\mu_1, \mu_0$, subtracted | no | arms have genuinely different outcome surfaces |
| `x_learner` | imputed effects per arm, regressed, blended by $e(x)$ | yes, for the blend | unbalanced arms; borrows strength across them |
| `r_learner` | Robinson residual loss for $\tau$ directly | yes | regularised CATE estimation with a good $m(x), e(x)$ |
| `dr_learner` | regression on cross-fitted DR pseudo-outcomes | yes | doubly robust CATE with honest nuisance fits |
| `causal_ml` | same cross-fitted DR pipeline as `dr_learner` | yes | exposes the fold machinery as the general recipe |

`causal_ml` is flagged honestly: with the default settings it is numerically
the same estimator as `dr_learner`, not a seventh idea. It exists so the
cross-fitting recipe is addressable by name.

## Derivation

The S-learner fits a single regression in $(x, t)$ with $t \times x$
interactions and reads off the contrast $\hat{\mu}(x,1) - \hat{\mu}(x,0)$; the
T-learner fits $\hat{\mu}_1$ and $\hat{\mu}_0$ separately and subtracts. The
X-learner imputes an effect for every observed unit from the *opposite* arm's
model, regresses the imputations within each arm, and blends by propensity:

$$
\tilde{\tau}_1 = Y - \hat{\mu}_0(X) \quad (T=1), \qquad
\tilde{\tau}_0 = \hat{\mu}_1(X) - Y \quad (T=0),
\qquad (2)$$

$$
\hat{\tau}(x) = e(x)\,\hat{\tau}_0(x) + \bigl(1-e(x)\bigr)\,\hat{\tau}_1(x),
\qquad (3)$$

so the arm model trained on more data dominates where its own arm is rare.
The R-learner writes the Robinson decomposition
$Y - m(X) = (T - e(X))\,\tau(X) + \text{noise}$, with
$m(x) = \mathbb{E}[Y \mid X=x]$, and minimises

$$
\hat{\tau} = \min_{\tau}\ \mathbb{E}\!\left[
\bigl(Y - \hat{m}(X) - (T - \hat{e}(X))\,\tau(X)\bigr)^2
\right],
\qquad (4)$$

which here is one ridge solve on the reweighted design
$\phi(x)\,(T - \hat{e}(x))$. The DR-learner instead regresses the AIPW
pseudo-outcome of `doubly_robust.py` (equation (2) there) on $x$:

$$
\hat{\tau} = \arg\min_{\tau}\ \mathbb{E}\!\left[
\bigl(\hat{\phi} - \tau(X)\bigr)^2
\right],
\qquad (5)$$

with $\hat{\phi}$ cross-fitted so the second stage is not regressing on
own-observation overfit.

## Code walkthrough

The X-learner's imputed effects are equation (2) literally:

```python
            pseudo1 = y[t == 1.0] - phi[t == 1.0] @ mu0
            pseudo0 = phi[t == 0.0] @ mu1 - y[t == 0.0]
            self._tau1 = _ridge(phi[t == 1.0], pseudo1)
            self._tau0 = _ridge(phi[t == 0.0], pseudo0)
```

The R-learner is the loss in (4) as a single ridge problem — note there is no
division by $(T - \hat e)$; the reweighting is absorbed into the design:

```python
            y_tilde = y - phi @ m_coef
            w_tilde = t - e
            design = phi * w_tilde[:, None]
            self._tau_coef = _ridge(design, y_tilde)
```

The DR pseudo-outcome is the AIPW score from `doubly_robust.py`, assembled
fold by fold:

```python
            score1 = phi_te @ mu1 + t[test] * (y[test] - phi_te @ mu1) / e
            score0 = phi_te @ mu0
            score0 = score0 + (1.0 - t[test]) * (y[test] - phi_te @ mu0) / (1 - e)
            pseudo[test] = score1 - score0
```

Prediction dispatches on the fit mode; the X-learner blend (3) is the return
that is easiest to get backwards:

```python
        if self._mode == "x":
            e = self._propensity(arr)
            tau1 = phi @ self._tau1
            tau0 = phi @ self._tau0
            return e * tau0 + (1.0 - e) * tau1
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `s_learner`, `t_learner` | $O(nd^2)$ ridge solves | $O(nd)$ |
| `x_learner` | two arm fits plus two effect fits | $O(nd)$ |
| `r_learner` | propensity fit plus one ridge | $O(nd)$ |
| `dr_learner`, `causal_ml` | $K$ cross-fitted nuisance fits plus final ridge | $O(nd)$ |
| `predict_cate` on $m$ rows | $O(md)$ | $O(m)$ |

## Failure modes

1. **Variants coincide on easy truths.** With $\tau$ linear in the basis, all
   six agree to 0.002 in ATE. Choosing among them from this demo alone would
   be meaningless; the differences are about where nuisance errors manifest,
   and need nonlinear truths, poor overlap, or imbalanced arms.
2. **S-learner shrinkage.** A single outcome model with a treatment indicator
   can shrink $\hat\tau$ toward zero when the base learner regularises
   $(\phi \times t)$ terms hard; the demo only asserts ordering for it.
3. **R-learner variance at the overlap edges.** Where $\hat e(x) \approx 0$
   or $1$, $(T - \hat e)$ carries almost no signal about $\tau(x)$ there, and
   the Robinson loss cannot identify the effect in that region.
4. **DR pseudo-outcome variance.** The pseudo-outcomes in (5) inherit the
   $1/\hat e$ weights; they are clipped at $\hat e \in [0.02, 0.98]$, which
   bounds but does not remove the variance inflation.
5. **`causal_ml` adds no new estimator.** It is the `dr_learner` pipeline with
   the folds exposed. Reporting both as independent corroboration would
   double-count the same calculation.

## Applications

- **Uplift modelling.** `dr_learner`/`r_learner` CATEs rank customers by
  expected incremental response for targeting decisions.
- **Policy heterogeneity.** `x_learner` is the standard choice under
  imbalanced treatment arms, common in observational policy data.
- **Trial subgroup analysis.** `t_learner` CATEs check whether a trial effect
  is concentrated in a subgroup without a parametric interaction model.
- **First-pass CATE baselines.** Comparing S/T/X/R/DR on the same base
  learners quickly shows which regression construction the data supports.

## References

- Künzel, S. R., Sekhon, J. S., Bickel, P. J. & Yu, B. (2019). Metalearners
  for estimating heterogeneous treatment effects using machine learning.
  *Proceedings of the National Academy of Sciences* 116(10) — S/T/X-learners.
- Nie, X. & Wager, S. (2021). Quasi-oracle estimation of heterogeneous
  treatment effects. *Biometrika* 108(2) — the R-learner and its loss.
- Foster, A. & Syrgkanis, V. (2019). Orthogonal statistical learning.
  *Proceedings of NeurIPS 32* — DR-learner pseudo-outcome regression.
