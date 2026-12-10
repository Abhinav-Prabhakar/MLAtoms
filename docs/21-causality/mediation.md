# Mediation

`mediation.py` · Causality · Tier 3 · 4 variants

## Intuition

The truth decomposes as direct 1.000, indirect 1.200, total 2.200, and every
variant here returns NDE 0.992, NIE 1.150, total 2.141. The mediator carries
$a \approx 0.77$ of treatment's effect into the outcome path with
$b \approx 1.5$, and all four variants coincide because the demo models are
linear with no treatment–mediator interaction — under those conditions the
product-of-coefficients, the mediation formula and the interventional
analogue are algebraically the same number.

## Variants

| Variant | Estimand | Needs cross-world assumption? | When to pick it |
|:--|:--|:--|:--|
| `natural_effects` | natural direct and indirect effects | yes | a mechanistic decomposition into $a\times b$ vs direct is wanted |
| `mediation_formula` | Pearl's mediation functional, evaluated by residual shifting | yes | the nonparametric identification formula is wanted explicitly |
| `interventional_effects` | randomised interventional analogues | no cross-world independence | mediator–outcome confounding by a treatment-induced variable is present |
| `sensitivity` | indirect effect as a function of residual correlation $\rho$ | reports the failure, does not assume it away | how much unmeasured mediator–outcome confounding would erase the NIE |

## Derivation

With binary treatment $T$, mediator $M$ and outcome $Y$, write $Y_{t,m}$ for
the outcome under treatment $t$ and mediator value $m$, and $M_t$ for the
mediator under treatment $t$. The natural direct effect holds the mediator
at its no-treatment value while switching treatment,

$$
\mathrm{NDE} = \mathbb{E}[Y_{1,M_0} - Y_{0,M_0}],
\qquad (1)$$

and the natural indirect effect switches the mediator while holding
treatment on,

$$
\mathrm{NIE} = \mathbb{E}[Y_{1,M_1} - Y_{1,M_0}],
\qquad (2)$$

so that $\mathrm{NDE} + \mathrm{NIE} = \mathbb{E}[Y_{1,M_1} - Y_{0,M_0}]$ is
the total effect. Pearl's mediation formula identifies the cross-world mean
$\mathbb{E}[Y_{t,M_{t'}}]$ from observational regressions,

$$
\mathbb{E}[Y_{t,M_{t'}}] =
\int\!\!\int \mathbb{E}[Y\mid T=t, M=m, X=x]\,dP(m\mid T=t', X=x)\,dP(x),
\qquad (3)$$

evaluated here by shifting each unit's mediator residual: the counterfactual
mediator under $t'$ keeps the unit's own fitted residual, then the outcome
model predicts under $t$. The `interventional_effects` variant breaks the
cross-world dependence by permuting mediator residuals across units (seeded),
which targets the randomised interventional analogue instead of the natural
effect. In the linear, no-interaction case all of this collapses to the
product method: with mediator model $M = \alpha_0 + aT + \ldots$ and outcome
model $Y = \beta_0 + c'T + bM + \ldots$,

$$
\mathrm{NDE} = c', \qquad \mathrm{NIE} = a\,b, \qquad \text{total} = c' + ab.
\qquad (4)$$

Sensitivity follows the linear Imai-style calculation: if mediator and
outcome errors correlate at $\rho$, the $b$ path is biased by roughly
$\rho\,\mathrm{sd}(e_Y)/\mathrm{sd}(e_M)$, giving

$$
\mathrm{NIE}(\rho) = a\left(b - \rho\,\frac{\mathrm{sd}(e_Y)}{\mathrm{sd}(e_M)}\right),
\qquad \rho_{\mathrm{crit}} = b\,\frac{\mathrm{sd}(e_M)}{\mathrm{sd}(e_Y)},
\qquad (5)$$

the value at which the indirect effect vanishes. In the demo
$\rho_{\mathrm{crit}} = 1.360$ — outside the attainable range for a
correlation, which is itself informative.

## Code walkthrough

The two regressions and the product decomposition are fit once, for every
variant:

```python
        self.a_coef_ = float(m_coef[1])
        self.direct_coef_ = float(y_coef[1])
        self.b_coef_ = float(y_coef[2])
        self.nde_ = self.direct_coef_
        self.nie_ = float(self.a_coef_ * self.b_coef_)
        self.total_ = float(self.nde_ + self.nie_)
```

The mediation formula shifts residuals rather than resampling the mediator:

```python
                design_m = _design(np.full(len(t), a_prime), x)
                m_cf = design_m @ self._m_coef + m_resid
                means[(a, a_prime)] = self._outcome_mean(
                    y_coef, a, m_cf, x)
```

The interventional analogue differs by exactly one line — the residual is
permuted across units before reuse:

```python
        rng = np.random.default_rng(self.seed)
        permuted = m_resid[rng.permutation(len(t))]
        means = {}
        for a in (0.0, 1.0):
            for a_prime in (0.0, 1.0):
                design_m = _design(np.full(len(t), a_prime), x)
                m_draw = design_m @ self._m_coef + permuted
```

Sensitivity is equation (5) evaluated on a grid:

```python
        self.rho_crit_ = float(self.b_coef_ * sd_m / sd_y)
        curve = {}
        for rho in (-0.6, -0.3, 0.0, 0.3, 0.6):
            b_rho = self.b_coef_ - rho * sd_y / sd_m
            curve[float(rho)] = float(self.a_coef_ * b_rho)
        self.sensitivity_curve_ = curve
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| Mediator and outcome OLS fits | $O(nk^2)$ each | $O(nk)$ |
| `natural_effects` | the two fits only | $O(1)$ extra |
| `mediation_formula`, `interventional_effects` | four mean predictions at $O(nk)$ | $O(n)$ |
| `sensitivity` | residual scales plus five grid points | $O(1)$ |

## Failure modes

1. **Sequential ignorability is doing the work.** Natural effects need no
   unmeasured treatment–mediator, treatment–outcome or mediator–outcome
   confounding, and no treatment-induced mediator–outcome confounder.
   `sensitivity` quantifies the last-but-one failure for the indirect
   effect only; it does not rescue the direct effect.
2. **Linearity and no interaction.** Every variant assumes linear models
   with no $T\times M$ term. With an interaction, NDE and NIE depend on
   the reference level and the product $ab$ is wrong; the mediation
   formula as coded would also need the interaction in the outcome design.
3. **Variants coincide here by construction.** NDE 0.992 / NIE 1.150 from
   all four is an algebraic identity under the demo's linear truth, not
   four independent corroborations. Nonlinear or interacted data would
   separate them.
4. **Interventional permutation is one seeded draw.** A single permutation
   of residuals adds Monte Carlo noise of order $1/\sqrt{n}$ to the means;
   averaging over many permutations would be stabler.
5. **$\rho_{\mathrm{crit}}$ outside $[-1,1]$ cuts both ways.** A value of
   1.360 says no attainable mediator–outcome error correlation erases the
   NIE in this linear calculation — but confounding need not act only
   through that correlation channel.

## Applications

- **Mechanism decomposition.** How much of a training programme's effect
  runs through skills ($M$) versus direct placement ($T\to Y$)?
- **Surrogate mediators.** Whether an intermediate endpoint carries the
  effect needed for a valid surrogate-outcome argument.
- **Policy levers.** If the NIE dominates, intervening on the mediator
  itself is the efficient lever; if the NDE dominates, it is not.
- **Robustness reporting.** The $\rho$ curve is a compact sensitivity
  statement reviewers can argue with.

## References

- Pearl, J. (2001). Direct and indirect effects. *Proceedings of UAI* —
  the mediation formula and cross-world counterfactuals behind (3).
- Imai, K., Keele, L. & Tingley, D. (2010). A general approach to causal
  mediation analysis. *Psychological Methods* 15(4) — the $\rho$
  sensitivity analysis of (5).
- VanderWeele, T. J. (2015). *Explanation in Causal Inference*. Oxford
  University Press — natural vs interventional effects and their
  identifying assumptions.
