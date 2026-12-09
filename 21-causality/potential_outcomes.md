# Potential outcomes

`potential_outcomes.py` · Causality · Tier 1 · 6 variants

## Intuition

In the demo the naive difference in means is 2.394 while the recovered average
treatment effect is 1.004 against a true ATE of 1.000, because treatment was
assigned preferentially to units that would have done well anyway. The whole
atom exists to separate that selection effect from the effect of treatment
itself: each unit has two potential outcomes, only one is observed, and every
estimator here is a different way of imputing the missing one.

## Variants

| Variant | Estimand | Data needed | When to pick it |
|:--|:--|:--|:--|
| `ate` | average treatment effect | covariates, one outcome per unit | the population-average effect is the question |
| `att` | average effect on the treated | covariates | the policy already applies to the treated group |
| `cate` | conditional average treatment effect | covariates | effects may differ by subgroup; same fit as `ate`, different average |
| `sate` | sample average treatment effect | both potential outcomes per unit | oracle checks and simulations only |
| `randomized` | ATE under random assignment | treatment and outcome | a randomised trial; no adjustment needed |
| `observational` | treatment coefficient in a linear model | covariates | a quick adjusted regression with a linear outcome model |

`ate`, `att` and `cate` fit identical outcome regressions; they differ only in
the population the conditional effects are averaged over. `randomized` ignores
covariates entirely, which is the correct behaviour under random assignment and
the wrong behaviour under confounding — the demo's randomised arm gives 1.091
with Neyman SE 0.054 on the same potential outcomes that yield 2.394 naively.

## Derivation

Each unit $i$ has potential outcomes $Y_i(1)$ and $Y_i(0)$, and the observed
outcome is

$$
Y_i = T_iY_i(1) + (1-T_i)Y_i(0),
\qquad (1)$$

so exactly one potential outcome is missing per unit. The sample average
treatment effect is the mean of the individual differences,

$$
\mathrm{SATE} = \frac{1}{n}\sum_{i=1}^{n}\bigl(Y_i(1)-Y_i(0)\bigr),
\qquad (2)$$

and its population counterpart is $\mathrm{ATE} = \mathbb{E}[Y(1)-Y(0)]$. The
three averages used in the file are

$$
\begin{aligned}
\mathrm{ATE} &= \mathbb{E}[\tau(X)], &
\tau(x) &= \mathbb{E}[Y(1)-Y(0)\mid X=x], \\
\mathrm{ATT} &= \mathbb{E}[\tau(X)\mid T=1], &
\mathrm{SATE} &= \frac{1}{n}\sum_i \tau_i .
\end{aligned}
\qquad (3)$$

G-computation identifies the conditional effect from the two arm-specific
outcome regressions $\mu_t(x) = \mathbb{E}[Y \mid X=x, T=t]$:

$$
\tau(x) = \mu_1(x) - \mu_0(x),
\qquad (4)$$

which requires consistency, conditional exchangeability
($Y(0),Y(1) \perp T \mid X$) and overlap ($0 < P(T=1\mid X) < 1$). Under random
assignment the difference in means is unbiased without any model,

$$
\mathbb{E}\!\left[\bar{Y}_1 - \bar{Y}_0\right] = \mathrm{ATE},
\qquad (5)$$

with Neyman variance from the two arm variances. The `observational` variant
instead fits

$$
Y = \alpha + \tau T + X\beta + \varepsilon,
\qquad (6)$$

and reports the coefficient on $T$; this equals a causal effect only if the
linear model is correctly specified and no unmeasured confounder remains.

## Code walkthrough

The realised difference in means is the baseline every other variant is judged
against:

```python
def diff_in_means(treatment: np.ndarray, outcome: np.ndarray) -> float:
    """Difference in sample means between arms. Shapes: (n,), (n,) -> float."""
    treated = outcome[treatment == 1.0]
    control = outcome[treatment == 0.0]
    return float(treated.mean() - control.mean())
```

The observational variant is a single ridge regression; the treatment
coefficient at index 1 is the reported effect:

```python
            design = np.column_stack([np.ones(len(t)), t, x])
            self._ols_coef = _ridge_fit(design, y, self.ridge)
            self.effect_ = float(self._ols_coef[1])
```

The subtraction of the two arm regressions is equation (4); the three variants
then average the same conditional effects over different populations:

```python
        full = _design(x)
        self._coef1 = _ridge_fit(full[t == 1.0], y[t == 1.0], self.ridge)
        self._coef0 = _ridge_fit(full[t == 0.0], y[t == 0.0], self.ridge)
        cate = self._cate_from_models(x)
        if self.variant == "att":
            self.effect_ = float(cate[t == 1.0].mean())
        else:
            self.effect_ = float(cate.mean())
```

The non-obvious line is the last branch: `cate` and `ate` share the same
`else`, because the ATE is the mean of the CATE over everyone measured.

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `randomized`, `sate` | $O(n)$ | $O(n)$ |
| Arm regressions (`ate`/`att`/`cate`) | $O(nd^2 + d^3)$ per arm | $O(nd)$ |
| `observational` | $O(nd^2 + d^3)$ | $O(nd)$ |
| `predict_cate` on $m$ rows | $O(md)$ | $O(m)$ |

The cubic term is the normal-equation solve in dimension $d+1$; it dominates
only when $d$ is comparable to $n$.

## Failure modes

1. **Unmeasured confounding.** `observational` and g-computation both assume
   exchangeability given the measured covariates. In the demo the linear
   observational fit gives 1.062 against a true 1.000 even with the correct
   covariates, because the outcome model is only approximately linear; with a
   hidden confounder the bias is unbounded. Diagnose with covariate balance
   and sensitivity analysis (`sensitivity.py`).
2. **No overlap.** If some covariate region has $P(T=1\mid X) \approx 0$, the
   arm regression extrapolates $\mu_1(x)$ there and the ATE is model-driven,
   not data-driven. Check fitted propensities before trusting `ate`.
3. **Target mismatch.** The ATT here is 1.539 while the ATE is 1.004 on the
   same data; reporting the ATT as if it were the ATE is a 0.5 error. The
   file labels the populations precisely because this confusion is common.
4. **`sate` is an oracle.** It needs both potential outcomes for every unit,
   which no real dataset has. It exists for simulation checks, where the
   sample truth 1.026 is known exactly.
5. **Linear outcome models.** G-computation with a ridge-linear $\mu_t$ is
   wrong under nonlinearity; the meta-learners in `meta_learners.py` make the
   same point with richer bases.

## Applications

- **Randomised trials.** `randomized` is the textbook analysis: difference in
  means, Neyman standard errors, no modelling choices to defend.
- **Observational policy evaluation.** `ate`/`att` with measured confounders
  adjusted by regression is the default first pass before propensity or
  doubly robust methods.
- **Targeting.** `cate` with `predict_cate` ranks units by expected gain for
  outreach and uplift decisions.
- **Simulation ground truth.** `sate` validates estimators on synthetic
  potential outcomes where the sample estimand is known to machine precision.

## References

- Neyman, J. (1923). On the application of probability theory to agricultural
  experiments. *Statistical Science* (1990 translation) — the potential-outcomes
  variance for randomised designs.
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized
  and nonrandomized studies. *Journal of Educational Psychology* 66(5) —
  the assignment mechanism and ignorability.
- Imbens, G. W. & Rubin, D. B. (2015). *Causal Inference for Statistics, Social,
  and Biomedical Sciences*. Cambridge University Press — the estimand
  taxonomy used here.
