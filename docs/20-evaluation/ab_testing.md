# A/B testing

`ab_testing.py` · Evaluation · Tier 2 · 5 variants

## Intuition

The demo ends the peeking question with a simulation: over 2000 null
trials with five interim looks, checking $|z| > 1.96$ at every look
rejects falsely `0.137` of the time, O'Brien–Fleming boundaries reject
`0.059` of the time, and looking only at the final look gives `0.045`
against a nominal `0.050`. The other variants each buy something
specific: CUPED cuts the standard error from `0.048` to `0.015`
(variance reduction `0.91`) at a fitted $\theta = 0.907$ against a
planted `0.9`; the delta method estimates a revenue-per-pageview lift
of `0.412` against a planted `0.400` with interval `[0.389, 0.436]`;
and the Bayesian analysis puts probability `0.9996` on treatment
beating control for conversion rates planted at `0.10` versus `0.13`.

Every variant estimates the same treatment-minus-control difference.
They differ in what surrounds that estimate: how often you may look at
it, what pre-experiment information you may subtract before estimating
it, whether the estimand is a mean or a ratio, and whether the answer
is a $p$-value or a posterior probability. Picking a variant is
picking which of those surroundings matches your experiment.

## Variants

| Variant | Estimand | Extra data | Headline output |
|:--|:--|:--|:--|
| `frequentist` | mean difference | none | $z$, $p$, CI |
| `sequential` | mean difference | interim looks | look-wise $z$ tests |
| `cuped` | adjusted mean diff. | pre-period values | $\theta$, reduced SE |
| `bayesian` | posterior difference | prior choice | $P(\delta > 0)$ |
| `delta_method` | ratio difference | num./den. pairs | ratio CI |

`frequentist` is the baseline: a Welch two-sample test under a normal
approximation. Choose `sequential` when the experiment genuinely must
be monitored and stopped early; the price of looking is paid up front
in the boundaries. Choose `cuped` when a pre-experiment covariate
exists per unit, because subtracting a fitted fraction of its
deviation can remove most of the noise before the test ever sees it.
Choose `bayesian` when stakeholders ask "how likely is treatment
better, and by how much might we lose?", which is a posterior
statement a $p$-value cannot make. Choose `delta_method` when the
metric is a ratio of sums (revenue per session, clicks per impression
aggregated per user), where the ratio of two random sums needs its
own variance rather than a $t$-test on per-user ratios, which is
undefined or wildly unstable for small denominators.

## Derivation

### Welch estimate and $z$-test

With arm means $\bar{x}_T, \bar{x}_C$, sizes $n_T, n_C$ and sample
variances $s_T^2, s_C^2$, the effect and its standard error are

$$
\hat{\delta} = \bar{x}_T - \bar{x}_C, \qquad
\mathrm{SE}(\hat{\delta}) =
\sqrt{\frac{s_T^2}{n_T} + \frac{s_C^2}{n_C}}, \qquad
z = \frac{\hat{\delta}}{\mathrm{SE}(\hat{\delta})}.
\qquad (1)$$

No equal-variance assumption is made (Welch), and intervals are
$\hat{\delta} \pm z_{1-\alpha/2}\,\mathrm{SE}$ read off the same
standard error.

### CUPED variance reduction

Let $Y$ be the experiment metric and $X$ a pre-period value for the
same unit, with pooled mean $\mu_X$. The adjusted outcome

$$
Y^{adj} = Y - \theta\,(X - \mu_X), \qquad
\theta = \frac{\mathrm{Cov}(X, Y)}{\mathrm{Var}(X)},
\qquad (2)$$

has variance $\mathrm{Var}(Y^{adj}) = (1 - \rho^2)\,\mathrm{Var}(Y)$
where $\rho$ is the $X$–$Y$ correlation, and the same arm means in
expectation because the adjustment is centred. At the planted
$\rho \approx 0.95$ in the demo that factor is about $0.09$, which is
the `0.91` variance reduction observed. $\theta$ is fitted pooled
across arms so that it cannot absorb any part of the treatment effect.

### Sequential boundaries

With information fractions $t_k$ (effective sample size at look $k$
relative to the final look), the O'Brien–Fleming boundary is

$$
b_k = \frac{z_{1-\alpha/2}}{\sqrt{t_k}}, \qquad
\text{stop at the first look with } \lvert z_k\rvert > b_k.
\qquad (3)$$

Early looks need a large $|z|$ to stop (bound `4.38` at $t = 0.2$ in
the demo), the final boundary is the usual `1.96`, and the overall
Type-I error stays at $\alpha$ by alpha-spending rather than by
ignoring the interim looks. The naive `0.137` in the Intuition is the
cost of spending the same $\alpha$ five times.

### Ratio metrics by the delta method

For per-unit numerator $Y$ and denominator $D$, the arm ratio is
$R = \bar{Y}/\bar{D}$, a ratio of random quantities. Linearising
$g(\bar{Y}, \bar{D}) = \bar{Y}/\bar{D}$ around its expectation gives

$$
\mathrm{Var}(\hat{R}) \approx \frac{1}{n}\,
\frac{\mathrm{Var}(Y_i - R D_i)}{\bar{D}^{\,2}},
\qquad
\mathrm{Var}(\hat{R}_T - \hat{R}_C) =
\mathrm{Var}(\hat{R}_T) + \mathrm{Var}(\hat{R}_C),
\qquad (4)$$

where the residual $Y_i - R D_i$ is exactly the linearisation error
term per unit. This is why the demo's interval is tight: the
denominator noise largely cancels inside the residual because
revenue scales with pageviews.

### Bayesian difference

For binary outcomes with a $\mathrm{Beta}(a_0, b_0)$ prior, arm
success probabilities are $\mathrm{Beta}(a_0 + s, b_0 + n - s)$
posteriorly, and the analysis reports

$$
P(\delta > 0 \mid \text{data}) =
\frac{1}{M}\sum_{m=1}^{M} \mathbf{1}\bigl[\theta_T^{(m)} >
\theta_C^{(m)}\bigr], \qquad
\text{expected loss} = \mathbb{E}\bigl[\max(-\delta, 0)\mid
\text{data}\bigr],
\qquad (5)$$

estimated from $M$ seeded posterior draws. Non-binary arms use
independent normal posteriors for the arm means instead, with the
same draw-based summaries.

## Code walkthrough

The Welch core is shared by every normal variant:

```python
def _welch(control: np.ndarray, treatment: np.ndarray) -> tuple[float, float]:
    diff = float(treatment.mean() - control.mean())
    var = float(
        treatment.var(ddof=1) / treatment.size
        + control.var(ddof=1) / control.size
    )
    return diff, math.sqrt(max(var, 0.0))
```

Equation (1) verbatim: separate variances per arm (no pooling), so
unequal arm spreads do not distort the standard error.

CUPED fits $\theta$ pooled across both arms, then adjusts each arm
around the pooled pre-period mean:

```python
        theta = num / den
        adj_c = control - theta * (pre_c - pooled_pre_mean)
        adj_t = treatment - theta * (pre_t - pooled_pre_mean)
        estimate, se = _welch(adj_c, adj_t)
```

Centring on the pooled mean (not per-arm means) is what keeps the
adjustment from touching the treatment effect: each arm's adjustment
has the same expectation, so it cancels in the difference.

Sequential boundaries come from effective sample sizes rather than
calendar fractions:

```python
        fractions = np.array(
            [min(n_eff(c_i, t_i) / final_eff, 1.0) for c_i, t_i in snapshots]
        )
        fractions = np.maximum.accumulate(fractions)
        crit = _norm_ppf(1.0 - self.alpha / 2.0)
        boundaries = crit / np.sqrt(fractions)
```

`n_eff` is the harmonic effective size $1/(1/n_C + 1/n_T)$, so
unbalanced ramping still maps to the right information fraction in
(3); `maximum.accumulate` guards against non-monotone snapshots.

The Bayesian variant is draw-based, with a Beta posterior for binary
arms and a normal posterior otherwise:

```python
        diff_draws = draw_t - draw_c
        self.estimate_ = float(treatment.mean() - control.mean())
        self.prob_better_ = float(np.mean(diff_draws > 0.0))
```

Equation (5)'s probability is the empirical frequency of positive
draws. The draws use `self.seed`, so a refit returns the identical
posterior summary (the demo asserts this exactly).

The delta method linearises through residuals $Y_i - R D_i$ as in (4):

```python
        def ratio_and_var(num, den):
            if np.any(den == 0.0):
                raise ValueError("denominators must be non-zero")
            ratio = float(num.sum() / den.sum())
            resid = num - ratio * den
            var = float(
                resid.var(ddof=1) / (num.size * den.mean() ** 2)
            )
            return ratio, var
```

Note the ratio is a ratio of sums, $\sum Y / \sum D$, not a mean of
per-user ratios, and the variance divides by $n\bar{D}^2$ exactly as
(4) requires.

## Complexity

Let $n$ be the larger arm size, $L$ the number of sequential looks,
$M$ posterior draws.

| Variant | Fit cost | Memory |
|:--|:--|:--|
| `frequentist`, `cuped`, `delta_method` | $O(n)$ | $O(n)$ inputs |
| `sequential` | $O(Ln)$ | $O(Ln)$ snapshots |
| `bayesian` | $O(n + M)$ | $O(M)$ draws |

The normal quantile is an 80-step bisection on the erf CDF, so it is
$O(1)$ and never the bottleneck at these sizes.

## Failure modes

1. **Peeking without spending.** Reading a fixed-horizon $p$-value at
   every interim look inflates Type-I error from `0.05` to `0.137` in
   the demo simulation. `sequential` only protects the looks it is
   given; unplanned extra looks (checking "just once more" outside
   `looks`) are unprotected.
2. **CUPED with a post-treatment covariate.** Equation (2) requires
   $X$ measured before randomisation. A covariate affected by
   treatment absorbs part of the effect into $\theta (X - \mu_X)$ and
   biases $\hat{\delta}$ toward zero; the pooled fit cannot detect
   this.
3. **Ratio metrics with near-zero denominators.** If
   $\bar{D} \approx 0$, the $1/\bar{D}^2$ term in (4) explodes and the
   interval is uninformative; per-unit zero denominators raise
   immediately. Heavy-tailed denominators also break the linearisation
   behind the delta method.
4. **Normal approximation on skewed metrics.** Revenue and
   engagement metrics are usually right-skewed; (1) is a central-limit
   statement, so small samples understate the tails. The demo's
   $n = 800$ per arm is comfortable; $n = 30$ would not be.
5. **Bayesian prior sensitivity at small $n$.** With few conversions,
   the Beta prior in (5) pulls $P(\delta > 0)$ toward $0.5$ (or
   wherever the prior odds sit). The demo's $n = 5000$ per arm makes
   the likelihood dominate; report the prior alongside the probability.
6. **Constant arms.** Zero within-arm variance makes the standard
   error in (1) zero and the $z$-test is refused rather than returning
   a spurious $p = 0$; genuinely constant metrics carry no information
   about a difference anyway.

## Applications

- **Product experiments.** The frequentist test is the default
  read-out; `sequential` when a launch decision must be reversible
  mid-flight with a controlled error budget.
- **Long-running metrics with history.** CUPED when pre-period
  behaviour per user is available, which is the common case for
  retained-user products.
- **Monetisation.** The delta method for revenue per session or per
  active user, where the denominator is itself random.
- **Decision reporting.** The Bayesian variant when the price of
  being wrong (expected loss) matters more than a significance star.

## References

- Welch, *The Generalization of ‘Student’s’ Problem when Several
  Different Populations have Different Variances*, 1947, Biometrika —
  equation (1).
- Deng, Deng, Ji and Zhang, *Improving the Sensitivity of Online
  Controlled Experiments by Utilizing Pre-Experimental Data*, 2013,
  WSDM — CUPED and equation (2).
- O’Brien and Fleming, *A Multiple Testing Procedure for Clinical
  Trials*, 1979, Biometrics — the boundaries in (3).
- Oehlert, *A Note on the Delta Method*, 1992, The American
  Statistician — the ratio variance in (4).
- Gelman, Carlin, Stern, Dunson, Vehtari and Rubin, *Bayesian Data
  Analysis*, 2013, third edition, CRC Press — the posterior
  summaries in (5).
