# Sensitivity analysis

`sensitivity.py` · Causality · Tier 3 · 4 variants

## Intuition

An observed risk ratio of 2.0 (1.6, 2.5) needs an unmeasured confounder with
E-value 3.414 to explain it away, and 2.580 to move the interval to include
1. A sample of matched pairs gives $p = 3.30\times10^{-32}$ at $\Gamma = 1$
but the conclusion survives hidden bias up to a critical
$\Gamma_{\mathrm{crit}} = 3.55$. In the regression demo the adjusted
coefficient is 2.117 against a true 1.000 — a hidden confounder is really
present — with robustness value 0.462, while the negative-control outcome
calibrates the estimate to 1.016. Each variant answers "how much hidden
bias would change the answer?" in its own units.

## Variants

| Variant | Input | Headline (`effect_`) | When to pick it |
|:--|:--|:--|:--|
| `e_value` | scalar estimate with optional interval | E-value | any effect on a risk-ratio (or converted SMD) scale |
| `rosenbaum` | matched `pairs=` of binary outcomes | critical $\Gamma$ | a matched-pairs design with possible hidden bias |
| `omitted_variable_bounds` | regression data $(T, Y, X)$ | conservative effect at `benchmark_r2` | linear-model coefficients with partial-$R^2$ benchmarks |
| `negative_control` | $(T, Y, X)$ plus a negative-control outcome | calibrated effect $\beta_Y - \beta_{\mathrm{NCO}}$ | a placebo outcome sharing the bias is available |

One `fit` entry point dispatches by variant, and `effect_` always holds the
variant's headline number in the table's right-hand column.

## Derivation

The E-value for a risk ratio $\mathrm{RR} \ge 1$ is the minimum strength,
on the risk-ratio scale, that an unmeasured confounder would need with
both treatment and outcome to explain the estimate away,

$$
E = \mathrm{RR} + \sqrt{\mathrm{RR}\,(\mathrm{RR}-1)},
\qquad (1)$$

with $\mathrm{RR}$ inverted when below 1, and — for standardised mean
differences — the conversion $\mathrm{RR} \approx \exp(0.91\,d)$ applied
first. The interval E-value inserts the confidence limit nearest 1.
Rosenbaum bounds posit that matched units' treatment odds may differ by a
factor $\Gamma \ge 1$ due to hidden bias; under that bias the sign test on
$b$ discordant pairs favouring treatment is bounded by a binomial tail,

$$
p(\Gamma) = P\!\left(\mathrm{Bin}\!\left(b+c,\ \tfrac{\Gamma}{1+\Gamma}\right) \ge b\right),
\qquad (2)$$

computed exactly for $b+c \le 2000$ and by normal approximation above.
$\Gamma_{\mathrm{crit}}$ is the largest $\Gamma$ with $p(\Gamma)$ still at
most $\alpha$. Omitted-variable bounds (Cinelli–Hazlett style) parameterise
a hidden confounder by its partial $R^2$ with treatment
($r^2_{D\sim U\mid X}$) and with outcome; at equal partial $R^2$ value $r^2$
the bias of the coefficient is

$$
|\mathrm{bias}| = \sqrt{\frac{r^4}{1-r^2}}\cdot\frac{\mathrm{sd}(\hat\varepsilon_Y)}{\mathrm{sd}(\tilde D)},
\qquad (3)$$

tabulated as bounds over $r^2 \in \{0, 0.05, \ldots, 0.5\}$. The robustness
value solves for the equal partial $R^2$ that would shrink the coefficient
to zero: with $f^2 = t^2/\mathrm{df}$,

$$
\mathrm{RV} = \frac{-f^2 + \sqrt{f^4 + 4f^2}}{2},
\qquad (4)$$

i.e. the positive root of $r^2/(1-r) = f^2$ where $r$ is the partial
correlation scale solved in the code as $\mathrm{RV}$ from $f^2$; the
significance version replaces $|t|$ by $|t| - 1.959964$. The negative
control regresses a negative-control outcome (known not to respond to
treatment, but exposed to the same confounding) on treatment, and subtracts:

$$
\hat\tau_{\mathrm{cal}} = \hat\beta_Y - \hat\beta_{\mathrm{NCO}},
\qquad (5)$$

which is valid only under the equal-bias assumption that the same additive
bias hits $Y$ and the NCO — an assumption, not a theorem.

## Code walkthrough

Equation (1) is two lines, with the protective inversion folded in:

```python
    if rr < 1.0:
        rr = 1.0 / rr
    if rr == 1.0:
        return 1.0
    return float(rr + math.sqrt(rr * (rr - 1.0)))
```

The exact binomial tail behind (2) works in log-space and switches to a
normal approximation only for very large pair counts:

```python
    if n > 2000:
        z = (k - 0.5 - n * p) / math.sqrt(max(n * p * (1.0 - p), 1e-300))
        return float(0.5 * math.erfc(z / math.sqrt(2.0)))
    log_terms = []
    for j in range(k, n + 1):
        log_comb = (math.lgamma(n + 1) - math.lgamma(j + 1)
                    - math.lgamma(n - j + 1))
        log_terms.append(log_comb + j * math.log(p)
                         + (n - j) * math.log1p(-p))
```

Curve (3) and the robustness values are evaluated on the fitted regression:

```python
        def bias_at(r2: float) -> float:
            return float(math.sqrt(r2 * r2 / max(1.0 - r2, 1e-12))
                         * sd_y / sd_d)

        curve = {}
        for r2 in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            bias = bias_at(r2)
            curve[r2] = (beta - bias, beta + bias)
```

Negative-control calibration is the subtraction in (5), with standard
errors combined as if the two regressions were independent:

```python
        self.estimate_ = float(coef_y[1])
        self.nco_effect_ = float(coef_n[1])
        self.nco_standard_error_ = float(se_n[1])
        self.bias_estimate_ = self.nco_effect_
        self.effect_ = float(coef_y[1] - coef_n[1])
        self.standard_error_ = float(np.sqrt(se_y[1] ** 2 + se_n[1] ** 2))
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `e_value` | $O(1)$ | $O(1)$ |
| `rosenbaum` grid search | $O(\Gamma_{\max}\cdot n_{\mathrm{disc}})$ exact-tail evaluations | $O(n_{\mathrm{disc}})$ |
| `omitted_variable_bounds` | $O(nk^2)$ regression plus $O(1)$ curve | $O(nk)$ |
| `negative_control` | two regressions at $O(nk^2)$ | $O(nk)$ |

## Failure modes

1. **E-values are scale-bound statements.** $E = 3.414$ for RR 2.0 says a
   confounder with joint risk ratios of 3.414 could explain the estimate;
   it does not say such a confounder is plausible or implausible. The
   SMD conversion $\exp(0.91d)$ is an approximation, and E-values near 1
   for the interval are easily misread as "robust".
2. **Rosenbaum's $\Gamma$ only covers assignment bias in matched pairs.**
   It assumes the matching is otherwise exact; measurement error or a
   misspecified pair structure is outside the bound. The grid search
   caps at `gamma_max = 5.0`.
3. **OVB bounds inherit the linear model.** Partial-$R^2$ bounds (3)–(4)
   are exact for linear regressions with a single omitted confounder
   acting linearly; nonlinear confounding or an outcome model already
   misspecified in $X$ breaks the accounting. Benchmarking against
   observed covariates' partial $R^2$ values is the user's job.
4. **Negative control needs equal bias.** Equation (5) subtracts bias
   estimates as if the same additive confounding hits $Y$ and the NCO
   with the same magnitude. In the demo the NCO is generated with the
   same loading (1.5) on the hidden $U$, so calibration lands at 1.016;
   unequal loadings leave residual bias, and the SEs are combined as if
   independent, ignoring covariance between the two regressions.
5. **Sensitivity is not identification.** None of the four variants
   recovers the effect under hidden bias; they bound or calibrate under
   stated assumptions. A large E-value or $\Gamma_{\mathrm{crit}}$ is
   evidence about fragility, not proof of causation.

## Applications

- **Trial and cohort reporting.** E-values are now a standard companion
  statistic for observational risk ratios.
- **Matched observational studies.** Rosenbaum bounds quantify how much
  hidden assignment bias a matched conclusion tolerates.
- **Regression robustness.** Robustness values let readers compare the
  hidden confounder needed against observed covariates' explanatory power.
- **Bias detection.** A negative control that "responds" to treatment
  (NCO beta 1.101 here) is direct evidence residual confounding is present.

## References

- VanderWeele, T. J. & Ding, P. (2017). Sensitivity analysis in
  observational research: introducing the E-value. *Annals of Internal
  Medicine* 167(4) — equation (1) and its interpretation.
- Rosenbaum, P. R. (2002). *Observational Studies*, 2nd ed. Springer,
  ch. 4 — $\Gamma$ bounds for matched pairs behind (2).
- Cinelli, C. & Hazlett, C. (2020). Making sense of sensitivity: extending
  omitted variable bias. *Journal of the Royal Statistical Society B*
  82(1) — partial-$R^2$ bounds and robustness values (3)–(4).
- Lipsitch, M., Tchetgen Tchetgen, E. & Cohen, T. (2010). Negative
  controls: a tool for detecting confounding bias. *Epidemiology* 21(3) —
  the negative-control calibration logic of (5).
