# Generalised additive models — backfitting, logistic, tGAM

`gam.py` · Linear models · Tier 2 · 6 variants

On $n = 600$ points with $y = 2 + \sin(2\pi x_1) +
(x_2 - 0.5)^2 + 1.5(x_3 - 0.5) + \varepsilon$ (sd 0.2), backfitting
and the joint penalised solve agree to 0.0000 in predictions and
recover all three components at correlations 0.9994, 0.9757 and
0.9993, test RMSE 0.0367. The interaction variant cuts RMSE from
0.1717 (additive only) to 0.0256 on a pure product term; logistic
GAM reaches AUC 0.833 and probability RMSE 0.0476; tGAM halves
Gaussian backfitting's error under $t_3$ noise (0.0431 vs 0.0991).

| Variant | Demo result |
|:--|:--|
| `backfitting` | RMSE 0.0367, component correlations ≥ 0.9757 |
| `penalized` | identical predictions (max diff 0.0000) |
| `interactions` | RMSE 0.0256 vs additive-only 0.1717 |
| `by_variable` | linear third component, RMSE 0.0332 |
| `logistic_gam` | AUC 0.833, Brier 0.1629 vs null 0.2436 |
| `tgam` | RMSE 0.0431 vs Gaussian 0.0991 under $t_3$ |

## Intuition

### Curves you can point at

A GAM writes the predictor as a sum of one curve per variable,
$\eta = b + \sum_j f_j(x_j)$. Each $f_j$ is a centred B-spline
basis with a roughness penalty, so the model stays interpretable
(component plots mean something) while the shapes remain free. The
centring puts every component's constant into the intercept, which
is what "recovered up to a constant" means operationally.

### Alternating solves, one joint answer

Backfitting updates one component at a time against the partial
residual; the penalised variant solves the same system jointly.
With identical bases and penalties they converge to the same
estimates — the demo's 0.0000 agreement is a check, not a
coincidence. Backfitting earns its keep when blocks are many or
when weights change (logistic IRLS, $t$ weights), where refitting
one block at a time is cheaper than rebuilding the joint system.

## Variants

| Variant | Mechanism |
|:--|:--|
| `backfitting` | alternating penalised smoothers |
| `penalized` | one joint penalised solve |
| `interactions` | tensor blocks for every pair |
| `by_variable` | per-column smooth/linear/none spec |
| `logistic_gam` | Bernoulli logit, IRLS plus backfitting |
| `tgam` | $t_\nu$ errors, robust weights |

`by_variable` requires a spec of `"smooth"`, `"linear"` or
`"none"` per column and is refused for other variants. Interaction
blocks use quadratic marginals (degree 2) regardless of the
main-effect degree.

## Derivation

### Additive penalised fit

Each smooth component contributes $\Phi_j \beta_j$ with
$\Phi_j$ column-centred on the training data and a
second-difference penalty $P_j = D_2^{\mathrm{T}}D_2$:

$$
\min_{b, \beta} \sum_i w_i
\left(z_i - b - \sum_j \Phi_{j,i}\beta_j\right)^2
+ \lambda \sum_j \beta_j^{\mathrm{T}} P_j \beta_j,
\qquad (1)$$

where $z$ is the response (or working response) and $w$ optional
weights. The centred bases make $\sum_i \Phi_{j,i} = 0$, fixing
the additive constants into $b$.

### Backfitting update

Given all other components, component $j$ fits the partial
residual $r_j = z - (\eta - \Phi_j\beta_j)$ by one penalised
weighted solve,

$$
\beta_j \leftarrow
\left(\Phi_j^{\mathrm{T}} W \Phi_j + \lambda P_j\right)^{-1}
\Phi_j^{\mathrm{T}} W r_j,
\qquad (2)$$

then $\eta$ is updated by the difference and the intercept absorbs
the weighted mean residual. Cycling to a tolerance on the relative
change in $\eta$ gives the joint solution of (1) blockwise.

### Logistic GAM

For Bernoulli $y$ with logit link, IRLS alternates computing
$p = \mathrm{sigmoid}(\eta)$, weights $w = p(1-p)$ (floored at
$10^{-8}$), and working response
$z = \eta + (y - p)/w$, with a backfitting solve per outer step.
`predict` returns probabilities, `decision_function` the raw
$\eta$, and `predict_proba` the two-column form.

### tGAM weights

Student-$t_\nu$ errors yield EM-style weights for the Gaussian
backfit,

$$
w_i = \frac{\nu + 1}{\nu + (r_i/s)^2},
\qquad (3)$$

with $s$ a MAD scale re-estimated each outer iteration (floored at
$10^{-6}$). Large residuals are downweighted smoothly rather than
discarded, which is why the demo's error halves relative to the
Gaussian backfit under $t_3$ contamination.

### Interactions

A pair term is the tensor product of quadratic marginal B-splines
with grid second-difference penalties along both axes. In the
demo, a pure product $2(x_1 - 0.5)(x_2 - 0.5)$ is invisible to the
additive fit (RMSE 0.1717, essentially the term's own size) and
recovered by the tensor block (RMSE 0.0256).

## Code walkthrough

The second-difference penalty matrix:

```python
def _diff_penalty(m: int) -> np.ndarray:
    if m < 3:
        return np.eye(m) * 1e-6
    D = np.zeros((m - 2, m))
    for i in range(m - 2):
        D[i, i:i + 3] = [1.0, -2.0, 1.0]
    return D.T @ D
```

One backfitting sweep is equation (2):

```python
                partial = z - (eta - Phi @ betas[j])
                XtW = Phi.T * w
                A = XtW @ Phi + self.lam * P \
                    + 1e-8 * np.eye(Phi.shape[1])
```

The joint solve stacks intercepts and blocks:

```python
        design = np.column_stack([np.ones(len(z)), Phi])
        pen = np.zeros((design.shape[1], design.shape[1]))
        start = 1
        for P in penalties:
            m = P.shape[0]
            pen[start:start + m, start:start + m] = self.lam * P
```

and the logistic IRLS weights one outer step:

```python
                p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
                w = np.maximum(p * (1 - p), 1e-8)
                z = eta + (y - p) / w
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `backfitting` | $O(\text{cycles} \cdot \sum_j n m_j^2)$ | $O(n \sum_j m_j)$ |
| `penalized` | $O(n M^2 + M^3)$, $M = \sum_j m_j$ | $O(nM)$ |
| `interactions` | $O(n M^2)$ with tensor blocks | $O(nM)$ |
| `logistic_gam` / `tgam` | outer $\times$ backfit cost | as backfitting |

## Failure modes

1. **Concurvity.** When one smooth can be written as a combination
   of others, components are not individually identified even
   though predictions are. Component correlations in the demo are
   high because the design is honest; correlated real covariates
   will not be so kind.
2. **Fixed $\lambda$, fixed knots.** Penalisation strength and
   knot counts are chosen by the caller, not by GCV or REML here.
   Too little penalty chases noise; too much straightens real
   curvature. The demo's $\lambda = 1$ is a checked value, not a
   universal default.
3. **Constants live in the intercept.** Centred bases mean
   component curves are identified only up to the centring; the
   demo's correlation check (constant-invariant) is the right way
   to assess recovery, and raw levels should not be over-read.
4. **Logistic separation.** Perfectly separable data send $\eta$
   to $\pm\infty$; weights floor at $10^{-8}$ and $\eta$ clips at
   $\pm 30$, so probabilities saturate rather than diverge — but
   the fit is still not meaningful on separable data.
5. **Quadratic-marginal interactions.** Pair blocks are degree-2
   tensor products with the shared `n_knots`; very wiggly
   interactions need more knots than main effects intuition
   suggests, and the penalty budget is shared via one `lam`.

## Applications

Interpretable risk modelling (credit scoring with monotone-ish
component curves), epidemiology dose-response, environmental
exposure surfaces, and any setting where "how does risk change
with this variable, holding others fixed" is the actual question.

## References

- Hastie and Tibshirani (1986), *Generalized Additive Models*.
  Statistical Science.
- Buja, Hastie and Tibshirani (1989), *Linear Smoothers and
  Additive Models*. Annals of Statistics.
- Wood (2017), *Generalized Additive Models: An Introduction
  with R*, CRC Press.
- Eilers and Marx (1996), *Flexible Linear Modelling with
  P-splines*. Statistical Science.
- McCullagh and Nelder (1989), *Generalized Linear Models*,
  Chapman and Hall, chapter 4.
