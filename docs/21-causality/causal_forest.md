# Causal forest

`causal_forest.py` · Causality · Tier 3 · 4 variants

## Intuition

The truth is a step function, $\tau(x) = 3$ when $x_1 > 0$ and $-1$
otherwise, with ATE about 1.000. The forest gives ATE 0.937 and probe CATEs
2.87 / −0.92, the honest single tree 0.910 with 2.98 / −1.01, and the policy
tree agrees with the sign of the true CATE on 99.0% of units. Trees earn
their place when the effect surface is this discontinuous — no global
parametric form in the nuisance basis knows about the jump at $x_1 = 0$.

## Variants

| Variant | Splitting/evaluation samples | Output | When to pick it |
|:--|:--|:--|:--|
| `grf` | honest trees on subsamples, random feature subsets per node | averaged CATE | the default CATE estimator; variance-reduced honest trees |
| `honest_splitting` | split sample disjoint from leaf-value sample, one tree | single-tree CATE | interpretability of one partition matters |
| `causal_tree` | same sample for splitting and leaf values (dishonest) | single-tree CATE | a baseline showing what honesty removes |
| `policy_tree` | honest CATE tree plus a depth-2 assignment tree | CATE and 0/1 actions | the deliverable is a rule, not an estimate |

Honesty here applies to the tree split/value split. The doubly robust
pseudo-outcomes the trees regress on use full-sample ridge/logistic
nuisances on the basis $[1, x, x^2]$ — there is no cross-fitting of those
nuisances, and the pseudo-outcome stage is a simplification relative to
the GRF reference implementation, which centres outcomes and propensities
with out-of-fold forests.

## Derivation

Causal trees split to maximise heterogeneity of the treatment effect across
leaves rather than predictive fit for $Y$. Here the split criterion is the
reduction in squared error of the doubly robust pseudo-outcome $\tilde\tau_i$
(from `doubly_robust.py`, equation (2) there), so a split is kept when

$$
\Delta = \mathrm{SSE}_{\mathrm{parent}}(\tilde\tau) -\mathrm{SSE}_{\mathrm{left}}(\tilde\tau) -\mathrm{SSE}_{\mathrm{right}}(\tilde\tau) > 0
\qquad (1)$$

on the splitting sample. Honesty means leaf values are means of
$\tilde\tau$ over the disjoint estimation sample,

$$
\hat\tau_{\mathrm{leaf}} = \frac{1}{\lvert E_{\mathrm{leaf}}\rvert}\sum_{i\in E_{\mathrm{leaf}}}\tilde\tau_i,
\qquad (2)$$

which removes the bias from choosing the partition and valuing it on the
same units. The forest averages honest trees grown on subsamples with
random feature subsets per node,

$$
\hat\tau_{\mathrm{grf}}(x) = \frac{1}{B}\sum_{b=1}^{B}\hat\tau_b(x),
\qquad (3)$$

and the policy tree instead chooses leaf actions to maximise the doubly
robust value of the induced policy, comparing the arm scores
$\hat Y(1)$ and $\hat Y(0)$ leaf by leaf:

$$
a_{\mathrm{leaf}} = \mathbf{1}\bigl[\bar{\hat Y}(1) > \bar{\hat Y}(0)\bigr]_{\mathrm{leaf}}.
\qquad (4)$$

## Code walkthrough

Pseudo-outcomes are built once, by the same ridge/logistic nuisances as the
doubly robust atom:

```python
    e = np.clip(_sigmoid(phi @ coef), 0.02, 0.98)
    mu1 = phi @ _ridge(phi[t == 1.0], y[t == 1.0])
    mu0 = phi @ _ridge(phi[t == 0.0], y[t == 0.0])
    score1 = mu1 + t * (y - mu1) / e
    score0 = mu0 + (1.0 - t) * (y - mu0) / (1.0 - e)
    return score1 - score0, score1, score0
```

Honesty is a permutation and two disjoint index sets; the dishonest
`causal_tree` variant pointlessly uses all indices for both:

```python
        if self.honest:
            perm = rng.permutation(n)
            split_idx = np.sort(perm[: n // 2])
            est_idx = np.sort(perm[n // 2:])
        else:
            split_idx = np.arange(n)
            est_idx = np.arange(n)
```

The split search scans sorted feature values with cumulative sums, so the
best split on a feature is one pass, not a refit per candidate:

```python
        sse = (left_sq - left_sum**2 / positions
               + right_sq - right_sum**2 / (m - positions))
        gain = parent_sse - sse
        k = int(np.argmax(gain))
```

Leaf actions for the policy tree compare mean arm scores inside the leaf:

```python
            gain_treat = float((score1[mask] - score0[mask]).mean())
            action = 1 if gain_treat > 0 else 0
            value = float(np.where(action == 1, score1[mask],
                                   score0[mask]).mean())
            return action, value
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| Pseudo-outcomes (250 logistic steps + 2 ridges) | $O(nd^2)$ | $O(nd)$ |
| One honest tree | $O(d_{\mathrm{try}}\, n \log n)$ per level, depth-bounded | $O(n)$ |
| `grf` ($B$ trees) | $B$ times one tree on $n/2$ subsamples | $O(B \cdot \text{leaves})$ |
| `policy_tree` search | $O(d \cdot 3^2)$ quantile candidates, depth 2 | $O(n)$ |
| `predict_cate` on $m$ rows | $O(B \cdot \text{depth} \cdot m)$ | $O(m)$ |

## Failure modes

1. **Honesty halves the data twice.** Splitting and estimation samples are
   disjoint, and `grf` further subsamples half the rows per tree. Small
   samples give ragged partitions; the demo needs $n = 4000$ for probe CATEs
   within about 0.15 of truth under `grf`.
2. **Nuisance basis is parametric.** The pseudo-outcomes come from
   $[1, x, x^2]$ ridges and a linear-logit propensity, clipped at
   $e\in[0.02,0.98]$. Strong interactions in $\mu_t$ or $e$ bias every tree
   the same way; honesty does not repair a wrong pseudo-outcome.
3. **Step-function trees on smooth effects.** If $\tau(x)$ is smooth, a
   depth-3 tree approximates it by coarse blocks and the forest average
   still shows axis-aligned artefacts near the true boundary.
4. **`causal_tree` overfits heterogeneity.** Splitting and valuing on the
   same sample chases noise: its probe CATEs look best here (2.99 / −1.03)
   precisely because the demo truth is a clean step the tree can memorise.
5. **Policy tree is greedy and shallow.** Depth 2 over quartile thresholds
   cannot represent interaction-heavy assignment rules, and its leaf actions
   inherit pseudo-outcome noise; agreement 0.990 here reflects an easy rule.

## Applications

- **Heterogeneous effects with unknown form.** When subgroup structure is
  the question — who benefits, who is harmed — the forest is the default.
- **Targeting rules.** `policy_tree` converts CATEs into an auditable
  depth-2 assignment rule for rollout decisions.
- **Effect-modification screening.** Feature usage across trees flags which
  covariates modulate the effect before any parametric interaction model.
- **Honest subgroup estimates.** `honest_splitting` gives leaf effects whose
  sampling error is not understated by partition selection on the same data.

## References

- Athey, S., Tibshirani, J. & Wager, S. (2019). Generalized random forests.
  *Annals of Statistics* 47(2) — honest trees, subsampling and the forest
  weighting scheme.
- Wager, S. & Athey, S. (2018). Estimation and inference of heterogeneous
  treatment effects using random forests. *Journal of the American
  Statistical Association* 113 — causal forests and honest splitting.
- Zhou, Z. et al. (2018). Optimal treatment assignment trees. *Proceedings
  of KDD* — policy learning over doubly robust scores.
