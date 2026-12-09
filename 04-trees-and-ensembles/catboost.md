# CatBoost — oblivious trees over ordered categorical statistics

On the demo's categorical regression problem (five categories with means
$-1.5, -0.5, 0, 0.8, 2.0$ plus a numeric slope, $n = 300$) the
`ordered_target_stats` variant reaches test $R^2$ 0.856 while leaky `plain`
scores 0.932 — the gap is the leakage premium, visible in training and gone
on test data the categories did not memorise. The plain CTR is provably the
full category mean (0.129, smoothed) for every training row, while the
ordered CTR varies within a category (sd 0.025) because each row sees only
its predecessors in a seeded permutation. `ctr_variants` widens the encoding
to mean, log-count and standard deviation and reaches $R^2$ 0.918;
`langevin` reaches 0.781 with seeded leaf noise (identical predictions for
equal seeds, different for different seeds); `monotone` holds its grid
non-decreasing exactly (minimum step $0.00$) at train $R^2$ 0.989. Binary
classification on the same design reaches test accuracy 0.952. Figures are
from the seeded demo in `catboost.py`.

## Intuition

Two ideas carry CatBoost. First, oblivious trees: every node at one depth
uses the *same* split $(feature, threshold)$, so a depth-$D$ tree is just
$D$ binary choices and $2^D$ leaf values — scoring a split sums statistics
over cells instead of recursing per node, which is fast and regularises by
construction. Second, target leakage through categorical encodings is the
quiet killer: replacing a category by the mean of its targets *including
the row being encoded* lets the model memorise. Ordered target statistics
compute each training row's encoding only from rows earlier in a random
permutation, so a row never votes for itself; prediction uses full-data
statistics, where the row is not part of the pool.

## Variants

| Variant | Encoding / leaf rule | Pick it when |
|:--|:--|:--|
| `ordered_target_stats` | Ordered CTR (preceding rows only) per categorical column | The default; high-cardinality categoricals with leakage risk |
| `plain` | Full-data CTR everywhere, training rows included | The ablation CatBoost's ordered mode fixes; sanity baseline |
| `ctr_variants` | Three ordered CTRs per categorical: smoothed mean, log preceding count, preceding sd | Category frequency or dispersion carries signal |
| `langevin` | Ordered CTRs plus ULA sampling of leaf values from their Laplace posterior | You want posterior-flavoured leaf jitter / seed ensembling |
| `monotone` | Ordered CTRs plus per-tree isotonic (PAV) projection enforcing $\pm 1$ constraints on named numeric features | Domain monotonicity must hold exactly, e.g. price vs size |

This implementation simplifies one piece of the original: per-iteration
ordered *boosting* permutations are reduced to ordered target statistics
(computed once, before boosting). The leakage protection that matters —
no row in its own encoding — is preserved; the permutation-per-tree
refinement is not.

## Derivation

Boosting fits oblivious trees to gradients $g_i$ and hessians $h_i$ of the
loss. At each level the single split $(j, t)$ maximises the regularised
gain over all cells $c$ created by doubling leaves,

$$
\mathrm{gain}(j, t) = \sum_c \frac{G_c^2}{H_c + \lambda}, \qquad (1)$$

where $G_c, H_c$ are gradient and hessian sums in cell $c$ and $\lambda$ is
`l2_leaf`. After $D$ levels, leaf values are the Newton step

$$
v_c = -\frac{G_c}{H_c + \lambda}. \qquad (2)$$

Classification optimises logistic loss on coded $0/1$ targets
($g_i = p_i - y_i$, $h_i = p_i(1 - p_i)$); regression uses squared error
($g_i = \hat{y}_i - y_i$, $h_i = 1$). Threshold candidates are 25 quantiles
(2% to 98%) per encoded feature.

The ordered CTR for a row of category $c$ at permutation position $k$ uses
only preceding rows:

$$
\mathrm{CTR}_i = \frac{\sum_{j < i,\, c_j = c} y_j + \alpha \bar{y}}{\#\{j < i : c_j = c\} + \alpha}, \qquad (3)$$

with prior mean $\bar{y}$ and smoothing $\alpha$ = `ctr_alpha`; the count
and sd variants append $\log(1 + \#\{j < i : c_j = c\})$ and the preceding
target standard deviation. The `plain` variant replaces (3) with the
full-data mean over all rows of category $c$, including row $i$ — the demo
asserts this identity numerically. `langevin` replaces (2) by a few
unadjusted Langevin steps targeting the Laplace posterior
$\mathcal{N}(v_c, (H_c + \lambda)^{-1})$:

$$
\Delta v = \frac{\epsilon}{2} (H_c + \lambda)(v_c^{\mathrm{Newton}} - v) + \sqrt{\epsilon}\, \xi, \qquad (4)$$

with step $\epsilon = 0.3$ and $\xi \sim \mathcal{N}(0, I)$, five steps, the
last iterate kept. `monotone` projects leaf values along chains that differ
only in the constrained feature's levels: sorting each chain by the
constrained feature's interval and replacing values with their weighted
isotonic fit (pool-adjacent-violators) under the sign constraint, so the
ensemble sum is monotone in that feature by construction.

## Code walkthrough

The ordered encoding is incremental over the permutation — the update
happens *after* the row is encoded, which is the entire leakage fix in one
ordering:

```python
                for idx in order:
                    code = codes[idx]
                    cnt = run_count[code]
                    encoded[idx, 0] = (run_sum[code] + self.ctr_alpha * prior) / (
                        cnt + self.ctr_alpha)
```

```python
                    run_count[code] += 1.0
                    run_sum[code] += target[idx]
                    run_sq[code] += target[idx] ** 2
```

Oblivious level search scores one split for the whole level by (1); the
line that matters is `new_id = leaf_id * 2 + side`, which doubles cells
instead of recursing:

```python
                    side = (col > thr).astype(int)
                    new_id = leaf_id * 2 + side
                    g_new = np.bincount(new_id, weights=grad,
                                        minlength=2 * n_cells)
```

Leaf values are (2), with the two variant hooks applied in order —
Langevin jitter for `langevin`, isotonic projection for `monotone`:

```python
        values = -g_leaf / (h_leaf + lam)
        if self.variant == "langevin":
            values = self._langevin_values(values, -g_leaf, h_leaf, counts)
        if self.variant == "monotone" and self.monotone_constraints:
            values = self._project_monotone(values, splits, counts)
```

The ULA step is (4) verbatim, run for five steps from a Newton-centred
start with its own seeded generator (`seed + 7919`), which is why equal
seeds reproduce exactly:

```python
        for _step in range(5):
            drift = 0.5 * (0.3 / kappa) * kappa * (mu - v)
            v = v + drift + np.sqrt(0.3 / kappa) * rng.normal(size=kappa.shape)
```

## Complexity

Let $T$ = `n_iter`, $D$ = depth, $W$ the encoded width (numeric columns
plus one or three CTRs per categorical), $n$ rows. Each level scans
$25 W$ candidate thresholds, each an $O(n)$ bincount, so one tree costs
$O(D \cdot 25 W \cdot n)$ and fitting $O(T D W n)$ — with the demo's defaults
($T = 60$, $D = 4$) a fraction of a second. Ordered CTR construction is
$O(n)$ per categorical column plus $O(\text{categories})$ bookkeeping.
Memory is $O(n W)$ for the encoded matrix plus $O(T 2^D)$ leaf values.

## Failure modes

1. **Plain CTRs leak, and the leak looks like skill.** `plain` outscores
   ordered on the demo's *test* set (0.932 vs 0.856) because its categories
   were memorised from the same distribution — but train encodings are the
   full category means, so any target-noise difference between train and
   deployment distributions is amplified. Diagnostic: train $R^2 \gg$ test
   $R^2$ under `plain` with many rare categories. Use ordered statistics;
   treat `plain` as the ablation it is.
2. **Rare categories get prior-dominated encodings.** With $\alpha = 10$ a
   category seen twice contributes mostly $\bar{y}$ in (3). Diagnostic:
   predictions for rare categories clustering at the global mean. Lower
   `ctr_alpha` only with enough counts to support it, and check the count
   CTR under `ctr_variants` before blaming the mean.
3. **`monotone` constraints on categoricals are refused.** Isotonic
   projection needs an ordered numeric column; naming a categorical column
   raises at fit time. Diagnostic: `ValueError` mentioning the column —
   drop the constraint or supply the feature as an ordinal numeric.
4. **Langevin leaf jitter is noise, not calibration.** Five ULA steps with
   $\epsilon = 0.3$ sample near the Newton value; they do not produce
   honest posterior intervals, and different seeds give visibly different
   predictions (asserted in the demo). Diagnostic: seed-to-seed prediction
   variance comparable to the signal. Treat `langevin` as a seeded
   ensemble-diversity device, not Bayesian inference.
5. **Unseen categories fall back to the prior.** Prediction-time lookup of a
   category absent from training yields $\bar{y}$ (count 0). Diagnostic:
   a slice of test rows all receiving identical encodings from that column.
   Log unseen-category rates in deployment; the model cannot learn what it
   has never seen.

## Applications

CatBoost is the right tool for tabular data with high-cardinality
categoricals — the setting it was built for — and when exact monotonicity
in a named feature is a regulatory or physical requirement. It is a trap
when `plain` encodings are trusted because they test well on
identically-distributed data, and Langevin mode is a trap when read as
posterior sampling rather than seeded jitter.

## References

- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V. and Gulin, A.
  (2018), *CatBoost: Unbiased Boosting with Categorical Features*.
  Advances in Neural Information Processing Systems 31. Ordered target
  statistics and oblivious trees.
- Dorogush, A. V., Ershov, V. and Gulin, A. (2018), *CatBoost: Gradient
  Boosting with Categorical Features Support*. arXiv:1810.11363.
- Chen, T. and Guestrin, C. (2016), *XGBoost: A Scalable Tree Boosting
  System*. KDD. The second-order gain (1) lineage.
