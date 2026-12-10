# ExtraTrees — extremely randomised trees

On the demo's ring-versus-blob classification problem the ensemble scores
test accuracy 0.914 with the default $K = \sqrt{d} = 2$ candidates per node;
`max_features` pinned to 1 drops it to 0.886 and to 4 raises it to 0.910.
Regression on a smooth surface reaches test $R^2$ 0.960 with all $d = 4$
features as candidates, while the pure `random_threshold` variant (first
valid random split, no best-of-$K$ scoring) still manages 0.876. Figures are
from the seeded demo in `extra_trees.py`.

## Intuition

A random forest spends its budget finding the best split. ExtraTrees spends
it averaging: draw $K$ features, draw one random threshold for each from the
feature's range in the node, and keep the best of those few lottery tickets.
The optimal-cut search becomes a coin flip, trees grow deeper and less
correlated with each other, and the variance of the average falls faster than
the slight worsening of each individual split costs. Breiman's bagging
already decorrelates by row resampling; ExtraTrees additionally decorrelates
by split choice, and dispenses with bootstrapping by default.

## Variants

| Variant | Criterion and candidate count | Pick it when |
|:--|:--|:--|
| `classification` | Gini (or `entropy`), $K = \sqrt{d}$ by default | The default for labels |
| `regression` | Variance reduction, $K = d$ by default | The default for continuous targets |
| `max_features` | $K$ set explicitly (int, fraction of $d$, `"sqrt"`, `"log2"`) | You are tuning decorrelation directly |
| `random_threshold` | First valid random split per node, no best-of-$K$ scoring | You want the extreme-randomisation endpoint |

`classification`, `regression` and `max_features` share the best-of-$K$
mechanism and differ only in the resolved $K$ (and criterion for the first
two); `random_threshold` is genuinely different because it never scores a
second candidate.

## Derivation

For a node with class proportions $p_c$, Gini impurity and entropy are

$$
I_{\mathrm{Gini}} = 1 - \sum_c p_c^2, \qquad (1)$$
$$
I_{\mathrm{ent}} = -\sum_c p_c \log_2 p_c. \qquad (2)$$

A candidate split $(j, t)$ sends rows with $x_j \le t$ left. Its gain is the
parent impurity minus the size-weighted child impurity,

$$
\mathrm{gain}(j, t) = I - \frac{n_L}{n} I_L - \frac{n_R}{n} I_R, \qquad (3)$$

with $I = \mathrm{Var}(y)$ for regression. The difference from CART is only
in how $(j, t)$ candidates are produced: $j$ is drawn uniformly without
replacement from $K$ features, and $t \sim \mathrm{Uniform}(\min x_j, \max x_j)$
within the node, resampled up to four times until both children carry at
least `min_samples_leaf` rows. The best of the $K$ tickets wins under the
default variants; `random_threshold` keeps the first ticket that works.

Ensemble error decomposes as bias plus a variance term that falls with the
number of trees $T$ and with their decorrelation. Random cuts raise the
per-tree bias slightly (the cut is rarely the CART optimum) but decorrelate
trees, so the average in

$$
\hat{f}(x) = \frac{1}{T} \sum_{t=1}^{T} f_t(x) \qquad (4)$$

for regression, or the mean of leaf class probabilities for classification,
wins on variance. No bootstrap is drawn by default (`bootstrap=False`), so
every tree sees all rows and decorrelation comes purely from (3)'s lottery.

## Code walkthrough

The whole mechanism is `_candidate`: $K$ features drawn without replacement,
one uniform threshold each, best gain kept — or the first valid returned
when `first_valid` is set by the `random_threshold` variant.

```python
            for _attempt in range(4):
                thr = float(self.rng.uniform(lo, hi))
                left = col <= thr
                n_left = int(left.sum())
                n_right = y.size - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
```

```python
                if self.first_valid:
                    return {"feature": int(j), "threshold": thr, "gain": gain}
                if best is None or gain > best["gain"]:
                    best = {"feature": int(j), "threshold": thr, "gain": gain}
```

`_resolve_max_features` turns the public `max_features` values (`"sqrt"`,
`"log2"`, fraction, int) into the integer $K$; it is probed eagerly in
`__init__` so a bad value fails at construction, not mid-fit.

```python
    if isinstance(value, str):
        if value == "sqrt":
            return max(1, int(math.sqrt(d)))
        if value == "log2":
            return max(1, int(math.log2(d)) if d > 1 else 1)
```

## Complexity

With $T$ trees, $K$ candidates per node, $n$ rows and depth $D$, fitting is
$O(T \cdot K \cdot n \cdot D)$ worst case: each node scores $K$ candidates in
$O(n)$ apiece (no sort, unlike CART's $O(n \log n)$ per feature) and there
are $O(n)$ nodes at the leaves' level in total per tree. Prediction is
$O(T \cdot D)$ per row. Memory is $O(T \cdot \text{nodes})$, the dominant
cost at scale — deep unpruned trees on $n = 10^5$ rows are gigabytes across
hundreds of trees, which is the real budget to watch (raise
`min_samples_leaf`).

## Failure modes

1. **Random cuts on a sharp boundary.** A uniform threshold rarely lands
   near a step edge, so many splits are wasted and trees must grow deep to
   bracket the edge. Diagnostic: test accuracy stuck below a plain CART
   while training accuracy is perfect and trees are very deep. Raise $K$,
   lower `min_samples_leaf`, or switch the sharp-boundary problem to a
   forest that searches cuts.
2. **`$K = \sqrt{d}$` starves when only one feature matters.** With $d = 100$
   and one signal column, most nodes never draw it. Diagnostic:
   `max_features` sweep shows accuracy rising monotonically in $K$. Use a
   larger explicit $K$ (`max_features` variant) — the defaults assume
   signal is spread across features.
3. **No bootstrap means every tree memorises the same outliers.** Without
   row resampling, a mislabelled row is in every tree; leaf probabilities
   are overconfident near it. Diagnostic: train log-loss far below test
   log-loss with perfect train accuracy. Enable `bootstrap=True` or accept
   that probability calibration needs a held-out set.
4. **Extrapolation is flat.** Leaf values are training means, so beyond the
   training range predictions saturate at the edge leaves. Diagnostic:
   predictions constant outside the training box. This is shared with all
   tree ensembles here; use a linear model when extrapolation matters.

## Applications

ExtraTrees is the fast, low-tuning baseline that is embarrassingly parallel
and strong on medium tabular data — often within a point of a tuned random
forest at a fraction of the search cost. It is a trap when a single feature
carries a sharp threshold (diagnostic 1), when calibrated probabilities from
unbootstrapped trees are trusted (diagnostic 3), or when the response must
extrapolate (diagnostic 4).

## References

- Geurts, P., Ernst, D. and Wehenkel, L. (2006), *Extremely Randomized
  Trees*. Machine Learning 63(1), 3–42. The randomised-cut ensemble.
- Breiman, L. (2001), *Random Forests*. Machine Learning 45(1), 5–32.
  Random feature subsets at each split; ExtraTrees randomises the cut too.
- Ho, T. K. (1995), *Random Decision Forests*. International Conference on
  Document Analysis and Recognition. Random subspaces of features.
