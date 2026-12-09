# Explainable boosting machine — GA2Ms by cyclic binned boosting

On data with signal $1.6x_0 + 1.1\sin(2x_1) + 1.3x_0x_1$ (mean-predictor
MSE 3.496, linear ridge 1.305), the four variants score:

| Variant | Test MSE |
|:--|--:|
| `ebm` | 1.290 |
| `pairwise_interactions` | 0.368 |
| `round_robin` | 1.273 |
| `monotone_constraints` | 1.273 |

The main-effects model cannot represent the product term at all and
stalls at the ridge's level; adding coarse pairwise tables cuts MSE
by a factor of 3.5. The monotone variant's $x_0$ shape function is
non-decreasing at every one of its 16 bins (minimum successive
difference 0.0000), by construction.

## Intuition

An explainable boosting machine is a generalised additive model with
pairwise interactions (a GA2M) fitted greedily. Each feature owns a
one-dimensional shape function — a table over quantile bins — learned
by repeatedly fitting that feature's table to the current residuals,
shrinking toward zero, and cycling through the features. Because the
final model is literally a sum of small tables, it can be plotted,
audited and constrained feature by feature. The cyclic
(round-robin) schedule matters: after one feature moves, the residual
changes, so each feature is repeatedly re-fit against what the others
have not yet explained.

## Variants

| Variant | What changes | When it is the right tool |
|:--|:--|:--|
| `ebm` | main effects; each feature updated `inner` times per pass | interpretable additive model, no interactions suspected |
| `round_robin` | main effects; one small update per feature per cycle | gentler, more uniform convergence across features |
| `pairwise_interactions` | adds coarse $6\times6$ pair tables after main effects | interaction signal present, interpretability still required |
| `monotone_constraints` | isotonic projection of constrained shapes each update | domain knowledge: effect must be monotone |

`ebm` and `round_robin` share the same model class and differ only in
the update schedule; on this data they land within 0.02 MSE of each
other. `monotone_constraints` needs a `monotone` tuple (one of
$-1, 0, 1$ per feature); in the demo only $x_0$ is constrained
increasing.

## Derivation

### The GA2M form

$$
f(x)=b+\sum_{j=1}^{d}f_j\!\left(\mathrm{bin}_j(x_j)\right)
+\sum_{j<k}f_{jk}\!\left(\mathrm{bin}_j(x_j),\mathrm{bin}_k(x_k)\right),
\qquad (1)$$

with $f_j$ a length-$(B_j)$ table over quantile bins and $f_{jk}$ a
coarse table over a $6\times6$ grid. The intercept $b$ is the training
mean.

### Cyclic binned boosting update

For feature $j$ with bin counts $n_{jb}$ and residual sums $s_{jb}$
over bins $b$, one update is

$$
f_j[b]\leftarrow f_j[b]+\eta\,\frac{s_{jb}}{n_{jb}+\lambda},
\qquad (2)$$

with shrinkage $\eta$ (`learning_rate`) and pseudo-count $\lambda$
(`ridge`). Empty bins receive no update and keep their previous value.

### Monotone projection

After each update, a constrained shape is replaced by its weighted
isotonic projection,

$$
\tilde{f}_j=\arg\min_{g\ \mathrm{monotone}}\sum_b n_{jb}\,(g_b-f_j[b])^2,
\qquad (3)$$

computed by the pool-adjacent-violators algorithm; decreasing
constraints negate the sequence, project, and negate back.

## Code walkthrough

### One binned update

```python
    def _update_feature(self, bins_j, residual, scores_j):
        counts = np.bincount(bins_j, minlength=len(scores_j)).astype(float)
        sums = np.bincount(bins_j, weights=residual, minlength=len(scores_j))
        step = sums / (counts + self.ridge)
        return scores_j + self.learning_rate * step, counts
```

Equation (2) for one feature; `np.bincount` computes both counts and
residual sums in one pass, which is the whole computational trick.

### Monotone projection hook

```python
                            new_scores = _isotonic(new_scores, counts +
                                                   self.ridge, sign > 0)
```

Projection happens after every update, inside the boosting loop, so
the constraint is satisfied by the stored table at all times, not
only at the end.

### Pairwise table update

```python
                    step = sums / (counts + self.ridge)
                    self.pair_scores_[(j, k)] = table + self.learning_rate * step
```

Same rule as (2) on the flattened $6\times6$ grid; pairs are added
only after the main effects have converged, mirroring the GA2M
fitting order.

## Complexity

$n$ rows, $d$ features, $B$ main bins, $P$ pair bins, $C$ cycles. Each
main-effect update is $O(n)$ for the residual-bin sums plus $O(n)$
to refresh predictions, so main effects cost $O(C\cdot\mathrm{inner}
\cdot d\cdot n)$. Pairwise tables add $O(C_p \cdot \binom{d}{2} \cdot
n)$ time and $O(\binom{d}{2}P^2)$ memory. With $d$ in the hundreds the
pairwise stage is the bottleneck and production EBMs restrict pairs
to a screened subset; here all pairs are fitted.

## Failure modes

1. **Main effects cannot express interactions.** The $x_0x_1$ term
   alone pins `ebm` at MSE 1.290 while pairs reach 0.368. A GA1M is a
   deliberate restriction, not an approximation to a GA2M.
2. **Pair tables are sparse at scale.** A $6\times6$ table over 1,000
   rows averages 28 rows per cell; with more features or finer grids
   most cells are empty and stay at their initialised zero, which
   reads as "no interaction" whether or not one exists. Screening
   pairs and coarsening grids are the standard mitigations.
3. **Toy-scale simplification.** This implementation fits regression
   only, with quantile bins, plain residual-mean updates and no
   feature subsampling, learning-rate decay or bagging. Production
   EBMs (InterpretML) add those, plus classification losses; none of
   that machinery is present here, so absolute numbers do not transfer.
4. **Monotone constraints can fight the data.** Projecting a truly
   non-monotone shape flattens its turning region into a plateau;
   check by comparing constrained and unconstrained test MSE before
   trusting the constraint.
5. **Bin edges are fitted, not given.** Quantile edges from a skewed
   training column compress its tail into one wide bin; a shifted
   test distribution then lands disproportionately in end bins.

## Applications

EBMs are the tool when a model must be inspected or regulated:
credit scorecards, clinical risk scores, and any setting where a
per-feature shape plot is a deliverable. Pairwise tables extend this
to audited interactions. They are a poor fit for very high-dimensional
or strongly interacting problems, where the pair-screening cost and
the additivity restriction dominate.

## References

- Lou, Y., Caruana, R., Gehrke, J. and Hooker, G. (2013), *Accurate
  interpretable modeling and explanation*. KDD. The GA2M model class,
  equation (1).
- Nori, H., Jenkins, J., Koch, P. and Caruana, R. (2019),
  *InterpretML: a unifying framework for machine learning
  interpretability*. arXiv:1909.09234. The EBM implementation whose
  cyclic boosting schedule this atom follows.
- Friedman, J. and Popescu, B. (2008), *Predictive learning via
  rule ensembles*. The GA2M lineage through interaction search.
