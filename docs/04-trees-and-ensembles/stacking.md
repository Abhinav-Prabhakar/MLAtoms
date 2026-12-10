# Stacking, blending and voting — ensembles of ensembles

On the demo's ring classification problem (300 training rows, a noisy circle
boundary in two dimensions) all six combination rules test between 0.938
(`rank_average`) and 0.964 (`voting`) accuracy, with `stacking` at 0.960,
`averaging` 0.958, `blending` 0.956 and `oof` 0.956. The honesty check is
exact: refitting fold 0 by hand through the public `fold_assignment` helper
reproduces `oof_predictions_` to machine precision, and the simple-mean OOF
accuracy (0.883) sits far below the in-sample accuracy (0.930) of the refit
base learners — the gap the meta-learner exists to distrust. On regression,
`stacking` reaches test $R^2$ 0.953 against 0.877 for plain averaging. All
figures are from the seeded demo in `stacking.py`.

## Intuition

Ensembles fail in two distinct ways: voters that are each wrong the same way
(averaging cannot fix correlated errors), and meta-training that grades a
learner on rows it memorised (in-sample predictions are flattery, not
evidence). Stacking attacks the second failure with out-of-fold honesty:
split the data, predict each fold with models that never saw it, and train
the meta-learner on those predictions alone. Voting and averaging skip the
meta-learner entirely and just combine — often nearly as well, because
uncorrelated base errors cancel in the mean regardless of who weights them.

## Variants

| Variant | Combination rule | Meta-training data |
|:--|:--|:--|
| `voting` | Hard majority over predicted labels, ties by averaged probabilities (classification only) | None — base learners fit on all rows |
| `averaging` | Mean of predicted probabilities or values | None — base learners fit on all rows |
| `rank_average` | Mean of per-learner percentile ranks; classification thresholds the average rank, regression maps ranks back through training quantiles | Threshold / reference quantiles from the training batch |
| `stacking` | Learned meta-learner (logistic or ridge) on base predictions, then base learners refit on all rows | Out-of-fold predictions over $K$ folds |
| `oof` | Same meta-learner, but prediction averages the fold models themselves; no refit | Out-of-fold predictions; `oof_predictions_` exposed |
| `blending` | Meta-learner as in `stacking`, but base learners keep their part-trained models | One shuffled holdout (`blend_fraction`) |

Base learners are deep-copied before every fit, so folds never share state
with the caller's objects. Default learners are a small CART, $k$-nearest
neighbours, Gaussian naive Bayes and a ridge/logistic linear model (the
regression defaults drop naive Bayes).

## Derivation

Let $f_1, \dots, f_L$ be the base learners and $z_i \in \mathbb{R}^L$ the
meta-features for row $i$ (positive-class probabilities, or predicted
values for regression). Averaging and voting are the parameter-free
combinations

$$
\hat{y}_{\mathrm{avg}} = \frac{1}{L} \sum_{\ell=1}^{L} z_{i\ell}, \qquad (1)$$
$$
\hat{y}_{\mathrm{vote}} = \mathrm{argmax}_{c} \sum_{\ell=1}^{L} \mathbf{1}[\hat{y}_{i\ell} = c]. \qquad (2)$$

Out-of-fold (OOF) predictions replace in-sample ones: with fold assignment
$a_i \in \{1, \dots, K\}$ from a seeded permutation dealt round-robin,

$$
z_{i\ell}^{\mathrm{OOF}} = f_{\ell}^{(-a_i)}(x_i), \qquad (3)$$

where $f_{\ell}^{(-a_i)}$ was trained excluding fold $a_i$. The meta-learner
$h$ is then fit on $(z_i^{\mathrm{OOF}}, y_i)$ — logistic regression for
binary classification, ridge for regression — and deployed on base learners
refit on all data (`stacking`) or on the averaged fold models (`oof`).
Blending is Wolpert's original holdout scheme: $z_i$ comes from models
trained on $(1 - \texttt{blend\_fraction})$ of a shuffled sample, evaluated
on the held-out remainder, and those part-trained models are kept.

Leakage is the whole game. In-sample $z_i$ would let $h$ learn that the tree
is always right (it memorised the rows), which is why the demo's in-sample
accuracy (0.930) exceeds its OOF accuracy (0.883) — and why (3) must exclude
the row's own fold.

## Code walkthrough

Fold ids are a seeded permutation dealt round-robin, exposed publicly so the
demo (and a user auditing leakage) can recompute any fold by hand:

```python
    rng = np.random.default_rng(_seed(seed))
    order = rng.permutation(n)
    folds = np.empty(n, dtype=int)
    folds[order] = np.arange(n) % n_folds
    return folds
```

The OOF matrix is (3): each fold's models are deep copies fit on the other
folds, and only ever predict their own held-out rows.

```python
        for fold in range(self.n_folds):
            train_idx = np.nonzero(folds != fold)[0]
            test_idx = np.nonzero(folds == fold)[0]
            if test_idx.size == 0:
                fold_models.append([])
                continue
```

```python
            y_train = y_code[train_idx] if self.task == "classification" \
                else y_code[train_idx].astype(float)
            models = self._fit_full(prototypes, X[train_idx], y_train)
            meta[test_idx] = self._meta_features(models, X[test_idx])
            fold_models.append(models)
```

The meta-learner choice is the only task-dependent branch; the ridge uses
$\max(\alpha, 1)$ so regression stacking stays stable on collinear base
predictions:

```python
    def _make_meta(self):
        if self.task == "classification":
            return _LogisticMeta(alpha=self.meta_alpha)
        return _RidgeMeta(alpha=max(self.meta_alpha, 1.0))
```

## Complexity

Let $L$ be the number of base learners, $K$ folds, and $C_{\ell}$ the fit
cost of learner $\ell$ on $n$ rows. `stacking`/`oof` cost
$K \sum_{\ell} C_{\ell}$ for the fold models plus one full refit for
`stacking`, i.e. roughly $(K + 1)\sum_{\ell} C_{\ell}$ — with the default
$K = 5$, six times the cost of fitting the base learners once. `blending`
costs about $2\sum_{\ell} C_{\ell}$ on fractions of the data. `voting`,
`averaging` and `rank_average` cost one fit. Memory is $O(nL)$ for the OOF
matrix plus $K L$ fold models retained under `oof`.

## Failure modes

1. **In-sample meta-features leak.** Training $h$ on predictions from models
   that saw those rows makes $h$ trust the most overfit learner. Diagnostic:
   meta-training accuracy near 1.0 while test accuracy sags. The fix is
   (3)’s fold exclusion, verifiable by recomputing a fold by hand as the
   demo does.
2. **Blending starves the base learners.** `blending` never refits, so base
   models keep only $(1 - \texttt{blend\_fraction}) \cdot n$ rows (240 of
   300 in the demo). Diagnostic: blending trailing stacking by more than the
   meta-learner’s gain. Prefer `stacking` unless the base learners are too
   expensive to refit.
3. **`rank_average` is batch-relative.** Ranks are computed within the batch
   being scored, so a single-row prediction is meaningless and the
   classification cut must be tuned on the training batch (0.5 is rarely
   right — the demo tunes it). Diagnostic: good batch scores, garbage
   one-at-a-time predictions. Use `averaging` for streaming prediction.
4. **Correlated base learners make the meta-learner a no-op.** If every
   learner makes the same errors, $h$ can only re-weight duplicates.
   Diagnostic: stacking ≈ averaging test scores (0.960 vs 0.958 in the demo
   is close to this). Spend the effort on a diverse learner instead.
5. **Multiclass is refused.** This atom’s classification is binary (meta
   features are positive-class probabilities); three classes raise at fit
   time. Diagnostic: `ValueError` on `y` with three distinct values — wrap
   one-vs-rest outside the atom.

## Applications

Stacking is the right tool when base learners are diverse, individually
strong, and expensive enough that their weighting matters — the classic
Kaggle/competition second level, and any setting where one learner dominates
on part of the space and another elsewhere. Voting/averaging is the right
default when the learners are comparable and simplicity wins. Blending is a
trap on small data (the holdout tax), and rank averaging is a trap for
streaming or single-row scoring.

## References

- Wolpert, D. H. (1992), *Stacked Generalization*. Neural Networks 5(2),
  241–259. The original stacking argument and the blending holdout.
- Breiman, L. (1996), *Stacked Regressions*. Machine Learning 24, 49–64.
  Non-negative meta-weights; the ridge meta-learner here is its linear
  descendant.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009), *The Elements of
  Statistical Learning*, §8.9. Cross-validated stacking in textbook form.
