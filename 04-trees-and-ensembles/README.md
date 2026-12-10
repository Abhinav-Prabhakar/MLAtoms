# 04 · Trees & ensembles

> Recursive partitioning and the boosting/bagging machines that still win tabular benchmarks.

Gradient-boosted trees remain the default answer for tabular data. This folder builds the tree from scratch, then the four boosters worth knowing, then the ensembling meta-algorithms that generalise all of it.

<!-- catalog:begin -->
**14 atoms · 81 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[CART](cart.md)**<br>[`cart.py`](cart.py) · 7 variants<br><span class="atom-table__blurb">Split search, impurity criteria and cost-complexity pruning.</span> | 1 | [`gini`](cart.md#gini) [`entropy`](cart.md#entropy) [`variance`](cart.md#variance) [`friedman_mse`](cart.md#friedman_mse) [`cost_complexity_pruning`](cart.md#cost_complexity_pruning) [`surrogate_splits`](cart.md#surrogate_splits) [`missing_values`](cart.md#missing_values) |
| **[Random forest](random_forest.md)**<br>[`random_forest.py`](random_forest.py) · 6 variants<br><span class="atom-table__blurb">Bagging plus feature subsampling, with out-of-bag error.</span> | 1 | [`classification`](random_forest.md#classification) [`regression`](random_forest.md#regression) [`extra_trees`](random_forest.md#extra_trees) [`oob`](random_forest.md#oob) [`permutation_importance`](random_forest.md#permutation_importance) [`balanced_subsample`](random_forest.md#balanced_subsample) |
| **[Gradient boosting](gradient_boosting.md)**<br>[`gradient_boosting.py`](gradient_boosting.py) · 7 variants<br><span class="atom-table__blurb">Functional gradient descent with shrinkage and subsampling.</span> | 1 | [`regression`](gradient_boosting.md#regression) [`binary`](gradient_boosting.md#binary) [`multiclass`](gradient_boosting.md#multiclass) [`shrinkage`](gradient_boosting.md#shrinkage) [`subsample`](gradient_boosting.md#subsample) [`quantile`](gradient_boosting.md#quantile) [`deviance`](gradient_boosting.md#deviance) |
| **[XGBoost](xgboost.md)**<br>[`xgboost.py`](xgboost.py) · 9 variants<br><span class="atom-table__blurb">Second-order gain, regularised leaves and sparsity-aware splits.</span> | 1 | [`exact`](xgboost.md#exact) [`approx`](xgboost.md#approx) [`hist`](xgboost.md#hist) [`dart`](xgboost.md#dart) [`linear_booster`](xgboost.md#linear_booster) [`reg_alpha`](xgboost.md#reg_alpha) [`reg_lambda`](xgboost.md#reg_lambda) [`colsample`](xgboost.md#colsample) [`sparsity_aware`](xgboost.md#sparsity_aware) |
| **[LightGBM](lightgbm.md)**<br>[`lightgbm.py`](lightgbm.py) · 7 variants<br><span class="atom-table__blurb">Histogram binning, GOSS, EFB and leaf-wise growth.</span> | 1 | [`goss`](lightgbm.md#goss) [`efb`](lightgbm.md#efb) [`leaf_wise`](lightgbm.md#leaf_wise) [`histogram`](lightgbm.md#histogram) [`dart`](lightgbm.md#dart) [`categorical`](lightgbm.md#categorical) [`monotone`](lightgbm.md#monotone) |
| **[AdaBoost](adaboost.md)**<br>[`adaboost.py`](adaboost.py) · 6 variants<br><span class="atom-table__blurb">Exponential loss, reweighting and the margin interpretation.</span> | 1 | [`discrete`](adaboost.md#discrete) [`real`](adaboost.md#real) [`gentle`](adaboost.md#gentle) [`samme`](adaboost.md#samme) [`samme_r`](adaboost.md#samme_r) [`stagewise`](adaboost.md#stagewise) |
| **[C4.5](c45.md)**<br>[`c45.py`](c45.py) · 5 variants<br><span class="atom-table__blurb">Entropy, information gain, gain ratio and missing-value handling.</span> | 2 | [`entropy`](c45.md#entropy) [`gain_ratio`](c45.md#gain_ratio) [`missing_values`](c45.md#missing_values) [`pruning`](c45.md#pruning) [`continuous_splits`](c45.md#continuous_splits) |
| **[Extremely randomised trees](extra_trees.md)**<br>[`extra_trees.py`](extra_trees.py) · 4 variants<br><span class="atom-table__blurb">Randomised split thresholds for extra variance reduction.</span> | 2 | [`classification`](extra_trees.md#classification) [`regression`](extra_trees.md#regression) [`max_features`](extra_trees.md#max_features) [`random_threshold`](extra_trees.md#random_threshold) |
| **[CatBoost](catboost.md)**<br>[`catboost.py`](catboost.py) · 5 variants<br><span class="atom-table__blurb">Ordered boosting and target statistics for categorical features.</span> | 2 | [`ordered_target_stats`](catboost.md#ordered_target_stats) [`plain`](catboost.md#plain) [`ctr_variants`](catboost.md#ctr_variants) [`langevin`](catboost.md#langevin) [`monotone`](catboost.md#monotone) |
| **[Stacking & blending](stacking.md)**<br>[`stacking.py`](stacking.py) · 6 variants<br><span class="atom-table__blurb">Out-of-fold meta-learning, voting and blending.</span> | 2 | [`voting`](stacking.md#voting) [`averaging`](stacking.md#averaging) [`stacking`](stacking.md#stacking) [`blending`](stacking.md#blending) [`oof`](stacking.md#oof) [`rank_average`](stacking.md#rank_average) |
| **[BART](bart.md)**<br>[`bart.py`](bart.py) · 5 variants<br><span class="atom-table__blurb">Bayesian additive regression trees by MCMC, with uncertainty.</span> | 3 | [`bart`](bart.md#bart) [`pbart`](bart.md#pbart) [`lbart`](bart.md#lbart) [`xbart`](bart.md#xbart) [`sparse_bart`](bart.md#sparse_bart) |
| **[Oblique trees](oblique_trees.md)**<br>[`oblique_trees.py`](oblique_trees.py) · 4 variants<br><span class="atom-table__blurb">Splits that are not axis-aligned.</span> | 3 | [`random_projection`](oblique_trees.md#random_projection) [`linear_split`](oblique_trees.md#linear_split) [`svm_split`](oblique_trees.md#svm_split) [`pca_split`](oblique_trees.md#pca_split) |
| **[Rule lists](rule_lists.md)**<br>[`rule_lists.py`](rule_lists.py) · 5 variants<br><span class="atom-table__blurb">If-then models you can read out loud.</span> | 3 | [`oner`](rule_lists.md#oner) [`ripper`](rule_lists.md#ripper) [`decision_list`](rule_lists.md#decision_list) [`cn2`](rule_lists.md#cn2) [`apriori`](rule_lists.md#apriori) |
| **[Tsetlin machine](tsetlin_machine.md)**<br>[`tsetlin_machine.py`](tsetlin_machine.py) · 5 variants<br><span class="atom-table__blurb">Propositional clauses learned by Tsetlin automata; bit-parallel and interpretable.</span> | 3 | [`classifier`](tsetlin_machine.md#classifier) [`regressor`](tsetlin_machine.md#regressor) [`coalesced`](tsetlin_machine.md#coalesced) [`drop_clause`](tsetlin_machine.md#drop_clause) [`weighted`](tsetlin_machine.md#weighted) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
