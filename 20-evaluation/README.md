# 20 · Evaluation & uncertainty

> Knowing whether you are right — and how much you do not know.

A model is only as good as the evidence behind it. This folder covers honest resampling, calibrated probabilities, conformal guarantees, drift monitoring and the statistical tests that stop you shipping noise.

<!-- catalog:begin -->
**11 atoms · 68 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Resampling](resampling.md)**<br>[`resampling.py`](resampling.py) · 8 variants<br><span class="atom-table__blurb">Holdout, k-fold, stratified/group/time-series and nested CV.</span> | 1 | [`holdout`](resampling.md#holdout) [`kfold`](resampling.md#kfold) [`stratified`](resampling.md#stratified) [`group`](resampling.md#group) [`time_series_split`](resampling.md#time_series_split) [`nested_cv`](resampling.md#nested_cv) [`repeated_cv`](resampling.md#repeated_cv) [`leave_one_out`](resampling.md#leave_one_out) |
| **[Bootstrap](bootstrap.md)**<br>[`bootstrap.py`](bootstrap.py) · 5 variants<br><span class="atom-table__blurb">Percentile, BCa and paired bootstrap intervals.</span> | 1 | [`percentile`](bootstrap.md#percentile) [`bca`](bootstrap.md#bca) [`paired`](bootstrap.md#paired) [`block_bootstrap`](bootstrap.md#block_bootstrap) [`bayesian_bootstrap`](bootstrap.md#bayesian_bootstrap) |
| **[Calibration](calibration.md)**<br>[`calibration.py`](calibration.py) · 6 variants<br><span class="atom-table__blurb">Platt, isotonic and temperature scaling; reliability diagrams.</span> | 1 | [`platt`](calibration.md#platt) [`isotonic`](calibration.md#isotonic) [`temperature`](calibration.md#temperature) [`beta`](calibration.md#beta) [`dirichlet`](calibration.md#dirichlet) [`reliability_diagram`](calibration.md#reliability_diagram) |
| **[Interpretability](interpretability.md)**<br>[`interpretability.py`](interpretability.py) · 9 variants<br><span class="atom-table__blurb">Permutation importance, SHAP, PDP/ICE and integrated gradients.</span> | 1 | [`permutation`](interpretability.md#permutation) [`shap`](interpretability.md#shap) [`kernel_shap`](interpretability.md#kernel_shap) [`tree_shap`](interpretability.md#tree_shap) [`pdp`](interpretability.md#pdp) [`ice`](interpretability.md#ice) [`ale`](interpretability.md#ale) [`integrated_gradients`](interpretability.md#integrated_gradients) [`lime`](interpretability.md#lime) |
| **[Conformal prediction](conformal.md)**<br>[`conformal.py`](conformal.py) · 7 variants<br><span class="atom-table__blurb">Split, Jackknife+ and Mondrian sets with coverage guarantees.</span> | 2 | [`split`](conformal.md#split) [`full`](conformal.md#full) [`jackknife_plus`](conformal.md#jackknife_plus) [`cv_plus`](conformal.md#cv_plus) [`mondrian`](conformal.md#mondrian) [`adaptive`](conformal.md#adaptive) [`conformalized_quantile`](conformal.md#conformalized_quantile) |
| **[Uncertainty estimation](uncertainty.md)**<br>[`uncertainty.py`](uncertainty.py) · 6 variants<br><span class="atom-table__blurb">MC dropout, deep ensembles and epistemic/aleatoric decomposition.</span> | 2 | [`mc_dropout`](uncertainty.md#mc_dropout) [`deep_ensembles`](uncertainty.md#deep_ensembles) [`quantile_regression`](uncertainty.md#quantile_regression) [`evidential`](uncertainty.md#evidential) [`gaussian_process`](uncertainty.md#gaussian_process) [`swag`](uncertainty.md#swag) |
| **[Drift detection](drift_detection.md)**<br>[`drift_detection.py`](drift_detection.py) · 7 variants<br><span class="atom-table__blurb">ADWIN, DDM, KS and PSI monitors for production.</span> | 2 | [`adwin`](drift_detection.md#adwin) [`ddm`](drift_detection.md#ddm) [`eddm`](drift_detection.md#eddm) [`ks`](drift_detection.md#ks) [`psi`](drift_detection.md#psi) [`mmd`](drift_detection.md#mmd) [`page_hinkley`](drift_detection.md#page_hinkley) |
| **[A/B testing](ab_testing.md)**<br>[`ab_testing.py`](ab_testing.py) · 5 variants<br><span class="atom-table__blurb">Power, sequential tests and CUPED variance reduction.</span> | 2 | [`frequentist`](ab_testing.md#frequentist) [`sequential`](ab_testing.md#sequential) [`cuped`](ab_testing.md#cuped) [`bayesian`](ab_testing.md#bayesian) [`delta_method`](ab_testing.md#delta_method) |
| **[Hypothesis tests](hypothesis_tests.md)**<br>[`hypothesis_tests.py`](hypothesis_tests.py) · 6 variants<br><span class="atom-table__blurb">McNemar, Wilcoxon, permutation tests and multiplicity control.</span> | 2 | [`mcnemar`](hypothesis_tests.md#mcnemar) [`wilcoxon`](hypothesis_tests.md#wilcoxon) [`permutation`](hypothesis_tests.md#permutation) [`t_test`](hypothesis_tests.md#t_test) [`friedman`](hypothesis_tests.md#friedman) [`holm_bonferroni`](hypothesis_tests.md#holm_bonferroni) |
| **[Selective prediction](selective_prediction.md)**<br>[`selective_prediction.py`](selective_prediction.py) · 4 variants<br><span class="atom-table__blurb">Abstention policies and risk-coverage curves.</span> | 3 | [`threshold`](selective_prediction.md#threshold) [`risk_coverage`](selective_prediction.md#risk_coverage) [`conformal_abstain`](selective_prediction.md#conformal_abstain) [`learning_to_defer`](selective_prediction.md#learning_to_defer) |
| **[Fairness metrics](fairness.md)**<br>[`fairness.py`](fairness.py) · 5 variants<br><span class="atom-table__blurb">Demographic parity, equalised odds and group calibration.</span> | 3 | [`demographic_parity`](fairness.md#demographic_parity) [`equalized_odds`](fairness.md#equalized_odds) [`equal_opportunity`](fairness.md#equal_opportunity) [`calibration_by_group`](fairness.md#calibration_by_group) [`disparate_impact`](fairness.md#disparate_impact) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
