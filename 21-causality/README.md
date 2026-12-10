# 21 · Causality

> From correlation to intervention: identification, estimation and discovery.

Prediction is not explanation. This folder is the toolkit for answering 'what happens if we act?' — potential outcomes and estimators first, then the discovery algorithms that recover structure from observational data.

<!-- catalog:begin -->
**16 atoms · 75 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Potential outcomes](potential_outcomes.md)**<br>[`potential_outcomes.py`](potential_outcomes.py) · 6 variants<br><span class="atom-table__blurb">ATE/ATT/CATE and the identification assumptions behind them.</span> | 1 | [`ate`](potential_outcomes.md#ate) [`att`](potential_outcomes.md#att) [`cate`](potential_outcomes.md#cate) [`sate`](potential_outcomes.md#sate) [`randomized`](potential_outcomes.md#randomized) [`observational`](potential_outcomes.md#observational) |
| **[Propensity scores](propensity.md)**<br>[`propensity.py`](propensity.py) · 5 variants<br><span class="atom-table__blurb">IPW, matching, trimming and covariate balance.</span> | 1 | [`ipw`](propensity.md#ipw) [`matching`](propensity.md#matching) [`stratification`](propensity.md#stratification) [`trimming`](propensity.md#trimming) [`balance_check`](propensity.md#balance_check) |
| **[do-calculus](do_calculus.md)**<br>[`do_calculus.py`](do_calculus.py) · 5 variants<br><span class="atom-table__blurb">Backdoor and frontdoor adjustment; finding valid adjustment sets.</span> | 1 | [`backdoor`](do_calculus.md#backdoor) [`frontdoor`](do_calculus.md#frontdoor) [`adjustment_set`](do_calculus.md#adjustment_set) [`d_separation`](do_calculus.md#d_separation) [`counterfactual`](do_calculus.md#counterfactual) |
| **[Doubly robust](doubly_robust.md)**<br>[`doubly_robust.py`](doubly_robust.py) · 5 variants<br><span class="atom-table__blurb">AIPW, TMLE and cross-fitted double machine learning.</span> | 2 | [`aipw`](doubly_robust.md#aipw) [`tmle`](doubly_robust.md#tmle) [`dml`](doubly_robust.md#dml) [`cross_fitting`](doubly_robust.md#cross_fitting) [`orthogonal_scores`](doubly_robust.md#orthogonal_scores) |
| **[Meta-learners](meta_learners.md)**<br>[`meta_learners.py`](meta_learners.py) · 6 variants<br><span class="atom-table__blurb">S-, T-, X- and R-learners for heterogeneous effects.</span> | 2 | [`s_learner`](meta_learners.md#s_learner) [`t_learner`](meta_learners.md#t_learner) [`x_learner`](meta_learners.md#x_learner) [`r_learner`](meta_learners.md#r_learner) [`dr_learner`](meta_learners.md#dr_learner) [`causal_ml`](meta_learners.md#causal_ml) |
| **[Instrumental variables](instrumental_variables.md)**<br>[`instrumental_variables.py`](instrumental_variables.py) · 5 variants<br><span class="atom-table__blurb">Two-stage least squares and weak-instrument diagnostics.</span> | 2 | [`2sls`](instrumental_variables.md#2sls) [`control_function`](instrumental_variables.md#control_function) [`weak_instruments`](instrumental_variables.md#weak_instruments) [`late`](instrumental_variables.md#late) [`gmm_iv`](instrumental_variables.md#gmm_iv) |
| **[Difference-in-differences](diff_in_diff.md)**<br>[`diff_in_diff.py`](diff_in_diff.py) · 5 variants<br><span class="atom-table__blurb">Parallel trends, two-way fixed effects and event studies.</span> | 2 | [`twfe`](diff_in_diff.md#twfe) [`event_study`](diff_in_diff.md#event_study) [`staggered`](diff_in_diff.md#staggered) [`synthetic_did`](diff_in_diff.md#synthetic_did) [`parallel_trends_test`](diff_in_diff.md#parallel_trends_test) |
| **[PC algorithm](pc_algorithm.md)**<br>[`pc_algorithm.py`](pc_algorithm.py) · 5 variants<br><span class="atom-table__blurb">Constraint-based discovery with conditional independence tests.</span> | 2 | [`pc`](pc_algorithm.md#pc) [`fci`](pc_algorithm.md#fci) [`rfci`](pc_algorithm.md#rfci) [`cpdag`](pc_algorithm.md#cpdag) [`conditional_independence`](pc_algorithm.md#conditional_independence) |
| **[Causal forests](causal_forest.md)**<br>[`causal_forest.py`](causal_forest.py) · 4 variants<br><span class="atom-table__blurb">Honest splitting for conditional effect estimation.</span> | 3 | [`grf`](causal_forest.md#grf) [`honest_splitting`](causal_forest.md#honest_splitting) [`causal_tree`](causal_forest.md#causal_tree) [`policy_tree`](causal_forest.md#policy_tree) |
| **[Synthetic control](synthetic_control.md)**<br>[`synthetic_control.py`](synthetic_control.py) · 4 variants<br><span class="atom-table__blurb">Donor-pool weighting with placebo inference.</span> | 3 | [`synthetic_control`](synthetic_control.md#synthetic_control) [`synthetic_did`](synthetic_control.md#synthetic_did) [`placebo`](synthetic_control.md#placebo) [`conformal_inference`](synthetic_control.md#conformal_inference) |
| **[Regression discontinuity](regression_discontinuity.md)**<br>[`regression_discontinuity.py`](regression_discontinuity.py) · 5 variants<br><span class="atom-table__blurb">Local polynomial estimation and bandwidth choice.</span> | 3 | [`sharp`](regression_discontinuity.md#sharp) [`fuzzy`](regression_discontinuity.md#fuzzy) [`local_linear`](regression_discontinuity.md#local_linear) [`bandwidth_selection`](regression_discontinuity.md#bandwidth_selection) [`bias_corrected`](regression_discontinuity.md#bias_corrected) |
| **[Mediation analysis](mediation.md)**<br>[`mediation.py`](mediation.py) · 4 variants<br><span class="atom-table__blurb">Natural direct and indirect effects.</span> | 3 | [`natural_effects`](mediation.md#natural_effects) [`mediation_formula`](mediation.md#mediation_formula) [`interventional_effects`](mediation.md#interventional_effects) [`sensitivity`](mediation.md#sensitivity) |
| **[Score-based discovery](score_based_discovery.md)**<br>[`score_based_discovery.py`](score_based_discovery.py) · 4 variants<br><span class="atom-table__blurb">GES and hill-climbing over DAGs with BIC scores.</span> | 3 | [`ges`](score_based_discovery.md#ges) [`hill_climbing`](score_based_discovery.md#hill_climbing) [`order_search`](score_based_discovery.md#order_search) [`bic_score`](score_based_discovery.md#bic_score) |
| **[LiNGAM](lingam.md)**<br>[`lingam.py`](lingam.py) · 4 variants<br><span class="atom-table__blurb">Non-Gaussian linear identifiability via ICA.</span> | 3 | [`direct_lingam`](lingam.md#direct_lingam) [`ica_lingam`](lingam.md#ica_lingam) [`parsimonious`](lingam.md#parsimonious) [`var_lingam`](lingam.md#var_lingam) |
| **[NOTEARS](notears.md)**<br>[`notears.py`](notears.py) · 4 variants<br><span class="atom-table__blurb">Continuous acyclicity constraint for gradient-based discovery.</span> | 3 | [`notears`](notears.md#notears) [`notears_linear`](notears.md#notears_linear) [`notears_mlp`](notears.md#notears_mlp) [`dag_constraint`](notears.md#dag_constraint) |
| **[Sensitivity analysis](sensitivity.md)**<br>[`sensitivity.py`](sensitivity.py) · 4 variants<br><span class="atom-table__blurb">E-values and bounds for unmeasured confounding.</span> | 3 | [`e_value`](sensitivity.md#e_value) [`rosenbaum`](sensitivity.md#rosenbaum) [`omitted_variable_bounds`](sensitivity.md#omitted_variable_bounds) [`negative_control`](sensitivity.md#negative_control) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
