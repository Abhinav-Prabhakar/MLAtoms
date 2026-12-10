# 02 · Linear models

> Closed-form, penalised and likelihood-based regression — still the best value per line of code.

Linear models are the control group of machine learning and, on small tabular problems, frequently the winner. This folder covers the algebra (QR, SVD, coordinate descent), the statistics (standard errors, effective degrees of freedom) and the extensions that make them flexible (splines, GLMs, quantiles).

<!-- catalog:begin -->
**15 atoms · 90 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Ordinary least squares](ols.md)**<br>[`ols.py`](ols.py) · 7 variants<br><span class="atom-table__blurb">Four ways to solve the same normal equations, with standard errors.</span> | 1 | [`normal_equations`](ols.md#normal_equations) [`qr`](ols.md#qr) [`svd_pinv`](ols.md#svd_pinv) [`cholesky`](ols.md#cholesky) [`recursive`](ols.md#recursive) [`with_intercept`](ols.md#with_intercept) [`standard_errors`](ols.md#standard_errors) |
| **[Ridge](ridge.md)**<br>[`ridge.py`](ridge.py) · 6 variants<br><span class="atom-table__blurb">L2 shrinkage solved by SVD: effective degrees of freedom and generalised cross-validation.</span> | 1 | [`closed_form`](ridge.md#closed_form) [`svd`](ridge.md#svd) [`generalized_ridge`](ridge.md#generalized_ridge) [`loo_cv`](ridge.md#loo_cv) [`group_ridge`](ridge.md#group_ridge) [`nuclear_norm`](ridge.md#nuclear_norm) |
| **[Lasso](lasso.md)**<br>[`lasso.py`](lasso.py) · 6 variants<br><span class="atom-table__blurb">L1 sparsity via coordinate descent and soft-thresholding, plus the full path.</span> | 1 | [`coordinate_descent`](lasso.md#coordinate_descent) [`lars`](lasso.md#lars) [`homotopy`](lasso.md#homotopy) [`path`](lasso.md#path) [`positive_lasso`](lasso.md#positive_lasso) [`group_lasso`](lasso.md#group_lasso) |
| **[Elastic net](elastic_net.md)**<br>[`elastic_net.py`](elastic_net.py) · 4 variants<br><span class="atom-table__blurb">L1 + L2: sparse selection that keeps correlated features together.</span> | 1 | [`naive`](elastic_net.md#naive) [`coordinate_descent`](elastic_net.md#coordinate_descent) [`path`](elastic_net.md#path) [`group_elastic_net`](elastic_net.md#group_elastic_net) |
| **[Logistic regression](logistic_regression.md)**<br>[`logistic_regression.py`](logistic_regression.py) · 8 variants<br><span class="atom-table__blurb">IRLS/Newton fitting, multinomial extension, separability handling.</span> | 1 | [`binomial`](logistic_regression.md#binomial) [`multinomial`](logistic_regression.md#multinomial) [`ordinal`](logistic_regression.md#ordinal) [`irls`](logistic_regression.md#irls) [`lbfgs`](logistic_regression.md#lbfgs) [`elastic_net`](logistic_regression.md#elastic_net) [`class_weight`](logistic_regression.md#class_weight) [`separable_fix`](logistic_regression.md#separable_fix) |
| **[Generalised linear models](glm.md)**<br>[`glm.py`](glm.py) · 9 variants<br><span class="atom-table__blurb">Exponential families, link functions and IRLS.</span> | 1 | [`poisson`](glm.md#poisson) [`gamma`](glm.md#gamma) [`binomial`](glm.md#binomial) [`tweedie`](glm.md#tweedie) [`negative_binomial`](glm.md#negative_binomial) [`log_link`](glm.md#log_link) [`identity_link`](glm.md#identity_link) [`offsets`](glm.md#offsets) [`dispersion`](glm.md#dispersion) |
| **[Robust regression](robust_regression.md)**<br>[`robust_regression.py`](robust_regression.py) · 6 variants<br><span class="atom-table__blurb">When a handful of points would otherwise own the fit.</span> | 2 | [`huber`](robust_regression.md#huber) [`irls_huber`](robust_regression.md#irls_huber) [`ransac`](robust_regression.md#ransac) [`theil_sen`](robust_regression.md#theil_sen) [`lad`](robust_regression.md#lad) [`tukey_biweight`](robust_regression.md#tukey_biweight) |
| **[Quantile regression](quantile_regression.md)**<br>[`quantile_regression.py`](quantile_regression.py) · 6 variants<br><span class="atom-table__blurb">Predict conditional quantiles, not just the mean.</span> | 2 | [`pinball`](quantile_regression.md#pinball) [`linear_programming`](quantile_regression.md#linear_programming) [`irwls`](quantile_regression.md#irwls) [`multiple_quantiles`](quantile_regression.md#multiple_quantiles) [`noncrossing`](quantile_regression.md#noncrossing) [`penalized`](quantile_regression.md#penalized) |
| **[Splines](splines.md)**<br>[`splines.py`](splines.py) · 7 variants<br><span class="atom-table__blurb">Piecewise polynomials that turn a linear model into a flexible one.</span> | 2 | [`natural_cubic`](splines.md#natural_cubic) [`b_spline`](splines.md#b_spline) [`p_spline`](splines.md#p_spline) [`truncated_power`](splines.md#truncated_power) [`smoothing_spline`](splines.md#smoothing_spline) [`cyclic`](splines.md#cyclic) [`tensor_product`](splines.md#tensor_product) |
| **[Additive models](gam.md)**<br>[`gam.py`](gam.py) · 6 variants<br><span class="atom-table__blurb">GAMs fitted by backfitting, with smooth terms and interactions.</span> | 2 | [`backfitting`](gam.md#backfitting) [`penalized`](gam.md#penalized) [`interactions`](gam.md#interactions) [`by_variable`](gam.md#by_variable) [`logistic_gam`](gam.md#logistic_gam) [`tgam`](gam.md#tgam) |
| **[Isotonic regression](isotonic.md)**<br>[`isotonic.py`](isotonic.py) · 5 variants<br><span class="atom-table__blurb">Pool-adjacent-violators for monotone fits and calibration maps.</span> | 2 | [`pava`](isotonic.md#pava) [`isotonic_l2`](isotonic.md#isotonic_l2) [`decreasing`](isotonic.md#decreasing) [`calibration_map`](isotonic.md#calibration_map) [`isotonic_boost`](isotonic.md#isotonic_boost) |
| **[Bayesian linear regression](bayesian_linear.md)**<br>[`bayesian_linear.py`](bayesian_linear.py) · 7 variants<br><span class="atom-table__blurb">A posterior instead of a point estimate, in closed form.</span> | 2 | [`conjugate`](bayesian_linear.md#conjugate) [`bayesian_ridge`](bayesian_linear.md#bayesian_ridge) [`ards`](bayesian_linear.md#ards) [`empirical_bayes`](bayesian_linear.md#empirical_bayes) [`predictive`](bayesian_linear.md#predictive) [`spike_slab`](bayesian_linear.md#spike_slab) [`horseshoe`](bayesian_linear.md#horseshoe) |
| **[Generalised least squares](gls.md)**<br>[`gls.py`](gls.py) · 5 variants<br><span class="atom-table__blurb">Weighted least squares under heteroscedastic, correlated noise.</span> | 2 | [`wls`](gls.md#wls) [`fgls`](gls.md#fgls) [`gls_cholesky`](gls.md#gls_cholesky) [`ar1_correlation`](gls.md#ar1_correlation) [`robust_sandwich`](gls.md#robust_sandwich) |
| **[Partial least squares](pls.md)**<br>[`pls.py`](pls.py) · 5 variants<br><span class="atom-table__blurb">PLS and NIPALS for wide, strongly collinear predictors.</span> | 3 | [`pls1`](pls.md#pls1) [`pls2`](pls.md#pls2) [`nipals`](pls.md#nipals) [`simpls`](pls.md#simpls) [`kernel_pls`](pls.md#kernel_pls) |
| **[Tobit regression](tobit.md)**<br>[`tobit.py`](tobit.py) · 3 variants<br><span class="atom-table__blurb">Censored regression by maximum likelihood.</span> | 3 | [`tobit`](tobit.md#tobit) [`two_limit`](tobit.md#two_limit) [`iv_tobit`](tobit.md#iv_tobit) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
