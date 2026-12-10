# 05 · Probabilistic models

> Probability as the model: priors, posteriors, filters and approximate inference.

A point prediction is a lossy summary. This folder builds the machinery for distributions: conjugate posteriors, Gaussian processes, state-space filters and the two workhorse approximations (variational inference, MCMC).

<!-- catalog:begin -->
**15 atoms · 87 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Naive Bayes](naive_bayes.md)**<br>[`naive_bayes.py`](naive_bayes.py) · 7 variants<br><span class="atom-table__blurb">Conditional independence as a feature, not a bug.</span> | 1 | [`gaussian`](naive_bayes.md#gaussian) [`multinomial`](naive_bayes.md#multinomial) [`bernoulli`](naive_bayes.md#bernoulli) [`categorical`](naive_bayes.md#categorical) [`complement`](naive_bayes.md#complement) [`semi_supervised`](naive_bayes.md#semi_supervised) [`tfidf`](naive_bayes.md#tfidf) |
| **[Discriminant analysis](discriminant_analysis.md)**<br>[`discriminant_analysis.py`](discriminant_analysis.py) · 6 variants<br><span class="atom-table__blurb">LDA, QDA, shrinkage and regularised discriminant analysis.</span> | 1 | [`lda`](discriminant_analysis.md#lda) [`qda`](discriminant_analysis.md#qda) [`shrinkage_lda`](discriminant_analysis.md#shrinkage_lda) [`rda`](discriminant_analysis.md#rda) [`fisher_lda`](discriminant_analysis.md#fisher_lda) [`multiclass`](discriminant_analysis.md#multiclass) |
| **[Gaussian process regression](gaussian_process.md)**<br>[`gaussian_process.py`](gaussian_process.py) · 9 variants<br><span class="atom-table__blurb">Kernels, posterior mean/variance and marginal likelihood by Cholesky.</span> | 1 | [`rbf`](gaussian_process.md#rbf) [`matern`](gaussian_process.md#matern) [`rational_quadratic`](gaussian_process.md#rational_quadratic) [`periodic`](gaussian_process.md#periodic) [`linear`](gaussian_process.md#linear) [`sum_kernel`](gaussian_process.md#sum_kernel) [`product_kernel`](gaussian_process.md#product_kernel) [`sparse_gp`](gaussian_process.md#sparse_gp) [`warped`](gaussian_process.md#warped) |
| **[Bayesian inference](bayesian_inference.md)**<br>[`bayesian_inference.py`](bayesian_inference.py) · 7 variants<br><span class="atom-table__blurb">MLE, MAP, conjugate priors and credible intervals.</span> | 1 | [`mle`](bayesian_inference.md#mle) [`map`](bayesian_inference.md#map) [`conjugate_normal`](bayesian_inference.md#conjugate_normal) [`beta_binomial`](bayesian_inference.md#beta_binomial) [`dirichlet_multinomial`](bayesian_inference.md#dirichlet_multinomial) [`credible_intervals`](bayesian_inference.md#credible_intervals) [`posterior_predictive`](bayesian_inference.md#posterior_predictive) |
| **[MCMC](mcmc.md)**<br>[`mcmc.py`](mcmc.py) · 7 variants<br><span class="atom-table__blurb">Sampling the posterior when algebra fails.</span> | 2 | [`metropolis_hastings`](mcmc.md#metropolis_hastings) [`gibbs`](mcmc.md#gibbs) [`hmc`](mcmc.md#hmc) [`nuts`](mcmc.md#nuts) [`slice_sampling`](mcmc.md#slice_sampling) [`adaptive_metropolis`](mcmc.md#adaptive_metropolis) [`diagnostics`](mcmc.md#diagnostics) |
| **[Variational inference](variational_inference.md)**<br>[`variational_inference.py`](variational_inference.py) · 5 variants<br><span class="atom-table__blurb">Turn integration into optimisation.</span> | 2 | [`mean_field`](variational_inference.md#mean_field) [`cavi`](variational_inference.md#cavi) [`reparameterization`](variational_inference.md#reparameterization) [`structured_vi`](variational_inference.md#structured_vi) [`black_box_vi`](variational_inference.md#black_box_vi) |
| **[Kalman filter](kalman.md)**<br>[`kalman.py`](kalman.py) · 6 variants<br><span class="atom-table__blurb">Optimal filtering for linear-Gaussian state space models.</span> | 2 | [`kf`](kalman.md#kf) [`ekf`](kalman.md#ekf) [`ukf`](kalman.md#ukf) [`information_filter`](kalman.md#information_filter) [`rts_smoother`](kalman.md#rts_smoother) [`missing_obs`](kalman.md#missing_obs) |
| **[Particle filter](particle_filter.md)**<br>[`particle_filter.py`](particle_filter.py) · 6 variants<br><span class="atom-table__blurb">Sequential Monte Carlo for nonlinear, non-Gaussian state.</span> | 2 | [`sir`](particle_filter.md#sir) [`sis`](particle_filter.md#sis) [`auxiliary_pf`](particle_filter.md#auxiliary_pf) [`systematic_resample`](particle_filter.md#systematic_resample) [`stratified_resample`](particle_filter.md#stratified_resample) [`regularized_pf`](particle_filter.md#regularized_pf) |
| **[Hierarchical Bayes](hierarchical_bayes.md)**<br>[`hierarchical_bayes.py`](hierarchical_bayes.py) · 5 variants<br><span class="atom-table__blurb">Partial pooling, shrinkage and empirical Bayes.</span> | 2 | [`partial_pooling`](hierarchical_bayes.md#partial_pooling) [`full_pooling`](hierarchical_bayes.md#full_pooling) [`no_pooling`](hierarchical_bayes.md#no_pooling) [`empirical_bayes`](hierarchical_bayes.md#empirical_bayes) [`noncentered`](hierarchical_bayes.md#noncentered) |
| **[Graphical models](pgm.md)**<br>[`pgm.py`](pgm.py) · 6 variants<br><span class="atom-table__blurb">Factor graphs, variable elimination and belief propagation.</span> | 2 | [`factor_graph`](pgm.md#factor_graph) [`variable_elimination`](pgm.md#variable_elimination) [`belief_propagation`](pgm.md#belief_propagation) [`junction_tree`](pgm.md#junction_tree) [`sum_product`](pgm.md#sum_product) [`max_product`](pgm.md#max_product) |
| **[GP classification](gp_classification.md)**<br>[`gp_classification.py`](gp_classification.py) · 5 variants<br><span class="atom-table__blurb">Gaussian processes with non-Gaussian likelihoods.</span> | 3 | [`laplace`](gp_classification.md#laplace) [`expectation_propagation`](gp_classification.md#expectation_propagation) [`probit`](gp_classification.md#probit) [`logistic`](gp_classification.md#logistic) [`one_vs_rest`](gp_classification.md#one_vs_rest) |
| **[Dirichlet process](dirichlet_process.md)**<br>[`dirichlet_process.py`](dirichlet_process.py) · 5 variants<br><span class="atom-table__blurb">Nonparametric priors that grow the model with the data.</span> | 3 | [`crp`](dirichlet_process.md#crp) [`stick_breaking`](dirichlet_process.md#stick_breaking) [`dpmm`](dirichlet_process.md#dpmm) [`truncated_dp`](dirichlet_process.md#truncated_dp) [`dp_means`](dirichlet_process.md#dp_means) |
| **[Laplace approximation](laplace_approximation.md)**<br>[`laplace_approximation.py`](laplace_approximation.py) · 4 variants<br><span class="atom-table__blurb">Gaussian around the mode: predictive uncertainty from the Hessian.</span> | 3 | [`diag_hessian`](laplace_approximation.md#diag_hessian) [`full_hessian`](laplace_approximation.md#full_hessian) [`kfac_laplace`](laplace_approximation.md#kfac_laplace) [`predictive`](laplace_approximation.md#predictive) |
| **[Expectation propagation](expectation_propagation.md)**<br>[`expectation_propagation.py`](expectation_propagation.py) · 3 variants<br><span class="atom-table__blurb">Moment matching to approximate intractable posteriors.</span> | 3 | [`ep`](expectation_propagation.md#ep) [`damped_ep`](expectation_propagation.md#damped_ep) [`ep_for_gp`](expectation_propagation.md#ep_for_gp) |
| **[Copulas](copula.md)**<br>[`copula.py`](copula.py) · 6 variants<br><span class="atom-table__blurb">Dependence beyond correlation, with correct margins.</span> | 3 | [`gaussian`](copula.md#gaussian) [`t`](copula.md#t) [`clayton`](copula.md#clayton) [`gumbel`](copula.md#gumbel) [`frank`](copula.md#frank) [`vine`](copula.md#vine) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
