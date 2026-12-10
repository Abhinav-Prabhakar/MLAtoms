# 11 · Time series

> Forecasting atoms: from exponential smoothing to patch transformers.

Forecasting is a separate discipline because the data breaks i.i.d. assumptions. This folder spans the classical state-space methods, the decomposition toolbox, and the modern neural forecasters — each with the baseline it must beat.

<!-- catalog:begin -->
**16 atoms · 77 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Naive baselines](baselines.md)**<br>[`baselines.py`](baselines.py) · 6 variants<br><span class="atom-table__blurb">The forecasts your model has to beat.</span> | 1 | [`naive`](baselines.md#naive) [`seasonal_naive`](baselines.md#seasonal_naive) [`drift`](baselines.md#drift) [`mean`](baselines.md#mean) [`random_walk`](baselines.md#random_walk) [`snaive`](baselines.md#snaive) |
| **[ETS / Holt-Winters](ets.md)**<br>[`ets.py`](ets.py) · 7 variants<br><span class="atom-table__blurb">Error-trend-seasonal state-space exponential smoothing.</span> | 1 | [`simple_es`](ets.md#simple_es) [`holt`](ets.md#holt) [`damped_trend`](ets.md#damped_trend) [`holt_winters_add`](ets.md#holt_winters_add) [`holt_winters_mul`](ets.md#holt_winters_mul) [`ets_state_space`](ets.md#ets_state_space) [`auto_ets`](ets.md#auto_ets) |
| **[ARIMA](arima.md)**<br>[`arima.py`](arima.py) · 7 variants<br><span class="atom-table__blurb">AR, MA, differencing, SARIMA and ACF/PACF identification.</span> | 1 | [`ar`](arima.md#ar) [`ma`](arima.md#ma) [`arma`](arima.md#arma) [`arima`](arima.md#arima) [`sarima`](arima.md#sarima) [`arimax`](arima.md#arimax) [`auto_arima`](arima.md#auto_arima) |
| **[Vector autoregression](var.md)**<br>[`var.py`](var.py) · 6 variants<br><span class="atom-table__blurb">Multivariate autoregression and Granger causality.</span> | 2 | [`var`](var.md#var) [`varx`](var.md#varx) [`granger`](var.md#granger) [`irf`](var.md#irf) [`fevd`](var.md#fevd) [`var_ridge`](var.md#var_ridge) |
| **[GARCH](garch.md)**<br>[`garch.py`](garch.py) · 6 variants<br><span class="atom-table__blurb">Volatility clustering and variance forecasts.</span> | 2 | [`arch`](garch.md#arch) [`garch`](garch.md#garch) [`egarch`](garch.md#egarch) [`gjr_garch`](garch.md#gjr_garch) [`igarch`](garch.md#igarch) [`garch_t`](garch.md#garch_t) |
| **[STL decomposition](stl.md)**<br>[`stl.py`](stl.py) · 4 variants<br><span class="atom-table__blurb">LOESS seasonal-trend decomposition and robust variants.</span> | 2 | [`stl`](stl.md#stl) [`robust`](stl.md#robust) [`mstl`](stl.md#mstl) [`seasonal_windows`](stl.md#seasonal_windows) |
| **[Spectral analysis](spectral_analysis.md)**<br>[`spectral_analysis.py`](spectral_analysis.py) · 5 variants<br><span class="atom-table__blurb">Periodograms, Welch averaging and spectral features.</span> | 2 | [`periodogram`](spectral_analysis.md#periodogram) [`welch`](spectral_analysis.md#welch) [`multitaper`](spectral_analysis.md#multitaper) [`lomb_scargle`](spectral_analysis.md#lomb_scargle) [`stft_features`](spectral_analysis.md#stft_features) |
| **[DLinear](dlinear.md)**<br>[`dlinear.py`](dlinear.py) · 4 variants<br><span class="atom-table__blurb">Decomposition plus a linear layer: the transformer sanity check.</span> | 2 | [`dlinear`](dlinear.md#dlinear) [`nlinear`](dlinear.md#nlinear) [`moving_avg_decomp`](dlinear.md#moving_avg_decomp) [`channel_independent`](dlinear.md#channel_independent) |
| **[Theta method](theta.md)**<br>[`theta.py`](theta.py) · 4 variants<br><span class="atom-table__blurb">Theta lines: a simple method that beat far fancier ones.</span> | 3 | [`theta`](theta.md#theta) [`optimised_theta`](theta.md#optimised_theta) [`dstm`](theta.md#dstm) [`dynamic_theta`](theta.md#dynamic_theta) |
| **[Croston's method](croston.md)**<br>[`croston.py`](croston.py) · 4 variants<br><span class="atom-table__blurb">Intermittent demand by separating occurrence and size.</span> | 3 | [`croston`](croston.md#croston) [`sba`](croston.md#sba) [`tsb`](croston.md#tsb) [`optimized_croston`](croston.md#optimized_croston) |
| **[N-BEATS](nbeats.md)**<br>[`nbeats.py`](nbeats.py) · 4 variants<br><span class="atom-table__blurb">Basis-expansion blocks with doubly residual stacking.</span> | 3 | [`generic`](nbeats.md#generic) [`interpretable`](nbeats.md#interpretable) [`nbeatsx`](nbeats.md#nbeatsx) [`ensemble`](nbeats.md#ensemble) |
| **[N-HiTS](nhits.md)**<br>[`nhits.py`](nhits.py) · 3 variants<br><span class="atom-table__blurb">Multi-rate sampling and hierarchical interpolation.</span> | 3 | [`nhits`](nhits.md#nhits) [`multi_rate`](nhits.md#multi_rate) [`hierarchical_interp`](nhits.md#hierarchical_interp) |
| **[PatchTST](patchtst.md)**<br>[`patchtst.py`](patchtst.py) · 4 variants<br><span class="atom-table__blurb">Patch tokens with channel independence.</span> | 3 | [`patchtst`](patchtst.md#patchtst) [`channel_independent`](patchtst.md#channel_independent) [`supervised`](patchtst.md#supervised) [`self_supervised`](patchtst.md#self_supervised) |
| **[TSMixer](tsmixer.md)**<br>[`tsmixer.py`](tsmixer.py) · 4 variants<br><span class="atom-table__blurb">All-MLP token and channel mixing.</span> | 3 | [`tsmixer`](tsmixer.md#tsmixer) [`tsmixer_ext`](tsmixer.md#tsmixer_ext) [`time_mix`](tsmixer.md#time_mix) [`feature_mix`](tsmixer.md#feature_mix) |
| **[DeepAR](deepar.md)**<br>[`deepar.py`](deepar.py) · 5 variants<br><span class="atom-table__blurb">Probabilistic autoregressive RNN forecasting with likelihoods.</span> | 3 | [`deepar`](deepar.md#deepar) [`gaussian_likelihood`](deepar.md#gaussian_likelihood) [`negbin_likelihood`](deepar.md#negbin_likelihood) [`student_t`](deepar.md#student_t) [`quantile_output`](deepar.md#quantile_output) |
| **[Temporal fusion transformer](tft.md)**<br>[`tft.py`](tft.py) · 4 variants<br><span class="atom-table__blurb">Variable selection networks and interpretable attention.</span> | 3 | [`tft`](tft.md#tft) [`variable_selection`](tft.md#variable_selection) [`static_covariates`](tft.md#static_covariates) [`interpretable_attention`](tft.md#interpretable_attention) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
