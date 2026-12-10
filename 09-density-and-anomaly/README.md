# 09 · Density & anomaly

> How likely is this point? Density estimation and the detectors built on it.

Anomaly detection is density estimation with a threshold. This folder gives you the estimators (KDE, copulas, extreme-value tails) and the practical scorers (LOF, isolation forest, Mahalanobis, reconstruction error) that industry actually deploys.

<!-- catalog:begin -->
**11 atoms · 49 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Kernel density estimation](kde.md)**<br>[`kde.py`](kde.py) · 8 variants<br><span class="atom-table__blurb">Kernels, bandwidth rules and tree acceleration.</span> | 1 | [`gaussian`](kde.md#gaussian) [`epanechnikov`](kde.md#epanechnikov) [`tophat`](kde.md#tophat) [`silverman`](kde.md#silverman) [`scott`](kde.md#scott) [`cv_bandwidth`](kde.md#cv_bandwidth) [`tree_kde`](kde.md#tree_kde) [`product_kernel`](kde.md#product_kernel) |
| **[Isolation forest](isolation_forest.md)**<br>[`isolation_forest.py`](isolation_forest.py) · 4 variants<br><span class="atom-table__blurb">Anomalies are isolated in fewer random splits.</span> | 1 | [`iforest`](isolation_forest.md#iforest) [`extended`](isolation_forest.md#extended) [`anomaly_score`](isolation_forest.md#anomaly_score) [`max_samples`](isolation_forest.md#max_samples) |
| **[Local outlier factor](lof.md)**<br>[`lof.py`](lof.py) · 4 variants<br><span class="atom-table__blurb">Local reachability density ratios: density-relative outliers.</span> | 1 | [`lof`](lof.md#lof) [`simplified_lof`](lof.md#simplified_lof) [`cluster_lof`](lof.md#cluster_lof) [`lof_knn`](lof.md#lof_knn) |
| **[Histogram density](histogram_density.md)**<br>[`histogram_density.py`](histogram_density.py) · 4 variants<br><span class="atom-table__blurb">Binning rules and the bias-variance of histogram estimates.</span> | 2 | [`fd_rule`](histogram_density.md#fd_rule) [`sturges`](histogram_density.md#sturges) [`scott`](histogram_density.md#scott) [`bayesian_blocks`](histogram_density.md#bayesian_blocks) |
| **[Mahalanobis / MCD](mahalanobis.md)**<br>[`mahalanobis.py`](mahalanobis.py) · 4 variants<br><span class="atom-table__blurb">Hotelling T-squared and robust covariance for multivariate outliers.</span> | 2 | [`hotelling_t2`](mahalanobis.md#hotelling_t2) [`mcd`](mahalanobis.md#mcd) [`ogk`](mahalanobis.md#ogk) [`shrinkage`](mahalanobis.md#shrinkage) |
| **[HBOS](hbos.md)**<br>[`hbos.py`](hbos.py) · 3 variants<br><span class="atom-table__blurb">Histogram-based outlier scores with dynamic binning.</span> | 2 | [`static_bins`](hbos.md#static_bins) [`dynamic_bins`](hbos.md#dynamic_bins) [`adaptive`](hbos.md#adaptive) |
| **[Autoencoder anomaly](autoencoder_anomaly.md)**<br>[`autoencoder_anomaly.py`](autoencoder_anomaly.py) · 5 variants<br><span class="atom-table__blurb">Reconstruction error as a novelty score, with thresholding.</span> | 2 | [`ae`](autoencoder_anomaly.md#ae) [`vae`](autoencoder_anomaly.md#vae) [`lstm_ae`](autoencoder_anomaly.md#lstm_ae) [`denoising_ae`](autoencoder_anomaly.md#denoising_ae) [`thresholding`](autoencoder_anomaly.md#thresholding) |
| **[Change-point detection](change_point.md)**<br>[`change_point.py`](change_point.py) · 5 variants<br><span class="atom-table__blurb">Finding where the process changed, not just that it is unusual.</span> | 2 | [`bocpd`](change_point.md#bocpd) [`pelt`](change_point.md#pelt) [`cusum`](change_point.md#cusum) [`binary_segmentation`](change_point.md#binary_segmentation) [`window_based`](change_point.md#window_based) |
| **[Elliptic envelope](elliptic_envelope.md)**<br>[`elliptic_envelope.py`](elliptic_envelope.py) · 4 variants<br><span class="atom-table__blurb">Robust covariance ellipsoids as a novelty boundary.</span> | 2 | [`mcd_ellipse`](elliptic_envelope.md#mcd_ellipse) [`min_cov_det`](elliptic_envelope.md#min_cov_det) [`shrinkage`](elliptic_envelope.md#shrinkage) [`chi2_threshold`](elliptic_envelope.md#chi2_threshold) |
| **[COPOD](copod.md)**<br>[`copod.py`](copod.py) · 3 variants<br><span class="atom-table__blurb">Empirical copula tail probabilities: parameter-free outlier scoring.</span> | 3 | [`copod`](copod.md#copod) [`copod_skew`](copod.md#copod_skew) [`ecod`](copod.md#ecod) |
| **[Extreme value theory](extreme_value.md)**<br>[`extreme_value.py`](extreme_value.py) · 5 variants<br><span class="atom-table__blurb">Peaks-over-threshold and generalised Pareto tail modelling.</span> | 3 | [`pot`](extreme_value.md#pot) [`gpd`](extreme_value.md#gpd) [`block_maxima`](extreme_value.md#block_maxima) [`gev`](extreme_value.md#gev) [`return_level`](extreme_value.md#return_level) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
