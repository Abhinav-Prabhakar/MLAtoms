# 06 · Latent structure & factorisation

> Low-rank structure: components, topics, codes and factors.

Most high-dimensional data is low-dimensional in disguise. This folder is about finding that structure: linear projections, independent components, non-negative parts, sparse codes and topic mixtures.

<!-- catalog:begin -->
**12 atoms · 58 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[PCA](pca.md)**<br>[`pca.py`](pca.py) · 7 variants<br><span class="atom-table__blurb">Six ways to compute the same projection.</span> | 1 | [`full_svd`](pca.md#full_svd) [`randomized`](pca.md#randomized) [`kernel_pca`](pca.md#kernel_pca) [`incremental`](pca.md#incremental) [`robust_pca`](pca.md#robust_pca) [`sparse_pca`](pca.md#sparse_pca) [`whitening`](pca.md#whitening) |
| **[Non-negative matrix factorisation](nmf.md)**<br>[`nmf.py`](nmf.py) · 7 variants<br><span class="atom-table__blurb">Parts-based factorisation with two divergence choices.</span> | 1 | [`frobenius_mu`](nmf.md#frobenius_mu) [`kl_mu`](nmf.md#kl_mu) [`als`](nmf.md#als) [`hals`](nmf.md#hals) [`sparse_nmf`](nmf.md#sparse_nmf) [`online_nmf`](nmf.md#online_nmf) [`semi_nmf`](nmf.md#semi_nmf) |
| **[Probabilistic PCA](probabilistic_pca.md)**<br>[`probabilistic_pca.py`](probabilistic_pca.py) · 4 variants<br><span class="atom-table__blurb">PCA as a latent-variable model, with missing data and noise.</span> | 2 | [`ppca_em`](probabilistic_pca.md#ppca_em) [`ppca_closed`](probabilistic_pca.md#ppca_closed) [`missing_data`](probabilistic_pca.md#missing_data) [`mixture_ppca`](probabilistic_pca.md#mixture_ppca) |
| **[Factor analysis](factor_analysis.md)**<br>[`factor_analysis.py`](factor_analysis.py) · 5 variants<br><span class="atom-table__blurb">Unique variances, rotation and interpretable factors.</span> | 2 | [`ml_fa`](factor_analysis.md#ml_fa) [`pca_fa`](factor_analysis.md#pca_fa) [`varimax`](factor_analysis.md#varimax) [`promax`](factor_analysis.md#promax) [`minres`](factor_analysis.md#minres) |
| **[Independent component analysis](ica.md)**<br>[`ica.py`](ica.py) · 6 variants<br><span class="atom-table__blurb">Unmixing sources that are statistically independent.</span> | 2 | [`fastica_deflation`](ica.md#fastica_deflation) [`fastica_symmetric`](ica.md#fastica_symmetric) [`infomax`](ica.md#infomax) [`jade`](ica.md#jade) [`kernel_ica`](ica.md#kernel_ica) [`whitening`](ica.md#whitening) |
| **[Latent semantic analysis](lsa.md)**<br>[`lsa.py`](lsa.py) · 4 variants<br><span class="atom-table__blurb">Truncated SVD of weighted term-document matrices.</span> | 2 | [`truncated_svd`](lsa.md#truncated_svd) [`randomized`](lsa.md#randomized) [`log_entropy`](lsa.md#log_entropy) [`tfidf_lsa`](lsa.md#tfidf_lsa) |
| **[Latent Dirichlet allocation](lda_topic.md)**<br>[`lda_topic.py`](lda_topic.py) · 4 variants<br><span class="atom-table__blurb">Topic mixtures: Gibbs, variational Bayes, streaming and seeds.</span> | 2 | [`collapsed_gibbs`](lda_topic.md#collapsed_gibbs) [`variational_bayes`](lda_topic.md#variational_bayes) [`online_lda`](lda_topic.md#online_lda) [`seeded_lda`](lda_topic.md#seeded_lda) |
| **[Canonical correlation](cca.md)**<br>[`cca.py`](cca.py) · 5 variants<br><span class="atom-table__blurb">Shared structure between two views.</span> | 2 | [`cca`](cca.md#cca) [`kernel_cca`](cca.md#kernel_cca) [`regularized_cca`](cca.md#regularized_cca) [`sparse_cca`](cca.md#sparse_cca) [`multi_view`](cca.md#multi_view) |
| **[Sparse coding](sparse_coding.md)**<br>[`sparse_coding.py`](sparse_coding.py) · 4 variants<br><span class="atom-table__blurb">L1-regularised codes over an overcomplete dictionary.</span> | 3 | [`omp`](sparse_coding.md#omp) [`lasso_sc`](sparse_coding.md#lasso_sc) [`fista_sc`](sparse_coding.md#fista_sc) [`group_sc`](sparse_coding.md#group_sc) |
| **[Dictionary learning](dictionary_learning.md)**<br>[`dictionary_learning.py`](dictionary_learning.py) · 4 variants<br><span class="atom-table__blurb">Learning the basis instead of assuming it.</span> | 3 | [`ksvd`](dictionary_learning.md#ksvd) [`mod`](dictionary_learning.md#mod) [`online_dl`](dictionary_learning.md#online_dl) [`sparse_dict`](dictionary_learning.md#sparse_dict) |
| **[Tensor decomposition](tensor_decomposition.md)**<br>[`tensor_decomposition.py`](tensor_decomposition.py) · 5 variants<br><span class="atom-table__blurb">Low-rank structure in more than two modes.</span> | 3 | [`cp_als`](tensor_decomposition.md#cp_als) [`cp_als_ls`](tensor_decomposition.md#cp_als_ls) [`tucker_hooi`](tensor_decomposition.md#tucker_hooi) [`hosvd`](tensor_decomposition.md#hosvd) [`parafac2`](tensor_decomposition.md#parafac2) |
| **[Probabilistic LSA](plsa.md)**<br>[`plsa.py`](plsa.py) · 3 variants<br><span class="atom-table__blurb">Aspect model fitted by EM; LDA's non-Bayesian ancestor.</span> | 3 | [`em`](plsa.md#em) [`tempered_em`](plsa.md#tempered_em) [`map_plsa`](plsa.md#map_plsa) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
