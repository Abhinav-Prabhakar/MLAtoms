# 03 · Kernels & instance-based

> Similarity is a model: margins, kernels, prototypes and neighbours.

Kernel methods turn inner products into hypothesis spaces, and instance-based methods turn the training set into the model. Together they explain why deep learning works (neural tangent kernels) and give you baselines that are hard to beat on small data.

<!-- catalog:begin -->
**13 atoms · 74 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Support vector machine](svm.md)**<br>[`svm.py`](svm.py) · 12 variants<br><span class="atom-table__blurb">Max-margin classification from the primal to a working SMO solver.</span> | 1 | [`hard_margin`](svm.md#hard_margin) [`soft_margin`](svm.md#soft_margin) [`dual`](svm.md#dual) [`smo`](svm.md#smo) [`linear`](svm.md#linear) [`polynomial`](svm.md#polynomial) [`rbf`](svm.md#rbf) [`sigmoid`](svm.md#sigmoid) [`nu_svm`](svm.md#nu_svm) [`class_weight`](svm.md#class_weight) [`ovo`](svm.md#ovo) [`ovr`](svm.md#ovr) |
| **[Kernel ridge](kernel_ridge.md)**<br>[`kernel_ridge.py`](kernel_ridge.py) · 6 variants<br><span class="atom-table__blurb">Representer theorem in closed form: the kernel least-squares solution.</span> | 1 | [`linear`](kernel_ridge.md#linear) [`rbf`](kernel_ridge.md#rbf) [`laplacian`](kernel_ridge.md#laplacian) [`polynomial`](kernel_ridge.md#polynomial) [`nystrom`](kernel_ridge.md#nystrom) [`leave_one_out`](kernel_ridge.md#leave_one_out) |
| **[k-nearest neighbours](knn.md)**<br>[`knn.py`](knn.py) · 9 variants<br><span class="atom-table__blurb">Voting and regression with trees, weights and dimensionality caveats.</span> | 1 | [`classification`](knn.md#classification) [`regression`](knn.md#regression) [`uniform`](knn.md#uniform) [`distance_weighted`](knn.md#distance_weighted) [`kd_tree`](knn.md#kd_tree) [`ball_tree`](knn.md#ball_tree) [`cosine`](knn.md#cosine) [`edited_knn`](knn.md#edited_knn) [`condensed_knn`](knn.md#condensed_knn) |
| **[Support vector regression](svr.md)**<br>[`svr.py`](svr.py) · 5 variants<br><span class="atom-table__blurb">Epsilon-insensitive support vector regression.</span> | 2 | [`epsilon_svr`](svr.md#epsilon_svr) [`nu_svr`](svr.md#nu_svr) [`linear`](svr.md#linear) [`rbf`](svr.md#rbf) [`smo`](svr.md#smo) |
| **[RBF networks](rbf_network.md)**<br>[`rbf_network.py`](rbf_network.py) · 5 variants<br><span class="atom-table__blurb">Radial basis units with k-means centres and least-squares readout.</span> | 2 | [`exact_interpolation`](rbf_network.md#exact_interpolation) [`kmeans_centers`](rbf_network.md#kmeans_centers) [`ols_readout`](rbf_network.md#ols_readout) [`normalized_rbf`](rbf_network.md#normalized_rbf) [`grnn`](rbf_network.md#grnn) |
| **[Random features](random_features.md)**<br>[`random_features.py`](random_features.py) · 6 variants<br><span class="atom-table__blurb">Random kitchen sinks: Monte Carlo kernel approximation at scale.</span> | 2 | [`rff`](random_features.md#rff) [`orf`](random_features.md#orf) [`laplacian`](random_features.md#laplacian) [`polynomial`](random_features.md#polynomial) [`sparse_jlt`](random_features.md#sparse_jlt) [`nystrom`](random_features.md#nystrom) |
| **[One-class models](one_class.md)**<br>[`one_class.py`](one_class.py) · 4 variants<br><span class="atom-table__blurb">One-class SVM and SVDD: a boundary around normal data.</span> | 2 | [`ocsvm`](one_class.md#ocsvm) [`svdd`](one_class.md#svdd) [`kernel_ocsvm`](one_class.md#kernel_ocsvm) [`nu_one_class`](one_class.md#nu_one_class) |
| **[Nearest centroid](nearest_centroid.md)**<br>[`nearest_centroid.py`](nearest_centroid.py) · 4 variants<br><span class="atom-table__blurb">Shrunken centroids and prototypes as a strong, fast baseline.</span> | 2 | [`standard`](nearest_centroid.md#standard) [`shrunken`](nearest_centroid.md#shrunken) [`nearest_subclass`](nearest_centroid.md#nearest_subclass) [`cosine`](nearest_centroid.md#cosine) |
| **[Nystrom approximation](nystrom.md)**<br>[`nystrom.py`](nystrom.py) · 4 variants<br><span class="atom-table__blurb">Low-rank kernel approximation from a landmark subset.</span> | 3 | [`standard`](nystrom.md#standard) [`ensemble`](nystrom.md#ensemble) [`streaming`](nystrom.md#streaming) [`with_kernel_ridge`](nystrom.md#with_kernel_ridge) |
| **[Metric learning](metric_learning.md)**<br>[`metric_learning.py`](metric_learning.py) · 5 variants<br><span class="atom-table__blurb">Learn the distance instead of assuming it.</span> | 3 | [`lmnn`](metric_learning.md#lmnn) [`nca`](metric_learning.md#nca) [`itml`](metric_learning.md#itml) [`mvp`](metric_learning.md#mvp) [`deep_metric`](metric_learning.md#deep_metric) |
| **[Multiple kernel learning](multiple_kernel.md)**<br>[`multiple_kernel.py`](multiple_kernel.py) · 4 variants<br><span class="atom-table__blurb">Combine kernels and learn the weights.</span> | 3 | [`average`](multiple_kernel.md#average) [`alignment`](multiple_kernel.md#alignment) [`mkl_svm`](multiple_kernel.md#mkl_svm) [`easy_mkl`](multiple_kernel.md#easy_mkl) |
| **[MMD & HSIC](mmd.md)**<br>[`mmd.py`](mmd.py) · 5 variants<br><span class="atom-table__blurb">Kernel two-sample and independence tests with permutation calibration.</span> | 3 | [`quadratic`](mmd.md#quadratic) [`linear_time`](mmd.md#linear_time) [`mmd_rbf`](mmd.md#mmd_rbf) [`hsic`](mmd.md#hsic) [`permutation_test`](mmd.md#permutation_test) |
| **[Learning vector quantisation](lvq.md)**<br>[`lvq.py`](lvq.py) · 5 variants<br><span class="atom-table__blurb">Prototype-based classifiers with attraction/repulsion updates.</span> | 3 | [`lvq1`](lvq.md#lvq1) [`lvq2`](lvq.md#lvq2) [`lvq3`](lvq.md#lvq3) [`glvq`](lvq.md#glvq) [`grlvq`](lvq.md#grlvq) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
