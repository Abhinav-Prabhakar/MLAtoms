# 07 · Clustering

> Grouping without labels: centroid, density, graph, hierarchy and mixtures.

Clustering has no single objective, which is why there are a dozen algorithms and no winner. Each file here states the objective it optimises so you can pick the one that matches your notion of a cluster.

<!-- catalog:begin -->
**16 atoms · 76 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[k-means](kmeans.md)**<br>[`kmeans.py`](kmeans.py) · 7 variants<br><span class="atom-table__blurb">Lloyd's algorithm and the details that decide whether it works.</span> | 1 | [`lloyd`](kmeans.md#lloyd) [`kmeans_plusplus`](kmeans.md#kmeans_plusplus) [`mini_batch`](kmeans.md#mini_batch) [`elkan`](kmeans.md#elkan) [`bisecting`](kmeans.md#bisecting) [`spherical`](kmeans.md#spherical) [`empty_cluster_fix`](kmeans.md#empty_cluster_fix) |
| **[Gaussian mixture](gmm.md)**<br>[`gmm.py`](gmm.py) · 7 variants<br><span class="atom-table__blurb">Soft assignments with a likelihood you can compare across k.</span> | 1 | [`full`](gmm.md#full) [`diag`](gmm.md#diag) [`spherical`](gmm.md#spherical) [`tied`](gmm.md#tied) [`variational`](gmm.md#variational) [`bic_selection`](gmm.md#bic_selection) [`map_mixture`](gmm.md#map_mixture) |
| **[DBSCAN](dbscan.md)**<br>[`dbscan.py`](dbscan.py) · 4 variants<br><span class="atom-table__blurb">Density reachability, border points and the eps/minPts trade-off.</span> | 1 | [`standard`](dbscan.md#standard) [`with_index`](dbscan.md#with_index) [`weighted`](dbscan.md#weighted) [`fuzzy_dbscan`](dbscan.md#fuzzy_dbscan) |
| **[HDBSCAN](hdbscan.md)**<br>[`hdbscan.py`](hdbscan.py) · 5 variants<br><span class="atom-table__blurb">Mutual reachability, the condensed tree and cluster stability.</span> | 1 | [`hdbscan`](hdbscan.md#hdbscan) [`hdbscan_star`](hdbscan.md#hdbscan_star) [`soft_clustering`](hdbscan.md#soft_clustering) [`approximate`](hdbscan.md#approximate) [`stability`](hdbscan.md#stability) |
| **[Spectral clustering](spectral_clustering.md)**<br>[`spectral_clustering.py`](spectral_clustering.py) · 5 variants<br><span class="atom-table__blurb">Clusters as cuts in a similarity graph.</span> | 1 | [`normalized`](spectral_clustering.md#normalized) [`unnormalized`](spectral_clustering.md#unnormalized) [`ng_jordan_weiss`](spectral_clustering.md#ng_jordan_weiss) [`self_tuning`](spectral_clustering.md#self_tuning) [`multiway`](spectral_clustering.md#multiway) |
| **[Hierarchical clustering](agglomerative.md)**<br>[`agglomerative.py`](agglomerative.py) · 8 variants<br><span class="atom-table__blurb">Linkage criteria, dendrograms and cutting strategies.</span> | 1 | [`single`](agglomerative.md#single) [`complete`](agglomerative.md#complete) [`average`](agglomerative.md#average) [`ward`](agglomerative.md#ward) [`centroid`](agglomerative.md#centroid) [`median`](agglomerative.md#median) [`connectivity_constrained`](agglomerative.md#connectivity_constrained) [`cut_height`](agglomerative.md#cut_height) |
| **[k-medoids](kmedoids.md)**<br>[`kmedoids.py`](kmedoids.py) · 5 variants<br><span class="atom-table__blurb">Medoids instead of means, so any distance works.</span> | 2 | [`pam`](kmedoids.md#pam) [`voronoi_iteration`](kmedoids.md#voronoi_iteration) [`clara`](kmedoids.md#clara) [`clarans`](kmedoids.md#clarans) [`alternating`](kmedoids.md#alternating) |
| **[OPTICS](optics.md)**<br>[`optics.py`](optics.py) · 3 variants<br><span class="atom-table__blurb">Reachability plots for clusters of varying density.</span> | 2 | [`optics`](optics.md#optics) [`optics_xi`](optics.md#optics_xi) [`reachability`](optics.md#reachability) |
| **[Mean shift](mean_shift.md)**<br>[`mean_shift.py`](mean_shift.py) · 4 variants<br><span class="atom-table__blurb">Mode seeking with a bandwidth-defined kernel.</span> | 2 | [`flat`](mean_shift.md#flat) [`gaussian`](mean_shift.md#gaussian) [`adaptive_bandwidth`](mean_shift.md#adaptive_bandwidth) [`merge`](mean_shift.md#merge) |
| **[Fuzzy c-means](fuzzy_cmeans.md)**<br>[`fuzzy_cmeans.py`](fuzzy_cmeans.py) · 4 variants<br><span class="atom-table__blurb">Soft memberships and the fuzzifier.</span> | 2 | [`fcm`](fuzzy_cmeans.md#fcm) [`possibilistic`](fuzzy_cmeans.md#possibilistic) [`gustafson_kessel`](fuzzy_cmeans.md#gustafson_kessel) [`noise_clustering`](fuzzy_cmeans.md#noise_clustering) |
| **[Cluster validity](cluster_validity.md)**<br>[`cluster_validity.py`](cluster_validity.py) · 6 variants<br><span class="atom-table__blurb">Choosing k without lying to yourself.</span> | 2 | [`silhouette`](cluster_validity.md#silhouette) [`davies_bouldin`](cluster_validity.md#davies_bouldin) [`calinski_harabasz`](cluster_validity.md#calinski_harabasz) [`gap`](cluster_validity.md#gap) [`dunn`](cluster_validity.md#dunn) [`rand_index`](cluster_validity.md#rand_index) |
| **[BIRCH](birch.md)**<br>[`birch.py`](birch.py) · 3 variants<br><span class="atom-table__blurb">Clustering-features tree for incremental, one-pass clustering.</span> | 3 | [`birch`](birch.md#birch) [`cf_tree`](birch.md#cf_tree) [`phase1_phase2`](birch.md#phase1_phase2) |
| **[Affinity propagation](affinity_propagation.md)**<br>[`affinity_propagation.py`](affinity_propagation.py) · 3 variants<br><span class="atom-table__blurb">Exemplar selection by message passing.</span> | 3 | [`ap`](affinity_propagation.md#ap) [`damped`](affinity_propagation.md#damped) [`sparse_ap`](affinity_propagation.md#sparse_ap) |
| **[Density peaks](density_peaks.md)**<br>[`density_peaks.py`](density_peaks.py) · 4 variants<br><span class="atom-table__blurb">Centres are points with high density and far from denser points.</span> | 3 | [`dpc`](density_peaks.md#dpc) [`adaptive`](density_peaks.md#adaptive) [`fuzzy`](density_peaks.md#fuzzy) [`density_cut`](density_peaks.md#density_cut) |
| **[Self-organising maps](som.md)**<br>[`som.py`](som.py) · 5 variants<br><span class="atom-table__blurb">Topology-preserving quantisation and neighbourhood updates.</span> | 3 | [`kohonen`](som.md#kohonen) [`batch_som`](som.md#batch_som) [`growing_som`](som.md#growing_som) [`gsom`](som.md#gsom) [`u_matrix`](som.md#u_matrix) |
| **[Subspace clustering](subspace_clustering.md)**<br>[`subspace_clustering.py`](subspace_clustering.py) · 3 variants<br><span class="atom-table__blurb">Clusters that only exist in some of the dimensions.</span> | 3 | [`clique`](subspace_clustering.md#clique) [`proclus`](subspace_clustering.md#proclus) [`orclus`](subspace_clustering.md#orclus) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
