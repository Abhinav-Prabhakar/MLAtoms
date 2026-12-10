# 08 · Manifolds & embeddings

> Trust the manifold: nonlinear embeddings for visualisation, structure and features.

Real data lies near a low-dimensional surface. These methods recover it — for plots (t-SNE, UMAP), for distances (Isomap, diffusion maps) or for features (autoencoders, random projections).

<!-- catalog:begin -->
**12 atoms · 47 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[t-SNE](tsne.md)**<br>[`tsne.py`](tsne.py) · 5 variants<br><span class="atom-table__blurb">Student-t affinities, perplexity and early exaggeration.</span> | 1 | [`exact`](tsne.md#exact) [`barnes_hut`](tsne.md#barnes_hut) [`fft`](tsne.md#fft) [`multiscale`](tsne.md#multiscale) [`parametric`](tsne.md#parametric) |
| **[UMAP](umap.md)**<br>[`umap.py`](umap.py) · 5 variants<br><span class="atom-table__blurb">Fuzzy simplicial sets, negative sampling and cross-entropy.</span> | 1 | [`umap`](umap.md#umap) [`supervised`](umap.md#supervised) [`parametric`](umap.md#parametric) [`densmap`](umap.md#densmap) [`fuzzy_simplicial`](umap.md#fuzzy_simplicial) |
| **[Isomap](isomap.md)**<br>[`isomap.py`](isomap.py) · 4 variants<br><span class="atom-table__blurb">Geodesic distances from a neighbour graph, then classical MDS.</span> | 1 | [`isomap`](isomap.md#isomap) [`landmark`](isomap.md#landmark) [`conformal`](isomap.md#conformal) [`sparse`](isomap.md#sparse) |
| **[Random projection](random_projection.md)**<br>[`random_projection.py`](random_projection.py) · 4 variants<br><span class="atom-table__blurb">Johnson-Lindenstrauss embeddings that fit nothing.</span> | 1 | [`gaussian`](random_projection.md#gaussian) [`sparse`](random_projection.md#sparse) [`achlioptas`](random_projection.md#achlioptas) [`very_sparse`](random_projection.md#very_sparse) |
| **[PaCMAP](pacmap.md)**<br>[`pacmap.py`](pacmap.py) · 4 variants<br><span class="atom-table__blurb">Three-term objective balancing local, mid-range and global structure.</span> | 2 | [`pacmap`](pacmap.md#pacmap) [`localmap`](pacmap.md#localmap) [`supervised`](pacmap.md#supervised) [`knn_graph`](pacmap.md#knn_graph) |
| **[Locally linear embedding](lle.md)**<br>[`lle.py`](lle.py) · 4 variants<br><span class="atom-table__blurb">Local linear reconstruction weights and their eigenvectors.</span> | 2 | [`standard`](lle.md#standard) [`modified`](lle.md#modified) [`hessian`](lle.md#hessian) [`supervised`](lle.md#supervised) |
| **[Laplacian eigenmaps](laplacian_eigenmaps.md)**<br>[`laplacian_eigenmaps.py`](laplacian_eigenmaps.py) · 3 variants<br><span class="atom-table__blurb">Graph Laplacian spectrum as a smooth embedding.</span> | 2 | [`standard`](laplacian_eigenmaps.md#standard) [`normalized`](laplacian_eigenmaps.md#normalized) [`diffusion_link`](laplacian_eigenmaps.md#diffusion_link) |
| **[Classical MDS](mds.md)**<br>[`mds.py`](mds.py) · 5 variants<br><span class="atom-table__blurb">Distance-preserving embeddings by stress minimisation.</span> | 2 | [`classical`](mds.md#classical) [`metric`](mds.md#metric) [`nonmetric`](mds.md#nonmetric) [`weighted`](mds.md#weighted) [`smacof`](mds.md#smacof) |
| **[Autoencoder embedding](autoencoder_dr.md)**<br>[`autoencoder_dr.py`](autoencoder_dr.py) · 4 variants<br><span class="atom-table__blurb">Bottleneck autoencoders as learned nonlinear projections.</span> | 2 | [`ae`](autoencoder_dr.md#ae) [`denoising_ae`](autoencoder_dr.md#denoising_ae) [`vae_embed`](autoencoder_dr.md#vae_embed) [`contractive`](autoencoder_dr.md#contractive) |
| **[TriMap](trimap.md)**<br>[`trimap.py`](trimap.py) · 3 variants<br><span class="atom-table__blurb">Triplet constraints that preserve global geometry.</span> | 3 | [`trimap`](trimap.md#trimap) [`supervised`](trimap.md#supervised) [`knn`](trimap.md#knn) |
| **[Diffusion maps](diffusion_maps.md)**<br>[`diffusion_maps.py`](diffusion_maps.py) · 3 variants<br><span class="atom-table__blurb">Markov-chain diffusion distances and spectral embeddings.</span> | 3 | [`diffusion_map`](diffusion_maps.md#diffusion_map) [`diffusion_potential`](diffusion_maps.md#diffusion_potential) [`multiscale`](diffusion_maps.md#multiscale) |
| **[PHATE](phate.md)**<br>[`phate.py`](phate.py) · 3 variants<br><span class="atom-table__blurb">Potential distances and information-geometric visualisation.</span> | 3 | [`phate`](phate.md#phate) [`potential`](phate.md#potential) [`kernel_phate`](phate.md#kernel_phate) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
