# 15 · Graphs

> Relational structure: centrality, communities and message passing.

When the unit of data is a relationship, the model has to respect it. This folder covers the classical graph algorithms that still run at scale and the GNN layers that generalise them.

<!-- catalog:begin -->
**12 atoms · 56 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Graph basics](graph_basics.md)**<br>[`graph_basics.py`](graph_basics.py) · 6 variants<br><span class="atom-table__blurb">Adjacency, Laplacian, degrees, components and spectral gap.</span> | 1 | [`adjacency`](graph_basics.md#adjacency) [`laplacian`](graph_basics.md#laplacian) [`normalized_laplacian`](graph_basics.md#normalized_laplacian) [`components`](graph_basics.md#components) [`spectral_gap`](graph_basics.md#spectral_gap) [`degrees`](graph_basics.md#degrees) |
| **[PageRank](pagerank.md)**<br>[`pagerank.py`](pagerank.py) · 5 variants<br><span class="atom-table__blurb">Power iteration, damping and personalised PageRank.</span> | 1 | [`power_iteration`](pagerank.md#power_iteration) [`damping`](pagerank.md#damping) [`personalized`](pagerank.md#personalized) [`weighted`](pagerank.md#weighted) [`topic_sensitive`](pagerank.md#topic_sensitive) |
| **[Graph convolutional network](gcn.md)**<br>[`gcn.py`](gcn.py) · 5 variants<br><span class="atom-table__blurb">Spectral motivation and normalised-adjacency propagation.</span> | 1 | [`gcn`](gcn.md#gcn) [`spectral_gcn`](gcn.md#spectral_gcn) [`normalized_adjacency`](gcn.md#normalized_adjacency) [`self_loop`](gcn.md#self_loop) [`node_classification`](gcn.md#node_classification) |
| **[Label propagation](label_propagation.md)**<br>[`label_propagation.py`](label_propagation.py) · 4 variants<br><span class="atom-table__blurb">Harmonic functions and clamping for semi-supervised labels.</span> | 2 | [`harmonic`](label_propagation.md#harmonic) [`clamping`](label_propagation.md#clamping) [`label_spreading`](label_propagation.md#label_spreading) [`iterative`](label_propagation.md#iterative) |
| **[Community detection](community.md)**<br>[`community.py`](community.py) · 6 variants<br><span class="atom-table__blurb">Partitions that maximise internal density.</span> | 2 | [`louvain`](community.md#louvain) [`leiden`](community.md#leiden) [`girvan_newman`](community.md#girvan_newman) [`label_propagation`](community.md#label_propagation) [`infomap`](community.md#infomap) [`modularity`](community.md#modularity) |
| **[node2vec](node2vec.md)**<br>[`node2vec.py`](node2vec.py) · 4 variants<br><span class="atom-table__blurb">Biased random walks plus skip-gram embeddings.</span> | 2 | [`node2vec`](node2vec.md#node2vec) [`deepwalk`](node2vec.md#deepwalk) [`biased_walk`](node2vec.md#biased_walk) [`negative_sampling`](node2vec.md#negative_sampling) |
| **[GraphSAGE](graphsage.md)**<br>[`graphsage.py`](graphsage.py) · 6 variants<br><span class="atom-table__blurb">Neighbour sampling with inductive aggregation.</span> | 2 | [`mean`](graphsage.md#mean) [`lstm`](graphsage.md#lstm) [`pool`](graphsage.md#pool) [`gcn_agg`](graphsage.md#gcn_agg) [`inductive`](graphsage.md#inductive) [`mini_batch`](graphsage.md#mini_batch) |
| **[Graph attention network](gat.md)**<br>[`gat.py`](gat.py) · 5 variants<br><span class="atom-table__blurb">Attention over neighbours with multi-head aggregation.</span> | 2 | [`gat`](gat.md#gat) [`gatv2`](gat.md#gatv2) [`multi_head`](gat.md#multi_head) [`edge_features`](gat.md#edge_features) [`sparse`](gat.md#sparse) |
| **[Message passing (MPNN)](mpnn.md)**<br>[`mpnn.py`](mpnn.py) · 4 variants<br><span class="atom-table__blurb">The general message-passing framework with edge features.</span> | 2 | [`mpnn`](mpnn.md#mpnn) [`edge_conv`](mpnn.md#edge_conv) [`interaction_network`](mpnn.md#interaction_network) [`message_passing`](mpnn.md#message_passing) |
| **[DeepWalk](deepwalk.md)**<br>[`deepwalk.py`](deepwalk.py) · 3 variants<br><span class="atom-table__blurb">Truncated walks and the matrix-factorisation view.</span> | 3 | [`deepwalk`](deepwalk.md#deepwalk) [`truncated_walk`](deepwalk.md#truncated_walk) [`matrix_factorization`](deepwalk.md#matrix_factorization) |
| **[Graph isomorphism network](gin.md)**<br>[`gin.py`](gin.py) · 4 variants<br><span class="atom-table__blurb">Sum aggregation and Weisfeiler-Lehman expressivity.</span> | 3 | [`gin`](gin.md#gin) [`sum_agg`](gin.md#sum_agg) [`mean_agg`](gin.md#mean_agg) [`wl_test`](gin.md#wl_test) |
| **[Graph kernels](graph_kernels.md)**<br>[`graph_kernels.py`](graph_kernels.py) · 4 variants<br><span class="atom-table__blurb">Kernels for whole graphs, without a GNN.</span> | 3 | [`wl_subtree`](graph_kernels.md#wl_subtree) [`random_walk`](graph_kernels.md#random_walk) [`shortest_path`](graph_kernels.md#shortest_path) [`graphlet`](graph_kernels.md#graphlet) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
