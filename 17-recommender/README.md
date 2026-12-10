# 17 · Recommenders & ranking

> Ranking what comes next: collaborative filtering, sequence models and learned rankers.

Recommendation is retrieval plus ranking, and both halves have their own algorithms. This folder goes from item co-occurrence to factorisation machines to sequential transformers, plus the learning-to-rank losses that score the final list.

<!-- catalog:begin -->
**14 atoms · 53 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Popularity baseline](popularity.md)**<br>[`popularity.py`](popularity.py) · 4 variants<br><span class="atom-table__blurb">Non-personalised baselines with temporal decay.</span> | 1 | [`global`](popularity.md#global) [`time_decay`](popularity.md#time_decay) [`bayesian_smoothing`](popularity.md#bayesian_smoothing) [`recent`](popularity.md#recent) |
| **[Item-item CF](item_cf.md)**<br>[`item_cf.py`](item_cf.py) · 5 variants<br><span class="atom-table__blurb">Co-occurrence similarity, normalisation and shrinkage.</span> | 1 | [`cosine`](item_cf.md#cosine) [`adjusted_cosine`](item_cf.md#adjusted_cosine) [`jaccard`](item_cf.md#jaccard) [`cooccurrence`](item_cf.md#cooccurrence) [`shrinkage`](item_cf.md#shrinkage) |
| **[Matrix factorisation](matrix_factorization.md)**<br>[`matrix_factorization.py`](matrix_factorization.py) · 5 variants<br><span class="atom-table__blurb">Biased MF trained by SGD or ALS.</span> | 1 | [`biased_mf`](matrix_factorization.md#biased_mf) [`sgd`](matrix_factorization.md#sgd) [`als`](matrix_factorization.md#als) [`svd`](matrix_factorization.md#svd) [`regularized`](matrix_factorization.md#regularized) |
| **[Implicit ALS](als.md)**<br>[`als.py`](als.py) · 3 variants<br><span class="atom-table__blurb">Confidence-weighted factorisation for implicit feedback.</span> | 2 | [`implicit_als`](als.md#implicit_als) [`weighted_als`](als.md#weighted_als) [`bm25_weight`](als.md#bm25_weight) |
| **[BPR](bpr.md)**<br>[`bpr.py`](bpr.py) · 3 variants<br><span class="atom-table__blurb">Bayesian personalised ranking from pairwise preferences.</span> | 2 | [`bpr`](bpr.md#bpr) [`negative_sampling`](bpr.md#negative_sampling) [`wbpr`](bpr.md#wbpr) |
| **[Factorization machines](fm.md)**<br>[`fm.py`](fm.py) · 4 variants<br><span class="atom-table__blurb">Second-order interactions over sparse features.</span> | 2 | [`fm`](fm.md#fm) [`fm_sgd`](fm.md#fm_sgd) [`fm_als`](fm.md#fm_als) [`second_order`](fm.md#second_order) |
| **[Two-tower retrieval](two_tower.md)**<br>[`two_tower.py`](two_tower.py) · 4 variants<br><span class="atom-table__blurb">Dual encoders, in-batch negatives and ANN serving.</span> | 2 | [`dual_encoder`](two_tower.md#dual_encoder) [`in_batch_negatives`](two_tower.md#in_batch_negatives) [`hard_negatives`](two_tower.md#hard_negatives) [`ann_serve`](two_tower.md#ann_serve) |
| **[Sequential recommenders](sequential.md)**<br>[`sequential.py`](sequential.py) · 4 variants<br><span class="atom-table__blurb">SASRec and GRU4Rec for session-based prediction.</span> | 2 | [`sasrec`](sequential.md#sasrec) [`gru4rec`](sequential.md#gru4rec) [`bert4rec`](sequential.md#bert4rec) [`caser`](sequential.md#caser) |
| **[Learning to rank](ranking_losses.md)**<br>[`ranking_losses.py`](ranking_losses.py) · 6 variants<br><span class="atom-table__blurb">RankNet, LambdaRank, ListNet and LambdaMART.</span> | 2 | [`ranknet`](ranking_losses.md#ranknet) [`lambdarank`](ranking_losses.md#lambdarank) [`listnet`](ranking_losses.md#listnet) [`listmle`](ranking_losses.md#listmle) [`lambdamart`](ranking_losses.md#lambdamart) [`approx_ndcg`](ranking_losses.md#approx_ndcg) |
| **[SVD++](svd_plusplus.md)**<br>[`svd_plusplus.py`](svd_plusplus.py) · 3 variants<br><span class="atom-table__blurb">Biased factorisation with implicit-feedback factors.</span> | 3 | [`svdpp`](svd_plusplus.md#svdpp) [`asymmetric`](svd_plusplus.md#asymmetric) [`implicit_factors`](svd_plusplus.md#implicit_factors) |
| **[Field-aware FM](ffm.md)**<br>[`ffm.py`](ffm.py) · 2 variants<br><span class="atom-table__blurb">Per-field interaction vectors.</span> | 3 | [`ffm`](ffm.md#ffm) [`ffm_sgd`](ffm.md#ffm_sgd) |
| **[DeepFM](deepfm.md)**<br>[`deepfm.py`](deepfm.py) · 4 variants<br><span class="atom-table__blurb">Wide linear part plus FM plus MLP.</span> | 3 | [`wide_deep`](deepfm.md#wide_deep) [`deepfm`](deepfm.md#deepfm) [`dcn`](deepfm.md#dcn) [`autoint`](deepfm.md#autoint) |
| **[Neural collaborative filtering](ncf.md)**<br>[`ncf.py`](ncf.py) · 3 variants<br><span class="atom-table__blurb">GMF and MLP towers replacing the dot product.</span> | 3 | [`gmf`](ncf.md#gmf) [`mlp`](ncf.md#mlp) [`neumf`](ncf.md#neumf) |
| **[Cold start](cold_start.md)**<br>[`cold_start.py`](cold_start.py) · 3 variants<br><span class="atom-table__blurb">Content features, hybrid blending and exploration.</span> | 3 | [`content_based`](cold_start.md#content_based) [`hybrid`](cold_start.md#hybrid) [`exploration`](cold_start.md#exploration) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
