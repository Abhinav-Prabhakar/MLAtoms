# 16 · Representation

> Turning raw tokens into vectors: counting, predicting and contrasting.

Before a model can learn, its input must be a vector — and how you build that vector often matters more than the model. Sparse counting, distributional embeddings, tokenizers, contrastive objectives and ANN indexes all live here.

<!-- catalog:begin -->
**12 atoms · 60 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[TF-IDF & BM25](tfidf.md)**<br>[`tfidf.py`](tfidf.py) · 7 variants<br><span class="atom-table__blurb">Term weighting and the ranking function that still powers search.</span> | 1 | [`tf`](tfidf.md#tf) [`idf`](tfidf.md#idf) [`tfidf`](tfidf.md#tfidf) [`sublinear_tf`](tfidf.md#sublinear_tf) [`bm25`](tfidf.md#bm25) [`bm25_plus`](tfidf.md#bm25_plus) [`ltc`](tfidf.md#ltc) |
| **[word2vec](word2vec.md)**<br>[`word2vec.py`](word2vec.py) · 6 variants<br><span class="atom-table__blurb">Skip-gram/CBOW with negative sampling and subsampling.</span> | 1 | [`skipgram`](word2vec.md#skipgram) [`cbow`](word2vec.md#cbow) [`negative_sampling`](word2vec.md#negative_sampling) [`hierarchical_softmax`](word2vec.md#hierarchical_softmax) [`subsampling`](word2vec.md#subsampling) [`sg_negative`](word2vec.md#sg_negative) |
| **[Byte-pair encoding](bpe.md)**<br>[`bpe.py`](bpe.py) · 6 variants<br><span class="atom-table__blurb">How text becomes tokens, from merges to unigram models.</span> | 1 | [`bpe`](bpe.md#bpe) [`wordpiece`](bpe.md#wordpiece) [`unigram`](bpe.md#unigram) [`sentencepiece`](bpe.md#sentencepiece) [`byte_level`](bpe.md#byte_level) [`merges`](bpe.md#merges) |
| **[Contrastive learning](contrastive.md)**<br>[`contrastive.py`](contrastive.py) · 8 variants<br><span class="atom-table__blurb">InfoNCE, SimCLR, MoCo and BYOL objectives.</span> | 1 | [`infonce`](contrastive.md#infonce) [`nt_xent`](contrastive.md#nt_xent) [`simclr`](contrastive.md#simclr) [`moco`](contrastive.md#moco) [`byol`](contrastive.md#byol) [`simsiam`](contrastive.md#simsiam) [`triplet`](contrastive.md#triplet) [`supcon`](contrastive.md#supcon) |
| **[GloVe](glove.md)**<br>[`glove.py`](glove.py) · 3 variants<br><span class="atom-table__blurb">Global co-occurrence factorisation with weighted least squares.</span> | 2 | [`glove`](glove.md#glove) [`glove_tfidf`](glove.md#glove_tfidf) [`cooccurrence`](glove.md#cooccurrence) |
| **[fastText](fasttext.md)**<br>[`fasttext.py`](fasttext.py) · 3 variants<br><span class="atom-table__blurb">Subword n-grams for morphology and out-of-vocabulary words.</span> | 2 | [`skipgram_subword`](fasttext.md#skipgram_subword) [`cbow_subword`](fasttext.md#cbow_subword) [`supervised_fasttext`](fasttext.md#supervised_fasttext) |
| **[Masked modelling](masked_modeling.md)**<br>[`masked_modeling.py`](masked_modeling.py) · 5 variants<br><span class="atom-table__blurb">BERT-style MLM and MAE-style reconstruction.</span> | 2 | [`bert_mlm`](masked_modeling.md#bert_mlm) [`roberta`](masked_modeling.md#roberta) [`electra`](masked_modeling.md#electra) [`mae`](masked_modeling.md#mae) [`denoising_ae`](masked_modeling.md#denoising_ae) |
| **[Sentence embeddings](sentence_embeddings.md)**<br>[`sentence_embeddings.py`](sentence_embeddings.py) · 6 variants<br><span class="atom-table__blurb">Pooling strategies, SBERT training and whitening.</span> | 2 | [`mean_pool`](sentence_embeddings.md#mean_pool) [`cls_pool`](sentence_embeddings.md#cls_pool) [`max_pool`](sentence_embeddings.md#max_pool) [`sbert`](sentence_embeddings.md#sbert) [`whitening`](sentence_embeddings.md#whitening) [`weighted_mean`](sentence_embeddings.md#weighted_mean) |
| **[MinHash & LSH](minhash.md)**<br>[`minhash.py`](minhash.py) · 4 variants<br><span class="atom-table__blurb">Jaccard estimation and banded locality-sensitive hashing.</span> | 3 | [`minhash`](minhash.md#minhash) [`lsh_banding`](minhash.md#lsh_banding) [`one_permutation`](minhash.md#one_permutation) [`b_bit`](minhash.md#b_bit) |
| **[SimHash](simhash.md)**<br>[`simhash.py`](simhash.py) · 3 variants<br><span class="atom-table__blurb">Random-hyperplane hashing and Hamming retrieval.</span> | 3 | [`simhash`](simhash.md#simhash) [`random_hyperplane`](simhash.md#random_hyperplane) [`hamming`](simhash.md#hamming) |
| **[Product quantisation](product_quantization.md)**<br>[`product_quantization.py`](product_quantization.py) · 5 variants<br><span class="atom-table__blurb">Codebooks and asymmetric distance computation for ANN search.</span> | 3 | [`pq`](product_quantization.md#pq) [`opq`](product_quantization.md#opq) [`ivf_pq`](product_quantization.md#ivf_pq) [`adc`](product_quantization.md#adc) [`symmetric`](product_quantization.md#symmetric) |
| **[Contrastive predictive coding](cpc.md)**<br>[`cpc.py`](cpc.py) · 4 variants<br><span class="atom-table__blurb">Predict future latents; maximise a mutual-information bound.</span> | 3 | [`cpc`](cpc.md#cpc) [`vqvae_cpc`](cpc.md#vqvae_cpc) [`infonce_cpc`](cpc.md#infonce_cpc) [`autoregressive_cpc`](cpc.md#autoregressive_cpc) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
