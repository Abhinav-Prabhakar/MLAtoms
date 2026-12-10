# 10 · Sequences

> Order matters: Markov structure, alignments, recurrences and state-space models.

Everything that reads left to right lives here: the classical probabilistic machinery (Markov chains, HMMs, CRFs, CTC), the distance notion for time series (DTW) and the neural sequence blocks (RNN, TCN, attention, SSMs).

<!-- catalog:begin -->
**12 atoms · 78 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Markov chains](markov_chain.md)**<br>[`markov_chain.py`](markov_chain.py) · 5 variants<br><span class="atom-table__blurb">Transition estimation, stationary distributions and mixing.</span> | 1 | [`first_order`](markov_chain.md#first_order) [`higher_order`](markov_chain.md#higher_order) [`absorbing`](markov_chain.md#absorbing) [`stationary`](markov_chain.md#stationary) [`mcmc_chain`](markov_chain.md#mcmc_chain) |
| **[Hidden Markov models](hmm.md)**<br>[`hmm.py`](hmm.py) · 7 variants<br><span class="atom-table__blurb">Forward-backward, Viterbi and Baum-Welch in one file.</span> | 1 | [`discrete`](hmm.md#discrete) [`gaussian`](hmm.md#gaussian) [`gmm_hmm`](hmm.md#gmm_hmm) [`forward_backward`](hmm.md#forward_backward) [`viterbi`](hmm.md#viterbi) [`baum_welch`](hmm.md#baum_welch) [`scaling`](hmm.md#scaling) |
| **[Dynamic time warping](dtw.md)**<br>[`dtw.py`](dtw.py) · 7 variants<br><span class="atom-table__blurb">Aligning sequences that move at different speeds.</span> | 1 | [`standard`](dtw.md#standard) [`sakoe_chiba`](dtw.md#sakoe_chiba) [`itakura`](dtw.md#itakura) [`subsequence`](dtw.md#subsequence) [`soft_dtw`](dtw.md#soft_dtw) [`dtw_barycenter`](dtw.md#dtw_barycenter) [`fast_dtw`](dtw.md#fast_dtw) |
| **[Recurrent networks](rnn.md)**<br>[`rnn.py`](rnn.py) · 7 variants<br><span class="atom-table__blurb">Vanilla recurrence, backprop through time and clipping.</span> | 1 | [`vanilla`](rnn.md#vanilla) [`elman`](rnn.md#elman) [`jordan`](rnn.md#jordan) [`bptt`](rnn.md#bptt) [`truncated_bptt`](rnn.md#truncated_bptt) [`layer_norm_rnn`](rnn.md#layer_norm_rnn) [`bidirectional`](rnn.md#bidirectional) |
| **[LSTM & GRU](lstm_gru.md)**<br>[`lstm_gru.py`](lstm_gru.py) · 6 variants<br><span class="atom-table__blurb">Gated memory cells and why they fix vanishing gradients.</span> | 1 | [`lstm`](lstm_gru.md#lstm) [`gru`](lstm_gru.md#gru) [`peephole`](lstm_gru.md#peephole) [`lstm_projection`](lstm_gru.md#lstm_projection) [`cifg`](lstm_gru.md#cifg) [`bidirectional`](lstm_gru.md#bidirectional) |
| **[Attention](attention.md)**<br>[`attention.py`](attention.py) · 10 variants<br><span class="atom-table__blurb">The one operation that replaced recurrence.</span> | 1 | [`dot_product`](attention.md#dot_product) [`scaled`](attention.md#scaled) [`multi_head`](attention.md#multi_head) [`mqa`](attention.md#mqa) [`gqa`](attention.md#gqa) [`sliding_window`](attention.md#sliding_window) [`linear`](attention.md#linear) [`sparse`](attention.md#sparse) [`flash_tiled`](attention.md#flash_tiled) [`cross_attention`](attention.md#cross_attention) |
| **[Conditional random fields](crf.md)**<br>[`crf.py`](crf.py) · 6 variants<br><span class="atom-table__blurb">Linear-chain CRFs with forward-backward inference and training.</span> | 2 | [`linear_chain`](crf.md#linear_chain) [`forward_backward`](crf.md#forward_backward) [`viterbi`](crf.md#viterbi) [`crf_sgd`](crf.md#crf_sgd) [`crf_lbfgs`](crf.md#crf_lbfgs) [`higher_order`](crf.md#higher_order) |
| **[Connectionist temporal classification](ctc.md)**<br>[`ctc.py`](ctc.py) · 4 variants<br><span class="atom-table__blurb">Marginalising over alignments for unsegmented labels.</span> | 2 | [`ctc_loss`](ctc.md#ctc_loss) [`greedy_decode`](ctc.md#greedy_decode) [`beam_decode`](ctc.md#beam_decode) [`prefix_beam`](ctc.md#prefix_beam) |
| **[Temporal convnets](tcn.md)**<br>[`tcn.py`](tcn.py) · 4 variants<br><span class="atom-table__blurb">Dilated causal convolutions and receptive-field arithmetic.</span> | 2 | [`dilated`](tcn.md#dilated) [`causal`](tcn.md#causal) [`residual_tcn`](tcn.md#residual_tcn) [`noncausal`](tcn.md#noncausal) |
| **[Beam search](beam_search.md)**<br>[`beam_search.py`](beam_search.py) · 7 variants<br><span class="atom-table__blurb">Beam, greedy, top-k and nucleus decoding.</span> | 2 | [`greedy`](beam_search.md#greedy) [`beam`](beam_search.md#beam) [`top_k`](beam_search.md#top_k) [`top_p`](beam_search.md#top_p) [`temperature`](beam_search.md#temperature) [`repetition_penalty`](beam_search.md#repetition_penalty) [`contrastive`](beam_search.md#contrastive) |
| **[N-gram language models](ngram_lm.md)**<br>[`ngram_lm.py`](ngram_lm.py) · 8 variants<br><span class="atom-table__blurb">Counting, smoothing and the curse of dimensionality.</span> | 2 | [`unigram`](ngram_lm.md#unigram) [`bigram`](ngram_lm.md#bigram) [`trigram`](ngram_lm.md#trigram) [`laplace`](ngram_lm.md#laplace) [`add_k`](ngram_lm.md#add_k) [`kneser_ney`](ngram_lm.md#kneser_ney) [`stupid_backoff`](ngram_lm.md#stupid_backoff) [`interpolated`](ngram_lm.md#interpolated) |
| **[State-space models](ssm.md)**<br>[`ssm.py`](ssm.py) · 7 variants<br><span class="atom-table__blurb">Linear recurrences that parallelise like convolutions.</span> | 3 | [`s4`](ssm.md#s4) [`s4d`](ssm.md#s4d) [`hippo`](ssm.md#hippo) [`mamba_selective`](ssm.md#mamba_selective) [`s5`](ssm.md#s5) [`diagonal_ssm`](ssm.md#diagonal_ssm) [`parallel_scan`](ssm.md#parallel_scan) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
