# 12 · Neural blocks

> Architectural atoms: the layers modern networks are assembled from.

A transformer is six of these files stacked. Each block is written forward and backward, so you can see exactly where the parameters, the FLOPs and the inductive bias sit.

<!-- catalog:begin -->
**14 atoms · 95 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[MLP](mlp.md)**<br>[`mlp.py`](mlp.py) · 6 variants<br><span class="atom-table__blurb">Dense layers, activations and the universal approximation argument.</span> | 1 | [`linear`](mlp.md#linear) [`mlp`](mlp.md#mlp) [`residual_mlp`](mlp.md#residual_mlp) [`gated_mlp`](mlp.md#gated_mlp) [`swiglu_mlp`](mlp.md#swiglu_mlp) [`deep_mlp`](mlp.md#deep_mlp) |
| **[Convolution](conv.md)**<br>[`conv.py`](conv.py) · 10 variants<br><span class="atom-table__blurb">Sliding dot products in every shape they come in.</span> | 1 | [`conv1d`](conv.md#conv1d) [`conv2d`](conv.md#conv2d) [`conv3d`](conv.md#conv3d) [`dilated`](conv.md#dilated) [`transposed`](conv.md#transposed) [`depthwise`](conv.md#depthwise) [`separable`](conv.md#separable) [`group`](conv.md#group) [`causal`](conv.md#causal) [`circular_pad`](conv.md#circular_pad) |
| **[Pooling](pooling.md)**<br>[`pooling.py`](pooling.py) · 9 variants<br><span class="atom-table__blurb">Max, average, global, adaptive, attention and GeM pooling.</span> | 1 | [`max`](pooling.md#max) [`avg`](pooling.md#avg) [`global_max`](pooling.md#global_max) [`global_avg`](pooling.md#global_avg) [`adaptive`](pooling.md#adaptive) [`attention_pool`](pooling.md#attention_pool) [`gem`](pooling.md#gem) [`lp_pool`](pooling.md#lp_pool) [`stochastic`](pooling.md#stochastic) |
| **[Residual blocks](residual.md)**<br>[`residual.py`](residual.py) · 7 variants<br><span class="atom-table__blurb">Why depth works: identity paths and their descendants.</span> | 1 | [`basic`](residual.md#basic) [`bottleneck`](residual.md#bottleneck) [`preactivation`](residual.md#preactivation) [`densenet`](residual.md#densenet) [`highway`](residual.md#highway) [`scaled_residual`](residual.md#scaled_residual) [`stochastic_depth`](residual.md#stochastic_depth) |
| **[Transformer block](transformer.md)**<br>[`transformer.py`](transformer.py) · 8 variants<br><span class="atom-table__blurb">Encoder/decoder blocks with pre-LN and gated feed-forward.</span> | 1 | [`post_ln`](transformer.md#post_ln) [`pre_ln`](transformer.md#pre_ln) [`encoder`](transformer.md#encoder) [`decoder`](transformer.md#decoder) [`cross_attention`](transformer.md#cross_attention) [`swiglu_ffn`](transformer.md#swiglu_ffn) [`rmsnorm_block`](transformer.md#rmsnorm_block) [`parallel_attention`](transformer.md#parallel_attention) |
| **[Positional encoding](positional.md)**<br>[`positional.py`](positional.py) · 8 variants<br><span class="atom-table__blurb">How a set of tokens learns about order.</span> | 2 | [`sinusoidal`](positional.md#sinusoidal) [`learned`](positional.md#learned) [`rope`](positional.md#rope) [`rope_ntk`](positional.md#rope_ntk) [`alibi`](positional.md#alibi) [`relative_bias`](positional.md#relative_bias) [`t5_bias`](positional.md#t5_bias) [`no_position`](positional.md#no_position) |
| **[Mixture of experts](moe.md)**<br>[`moe.py`](moe.py) · 8 variants<br><span class="atom-table__blurb">Sparse capacity without sparse gradients.</span> | 2 | [`top1`](moe.md#top1) [`topk`](moe.md#topk) [`expert_choice`](moe.md#expert_choice) [`switch`](moe.md#switch) [`soft_moe`](moe.md#soft_moe) [`capacity_factor`](moe.md#capacity_factor) [`load_balance_loss`](moe.md#load_balance_loss) [`shared_expert`](moe.md#shared_expert) |
| **[Dropout family](dropout.md)**<br>[`dropout.py`](dropout.py) · 8 variants<br><span class="atom-table__blurb">Noise as regularisation, and the variants that fixed its bugs.</span> | 2 | [`standard`](dropout.md#standard) [`spatial`](dropout.md#spatial) [`gaussian`](dropout.md#gaussian) [`variational`](dropout.md#variational) [`dropout1d`](dropout.md#dropout1d) [`droppath`](dropout.md#droppath) [`stochastic_depth`](dropout.md#stochastic_depth) [`alpha_dropout`](dropout.md#alpha_dropout) |
| **[Embedding layers](embedding_layers.md)**<br>[`embedding_layers.py`](embedding_layers.py) · 7 variants<br><span class="atom-table__blurb">Token, position and type tables, plus weight tying.</span> | 2 | [`token`](embedding_layers.md#token) [`position`](embedding_layers.md#position) [`type`](embedding_layers.md#type) [`factorized`](embedding_layers.md#factorized) [`weight_tying`](embedding_layers.md#weight_tying) [`tied_embeddings`](embedding_layers.md#tied_embeddings) [`adapter_embedding`](embedding_layers.md#adapter_embedding) |
| **[Graph neural blocks](gnn_blocks.md)**<br>[`gnn_blocks.py`](gnn_blocks.py) · 8 variants<br><span class="atom-table__blurb">The four GNN layers worth memorising.</span> | 2 | [`gcn`](gnn_blocks.md#gcn) [`gat`](gnn_blocks.md#gat) [`gin`](gnn_blocks.md#gin) [`sage`](gnn_blocks.md#sage) [`mpnn`](gnn_blocks.md#mpnn) [`edge_conv`](gnn_blocks.md#edge_conv) [`transformer_conv`](gnn_blocks.md#transformer_conv) [`pna`](gnn_blocks.md#pna) |
| **[MLP-Mixer](mixer.md)**<br>[`mixer.py`](mixer.py) · 4 variants<br><span class="atom-table__blurb">Token-mixing and channel-mixing without attention or convolution.</span> | 3 | [`mlp_mixer`](mixer.md#mlp_mixer) [`gmlp`](mixer.md#gmlp) [`convmixer`](mixer.md#convmixer) [`resmlp`](mixer.md#resmlp) |
| **[Perceiver](perceiver.md)**<br>[`perceiver.py`](perceiver.py) · 4 variants<br><span class="atom-table__blurb">Cross-attention bottlenecks and set transformers.</span> | 3 | [`perceiver`](perceiver.md#perceiver) [`set_transformer`](perceiver.md#set_transformer) [`latent_array`](perceiver.md#latent_array) [`cross_attention_bottleneck`](perceiver.md#cross_attention_bottleneck) |
| **[ConvNeXt](convnext.md)**<br>[`convnext.py`](convnext.py) · 4 variants<br><span class="atom-table__blurb">Modern pure-conv block: large depthwise kernels, LN, GELU.</span> | 3 | [`convnext`](convnext.md#convnext) [`convnext_v2`](convnext.md#convnext_v2) [`grn`](convnext.md#grn) [`patchify_stem`](convnext.md#patchify_stem) |
| **[Hypernetworks](hypernetwork.md)**<br>[`hypernetwork.py`](hypernetwork.py) · 4 variants<br><span class="atom-table__blurb">Generating weights, including LoRA as a hypernetwork.</span> | 3 | [`hypernet`](hypernetwork.md#hypernet) [`lora_hypernet`](hypernetwork.md#lora_hypernet) [`conditioned_weights`](hypernetwork.md#conditioned_weights) [`weight_generation`](hypernetwork.md#weight_generation) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
