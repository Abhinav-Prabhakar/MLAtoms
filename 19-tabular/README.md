# 19 · Tabular frontier

> The current state of the art on the most common data type in industry.

Tabular learning had a quiet revolution: prior-fitted networks, recursive feature machines and parameter-efficient MLP ensembles now rival tuned gradient boosting. These are the papers worth knowing from the last three years.

<!-- catalog:begin -->
**9 atoms · 36 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Feature engineering](feature_engineering.md)**<br>[`feature_engineering.py`](feature_engineering.py) · 6 variants<br><span class="atom-table__blurb">Encodings and interactions that decide tabular performance.</span> | 1 | [`target_encoding`](feature_engineering.md#target_encoding) [`count_encoding`](feature_engineering.md#count_encoding) [`hashing`](feature_engineering.md#hashing) [`interactions`](feature_engineering.md#interactions) [`missing_indicator`](feature_engineering.md#missing_indicator) [`binning`](feature_engineering.md#binning) |
| **[Explainable boosting machine](ebm.md)**<br>[`ebm.py`](ebm.py) · 4 variants<br><span class="atom-table__blurb">GAMs plus pairwise interactions fitted by round-robin boosting.</span> | 2 | [`ebm`](ebm.md#ebm) [`pairwise_interactions`](ebm.md#pairwise_interactions) [`round_robin`](ebm.md#round_robin) [`monotone_constraints`](ebm.md#monotone_constraints) |
| **[FT-Transformer](ft_transformer.md)**<br>[`ft_transformer.py`](ft_transformer.py) · 4 variants<br><span class="atom-table__blurb">Feature tokeniser plus transformer for tabular rows.</span> | 2 | [`ft_transformer`](ft_transformer.md#ft_transformer) [`feature_tokenizer`](ft_transformer.md#feature_tokenizer) [`numerical_embedding`](ft_transformer.md#numerical_embedding) [`cls_token`](ft_transformer.md#cls_token) |
| **[TabPFN](tabpfn.md)**<br>[`tabpfn.py`](tabpfn.py) · 4 variants<br><span class="atom-table__blurb">Prior-fitted networks: in-context learning for small tables.</span> | 2 | [`tabpfn`](tabpfn.md#tabpfn) [`tabpfn_v2`](tabpfn.md#tabpfn_v2) [`in_context`](tabpfn.md#in_context) [`calibration`](tabpfn.md#calibration) |
| **[NODE](node.md)**<br>[`node.py`](node.py) · 3 variants<br><span class="atom-table__blurb">Neural oblivious decision ensembles.</span> | 3 | [`node`](node.md#node) [`oblivious_decision`](node.md#oblivious_decision) [`ensemble`](node.md#ensemble) |
| **[TabM](tabm.md)**<br>[`tabm.py`](tabm.py) · 4 variants<br><span class="atom-table__blurb">Parameter-efficient deep ensemble in a single MLP.</span> | 3 | [`tabm`](tabm.md#tabm) [`tabm_mini`](tabm.md#tabm_mini) [`tabm_packed`](tabm.md#tabm_packed) [`parameter_efficient`](tabm.md#parameter_efficient) |
| **[xRFM](xrfm.md)**<br>[`xrfm.py`](xrfm.py) · 4 variants<br><span class="atom-table__blurb">Recursive feature machines with kernel-ridge leaves.</span> | 3 | [`xrfm`](xrfm.md#xrfm) [`agop`](xrfm.md#agop) [`feature_learning`](xrfm.md#feature_learning) [`kernel_leaves`](xrfm.md#kernel_leaves) |
| **[TabNet](tabnet.md)**<br>[`tabnet.py`](tabnet.py) · 4 variants<br><span class="atom-table__blurb">Sequential attention with sparse feature masks.</span> | 3 | [`tabnet`](tabnet.md#tabnet) [`attentive_transformer`](tabnet.md#attentive_transformer) [`sparse_mask`](tabnet.md#sparse_mask) [`pretraining`](tabnet.md#pretraining) |
| **[SAINT](saint.md)**<br>[`saint.py`](saint.py) · 3 variants<br><span class="atom-table__blurb">Self-attention plus intersample attention for tabular data.</span> | 3 | [`saint`](saint.md#saint) [`intersample_attention`](saint.md#intersample_attention) [`contrastive_pretrain`](saint.md#contrastive_pretrain) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
