# FT-Transformer — feature tokeniser plus transformer for rows

The honest headline is a negative result. On 700 training rows with a
linear-logistic baseline at AUC 0.810, the four ablations score:

| Variant | AUC | Parameters |
|:--|--:|--:|
| `feature_tokenizer` (no encoder) | 0.813 | 361 |
| `numerical_embedding` (PLR tokens) | 0.743 | 5,641 |
| `ft_transformer` (encoder, mean pool) | 0.738 | 5,137 |
| `cls_token` (encoder, CLS pool) | 0.728 | 5,161 |

The encoder variants drive training loss from 0.797 to 0.053 — they
memorise — while the tokeniser-only ablation, 14 times smaller,
matches the logistic baseline. At this scale attention buys nothing;
that is itself the finding, and it matches the broader tabular
literature's caution about transformers on small tables.

## Intuition

A tabular row has no sequence order, but it does have named parts.
The FT-Transformer turns each value into a vector token in a shared
$d_{\mathrm{model}}$-dimensional space — a per-feature affine map for
numeric values, an embedding row for categorical levels — and then
lets a transformer encoder mix those tokens. Interaction structure
that an MLP must build through layers of dense mixing is instead
built by attention scores between the specific features involved.
A learned CLS token, or mean pooling, then reads the mixed tokens
into a prediction.

## Variants

| Variant | Tokens | Encoder | Pooling | Insight isolated |
|:--|:--|:--|:--|:--|
| `ft_transformer` | linear numeric | yes | mean | full encoder, plain pooling |
| `feature_tokenizer` | linear numeric | no | mean | tokenisation alone |
| `numerical_embedding` | piecewise-linear numeric | yes | CLS | numeric basis choice |
| `cls_token` | linear numeric | yes | CLS | CLS readout vs mean |

The variants are component ablations of one architecture, sharing the
tokeniser, encoder and head code; `use_transformer`, `use_cls` and
`use_plr` flags select the path.

## Derivation

### Feature tokenisation

Numeric feature $j$ with standardised value $x_j$ becomes

$$
t_j=x_j\,w_j+b_j,\qquad w_j,b_j\in\mathbb{R}^{d_{\mathrm{model}}},
\qquad (1)$$

with a separate $(w_j,b_j)$ per column. Categorical levels index rows
of a per-column embedding table. Under `numerical_embedding` the
scalar $x_j$ is first expanded in a piecewise-linear basis
$\phi(x_j)=(x_j,\mathrm{relu}(x_j-k_1),\dots,\mathrm{relu}(x_j-k_5))$
and

$$
t_j=\sum_{r}\phi_r(x_j)\,W_{jr}+b_j,
\qquad (2)$$

a learned piecewise-linear function of $x_j$ per output dimension —
the PLR embedding idea at toy scale (fixed knots, no learned
frequencies).

### Encoder and readout

One pre-norm transformer layer applies multi-head self-attention over
the token axis,

$$
\mathrm{Attn}(T)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}}\right)V,
\qquad (3)$$

followed by a position-wise feed-forward network, both with residual
connections. The head reads either the CLS token $t_{\mathrm{CLS}}$
or the mean $\bar{t}=\frac{1}{L}\sum_j t_j$ into a logit
$z=w^{\top}\mathrm{pool}+b$, trained with binary cross-entropy;
gradients flow through attention, layer norms and the tokeniser by
manual backpropagation (verified against finite differences during
development).

## Code walkthrough

### Linear numeric tokens

```python
            num_tok = xs[:, :, None] * p["num.W"][None] + p["num.b"][None]
```

Equation (1) for all numeric columns at once; the per-feature weight
vectors are rows of `num.W`.

### Piecewise-linear basis

```python
    def _numeric_basis(self, xs: np.ndarray) -> np.ndarray:
        relus = np.maximum(xs[:, :, None] - PLR_KNOTS[None, None, :], 0.0)
        return np.concatenate([xs[:, :, None], relus], axis=2)
```

The basis behind (2): the value itself plus five hinge functions at
fixed knots $[-1,-0.5,0,0.5,1]$ in standardised units.

### CLS token prepend

```python
        if self.use_cls:
            cls_tok = np.broadcast_to(p["cls"][None], (xs.shape[0], 1, self.d_model))
            tokens = np.concatenate([cls_tok, tokens], axis=1)
```

The CLS token is a single learned vector broadcast to every row; it
only becomes informative through attention mixing in the encoder.

### Attention scores

```python
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        weights = _softmax(scores)
```

Equation (3) per head; `scale` is $1/\sqrt{d_h}$.

## Complexity

With $n$ rows, $L$ tokens, width $d$, $H$ heads: tokenisation is
$O(nLd)$, attention $O(nL^2d)$, feed-forward $O(nLd^2)$. At toy scale
($n=700$, $L\le7$, $d=24$) the whole demo fits four variants in about
seven seconds, dominated by full-batch epochs rather than the
$L^2$ term. The quadratic-in-$L$ cost is why the architecture suits
tables with tens of features, not hundreds.

## Failure modes

1. **The encoder overfits small tables.** All three encoder variants
   score 0.728–0.743 against the tokeniser-only 0.813, with training
   loss collapsing to 0.053. This is the toy-scale reality behind the
   literature pattern: FT-Transformers need regularisation (weight
   decay, dropout, early stopping) and more rows than this demo has.
   None of that tuning is attempted here.
2. **No affine layer-norm parameters.** Normalisation here has no
   learned gain or bias, a simplification that removes $2d$ parameters
   per norm and some expressiveness; production implementations
   include them.
3. **Unseen categorical levels are refused.** `predict` raises on a
   level index beyond the training table rather than silently
   embedding it as zero; production systems reserve an unknown-level
   row. The refusal is deliberate so the boundary is visible.
4. **Full-batch training only.** There is no minibatching, masking
   for missing values, or multi-class head; missing numeric values
   must be imputed before fitting.
5. **One encoder layer, two heads.** Depth and width are far below
   the published configurations, chosen so manual backpropagation and
   the demo both stay tractable. Results should be read as mechanism
   checks, not as the method's ceiling.

## Applications

FT-Transformers earn their keep on medium-sized tables (thousands to
hundreds of thousands of rows, tens of features) where feature
interactions are rich and gradient-boosted trees have been tuned —
the regime of the original paper's benchmarks. On few-hundred-row
tables the tokeniser-only ablation and even plain logistic regression
are safer defaults, as this demo shows directly.

## References

- Gorishniy, Y., Rubachev, I., Kuleshov, V. and Babenko, A. (2021),
  *Revisiting deep learning models for tabular data*. NeurIPS.
  Introduces the FT-Transformer and the tokenisation in (1).
- Gorishniy, Y., Kotelnikov, A. and Babenko, A. (2022), *On embeddings
  for numerical features in tabular deep learning*. NeurIPS. The
  piecewise-linear and periodic numeric embeddings behind (2).
- Vaswani, A. et al. (2017), *Attention is all you need*. NeurIPS.
  The encoder block in (3).
