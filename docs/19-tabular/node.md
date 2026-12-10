# NODE — neural oblivious decision ensembles

Twelve depth-4 sparsemax trees trained jointly reach test MSE 0.328,
against linear ridge 3.374 and mean predictor 4.223, on data with
$\sin$, product and quadratic signal. A single softmax-routed tree
alone manages only 2.390, and the sequential (boosting-style)
ensemble 1.388: ensembling is doing nearly all the work, which is
the honest NODE lesson at this scale. Sparsemax routing zeroes
78.3% of feature weights, so each level's choice is effectively one
feature — the oblivious invariant, asserted directly via
`tree_features_` shapes.

## Intuition

An oblivious tree uses one feature and one threshold per depth
level for every node at that level, so a depth-$D$ tree needs only
$D$ splits and $2^D$ leaf values. Classical trees choose splits
greedily; NODE instead makes the choice differentiable. Each level
mixes all features with sparsemax weights (mostly zero, ideally one
survivor), splits softly with a sigmoid at a learned threshold, and
weights every leaf by the product of routing probabilities along its
path. Gradient descent then chooses features, thresholds and leaf
contents jointly, across an ensemble of trees trained at once.

## Variants

| Variant | Trees | Routing | Schedule |
|:--|:--:|:--|:--|
| `node` | 12 | sparsemax | joint |
| `oblivious_decision` | 1 | softmax | joint (single tree) |
| `ensemble` | 12 | sparsemax | sequential, boosting-style |

## Derivation

### Soft feature choice per level

Level $l$ of tree $t$ forms a scalar split variable from a
sparsemax mixture of standardised features,

$$
u_{t,l}=\sum_j\alpha_{t,l,j}\,x_j,\qquad
\alpha_{t,l}=\mathrm{sparsemax}(A_{t,l}),
\qquad (1)$$

where sparsemax projects logits onto the simplex with exact zeros.
The `oblivious_decision` ablation replaces sparsemax with softmax,
keeping every weight positive.

### Soft routing to leaves

With threshold $\theta_{t,l}$ and temperature $\tau$, the
right-branch probability is $s_{t,l}=\sigma((u_{t,l}-\theta_{t,l})/\tau)$.
Leaf $\ell$ with path bits $b_{\ell,l}\in\{0,1\}$ receives weight

$$
p_{\ell}=\prod_{l=1}^{D}s_{t,l}^{\,b_{\ell,l}}\,(1-s_{t,l})^{1-b_{\ell,l}},
\qquad \hat{f}_t=\sum_{\ell}p_{\ell}v_{t,\ell},
\qquad (2)$$

a product over levels — the oblivious structure is exactly this
factorisation. The prediction sums tree outputs plus a bias:

$$
\hat{y}=b+\sum_t\hat{f}_t.
\qquad (3)$$

Gradients flow through leaf values, thresholds, the sigmoid, and
the routing mixture (sparsemax Jacobian zero outside its support)
by manual backpropagation.

## Code walkthrough

### Sparsemax routing and soft splits

```python
        alpha = self._route_probs(p["A"])                # (T, D, d)
        u = np.einsum("tdj,nj->ntd", alpha, xs)          # (n, T, D)
        s = _sigmoid((u - p["thr"][None, :, :]) / self.tau)
```

Equations (1)–(2): one mixed scalar per tree per level, soft-split
at the learned threshold.

### Leaf weights by path products

```python
        for level in range(self.depth):
            s_l = s[:, :, level][:, :, None]
            probs = np.concatenate([probs * (1.0 - s_l), probs * s_l], axis=-1)
```

Building $p_{\ell}$ level by level; after $D$ levels `probs` holds
all $2^D$ path weights for every row and tree.

### Sparsemax gradient on its support

```python
            support = alpha > 0.0
            counts = np.maximum(support.sum(axis=-1, keepdims=True), 1)
            mean_support = np.sum(grad_alpha * support, axis=-1,
                                  keepdims=True) / counts
            grads["A"] = support * (grad_alpha - mean_support)
```

The sparsemax Jacobian: gradient passes only on the support,
centred by its mean there — dead features receive no gradient, which
is why routing hardens during training.

## Complexity

With $T$ trees, depth $D$, $d$ features, $n$ rows: forward is
$O(nTDd)$ for mixing plus $O(nT2^D)$ for leaf weights; parameters are
$O(T(Dd+D+2^D))$ (481 here). Full-batch epochs dominate wall time
(about three seconds for all variants). The $2^D$ leaf term bounds
depth in practice; production NODE caps depth near 6 and adds
feature subsampling and regularisation, neither implemented here.

## Failure modes

1. **A single tree is weak.** MSE 2.390 for `oblivious_decision`:
   one oblivious tree cannot bend enough. NODE's results are
   ensemble results, and the ablation exists to show it.
2. **Sequential training underperforms here.** `ensemble` (1.388)
   uses fewer epochs per tree and never revises earlier trees;
   joint training (0.328) lets trees specialise against each other.
   Boosting-style order is not automatically better.
3. **Toy-scale simplifications.** Regression only, full-batch Adam,
   no feature subsampling, no leaf regularisation, no categorical
   handling, fixed depth 4 and temperature $\tau=0.5$. Sparsity of
   routing is emergent, not enforced by annealing.
4. **Soft splits blur hard structure.** At $\tau=0.5$ routing is
   genuinely soft; a true step function is approximated, not
   represented. Lowering $\tau$ sharpens splits but thins gradients.
5. **Dead routing weights never revive.** Sparsemax support excludes
   a feature from gradient (see walkthrough), so early
   miscommitment persists; the softmax ablation avoids this at the
   cost of never committing.

## Applications

NODE suits settings wanting tree-shaped inductive bias inside a
gradient-trained ensemble: GPU-friendly tabular regression where
axis-aligned partitions matter and end-to-end training with other
neural components is attractive. It is less compelling where tuned
gradient-boosted trees already fit — they remain hard to beat on
purely tabular data — and at scales where $2^D$ leaves per tree are
prohibitive.

## References

- Popov, S., Morozov, S. and Babenko, A. (2019), *Neural oblivious
  decision ensembles for deep learning on tabular data*. ICLR.
  Oblivious trees with sparsemax feature selection, equations
  (1)–(2).
- Martins, A. and Astudillo, R. (2016), *From softmax to sparsemax:
  a sparse model of attention and multi-label classification*.
  ICML. Sparsemax and its Jacobian.
- Arik, S. and Pfister, T. (2021), *TabNet: attentive interpretable
  tabular learning*. AAAI. The sequential-attention alternative in
  the same design space.
