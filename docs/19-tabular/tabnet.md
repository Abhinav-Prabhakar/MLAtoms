# TabNet — sequential attention with sparse feature masks

Three sparsemax decision steps reach AUC 0.824, edging the linear
logistic baseline (0.810), on data with signal in $x_0,x_1,x_3,x_5$;
mask sparsity is 0.770, so each row's decision uses roughly one
feature per step. The single-step `attentive_transformer` ablation
falls to 0.633 — sequential reuse of features is the mechanism, not
decoration. `sparse_mask` (20$\times$ entropy penalty) is sparser
(0.833) at a small AUC cost (0.811), and `pretraining` matches
supervised-only training (0.814) after masked-reconstruction error
falls from 2.110 to 1.000.

## Intuition

TabNet processes a row in sequential decision steps. Each step
computes an attention mask over features — sparsemax-normalised, so
rows sum to one and most entries are exactly zero — feeds only the
masked features into a small feature transformer, and emits a scalar
decision contribution plus the attention state for the next step. A
decaying prior discourages re-selecting the same feature step after
step. The masks are the interpretability story: per row, per step,
which features were used.

## Variants

| Variant | Steps | Sparsity weight | Extra |
|:--|:--:|:--:|:--|
| `tabnet` | 3 | 1$\times$ | — |
| `attentive_transformer` | 1 | 1$\times$ | isolates one attentive step |
| `sparse_mask` | 3 | 20$\times$ | stronger mask-entropy penalty |
| `pretraining` | 3 | 1$\times$ | masked-reconstruction pretraining of step 0 |

## Derivation

### Masked decision step

Step $s$ maps attention state $a_s$ to logits, multiplies by the
feature prior $P_s$, and normalises:

$$
M_s=\mathrm{sparsemax}\!\left(P_s\odot(W_a^{(s)}a_s+b_a^{(s)})\right),
\qquad \tilde{x}=x\odot M_s,
\qquad (1)$$

then a one-hidden-layer transformer gives contribution and next
state:

$$
c_s=v_s^{\top}\mathrm{relu}(W_1^{(s)}\tilde{x}+b_1^{(s)}),\qquad
a_{s+1}=U^{(s)}\mathrm{relu}(W_1^{(s)}\tilde{x}+b_1^{(s)}).
\qquad (2)$$

### Prior decay and sparsity penalty

After each step the prior is damped where the mask was large,

$$
P_{s+1}=P_s\odot(\gamma-M_s),\qquad \gamma=\texttt{reuse}=1.3>1,
\qquad (3)$$

and training adds a mask-entropy penalty
$\lambda\sum_{s,j}[-M_{s,j}\log(M_{s,j}+\epsilon)]$ (all steps
averaged; $\lambda$ multiplied by 20 for `sparse_mask`). The logit
is the sum of contributions, $\hat{z}=\sum_s c_s+b$, trained with
binary cross-entropy. The prior $P_s$ is treated as a constant in
the backward pass (stop-gradient), so gradients flow through the
mask logits but not through (3)'s recursion.

### Pretraining

The `pretraining` variant first drops 30% of entries at random and
trains step 0's encoder plus a throwaway decoder to reconstruct the
dropped standardised features (dropped-entry MSE only); the decoder
is discarded and the encoder fine-tuned supervised.

## Code walkthrough

### Mask, prior decay, contribution

```python
            mask = _sparsemax(logits * prior)
            xm = xs * mask
```

```python
            prior = prior * (self.reuse - mask)
```

Equations (1) and (3) three lines apart in the forward loop: mask
first, decay after the step's contribution is computed.

### Mask-entropy gradient

```python
            if self.eff_sparsity > 0.0:
                d_mask = d_mask + self.eff_sparsity * (
                    -(np.log(mask + 1e-9) + 1.0)) / (xs.shape[0] * steps)
```

Derivative of the entropy term in (3)'s penalty, added to the mask
gradient before the sparsemax Jacobian is applied.

### Masked-reconstruction pretraining

```python
            keep = (rng.random(xs.shape) < 0.7).astype(float)
            dropped = 1.0 - keep
            xm = xs * keep
```

The 30% dropout behind pretraining; loss is counted on dropped
entries only.

## Complexity

With $S$ steps, $d$ features, hidden width $h$, $n$ rows: parameters
are $O(S(d^2+dh))$ (1,135 here), forward $O(nS(d^2+dh))$ dominated by
the $d\times d$ attention maps. Full-batch training of all four
variants takes about a second at demo scale. Pretraining adds
$O(\texttt{pretrain\_epochs}\cdot ndh)$.

## Failure modes

1. **One step is not enough.** `attentive_transformer` reaches only
   0.633 because a single sparsemax mask can spotlight too few
   features and nothing revisits the rest. Sequential steps with
   prior decay are load-bearing, not cosmetic.
2. **Stop-gradient prior is a real simplification.** Treating $P_s$
   as constant in backprop (equation (3) discussion) discards
   gradient signal through the reuse mechanism; the published model
   differentiates through its prior scale. Masks therefore adapt
   less precisely than the paper's.
3. **Toy-scale simplifications.** Numeric features only (no BN
   feature transformers, no deep step MLPs, no categorical
   embeddings), binary cross-entropy only, full-batch Adam, one
   hidden layer per step. Production TabNet is substantially
   deeper per step.
4. **Sparsity trades accuracy for legibility.** 20$\times$ entropy
   weight buys 0.833 sparsity from 0.770 and costs 0.013 AUC here;
   push further and masks collapse onto single features regardless
   of signal.
5. **Pretraining gains are not automatic.** Reconstruction fell
   from 2.110 to 1.000 yet supervised AUC (0.814) merely matches
   `tabnet` (0.824 within noise). Masked pretraining helps when
   labels are scarce relative to rows, not demonstrated here.

## Applications

TabNet suits interpretability-first tabular classification: the
per-row masks double as local explanations, and sequential feature
selection matches problems where a few features should dominate each
sub-decision. It is less attractive where raw accuracy on large
tables is the goal (boosted trees and ensembled MLPs usually win)
or where dense feature use is genuinely required.

## References

- Arik, S. and Pfister, T. (2021), *TabNet: attentive interpretable
  tabular learning*. AAAI. Sequential attentive transformers,
  sparsemax masks and the prior in (1)–(3).
- Martins, A. and Astudillo, R. (2016), *From softmax to sparsemax:
  a sparse model of attention and multi-label classification*.
  ICML. The mask normalisation in (1).
- Popov, S., Morozov, S. and Babenko, A. (2019), *Neural oblivious
  decision ensembles for deep learning on tabular data*. ICLR.
  The differentiable-tree alternative in the same chapter.
