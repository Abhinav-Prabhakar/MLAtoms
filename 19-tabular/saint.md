# SAINT — intra-sample and intersample attention for tabular rows

All three variants clear chance comfortably (AUC 0.777–0.807 against
0.500, 700 training rows), and the honest ablation result is that
dropping intra-sample attention costs nothing here:
`intersample_attention` alone scores 0.804 with 2,401 parameters
against the full model's 0.777 at 4,561. Contrastive pretraining
lowers NT-Xent loss from 3.195 to 2.880 and nudges supervised AUC
to 0.807. The signature behaviour is checkable directly: row 0's
probability is 0.4952 alone but 0.0591 inside the full test batch —
intersample attention makes a row's prediction a function of its
companions, for better and worse.

## Intuition

SAINT gives a tabular row two attention axes. Intra-sample
(self-)attention mixes feature tokens within a row, as in the
FT-Transformer. Intersample attention transposes the batch and
mixes tokens across rows for each feature position, so a row can
attend to similar rows in the batch — a learned, differentiable form
of neighbourhood smoothing. Optionally, contrastive pretraining
first teaches the encoder that two augmented views of a row belong
together before any label is seen.

## Variants

| Variant | Intra-sample | Intersample | Pretraining |
|:--|:--:|:--:|:--|
| `saint` | yes | yes | — |
| `intersample_attention` | no | yes | — |
| `contrastive_pretrain` | yes | yes | NT-Xent, 40 epochs |

## Derivation

### Tokens and the two blocks

Numeric columns become linear tokens $x_jw_j+b_j$ and categoricals
embedding rows (as in the FT-Transformer atom). One pre-norm block
attends over tokens within each row; the tensor is then transposed
and a second block attends over the batch axis per token position:

$$
\mathrm{Attn}(H)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}}\right)V,
\qquad H\in\mathbb{R}^{n\times L\times d}\ \mathrm{or}\ 
H^{\top}\in\mathbb{R}^{L\times n\times d}.
\qquad (1)$$

Mean pooling over tokens feeds a binary head. Gradients flow
through both blocks by manual backpropagation (verified against
finite differences during development).

### Contrastive pretraining

Two augmented views per row (Gaussian noise $\sigma=0.1$, 15%
feature zeroing, 15% categorical resampling) are encoded; with
unit-normalised mean-pooled representations $z$, NT-Xent with
temperature $\tau=0.5$ pulls view pairs together:

$$
\mathcal{L}=-\frac{1}{2B}\sum_i\log
\frac{\exp(z_i^{\top}z_{p(i)}/\tau)}
{\sum_{j\ne i}\exp(z_i^{\top}z_j/\tau)},
\qquad (2)$$

$p(i)$ denoting the partner view. Supervised fine-tuning follows
with cross-entropy on minibatches of 64 (full-batch intersample
attention at predict time).

## Code walkthrough

### Transposed intersample block

```python
        ht = h.transpose(1, 0, 2)
        normed3, ln3 = _layer_norm(ht)
        att2, c_att2 = self.blocks["attn_out"].forward(normed3)
```

Intersample attention is intra-sample attention on the transposed
tensor: the same block code, sequence axis now rows. The transpose
back happens after the block's feed-forward network.

### NT-Xent similarities and partners

```python
        tau = 0.5
        sims = (unit @ unit.T) / tau
        np.fill_diagonal(sims, -1e9)
        probs = _softmax(sims)
        partner = np.array([i + bsz if i < bsz else i - bsz
                            for i in range(2 * bsz)])
```

Equation (2)'s similarity matrix with the diagonal masked out;
`partner` indexes the other augmented view of each row. The loss
and its gradient through the normalisation follow in the same
method.

### Augmentations for contrastive views

```python
        xs_aug = xs + rng.normal(0.0, 0.1, size=xs.shape)
        drop = rng.random(xs.shape) < 0.15
        xs_aug = np.where(drop, 0.0, xs_aug)
```

Gaussian jitter plus feature zeroing; categorical codes are
resampled at 15% in the following lines.

## Complexity

With $n$ rows, $L$ tokens, width $d$, batch $B$: intra-sample
attention is $O(nL^2d)$, intersample $O(B^2Ld)$ per step — the
quadratic-in-batch term is the practical limiter, and prediction
attends over the whole input array at once. Parameters (4,561 full,
2,401 without the intra block) and demo wall time (~7 seconds for
three variants) are modest at toy scale; production SAINT caps
batch size and subsamples intersample partners.

## Failure modes

1. **Predictions depend on batch companions.** Row 0 moves from
   0.4952 alone to 0.0591 in-batch. This is the mechanism working as
   designed, but it makes single-row serving ill-defined and invites
   leakage if batches are label-sorted. Batch composition is a
   deployment decision, not an implementation detail.
2. **Intra-sample block added nothing here.** 0.777 with, 0.804
   without, at toy scale; the extra block costs parameters and
   epochs. The paper's gains come at larger scale with tuning not
   attempted here.
3. **Toy-scale simplifications.** One layer per axis, no affine
   layer-norm parameters, fixed-width linear tokeniser (no PLR
   numeric embeddings), binary head, full-array predict-time
   attention. Production SAINT adds depth, regularisation and
   careful augmentation design.
4. **Contrastive gain is within noise.** AUC 0.807 versus 0.777
   plain, with NT-Xent still falling (3.195 to 2.880) at cutoff;
   longer pretraining might help or might collapse representations.
   Augmentations here are generic jitter, not the paper's tuned
   cutout/mixup.
5. **Unseen categorical levels are refused** at predict time, as in
   the FT-Transformer atom, rather than mapped to an unknown-level
   embedding row that production systems reserve.

## Applications

SAINT suits medium tables where row-to-row similarity is genuinely
informative — duplicated entities, near-duplicate records,
cohort effects — and labels are scarce enough that contrastive
pretraining on unlabelled rows pays. Where rows are independent and
features interact within-row only, the FT-Transformer is the simpler
model; where batch composition cannot be controlled at serving
time, intersample attention is a liability to design around.

## References

- Somepalli, G., Goldblum, M., Schwarzschild, A., Bruss, C. B. and
  Goldstein, T. (2021), *SAINT: improved neural networks for
  tabular data via row attention and contrastive pre-training*.
  NeurIPS. Intersample attention and the contrastive stage in
  (1)–(2).
- Gorishniy, Y., Rubachev, I., Kuleshov, V. and Babenko, A. (2021),
  *Revisiting deep learning models for tabular data*. NeurIPS.
  The feature tokeniser SAINT builds on.
- Chen, T., Kornblith, S., Norouzi, M. and Hinton, G. (2020), *A
  simple framework for contrastive learning of visual
  representations*. ICML. NT-Xent, equation (2).
