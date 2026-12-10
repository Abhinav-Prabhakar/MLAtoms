# TabM — parameter-efficient ensembling inside one packed MLP

One packed model with 16 implicit members beats the linear ridge by
nearly a factor of seven (MSE 0.335–0.388 across ablations versus
ridge 2.525 and mean predictor 3.014 on 700 training rows), while the
most squeezed ablation, `parameter_efficient`, uses 2,945 parameters
against the full variant's 4,400 — and actually scores best
(0.335). The ensemble mean (0.365) edges out the average member
(0.371) with member spread 0.070: diversity exists but is modest, an
honest picture of what rank-1 member scaling buys.

## Intuition

Ensembling many MLPs works and costs too much. TabM's observation is
that most of an ensemble's benefit survives when members share the
backbone weights and differ only by cheap per-member modulation:
each member scales its inputs and outputs per layer with vectors
$r,s$, drops different activations, and reads out through its own
(or a shared) head. All members are packed into one tensor axis and
trained jointly in a single backward pass — an ensemble at the price
of roughly one model.

## Variants

| Variant | Member difference | Parameters (demo) |
|:--|:--|--:|
| `tabm` | per-member $r,s$, biases, heads | 4,400 |
| `tabm_mini` | as `tabm`, one layer, half width | 976 |
| `tabm_packed` | shared biases; members differ via $r,s$, dropout, heads | 3,440 |
| `parameter_efficient` | shared biases and single shared head | 2,945 |

Parameter counts are the point: `mini` < `packed` < `tabm`, with
`parameter_efficient` cheapest per member hosted.

## Derivation

### BatchEnsemble layer

Member $k$ at a hidden layer computes, with shared $W$ and
per-member rank-1 factors,

$$
h_k=\mathrm{relu}\!\left(s_k\odot\bigl(W(r_k\odot h_{\mathrm{in}})\bigr)+b_k\bigr),
\qquad W_k=W\odot(s_k r_k^{\top}),
\qquad (1)$$

so the member's effective weight matrix is the shared matrix with
row and column scalings. Biases $b_k$ are per-member only in `tabm`
and `tabm_mini`; the packed variants share them.

### Packed forward and readout

All $K$ members run on copies of the batch packed along a new axis,
$H\in\mathbb{R}^{K\times n\times h}$, with independent dropout masks
per member during training. The readout is per-member
($\hat{y}_k=w_k^{\top}h_k+b_k$) or shared, and prediction averages:

$$
\hat{y}=\frac{1}{K}\sum_k\hat{y}_k,\qquad
\mathcal{L}=\frac{1}{Kn}\sum_{k,i}(\hat{y}_{k,i}-y_i)^2.
\qquad (2)$$

Every member is trained against the target, not the ensemble mean,
which is what creates diversity; gradients into shared $W$ sum over
members.

## Code walkthrough

### Rank-1 member scaling in the forward pass

```python
            scaled_in = act * r[:, None, :]
            pre = np.matmul(scaled_in, w) * s[:, None, :]
```

Equation (1) applied to the packed tensor: input scaling by $r_k$,
shared matmul, output scaling by $s_k$, all members at once.

### Per-member versus shared head

```python
        if self._per_member_head:
            out = np.einsum("knh,kh->kn", act, p["head.W"]) + p["head.b"][:, None]
        else:
            out = act @ p["head.W"] + p["head.b"][0]
```

The readout in (2): `parameter_efficient` takes the shared branch,
all other variants the per-member branch.

### Shared-weight gradient accumulation

```python
            grads[f"l{layer}.W"] = np.einsum("kni,kno->io", scaled_in, d_shared)
```

The shared $W$ receives the sum over members of rank-1-scaled
gradients — the einsum contracts the member axis, which is the whole
parameter-efficiency mechanism in one line.

## Complexity

With $K$ members, width $h$, depth $L$, $n$ rows: parameters are
$O(dhL^2)$ shared plus $O(K(d+h)L)$ for the $r,s$ vectors (plus
$O(Kh)$ for per-member heads), against $O(KdhL^2)$ for $K$
independent MLPs. Compute per epoch is $O(Knh^2L)$ due to packing —
TabM saves parameters and passes, not FLOPs. At demo scale
($K=16$, $h=32$) all four variants fit in about twelve seconds of
full-batch Adam.

## Failure modes

1. **Members are correlated by construction.** Shared $W$ caps how
   different members can be; spread here is only 0.070 and the
   ensemble gain over the mean member is 0.006 MSE. Independent
   ensembles diversify more at proportionally higher cost.
2. **Toy-scale simplifications.** No weight decay schedule, learning
   rate tuning, categorical embeddings or minibatching: features are
   standardised numeric columns, training is full-batch. Absolute
   numbers will not transfer to benchmark tables.
3. **Shared-head members can collapse.** `parameter_efficient`
   differs across members only through $r,s$ and dropout; with weak
   dropout members may converge to near-identical functions. The
   demo's best score for this variant is a small-data accident as
   much as a recommendation.
4. **Dropout is the main diversity source.** Set `dropout=0` and
   members differ only through initial $r,s$ scaling (both start at
   ones, so initially they are identical); diversity then relies
   entirely on head initialisation noise.
5. **Packed memory grows with $K$.** The $(K,n,h)$ activation tensor
   and per-member masks cost $K\times$ the activation memory of one
   MLP, bounding members on large batches.

## Applications

TabM targets the regime of the original benchmarks: medium-sized
numeric tables (with categorical embeddings in production) where
ensembling is known to help MLPs but $K$ separate models are too
expensive to tune and serve. It is a poor substitute when true model
diversity is needed (different inductive biases), or when a single
well-tuned MLP already saturates the signal.

## References

- Gorishniy, S., Kotelnikov, A. and Babenko, B. (2025), *TabM:
  advancing tabular deep learning with parameter-efficient
  ensembling*. ICLR. The packed-ensemble design in (1)–(2).
- Wen, Y., Tran, D. and Ba, J. (2020), *BatchEnsemble: an
  alternative to deep ensembles*. ICLR. Rank-1 member weights
  $W\odot(s r^{\top})$ behind (1).
- Gorishniy, Y., Rubachev, I., Kuleshov, V. and Babenko, A. (2022),
  *On embeddings for numerical features in tabular deep learning*.
  NeurIPS. The MLP backbone TabM ensembles.
