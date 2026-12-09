# Muon — momentum orthogonalised to the polar factor

Muon steps along the closest semi-orthogonal matrix to the momentum buffer:
every singular value is pushed to 1, so no direction dominates the step. On
the demo's $6\times4$ Gaussian matrix the quintic Newton-Schulz iteration
(5 steps) gives singular values $[1.125, 1.075, 0.872, 0.684]$ — the smallest
is only part-way to 1, an approximation Muon deliberately accepts — while the
classic cubic iteration reaches $[1,1,1,1]$ given 25 steps. All four variants
train the demo's multinomial logistic regression to 0.880–0.885 accuracy.

| Variant | Demo accuracy | Orthogonalisation |
|:--|:--|:--|
| `muon` | 0.880 | quintic, 5 steps |
| `nesterov_muon` | 0.885 | quintic + lookahead |
| `newton_schulz` | 0.880 | classic cubic |
| `muon_hybrid` | 0.880 | quintic + AdamW fallback |

## Intuition

### Why orthogonalise at all

For a weight matrix, the steepest-descent direction under the spectral norm
is not the gradient but its polar factor: the matrix closest to the gradient
with all singular values equal. Stepping along it makes the update's length
independent of the gradient's singular spectrum — directions with tiny
singular values are amplified as much as dominant ones. That is the whole
trick; everything else (momentum, scaling) is bookkeeping around it.

### Five steps are enough

An exact polar factor needs an SVD. Five quintic Newton-Schulz iterations
cost a few matrix multiplications (always on the thin side, via the Gram
matrix) and get most singular values near 1, as the demo numbers above show.
The smallest singular value lagging at 0.684 is typical: Muon trades exactness
in the tail for speed, and training is unaffected in practice.

## Variants

| Variant | Orthogonalisation | Momentum | Non-matrices |
|:--|:--|:--|:--|
| `muon` | quintic NS | plain buffer | momentum SGD |
| `nesterov_muon` | quintic NS | lookahead combo | momentum SGD |
| `newton_schulz` | classic cubic | plain buffer | momentum SGD |
| `muon_hybrid` | quintic NS | plain buffer | AdamW |

`muon_hybrid` exists because embeddings and biases are not matrices to
orthogonalise; the demo asserts its bias first step is exactly AdamW's
sign step of length $\eta$.

## Derivation

### The polar factor

Write $G=U\Sigma V^{\top}$. The closest matrix with unit singular values is

$$
\mathrm{polar}(G)=UV^{\top},
\qquad \sigma_i(\mathrm{polar}(G))=1\ \forall i\le\min(m,n).
\qquad (1)$$

Muon steps $W\leftarrow W-\eta\sqrt{\max(1,m/n)}\,\mathrm{polar}(\bar G)$,
where $\bar G$ is the momentum buffer (or its Nesterov combination). The
$\sqrt{\max(1,m/n)}$ factor matches the update's RMS to Adam's convention;
the demo's idealised step norm is then
$\eta\sqrt{\max(1,m/n)}\sqrt{\min(m,n)}$, and the measured 0.225 against an
idealised 0.245 reflects the incomplete quintic convergence above.

### Newton-Schulz iterations

The quintic iteration used here,

$$
X\leftarrow aX+bX(X^{\top}X)+cX(X^{\top}X)^2,
\qquad (a,b,c)=(3.4445,-4.7750,2.0315),
\qquad (2)$$

applied to $G/\|G\|_F$ converges to (1) far faster than the classic cubic

$$
X\leftarrow\tfrac12 X(3I-X^{\top}X).
\qquad (3)$$

The cubic is retained as the `newton_schulz` variant. Both are run on the
thin side (transposed when $m>n$) so the Gram matrix is the smaller one.

### Nesterov combination

`nesterov_muon` orthogonalises $g+\mu b$ (current gradient plus decayed
buffer) instead of $b$ alone — the lookahead-gradient trick transplanted to
the orthogonalised setting.

## Code walkthrough

The quintic loop is the entire orthogonaliser; note the Gram form
$X(X^{\top}X)$, never forming a large symmetric product explicitly:

```python
    for _ in range(steps):
        gram = mat @ mat.T
        poly = b * gram + c * (gram @ gram)
        mat = a * mat + poly @ mat
```

`poly @ mat` on the left is load-bearing: the same polynomial written in the
Gram matrix, computed on the thin side.

The optimiser step picks the combination, then the iteration:

```python
            combined = grad + self.momentum * buf if self.nesterov else buf
            if self.variant == "newton_schulz":
                update = _cubic_newton_schulz(combined, steps=20)
            else:
                update = newton_schulz(combined, steps=self.ns_steps)
            scale = np.sqrt(max(1.0, param.shape[0] / param.shape[1]))
            param -= self.lr * self.weight_decay * param
            param -= self.lr * scale * update
```

Decay is decoupled (applied to `param` directly), and `scale` is where the
$m/n$ convention enters — drop it and rectangular matrices get RMS-mismatched
steps relative to AdamW fallbacks.

## Complexity

For an $m\times n$ matrix, $q=\min(m,n)$: one step costs $O(mnq)$ per
Newton-Schulz iteration (5 by default) plus $O(mn)$ momentum. State is one
buffer per matrix, $O(P)$ total — half of Adam. The cubic variant needs
~20 steps for the same accuracy, so it is roughly $4\times$ the quintic cost.

| Variant | Time per step | Extra state |
|:--|:--|:--|
| `muon` / `nesterov_muon` | $O(5mnq)$ | $O(P)$ |
| `muon_hybrid` | $O(5mnq)$ + AdamW | $O(2P)$ worst |
| `newton_schulz` | $O(20mnq)$ | $O(P)$ |

## Failure modes

1. **Five steps do not finish the job.** The smallest singular value sits at
   0.684 after 5 quintic steps on the demo matrix. If a downstream step
   assumes an exactly orthogonal update (norm identities, spectral
   constraints), raise `ns_steps` or orthogonalise by SVD — do not assert
   what the iteration only approximates.
2. **Non-matrices need a fallback.** Orthogonalisation is meaningless for
   vectors; plain Muon uses momentum SGD there, `muon_hybrid` uses AdamW.
   Mixing the two silently (same variant, different tensors) makes effective
   step sizes layer-dependent in ways that are hard to tune.
3. **The $\sqrt{\max(1,m/n)}$ convention is a convention.** It matches RMS
   to Adam only approximately (measured step 0.225 vs idealised 0.245).
   Porting an lr between Muon and AdamW without it mistunes rectangular
   layers by up to $\sqrt{m/n}$.
4. **Cubic needs many more steps.** The `newton_schulz` variant at 20 steps
   matches the quintic at 5 on the demo; cutting it to 5 under-orthogonalises
   badly. The variant exists for pedagogy, not speed.
5. **Zero momentum buffer.** $G=0$ maps to itself (guarded explicitly);
   with $\mu$ near 1 and tiny gradients the normalised direction is mostly
   rounding noise amplified to unit singular values.

## Applications

Muon is the recent large-model optimiser of choice for transformer MLP and
attention matrices: orthogonalised momentum, AdamW for embeddings, output
layers and biases (`muon_hybrid` here). The quintic Newton-Schulz iteration
is also used standalone wherever a cheap approximate polar factor is needed
(spectral normalisation, orthogonal regularisation). It is not a fit for
1-D parameters, sparse embeddings, or problems where gradient magnitudes
themselves carry the signal.

## References

- Jordan, K., Byrd, Y., Chen, B., et al. (2024). *Muon: An optimizer for
  hidden layers in neural networks*. (Technical report / blog post.)
- Bernstein, J. and Newhouse, L. (2024). *Old Optimizer, New Norms: An
  Anthology*. arXiv:2409.20325. (Spectral/orthogonalised perspective.)
- Higham, N. J. (2008). *Functions of Matrices: Theory and Computation*.
  SIAM. (Newton-Schulz iterations.)
- Björck, Å. (1994). *Numerical Methods for Least Squares Problems*. SIAM.
  (Polar factor heritage.)
