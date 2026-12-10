# LAMB — layerwise trust ratios for large-batch training

LAMB rescales each tensor's Adam step so its length equals the learning rate
times the tensor's own norm: trust ratio $\|p\|/\|u\|$. On the demo's first
step the move is exactly 0.5477 long, i.e. $\eta\|p\|$ to machine precision.
After 800 steps (with the demo's $\times0.998$ per-step decay, see failure
mode 1) the errors are $1.96\times10^{-2}$ (`lamb`), $2.29\times10^{-2}$
(`lans`) and $3.20\times10^{-3}$ (`lamb_no_bias`). `lans` is also shown to be
invariant to a $\times100$ rescaling of the gradient, which plain LAMB is
not.

| Variant | Error after 800 steps | First-step ratio |
|:--|:--|:--|
| `lamb` | $1.96\times10^{-2}$ | $\|p\|/\|u\|$ |
| `lans` | $2.29\times10^{-2}$ | $\|p\|/\|u\|$ |
| `lamb_no_bias` | $3.20\times10^{-3}$ | 1.0 for ndim $<$ 2 |

## Intuition

### One learning rate, many scales

In a large-batch run every layer must move at a sensible relative pace while
the global step size is shared. LAMB's answer is geometric: compute Adam's
direction $u$ for a tensor, then rescale it so the step length is
$\eta\|p\|$. Large tensors move further in absolute terms, small ones less;
biases and scalars, which have almost no "scale" to trust, are the awkward
case — hence the `lamb_no_bias` variant, which leaves ndim $<$ 2 tensors on a
plain Adam step (ratio 1). The demo's ratios [0.01, 1.0] show both branches at
work in one call.

### LANS: normalise before the moments

`lans` feeds the moments the per-tensor normalised gradient $g/\|g\|$ instead
of $g$, and applies weight decay outside the trust ratio. The faithful core
retained here is scale invariance: a $\times100$ gradient rescale leaves the
trajectory unchanged (asserted in the demo). It is a simplification of the
full LANS treatment, flagged again in failure mode 4.

## Variants

| Variant | Trust ratio | Moments fed | Decay |
|:--|:--|:--|:--|
| `lamb` | every tensor | raw $g$ | inside ratio |
| `lamb_no_bias` | matrices only | raw $g$ | inside ratio |
| `lans` | every tensor | $g/\|g\|$ | outside ratio |

## Derivation

### The trust-ratio step

With Adam direction $u$ (bias-corrected, decay folded in for `lamb`),

$$
\Delta p=-\eta\frac{\|p\|}{\|u\|}u,
\qquad\|\Delta p\|=\eta\|p\|.
\qquad (1)$$

The second equality is the invariant the demo checks on the first step
(0.5477). When $\|p\|=0$ or $\|u\|=0$ the ratio falls back to 1, a plain Adam
step.

### LARS ancestor

LAMB generalises LARS, where SGD's direction plays the role of $u$ and the
same ratio $\|p\|/\|u\|$ limits each layer's relative movement. Replacing the
direction with Adam's is the whole LAMB change; the geometry is identical.

### Why constant $\eta$ limit-cycles

Equation (1) makes the step proportional to $\|p\|$, but Adam's direction
near the optimum keeps a roughly constant length (sign-like), so the iterate
orbits at distance $O(\eta\|p\|)$ rather than settling. That is why the demo
decays $\eta\times0.998$ per step; without decay the error plateaus near
0.10 instead of reaching $10^{-2}$.

## Code walkthrough

The ratio itself is three decisions: zero guards, the no-bias exemption, and
the division:

```python
    def _trust_ratio(self, param: np.ndarray, update: np.ndarray) -> float:
        p_norm = _norm(param)
        u_norm = _norm(update)
        if p_norm == 0.0 or u_norm == 0.0:
            return 1.0
        if self.variant == "lamb_no_bias" and param.ndim < 2:
            return 1.0
        return p_norm / u_norm
```

`param.ndim < 2` returning exactly 1.0 is what makes the demo's bias step a
plain Adam step of length $\eta$ while the matrix beside it moves
$\eta\|W\|$.

The LANS branch differs in two places — the fed gradient (set earlier in
`step`) and decay applied after the ratio step:

```python
            if self.variant == "lans":
                ratio = self._trust_ratio(param, direction)
                param -= self.lr * ratio * direction
                param -= self.lr * self.weight_decay * param
            else:
                if self.weight_decay:
                    direction = direction + self.weight_decay * param
                ratio = self._trust_ratio(param, direction)
                param -= self.lr * ratio * direction
```

For `lamb`, decay is part of `direction` and gets scaled by the ratio; for
`lans` it is a separate decoupled term. Do not "unify" these casually — they
produce different trajectories.

## Complexity

$P$ total parameters, $T$ tensors. Time $O(P)$ per step plus $O(T)$ norm
reductions; memory $O(2P)$ for Adam's two moments, same as Adam. The trust
ratios are exposed as `last_trust_ratios_` after each step.

| Variant | Time per step | State |
|:--|:--|:--|
| all three | $O(P)$ | $O(2P)$ |

## Failure modes

1. **Constant-$\eta$ plateau.** As derived above, LAMB at fixed $\eta$ orbits
   the optimum at roughly $\eta\|p^*\|$ distance (about 0.10 un-decayed on
   the demo quadratic). Decay $\eta$, average iterates, or both; do not read
   a flat loss curve as convergence.
2. **Zero-initialised tensors.** If $\|p\|=0$ the ratio is 1 by construction,
   so a fresh embedding takes raw Adam steps until it grows; early training
   of sparse embeddings is therefore sensitivity, not trust-region behaviour.
3. **Ratio is not a safeguard.** $\|p\|/\|u\|$ can be huge when $u$ is tiny
   (near-stationary but far from optimum); the step is short only because
   $\|p\|$ is. Trust ratio $\ne$ trust region — there is no acceptance test.
4. **`lans` here is the faithful core.** Per-tensor normalised moments plus
   decay outside the ratio give the scale invariance the demo asserts, but
   full LANS variants add further normalisations; expect different numbers
   from a production implementation on real gradients.
5. **Bias exemption is a choice, not a theorem.** Giving 1-D tensors ratio 1
   (the demo's best result, $3.20\times10^{-3}$) is standard practice, not
   derived; some implementations scale biases too and report similar results.

## Applications

LAMB was built for large-batch BERT-style training where Adam's lr scaling
breaks down: batch 32k with a shared $\eta$ becomes stable because each layer
moves relative to its own norm. LARS is the SGD cousin for convolutional
nets. `lamb_no_bias` is the common production setting (matrix trust ratios,
plain Adam elsewhere). None of the three is a default small-batch choice —
AdamW is simpler and the trust ratio buys little when gradients are noisy.

## References

- You, Y., Gitman, I. and Ginsburg, B. (2017). *Large Batch Training of
  Convolutional Networks*. arXiv:1708.03814. (LARS)
- You, Y., Gitman, I., Ginsburg, B., Sevilla-Lara, L., Bhagat, H., Jian, H.,
  et al. (2019). *Large Batch Optimization for Deep Learning: Training BERT
  in 76 minutes*. arXiv:1904.00962. (LAMB)
- Kingma, D. P. and Ba, J. (2015). *Adam: A Method for Stochastic
  Optimization*. International Conference on Learning Representations.
