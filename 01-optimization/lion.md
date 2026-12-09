# Lion — sign-based momentum from a single buffer

Lion throws away Adam's second moment and most of the gradient's magnitude:
every coordinate moves by exactly the learning rate, in the direction of the
sign of a momentum-interpolated gradient. On the demo quadratic all four
variants converge at $\eta=0.02$ (Lion and `lion_tiny` land within 0.001 of
the optimum; the signum family oscillates at the expected
$O(\eta)$ neighbourhood, 0.057 away). The appeal is memory ($O(P)$ state,
one buffer) and a step that cannot explode in a single coordinate; the price
is a learning rate roughly ten times smaller than Adam's and no per-coordinate
scaling.

| Variant | $\|x-x^*\|$ after 1200 steps | State per parameter |
|:--|--:|:--|
| `lion` | 0.000 | 1 buffer |
| `signum` | 0.057 | 1 buffer |
| `signsgd_momentum` | 0.057 | 1 buffer |
| `lion_tiny` | 0.000 | 1 buffer |

## Intuition

### The sign is the update

Lion's update (Chen et al., discovered by program search over optimiser
rules) is

$$
\theta\leftarrow\theta-\eta\left(
\mathrm{sign}(c)+\lambda\theta\right),
\qquad c=\beta_1 m+(1-\beta_1)g,
\qquad m\leftarrow\beta_2 m+(1-\beta_2)g.
\qquad (1)$$

Two features matter. First, the sign is taken of an *interpolation* $c$
between the buffer and the current gradient — a lookahead-flavoured step
that reacts to fresh gradient information faster than the buffer alone
would. Second, weight decay is decoupled and folded into the signed step,
so decay still acts at zero gradient (demo check 3: $2.00\to1.90$ in one
step at $\eta=0.1$, $\lambda=0.5$).

### Lion versus Signum/SignSGD

Signum (Bernstein et al.) keeps an *unnormalised* momentum accumulation
$m\leftarrow\beta m+g$ and steps by $\mathrm{sign}(m)$; SignSGD with momentum
keeps the normalised EMA form. The demo proves they are the same algorithm
up to the factor $(1-\beta)$: with matched decay their buffers differ by
exactly that constant (0.500 vs 0.250 at $\beta=0.5$) and their trajectories
coincide. They differ from Lion only in using the buffer itself as the sign
statistic, with no current-gradient interpolation and no decay term.

## Variants

| Variant | Sign statistic | Buffer update | Decay |
|:--|:--|:--|:--|
| `lion` | $\beta_1m+(1-\beta_1)g$ | $\beta_2m+(1-\beta_2)g$ | decoupled |
| `signum` | $m$ (unnormalised) | $\beta m+g$ | none |
| `signsgd_momentum` | $m$ (EMA) | $\beta m+(1-\beta)g$ | none |
| `lion_tiny` | as `lion` | betas (0.95, 0.98) | as `lion` |

`lion_tiny` is Lion with the tighter small-model configuration
$\beta_1=0.95$, $\beta_2=0.98$ in place of the defaults (0.9, 0.99): the
buffer forgets faster, which suits shorter runs and smaller models. It is a
configuration variant, not a different recurrence — the code path is shared.

## Derivation

### Why the first step is exactly $\eta$

At initialisation $m=0$, so $c=(1-\beta_1)g$ and $\mathrm{sign}(c)=
\mathrm{sign}(g)$ coordinatewise. Lion's first step is therefore exactly
$\eta$ against the gradient sign on every coordinate — the demo asserts
$[1,-1]\to[0.9,-0.9]$ at $\eta=0.1$. Adam's identical property needs bias
correction; Lion has no second moment to correct.

### Signum ≡ SignSGD-momentum

Unrolling Signum's buffer, $m_t=\sum_{k\le t}\beta^{t-k}g_k$; SignSGD's EMA
is $b_t=(1-\beta)m_t$. Sign is scale-invariant for positive factors, so
$\mathrm{sign}(b_t)=\mathrm{sign}(m_t)$ for all $t$ whenever the decays
match — an exact equivalence, verified numerically in the demo.

### Convergence neighbourhood

Because the step magnitude never drops below $\eta$ per active coordinate,
sign methods do not converge to a point at constant $\eta$: they enter an
$O(\eta)$ neighbourhood of the optimum and bounce inside it (the 0.057
residual above at $\eta=0.02$). Lion's interpolation shrinks the effective
bounce because $c$ flips sign sooner near the optimum — on the demo it
lands essentially on $x^*$ — but production runs still decay $\eta$ or
average (see `weight_averaging.py`).

## Code walkthrough

The whole optimiser is one branch per variant:

```python
            if self.variant in ("lion", "lion_tiny"):
                interp = self.beta1 * buf + (1.0 - self.beta1) * grad
                param -= self.lr * (np.sign(interp) + self.weight_decay * param)
                buf *= self.beta2
                buf += (1.0 - self.beta2) * grad
```

Order matters twice over. The sign statistic `interp` is formed *before*
the buffer update, so it mixes the old buffer with the fresh gradient; and
the decay term multiplies the parameter inside the same $\eta$ bracket,
which is what "decoupled" means for a sign method — decay is never passed
through the sign.

The signum pair shows the equivalence directly:

```python
            elif self.variant == "signum":
                buf *= self.beta1
                buf += grad
                param -= self.lr * np.sign(buf)
            else:  # signsgd_momentum
                buf *= self.beta1
                buf += (1.0 - self.beta1) * grad
                param -= self.lr * np.sign(buf)
```

Identical except for the $(1-\beta_1)$ factor on the incoming gradient —
exactly the constant the demo measures between the two buffers.

## Complexity

$P$ total parameters, one buffer per parameter tensor.

| Variant | Time per step | State |
|:--|:--|:--|
| all four | $O(P)$ | $O(P)$ (one buffer) |

Half of Adam's $O(2P)$ state and no second-moment reductions; on memory-bound
accelerators this, not FLOPs, is the binding constraint Lion optimises for.

## Failure modes

1. **Constant-$\eta$ limit cycle.** Sign steps do not shrink near the
   optimum, so the residual floors at $O(\eta)$ (0.057 at $\eta=0.02$ for
   signum here). Decay $\eta$, average iterates, or accept the neighbourhood
   — reporting "convergence" from the loss curve alone hides the bounce.
2. **Learning rate scale.** Lion's published recipe uses $\eta$ 3–10×
   smaller than AdamW's for the same model. Porting an Adam LR directly
   overshoots on every coordinate simultaneously; the demo's $\eta=0.02$
   quadratic run is the scale that works there.
3. **Sign discards magnitude information.** A coordinate with gradient
   $10^{-6}$ and one with gradient $10^{3}$ move identically. When gradient
   magnitudes carry the signal (rare-feature embeddings), sign methods
   under-train the small-gradient coordinates unless $\eta$ is scheduled.
4. **signum ≡ signsgd_momentum.** Do not tune them as if they were different
   algorithms: with matched decay they are trajectory-identical (proven in
   the demo). Only the buffer's *scale* differs, which matters only if
   something else reads the buffer.
5. **`lion_tiny` is a configuration, not a new method.** Its tighter betas
   help short runs forget stale buffers, but there is no separate theory:
   treat unexpected behaviour as Lion behaviour, not as a distinct failure
   mode.

## Applications

Lion was designed for large transformer training, where halving optimiser
state matters and its reported gains at scale (vision and language) come
with a smaller $\eta$. Signum/SignSGD-momentum appear in distributed
training, where the sign doubles as a compressor (1 bit per coordinate).
Small-model and edge training is the niche for `lion_tiny`'s tighter
memory. None of the four should be the default for a first training run:
AdamW's per-coordinate scaling is more forgiving, and the demo-sized problems
here show why — the signum family's neighbourhood floor is visible at once.

## References

- Chen, X., Liang, C., Huang, D., Real, E., Wang, K., Pham, H., Dong, X.,
  Luong, T., Hsieh, C.-J., Lu, Y., Le, Q. V., Norouzi, M. and Dai, A. M.
  (2023). *Symbolic Discovery of Optimization Algorithms*. arXiv:2302.06675.
  (Lion)
- Bernstein, J., Wang, Y.-X., Azizzadenesheli, K. and Anandkumar, A. (2018).
  *signSGD: Compressed Optimisers for Non-Convex Problems*. International
  Conference on Machine Learning. (Signum / signSGD with momentum)
- Marten, K., Vyas, N., Sardana, N., Chen, X. and Ravichandran, P. (2024).
  *Lion Does Not Beat AdamW in Training Language Models*. arXiv:2403.11800.
  (The cautionary replication)
