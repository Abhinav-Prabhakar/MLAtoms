# Lookahead — slow weights that pull a fast optimiser back every $k$ steps

Lookahead runs a fast optimiser and periodically pulls it towards slow
weights that move only by interpolation towards the fast ones. The slow
trajectory is a low-pass-filtered version of the fast one. On the demo
quadratic, `lookahead_k` reaches slow error $7.78\times10^{-16}$ in 400
steps (80 synchronisations), `slow_fast` $6.60\times10^{-10}$ (400 slow
updates), and `lookahead_radam` $2.87\times10^{-2}$. The stabilisation is a
noise effect: at the same learning rate and gradient noise, the slow weights
sit at error 0.346 where plain momentum-SGD's last iterate is at 0.714.

| Variant | Slow error after 400 steps | Synchronisations |
|:--|:--|:--|
| `lookahead_k` | $7.78\times10^{-16}$ | 80 |
| `lookahead_radam` | $2.87\times10^{-2}$ | 80 |
| `slow_fast` | $6.60\times10^{-10}$ | 400 |

## Intuition

### Two timescales, one trajectory

Fast weights explore with an ordinary optimiser (here SGD-momentum, or
RAdam for `lookahead_radam`). Every $k$ steps they are interpolated towards
slow weights, and restart from there. Slow weights never take a gradient
step of their own — they only chase the fast weights by a fraction
$\alpha$ — so high-frequency oscillation in the fast trajectory is filtered
out of the slow one, which is the iterate you keep.

### Why noise is the demo that matters

On a deterministic quadratic both plain momentum-SGD and Lookahead converge
(the demo's first attempt at an aggressive-lr comparison showed exactly
that: both errors 0.000). Under gradient noise the fast iterate bounces
around the optimum with amplitude set by the noise and $\eta$; the slow
weights average that bounce. Check 4 of the demo therefore uses noisy
gradients (0.714 plain vs 0.346 slow).

## Variants

| Variant | Inner optimiser | Slow update | Fast reset? |
|:--|:--|:--|:--|
| `lookahead_k` | SGD-momentum | every $k$ steps, rate $\alpha$ | yes, to slow |
| `lookahead_radam` | RAdam | every $k$ steps, rate $\alpha$ | yes, to slow |
| `slow_fast` | SGD-momentum | every step, rate $\alpha/k$ | no |

`slow_fast` is the continuous version: no resets, slow weights creep every
step. The demo asserts the distinction directly — after 4 steps at $k=5$,
`lookahead_k`'s slow weights are untouched while `slow_fast`'s have moved.

## Derivation

### Synchronisation

At each synchronisation (slow $w_s$, fast $w_f$),

$$
w_s\leftarrow w_s+\alpha\,(w_f-w_s),
\qquad w_f\leftarrow w_s.
\qquad (1)$$

The demo's check 1 is (1) with $k=1$, $\alpha=0.5$: fast lands on 4, slow
and fast both become exactly 2.0 afterwards.

### Continuous (slow-fast) form

Updating slow weights every step with rate $\alpha/k$ and never resetting
fast weights is the $k\to$small limit of (1) spread over time:

$$
w_s\leftarrow w_s+\frac{\alpha}{k}\,(w_f-w_s).
\qquad (2)$$

Same fixed point, smoother path; the demo's `slow_fast` error
($6.60\times10^{-10}$) vs `lookahead_k` ($7.78\times10^{-16}$) differ only
by path, both machine-precision on a clean quadratic.

### RAdam inner step

`lookahead_radam`'s inner optimiser is RAdam: when the variance-tractable
length $\rho_t>4$ it uses a rectified adaptive step, else plain momentum.
That early-phase caution is why it converges more slowly here
($2.87\times10^{-2}$) — the rectification is conservative by design.

## Code walkthrough

Both slow-update forms side by side — the only difference between the
variant families is cadence and the reset line `fast_arr[...] = slow_arr`:

```python
        if self.variant == "slow_fast":
            rate = self.alpha / self.k
            for slow_arr, fast_arr in zip(self.slow, self.params, strict=True):
                slow_arr += rate * (fast_arr - slow_arr)
            self.sync_count_ += 1
        elif self.t % self.k == 0:
            for slow_arr, fast_arr in zip(self.slow, self.params, strict=True):
                slow_arr += self.alpha * (fast_arr - slow_arr)
                fast_arr[...] = slow_arr
            self.sync_count_ += 1
```

`fast_arr[...] = slow_arr` (ellipsis assignment) copies in place, preserving
the caller's array identity — replacing the array would silently detach the
optimiser from the parameters being trained.

RAdam's rectification gate:

```python
                rho_inf = 2.0 / (1.0 - self.beta2) - 1.0
                rho_t = rho_inf - 2.0 * t * self.beta2**t / (1.0 - self.beta2**t)
                m_hat = m / (1.0 - self.beta1**t)
                if rho_t > 4.0:
```

Below the gate the step is unnormalised momentum ($-\eta\hat m$), which is
also why `lookahead_radam` is hypersensitive to $\eta$ early: the demo uses
$\eta=0.1$ against $0.05$ for the SGD variants.

## Complexity

Inner step $O(P)$; synchronisation $O(P)$ every $k$ steps (negligible);
`slow_fast` pays $O(P)$ per step like the inner optimiser. State is one
copy of the parameters (slow weights) plus inner-optimiser state: $O(2P)$
with SGD-momentum, $O(3P)$ with RAdam. `slow_params()` returns copies, so
callers cannot mutate slow weights accidentally.

| Variant | Per-step time | Extra state |
|:--|:--|:--|
| `lookahead_k` | $O(P)$ + $O(P/k)$ sync | $O(P)$ slow |
| `lookahead_radam` | $O(P)$ + $O(P/k)$ sync | $O(2P)$ moments |
| `slow_fast` | $O(P)$ | $O(P)$ slow |

## Failure modes

1. **Deterministic problems hide the benefit.** On a clean quadratic plain
   momentum-SGD matches Lookahead to machine precision at stable $\eta$;
   Lookahead's win is noise/oscillation suppression (0.346 vs 0.714 in the
   noisy demo). Evaluating it on deterministic convergence curves
   undersells it.
2. **$\alpha=1$ collapses the filter.** Slow weights become the fast
   weights at each sync and the low-pass effect vanishes; $\alpha\in(0,1)$,
   typically 0.5, is the operating point in (1).
3. **$k$ too large wastes the fast budget.** Fast weights wander far
   between resets and the interpolation (1) discards most of that travel;
   $k=5$–$10$ is the usual range, $k=1$ is just averaged SGD.
4. **Slow/fast confusion in reporting.** The fast weights at step $t$ are
   not the model — `slow_params()` is. Reporting fast-iterate loss
   mid-cycle overstates noise by exactly the bounce Lookahead removes.
5. **`lookahead_radam` early steps are plain momentum.** Below the
   $\rho_t>4$ gate there is no adaptivity at all; with a large $\eta$ those
   first steps can diverge before rectification engages.

## Applications

Lookahead is a wrapper, not a base optimiser: pair it with SGD-momentum
(`lookahead_k`, the original recipe) for image training, or RAdam
(`lookahead_radam`) where adaptive steps help. `slow_fast` suits settings
where resetting fast weights mid-run is awkward (e.g. external optimiser
state). It composes with weight averaging philosophically — both filter the
trajectory — but Lookahead does so online with $O(P)$ extra state.

## References

- Zhang, M., Lucas, J., Hinton, G. and Ba, J. (2019). *Lookahead
  Optimizer: $k$ steps forward, 1 step back*. arXiv:1907.08610.
- Liu, L., Jiang, H., He, P., Chen, W., Liu, X., Gao, J. and Han, J.
  (2020). *On the Variance of the Adaptive Learning Rate and Beyond*.
  International Conference on Learning Representations. (RAdam)
- Sutskever, I., Martens, J., Dahl, G. and Hinton, G. (2013). *On the
  Importance of Initialization and Momentum in Deep Learning*. International
  Conference on Machine Learning. (Momentum SGD inner loop.)
