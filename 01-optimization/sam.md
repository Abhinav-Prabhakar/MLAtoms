# SAM — sharpness-aware minimisation: ascend, then descend at the peak

SAM seeks flat minima by descending not at the current point but at the
worst point in a ball of radius $\rho$ around it: ascend along the gradient
to find that peak, restore, then step using the gradient there. The demo
asserts the ascent has norm exactly $\rho$ (0.0500), ASAM's perturbation is
proportional to $|w|^2g$ ($[0.194, 0.0121]$ on the test vector), GSAM removes
the parallel gradient component exactly ($[2,3]\to[0,3]$), and LookSAM
perturbs only 4 times in 20 steps at period 5. All five variants train the
demo logistic regression to 0.815 accuracy (loss 0.4159); GSAM needs the
damped parallel removal ($\alpha=0.5$) to converge there at all.

| Variant | Demo accuracy | Perturbation |
|:--|:--|:--|
| `sam` | 0.815 | global norm $\rho$ |
| `asan` | 0.815 | scaled by $\|w\|$ |
| `friendly_sam` | 0.815 | per-tensor norm $\rho$ |
| `gsam` | 0.815 | global + projected descent |
| `look_sam` | 0.815 | every `period` steps |

## Intuition

### Measure sharpness by ascent

A sharp minimum punishes small parameter errors; a flat one forgives them.
SAM operationalises "flat" as: the loss increase within a $\rho$-ball around
$w$ should be small, so it minimises that worst-case increase directly.
The inner maximisation is approximated by one normalised gradient step —
cheap, and exact for the linearised objective. The descent gradient is then
evaluated at the peak, which penalises directions in which the loss rises
quickly.

### Variants fix SAM's rough edges

ASAM scales the ascent by $|w|$ so the ball is scale-invariant (relative,
not absolute, perturbations). Friendly SAM normalises per tensor so no
single tensor's large gradient dominates the whole perturbation. GSAM
removes the component of the descent gradient parallel to the ascent,
targeting sharpness reduction without fighting the descent direction.
LookSAM simply skips most ascents, trading a little sharpness control for
much less compute.

## Variants

| Variant | Ascent $\epsilon$ | Descent gradient | Extra knob |
|:--|:--|:--|:--|
| `sam` | $\rho g/\|g\|$ global | at peak | — |
| `asan` | $\rho(\|w\|+\varepsilon)^2g$ normed | at peak | $\varepsilon$ guard |
| `friendly_sam` | $\rho g/\|g\|$ per tensor | at peak | — |
| `gsam` | as `sam` | parallel part removed | `gsam_alpha` |
| `look_sam` | as `sam`, every $k$-th | at peak / plain | `period` |

The API is two calls: `perturb(grads)` ascends in place, then `step(grads)`
restores and descends with gradients evaluated at the perturbed point.

## Derivation

### The SAM objective

$$
\min_w\ \max_{\|\epsilon\|\le\rho}\ f(w+\epsilon),
\qquad \epsilon^*=\rho\frac{\nabla f(w)}{\|\nabla f(w)\|}.
\qquad (1)$$

The maximiser is the linearised solution; SAM then descends with
$\nabla f(w+\epsilon^*)$ (restoring $w$ first). The demo's first check is
$\|\epsilon^*\|=\rho$ exactly, direction $g/\|g\|$.

### ASAM scaling

ASAM measures the ball relative to parameter scale $T(w)=|w|$:

$$
\epsilon=\rho\,\frac{T(w)^2\odot g}{\|T(w)\odot g\|},
\qquad (2)$$

elementwise, which is why the demo's $\epsilon_i/(|w_i|^2g_i)$ is constant
($[0.194, 0.0121]$ at $w=[2,0.5]$, $g=[1,1]$, $\rho=0.1$).

### GSAM projection

With ascent direction $\hat\epsilon=\epsilon/\|\epsilon\|$ and peak gradient
$g_p$, GSAM descends with the parallel component damped by $\alpha$:

$$
g_{\mathrm{eff}}=g_p-\alpha\,(g_p\cdot\hat\epsilon)\hat\epsilon.
\qquad (3)$$

At $\alpha=1$ the parallel component vanishes ($[2,3]\to[0,3]$ in the demo);
$\alpha=0.5$ is what converges on the demo logistic problem, while
$\alpha=1$ stalls at 0.61 accuracy — full removal can erase the signal.

## Code walkthrough

ASAM's two $|w|$ factors (one in the norm, one in the step) are the whole
scale-invariance trick; dropping either silently degrades it to SAM:

```python
        if self.variant == "asan":
            scaled = [
                (np.abs(p) + self.eps) * g
                for p, g in zip(self.params, converted, strict=True)
            ]
            norm = np.sqrt(sum(float(np.sum(s * s)) for s in scaled))
            denom = norm if norm > self.eps else 1.0
            for p, s in zip(self.params, scaled, strict=True):
                eps_list.append(self.rho * ((np.abs(p) + self.eps) * s) / denom)
```

LookSAM's gate is a single modulo check; off-steps record `None`
perturbations and descend with gradients at the current point:

```python
        if self.variant == "look_sam" and (self._calls - 1) % self.period != 0:
            self.perturbations_ = None
            return
```

GSAM's projection happens in flattened space, then is split back:

```python
                direction = eps_flat / eps_norm
                grad_flat = np.concatenate([g.ravel() for g in converted])
                parallel = float(grad_flat @ direction)
                adjusted = grad_flat - self.gsam_alpha * parallel * direction
```

## Complexity

SAM costs two gradient evaluations per step (at $w$ and at $w+\epsilon^*$)
plus $O(P)$ ascent bookkeeping — roughly $2\times$ plain SGD. LookSAM
amortises the second evaluation to every `period`-th step. State is one
momentum buffer, $O(P)$, same as SGD-momentum. ASAM/Friendly add only norm
reductions.

| Variant | Grad evals / step | State |
|:--|:--|:--|
| `sam` / `asan` / `gsam` | 2 | $O(P)$ |
| `friendly_sam` | 2 | $O(P)$ |
| `look_sam` | $1+1/\mathrm{period}$ avg. | $O(P)$ |

## Failure modes

1. **Flatness is not generalisation, automatically.** SAM optimises
   worst-case loss in a $\rho$-ball; whether that geometry tracks test
   error depends on $\rho$ and reparameterisation. Flatness can be changed
   by reparameterising without changing the function, so SAM's benefit is
   empirical, not a theorem.
2. **$\rho$ too large destabilises.** The ascent leaves the region where
   the linearisation (1) is valid; the peak gradient then points somewhere
   unrelated to local sharpness and training oscillates. $\rho$ is tuned
   per problem (0.05–0.5 typical), not derived.
3. **GSAM at $\alpha=1$ can stall.** Removing the parallel component
   entirely deletes part of the descent signal; on the demo it reaches
   only 0.61 accuracy where $\alpha=0.5$ reaches 0.815. Treat $\alpha$ as
   a damping knob, not a projection to apply blindly.
4. **`friendly_sam` here is the per-tensor simplification.** Normalising
   each tensor's ascent to norm $\rho$ is this file's faithful core of
   Friendly SAM's anti-domination idea; the paper's full treatment couples
   the perturbation to the sharpness objective differently. Expect
   different constants from a production implementation.
5. **Double perturbation is a caller error.** `perturb` twice without
   `step` raises `RuntimeError` by design — silently compounding ascents
   would corrupt the restore in `step`.

## Applications

SAM's niche is fine-tuning and final-phase training where flatness buys
robustness to distribution shift and label noise, at $2\times$ step cost.
ASAM is the version of choice for scale-invariant architectures (normalised
networks). LookSAM is the efficiency variant when the $2\times$ cost is
unacceptable. None replace a good base optimiser — SAM wraps SGD-momentum
here (Adam-style bases compose the same way in practice).

## References

- Foret, P., Kleiner, A., Mobahi, H. and Neyshabur, B. (2021).
  *Sharpness-Aware Minimization for Efficiently Improving Robustness*.
  International Conference on Machine Learning.
- Kwon, J., Kim, J., Park, H. and Shin, J. (2021). *Adaptive
  Sharpness-Aware Minimization for Scale-Invariant Optimization of Deep
  Neural Networks*. arXiv:2102.11605. (ASAM)
- Dinh, L., Pascanu, R., Bengio, S. and Bengio, Y. (2017). *Sharp Minima
  Can Generalize For Deep Nets*. International Conference on Machine
  Learning. (The reparameterisation caution.)
