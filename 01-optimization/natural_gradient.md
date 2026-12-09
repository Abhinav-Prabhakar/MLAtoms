# Natural gradient — preconditioning by Fisher information

Plain gradient descent moves by the gradient; natural gradient moves by
$F^{-1}\nabla f$, where $F$ is the Fisher information — the local metric of
the model's output distributions, not of parameter space. On the demo's
binary logistic regression (reference loss 0.419168) exact NGD converges in
9 iterations with a first step satisfying
$\|F\,\mathrm{step}+\nabla f\|_\infty = 2.78\times10^{-17}$, while the
diagonal method needs the full 60 iterations and at 5 iterations trails NGD
0.4271 to 0.4192. KFAC and EK-FAC sit between: 53 and 44 iterations.

| Variant | Iterations to optimum | Demo loss gap |
|:--|:--|:--|
| `ngd` | 9 | $0$ |
| `tnt` | 9 | $0$ |
| `ekfac` | 44 | $0$ |
| `kfac` | 53 | $0$ |
| `fisher_diag` | 60 (limit) | $3.83\times10^{-15}$ |

## Intuition

### Geometry belongs to the distribution

Parameters that produce nearly identical predictive distributions are
effectively close, however far apart they look in weight space. The Fisher
matrix measures exactly that closeness: $\tfrac12\Delta^{\top}F\Delta$ is,
to second order, the KL divergence between the model at $w$ and at
$w+\Delta$. Preconditioning by $F^{-1}$ therefore makes the step
reparameterisation-invariant — rescale a parameter and the update rescales
with it, leaving the distribution trajectory unchanged.

### Approximations trade structure for speed

Exact $F$ is $d\times d$ and must be factorised. `fisher_diag` keeps only
its diagonal (Adam-like, but the curvature is Fisher, not squared gradient).
KFAC approximates $F$ by a Kronecker product of an input covariance and a
scalar expected second-derivative factor for this problem; EK-FAC keeps
KFAC's eigenvectors but re-estimates each eigenvalue directly. `tnt` here
is trust-region NGD: the exact natural step, rescaled so its KL size
$\tfrac12\Delta^{\top}F\Delta$ fits a radius — an interpretation stated
here rather than a separate literature method.

## Variants

| Variant | Preconditioner | Cost driver |
|:--|:--|:--|
| `ngd` | exact $F$ solve | $O(d^3)$ factor |
| `fisher_diag` | $\mathrm{diag}(F)$ | $O(d)$ |
| `kfac` | $\bar\omega\,\mathbb{E}[xx^{\top}]$ | $O(d^3)$ eig. |
| `ekfac` | KFAC eig. + true eigvals | $O(nd)$ re-estimate |
| `tnt` | exact $F$, KL-capped step | $O(d^3)$ factor |

## Derivation

### Fisher for logistic regression

With $p_i=\sigma(x_i^{\top}w)$ and weights $\omega_i=p_i(1-p_i)$,

$$
F=\frac1n X^{\top}\mathrm{diag}(\omega)X,
\qquad \nabla f=\frac1n X^{\top}(p-y).
\qquad (1)$$

The natural step solves $F\,\Delta=-\nabla f$ — the demo's residual
$2.78\times10^{-17}$ is this identity at $w=0$, where $\omega_i=1/4$.
Damping adds $\lambda I$ to $F$ (resp. eigenvalues) throughout.

### Kronecker approximation

KFAC replaces (1) by (expected outer factor) $\otimes$ (scalar factor):

$$
F\approx \bar\omega\cdot \frac{X^{\top}X}{n},
\qquad \bar\omega=\mathbb{E}[\omega_i],
\qquad (2)$$

solved in the eigenbasis of $X^{\top}X/n$. EK-FAC instead estimates each
eigenvalue directly,

$$
\hat\lambda_j=\mathbb{E}\left[\omega_i(x_i\cdot q_j)^2\right],
\qquad (3)$$

with $q_j$ the KFAC eigenvectors — (2) is (3) with $\omega_i$ replaced by
its mean, which is why EK-FAC (44 iterations) beats KFAC (53) here.

### Trust-region cap

For `tnt`, if $\tfrac12\Delta^{\top}F\Delta>r^2$ the step is rescaled by
$\sqrt{r^2/(\tfrac12\Delta^{\top}F\Delta)}$. On the demo's first step the
unconstrained value is 0.2069; with $r=0.3$ the capped value is exactly
0.0900.

## Code walkthrough

Exact, diagonal and KFAC share one Fisher computation:

```python
        weights = probs * (1.0 - probs)
        fisher = (X.T * weights) @ X / n
        if variant == "ngd":
            step = np.linalg.solve(fisher + damping * np.eye(dim), grad)
            update = -lr * step
        elif variant == "fisher_diag":
            diag = np.diag(fisher).copy()
            update = -lr * grad / (diag + damping)
```

EK-FAC differs from KFAC only in the denominator — the re-estimated diagonal
in the eigenbasis:

```python
            projected = X @ vectors
            fisher_diag_eig = (
                np.mean(weights[:, None] * projected * projected, axis=0)
            )
            rotated = vectors.T @ grad
            denom = fisher_diag_eig + damping
            update = -lr * (vectors @ (rotated / denom))
```

The trust-region cap is three lines; note it uses the *undamped* $F$ for the
KL measure, since KL is a property of the model, not of the solver:

```python
            kl_half = 0.5 * float(update @ fisher @ update)
            limit = trust_radius * trust_radius
            if kl_half > limit:
                update = update * np.sqrt(limit / kl_half)
```

## Complexity

$n$ samples, $d$ features, $T$ iterations. `ngd`/`tnt`: $O(nd^2+d^3)$ per
iteration. `fisher_diag`: $O(nd^2)$ to form $F$ (diagonal only needs $O(nd)$
if computed directly). `kfac`/`ekfac`: $O(nd^2+d^3)$ for the Gram
eigendecomposition plus $O(nd)$ for EK-FAC's re-estimation. All run in
milliseconds at demo scale; the $O(d^3)$ terms are the production barrier.

| Variant | Per iteration | Memory |
|:--|:--|:--|
| `ngd` / `tnt` | $O(nd^2+d^3)$ | $O(d^2)$ |
| `fisher_diag` | $O(nd)$ diag. | $O(d)$ |
| `kfac` / `ekfac` | $O(nd^2+d^3)$ | $O(d^2)$ |

## Failure modes

1. **Singular Fisher.** $F$ is singular when features are collinear or
   $d>n$; damping $\lambda I$ is load-bearing, not cosmetic. Undamped `ngd`
   on rank-deficient data raises or explodes — the demo's $\lambda=10^{-3}$
   default is the safe setting.
2. **Diagonal discards the correlations that matter.** `fisher_diag` needs
   60 iterations where NGD needs 9, and a smaller $\eta$ (0.5 here) for
   stability. It is Adam with correct curvature units, not a substitute for
   full NGD on correlated features.
3. **KFAC's factorisation is an approximation.** (2) assumes inputs and
   per-sample weights are independent; for calibrated logistic regression
   it is near-exact (weights independent of direction), but for deep nets
   the Kronecker factors are approximations whose error is hard to bound.
4. **Trust radius is in KL units.** $r=0.3$ caps
   $\tfrac12\Delta^{\top}F\Delta$ at 0.09, a distribution-space radius.
   Translating intuition from Euclidean trust regions ($\|\Delta\|$) to KL
   radii misjudges step sizes by the Fisher's eigenvalue spread.
5. **Exact NGD still needs a step rule.** With $\eta=1$ NGD is Newton on
   this problem (logistic loss is convex, $F$ is its Hessian-like matrix);
   on non-convex deep losses $F^{-1}\nabla f$ at unit step overshoots —
   damping and $\eta<1$ are the usual repairs.

## Applications

Natural gradient is the principled method behind K-FAC/EK-FAC optimisers
for neural networks, Fisher preconditioning in variational inference, and
trust-region policy methods in RL (the KL radius in `tnt` is the same
object). `fisher_diag` is the cheap baseline. For convex GLMs, plain Newton
(second_order.py) is usually simpler; NGD earns its keep when the objective
is a log-likelihood and reparameterisation invariance matters.

## References

- Amari, S.-i. (1998). *Natural Gradient Works Efficiently in Learning*.
  Neural Computation.
- Martens, J. and Grosse, R. (2015). *Optimizing Neural Networks with
  Kronecker-factored Approximate Curvature*. International Conference on
  Machine Learning.
- George, T., Laurent, C., Bardenet, R., Franchi, G. and Erzograkhmanov,
  M. (2018). *Fast Approximate Natural Gradient Descent Based on
  Kronecker-Factored Eigenvector Pairs*. International Conference on
  Artificial Intelligence and Statistics. (EK-FAC)
- Martens, J. (2020). *New insights and perspectives on the natural
  gradient method*. Journal of Machine Learning Research.
