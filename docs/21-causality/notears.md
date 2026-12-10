# NOTEARS

`notears.py` · Causality · Tier 3 · 4 variants

## Intuition

For the empty graph $h = 0$ and for a 2-cycle $h = 1.086$, and on the
linear demo all three linear variants recover the exact edge set
$\{(0,1),(0,2),(1,3),(2,3),(3,4)\}$ with thresholded $h = 0$. The outer
augmented-Lagrangian iterations drive $h$ down
$0.249 \to 0.117 \to \ldots \to 1.5\times10^{-4}$ before thresholding.
The MLP variant recovers all four edges of its nonlinear graph,
$\{(0,1),(0,2),(1,2),(2,3)\}$, at $h = 0$ after thresholding. Acyclicity
stops being a combinatorial constraint and becomes a smooth penalty.

## Variants

| Variant | Parameterisation | Extra step | When to pick it |
|:--|:--|:--|:--|
| `notears` | linear $W$, $x \approx xW$ | thresholding | the base differentiable DAG problem |
| `notears_linear` | linear $W$ | least-squares refit on the selected support | debiased weights on the chosen edges are wanted |
| `notears_mlp` | per-node one-hidden-layer MLPs | group-norm adjacency from first-layer weights | nonlinear mechanisms |
| `dag_constraint` | linear $W$ | reports the outer-iteration $h$ trajectory in `h_history_` | auditing constraint convergence |

## Derivation

Let $W \in \mathbb{R}^{d\times d}$ be a weighted adjacency matrix
($W_{ij}$ the weight $i\to j$, zero diagonal). The trace-exponential
function

$$
h(W) = \mathrm{tr}\!\left(e^{W\circ W}\right) - d
\qquad (1)$$

satisfies $h(W) = 0$ if and only if $W$ is acyclic, where $\circ$ is the
elementwise product: $\mathrm{tr}(e^{W\circ W})$ counts weighted closed
walks, and a DAG has none beyond the $d$ trivial length-zero ones. Its
gradient is

$$
\nabla h(W) = 2\,W \circ \left(e^{W\circ W}\right)^{\top},
\qquad (2)$$

with the diagonal zeroed since self-loops are structurally excluded.
(Derivation: $\mathrm{tr}(e^{A})$ differentiates to $e^{A}$ times the
differential of $A = W\circ W$, giving $2W_{ij}(e^{A})_{ji}$ elementwise.)
The linear NOTEARS problem is

$$
\min_{W}\ \frac{1}{2n}\lVert X - XW\rVert_F^2 + \lambda\lVert W\rVert_1
\quad\text{subject to}\quad h(W) = 0,\ \mathrm{diag}(W)=0,
\qquad (3)$$

solved here by an augmented Lagrangian,

$$
\mathcal{L}(W,\alpha,\rho) = \frac{1}{2n}\lVert X-XW\rVert_F^2 + \lambda\lVert W\rVert_1 + \alpha h(W) + \frac{\rho}{2}h(W)^2,
\qquad (4)$$

with Adam on the inner problem, $\alpha \leftarrow \alpha + \rho h(W)$ and
$\rho \leftarrow 4\rho$ at each outer round. The MLP variant parameterises
each node's regression by a one-hidden-layer network and applies (1) to the
first-layer group-norm matrix $A_{ij}$ (self-inputs masked to zero), with an
$L_1$ penalty on group norms in place of $\lVert W\rVert_1$. After
optimisation, weights below `threshold` are zeroed and a polish step drops
the weakest edge of any residual cycle, so the reported graph is a DAG
exactly, with $h = 0$ at machine precision on the thresholded support.

## Code walkthrough

The matrix exponential is a hand-rolled scaling-and-squaring Taylor series —
numpy has no `expm` in the allowed feature set, and this is the accuracy-critical piece:

```python
    norm = float(np.max(np.sum(np.abs(matrix), axis=1))) if matrix.size else 0.0
    shifts = 0
    if norm > 0.5:
        shifts = int(np.ceil(np.log2(norm / 0.5)))
    scaled = matrix / (2.0**shifts)
    result = np.eye(len(matrix))
    term = np.eye(len(matrix))
    for k in range(1, 60):
        term = term @ scaled / k
        result = result + term
        if float(np.max(np.abs(term))) < 1e-16:
            break
    for _ in range(shifts):
        result = result @ result
    return result
```

The constraint and its gradient are equation (1) and (2) verbatim:

```python
def dag_constraint_value(weights: np.ndarray) -> float:
    """h(W) = tr(exp(W ⊙ W)) - d; zero iff W is acyclic (diag assumed 0)."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("weights must be a square 2-D matrix")
    return float(np.trace(_expm(w * w)) - len(w))
```

The augmented-Lagrangian outer loop updates the multiplier and quadruples
the penalty each round:

```python
            h_val, _grad = _dag_gradient(params["W"])
            self.h_history_.append(float(h_val))
            alpha += rho * h_val
            rho *= 4.0
            if h_val < 1e-10:
                break
        return params["W"]
```

The MLP path masks self-inputs, uses fresh Adam moments with a decaying
learning rate per outer round, and small weight decay (`0.005*theta`,
`0.05*second`) so first-layer group norms stay thresholdable:

```python
            opt = _Adam(params, self.lr * (0.6**outer))
            for _step in range(self.inner_steps):
                theta = params["theta"]
                adjacency = self._mlp_adjacency(theta)
                h_val, grad_h_adj = _dag_gradient(adjacency)
                grads = self._mlp_grads(z, params, adjacency,
                                        grad_h_adj, alpha, rho, h_val)
                opt.step(params, grads)
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| One `_expm` | $O(60\,d^3)$ Taylor terms plus squarings | $O(d^2)$ |
| Linear inner step | $O(nd^2)$ loss gradient plus one `_expm` | $O(nd)$ |
| Linear fit (600 steps × 10 outer) | $O(6000\,(nd^2 + d^3))$ worst case | $O(nd + d^2)$ |
| MLP step | $O(nd^2h)$ backprop plus group-norm constraint | $O(ndh)$ |
| Polish `_make_acyclic` | $O(d^2)$ rounds at $O(d^3)$ reachability | $O(d^2)$ |

The matrix-exponential evaluations inside every Adam step dominate for
moderate $d$; this implementation is scoped to $d \le 10$.

## Failure modes

1. **Equal-variance identifiability is load-bearing.** Linear NOTEARS
   orients correctly here because the demo uses equal error variances
   (0.36) and the linear path centres columns without standardising —
   standardising would rescale the variances and can flip directions.
   With unequal error variances the least-squares objective prefers the
   wrong orientation and $h(W) = 0$ happily certifies it.
2. **Adam, not L-BFGS-B.** The original NOTEARS uses L-BFGS-B; this file
   uses Adam with soft-thresholding heuristics. Convergence is slower and
   less precise (outer $h$ ends at $1.5\times10^{-4}$, not zero), which is
   why the weakest-edge polish exists.
3. **Scale sensitivity.** $h(W)$ and the $L_1$ penalty both scale with the
   units of $X$. Rescaling a column changes the effective penalty per edge
   and can change the selected graph; the MLP path standardises for
   conditioning, the linear path deliberately does not (see 1).
4. **Threshold and penalty interact.** `lam` shrinks weights toward the
   `threshold` cut; the demo's MLP needs a tuned setting
   (`lr=0.05, inner_steps=600, max_outer=8, lam=0.02, threshold=0.35`)
   rather than the defaults. Weak true edges below threshold vanish.
5. **Small-$d$ scope.** $d \le 10$ is enforced, and each Adam step pays a
   full matrix exponential. This is a correctness-first implementation,
   not a scalable structure learner.

## Applications

- **Differentiable DAG learning.** Learning a graph jointly with other
  gradient-trained parameters is NOTEARS' distinctive capability.
- **Nonlinear mechanisms at small $d$.** `notears_mlp` recovers sine and
  quadratic edges that linear scores miss.
- **Constraint auditing.** `dag_constraint` exposes $h(W)$ and its gradient
  for any candidate weighted graph.
- **Refit weights.** `notears_linear`'s support refit gives least-squares
  weights on the selected edges, useful downstream.

## References

- Zheng, X., Aragam, B., Ravikumar, P. K. & Xing, E. P. (2018). DAGs with
  NO TEARS: continuous optimization for structure learning. *Advances in
  Neural Information Processing Systems 31* — the $h(W)$ constraint and
  augmented-Lagrangian formulation.
- Zheng, X. et al. (2020). Learning sparse nonparametric DAGs. *Proceedings
  of AISTATS* — the MLP parameterisation of `notears_mlp`.
- Lachapelle, S. et al. (2020). Gradient-based neural DAG learning.
  *International Conference on Learning Representations* — first-layer
  group-norm acyclicity in neural parameterisations, and its caveats.
