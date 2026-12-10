# xRFM — AGOP-guided feature learning with kernel leaves

On data with signal $1.5x_0x_1+x_0^2-0.5x_1$ in $x_0,x_1$ only
($x_2,\dots,x_4$ pure noise; mean-predictor MSE 3.881, linear ridge
3.745), the four variants score:

| Variant | Test MSE | AGOP steps |
|:--|--:|--:|
| `xrfm` | 0.489 | 2 + per-leaf |
| `agop` | 0.616 | 1 |
| `feature_learning` | 0.662 | 4 |
| `kernel_leaves` | 1.341 | 0 |

Feature learning earns its keep: iterating the average-gradient
outer product (AGOP) update lifts the learned metric's relevant
diagonal to 2.042 against 0.305 for noise features — the kernel
learns to ignore $x_2,\dots,x_4$ — and the tree variant's median
split along the top AGOP eigenvector divides the 500 training rows
exactly 250/250.

## Intuition

A recursive feature machine alternates fitting a kernel predictor
with updating the kernel's metric from the predictor's own gradient
geometry: directions the fitted function actually varies along get
stretched, irrelevant ones shrink. xRFM adds a tree on top — split
once along the dominant learned direction, then learn a separate
metric and kernel leaf on each side — so feature learning happens
locally, where the function is simpler. At toy scale the recursion
is exactly these two levels: global AGOP, median split, per-leaf
AGOP.

## Variants

| Variant | What changes | When it is the right tool |
|:--|:--|:--|
| `kernel_leaves` | one RBF kernel leaf, identity metric | baseline isolating feature learning |
| `agop` | single AGOP update, then refit | does one update already help? |
| `feature_learning` | `n_iter` (4) AGOP updates | global metric learning, no tree |
| `xrfm` | global AGOP, median split, per-leaf learning | heterogeneous regions favour different metrics |

## Derivation

### Kernel leaf

With Mahalanobis metric $M$ (positive semidefinite) and bandwidth
$\gamma$,

$$
K_M(x,x')=\exp\!\left(-\gamma\,(x-x')^{\top}M(x-x')\right),\qquad
(K+n\lambda I)\,\alpha=y-\bar{y},
\qquad (1)$$

solved exactly for coefficients $\alpha$ per leaf.

### AGOP metric update

For gradients $g_i=\nabla_x f(x_i)$ of the current predictor,

$$
A=\frac{1}{n}\sum_i g_i g_i^{\top},\qquad
M\leftarrow(1-\rho)I+\rho\,\frac{d}{\mathrm{tr}(A)}\,A,
\qquad (2)$$

with damping $\rho=0.7$: the trace-normalised AGOP is blended with
the identity so the metric stays well conditioned. Kernel gradients
are available in closed form, so (2) needs no autodifferentiation.

### AGOP-guided split

The top eigenvector $v$ of $A$ is the direction of greatest learned
variation; the tree splits at the median of $v^{\top}x$:

$$
\mathrm{split:}\quad v^{\top}x\le\mathrm{median}(v^{\top}X_{\mathrm{train}}).
\qquad (3)$$

Each side then runs its own recursion (2) for `n_iter` steps.

## Code walkthrough

### Kernel under the learned metric

```python
    root = _sqrtm_psd(metric)
    za = a @ root
    zb = b @ root
```

Mahalanobis distance via the metric square root: $x^{\top}Mx$ becomes
$\|M^{1/2}x\|^2$, an ordinary Euclidean distance after rotation.

### AGOP from closed-form kernel gradients

```python
    grads = -2.0 * gamma * (metric @ (row_sum[:, None] * xs - moment).T).T
    return (grads.T @ grads) / xs.shape[0]
```

The gradient of (1) at every training point, outer-product averaged
— equation (2) before damping.

### Median split along the top eigenvector

```python
        values, vectors = np.linalg.eigh(0.5 * (agop + agop.T))
        direction = vectors[:, int(np.argmax(values))]
        proj = xs @ direction
        threshold = float(np.median(proj))
```

Equation (3): the split direction is read off the learned metric,
not searched greedily, which is the distinctive xRFM choice.

## Complexity

With $n$ rows, $d$ features, $L$ leaves and $I$ AGOP iterations:
each kernel fit is $O(n^2d+n^3)$ (Gram matrix plus exact solve), each
AGOP update $O(n^2d)$, so `feature_learning` costs
$O(I(n^2d+n^3))$ and `xrfm` adds a split plus two half-size leaves.
At $n=500$, $d=5$ the whole demo runs in seconds; the cubic term is
why production xRFM needs Nyström or random-feature approximations
at real scale, neither of which is implemented here.

## Failure modes

1. **Exact solves do not scale.** $(K+n\lambda I)\alpha=y$ is
   $O(n^3)$; this toy implementation is honest about that limit and
   will not fit large tables. Production xRFM subsamples landmarks.
2. **One split level only.** The verified xRFM recurses its tree;
   here there is a single median split with two leaves. Deeper trees
   need a stopping rule and per-node sample budgets, omitted for
   tractability.
3. **Degenerate splits are refused.** If either side would hold
   fewer than 20 rows, `fit` raises and directs the user to
   `feature_learning`; a median split on a skewed projection can
   still produce a near-empty leaf in spirit if not in count.
4. **AGOP can chase noise.** Early iterations fit whatever the
   identity-metric kernel already believes; with uninformative
   features the metric can amplify spurious directions. Damping
   $\rho$ and few iterations are the safeguards used here.
5. **Bandwidth is fixed, not learned.** $\gamma=0.1$ throughout;
   interacting it with the learned metric's scale matters at real
   scale and is left as a tuning burden.

## Applications

RFM-style feature learning suits smooth tabular functions with
irrelevant or redundant features, where trees waste splits and MLPs
overfit: the kernel's metric does feature selection continuously.
The tree variant fits functions whose relevant directions rotate
across regions. It is a poor fit for discontinuous, axis-aligned
structure (boosted trees' home ground) and for $n$ beyond the exact
-solve regime without approximation.

## References

- Beaglehole, D., Holzmüller, D., Radhakrishnan, A. and Belkin, M.
  (2025), *xRFM: accurate, scalable, and interpretable feature
  learning models for tabular data*. arXiv:2508.10053. The AGOP
  tree in (3).
- Radhakrishnan, A., Beaglehole, D., Rakesh, P. and Belkin, M.
  (2024), *Mechanism of feature learning in deep neural networks
  and kernel machines*. ICML. AGOP and feature-learning dynamics
  behind (2).
- Holzmüller, D. and Grinsztajn, L. (2024), *A better inductive
  bias for feature learning in kernel methods*. arXiv. RFM
  foundations for the kernel leaf in (1).
