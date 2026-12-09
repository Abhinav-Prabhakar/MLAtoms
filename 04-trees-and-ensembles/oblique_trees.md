# Oblique trees — splits along learned directions

On the demo's diagonal-boundary problem a depth-1-style oblique root already
separates the classes: `random_projection` finds a root direction within
$45.5^\circ$ of the true boundary normal with 2 leaves and test accuracy
0.998, `svm_split` reaches 0.997 with 3 leaves, `linear_split` 0.985 with 6
leaves, and `pca_split` 0.977 with 10 leaves — against the dozens of
axis-aligned leaves CART needs for a staircase. On elongated clusters
`pca_split` trains to accuracy 1.000, and regression on $y = x_0 + x_1$ gives
RMSE 0.293 with 10 leaves. Figures are from the seeded demo in
`oblique_trees.py`.

## Intuition

An axis-aligned split can only cut parallel to a coordinate axis, so a
diagonal boundary costs a staircase of leaves, each approximating a sliver
of the diagonal. An oblique split first projects the node onto a direction
$w$ and then cuts the projection at a threshold: $w^{\top} x \le t$. If $w$ is
chosen well — a discriminant direction, a max-margin direction, a principal
component — one oblique cut does the work of a whole staircase, and every
deeper split inherits the simplification. The price is that the direction
must come from somewhere, and each variant below sources it differently.

## Variants

| Variant | Direction source | Pick it when |
|:--|:--|:--|
| `random_projection` | Random unit vectors ($K$ draws per node) | A cheap baseline; boundaries are dense in direction space |
| `linear_split` | LDA class-vs-rest (classification) or ridge coefficients (regression) | Gaussian-ish classes with a shared covariance |
| `svm_split` | Pegasos subgradient max-margin direction, per class (classification only) | Classes are linearly separable in the node but LDA's assumptions fail |
| `pca_split` | PC1, $\pm$PC2, PC1$\pm$PC2 of the node's covariance | Elongated clusters whose long axis is the discriminating axis |

All four feed the same threshold search: candidate directions are projected,
every midpoint threshold is scored by impurity gain, and the best
$(w, t)$ pair wins the node.

## Derivation

A split is a half-space in the original features. The class-vs-rest LDA
direction — the linear-split source — solves

$$
w = \widehat{\Sigma}^{-1} \left( \hat{\mu}_c - \hat{\mu}_{\neg c} \right), \qquad (1)$$

where $\widehat{\Sigma}$ is the pooled within-class covariance (with `reg`
added to its diagonal) and $\hat{\mu}$ are class means in the node. For
regression `linear_split` uses the ridge direction
$w = (\widehat{\Sigma} + \lambda I)^{-1} \widehat{\Sigma}_{xy}$, the
covariance-weighted gradient direction. The threshold is then chosen exactly
as in CART, by exhaustive midpoint gain search on the scalar projection
$z = w^{\top} x$:

$$
(j^*, t^*) = \mathrm{argmax}_{w \in \mathcal{W},\, t} \left[ I - \frac{n_L}{n} I_L - \frac{n_R}{n} I_R \right] \quad \text{over} \quad z \le t. \qquad (2)$$

The SVM direction is a Pegasos-style subgradient minimisation of
$\frac{1}{2} \lambda \|w\|^2 + \frac{1}{n} \sum_i \max(0, 1 - y_i w^{\top} x_i)$
with $y_i \in \{-1, +1\}$ for one class against the rest, stepped at
$\eta_s = 0.5 / (1 + 0.01 s)^{0.5}$ — a deliberately rescaled schedule
because the raw $1/(\lambda s)$ schedule is unstable for the tiny `reg`
values used here. Random projection draws $w \sim \mathcal{N}(0, I_d)$,
normalised; PCA takes the leading eigenvectors of the node's covariance.

Prediction walks the tree exactly like CART, evaluating $w^{\top} x \le t$
at each internal node.

## Code walkthrough

The threshold search is shared by every variant — `_best_on_projection`
takes a 1-D projection and returns the best threshold and gain by exhaustive
midpoint scan. Variants differ only in the directions handed to it.

```python
        for direction in self._directions(X, y, rng):
            found = self._best_on_projection(X @ direction, y)
            if found is None:
                continue
            thr, gain = found
            if best is None or gain > best[0]:
```

`linear_split` is (1), coded as a regularised linear solve per class:

```python
                mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
                centred = np.vstack([pos - pos.mean(axis=0),
                                     neg - neg.mean(axis=0)])
                cov = centred.T @ centred / max(X.shape[0] - 1, 1)
                cov.flat[:: d + 1] += self.reg
                try:
                    direction = np.linalg.solve(cov, mean_diff)
```

`pca_split` collects its six candidate directions from the leading two
eigenvectors; PC1 alone is the workhorse for elongated clusters.

```python
        pc1 = vecs[:, -1]
        dirs = [pc1, -pc1]
        if d >= 2:
            pc2 = vecs[:, -2]
            combo = pc1 + pc2
            combo2 = pc1 - pc2
            dirs.extend([pc2, -pc2, combo / np.linalg.norm(combo),
                         combo2 / np.linalg.norm(combo2)])
```

The Pegasos update is the one non-obvious line for `svm_split`: shrink
toward zero every step, add the example only when its margin fails,
$\max(0, 1 - y_i w^{\top} x_i) > 0$.

```python
                margin = labels[i] * float(X[i] @ w)
                w *= (1.0 - eta * self.reg)
                if margin < 1.0:
                    w += eta * labels[i] * X[i]
```

## Complexity

Let $K$ be the number of candidate directions per node (random draws, one
per class for LDA/SVM, up to six for PCA), $n$ node rows, $d$ features. Each
direction costs $O(n d)$ to project plus $O(n \log n)$ for the midpoint
scan, so a node costs $O(K n (d + \log n))$ plus direction construction:
$O(n d^2 + d^3)$ for LDA/PCA covariance work, $O(\text{epochs} \cdot n d)$
for SVM. Memory is $O(d)$ per node for the stored direction vectors —
$O(L d)$ over $L$ leaves, versus $O(L)$ scalars for axis-aligned CART, which
is the standing tax on obliqueness.

## Failure modes

1. **Directions from two points.** With very small nodes the LDA covariance
   is the regularised identity and the direction is essentially the mean
   difference of a handful of rows — noise dressed as geometry. Diagnostic:
   deep oblique splits that flip between seeds. Require
   `min_samples_split` well above $d$ for `linear_split`/`svm_split`.
2. **`svm_split` on regression raises — by design, and confusingly late.**
   The max-margin direction needs two classes, so the variant refuses
   regression at fit time. Diagnostic: switching `task` without switching
   variant. Use `linear_split` (ridge direction) for regression instead.
3. **PCA finds spread, not separation.** PC1 points along the longest axis
   even when that axis is irrelevant to the class. Diagnostic: `pca_split`
   root angle near $90^\circ$ from the boundary normal while train accuracy
   still climbs slowly through many leaves. Elongated clusters along the
   class axis are exactly where PCA shines (demo train accuracy 1.000);
   isotropic blobs are where it does not.
4. **Random projection misses in high dimensions.** A random direction's
   alignment with the true normal decays like $1/\sqrt{d}$; at $d = 100$
   the winning cut is barely better than axis-aligned. Diagnostic: test
   accuracy of `random_projection` collapsing to CART's as $d$ grows with
   $K$ fixed. Raise `n_projections` or use a learned direction.

## Applications

Oblique trees are the right tool when the boundary is visibly diagonal —
spectral mixtures, rotated sensors, linear combinations that are physically
meaningful — and when a compact, readable tree matters more than the last
point of accuracy. They are a trap on small nodes (direction estimates are
noise), on axis-aligned truth (the staircase was already optimal), and when
the $O(L d)$ direction storage is unaffordable at scale.

## References

- Murthy, S. K., Kasif, S. and Salzberg, S. (1994), *A System for Induction
  of Oblique Decision Trees*. Journal of Artificial Intelligence Research 2,
  195–218. OC1: the original oblique induction heuristics.
- Rutkowski, L., Jaworski, L., Pietruczuk, L. and Duda, P. (2014),
  *The CART Decision Trees: An Historical Perspective of the Oblique
  Trees*. Information Sciences 272, 225–236. Survey of oblique variants.
- Breiman, L., Friedman, J. H., Olshen, R. A. and Stone, C. J. (1984),
  *Classification and Regression Trees*. Wadsworth. The axis-aligned
  baseline and the LDA-split lineage.
