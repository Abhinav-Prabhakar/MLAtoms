# Mean shift

`mean_shift.py` · Clustering · Tier 2 · 4 variants

## Intuition

On the demo's three blobs all four variants score ARI 1.000 with
exactly three clusters. The flat kernel (bandwidth 1.2) converges in a
mean of 4.3 iterations. Mean shift climbs a kernel density estimate
(KDE) to its modes: every point repeatedly replaces itself by the
weighted mean of its neighbours, points landing on the same mode form
a cluster, and the cluster count is discovered rather than prescribed.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `flat` | uniform kernel inside `bandwidth` | one clear scale, crisp modes |
| `gaussian` | Gaussian weights over all points | smooth KDE, differentiable modes |
| `adaptive_bandwidth` | $h(x)$ from $k$-th neighbour | differing densities |
| `merge` | Gaussian run + mode merging | over-segmented KDE modes |

`merge` merges modes closer than `merge_tolerance` after the Gaussian
run; the demo asserts the surviving modes are pairwise farther apart
than the tolerance (observed minimum gap 4.98 against tolerance 1.2).

## Derivation

With kernel $K$ and bandwidth $h$, the KDE and its gradient ascent can
be rewritten as a fixed-point iteration. For a Gaussian kernel the
mean-shift vector is

$$
m(x) = \frac{\sum_i K_h(x_i - x)\, x_i}{\sum_i K_h(x_i - x)} - x \qquad (1)$$

so the update $x \leftarrow x + m(x)$ is exactly a weighted mean with
weights $K_h$. For the flat kernel the weights are 1 inside radius
$h$ and 0 outside:

$$
m(x) = \frac{1}{|\{i: \|x_i - x\| \le h\}|} \sum_{i:\, \|x_i-x\| \le h} x_i - x
\qquad (2)$$

A converged point satisfies $m(x) = 0$: it is a fixed point of the
weighted mean and a stationary point of the KDE. The demo asserts this
directly for `gaussian` — recomputing the weighted mean at each
reported mode moves it by less than 0.05. For `adaptive_bandwidth`,
$h$ is recomputed at the current position each step as the
`n_neighbors`-th neighbour distance times a multiplier (1.5 in the
demo, median width 0.424), so dense regions climb with narrow kernels
and sparse regions with wide ones. A fixed per-point width frozen at
the start point fails this: trajectories stall on the periphery of
their own blob.

## Code walkthrough

Bandwidth estimation is the shared front end:

```python
        kth = np.sqrt(np.partition(d2, k, axis=1)[:, k])
        kth = np.maximum(kth, EPS)
        if self.variant == "adaptive_bandwidth":
            scale = 1.0 if self.bandwidth is None else self.bandwidth
            return kth * scale
```

`np.partition` extracts the $k$-th neighbour distance without a full
sort. For the fixed variants the estimate collapses to the median
$k$-th distance over the data, which is the bandwidth when `bandwidth`
is `None`.

The trajectory loop recomputes adaptive widths at the current
position — the line that makes the variant work:

```python
        for _ in range(self.max_iter):
            if self.variant == "adaptive_bandwidth":
                widths = self._bandwidths(X, current)
            d2 = _sq_dists(current, X)
```

Both kernels then share the weighted-mean step; the flat branch masks
to the ball of radius `widths`, the Gaussian branch exponentiates
$-d^2/(2h^2)$. Convergence is tracked per trajectory: a point stops
updating once its shift falls below `tol`, and the demo requires
`converged_fraction_ > 0.9`.

Mode grouping is greedy in order of first appearance:

```python
        for i, point in enumerate(final):
            found = -1
            for j, centre in enumerate(centres):
                if float(np.linalg.norm(point - centre)) <= radius:
                    found = j
                    break
```

Non-merge variants group converged points within a quarter of the
median bandwidth; `merge` first groups at `merge_tolerance` and then
repeatedly fuses mode pairs within that radius, replacing them by the
mean of their converged points.

## Complexity

Each iteration is $O(n^2 d)$ in the dense form used here ($n$
trajectories against $n$ data points), times the iteration count
(4.3 on average in the demo), plus $O(n^2)$ for the distance block.
Memory is $O(n^2)$. The flat kernel can use neighbour lists to reach
$O(n \log n)$ per iteration, but the demo scale does not need it.

## Failure modes

1. **Bandwidth is the model.** Too small a bandwidth fragments one
   blob into many modes (the demo's adaptive run at multiplier 1.0
   without recomputation gave 71 clusters on the flat kernel at the
   estimated width 0.387); too large merges distinct clusters. There
   is no internal criterion that fixes this — plot the KDE or sweep
   the bandwidth.
2. **Rings split into arcs.** On a ring-plus-centre demo the Gaussian
   reading scores ARI 0.385 with five clusters: the ring legitimately
   has several local modes along its arc. The centre blob keeps a
   pure cluster (share 1.00, no ring points inside it), but ARI
   punishes the arc splitting. Mean shift finds modes, not shapes.
3. **Adaptive widths can wander.** Recomputing $h(x)$ each step lets a
   trajectory in empty space take enormous steps; the `tol` stop and
   `max_iter` cap are the only guards, and `converged_fraction_` is
   the diagnostic to watch.

## Applications

- **Mode finding in 2-D and 3-D scatter.** Colour and position modes
  in image segmentation (the original Comaniciu–Meer use), tracking
  windows, and motion-segmentation seeds.
- **Unknown cluster count.** When $k$ is genuinely unknown and the
  clusters are blobs around density peaks, mean shift discovers $k$.
- **Choosing between densities.** `adaptive_bandwidth` is the variant
  to reach for when a dense core and a diffuse halo must coexist in
  the same fit.

## References

- Comaniciu & Meer, *Mean Shift: A Robust Approach Toward Feature
  Space Analysis*, 2002, IEEE TPAMI — the gradient-ascent-on-KDE view
  and the image-segmentation applications.
- Fukunaga & Hostetler, *The Estimation of the Gradient of a Density
  Function, with Applications in Pattern Recognition*, 1975, IEEE
  Transactions on Information Theory — the original mean-shift
  estimator.
- Shen et al., *Mean Shift Tracking with Adaptive Residue pursuing*,
  2004 (in *Computer Vision and Pattern Recognition* workshops) — a
  practical survey of bandwidth choices.
