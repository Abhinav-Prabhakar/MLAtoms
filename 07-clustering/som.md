# Self-organising map

`som.py` · Clustering · Tier 2 · 5 variants

## Intuition

On three collinear blobs a $1 \times 3$ map recovers the classes
exactly under all three training variants (ARI 1.000; quantisation
error 0.786 online, 0.712 batch), the target-shape growing variant
reaches that shape in exactly 2 insertions, and the error-driven
`gsom` variant does the same in 2 insertions at threshold 75 — while
staying $1 \times 1$ at threshold $10^9$. A Kohonen map places prototype
vectors on a small grid; each input pulls its best-matching unit (BMU)
and the BMU's grid neighbours toward itself, with a neighbourhood
weight that shrinks over training. Nearby inputs win nearby units, so
the trained grid is a topology-preserving sketch of the data.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `kohonen` | online, decaying $\alpha$, $\sigma$ | streaming, drifting data |
| `batch_som` | synchronous weighted-mean updates | reproducible, parallel fits |
| `growing_som` | 1x1 grid grown to target shape | unknown map size |
| `gsom` | error-threshold growth, shape emerges | map size from data |
| `u_matrix` | batch training + neighbour-distance map | visual cluster boundaries |

`growing_som` here is a simplified growing-grid scheme (insert a row
or column at the highest-error unit, interpolated neighbours, short
batch training between growths), not Fritzke's full growing neural
gas or GHSOM machinery. `gsom` is a teaching form of Alahakoon et
al.'s GSOM: per-unit errors accumulate during online epochs and a
row/column is inserted when the worst exceeds `growth_threshold`;
full-line insertion and epoch-level checks replace the original's
per-presentation boundary growth.

## Derivation

For input $x$ the BMU is the nearest prototype:

$$
b(x) = \arg\min_u \|x - w_u\| \qquad (1)$$

and the online update moves every unit toward $x$, weighted by a
Gaussian over grid distance, with decaying learning rate $\alpha(t)$
and neighbourhood radius $\sigma(t)$:

$$
w_u \leftarrow w_u + \alpha(t)\, h_{b,u}(t)\, (x - w_u),
\qquad h_{b,u} = \exp\left(-\frac{\|r_b - r_u\|^2}{2\sigma(t)^2}\right) \qquad (2)$$

The batch update sets each prototype to the neighbourhood-weighted
mean of all inputs whose BMU it influences:

$$
w_u = \frac{\sum_i h_{b_i,u}\, x_i}{\sum_i h_{b_i,u}} \qquad (3)$$

which needs no learning rate. GSOM additionally accumulates a
per-unit quantisation error $e_u$ over each online epoch, each
presentation adding its BMU distance at that moment:

$$
e_u \leftarrow e_u + \sum_{i:\,b(x_i)=u} \|x_i - w_u\| \qquad (4)$$

and inserts a row or column next to the worst unit once
$\max_u e_u$ exceeds the growth threshold; the inserted line and its
flanks share the flanks' mean error. The U-matrix reports, per unit,
the mean distance to its grid neighbours:

$$
U(u) = \frac{1}{|\mathcal{N}(u)|} \sum_{v \in \mathcal{N}(u)} \|w_u - w_v\| \qquad (5)$$

so high ridges in (5) mark sparsely populated boundaries between
clusters on the map (demo range 0.85–2.76 on a $3 \times 3$ map).

## Code walkthrough

The online loop is (2) with exponential decays for both schedules:

```python
                sigma = self._decay(step, total_steps, sigma0, 0.5)
                alpha = self._decay(step, total_steps, self.learning_rate, 0.05)
                bmu = int(np.argmin(((flat - X[i]) ** 2).sum(axis=1)))
                d2_grid = ((coords - coords[bmu]) ** 2).sum(axis=1)
                h = np.exp(-d2_grid / (2.0 * sigma ** 2))
                flat += (alpha * h)[:, None] * (X[i] - flat)
```

Decaying $\sigma$ to 0.5 (not 0) keeps the terminal map smooth rather
than collapsing onto a Voronoi tessellation; decaying $\alpha$ to
0.05 keeps late samples from undoing the organisation.

The batch step is (3) as one matrix product:

```python
            bmu = self._bfind_bmu(X, flat)
            kernel = np.exp(-grid_d2[bmu] / (2.0 * sigma ** 2))
            totals = kernel.sum(axis=0)
            updated = (kernel.T @ X) / np.maximum(totals, EPS)[:, None]
```

`kernel[i, u]` is $h_{b_i,u}$, so `kernel.T @ X` accumulates (3)'s
numerator for every unit at once. Units receiving no weight keep
their previous prototype (`updated[empty] = flat[empty]`) instead of
becoming NaN from $0/0$ — the line a naive batch SOM gets wrong.

Growth inserts at the highest accumulated BMU error:

```python
        errors = np.zeros(rows * cols)
        dists = np.linalg.norm(X - flat[bmu], axis=1)
        np.add.at(errors, bmu, dists)
        worst = int(np.argmax(errors))
```

and the new row/column is the average of its two flanking units plus
small jitter, after which batch training resumes.

GSOM's growth trigger is the accumulated error from (4), checked
once per epoch:

```python
            if float(errors.max()) <= threshold:
                break
            if rows >= target_r and cols >= target_c:
                break
            weights, errors, rows, cols = self._gsom_insert(
                weights, errors, rows, cols, X, rng
            )
```

`grid_shape` appears here only as a cap, never as a target: with the
threshold at $10^9$ the same call stays $1 \times 1$, which the demo
asserts. `_gsom_insert` picks the insertion direction from the worst
unit's highest-error neighbour and resets the worst unit, that
neighbour and the new line to their mean error — without that
redistribution the same unit regrows every epoch.

## Complexity

Online: $O(\text{epochs} \cdot n \cdot U d)$ with $U$ units (BMU search
dominates). Batch: $O(\text{epochs} \cdot (nUd + nU))$ for BMU plus
the kernel accumulation. Memory is $O(Ud + nU)$ working space. The
grid is the compression: $U \ll n$ in any sensible use. GSOM pays the
online cost per epoch plus $O(Ud)$ per insertion, for at most
`n_iter` epochs; its final $U$ is set by the threshold, not chosen.

## Failure modes

1. **Topology defects.** Folds and twists — neighbouring grid units
   mapping to distant data regions — are the classic SOM failure;
   the U-matrix exposes them as ridges inside what should be one
   cluster. Longer initial $\sigma$ (ordering phase) prevents most
   folds; the demo's short runs avoid them only because the blobs lie
   on a line.
2. **Map size is a modelling choice.** Too few units merge distinct
   classes; too many make `labels_` (BMU indices) fragment one class
   across many units. SOMs are quantisers first and clusterers second.
3. **Scale sensitivity.** Distances are Euclidean in raw features; a
   feature in the thousands dominates the BMU search. Standardise
   before fitting, as with k-means.
4. **Two growth rules, two failure axes.** `growing_som` stops at the
   requested shape by construction. `gsom` stops when the worst
   accumulated error falls below `growth_threshold`, so a threshold
   that is too small grows to the cap (on the demo blobs a $(3,3)$
   cap reaches ARI 0.702 where the $(1,3)$ cap is exact) and one that
   is too large never grows at all. The threshold inherits the data's
   scale: the default ties it to 5% of the total distance from the
   points to their centroid, and rescaling features rescales growth.

## Applications

- **Visualisation of high-dimensional data.** The U-matrix and
  component planes remain the standard way to eyeball cluster
  structure in moderate dimensions.
- **Vector quantisation.** SOM codebooks initialise or replace
  k-means codebooks where neighbourhood smoothness matters.
- **Non-stationary streams.** The online variant tracks drifting
  distributions because $\alpha$ never reaches zero.

## References

- Kohonen, *Self-Organized Formation of Topologically Correct
  Feature Maps*, 1982, Biological Cybernetics — the original map and
  the neighbourhood update.
- Kohonen, *Self-Organizing Maps*, 3rd ed., 2001, Springer — the
  book-length treatment, including batch SOM and the U-matrix.
- Fritzke, *Growing Grid — a Self-Organizing Network with
  Constant Topology*, 1994, Neural Computation — the growing-grid
  scheme this file simplifies.
- Alahakoon, Halgamuge and Srinivasan, *Dynamic Self-Organizing
  Maps with Controlled Growth for Knowledge Discovery*, 2000,
  IEEE Transactions on Neural Networks — the GSOM error-threshold
  growth rule and its spread-factor threshold.
