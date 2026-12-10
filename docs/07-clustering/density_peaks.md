# Density peaks clustering

`density_peaks.py` · Clustering · Tier 2 · 4 variants

## Intuition

On three well-separated blobs, `dpc`, `adaptive`, `fuzzy` and
`density_cut` all score ARI 1.000. On two concentric rings the same
top-$\gamma$ selection fails openly: ARI 0.008, both centres inside
the dense inner ring (indices 138 and 0). Density peaks (Rodriguez &
Laio) scores each point by local density $\rho$ and by $\delta$, its
distance to the nearest denser point; centres have both large, and
every other point climbs the chain of nearest denser neighbours.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `dpc` | cutoff kernel, global $d_c$ (2% rule) | the paper's reference form |
| `adaptive` | $k$NN density estimate for $\rho$ | densities vary across clusters |
| `fuzzy` | Gaussian $\rho$, soft centre memberships | graded assignment wanted |
| `density_cut` | cut uphill edges at $\delta$ quantile | the count should emerge |

## Derivation

The cutoff density counts neighbours within $d_c$:

$$
\rho_i = \sum_{j \ne i} \mathbf{1}\{d_{ij} < d_c\} \qquad (1)$$

($d_c$ defaulting to the 2% quantile of pairwise distances), or, in
the Gaussian form used by `fuzzy`/`density_cut`,
$\rho_i = \sum_{j\ne i} e^{-(d_{ij}/d_c)^2}$. The `adaptive` variant
estimates $\rho$ from the $k$-th neighbour distance $\sigma_i$ as a
$k$NN density, $\rho_i \propto (\mathrm{median}\,\sigma/\sigma_i)^d$,
so density peaks sit where neighbours pack tightly. Then

$$
\delta_i = \min_{j:\, \rho_j > \rho_i} d_{ij}, \qquad
\gamma_i = \rho_i \delta_i \qquad (2)$$

with $\delta$ for the densest point defined as its maximum distance
to any other point. Centres are the top-$\gamma$ points; each point's
*parent* is its nearest denser neighbour, and labels follow parent
chains up to a centre. `density_cut` instead cuts chain edges whose
$\delta$ exceeds a quantile (0.99 of the $\delta$ distribution in the
demo, threshold 3.26), so components — and their count — emerge from
the cuts. `fuzzy` memberships combine centre strength
($\gamma_c/\max\gamma$) with a Gaussian in centre distance,
row-normalised.

## Code walkthrough

The three density estimators share one function:

```python
        if self.variant == "adaptive":
            # kNN density estimate: rho falls as the kth-neighbour
            # distance grows, so density peaks sit where neighbours pack.
            k = min(self.n_neighbors, n - 1)
            sigma = np.sort(D, axis=1)[:, k]
            sigma = np.maximum(sigma, EPS)
            scale = float(np.median(sigma))
            return (scale / sigma) ** dim
```

A row-wise Gaussian kernel with per-point bandwidth $\sigma_i$ was
tried first and failed on the demo blobs (ARI 0.632): edge points get
wide kernels and inflated $\rho$. The $k$NN density $(\mathrm{scale}/
\sigma_i)^d$ is monotone in packing tightness and recovers ARI 1.000.

Parents and $\delta$ come from one pass in density order:

```python
    @staticmethod
    def _uphill(D: np.ndarray, rho: np.ndarray):
        n = rho.size
        order = np.lexsort((np.arange(n), -rho))
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(n)
        parent = np.full(n, -1, dtype=int)
        delta = np.zeros(n)
        for pos, point in enumerate(order):
            if pos == 0:
                delta[point] = float(D[point].max())
                continue
```

`lexsort` by row index then descending $\rho$ makes density ties
deterministic (earlier rows count as "denser"), which the demo asserts
as a chain invariant: along every parent link, $\rho$ strictly
increases, or ties break toward the smaller index. Centre selection
then takes the top `n_clusters` of $\gamma$, reported in decreasing
$\gamma$ order.

## Complexity

$O(n^2 d)$ for the distance matrix and $O(n^2)$ memory dominate;
$\rho$, $\delta$/parent and assignment are $O(n^2)$ or $O(n^2 \log n)$.
The uphill pass is $O(n^2)$ because each point scans denser points
only. Nothing here scales past roughly $n \approx 10^4$ without a
neighbour graph.

## Failure modes

1. **$\gamma$ picks sub-peaks on one ring.** The demo's concentric
   rings are the advertised failure: the inner ring is denser, its
   two sub-peaks outrank every outer-ring point in $\gamma$, and the
   outer ring never receives a centre. Report centres before trusting
   labels; two centres in one blob is the tell.
2. **$d_c$ (or $k$) is a scale choice.** Too small and $\rho$ is noisy;
   too large and neighbouring blobs merge into one density plateau.
   The 2% rule is a starting point, not a guarantee.
3. **Density ties need a rule.** Quantised or duplicated points tie in
   $\rho$; the row-order tiebreak is deterministic here but arbitrary
   geometrically. Perturb tied points or deduplicate first.
4. **`density_cut` quantile sensitivity.** At quantile 0.97 the demo
   blobs produced eight components; 0.99 gives three. The count
   "emerging" is only as honest as the quantile chosen.

## Applications

- **Clusters of differing density and shape.** Parent chains follow
  density uphill, so non-convex clusters are handled as long as each
  has one dominant peak.
- **Reading the $\rho$–$\delta$ decision graph.** Plotting $\rho$
  against $\delta$ and $\gamma$ ranking is a genuine diagnostic:
  centres separate in that plane when the method will work.
- **Prototype selection.** Centres are real points with a defensible
  "dense and isolated" certificate, useful as exemplars downstream.

## References

- Rodriguez & Laio, *Clustering by Fast Search and Find of Density
  Peaks*, 2014, Science — the original DPC algorithm.
- Hou & Zhang, *Density Peaks Clustering with Adaptive Directed
  k-Nearest Neighbors*, 2017, Information Sciences — the adaptive
  neighbourhood direction this file's `adaptive` variant follows in
  spirit (here via a $k$NN density estimate).
