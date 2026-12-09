# k-medoids

`kmedoids.py` · Clustering · Tier 2 · 5 variants

## Intuition

On the demo's 300 points (three blobs plus eight outliers, outliers
excluded from scoring) every variant reaches ARI 1.000. The difference
is cost: PAM and the alternating scan both stop at 138.43, CLARA at
138.72, CLARANS at 142.05. K-medoids replaces each centre by an actual
data point — a medoid — and minimises the sum of distances to the
nearest medoid. An outlier can attract a medoid only by being a point;
it cannot drag a mean the way it drags a k-means centre.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `pam` | BUILD seeding, then best-improvement SWAP | small `n`, the reference answer |
| `voronoi_iteration` | assign, then exact per-cluster medoid | cheap monotonic polish |
| `alternating` | first-improvement swap scan | same optima as PAM, faster exit |
| `clara` | Voronoi iteration on subsamples | large `n`, best-of-samples cost |
| `clarans` | randomised swap proposals + restarts | large `n`, escape local optima |

No variant is polished by another at the end: PAM's 138.43 and the
alternating scan's 138.43 are reached independently, which is the point
of keeping them separate.

## Derivation

For medoids $m_1,\dots,m_k$ drawn from the data, the objective is the
sum of distances to the nearest medoid:

$$
J(M) = \sum_{i=1}^{n} \min_{1 \le j \le k} D_{i,m_j} \qquad (1)$$

where $D$ is the full pairwise distance matrix. Unlike squared error,
(1) has no closed-form optimiser: the mean minimises squared distance,
but the object that minimises a sum of distances inside a cluster is
its medoid, found by direct search over members:

$$
m_j = \arg\min_{q \in S_j} \sum_{i \in S_j} D_{i,q} \qquad (2)$$

Equation (2) is exactly the `voronoi_iteration` update, and it is
exact given the assignment. PAM instead evaluates single swaps
directly against (1): remove medoid $m_a$, insert candidate $q$, and
keep the swap only if (1) falls. Swapping is monotone in (1) by
construction. CLARA applies the Voronoi update to a subsample and
scores candidates on the full data; CLARANS proposes random swaps and
restarts, trading the guarantee for speed.

## Code walkthrough

The objective is one line over the distance matrix:

```python
def _cost(D: np.ndarray, medoids: np.ndarray) -> float:
    return float(D[:, medoids].min(axis=1).sum())
```

`D[:, medoids].min(axis=1)` is each point's distance to its nearest
medoid, so the sum is (1) verbatim. Working from a precomputed $D$ is
the whole design: every variant pays $O(n^2)$ memory once and then
never touches the features again.

BUILD seeding starts from the point of minimum total distance and
greedily adds the point that most reduces (1):

```python
        first = int(np.argmin(D.sum(axis=1)))
        medoids = [first]
        current = D[:, first].copy()
        for _ in range(1, k):
            cand = np.minimum(current[:, None], D).sum(axis=0)
```

`current` tracks the distance to the nearest chosen medoid, so
`cand[q]` is the cost if $q$ joined next. Seeding with the global
1-medoid first is a deliberate choice: random first medoids are the
commonest way PAM wastes its swap budget.

PAM's swap search is vectorised over all outside candidates at once:

```python
        for pos in range(medoids.size):
            kept = np.delete(medoids, pos)
            base = D[:, kept].min(axis=1) if kept.size else np.full(n, np.inf)
            totals = np.minimum(base[:, None], D[:, outside]).sum(axis=0)
            j = int(np.argmin(totals))
```

With medoid `pos` removed, `base` is each point's distance to the
remaining medoids, and `totals` scores every replacement in one matrix
operation. The naive triple loop over (out, in, points) is the line
that would be wrong at `n` much above a few thousand.

The Voronoi update solves (2) exactly per cluster:

```python
            for j in range(medoids.size):
                members = np.nonzero(labels == j)[0]
                if members.size == 0:
                    continue
                sums = D[np.ix_(members, members)].sum(axis=0)
                new_medoids[j] = int(members[int(np.argmin(sums))])
```

Summing only over the block of members is the exact medoid of (2)
inside the cluster. Empty clusters keep their old medoid, which keeps
$k$ medoids distinct even when a cluster empties.

## Complexity

| Variant | Time | Extra memory |
|:--|:--|:--|
| `pam` | $O(T k n^2)$ worst case | $O(n^2)$ for $D$ |
| `voronoi_iteration` | $O(T n^2)$ | $O(n^2)$ |
| `alternating` | $O(T k n)$ per scan pass | $O(n^2)$ |
| `clara` | $O(T s^2 + \text{full scoring})$ | $O(n^2)$ |
| `clarans` | $O(R \cdot \text{proposals} \cdot n)$ | $O(n^2)$ |

$T$ is iterations, $s$ the subsample size, $R$ restarts. The $O(n^2)$
distance matrix dominates everything; above roughly $n = 10^4$ the
matrix itself, not the search, is the constraint.

## Failure modes

1. **Memory.** $D$ costs $8n^2$ bytes. At $n = 20{,}000$ that is 3.2 GB
   before any search starts. CLARA still builds $D$ here; a production
   version would compute distances on the subsample only.
2. **Local optima.** PAM and the alternating scan stop at the first
   local minimum of (1). The demo's three blobs are forgiving; on
   chained or elongated clusters, restarts (CLARANS) or several
   subsamples (CLARA) matter more than the polish.
3. **Distance choice is the model.** K-medoids inherits whatever $D$
   encodes. With Euclidean $D$ on badly scaled features it reproduces
   k-means' failures with medoids attached; standardise first.

## Applications

- **Robust segmentation with outliers.** Medoids are real points, so a
  cluster can be shown to a user as an exemplar rather than a centroid
  that exists nowhere in the data.
- **Non-Euclidean dissimilarities.** Any precomputed dissimilarity —
  edit distance, dynamic time warping, a graph distance — drops into
  $D$ unchanged. This is the main reason to choose k-medoids over
  k-means.
- **Small-to-medium $n$ reference solutions.** PAM's cost is a clean
  benchmark against which CLARA/CLARANS approximations can be scored,
  as the demo does.

## References

- Kaufman & Rousseeuw, *Finding Groups in Data: An Introduction to
  Cluster Analysis*, 1990, Wiley — PAM, BUILD and SWAP.
- Rousseeuw & Kaufman, *Analysis of Large Data Sets by CLARA*, 1990,
  Wiley (chapter in *Finding Groups in Data*) — CLARA subsampling.
- Ng & Han, *CLARANS: A Method for Clustering Objects for Space
  Discovery*, 1994, KDD — randomised local search.
- Park & Jun, *A Simple and Fast Algorithm for K-Medoids Clustering*,
  2009, Expert Systems with Applications — the faster swap bookkeeping
  this file follows online.
