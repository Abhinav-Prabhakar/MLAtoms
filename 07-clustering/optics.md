# OPTICS

`optics.py` · Clustering · Tier 2 · 3 variants

## Intuition

On 360 points (a tight blob, a diffuse blob and a ring) the three
readings of one ordering score ARI 0.984 (DBSCAN extraction, 4 noise),
0.923 ($\xi$, 18 noise) and 1.000 (horizontal reachability cut,
353/360 kept). OPTICS does not pick a scale up front. It orders points
so that neighbours in the order are neighbours in space, and records
each point's reachability distance along the way; clusters become
valleys in that one-dimensional signal, and the same ordering serves
every scale.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `optics` | DBSCAN-style extraction at `eps` | a single `eps` is already known |
| `reachability` | valleys below a horizontal cut | visual, parameter-light split |
| `optics_xi` | steep valley-to-peak segments ($\xi$) | no `eps` wanted at all |

All three read the same `ordering_`, `reachability_`, `core_distance_`
from one pass, so comparing them costs nothing extra.

## Derivation

Let $c(p)$ be the distance from $p$ to its `min_samples`-th neighbour
(the core distance) and $d(p,q)$ the pairwise distance. The
reachability of $q$ when it is reached from $p$ is

$$
r(q \leftarrow p) = \max\{\,c(p),\; d(p,q)\,\} \qquad (1)$$

The ordering is a greedy nearest-reachability walk: always expand the
unvisited point with the smallest reachability (a priority queue keyed
by (1)). Points inside one dense region therefore appear consecutively
with small reachability, and the jump to a new region shows up as a
spike. In the `reachability` reading, clusters are maximal runs with
$r \le \mathrm{eps}$:

$$
r_i \le \mathrm{eps} \;\Rightarrow\; \text{same run continues} \qquad (2)$$

The $\xi$ reading (Ankerst et al.) marks *steep* segments: a peak
separated from both neighbouring valleys by a factor $(1-\xi)$:

$$
v_L \le (1-\xi)\,p \quad \mathrm{and} \quad v_R \le (1-\xi)\,p \qquad (3)$$

and takes the ordered runs between boundary-peak plateaus as
clusters. This file simplifies the paper's bookkeeping honestly: it
reads $\xi$ off a rolling-maximum upper envelope of the reachability
signal (window $\pm 3$, plateaus run-compressed) rather than the
original steepness-transfer scan, so isolated single-point spikes
between clusters survive smoothing while within-cluster jitter flattens.

## Code walkthrough

The ordering is Dijkstra-like, driven by a heap of reachabilities:

```python
        while len(ordering) < n:
            if not heap:
                start = int(np.nonzero(~processed)[0][0])
                reach[start] = np.inf
                ordering.append(start)
                processed[start] = True
                current = start
            else:
                _, current = heapq.heappop(heap)
```

When the heap empties, the next unvisited point starts a fresh region
with infinite reachability — that infinite value is what later cuts
logically separate. The update inside the loop is (1) verbatim,
`new_reach = max(core[current], D[current, v])`, and only strictly
smaller values re-push, which keeps each point's recorded reachability
the minimum over all processed predecessors.

DBSCAN extraction replays the order with a threshold:

```python
        for pos, point in enumerate(ordering):
            if reach[point] > eps:
                if core[point] <= eps:
                    current += 1
                    labels[pos] = current
                else:
                    labels[pos] = -1
            else:
                labels[pos] = current
```

A point whose reachability exceeds `eps` but whose core distance does
not starts a new cluster; one failing both tests is noise. This is
DBSCAN's cluster definition restricted to the ordering, which is why
its ARI (0.984) need not equal the reachability cut's.

The $\xi$ envelope is the non-obvious part:

```python
        finite = ordered_reach[np.isfinite(ordered_reach)]
        top = float(finite.max()) if finite.size else 1.0
        clipped = np.where(np.isfinite(ordered_reach), ordered_reach, 2.0 * top)
        n = clipped.size
        series = np.empty(n)
        for i in range(n):
            lo = max(0, i - 3)
            hi = min(n, i + 4)
            series[i] = float(clipped[lo:hi].max())
```

A rolling maximum, not a median: a median filter erases the
single-point inter-cluster spikes (the demo's gaps are 3.80, 3.50 and
2.19 against `eps=0.9`), while a rolling maximum preserves them as
plateaus. Boundary peaks must then satisfy (3) with both neighbours,
tested as `left <= (1 - xi) * top and right <= (1 - xi) * top`.

## Complexity

One ordering pass dominates: $O(n^2)$ time with the dense distance
matrix and $O(n^2)$ memory, or $O(n^2)$ time and $O(n)$ heap memory
with neighbour lists. Each extraction is $O(n)$; the $\xi$ envelope is
$O(n \cdot 7)$. OPTICS's selling point over DBSCAN is not speed but
that the extractions are free once the ordering exists.

## Failure modes

1. **Varying density still hurts.** The $\xi$ envelope uses a global
   steepness factor; a very diffuse cluster beside a very tight one
   produces shallow valleys next to deep ones, and one $\xi$ rarely
   fits both. The demo's $\xi$ reading (0.923, 18 noise) is honest
   evidence of that.
2. **Simplified $\xi$.** The envelope reading can merge or split where
   the paper's algorithm (ELKI's bookkeeping) would not. Treat
   `optics_xi` as a scale-free approximation, not a re-implementation.
3. **$O(n^2)$ memory.** The full $D$ matrix caps comfortable use near
   $n \approx 10^4$; beyond that, neighbour-graph variants are needed.

## Applications

- **Exploratory density clustering.** Plot the reachability curve,
  read the valleys, then choose the extraction that matches the
  structure you saw.
- **Multi-scale structure.** nested clusters at different densities
  appear as nested valleys, which a single DBSCAN `eps` cannot
  represent.
- **Replacing DBSCAN's `eps` guesswork.** When `eps` is genuinely
  unknown, the $\xi$ reading needs only `min_samples` and $\xi$.

## References

- Ankerst, Breunig, Kriegel & Sander, *OPTICS: Ordering Points To
  Identify the Clustering Structure*, 1999, SIGMOD — the ordering and
  the $\xi$ steepness measure.
- Breunig et al., *OPTICS-OF: Identifying Local Outliers*, 1999, PKDD —
  the reachability-based outlier reading of the same order.
- Schubert et al., *DBSCAN Revisited, Revisited: Why and How You
  Should (Still) Use DBSCAN*, 2017, ACM TODS — a modern survey of
  density-based ordering methods.
