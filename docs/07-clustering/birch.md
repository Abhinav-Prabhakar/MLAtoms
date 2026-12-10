# BIRCH

`birch.py` · Clustering · Tier 2 · 3 variants

## Intuition

Three hundred streamed points compress into 6 leaf cluster features,
every one pure (single true class), with radii between 0.317 and 0.677
under a threshold of 0.8. Phase 2 then reaches ARI 1.000 by either
merging or weighted k-means. BIRCH's one idea is additivity: a cluster
feature summarises its points in three numbers, and the summary of a
union is the sum of the summaries, so a whole data set fits in a
bounded tree while the stream is still arriving.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `cf_tree` | phase 1 only; leaf entries are clusters | micro-clusters wanted |
| `birch` | phase 2 agglomerative CF merging | $k$ required, CFs stay exact |
| `phase1_phase2` | phase 2 weighted k-means on CFs | fast phase 2, rebuild sums |

Keeping member indices in leaf entries is a demo-scale simplification
(a production BIRCH keeps only the CF); it exists so points can be
labelled by entry. The CF arithmetic itself never touches members.

## Derivation

A cluster feature for points $\{x_i\}$ is

$$
\mathrm{CF} = (N,\; \mathrm{LS},\; \mathrm{SS})
= \left(N,\; \sum_i x_i,\; \sum_i \|x_i\|^2\right) \qquad (1)$$

Additivity is immediate: $\mathrm{CF}_1 + \mathrm{CF}_2$ sums each
component. Everything geometric follows from (1) alone. The centroid
and radius (about the centroid) are

$$
c = \frac{\mathrm{LS}}{N}, \qquad R^2 = \frac{\mathrm{SS}}{N} - \|c\|^2 \qquad (2)$$

Phase 1 inserts points into a CF-tree: descend to the closest leaf
entry, absorb the point if the merged radius stays within
`threshold`, and split nodes that exceed `branching_factor` entries
(seeded by the farthest pair of entry centroids). Phase 2 clusters
the leaf CFs; agglomerative merging by centroid distance with CF
addition preserves (1) exactly at every merge.

## Code walkthrough

The CF is three fields and an addition:

```python
    def __add__(self, other: ClusterFeature) -> ClusterFeature:
        if self.LS.shape != other.LS.shape:
            raise ValueError("cluster features must share a dimension")
        return ClusterFeature(self.N + other.N, self.LS + other.LS,
                              self.SS + other.SS)
```

This is the line the whole atom rests on — (1)'s additivity — and the
`radius` property is (2):

```python
    @property
    def radius(self) -> float:
        c = self.centroid
        value = self.SS / self.N - float((c * c).sum())
        return float(np.sqrt(max(value, 0.0)))
```

Insertion decides absorb-or-create by the merged radius:

```python
            if node.entries:
                pos = self._closest_entry(node, x)
                entry = node.entries[pos]
                merged = entry.cf + point_cf
                if merged.radius <= self.threshold:
                    entry.cf = merged
                    entry.members.append(index)
                    return [node]
```

Internal entries store no CF of their own: on the way back up, the
parent entry's CF is recomputed as `_node_cf(new_child)`, the sum of
its children's CFs. That recomputation is the invariant that makes
the demo's additivity check — leaf CFs summing to the whole-data CF
($N=300$, SS $=5121.1$) — hold after arbitrary splits. The naive bug
is updating a parent CF incrementally and letting it drift from its
children; recomputing from children cannot drift.

Forcing splits (threshold 0.5, branching factor 2) grows a real tree:
21 leaf entries, root not a leaf, still ARI 1.000 after phase 2.

## Complexity

Phase 1 is $O(n \cdot \text{path length})$ CF additions of size $O(d)$;
with bounded branching the tree height is $O(\log_B n)$ and memory is
$O(\text{leaf entries} \cdot d)$ — the point of the sketch. Agglomerative
phase 2 is $O(L^3)$ naive in the $L$ leaf entries ($L$ merges, each
scanning $O(L^2)$ pairs); weighted k-means phase 2 is $O(TLkd)$.

## Failure modes

1. **Threshold is a radius, in data units.** Scale the features by
   ten and the same threshold produces one entry per point; scale by
   a tenth and everything lands in one. There is no scale-free
   default; standardise or set the threshold from a radius you can
   defend.
2. **Insertion order matters.** Phase 1 is online: early points shape
   the tree, and a stream that arrives grouped by class builds
   different entries than a shuffled one. Phase 2 usually repairs
   this, `cf_tree` does not.
3. **Phase 2 can be asked for the impossible.** If phase 1 yields
   fewer leaf entries than `n_clusters`, the fit raises rather than
   inventing clusters; lower the threshold or branching factor.
4. **Members are kept here, not in production BIRCH.** Storing member
   lists (done for demo labelling) forfeits the bounded-memory
   guarantee; the sketch property applies to the CFs, not this file's
   bookkeeping.

## Applications

- **Streaming and one-pass clustering.** Points are absorbed as they
  arrive; the tree is the state, and phase 2 runs when the stream ends
  (or periodically, on snapshots).
- **Very large $n$ pre-clustering.** Compress millions of points into
  thousands of CFs, then run an expensive algorithm (k-medoids, a GMM)
  on the CF centroids with weights $N$.
- **Micro-cluster inventories.** `cf_tree` output is a reusable
  summary: new batches can be inserted and the phase-2 grouping
  refreshed without revisiting old raw points.

## References

- Zhang, Ramakrishnan & Livny, *BIRCH: An Efficient Data Clustering
  Method for Very Large Databases*, 1996, SIGMOD — the CF-tree and
  the two phases.
- Han, Kamber & Pei, *Data Mining: Concepts and Techniques*, 3rd ed.,
  2012, Morgan Kaufmann — the standard textbook treatment of CF-tree
  insertion and splitting.
