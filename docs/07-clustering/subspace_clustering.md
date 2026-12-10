# Subspace clustering

`subspace_clustering.py` · Clustering · Tier 2 · 3 variants

## Intuition

On 360 six-dimensional points — each class tight (sd 0.30) in its own
dimension pair, diffuse (sd 2.0) elsewhere — all three variants score
ARI 1.000 and recover all three true dimension pairs: CLIQUE covers
77% of points with 6 dense cells, PROCLUS reports subspaces
$(2,3),(0,1),(4,5)$, ORCLUS the same tight pairs. A full-space
distance would drown the tight pairs in four noise axes; subspace
methods cluster in the dimensions each cluster actually inhabits.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `clique` | dense grid cells, Apriori subspaces | $k$ and subspaces unknown |
| `proclus` | (centre, axis-aligned subspace) pairs | axis-aligned tight pairs |
| `orclus` | oriented affine subspaces | rotated, correlated clusters |

`clique` discovers both the cluster count and the subspaces;
`proclus`/`orclus` prescribe `n_clusters` and `subspace_dim` and
discover *which* dimensions. Points no CLIQUE component covers are
labelled −1 (23% in the demo); the other two assign every point.

## Derivation

CLIQUE grids each axis into equal-width bins. A cell is *dense* if it
holds at least `min_samples` points, and a subspace is dense when it
contains a dense cell. Dense subspaces are found bottom-up: a
candidate $(S_1 \cup S_2)$ is tested only when every
$(|S|-1)$-subset is already dense (the Apriori property — density is
anti-monotone under adding dimensions). Maximal dense subspaces then
contribute clusters as connected components of cells adjacent in
every dimension ($\|\cdot\|_\infty \le 1$ per axis), assigned most
specific (largest dimension, then highest points-per-cell density)
first.

PROCLUS assignment distance is the root-mean-square deviation inside
the cluster's subspace only:

$$
d(x, c_j) = \sqrt{\frac{1}{\ell} \sum_{q \in S_j} (x_q - c_{jq})^2} \qquad (1)$$

and the subspace update keeps the $\ell$ lowest-variance dimensions
of the assigned members. Random restarts keep the lowest summed
assignment distance.

ORCLUS models each cluster as an affine subspace spanned by the
$d-\ell$ largest covariance eigenvectors; points are assigned by
distance to that subspace — the energy in the $\ell$ smallest
eigenvectors (the tight directions):

$$
d(x, \mathcal{S}_j) = \left( \sum_{t > d-\ell}
\bigl((x - c_j)^{\top} v_{jt}\bigr)^2 \right)^{1/2} \qquad (2)$$

The original ORCLUS whitens (2) by the complement eigenvalues and
builds clusters by agglomerative merging of micro-clusters. This file
states its simplifications plainly: unwhitened distance (whitening by
near-zero eigenvalues lets noise axes dominate assignment at demo
scale), iterative assignment from a full-space nearest-centre seed
instead of hierarchical merging, and hard assignment throughout.

## Code walkthrough

Apriori candidate generation is the CLIQUE core:

```python
                prev = [s for s in dense if len(s) == size - 1]
                seen: set[tuple[int, ...]] = set()
                for a, b in combinations(prev, 2):
                    union = tuple(sorted(set(a) | set(b)))
                    if len(union) != size or union in seen:
                        continue
                    if all(
                        tuple(x for x in union if x != drop) in dense
                        for drop in union
                    ):
                        seen.add(union)
                        cands.append(union)
```

A candidate is tested only if *every* drop-one subset is already
dense; that pruning is what keeps the search at $O(d^{\ell_{max}})$
candidates rather than all subsets.

PROCLUS distance (1) is one masked mean per cluster:

```python
    @staticmethod
    def _proclus_distances(X, centres, subspaces):
        n, k = X.shape[0], centres.shape[0]
        dists = np.empty((n, k))
        for j, sub in enumerate(subspaces):
            diff = X[:, list(sub)] - centres[j, list(sub)]
            dists[:, j] = np.sqrt((diff * diff).mean(axis=1))
        return dists
```

The mean (not the sum) over subspace dimensions keeps distances
comparable across clusters whose subspaces differ.

ORCLUS distance (2) projects onto the eigebasis and keeps only the
tight complement:

```python
            proj = diff @ basis
            # The affine subspace is spanned by the d - ell largest
            # eigenvectors (the directions the cluster extends along);
            # distance to it is the energy in the ell smallest
            # eigenvectors (the tight, focus directions). ORCLUS
            # whitens by the complement eigenvalues; the unwhitened
            # form is used here because whitening by near-zero
            # eigenvalues dominates assignment with noise axes.
            comp = proj[:, proj.shape[1] - ell:]
            dists[:, j] = np.sqrt((comp * comp).sum(axis=1) + EPS)
```

Taking the *last* $\ell$ coordinates is correct only because bases are
stored in descending-eigenvalue order — the subtle line in the file.
An earlier version took coordinates $\ell{+}$ onward (all but the top
two) and scored ARI 0.015: with $\ell=2$ in $d=6$, the complement must
be the two *tightest* directions, and the top-$d-\ell$ span is the
directions the cluster extends along.

## Complexity

CLIQUE costs $O(\sum_{s \le \ell_{max}} \binom{d}{s} \cdot n)$ worst
case for Apriori counting (pruning helps in practice), plus component
labelling over dense cells. PROCLUS is $O(R \cdot T \cdot nkd)$ over
restarts $R$ and alternations $T$. ORCLUS adds $O(kd^3)$ per
covariance eigendecomposition per iteration. All three are comfortable
at demo scale ($n=360$, $d=6$) and quadratic-or-worse in $d$ for CLIQUE.

## Failure modes

1. **Bin width is a scale bet (CLIQUE).** Too wide and distinct tight
   pairs merge into one dense cell; too narrow and no cell reaches
   `min_samples`. The demo's width 0.75 with `min_samples=20` is tuned
   to sd-0.30 tight pairs — report coverage (here 0.77) alongside any
   CLIQUE result, since uncovered points are a finding, not debris.
2. **Random restarts decide PROCLUS/ORCLUS.** A bad initial subspace
   can lock onto noise axes; keeping the best of `n_restarts` by
   summed assignment distance is the guard, and the demo's offsets
   between tight-pair centres are what let good restarts win. Centres
   sharing the same value in their tight dims are much harder.
3. **$\ell$ must be right.** Prescribing `subspace_dim=2` when the
   truth is 3 forces PROCLUS to drop a tight axis and ORCLUS to treat
   a tight direction as extension. There is no internal selection of
   $\ell$ here; sweep it and watch the objective curve.
4. **ORCLUS hard assignment.** Overlapping affine subspaces near their
   intersection get forced to one side; the soft version in the
   literature is deliberately not implemented here.

## Applications

- **High-dimensional data with irrelevant axes.** Gene-expression or
  sensor data where each subgroup is coherent in a few variables only.
- **Finding the relevant variables.** The recovered subspaces are
  themselves the deliverable: which dimensions define each group.
- **Preprocessing for full-space methods.** Restricting to union of
  focus dimensions denoises data before k-means or DBSCAN.

## References

- Agrawal, Gehrke, Gunopulos & Raghavan, *Automatic Subspace
  Clustering of High Dimensional Data for Data Mining Applications*,
  1998, SIGMOD — CLIQUE.
- Aggarwal, Wolf, Yu, Procopiuc & Park, *Fast Algorithms for
  Projected Clustering*, 1999, SIGMOD Record — PROCLUS, the
  centre-plus-dimension-subset iteration.
- Aggarwal & Yu, *Finding Generalized Projected Clusters in High
  Dimensional Spaces*, 2000, SIGMOD — ORCLUS, arbitrarily oriented
  projected subspaces via smallest-eigenvalue directions.
- Cheng, Fu & Zhang, *Entropy-Based Subspace Clustering for Mining
  Numerical Data*, 1999, KDD — the grid/Apriori line CLIQUE belongs
  to, with coverage and entropy criteria.
