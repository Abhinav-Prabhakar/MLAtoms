# Similarity graphs — points in, edges and affinities out

`similarity_graphs.py` · Primitives · Tier 2 · 8 variants

Measured in the demo (two seeded blobs of 15 points each, $n = 30$):
`knn` with $k = 5$ gives exactly 150 directed edges and `mutual_knn` keeps
106 of them; `epsilon_ball` grows $158 \to 418 \to 870$ edges as the radius
grows $0.5 \to 1.5 \to$ diameter; the dense heat kernel's smallest
eigenvalue is $1.5 \times 10^{-8}$ (positive semidefinite, as a kernel must
be); for an outlier at $(30, 30)$ mutual reachability lifts its nearest
neighbour distance from a plain $35.80$ to its core distance $36.45$;
Nyström Frobenius error falls $0.565 \to 0.034 \to 0.001$ for
$m = 5, 10, 20$ spread landmarks and is exact at $m = n$; the anchor graph
is row-stochastic, symmetric and has rank exactly 8 with 8 anchors; 18 of
18 malformed calls are refused.

## Intuition

A similarity graph turns geometry into combinatorics: points become nodes
and closeness becomes an edge, weighted or not. The binary builders
(`knn`, `epsilon_ball`, `mutual_knn`) answer "who is connected to whom" and
differ only in the rule — fixed degree, fixed radius, or mutual agreement.
The weighted builders (`heat_kernel`, `cosine`) keep a graded affinity so
later algorithms can trade off strong and weak ties. Two variants fix
pathologies of the raw distances: mutual reachability stops outliers from
looking infinitely far away, and Nyström plus anchor graphs compress a
dense kernel through a handful of landmarks so the graph can be built at
all when $n$ is large.

## Variants

| Variant | Returns | Diagonal |
|:--|:--|:--|
| `knn` | 0/1 adjacency, $k$ per row | 0 |
| `epsilon_ball` | 0/1 adjacency within radius | 0 |
| `mutual_knn` | 0/1 adjacency, both directions agree | 0 |
| `heat_kernel` | Gaussian affinity in $[0, 1]$ | 1 |
| `cosine` | clipped cosine affinity in $[0, 1]$ | 1 (0 for zero rows) |
| `mutual_reachability` | smoothed distance matrix | 0 |
| `nystrom` | low-rank kernel approximation | approximately 1 |
| `anchor` | row-stochastic affinity $S\Lambda^{-1}S^{\mathrm{T}}$ | positive |

## Derivation

The $k$NN adjacency records membership in the neighbour set $N_k(i)$:

$$
A_{ij} = \mathbf{1}\left[j \in N_k(i),\ i \ne j\right].\qquad (1)$$

The heat kernel turns squared distance into a Gaussian affinity with
bandwidth $\sigma$:

$$
W_{ij} = \exp\left(-\frac{\lVert x_i - x_j \rVert^2}{2\sigma^2}\right).\qquad (2)$$

Cosine affinity ignores magnitude and keeps only the angle between rows:

$$
\mathrm{cos}(i, j) =
\frac{\langle x_i, x_j \rangle}
{\lVert x_i \rVert \, \lVert x_j \rVert}.\qquad (3)$$

Mutual reachability replaces each raw distance by the largest of the
distance and the two core distances, where $\mathrm{core}_k(a)$ is $a$'s
distance to its $k$-th nearest neighbour:

$$
d_{\mathrm{mr}}(a, b) =
\max\left\{\mathrm{core}_k(a),\ \mathrm{core}_k(b),\ d(a, b)\right\}.\qquad (4)$$

Nyström approximation extends a small landmark block $K_{mm}$ to the full
kernel through the cross blocks:

$$
\hat{K} = K_{nm}\, K_{mm}^{+}\, K_{mn}.\qquad (5)$$

The anchor graph has the same two-sided form, with a row-normalised
point-to-anchor affinity $S$ and anchor degrees $\Lambda$:

$$
\hat{A} = S\, \Lambda^{-1}\, S^{\mathrm{T}}.\qquad (6)$$

## Code walkthrough

The heat kernel is dense by default; passing $k$ restricts the weights to
the symmetrised $k$NN support while restoring the unit diagonal:

```python
    weights = np.exp(-sq / (2.0 * scale * scale))
    if k is not None:
        neighbours = _check_k(k, points.shape[0])
        support = knn_graph(points, k=neighbours, symmetric=True)
        weights = weights * support
        np.fill_diagonal(weights, 1.0)
    return weights
```

Mutual reachability is three lines once the core distances are sorted out —
note the $k$-th entry of the sorted row is the $k$-th *other* point, since
the point itself sits at index 0:

```python
    order = np.argsort(dists, axis=1, kind="stable")
    core = dists[np.arange(points.shape[0]), order[:, neighbours]]
    smoothed = np.maximum(dists, np.maximum(core[:, None], core[None, :]))
```

Nyström inverts the landmark block through its eigendecomposition, clipping
tiny eigenvalues instead of dividing by them:

```python
    block = kernel[np.ix_(idx, idx)]
    values, vectors = np.linalg.eigh(block)
    tol = max(float(values.max(initial=0.0)), 1.0) * 1e-12
    inverse_sqrt = np.where(
        values > tol, 1.0 / np.sqrt(np.maximum(values, tol)), 0.0)
    factor = (vectors * inverse_sqrt) @ vectors.T
    cross = kernel[:, idx]
    approx = cross @ factor @ factor @ cross.T
    return 0.5 * (approx + approx.T)
```

The anchor graph assembles the sparse point-to-anchor matrix $S$, inverts
the anchor degrees, and closes the two-sided product in (6):

```python
    sparse = np.zeros((n, anchors_n))
    rows = np.repeat(np.arange(n), width)
    sparse[rows, nearest.ravel()] = weights.ravel()
    degree = sparse.sum(axis=0)
    inv_degree = np.where(degree > 0.0, 1.0 / np.where(degree > 0, degree, 1), 0.0)
    graph = sparse @ np.diag(inv_degree) @ sparse.T
    return 0.5 * (graph + graph.T)
```

## Complexity

All dense builders pay $O(n^2 d)$ time and $O(n^2)$ memory for pairwise
distances, plus an $O(n^2 \log n)$ sort for neighbour selection. Nyström
costs $O(n m^2 + m^3)$ for $m$ landmarks. The anchor graph costs $O(n\, m)$
to build $S$ but the returned product is dense, $O(n^2 m)$ to materialise —
its rank is at most $m$, which is the point when $n$ is large and only
matrix-vector products are needed downstream.

## Failure modes

1. **Quadratic everything.** Every builder materialises an $(n, n)$ matrix.
   At $n = 10^5$ that is $8 \times 10^{10}$ bytes in float64; production
   graph construction needs chunking or approximate neighbours, neither of
   which is in this atom.
2. **Epsilon is a cliff.** At radius 0.5 the demo graph has 158 directed
   edges — sparse points can easily end up isolated, and isolated nodes
   break most downstream solvers. $k$NN's fixed degree avoids this by
   construction.
3. **Mutuality is lossy.** Requiring both directions keeps 106 of 150
   directed edges here; on hub-heavy data the mutual graph can disconnect
   entirely. The union symmetrisation in `knn_graph(symmetric=True)` errs
   the other way.
4. **One bandwidth fits nothing.** The default heat-kernel $\sigma$ is the
   median pairwise distance, a single-scale compromise. Multi-scale data
   wants the self-tuned local scaling of Zelnik-Manor and Perona; the demo
   only asserts the small-$\sigma$ and large-$\sigma$ limits.
5. **Near-singular kernels.** As $\sigma \to \infty$ the heat kernel tends
   to the all-ones matrix; its smallest eigenvalue here is already
   $1.5 \times 10^{-8}$. Laplacian solvers downstream must regularise.
6. **Landmark placement dominates Nyström error.** With the first $m$
   points as landmarks (all inside one blob) the error at $m = 5$ was
   $13.472$; spread landmarks give $0.565$ at the same $m$. The caller owns
   landmark choice — random or $k$-means landmarks are the standard fix.
7. **Anchor simplification.** The anchors here are a seeded random subset
   of the points. Liu, He and Chang learn anchors by $k$-means; random
   landmarks keep this file free of a clustering dependency but give
   coverage only in expectation, so a clustered sample can duplicate
   anchors in dense regions and miss sparse ones.

## Applications

Spectral clustering and label propagation on `knn`, `heat_kernel` and
`cosine` graphs. Manifold learning and diffusion maps, which consume
exactly the affinities of (2). HDBSCAN-style density clustering on mutual
reachability distances (4). Large-scale kernel machines and graph
regularisation via the Nyström and anchor low-rank forms, (5) and (6).

## References

- von Luxburg (2007), *A Tutorial on Spectral Clustering*. Affinity graphs
  and graph Laplacians.
- Zelnik-Manor and Perona (2004), *Self-Tuning Spectral Clustering*.
  Locally scaled Gaussian affinities.
- Campello, Moulavi, Zimek and Sander (2015), *Hierarchical Density
  Estimates for Data Clustering, Visualization, and Outlier Detection*.
  Mutual reachability distance, equation (4).
- Williams and Seeger (2001), *Using the Nyström Method to Speed Up Kernel
  Machines*. Landmark approximation, equation (5).
- Liu, He and Chang (2010), *Large Margin Multi-Metric Learning for
  Efficient and Sensitive Consumer Search*. Anchor graphs, equation (6).
- Cover and Hart (1967), *Nearest Neighbor Pattern Classification*.
  $k$NN graphs.
- Belkin and Niyogi (2003), *Laplacian Eigenmaps for Dimensionality
  Reduction and Data Representation*. Heat-kernel weights on neighbour
  graphs.
