# Graph basics — one matrix, six questions

A graph is a set of nodes, a set of edges, and a weight on each edge. Almost
every algorithm in this chapter is an operation on one of two matrices built
from that data: the adjacency matrix $A$, which says who touches whom, and the
Laplacian $L=D-A$, which says how different a node is from its neighbours. The
Laplacian is the one that keeps paying: its quadratic form is a smoothness
energy, its nullity counts connected components, its second eigenvalue measures
how hard the graph is to cut in two, and its eigenvectors are the classical
graph-partitioning heuristics that spectral clustering and GNNs inherited.

This atom is the notation the rest of the folder uses. It builds a graph,
returns the six objects everything else consumes, and checks each one against a
graph whose spectrum is known in closed form: paths, cycles, complete graphs,
stars, a barbell and a 3x3 grid. The demo's assertions are exact identities —
$L\mathbf{1}=0$, $x^\top Lx=\sum w_{ij}(x_i-x_j)^2$, nullity equals the number
of components, the determinant of a cofactor counts spanning trees — rather than
tolerances on a fit.

## Intuition

Three views of the same data.

**Adjacency is the graph.** $A_{ij}=w_{ij}$ when $i$ and $j$ share an edge, zero
otherwise, and symmetric because the graph is undirected. Its row sums are the
degrees. Multiply it by a vector and you get, at node $i$, the weighted sum of
its neighbours' values: the simplest possible message passing.

**The Laplacian is the graph's derivative.** Subtracting the neighbour average
from the node's own value,

$$(Lx)_i=\sum_j w_{ij}\,(x_i-x_j) \qquad (1)$$

is the discrete analogue of $-\Delta x$. A constant vector is invisible to it
($L\mathbf{1}=0$), which is why the all-ones vector is always an eigenvector with
eigenvalue zero. Apply $L$ twice and you have diffusion; apply it once and you
have the disagreement between a node and its neighbours.

**The spectrum is the graph's shape.** Sort the eigenvalues
$0=\lambda_1\le\lambda_2\le\cdots\le\lambda_n$. The number of zeros is the number
of connected components. If the graph is connected, $\lambda_2>0$, and its size
is the *algebraic connectivity*: a long thin graph has a small gap, a well-knit
one has a large gap. The eigenvector of $\lambda_2$ — the Fiedler vector — puts
neighbouring nodes on the same side of zero, so thresholding it is the cheapest
good partition of the graph.

For the path on five nodes the picture is small enough to see:

```text
   0 --- 1 --- 2 --- 3 --- 4

   L = [ 1 -1  0  0  0]        spectrum
       [-1  2 -1  0  0]        0.000   constant
       [ 0 -1  2 -1  0]        0.382   Fiedler
       [ 0  0 -1  2 -1]        1.382
       [ 0  0  0 -1  1]        2.618
                               3.618
```

The gap is $2-2\cos(\pi/5)=0.382$, and the Fiedler vector is
$[0.60,\,0.37,\,0,\,-0.37,\,-0.60]$: a smooth ramp from one end to the other,
whose sign change sits at the middle of the path.

## Variants

| Variant | Returns | What it is | Cost |
|:--|:--|:--|:--|
| `adjacency` | $(n,n)$ matrix | who touches whom | $O(n^2)$ |
| `degrees` | $(n,)$ vector | weighted degree | $O(n+m)$ |
| `laplacian` | $(n,n)$ matrix | $D-A$ | $O(n^2)$ |
| `normalized_laplacian` | $(n,n)$ matrix | $I-D^{-1/2}AD^{-1/2}$ | $O(n^2)$ |
| `components` | labels and count | connected pieces | $O(n+m)$ |
| `spectral_gap` | float | $\lambda_2$ of $L$ | $O(n^3)$ |

**`adjacency`** is the input format for everything downstream. The atom stores
edges as pairs plus a weight vector and materialises $A$ on demand; it rejects
self-loops and duplicate edges, because both would silently change the degree
convention that the Laplacian depends on.

**`degrees`** is the row sum of $A$. The handshake identity
$\sum_i d_i=2\sum_e w_e$ holds for every undirected graph, and the demo checks
it on all seven fixtures. Isolated nodes get degree zero, which matters for the
normalised Laplacian.

**`laplacian`** is $D-A$. It is the object the rest of the chapter uses: the
smoothness penalty in label propagation, the generator in diffusion, the matrix
whose eigenvectors partition a graph.

**`normalized_laplacian`** divides out the degree, $I-D^{-1/2}AD^{-1/2}$, so that
a star and a cycle are compared by shape rather than by size. Its spectrum lies
in $[0,2]$ regardless of degrees, and an isolated node gets a zero row instead of
a one so that every zero eigenvalue still means a component.

**`components`** is breadth-first search on $A$: start a new component at the
first unlabelled node, flood its neighbours, repeat. It returns a label per node
and the count, and the demo asserts that the count equals the nullity of both
Laplacians — a purely algebraic statement confirmed by a purely combinatorial
one.

**`spectral_gap`** is $\lambda_2$, the smallest positive eigenvalue when the
graph is connected and zero when it is not. It is the quantity every spectral
partitioning method thresholds or sorts by, and the one number that says whether
a graph is one piece or several.

The seven fixtures, measured:

```text
  graph                      n   m     deg  comp     gap  lam_max
  path 5                     5   4     1/2      1  0.3820   3.6180
  cycle 6                    6   6     2/2      1  1.0000   4.0000
  complete 5                 5  10     4/4      1  5.0000   5.0000
  star 4                     5   4     1/4      1  1.0000   5.0000
  barbell                    6   7     2/3      1  0.4384   4.5616
  2 triangles + isolated     7   6     0/2      3  0.0000   3.0000
  grid 3x3                   9  12     2/4      1  1.0000   6.0000
```

The gap separates the connected from the disconnected and orders the connected
ones by how easily they fall apart: the barbell, two triangles joined by a
single bridge, has a smaller gap than the cycle even though it has more edges.
The star has a gap of 1 with a maximum eigenvalue of 5, a spread that says its
spectrum is dominated by the hub.

## Derivation

### The Laplacian and its quadratic form

With $D=\mathrm{diag}(d)$ and $d_i=\sum_j w_{ij}$, define $L=D-A$. For any vector
$x$,

$$x^\top Lx=\sum_i d_i x_i^2-\sum_{i,j}w_{ij}x_ix_j
=\sum_{i<j}w_{ij}\,(x_i-x_j)^2 \qquad (2)$$

The last step uses symmetry: each edge contributes $w_{ij}(x_i^2+x_j^2)$ to the
diagonal and $-2w_{ij}x_ix_j$ to the off-diagonal. The identity is the discrete
Dirichlet energy. It has three immediate consequences:

- $x^\top Lx\ge0$, so $L$ is positive semidefinite;
- $x^\top Lx=0$ exactly when $x$ is constant on every connected component;
- $L\mathbf{1}=0$, so the constant vector spans the null space of a connected
  graph.

The demo checks (2) numerically on every fixture, with a random $x$, against a
direct sum over edges.

### Nullity counts components

Suppose $Lx=0$. Then $x^\top Lx=0$, and (2) forces $x_i=x_j$ on every edge, hence
on every connected component. So the null space is spanned by the indicator
vectors of the components, and

$$\dim\ker L=\text{number of connected components} \qquad (3)$$

This is why the zero eigenvalue has multiplicity three on the graph of two
triangles plus an isolated node: there are three pieces, and three independent
vectors that are constant on one piece and zero elsewhere. The same statement
holds for the normalised Laplacian, because it is similar to $D^{-1}L$ (below).

### The gap and the extreme eigenvalues

If the graph is connected, $\lambda_2>0$; if it has $k$ components,
$\lambda_2=0$ with multiplicity $k-1$ beyond the first. The largest eigenvalue
is bounded by the largest degree:

$$\lambda_{\max}\le 2\,d_{\max} \qquad (4)$$

by Gershgorin's theorem, since the diagonal of $L$ is $d_i$ and the off-diagonal
absolute row sum is also $d_i$. Equality holds for the complete graph, where
$L=nI-J$ has eigenvalues $0$ and $n$ (with multiplicity $n-1$). The demo asserts
(4) on all fixtures and the closed forms

$$\lambda_k(C_n)=2-2\cos\frac{2\pi k}{n},\qquad
\lambda_k(P_n)=2-2\cos\frac{\pi k}{n} \qquad (5)$$

with $k=0,\dots,n-1$. For the complete graph $K_n$ the spectrum is $0$ and $n$
repeated $n-1$ times; for the star $K_{1,m}$ it is $0$, $1$ repeated $m-1$ times,
and $m+1$.

### The normalised Laplacian

Define $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$. For a graph with no isolated
nodes it factors as

$$L_{\mathrm{sym}}=D^{1/2}\,(D^{-1}L)\,D^{-1/2} \qquad (6)$$

so it is similar to the random-walk Laplacian $D^{-1}L$ and has the same
spectrum. Being similar is what makes it symmetric and therefore a job for
`eigh`. Its eigenvalues lie in $[0,2]$: the lower bound is positive
semidefiniteness (it is $I$ minus a similarity of $A$), and the upper bound
follows from $\lambda_{\max}(D^{-1}A)\le1$ by Gershgorin on the row-normalised
matrix. The upper bound is attained exactly when the graph is bipartite.

The demo checks the factorisation on the path, the bound on every fixture, and
the trace identity $\mathrm{tr}(L_{\mathrm{sym}})=\#\{i:d_i>0\}$ — one per
non-isolated node, because the diagonal of $I-D^{-1/2}AD^{-1/2}$ is 1 where the
degree is positive and 0 where it is not.

### Cheeger: how the gap bounds a cut

For a subset $S$ of nodes, let $\mathrm{cut}(S)$ be the total weight of edges
leaving $S$ and $\mathrm{vol}(S)$ the sum of degrees in $S$. The Cheeger constant
is the best such ratio,

$$h(G)=\min_{S}\frac{\mathrm{cut}(S)}{\min(\mathrm{vol}(S),
\mathrm{vol}(\bar S))} \qquad (7)$$

and the gap of the normalised Laplacian sandwiches it:

$$\frac{\lambda_2}{2}\le h(G)\le\sqrt{2\lambda_2} \qquad (8)$$

A small gap therefore means a cheap cut exists, and a large gap means every cut
is expensive. The bounds are loose by a square root, but they are the reason
spectral partitioning works at all: sorting by the Fiedler vector and cutting at
the best prefix — the *sweep cut* — is guaranteed to be within the right-hand
side of optimal.

### The Fiedler vector and the sweep

Let $v$ be the eigenvector of $\lambda_2$. Since $Lv=\lambda_2v$, the energy
identity (2) gives

$$v^\top Lv=\lambda_2\|v\|^2=\sum_{i<j}w_{ij}(v_i-v_j)^2 \qquad (9)$$

so $v$ is the non-constant vector of unit length that minimises the disagreement
across edges. Large $|v_i-v_j|$ is expensive, which is why neighbouring nodes
get similar values and the sign pattern is a partition. The exact minimiser of
the cut is NP-hard; the eigenvector is the relaxation, and the demo shows it
recovering the bridge of the barbell exactly.

Two caveats the demo respects. The sign of $v$ is arbitrary, so only the
partition is meaningful. And when $\lambda_2$ is repeated — the star has
multiplicity $m-1$, the complete graph $n-1$ — the eigenvector is not unique and
the "Fiedler partition" is one of many; the demo uses the path and the barbell,
where the gap is simple.

### Spanning trees from a cofactor

Kirchhoff's matrix-tree theorem says that for a connected graph, any cofactor of
$L$ — delete one row and the matching column — has determinant equal to the
number of spanning trees:

$$\tau(G)=\det L_{11} \qquad (10)$$

The demo evaluates it on five graphs and gets $1$ for the path, $6$ for the
cycle, $125=5^3$ for $K_5$ (Cayley's formula $n^{n-2}$), $1$ for the star and
$192$ for the 3x3 grid. For the disconnected graph the determinant is zero,
which is the same statement as (3) seen from another angle.

## Code walkthrough

The class stores the edge list and the weights, and materialises matrices on
demand. Construction is where the conventions are enforced:

```python
        if e.size == 0:
            e = np.zeros((0, 2), dtype=int)
        else:
            if e.ndim != 2 or e.shape[1] != 2:
                raise ValueError("edges must be a list of (i, j) pairs")
            if not np.issubdtype(e.dtype, np.integer):
                raise ValueError("edge endpoints must be integers")
            e = e.astype(int)
            if e.min() < 0 or e.max() >= self.n:
                raise ValueError(f"edge endpoints must lie in [0, {self.n})")
            if np.any(e[:, 0] == e[:, 1]):
                raise ValueError("self-loops are not supported")
            if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
                raise ValueError("duplicate edges; merge them first")
```

The empty case is handled first so that an edgeless graph is a legal object. The
duplicate check canonicalises each pair with `min`/`max`, so $(i,j)$ and $(j,i)$
count as the same edge.

The matrices themselves are short:

```python
    def adjacency(self) -> np.ndarray:
        """(n, n) symmetric matrix, 0 on the diagonal, weights off it."""
        a = np.zeros((self.n, self.n))
        i, j = self.edges[:, 0], self.edges[:, 1]
        a[i, j] = self.weights
        a[j, i] = self.weights
        return a

    def degrees(self) -> np.ndarray:
        """(n,) weighted degree of every node, isolated nodes included."""
        d = np.zeros(self.n)
        np.add.at(d, self.edges[:, 0], self.weights)
        np.add.at(d, self.edges[:, 1], self.weights)
        return d
```

`np.add.at` rather than `d[i] += w` is not a style choice: fancy-indexed
augmented assignment would drop all but the last contribution when a node
appears several times, which is every node of degree two or more.

```python
    def laplacian(self) -> np.ndarray:
        """D - A: row sums zero, positive semidefinite."""
        return np.diag(self.degrees()) - self.adjacency()

    def normalized_laplacian(self) -> np.ndarray:
        """I - D^{-1/2} A D^{-1/2}, with a 0 row for an isolated node.

        The usual definition puts 1 on the diagonal of an isolated node; this
        one puts 0, so that every zero eigenvalue still means one component.
        """
        d = self.degrees()
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
        sym = -(inv[:, None] * self.adjacency() * inv[None, :])
        np.fill_diagonal(sym, (d > 0).astype(float))
        return sym
```

The outer product `inv[:, None] * A * inv[None, :]` is $D^{-1/2}AD^{-1/2}$; the
negative sign builds $-D^{-1/2}AD^{-1/2}$, and `fill_diagonal` writes the $I$
part only where the degree is positive. That single choice is what keeps the
nullity equal to the component count on graphs with isolated nodes.

Components are a plain depth-first flood on the adjacency:

```python
    def components(self) -> tuple:
        """(labels, k): component id per node in 0..k-1, and k itself."""
        a = self.adjacency()
        labels = -np.ones(self.n, dtype=int)
        k = 0
        for start in range(self.n):
            if labels[start] >= 0:
                continue
            labels[start] = k
            stack = [start]
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(a[u] > 0):
                    if labels[v] < 0:
                        labels[v] = k
                        stack.append(int(v))
            k += 1
        return labels, k
```

`labels` doubles as the visited array: `-1` means unvisited, anything else is a
component id. The inner loop asks the matrix, not the edge list, which keeps the
code the same whether the graph is stored as edges or given as a matrix.

The spectrum, the gap and the Fiedler vector are three calls into LAPACK's
symmetric eigensolver:

```python
    def spectrum(self, normalized: bool = False) -> np.ndarray:
        """Sorted eigenvalues of the (normalised) Laplacian."""
        matrix = (self.normalized_laplacian() if normalized
                  else self.laplacian())
        return np.linalg.eigvalsh(matrix)

    def spectral_gap(self, normalized: bool = False) -> float:
        """Second-smallest eigenvalue: 0 when disconnected."""
        if self.n < 2:
            raise ValueError("a spectral gap needs at least two nodes")
        return max(float(self.spectrum(normalized)[1]), 0.0)

    def fiedler(self) -> np.ndarray:
        """Eigenvector of the second-smallest Laplacian eigenvalue."""
        if self.n < 2:
            raise ValueError("a Fiedler vector needs at least two nodes")
        if not self.is_connected():
            raise ValueError("the Fiedler vector is ambiguous when disconnected")
        _, vectors = np.linalg.eigh(self.laplacian())
        v = vectors[:, 1]
        return v if v[0] >= 0 else -v
```

`eigvalsh` is enough when only eigenvalues are wanted; `eigh` is needed for the
vector. The clamp in `spectral_gap` turns a round-off $-10^{-16}$ into exactly
zero, which is what makes "gap is zero exactly when disconnected" a usable test.
The sign flip in `fiedler` canonicalises the arbitrary sign, so the demo's
partition is reproducible.

Finally, the variant table is a dispatch over the six objects, so the ids in the
catalogue are executable:

```python
    def build(self, variant: str = "adjacency"):
        """Return the object named by `variant`; see VARIANTS."""
        if variant == "adjacency":
            return self.adjacency()
        if variant == "degrees":
            return self.degrees()
        if variant == "laplacian":
            return self.laplacian()
        if variant == "normalized_laplacian":
            return self.normalized_laplacian()
        if variant == "components":
            return self.components()
        if variant == "spectral_gap":
            return self.spectral_gap()
        raise ValueError(f"unknown variant {variant!r}")
```

## Complexity

With $n$ nodes, $m$ edges and dense storage:

| Quantity | Cost |
|:--|:--|
| adjacency materialisation | $O(n^2+m)$ time, $O(n^2)$ memory |
| degrees | $O(n+m)$ |
| Laplacian | $O(n^2)$ |
| components (BFS) | $O(n+m)$ |
| all eigenvalues | $O(n^3)$, $O(n^2)$ memory |
| one eigenvector | $O(n^3)$ dense, $O(n^2)$ per Lanczos step |
| one quadratic form | $O(m)$ |
| spanning-tree determinant | $O(n^3)$ |

Dense storage is the honest choice for a numpy-only atom and the wrong one for a
real graph: a million edges would need $10^{12}$ cells. The algorithms are all
sparse-friendly — BFS is $O(n+m)$, and `eigsh` with a shift would find the gap in
$O(m)$ per iteration — but the implementations here use the dense routines
because the fixtures are tiny and the point is the identity, not the scale.

## Failure modes

**Self-loops change the degree convention.** A loop at $i$ adds $2w$ to the
degree (once for each endpoint) but only $w$ to $A_{ii}$, so $L=D-A$ no longer
has zero row sums unless you are careful. The atom rejects loops instead of
picking a convention silently.

**Duplicate edges are a multigraph.** Summing parallel edges is defensible, but
it changes the spectrum and the spanning-tree count. Rejecting them keeps every
identity in this document true without a hidden merge step.

**Zero-degree nodes break the normalised Laplacian.** $D^{-1/2}$ has a $1/0$ in
it, and the usual repair — a 1 on the diagonal — makes an isolated node look like
a component of its own with eigenvalue 1. This atom uses 0, so the nullity
statement survives, at the cost of a trace that counts neighbours rather than
nodes.

**A repeated $\lambda_2$ makes the Fiedler vector arbitrary.** On the star the
eigenvalue 1 has multiplicity $m-1$, and on $K_n$ the eigenvalue $n$ has
multiplicity $n-1$; any orthonormal basis of that eigenspace is as valid as any
other, so the "partition" can isolate one leaf, split the leaves in half, or
anything between. The demo deliberately partitions the path and the barbell,
where $\lambda_2$ is simple, and asserts only the cut size on the rest.

**Round-off blurs connected from disconnected.** A disconnected graph has
$\lambda_2=0$ in exact arithmetic, but `eigvalsh` returns something like
$10^{-16}$. Comparing to zero directly would call a three-component graph
connected. The code clamps and the demo compares against `1e-8` for the nullity,
which is the right kind of tolerance: relative to $\lambda_{\max}$, not absolute.

**The sweep cut is not the minimum cut.** The Fiedler partition is the solution
of a relaxation; the Cheeger bounds allow it to be a square root away from the
optimal ratio. On the barbell it happens to find the bridge exactly, which is
the good case, not a guarantee.

**Directed graphs need a different matrix.** For a directed graph $A$ is not
symmetric, $L=D-A$ is not symmetric, and "the spectrum" depends on whether you
mean the random-walk Laplacian $I-D^{-1}A$ (complex eigenvalues, stationary
distribution) or its symmetrised cousin. This atom handles undirected graphs
only; `pagerank` is where the directed case lives.

**Dense spectra do not scale.** `eigh` on a 100k-node graph is not slow, it is
impossible. Production spectral partitioning uses Lanczos with a shift-invert,
multilevel coarsening, or both. The identities still hold; only the algorithm
changes.

## Applications

- **Spectral clustering.** The first $k$ eigenvectors of $L_{\text{sym}}$ embed
  nodes so that $k$-means finds a good partition. The gap decides whether $k$
  components are really there.
- **Graph partitioning and load balancing.** The Fiedler sweep cut is the
  classical bisection heuristic, and the reason Pothen, Simon and Liou's paper
  is cited by every mesh partitioner.
- **Diffusion and smoothing.** $x\mapsto(I-\alpha L)x$ is one step of heat flow;
  repeating it is the graph analogue of a Gaussian blur, and the basis of
  diffusion maps.
- **Consensus and opinion dynamics.** $\dot x=-Lx$ drives every connected
  component to its average, and $x^\top Lx$ is the total disagreement — a
  Lyapunov function for the process.
- **Semi-supervised learning.** Label propagation solves a Laplacian system, and
  the harmonic solution is exactly the minimiser of (2) with clamped labels.
- **Network reliability.** The matrix-tree theorem turns spanning-tree counting
  into a determinant, and effective resistance — another Laplacian inverse —
  measures how redundant a connection is.
- **The substrate for GNNs.** Every message-passing layer in the rest of this
  folder is a learned function of $A$ or $L$; the normalised adjacency
  $D^{-1/2}AD^{-1/2}$ in `gcn` is one line away from $L_{\text{sym}}$.

## References

- Kirchhoff, *Über die Auflösung der Gleichungen, auf welche man bei der
  Untersuchung der linearen Vertheilung galvanischer Ströme geführt wird*,
  Annalen der Physik, 1847.
- Fiedler, *Algebraic connectivity of graphs*, Czechoslovak Mathematical
  Journal, 1973.
- Cheeger, *A lower bound for the smallest eigenvalue of the Laplacian*, 1970.
- Pothen, Simon & Liou, *Partitioning sparse matrices with eigenvectors of
  graphs*, SIAM Journal on Matrix Analysis, 1990.
- Mohar, *The Laplacian spectrum of graphs*, in Graph Theory, Combinatorics, and
  Applications, 1991.
- Chung, *Spectral Graph Theory*, AMS, 1997.
- Shi & Malik, *Normalized cuts and image segmentation*, IEEE TPAMI, 2000.
- Spielman, *Spectral graph theory*, lecture notes, Yale, 2007.
- von Luxburg, *A tutorial on spectral clustering*, Statistics and Computing,
  2007.
