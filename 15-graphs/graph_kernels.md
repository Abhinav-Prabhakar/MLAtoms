# Graph kernels — whole-graph similarity without a GNN

Before message passing, graph classification was done with kernels. A kernel
is a similarity function \(k(G,G')\) that is symmetric and positive
semidefinite; the latter condition guarantees that the matrix of pairwise
similarities is a Gram matrix, so a linear model on an implicit feature space
can be learned by solving a linear system. Graph kernels define that feature
space by counting substructures: colours, walks, shortest paths, or small
induced subgraphs.

This atom implements four of them and a shared kernel ridge regression
classifier. `wl_subtree` is the Weisfeiler–Lehman subtree kernel: run colour
refinement for a few rounds and take the linear kernel on the concatenated
colour histograms. `random_walk` sums over pairs of walks of equal length in
the direct product graph, with a geometric discount. `shortest_path` compares
all pairs of connected shortest paths with a Gaussian kernel on their lengths
and an exact match on endpoint labels. `graphlet` counts induced subgraphs of
size \(k\) up to isomorphism and takes the linear kernel on the normalised
counts.

The demo checks each kernel against a closed form, verifies symmetry,
positive semidefiniteness, and permutation invariance, and then classifies a
small dataset of clique-core and star-core graphs. All four variants reach
1.000 on the held-out graphs. A separate pair of five-node graphs shows the
graphlet blind spot: their three-node graphlet distributions are identical,
so the \(k=3\) kernel cannot separate them, while the \(k=4\) kernel can.

## Intuition

A kernel answers one question: how similar are two graphs? The answer has to
be symmetric, and it has to come from an inner product in some feature space.
The second requirement is what makes the kernel usable. If
\(k(G,G')=\langle\phi(G),\phi(G')\rangle\), then a linear model in
\(\phi\)-space can be written entirely in terms of kernel evaluations, without
ever computing \(\phi\).

```text
   graph G                    graph G'
      |                          |
      v                          v
   phi(G) ------------------> phi(G')       k(G,G') = <phi(G), phi(G')>
       \                        /
        \                      /
         Gram matrix K_ij = k(G_i, G_j)
                    |
          kernel ridge regression
                    |
             class predictions
```

The four variants differ in what \(\phi\) counts. The WL kernel counts
coloured neighbourhood patterns; it is the kernel counterpart of a GIN, and
it inherits the same 1-WL ceiling. The random walk kernel counts matching
walks in the product graph; it is sensitive to cycles and to the local
connectivity around every pair of nodes. The shortest-path kernel counts
pairs of nodes at each distance, which makes it a global descriptor. The
graphlet kernel counts small induced subgraphs, which makes it sensitive to
motifs that 1-WL cannot see, such as triangles and chordless cycles.

Explicit feature maps (WL, graphlet) are interpretable and cheap to evaluate
once the features are built. Implicit kernels (random walk, shortest path)
compare every pair of substructures and are cubic or worse in the graph size,
but they can capture interactions that a fixed histogram misses. The price of
all four is the same: an \(N\times N\) kernel matrix for \(N\) graphs, and no
learning of the representation itself.

## Variants

- **`wl_subtree`** — \(h\) rounds of 1-WL colour refinement, with one shared
  colour vocabulary across the dataset; the feature vector is the
  concatenation of the colour histograms at every round. Hyperparameter:
  `rounds`.
- **`random_walk`** — the exact geometric-series kernel on the direct product
  graph, with node labels restricting the product to matching pairs.
  Hyperparameter: `decay` (written \(\lambda\) below).
- **`shortest_path`** — all-pairs BFS distances, a Gaussian kernel on the
  distance difference, and an exact match on the unordered endpoint labels.
  Hyperparameter: `gamma`.
- **`graphlet`** — induced subgraph counts of size \(k\in\{3,4,5\}\), each
  normalised by \(\binom{n}{k}\), compared with a linear kernel. Node labels
  are ignored. Hyperparameter: `k`.

All four feed the same classifier: kernel ridge regression with one-hot
targets and a ridge penalty. The graph contract is simpler than in the GNN
atoms: a graph is `(n, edges, labels)`, where `labels` is a one-dimensional
integer array of length \(n\). There are no continuous node features; the
kernels use labels, topology, or both.

## Derivation

### Kernels and positive semidefiniteness

A symmetric function \(k:\mathcal{G}\times\mathcal{G}\to R\) is positive
semidefinite when, for every finite set of graphs \(G_1,\dots,G_N\) and every
vector \(c\in R^N\),

$$
\sum_{i=1}^{N}\sum_{j=1}^{N} c_i c_j\, k(G_i,G_j) \ge 0.
\\qquad (1)$$

Equivalently, the Gram matrix \(K_{ij}=k(G_i,G_j)\) has no negative
eigenvalues. If a feature map \(\phi\) exists with

$$
k(G,G') = \langle \phi(G), \phi(G') \rangle,
\\qquad (2)$$

then (1) follows from \(\|\sum_i c_i\phi(G_i)\|^2\ge 0\). Every kernel in this
atom either has an explicit feature map or is checked numerically in the
demo. A non-negative combination of kernels is again a kernel:

$$
k(G,G') = \sum_{m=1}^{M} w_m\, k_m(G,G'), \quad w_m \ge 0.
\\qquad (3)$$

That closure property is why kernels compose: a node kernel times an edge
kernel times a walk kernel is still a kernel, and the product of PSD matrices
is PSD entrywise (the Schur product theorem).

### The Weisfeiler–Lehman subtree kernel

The WL subtree kernel runs the colour refinement of the GIN atom for \(h\)
rounds. Start with the node label as the initial colour, then repeatedly hash
the current colour together with the multiset of neighbour colours:

$$
c_v^{(t+1)}
= \mathrm{HASH}\!\left(c_v^{(t)},\;
\{c_u^{(t)} : u\in\mathcal{N}(v)\}\right).
\\qquad (4)$$

The braces are a multiset: order is irrelevant, multiplicity is not. After
each round, record the histogram of colours. The feature vector concatenates
the histograms of every round:

$$
\phi_{\mathrm{WL}}(G)
= \left(\mathrm{hist}(c^{(0)}), \dots, \mathrm{hist}(c^{(h)})\right),
\\qquad (5)$$

and the kernel is the dot product of two such vectors:

$$
k_{\mathrm{WL}}(G,G')
= \sum_{t=0}^{h}\sum_{c} n_t(G,c)\, n_t(G',c),
\\qquad (6)$$

where \(n_t(G,c)\) is the number of nodes of colour \(c\) at round \(t\). The
kernel is PSD by construction because it is a linear kernel on an explicit
feature map.

The colour vocabulary must be shared across the dataset, or the same colour
would receive different coordinates in different graphs. The implementation
processes all graphs round by round with a single dictionary, so a signature
always maps to the same integer. At test time the training vocabulary is
fixed; a colour that was never seen is dropped, which is the usual
transductive behaviour of a kernel method.

The ceiling is inherited from 1-WL. Two graphs that 1-WL cannot distinguish
receive the same histograms at every round, so their kernel value equals their
self-kernel and no downstream classifier can separate them. The GIN atom
derives that ceiling; the kernel is the same partition observed through a
different lens.

### The random walk kernel

The direct product of two graphs has one vertex per pair of vertices and one
edge per pair of edges:

$$
V_\times = V\times V', \qquad
((v,v'),(u,u'))\in E_\times
\iff
(v,u)\in E \text{ and } (v',u')\in E'.
\\qquad (7)$$

Its adjacency is the Kronecker product of the two adjacency matrices:

$$
A_\times = A \otimes A'.
\\qquad (8)$$

A walk of length \(k\) in the product graph is exactly a pair of walks of
length \(k\), one in each graph, that take the same sequence of steps. The
random walk kernel sums over all such pairs with a geometric discount:

$$
k_{\mathrm{RW}}(G,G')
= \sum_{k=0}^{\infty}\lambda^k\,
\mathbf{1}^{\top} A_\times^k \mathbf{1}
= \mathbf{1}^{\top}(I-\lambda A_\times)^{-1}\mathbf{1}.
\\qquad (9)$$

The series converges when the discount is smaller than the inverse spectral
radius of the product adjacency:

$$
\lambda\,\rho(A_\times) < 1.
\\qquad (10)$$

The implementation checks (10) for every pair and raises if it fails; near
the boundary the linear system is ill-conditioned. Node labels enter through
a mask: only product vertices \((v,v')\) with equal labels are kept, and the
solution vector has one entry per surviving pair. A graph with no matching
label pair contributes zero, because it has no length-zero walk to count.

The length-zero term is the number of matching label pairs, so even two
edgeless graphs have a nonzero kernel: \(k=n n'\). Longer walks add the
connectivity. The kernel is expensive: the product graph has \(nn'\) vertices,
so building and solving the system costs \(O((nn')^3)\) per pair.

### The shortest-path kernel

For every ordered pair of nodes, compute the number of edges on a shortest
path:

$$
d_{ij} = \text{number of edges on a shortest path from } i \text{ to } j.
\\qquad (11)$$

The shortest-path kernel compares every connected unordered pair in the first
graph with every connected unordered pair in the second:

$$
k_{\mathrm{SP}}(G,G')
= \sum_{i<j}\sum_{k<l}
e^{-\gamma(d_{ij}-d_{kl})^2}\,
\delta\!\left(\{\ell_i,\ell_j\},\{\ell_k,\ell_l\}\right),
\\qquad (12)$$

where \(\ell_i\) is the label of node \(i\) and \(\delta\) is one when the
unordered label pairs agree. The exponential is a Gaussian kernel on the
distance difference, so paths of similar length contribute almost one and
paths of very different length contribute almost zero. The label match keeps
the kernel from comparing a carbon–nitrogen path with a carbon–carbon path.

The kernel is PSD because it is a sum of products of PSD kernels: the
Gaussian on \(R\) is PSD, the delta on the label-pair space is PSD, and the
product of PSD kernels is PSD. Pairs in different connected components have
infinite distance and are skipped; a graph with no edges therefore has an
all-zero feature vector for this kernel. That is a real limitation, not an
implementation shortcut.

All-pairs BFS costs \(O(n(n+m))\). The double sum costs
\(O(n^2(n')^2)\) per pair, which is the dominant term for dense graphs.

### The graphlet kernel

A graphlet is a small induced subgraph. For a fixed size \(k\), enumerate
every \(k\)-subset of vertices, take the induced adjacency matrix, and
classify it up to permutation. The feature vector is the normalised count of
each isomorphism type:

$$
\phi_k(G)_c
= \frac{1}{\binom{n}{k}}
\#\left\{S\subseteq V : |S|=k,\ \mathrm{canon}(G[S])=c\right\},
\\qquad (13)$$

and the kernel is the linear kernel on those vectors:

$$
k_{\mathrm{graphlet}}(G,G')
= \langle \phi_k(G), \phi_k(G') \rangle.
\\qquad (14)$$

The normalisation makes the vector a probability distribution over graphlet
types, so graphs of different sizes are comparable and the self-kernel is at
most one. The canonical form is the lexicographically smallest upper triangle
over all permutations of the \(k\) vertices:

$$
\mathrm{canon}(A)
= \min_{\pi\in S_k}
\mathrm{bits}\!\left(A_{\pi(1)\pi(2)}, \dots, A_{\pi(k-1)\pi(k)}\right).
\\qquad (15)$$

For \(k=3\), the four possible bitstrings are \(000\) (empty), \(001\) (one
edge), \(011\) (a path of length two), and \(111\) (a triangle). For \(k=4\)
there are eleven types. The brute-force canonicalisation costs \(k!\) per
subset, which is fine for \(k\le 5\) and small graphs; larger \(k\) needs a
nauty-style canonical labelling or a precomputed table.

The kernel ignores node labels. A labelled variant would count coloured
graphlets, at the price of a much larger vocabulary. The unlabelled version is
the classical graphlet kernel of Shervashidze et al.

### Kernel ridge regression

The classifier is the representer theorem in its simplest form. Minimise

$$
\min_{f\in\mathcal{H}}
\sum_{i=1}^{N}\|f(G_i)-y_i\|^2 + \mu\|f\|_{\mathcal{H}}^2
\\qquad (16)$$

over the reproducing kernel Hilbert space of \(k\). The solution is a finite
linear combination of kernel evaluations at the training graphs:

$$
f(G) = \sum_{i=1}^{N}\alpha_i\, k(G,G_i).
\\qquad (17)$$

Substituting (17) into (16) and setting the derivative to zero gives the
linear system

$$
\alpha = (K+\mu I)^{-1}Y,
\\qquad (18)$$

where \(K\) is the training Gram matrix and \(Y\) holds the targets. The
ridge term makes the system positive definite even when \(K\) is singular,
which happens whenever two training graphs are identical or the feature map
has more dimensions than training examples.

For multiclass classification the targets are one-hot:

$$
Y_{ic} = 1 \iff y_i = c.
\\qquad (19)$$

The prediction is the class with the largest score:

$$
\hat{c}(G)
= \arg\max_{c}\;
\sum_{i=1}^{N}\alpha_{ic}\, k(G,G_i).
\\qquad (20)$$

This is kernel ridge regression, not a Gaussian process: there is no
likelihood and no posterior over functions. The scores are not calibrated
probabilities, and a large ridge value shrinks them towards zero. The
classifier is still a strong baseline on small graph datasets, and it makes
the kernel comparison clean because every variant uses the same head.

## Code walkthrough

### The graph contract

`_check_graph` is the same contract as the GNN atoms, with a label vector
instead of a feature matrix:

```python
def _check_graph(graph) -> tuple:
    """Validate one (n, edges, labels) graph and normalise its arrays."""
    if not isinstance(graph, (tuple, list)) or len(graph) != 3:
        raise ValueError("a graph is a (n, edges, labels) triple")
    n, edges, labels = graph
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be an integer >= 1")
    n = int(n)
    e = np.asarray(list(edges))
    if e.size == 0:
        e = np.zeros((0, 2), dtype=int)
    elif e.ndim != 2 or e.shape[1] != 2:
        raise ValueError("edges must be a list of (i, j) pairs")
    if e.size and not np.issubdtype(e.dtype, np.integer):
        raise ValueError("edge endpoints must be integers")
    e = e.astype(int)
    if e.size and (e.min() < 0 or e.max() >= n):
        raise ValueError(f"edge endpoints must lie in [0, {n})")
    if e.size and np.any(e[:, 0] == e[:, 1]):
        raise ValueError("self-loops are not part of this graph")
    if len({(min(int(a), int(b)), max(int(a), int(b))) for a, b in e}) != len(e):
        raise ValueError("duplicate edges; merge them first")
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != n:
        raise ValueError(f"labels must have shape ({n},)")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be integers")
    return n, e, y.astype(int)
```

The edges are undirected and simple: self-loops and duplicates are rejected.
The labels are integers, but nothing in the contract restricts them to a
small alphabet. The kernels that use labels compare them for equality, so any
hashable integer vocabulary works.

### The WL feature map

`_wl_histories` is the only place where colours are assigned. It processes
all graphs together, round by round, so a signature always receives the same
integer:

```python
def _wl_histories(graphs, rounds: int, vocab=None, allow_new: bool = True):
    """Colour histories for every graph, sharing one colour vocabulary.

    Returns a list of per-graph histories, the vocabulary, and the number of
    colours. A colour that is absent from a fixed vocabulary is encoded as -1
    and later ignored.
    """
    if vocab is None:
        vocab = {}
    nbrs = [_nbrs(n, e) for n, e, _ in graphs]
    colours = []
    for n, _, labels in graphs:
        row = []
        for v in range(n):
            sig = (int(labels[v]),)
            if sig in vocab:
                row.append(vocab[sig])
            elif allow_new:
                row.append(vocab.setdefault(sig, len(vocab)))
            else:
                row.append(-1)
        colours.append(row)
    histories = [[list(row)] for row in colours]
    for _ in range(rounds):
        new = []
        for (n, _, _), nb, row in zip(graphs, nbrs, colours,
                                      strict=True):
            out = []
            for v in range(n):
                sig = (row[v], tuple(sorted(row[u] for u in nb[v])))
                if sig in vocab:
                    out.append(vocab[sig])
                elif allow_new:
                    out.append(vocab.setdefault(sig, len(vocab)))
                else:
                    out.append(-1)
            new.append(out)
        colours = new
        for g, row in enumerate(colours):
            histories[g].append(list(row))
    return histories, vocab, len(vocab)
```

The initial signature is `(label,)`, so the label is the colour at round
zero. Each later signature is a pair: the node's current colour and the
sorted tuple of its neighbours' colours. The nested tuple is canonical
without hashing the neighbour multiset separately; sorting the tuple removes
the order.

`allow_new` controls the transductive split. During training it is true and
new signatures extend the vocabulary. At test time it is false; an unseen
signature becomes \(-1\), and `_wl_matrix` skips it:

```python
def _wl_matrix(histories, width: int) -> np.ndarray:
    phi = np.zeros((len(histories), width))
    for g, levels in enumerate(histories):
        for row in levels:
            for colour in row:
                if colour >= 0:
                    phi[g, colour] += 1.0
    return phi
```

Each graph gets one row, and every colour occurrence at every round adds one
to its coordinate. The width is the size of the shared vocabulary, so the
feature matrix is dense; for a large dataset a sparse matrix would be
better, but the arithmetic is the same.

### The random walk kernel

`_product_kernel` builds the product graph with `np.kron`, filters the
vertices by label, and solves the resolvent system:

```python
def _product_kernel(g1, g2, decay: float) -> float:
    """Exact random-walk kernel on the direct product graph."""
    n1, e1, l1 = g1
    n2, e2, l2 = g2
    a1 = _dense_adjacency(n1, e1)
    a2 = _dense_adjacency(n2, e2)
    product = np.kron(a1, a2)
    mask = np.array(
        [l1[i] == l2[j] for i in range(n1) for j in range(n2)], dtype=bool
    )
    if not mask.any():
        return 0.0
    product = product[np.ix_(mask, mask)]
    m = product.shape[0]
    radius = float(np.max(np.abs(np.linalg.eigvalsh(product))))
    if decay * radius >= 1.0:
        raise ValueError(
            "decay times the product spectral radius must be < 1"
        )
    rhs = np.ones(m)
    solution = np.linalg.solve(np.eye(m) - decay * product, rhs)
    return float(rhs @ solution)
```

The Kronecker product is exactly (8): row \(i n'+j\) of the product
corresponds to the pair \((i,j)\). The mask is a boolean vector in the same
row order; `np.ix_(mask, mask)` keeps both the rows and the columns of the
matching pairs, which is the induced subgraph of the product on those
vertices.

`np.linalg.eigvalsh` is used instead of a general eigenvalue routine because
the product of two symmetric adjacency matrices is symmetric. The spectral
radius is the largest absolute eigenvalue. If the check fails, the geometric
series diverges and the kernel is undefined; raising is better than returning
a number from an ill-conditioned solve.

### The shortest-path kernel

`_distances` is a BFS from every node. Unweighted graphs make BFS the
shortest-path algorithm; a weighted graph would need Dijkstra or Floyd–
Warshall:

```python
def _distances(n: int, edges: np.ndarray) -> np.ndarray:
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    d = np.full((n, n), np.inf)
    for s in range(n):
        d[s, s] = 0.0
        queue = deque([s])
        while queue:
            v = queue.popleft()
            for u in adj[v]:
                if np.isinf(d[s, u]):
                    d[s, u] = d[s, v] + 1.0
                    queue.append(u)
    return d
```

The distance matrix is symmetric for an undirected graph, but the code fills
it from every source anyway. The `np.isinf` test doubles as the visited
check: the first time a node is reached, it gets its final distance.

`_shortest_pairs` turns the matrix into the list that the kernel actually
uses, and `_sp_kernel` compares two such lists:

```python
def _shortest_pairs(graph) -> list:
    """Connected unordered pairs as (distance, sorted label pair)."""
    n, e, labels = graph
    d = _distances(n, e)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(d[i, j]):
                pair = tuple(sorted((int(labels[i]), int(labels[j]))))
                out.append((float(d[i, j]), pair))
    return out
```

```python
def _sp_kernel(g1, g2, gamma: float) -> float:
    pairs1 = _shortest_pairs(g1)
    pairs2 = _shortest_pairs(g2)
    total = 0.0
    for d1, p1 in pairs1:
        for d2, p2 in pairs2:
            if p1 == p2:
                total += np.exp(-gamma * (d1 - d2) ** 2)
    return float(total)
```

Only \(i<j\) is enumerated, so each unordered pair appears once. The label
pair is sorted, which makes the kernel invariant to swapping the two
endpoints. Disconnected pairs are absent from both lists, so they contribute
nothing.

### The graphlet kernel

`_canonical_graphlet` is the brute-force canonical form. It tries every
permutation, reads the upper triangle in the permuted order, and keeps the
lexicographically smallest bitstring:

```python
def _canonical_graphlet(adj: np.ndarray, k: int, cache: dict) -> tuple:
    """Lexicographically smallest upper triangle over all permutations."""
    key = tuple(int(x) for x in adj.ravel())
    if key in cache:
        return cache[key]
    best = None
    for perm in itertools.permutations(range(k)):
        bits = tuple(
            int(adj[perm[i], perm[j]])
            for i in range(k)
            for j in range(i + 1, k)
        )
        if best is None or bits < best:
            best = bits
    cache[key] = best
    return best
```

The cache is keyed by the raw adjacency, not by the canonical form, so two
subsets with the same ordered adjacency matrix share the work. It is
shared between the vocabulary pass and the matrix pass in the constructor.

`_graphlet_vocab` collects the canonical labels over the training graphs and
sorts them, and `_graphlet_matrix` fills the normalised counts:

```python
def _graphlet_vocab(graphs, k: int, cache: dict) -> dict:
    labels = set()
    for n, e, _ in graphs:
        if n < k:
            continue
        a = _dense_adjacency(n, e)
        for nodes in itertools.combinations(range(n), k):
            sub = a[np.ix_(nodes, nodes)]
            labels.add(_canonical_graphlet(sub, k, cache))
    return {lab: i for i, lab in enumerate(sorted(labels))}
```

```python
def _graphlet_matrix(graphs, k: int, vocab: dict, cache: dict) -> np.ndarray:
    phi = np.zeros((len(graphs), len(vocab)))
    for g, (n, e, _) in enumerate(graphs):
        total = math.comb(n, k) if n >= k else 0
        if total == 0:
            continue
        a = _dense_adjacency(n, e)
        for nodes in itertools.combinations(range(n), k):
            sub = a[np.ix_(nodes, nodes)]
            lab = _canonical_graphlet(sub, k, cache)
            index = vocab.get(lab)
            if index is not None:
                phi[g, index] += 1.0 / total
    return phi
```

A graph with fewer than \(k\) nodes contributes a zero row. That is honest:
the graphlet kernel of order \(k\) has no information about a graph that
cannot contain a \(k\)-node graphlet. The normalisation is by the number of
subsets, not by the number of connected subsets; disconnected graphlets are
part of the vocabulary too.

### The kernel machine

The constructor validates the hyperparameters, normalises the graphs, and
builds the explicit feature map for the two linear kernels:

```python
        self.wl_vocab = None
        self.graphlet_vocab = None
        self._graphlet_cache = {}
        self.phi_ = None
        if variant == "wl_subtree":
            histories, self.wl_vocab, width = _wl_histories(
                self.graphs, self.rounds)
            self.phi_ = _wl_matrix(histories, width)
        elif variant == "graphlet":
            self.graphlet_vocab = _graphlet_vocab(
                self.graphs, self.k, self._graphlet_cache)
            self.phi_ = _graphlet_matrix(
                self.graphs, self.k, self.graphlet_vocab,
                self._graphlet_cache)
        self.alpha = None
        self.train_kernel_ = None
```

The two implicit kernels need no feature map. Their `phi_` stays `None`, and
every kernel evaluation builds or solves a product graph on demand.

`kernel_matrix` dispatches on the variant. The explicit kernels multiply two
feature matrices; the implicit ones fill a matrix entry by entry:

```python
    def kernel_matrix(self, a=None, b=None) -> np.ndarray:
        """Kernel matrix between two lists of graphs; defaults to training."""
        ga = self.graphs if a is None else _check_graphs(a)
        gb = ga if b is None else _check_graphs(b)
        if self.variant in ("wl_subtree", "graphlet"):
            phi_a = self._features(ga)
            phi_b = phi_a if b is None else self._features(gb)
            return phi_a @ phi_b.T
        out = np.empty((len(ga), len(gb)))
        for i, left in enumerate(ga):
            for j, right in enumerate(gb):
                if self.variant == "random_walk":
                    out[i, j] = _product_kernel(left, right, self.decay)
                else:
                    out[i, j] = _sp_kernel(left, right, self.gamma)
        return out
```

When `b` is omitted the matrix is square and symmetric. The explicit branch
reuses `phi_a` for the second factor, so the training Gram matrix is a single
matrix product rather than two feature builds.

`fit` solves (18), and `predict` applies (20):

```python
    def fit(self) -> GraphKernel:
        """Solve the kernel ridge regression system."""
        k = self.kernel_matrix(self.graphs)
        k = 0.5 * (k + k.T)
        targets = np.zeros((len(self.graphs), self.n_classes))
        targets[np.arange(len(self.graphs)), self.labels] = 1.0
        system = k + self.ridge * np.eye(len(k))
        self.alpha = np.linalg.solve(system, targets)
        self.train_kernel_ = k
        return self
```

```python
    def predict(self, graphs=None) -> np.ndarray:
        if self.alpha is None:
            raise ValueError("call fit before predict")
        if graphs is None:
            scores = self.train_kernel_ @ self.alpha
        else:
            k = self.kernel_matrix(graphs, self.graphs)
            scores = k @ self.alpha
        return scores.argmax(axis=1)
```

The symmetrisation `0.5 * (k + k.T)` removes the tiny asymmetry that a
pairwise kernel can accumulate from floating-point summation. The one-hot
targets are built with advanced indexing: row \(i\), column `labels[i]` is
set to one. The system is solved once; prediction on the training graphs
reuses the stored Gram matrix, and prediction on new graphs builds the
rectangular kernel against the training set.

### What the demo checks

The WL block pins the kernel to hand values. A triangle and a three-node path
both have three nodes with label zero, so round zero contributes nine to
every entry. At round one the triangle has three copies of the
two-neighbour colour, the path has one copy of it and two copies of the
one-neighbour colour. The shared colour contributes three to the cross
entry:

```text
== WL subtree closed forms ==
  triangle diagonal 18, path diagonal 14, cross 12
```

The random walk block has two closed forms. Two edgeless graphs have only
length-zero walks, so the kernel is the product of their sizes. An edge
against itself is two disjoint edges in the product, each contributing
\(2/(1-\lambda)\), for a total of \(4/(1-\lambda)\):

```text
== random walk closed forms ==
  two empty graphs: 4, 6, 9
  edge against itself 4.210526 (closed form 4.210526)
```

The shortest-path block checks the smallest graphs by hand. An edge has one
pair at distance one; two disjoint edges have two pairs, all mutually
matching, so the diagonal is four and the cross term is two. A three-node
path has two pairs at distance one and one at distance two, so its diagonal
is \(5+4e^{-\gamma}\):

```text
== shortest path closed forms ==
  edge 1.0, two edges 4.0, edge to two edges 2.0
  three-node path diagonal 7.426123 (closed form 7.426123)
```

The graphlet block is the blind spot. A five-node tree and a four-cycle plus
an isolated node have the same counts of empty, one-edge, and path
three-graphlets. Their \(k=3\) feature vectors are identical, so the kernel
cannot separate them. At \(k=4\) the tree and the cycle produce different
types, and the cross kernel drops below the diagonals:

```text
== graphlet blind spot ==
  k=3: identical features, all kernel entries 0.36
  k=4: cross 0.16, diagonals 0.28 and 0.68
```

The positive-semidefiniteness block builds a six-graph dataset of three
clique-core and three star-core graphs, computes the full kernel matrix for
each variant, and checks symmetry and the smallest eigenvalue:

```text
== positive semidefiniteness ==
  wl_subtree    minimum eigenvalue 7.9e+00
  random_walk   minimum eigenvalue 6.5e-05
  shortest_path minimum eigenvalue 2.2e-01
  graphlet      minimum eigenvalue 1.7e-04
```

The WL eigenvalue is large because its Gram matrix is full rank on six
distinct graphs. The random walk and graphlet values are near zero but
positive; the assertion is \(-10^{-9}\), which leaves room for rounding.

The permutation block applies a fixed permutation to the node order of one
graph and checks that every kernel value is unchanged:

```text
== permutation invariance ==
  wl_subtree    86.000000 either way
  random_walk   83.418697 either way
  shortest_path 336.817709 either way
  graphlet      0.189184 either way
```

This is the graph-kernel version of permutation invariance: the node order is
not part of the data, so a kernel that changed under relabelling would be
comparing representations rather than graphs.

The classification block uses six graphs per class. The clique class has a
four-node complete graph as its core and the star class has a four-node star;
both share one of six attachments on the remaining four nodes. The
attachments keep the graph size and the label distribution fixed, so the only
signal is the core. Four graphs per class are used for training and two for
testing:

```text
== clique versus star classification ==
  wl_subtree    train=1.000 test=1.000
  random_walk   train=1.000 test=1.000
  shortest_path train=1.000 test=1.000
  graphlet      train=1.000 test=1.000
```

The random walk uses `decay=0.05` because the clique core has a larger
spectral radius than the star. The shortest-path kernel uses `gamma=0.5`, the
graphlet kernel uses \(k=4\), and the WL kernel uses two rounds. The ridge is
\(10^{-3}\) everywhere.

The refusals block covers the constructor and the inspection API. It checks
the empty graph list, wrong label length, label out of range, one class,
unknown variant, zero rounds, a decay outside \((0,1)\), non-positive gamma,
a graphlet size outside \(\{3,4,5\}\), non-positive ridge, zero nodes,
self-loops, duplicate edges, endpoints out of range, a two-dimensional label
array, non-integer labels, wrong label shapes in `accuracy`, missing labels
for new graphs, a malformed graph passed to `kernel_matrix`, prediction
before `fit`, and a random-walk decay that violates the spectral-radius
condition. The output is

```text
== refusals ==
  25 of 25 malformed calls refused
```

and the script ends with `graph_kernels demo passed`.

## Complexity

Let \(n\) be the number of nodes, \(m\) the number of edges, \(N\) the number
of graphs, \(h\) the number of WL rounds, and \(k\) the graphlet size.

| Kernel | Cost per graph pair | Memory |
|:--|:--|:--|
| WL subtree | \(O(h(n+m+n'+m'))\) | \(O(nh+n'h)\) |
| Random walk | \(O((nn')^3)\) | \(O((nn')^2)\) |
| Shortest path | \(O(n(n+m)+n'(n'+m')+n^2n'^2)\) | \(O(n^2+n'^2)\) |
| Graphlet | \(O(\binom{n}{k}k!+\binom{n'}{k}k!)\) | \(O(n^2)\) |
| Kernel ridge | \(O(N^3+N^2C)\) once | \(O(N^2)\) |

The WL cost is linear in the graph size per round because each round visits
every node and every edge. Building the full Gram matrix for \(N\) graphs is
\(O(N^2h(n+m))\), which is the practical bottleneck for large collections.
The random walk is cubic in the product size, so it is the most expensive
variant and is only usable on small graphs. The shortest-path kernel is
dominated by the double sum over pairs; the BFS preprocessing is cheaper. The
graphlet kernel is combinatorial in \(k\): for \(k=4\) and \(n=30\), there
are 27,405 subsets and 24 permutations each, which is already noticeable;
\(k=5\) multiplies both counts.

The kernel matrix is the other scaling limit. Storing \(N^2\) floats is fine
for a few thousand graphs and impossible for millions. The standard
remedies are the Nyström approximation, random Fourier features for the
shift-invariant kernels, or a switch to a GNN that learns the representation
and processes graphs in mini-batches.

## Failure modes

**The WL kernel has the 1-WL ceiling.** Two graphs that colour refinement
cannot separate receive identical feature vectors, so their kernel value
equals their self-kernel. The six-cycle and two triangles from the GIN atom
are the canonical example. No downstream classifier can recover the
difference; a higher-order WL kernel, a graphlet kernel with a larger \(k\),
or a GNN with substructure features is needed.

**The graphlet kernel has a size-\(k\) blind spot.** The demo's tree and
four-cycle-plus-isolated pair have identical \(k=3\) features and different
\(k=4\) features. Two graphs can match on every graphlet size up to some
\(k_0\) and still differ at \(k_0+1\), as this pair does. In the worst case
no fixed size below \(n\) separates every pair: taking \(k=n-1\) reduces the
question to whether the vertex-deleted subgraphs determine a graph, which is
the reconstruction conjecture. The practical rule is to pick \(k\) large
enough to contain the motif that separates the classes, and to check the
feature vectors rather than assuming that a larger \(k\) is always better.

**Graphlet normalisation loses size.** Dividing by \(\binom{n}{k}\) makes
graphs of different sizes comparable, but it also erases the information that
one graph has more nodes. If size is part of the label, add an explicit size
feature or use unnormalised counts. The same trade-off appears in the WL
kernel, where the histogram counts grow with \(n\).

**Random walk convergence is fragile.** The kernel is only defined for
\(\lambda\rho(A_\times)<1\). Near the boundary the resolvent is
ill-conditioned, and a small change in the graph can move the kernel by a
large amount. The implementation raises rather than returning a bad number,
but the caller still has to choose a decay that works for the largest graph
in the dataset. A decay that is safe for small sparse graphs can fail on a
dense core.

**Long walks are discounted away.** The geometric series gives most of its
weight to short walks. A motif that only appears at length five contributes
\(\lambda^5\), which is tiny for the \(\lambda\) values that keep the system
stable. If long-range structure matters, use a larger decay with a
mean-normalised adjacency, or a different kernel.

**The shortest-path kernel ignores disconnected pairs.** A graph with two
components is described only by the distances inside each component; the
number of components and their sizes are invisible. Two graphs that differ
only in how their components are paired can receive the same kernel. Add a
component-count feature or use a kernel that sees the full adjacency.

**Kernel ridge is not a probabilistic classifier.** The scores are not
calibrated, the ridge term biases them towards zero, and one-hot targets with
an unbalanced training set can favour the majority class. The demo's
balanced six-versus-six split avoids the last problem; a real dataset needs
class weights, a calibrated downstream model, or a proper kernel logistic
regression.

**The WL vocabulary is transductive.** A colour that never appears in
training is dropped at test time, so a new node label can make a test graph
invisible to the kernel. That is acceptable for a fixed graph collection and
wrong for a stream of graphs with new labels. The GNN atoms handle this case
continuously; the kernel does not.

**The kernel matrix is quadratic in the number of graphs.** The demo's
\(12\times12\) matrix is trivial, but a dataset of 100,000 graphs needs
\(10^{10}\) entries. Kernel methods are a small-data tool. For large
collections, use a GNN, a random-feature approximation, or a subset of
landmark graphs.

## Applications

**Molecular property prediction.** The WL subtree kernel is a standard
baseline on MUTAG, PTC, PROTEINS, and the other TU datasets. Atoms are nodes,
bonds are edges, and atom types are labels; the colour refinement counts
labelled neighbourhoods. On small datasets it is often within a few points of
a tuned GNN, and it trains in seconds because the representation is fixed.

**Graph similarity search.** Given a query graph, a kernel matrix ranks a
database by similarity without training a model. The random walk and
shortest-path kernels are natural choices when the query is small and the
database graphs are of moderate size. The graphlet kernel is used for
motif-based retrieval in chemoinformatics and social-network analysis.

**Kernel-based anomaly detection.** A one-class SVM or a kernel density
estimate on a graph kernel flags graphs that are far from the training
distribution. The graphlet kernel is common here because the feature vector
is explicit and the contribution of each graphlet type can be inspected.

**Benchmarking graph neural networks.** The WL kernel is the standard
sanity check for a new GNN architecture. If a GNN does not beat the WL
baseline on a dataset, its extra capacity is not using structure beyond
1-WL. The GIN atom makes the same point from the architecture side; the
kernel makes it from the data side.

**Structured data in bioinformatics and program analysis.** Proteins,
molecules, control-flow graphs, and abstract syntax trees are all small
labelled graphs. Kernels are attractive when the dataset has hundreds or a
few thousand examples and the cost of training a deep model is not justified.
The shortest-path kernel is particularly common for proteins, where the
distance between residues is informative.

## References

1. Gärtner, T., Flach, P., and Wrobel, S. *On Graph Kernels: Hardness
   Results and Efficient Alternatives.* Conference on Learning Theory
   (COLT), 2003. The direct product graph and the random walk kernel.
2. Borgwardt, K. and Kriegel, H.-P. *Shortest-Path Kernels on Graphs.* IEEE
   International Conference on Data Mining (ICDM), 2005. The shortest-path
   kernel and its use for protein classification.
3. Shervashidze, N., Vishwanathan, S., Petri, T., Mehlhorn, K., and
   Borgwardt, K. *Efficient Graphlet Kernels for Large Graph Comparison.*
   International Conference on Artificial Intelligence and Statistics
   (AISTATS), 2009. The graphlet kernel and its sampling approximation.
4. Shervashidze, N., Schweitzer, P., van Leeuwen, E., Mehlhorn, K., and
   Borgwardt, K. *Weisfeiler-Lehman Graph Kernels.* Journal of Machine
   Learning Research, 12:2539–2561, 2011. The WL subtree kernel.
5. Vishwanathan, S., Schraudolph, N., Kondor, R., and Borgwardt, K. *Graph
   Kernels.* Journal of Machine Learning Research, 11:1201–1242, 2010. A
   survey of the early graph kernels and their PSD properties.
6. Kriege, N., Johansson, F., and Morris, C. *A Survey on Graph Kernels.*
   Applied Network Science, 5:6, 2020. The modern taxonomy, including
   higher-order and scalable kernels.
7. Xu, K., Hu, W., Leskovec, J., and Jegelka, S. *How Powerful are Graph
   Neural Networks?* ICLR, 2019. The 1-WL ceiling that the WL kernel inherits.
8. Smola, A. and Schölkopf, B. *A Tutorial on Support Vector Regression.*
   Statistics and Computing, 14:199–222, 2004. The representer theorem and
   the ridge form used by the classifier.
