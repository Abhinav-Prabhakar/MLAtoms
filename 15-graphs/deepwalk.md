# DeepWalk — random walks, skip-gram, and the matrix view

A graph has no sentences, so word2vec has nothing to eat. DeepWalk makes the
sentences: start at a node, step to a uniformly random neighbour, repeat, and
treat the resulting sequence as a sentence whose words are node ids. Skip-gram
then learns one vector per node by predicting the nodes that appear near each
other in those sentences. The procedure is unsupervised, needs no features,
and scales linearly in the number of walks.

The interesting part is that the sampled procedure has an exact matrix
counterpart. A random walk is a Markov chain with transition matrix
\(P=D^{-1}A\), so the probability of reaching \(j\) from \(i\) in \(r\) steps
is \((P^r)_{ij}\). Skip-gram with negative sampling is implicitly factorising
a log of the average of those powers, a result called NetMF. That gives two
deterministic variants: factorise the average walk matrix directly, or
factorise the log-volume-normalised matrix that the sampled objective
approximates. The three variants in this atom are the same idea at three
levels of abstraction: sampled walks, the raw walk matrix, and the matrix the
sampled objective actually targets.

The demo checks the skip-gram gradients against finite differences, verifies
the walk matrix and the NetMF matrix on a four-node path against hand-computed
fractions, checks the Eckart–Young residual of the truncated SVD, and recovers
two planted cliques with all three variants. It then refuses twenty malformed
calls.

## Intuition

A random walk is a local exploration. After one step the walk is at a
neighbour, after two steps at a neighbour of a neighbour, and after \(T\)
steps it can be anywhere reachable within \(T\) hops. Sliding a window over
the walk therefore collects pairs of nodes that are close in the graph. Two
nodes in the same dense community appear in each other's windows far more
often than two nodes separated by a bridge, so a model that predicts windows
learns vectors that encode community membership.

```text
walk:   0 - 1 - 2 - 3 - 2 - 1 - 0
index:  0   1   2   3   4   5   6

centre 2, window 1: contexts {1, 3}
centre 3, window 1: contexts {2, 4}

pairs: (2,1) (2,3) (3,2) (3,4) ...
```

Skip-gram gives every node two vectors: a centre vector \(h_v\) and a context
vector \(w_v\). The score of a pair is their dot product, and the probability
of context \(u\) given centre \(v\) is a softmax over all nodes. The softmax
denominator is expensive, so negative sampling replaces it with a binary
decision: the observed pair should score high, and \(K\) random nodes drawn
from a noise distribution should score low. The noise distribution is
\(\deg^{3/4}\), borrowed from word2vec's unigram\(^{3/4}\) trick; the exponent
flattens the distribution so that hubs do not dominate the negatives.

The matrix view comes from counting. In a walk of length \(T\), the expected
number of times that \(j\) appears in the window of \(i\) is proportional to
the probability that a walk from \(i\) reaches \(j\) within \(T\) steps, which
is the sum of \((P^r)_{ij}\) for \(r=1,\dots,T\). Skip-gram is therefore
fitting a low-rank model to a matrix of log co-occurrence rates. Levy and
Goldberg showed this for word2vec, and Qiu et al. extended it to graphs as
NetMF. The raw walk matrix is the co-occurrence rate before the log; the
NetMF matrix is the rate after the log and the degree correction.

Why factorise with an SVD rather than train with SGD? The SVD is
deterministic, has no learning rate, and gives the exact best rank-\(k\)
approximation in Frobenius norm. The price is that it needs the whole
\(n\times n\) matrix, so it is a small-graph tool. The sampled variant never
forms the matrix and is the one that scales to millions of nodes. The atom
keeps both so the relationship is visible rather than asserted.

## Variants

| Variant | Object factorised | Method | Pick when |
|:--|:--|:--|:--|
| `deepwalk` | sampled skip-gram | SGD with negatives | The graph is large. |
| `truncated_walk` | average walk matrix | truncated SVD | Deterministic. |
| `matrix_factorization` | NetMF matrix | truncated SVD | The objective's matrix. |

`deepwalk` samples `walks_per_node` walks of length `walk_length` from every
node, extracts every ordered pair inside a window of radius `window`, and
trains the two embedding tables with negative sampling for `epochs` passes.
The learning rate decays linearly to five percent of its initial value. The
reported embedding is the centre table `W_in`; the context table `W_out` is
discarded after training, as in word2vec. The original paper uses hierarchical
softmax; negative sampling is the variant with the clean matrix form in (13),
and it is what node2vec and most later implementations use.

`truncated_walk` builds
\(M^{(T)}=\frac{1}{T}\sum_{r=1}^{T}P^r\) and returns the truncated SVD
\(U_k S_k^{1/2}\). `matrix_factorization` builds the NetMF matrix
\(\log\left(\frac{\mathrm{vol}(G)}{K}M^{(T)}D^{-1}\right)\) and factorises
that instead. Both set `steps = 1`: they are direct linear-algebra
computations, not iterative fits.

The graph contract is strict. Edges are undirected, self-loops are rejected,
duplicates are rejected, and every node must have at least one edge, because
a walk that starts at an isolated node cannot move. `dim` must be at most
\(n\), since a rank-\(k\) factorisation with \(k>n\) carries no extra
information. `walk_length` must be at least two for `deepwalk`; a one-node
walk produces no pairs and the training set would be empty. The matrix
variants accept `walk_length = 1`, where the walk matrix is just \(P\).

`negative` is the number of negative samples per positive pair, not a count
of negative edges. `window` is the radius on each side, so a window of three
sees three nodes before and three after the centre. `seed` controls both the
walk sampler and the negative sampler; the matrix variants use it only for
the initial embedding table, which is overwritten by the SVD.

## Derivation

Let \(G=(V,E)\) be an undirected graph with \(n=|V|\) nodes and \(m=|E|\)
edges. Let \(A\) be the adjacency matrix, \(D=\mathrm{diag}(\deg(1),\dots,
\deg(n))\) the degree matrix, and \(P=D^{-1}A\) the random-walk transition
matrix. Let \(T\) be the walk length, \(w\) the window radius, \(K\) the
number of negative samples, \(d\) the embedding width, and
\(\mathrm{vol}(G)=\sum_i\deg(i)=2m\).

### The walk

A walk of length \(T\) is a sequence \(v_1,\dots,v_T\) with

$$P(v_{t+1}=j\mid v_t=i)=P_{ij}=\frac{A_{ij}}{\deg(i)} \qquad (1)$$

The \(r\)-step transition probability is the \((i,j)\) entry of \(P^r\):

$$(P^r)_{ij}=P(v_{t+r}=j\mid v_t=i) \qquad (2)$$

Because every row of \(P\) sums to one, every row of \(P^r\) sums to one, and
so does every row of the average \(M^{(T)}\).

### Skip-gram

For a walk and a position \(t\), the context is the set of positions within
radius \(w\), excluding \(t\) itself. The objective is the average log
probability of the observed contexts:

$$\max\ \frac{1}{N}\sum_{\text{walks}}\sum_t
\sum_{j\in[t-w,\,t+w],\,j\ne t}
\log p(v_j\mid v_t) \qquad (3)$$

where \(N\) is the number of (centre, context) pairs and

$$p(u\mid v)=\frac{\exp\left(w_u^\top h_v\right)}
{\sum_{u'\in V}\exp\left(w_{u'}^\top h_v\right)} \qquad (4)$$

The centre table \(H\in R^{n\times d}\) and the context table
\(W\in R^{n\times d}\) are the parameters. The softmax in (4) touches every
node for every pair, which is \(O(n)\) per pair.

### Negative sampling

Negative sampling replaces (4) with a binary objective. For a positive pair
\((v,u)\) and \(K\) negatives \(u_1,\dots,u_K\) drawn independently from

$$P_n(u)=\frac{\deg(u)^{3/4}}{\sum_{u'}\deg(u')^{3/4}} \qquad (5)$$

the per-pair loss is

$$\ell_{vu}=-\log\sigma\left(w_u^\top h_v\right)
-\sum_{k=1}^{K}\log\sigma\left(-w_{u_k}^\top h_v\right) \qquad (6)$$

with \(\sigma(x)=1/(1+e^{-x})\). The first term wants the positive score to
be large; the second wants each negative score to be small. The gradient with
respect to the centre is

$$\frac{\partial\ell_{vu}}{\partial h_v}
=\left(\sigma(s)-1\right)w_u
+\sum_{k=1}^{K}\sigma(s_k)\,w_{u_k} \qquad (7)$$

and the gradients with respect to the context vectors are

$$\frac{\partial\ell_{vu}}{\partial w_u}
=\left(\sigma(s)-1\right)h_v,\qquad
\frac{\partial\ell_{vu}}{\partial w_{u_k}}
=\sigma(s_k)\,h_v \qquad (8)$$

where \(s=w_u^\top h_v\) and \(s_k=w_{u_k}^\top h_v\). The first coefficient
is negative because the positive term is \(-\log\sigma(s)\), whose derivative
is \(\sigma(s)-1\). The negative coefficient is positive because the negative
term is \(-\log\sigma(-s_k)=\log(1+e^{s_k})\).

If a sampled negative happens to equal the positive context, both (8) terms
apply to the same row of \(W\). The training loop applies them sequentially,
so the row receives the sum. The demo avoids the collision when it checks the
gradients one row at a time, but the collision is not an error: it is a
smaller effective negative count for that pair.

### The walk matrix

Average the first \(T\) powers of the transition matrix:

$$M^{(T)}=\frac{1}{T}\sum_{r=1}^{T}P^r \qquad (9)$$

The \((i,j)\) entry is the average probability that a walk from \(i\) is at
\(j\) after between one and \(T\) steps. For the four-node path
\(0-1-2-3\) and \(T=3\),

$$P=\begin{pmatrix}
0 & 1 & 0 & 0\\
\frac12 & 0 & \frac12 & 0\\
0 & \frac12 & 0 & \frac12\\
0 & 0 & 1 & 0
\end{pmatrix} \qquad (10)$$

and the first row of \(M^{(3)}\) is

$$M^{(3)}_{0\cdot}=\frac{1}{3}\left(
\begin{pmatrix}0\\1\\0\\0\end{pmatrix}+
\begin{pmatrix}\frac12\\0\\\frac12\\0\end{pmatrix}+
\begin{pmatrix}0\\\frac34\\0\\\frac14\end{pmatrix}\right)
=\begin{pmatrix}\frac16\\\frac{7}{12}\\\frac16\\\frac{1}{12}\end{pmatrix}
\qquad (11)$$

which is what the demo checks. The row sums to one, and the largest entry is
at node 1, the only neighbour of the start; node 3, at distance three, is the
least likely.

### The NetMF matrix

Qiu et al. show that the skip-gram objective with \(K\) negatives and a
window of length \(T\) implicitly factorises

$$M^{\mathrm{NetMF}}_{ij}=\log\left(
\frac{\mathrm{vol}(G)}{KT}\sum_{r=1}^{T}\left(P^rD^{-1}\right)_{ij}
\right) \qquad (12)$$

Using (9), this is exactly

$$M^{\mathrm{NetMF}}=\log\left(
\frac{\mathrm{vol}(G)}{K}M^{(T)}D^{-1}\right) \qquad (13)$$

with the logarithm applied entrywise. The \(D^{-1}\) on the right divides
column \(j\) by \(\deg(j)\); it removes the stationary bias that would
otherwise make high-degree nodes dominate every row. The \(\mathrm{vol}(G)/K\)
factor sets the overall scale of the logarithm.

For the four-node path, \(\mathrm{vol}(G)=6\), \(K=1\), and

$$M^{\mathrm{NetMF}}_{0\cdot}=\log\left(
6\cdot\begin{pmatrix}\frac16\\\frac{7}{12}\\\frac16\\\frac{1}{12}\end{pmatrix}
\div\begin{pmatrix}1\\2\\2\\1\end{pmatrix}\right)
=\begin{pmatrix}0\\\log\frac74\\\log\frac12\\\log\frac12\end{pmatrix}
\qquad (14)$$

where the division is elementwise. The demo checks
\(\log(7/4)\), \(\log(9/8)\), and \(\log(1/2)\) against the code.

### Truncated SVD

Let \(M=USV^\top\) be the SVD, with singular values
\(s_1\ge s_2\ge\cdots\ge s_n\ge 0\). The best rank-\(k\) approximation in
Frobenius norm is

$$M_k=U_kS_kV_k^\top,\qquad
\|M-M_k\|_F^2=\sum_{i=k+1}^{n}s_i^2 \qquad (15)$$

by Eckart–Young. The embedding is

$$E=U_kS_k^{1/2}\in R^{n\times k} \qquad (16)$$

so that

$$E\left(S_k^{1/2}V_k^\top\right)=M_k,\qquad
EE^\top=U_kS_kU_k^\top \qquad (17)$$

The first identity is the reconstruction used by the demo; the second is the
Gram matrix behind the cosine similarities. When \(M\) is symmetric and
positive semidefinite, \(U=V\) and \(EE^\top=M_k\) exactly. When \(M\) is not
symmetric, as \(M^{(T)}\) is on an irregular graph, \(EE^\top\) is the Gram
matrix of the truncated left singular vectors, not \(M_k\) itself. The
cosine similarity is still a valid similarity, because it only depends on the
rows of \(E\).

### Cosine similarity

The inspection API normalises the rows and takes inner products:

$$\mathrm{sim}(i,j)=\frac{E_i^\top E_j}{\|E_i\|\,\|E_j\|} \qquad (18)$$

Cosine similarity ignores the embedding norm, which is useful because the SVD
scale is arbitrary and the norm is not comparable across matrices.
`nearest(v, k)` sorts the row of the similarity matrix and drops the node
itself by setting its self-similarity to \(-\infty\).

### Why the log and the degree correction

The raw walk matrix has a dominant Perron eigenvector close to the stationary
distribution \(\pi_i\propto\deg(i)\). A rank-\(k\) SVD spends its first
component on that vector, which is almost the same for every node, and the
remaining components carry the community signal at a smaller scale. The
logarithm compresses the dynamic range, and the \(D^{-1}\) factor removes the
stationary bias. On a graph with clear communities both matrices recover
them, as the demo shows, but the NetMF matrix is the one the sampled
objective is actually fitting.

## Code walkthrough

The file is one class and one demo. The constructor validates the graph and
builds the adjacency, degree, transition, and noise tables. `_random_walks`
and `_pairs` turn the graph into training pairs. `_pair_loss_grads` is the
skip-gram gradient for one pair. `_walk_matrix`, `_netmf_matrix`, and
`_svd_embed` are the deterministic path. `fit` dispatches on the variant.
`similarity` and `nearest` are the readout. The demo exercises each piece
against a hand-computed value.

### Edges and the graph

`_check_edges` rejects self-loops and duplicates before the graph is built.
A self-loop would let a walk stay put, which changes the transition matrix; a
duplicate edge would double the weight of one neighbour and break the
uniform-choice interpretation.

```python
def _check_edges(edges, n: int) -> np.ndarray:
    """Validate an undirected edge list for a graph on `n` nodes."""
    e = np.asarray(list(edges))
    if e.size == 0:
        return np.zeros((0, 2), dtype=int)
    if e.ndim != 2 or e.shape[1] != 2:
        raise ValueError("edges must be a list of (i, j) pairs")
    if not np.issubdtype(e.dtype, np.integer):
        raise ValueError("edge endpoints must be integers")
    e = e.astype(int)
    if e.min() < 0 or e.max() >= n:
        raise ValueError(f"edge endpoints must lie in [0, {n})")
    if np.any(e[:, 0] == e[:, 1]):
        raise ValueError("self-loops are not part of this graph")
    if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
        raise ValueError("duplicate edges; merge them first")
    return e
```

The constructor builds a dense adjacency matrix even though the graph is
sparse. That is a deliberate small-graph choice: every variant in this atom
needs either the full transition matrix or a dense SVD, so a sparse
representation would not save the expensive step.

```python
        self.adj = np.zeros((self.n, self.n))
        for i, j in self.edges:
            self.adj[int(i), int(j)] = 1.0
            self.adj[int(j), int(i)] = 1.0
        self.deg = self.adj.sum(axis=1)
        if self.deg.min() < 1.0:
            raise ValueError("every node must have at least one edge")
        self.transition = self.adj / self.deg[:, None]
        self.nbrs = [np.flatnonzero(self.adj[v]) for v in range(self.n)]

        self.noise = self.deg ** 0.75
        self.noise /= self.noise.sum()
        self.noise_cdf = np.cumsum(self.noise)
        self.noise_cdf[-1] = 1.0
```

`self.transition = self.adj / self.deg[:, None]` divides row \(i\) by
\(\deg(i)\), which is exactly \(D^{-1}A\). `self.nbrs` stores the neighbour
indices per node so that `rng.choice` can sample one without scanning a row.
The noise table is \(\deg^{3/4}\), normalised to a probability vector, with a
cumulative distribution for inverse-transform sampling. The last CDF entry is
forced to one so that `searchsorted` never returns an out-of-range index.

### Walks and pairs

A walk starts at every node, `walks_per_node` times, and takes
`walk_length - 1` uniform steps. The first node is part of the walk, so a walk
of length \(T\) has \(T\) nodes and \(T-1\) edges.

```python
    def _random_walks(self, rng) -> list:
        walks = []
        for _ in range(self.walks_per_node):
            for start in range(self.n):
                walk = [start]
                for _ in range(self.walk_length - 1):
                    walk.append(int(rng.choice(self.nbrs[walk[-1]])))
                walks.append(walk)
        return walks
```

`rng.choice` on the neighbour array is uniform over neighbours, which is the
uniform random walk of (1). The walks are Python lists of ints; the graph is
small enough that the clarity is worth the overhead.

`_pairs` slides a window over each walk and emits ordered pairs. The bounds
clamp at the ends, so the first and last nodes get a shorter window rather
than a wrapped one.

```python
    def _pairs(self, walks) -> list:
        pairs = []
        for walk in walks:
            for i, center in enumerate(walk):
                lo = max(0, i - self.window)
                hi = min(len(walk), i + self.window + 1)
                for j in range(lo, hi):
                    if j != i:
                        pairs.append((center, walk[j]))
        return pairs
```

The pair is ordered: `(center, context)` is not the same training example as
`(context, center)`, because the centre table and the context table play
different roles. A walk of length \(T\) with window \(w\) produces at most
\(T(2w)\) pairs, fewer at the ends.

### The skip-gram gradient

`_pair_loss_grads` computes the loss and the four gradient pieces for one
positive pair and its negatives:

```python
    def _pair_loss_grads(self, center: int, context: int,
                         negatives) -> tuple:
        v = self.W_in[center]
        u = self.W_out[context]
        score = float(u @ v)
        loss = float(-_log_sigmoid(np.array(score)))
        d_pos = float(_sigmoid(np.array(score)) - 1.0)
        grad_v = d_pos * u
        grad_u = d_pos * v
        grad_neg = np.zeros((len(negatives), self.dim))
        for k, node in enumerate(negatives):
            score_k = float(self.W_out[node] @ v)
            loss -= float(_log_sigmoid(np.array(-score_k)))
            d_neg = float(_sigmoid(np.array(score_k)))
            grad_v = grad_v + d_neg * self.W_out[node]
            grad_neg[k] = d_neg * v
        return loss, grad_v, grad_u, grad_neg
```

`d_pos` is \(\sigma(s)-1\), the derivative of \(-\log\sigma(s)\) with respect
to the score. `grad_v` starts with the positive term and accumulates one
negative term per sample. `grad_u` is the positive context row, and
`grad_neg[k]` is the \(k\)-th negative row. The function returns the loss as a
Python float so that the training loop can accumulate it as a scalar.

The negative scores use the same centre vector \(v\), so the loop is a sequence
of dot products and scaled vector additions. The code does not deduplicate
negatives; if
the same node is drawn twice, it receives two updates, which is the correct
behaviour for sampling with replacement.

### The walk matrix and NetMF

`_walk_matrix` starts from the identity and multiplies by \(P\) on the right
\(T\) times, accumulating the powers. The division by \(T\) at the end gives
the average in (9).

```python
    def _walk_matrix(self) -> np.ndarray:
        total = np.zeros((self.n, self.n))
        power = np.eye(self.n)
        for _ in range(self.walk_length):
            power = power @ self.transition
            total = total + power
        return total / self.walk_length
```

`power = power @ self.transition` is \(P^r\) on iteration \(r\), and
`total` is the running sum. The matrix is dense, so each multiplication is
\(O(n^3)\), and the loop is the direct evaluation of (9). A sparse graph
would use sparse products instead, at the cost of extra bookkeeping.

`_netmf_matrix` applies the volume scale, the column-degree division, and the
log:

```python
    def _netmf_matrix(self) -> np.ndarray:
        walk = self._walk_matrix()
        volume = float(self.deg.sum())
        scaled = (volume / self.negative) * walk / self.deg[None, :]
        return np.log(np.maximum(scaled, 1e-12))
```

`self.deg[None, :]` is a row vector, so the division broadcasts over columns.
`np.maximum(scaled, 1e-12)` replaces zeros with \(10^{-12}\) before the log.
A zero entry means that no walk of length at most \(T\) connects the pair, so
the true log is \(-\infty\); the clamp turns it into about \(-27.6\), which is
large enough to be a strong repulsion and small enough to keep the SVD finite.

### The SVD embedding

`_svd_embed` returns \(U_kS_k^{1/2}\) and drops the right singular vectors.
The right vectors are only needed for reconstruction; the embedding and the
cosine similarity use \(U_k\) and \(S_k\) alone.

```python
    def _svd_embed(self, matrix: np.ndarray) -> np.ndarray:
        left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
        k = min(self.dim, len(singular))
        return left[:, :k] * np.sqrt(singular[:k])
```

`full_matrices=False` asks for the thin SVD, which avoids materialising the
full right factor when the matrix is rectangular; for a square matrix the
cost is still \(O(n^3)\). `k = min(self.dim, len(singular))` is defensive;
the constructor already rejects `dim > n`.

### Training

`_fit_deepwalk` samples the walks once, extracts the pairs once, and then
shuffles the pair list every epoch. The corpus is fixed and the optimiser
makes several passes over it. The original algorithm regenerates a walk per
node on each pass; resampling here would add variance and cost without
changing the objective.

```python
    def _fit_deepwalk(self) -> None:
        rng = np.random.default_rng(self.seed + 1)
        walks = self._random_walks(rng)
        pairs = self._pairs(walks)
        if not pairs:
            raise ValueError("no training pairs; increase walk_length")
        total = self.epochs * len(pairs)
        step = 0
        for _ in range(self.epochs):
            rng.shuffle(pairs)
            epoch_loss = 0.0
            for center, context in pairs:
                negatives = np.searchsorted(
                    self.noise_cdf, rng.random(self.negative))
                loss, grad_v, grad_u, grad_neg = self._pair_loss_grads(
                    center, context, negatives)
                lr = self.lr * max(0.05, 1.0 - step / total)
                self.W_in[center] -= lr * grad_v
                self.W_out[context] -= lr * grad_u
                for k, node in enumerate(negatives):
                    self.W_out[node] -= lr * grad_neg[k]
                epoch_loss += loss
                step += 1
            self.loss_history.append(epoch_loss / len(pairs))
        self.steps = step
        self.embeddings = self.W_in.copy()
```

The negative samples are drawn per pair with `np.searchsorted` on the CDF,
which is inverse-transform sampling in \(O(\log n)\) per draw. The learning
rate decays linearly from `lr` to `0.05 * lr`. The update is plain SGD, not
Adam, because the original DeepWalk uses SGD and because the embedding rows
are sparse: only the centre row, the context row, and the negative rows
change for each pair. `self.steps` records the number of pair updates, which
is `epochs * len(pairs)`.

`fit` is the dispatch. The matrix variants overwrite the random
initialisation with the SVD result and set `steps = 1`.

```python
    def fit(self) -> DeepWalk:
        """Compute embeddings for the selected variant."""
        if self.variant == "deepwalk":
            self._fit_deepwalk()
        elif self.variant == "truncated_walk":
            self.embeddings = self._svd_embed(self._walk_matrix())
            self.steps = 1
        else:
            self.embeddings = self._svd_embed(self._netmf_matrix())
            self.steps = 1
        return self
```

### Similarity and nearest neighbours

`similarity` normalises the rows once and returns the Gram matrix, or the
rows for a subset of query nodes against all nodes. The norm floor is
defensive against an all-zero row, which a degenerate matrix variant can
produce.

```python
    def similarity(self, nodes=None) -> np.ndarray:
        norm = np.linalg.norm(self.embeddings, axis=1)
        norm[norm < 1e-12] = 1.0
        unit = self.embeddings / norm[:, None]
        if nodes is None:
            return unit @ unit.T
        rows = self._as_nodes(nodes)
        return unit[rows] @ unit.T
```

`nearest` rejects an out-of-range node or an invalid \(k\), sets the self
similarity to \(-\infty\), and uses a stable sort so that ties break by node
id. The result excludes the query node by construction.

```python
    def nearest(self, node: int, k: int = 5) -> np.ndarray:
        if (not isinstance(node, (int, np.integer))
                or isinstance(node, bool) or node < 0 or node >= self.n):
            raise ValueError(f"node must be an integer in [0, {self.n})")
        if (not isinstance(k, (int, np.integer))
                or isinstance(k, bool) or k < 1 or k >= self.n):
            raise ValueError(f"k must be an integer in [1, {self.n})")
        sim = self.similarity([int(node)])[0]
        sim[int(node)] = -np.inf
        return np.argsort(-sim, kind="stable")[:k]
```

### What the demo checks

The gradient block builds a four-node path with random embedding tables and
compares each analytic gradient with a central finite difference:

```python
    print("== skip-gram gradients ==")
    path = [(0, 1), (1, 2), (2, 3)]
    sg = DeepWalk(4, path, variant="deepwalk", dim=2, walk_length=2,
                  walks_per_node=1, window=1, negative=2, epochs=1, seed=0)
    rng = np.random.default_rng(3)
    sg.W_in = rng.normal(size=(4, 2))
    sg.W_out = rng.normal(size=(4, 2))
    negatives = np.array([0, 3])
    _, grad_v, grad_u, grad_neg = sg._pair_loss_grads(1, 2, negatives)

    def pair_loss() -> float:
        return sg._pair_loss_grads(1, 2, negatives)[0]

    eps = 1e-6
    worst = 0.0
    for k in range(2):
        for matrix, row, analytic in ((sg.W_in, 1, grad_v),
                                      (sg.W_out, 2, grad_u),
                                      (sg.W_out, 0, grad_neg[0]),
                                      (sg.W_out, 3, grad_neg[1])):
            old = matrix[row, k]
            matrix[row, k] = old + eps
            hi = pair_loss()
            matrix[row, k] = old - eps
            lo = pair_loss()
            matrix[row, k] = old
            worst = max(worst, abs((hi - lo) / (2 * eps) - analytic[k]))
    assert worst < 1e-6
    print(f"  worst finite-difference error: {worst:.1e}")
```

The negatives are `[0, 3]`, disjoint from the positive context 2, so each
perturbed row has exactly one gradient term. The worst error is `8.2e-11`,
well below the `1e-6` assertion. The finite-difference loop restores the
parameter after each pair of evaluations, so the next check starts from the
same tables.

The walk block checks the number of walks, their length, that every step is
an edge, that every node starts the right number of walks, that the
transition rows sum to one, and that the noise ratio is
\((1/2)^{3/4}\):

```python
    print("\n== random walk transitions ==")
    wm = DeepWalk(4, path, dim=2, walk_length=5, walks_per_node=2,
                  window=1, negative=1, epochs=1, seed=0)
    walks = wm._random_walks(np.random.default_rng(7))
    assert len(walks) == 8 and all(len(w) == 5 for w in walks)
    assert all(wm.adj[a, b] == 1.0 for w in walks
               for a, b in zip(w, w[1:], strict=False))
    assert sorted(w[0] for w in walks) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert np.allclose(wm.transition.sum(axis=1), 1.0)
    assert np.isclose(wm.noise.sum(), 1.0)
    assert np.isclose(wm.noise[0] / wm.noise[1], 0.5 ** 0.75)
```

The degree ratio pins the exponent: on the path, nodes 0 and 1 have degrees
1 and 2, so the noise ratio must be \((1/2)^{3/4}\). A missing exponent or a
uniform distribution would fail this check.

The walk-matrix block compares row 0 with (11):

```python
    print("\n== truncated walk matrix ==")
    tw = DeepWalk(4, path, variant="truncated_walk", dim=2,
                  walk_length=3, seed=0)
    walk = tw._walk_matrix()
    row0 = np.array([1.0 / 6.0, 7.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0])
    assert np.allclose(walk[0], row0)
    assert np.isclose(walk[1, 2], 3.0 / 8.0)
    assert np.allclose(walk.sum(axis=1), 1.0)
    print(f"  row 0: {_fmt(walk[0])}")
```

The expected row is `[1/6, 7/12, 1/6, 1/12]`. The check also pins
\(M_{1,2}=3/8\), an entry that is not in row 0, so a transposed or
symmetrised matrix would fail.

The NetMF block compares three entries with (14):

```python
    print("\n== NetMF normalisation ==")
    nm = DeepWalk(4, path, variant="matrix_factorization", dim=4,
                  walk_length=3, negative=1, seed=0)
    netmf = nm._netmf_matrix()
    assert np.isclose(netmf[0, 0], 0.0)
    assert np.isclose(netmf[0, 1], np.log(1.75))
    assert np.isclose(netmf[1, 2], np.log(1.125))
    assert np.isclose(netmf[0, 2], np.log(0.5))
    print("  M[0,1]=log(7/4), M[1,2]=log(9/8), M[0,0]=0")
```

`netmf[0, 0] = 0` because the walk probability and the degree cancel exactly:
\(6\cdot(1/6)/1=1\). The checked entries are \(\log(7/4)\),
\(\log(9/8)\), and \(\log(1/2)\), non-trivial fractions that a missing
volume factor or a missing degree division would change.

The SVD block reconstructs the full matrix from the embedding and the right
singular vectors, then checks that the rank-2 residual equals the discarded
spectrum:

```python
    print("\n== exact SVD reconstruction ==")
    full = DeepWalk(4, path, variant="truncated_walk", dim=4,
                    walk_length=3, seed=0).fit()
    _, singular, vt = np.linalg.svd(full._walk_matrix())
    right = np.sqrt(singular)[:, None] * vt
    assert np.allclose(full.embeddings @ right, full._walk_matrix())
    low = DeepWalk(4, path, variant="truncated_walk", dim=2,
                   walk_length=3, seed=0).fit()
    resid = np.linalg.norm(
        full._walk_matrix() - low.embeddings @ right[:2])
    tail = np.sqrt((singular[2:] ** 2).sum())
    assert np.isclose(resid, tail)
    print(f"  rank-2 residual equals the discarded spectrum: {resid:.4f}")
```

The reconstruction needs the second \(S^{1/2}\) factor: the embedding is
\(U_kS_k^{1/2}\), so the matching right factor is \(S_k^{1/2}V_k^\top\), not
\(V_k^\top\). The residual check is Eckart–Young in (15): the squared
Frobenius error of the best rank-2 approximation is the sum of the squared
singular values beyond the second. The printed residual is `0.2520`.

The community block plants two five-cliques joined by a single bridge:

```python
    print("\n== community structure ==")
    edges = _community_edges(2, 5)
    dw = DeepWalk(10, edges, variant="deepwalk", dim=4, walk_length=10,
                  walks_per_node=5, window=2, negative=3, epochs=3,
                  seed=0).fit()
    assert dw.loss_history[-1] < dw.loss_history[0]
    sim = dw.similarity()
    within = np.mean([sim[i, j] for i in range(10) for j in range(10)
                      if i != j and (i < 5) == (j < 5)])
    across = np.mean([sim[i, j] for i in range(5) for j in range(5, 10)])
    assert within > 0.9 and across < 0.7
    print(f"  deepwalk            within={within:.3f} across={across:.3f}")
    for variant in ("truncated_walk", "matrix_factorization"):
        model = DeepWalk(10, edges, variant=variant, dim=4,
                         walk_length=3, seed=0).fit()
        same = all((int(model.nearest(v, 1)[0]) < 5) == (v < 5)
                   for v in range(10))
        assert same
```

The DeepWalk variant trains for three epochs and reaches a mean within-clique
cosine of `0.982` against `0.540` across cliques. The matrix variants are not
trained; their nearest neighbour is in the same clique for all ten nodes. The
bridge is the only edge between the cliques, so a one-hop model would place
the two bridge endpoints close together; the walks and the walk matrix see
enough of the cliques to separate them anyway.

The refusal block exercises the constructor and the inspection API:

```python
    print("\n== refusals ==")
    bad = [
        lambda: DeepWalk(4, path, variant="nope"),
        lambda: DeepWalk(1, []),
        lambda: DeepWalk(4, path, dim=5),
        lambda: DeepWalk(4, path, variant="deepwalk", walk_length=1),
        lambda: DeepWalk(4, [(0, 1), (2, 3)]),
        lambda: DeepWalk(4, []),
        lambda: DeepWalk(4, [(0, 0), (1, 2)]),
        lambda: DeepWalk(4, [(0, 1), (1, 0), (1, 2)]),
        lambda: DeepWalk(4, [(0, 1.5), (1, 2)]),
        lambda: DeepWalk(4, path, lr=0.0),
        lambda: DeepWalk(4, path, negative=0),
        lambda: DeepWalk(4, path, window=0),
        lambda: DeepWalk(4, path, walks_per_node=0),
        lambda: DeepWalk(4, path, seed=-1),
        lambda: DeepWalk(4, path).similarity([]),
        lambda: DeepWalk(4, path).similarity([0, 0]),
        lambda: DeepWalk(4, path).similarity([4]),
        lambda: DeepWalk(4, path).nearest(0, 0),
        lambda: DeepWalk(4, path).nearest(4, 2),
        lambda: DeepWalk(4, path).nearest(0, 4),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")
```

Twenty calls are refused: an unknown variant, a graph with fewer than two
nodes, `dim` larger than \(n\), a one-step DeepWalk, an isolated node, an
empty edge list, a self-loop, a duplicate edge, a non-integer endpoint, a
zero learning rate, zero negatives, a zero window, zero walks per node, a
negative seed, an empty query, a duplicate query, an out-of-range query, and
three invalid `nearest` arguments.

## Complexity

Let \(n\) be nodes, \(m\) edges, \(T\) the walk length, \(W\) the number of
walks per node, \(w\) the window radius, \(K\) the negatives, \(d\) the
embedding width, and \(E\) the epochs.

| Stage | Time | Memory |
|:--|:--|:--|
| Walks | \(O(nWT)\) | \(O(nWT)\) |
| Pairs | \(O(nWT+ nWTw)\) | \(O(nWTw)\) |
| Skip-gram epoch | \(O(nWTw(1+K)d)\) | \(O(nd)\) |
| Walk matrix | \(O(Tn^3)\) | \(O(n^2)\) |
| NetMF matrix | \(O(n^2)\) | \(O(n^2)\) |
| SVD | \(O(n^3)\) | \(O(n^2)\) |

The pair count is at most \(2nWTw\), so the skip-gram epoch is linear in the
number of pairs and in \((1+K)d\). The walk matrix is the expensive
deterministic step: \(T\) dense matrix multiplications, each \(O(n^3)\). The
SVD is also \(O(n^3)\), so the matrix variants are cubic in the node count and
practical only for graphs up to a few thousand nodes. The sampled variant is
linear in the number of walks and pairs, which is why it is the one used at
scale.

The memory column is the peak for the stage. The walk matrix and the NetMF
matrix each need a dense \(n\times n\) array; the SVD adds the \(n\times n\)
left and right singular vector matrices. The skip-gram variant stores only the
two \(n\times d\) tables and the pair list.

## Failure modes

**Isolated nodes.** A walk that starts at a node with no edges cannot move,
and the transition row is undefined. The constructor rejects the graph. If a
node becomes isolated after preprocessing, drop it or handle it outside the
model; do not silently divide by zero.

**Disconnected components.** Walks never cross components, so the embeddings
of two components are learned independently. Within-component similarity is
meaningful; across-component similarity is not, because no training pair ever
connects the two sides. The diagnostic is a block-diagonal similarity
matrix. If cross-component links matter, add them or use a
structural embedding that sees the whole graph.

**Degree bias.** High-degree nodes appear as contexts more often and have
more neighbours to be walked to. The \(\deg^{3/4}\) noise distribution
flattens the negatives, but the positive distribution still follows the
walks. The diagnostic is a correlation between embedding norm and degree, or
a downstream accuracy gap between low- and high-degree nodes. The fixes are
degree-normalised walks, a different noise exponent, or a GNN that
aggregates rather than samples.

**Window and walk length.** A short walk with a wide window sees almost the
whole graph and mixes communities; a long walk with a narrow window sees only
local structure and needs many walks to cover the graph. The defaults in
this atom are \(T=10\), \(w=3\); the original paper uses a wider window.
The diagnostic is a similarity matrix that is either too uniform or too
block-local. Tune \(T\)
and \(w\) on a validation task, not on the training loss.

**Negative collisions.** A negative can equal the centre or the context.
When it equals the context, the same row receives both the positive and the
negative gradient; the training loop applies both, so the effective negative
count is smaller for that pair. This is standard sampling with replacement
and is not a bug, but it matters when \(n\) is small and \(K\) is large. The
fix is to resample without replacement for small graphs.

**Log of zero in NetMF.** A pair with no walk of length at most \(T\) has
zero probability, so the true matrix entry is \(-\infty\). The code clamps at
\(10^{-12}\), which produces about \(-27.6\). A few such entries can dominate
the SVD and pull the embedding apart. The diagnostic is a handful of very
negative entries or a singular spectrum with one huge value. Increase \(T\),
add a small prior, or use `truncated_walk` instead.

**SVD sign and rotation ambiguity.** The SVD is unique only up to signs and,
for repeated singular values, up to rotations within a singular subspace. The
cosine similarity is invariant to both, but per-coordinate inspection is not.
Two runs on the same matrix can produce embeddings that look different and
behave identically. The diagnostic is a coordinate flip between runs with
the same similarity matrix. Do not compare raw coordinates across runs.

**Transductive leakage.** The walk matrix and the SVD use every node,
including the nodes that will be held out for evaluation. The embeddings
therefore encode the test nodes' structure, and a downstream classifier can
look better than it would on truly unseen nodes. The diagnostic is a large
drop when the test nodes are removed from the graph before embedding. For an
inductive evaluation, retrain on the training subgraph or fold new nodes in
with a fixed embedding table.

**Variance of the sampled variant.** Two runs with different seeds can
produce different embeddings and different downstream accuracy, especially on
small graphs with few walks. The diagnostic is a wide spread across seeds.
Increase `walks_per_node` and `epochs`, or use the deterministic variants for
a stable baseline.

## Applications

**Node classification with few labels.** The original DeepWalk experiments
used BlogCatalog, Flickr, and YouTube, where a classifier on the embeddings
beats a classifier on hand-crafted features. The embeddings are unsupervised,
so the labels are used only at the readout stage.

**Link prediction.** The dot product or cosine of two node embeddings is a
score for a missing edge. DeepWalk is a strong baseline on citation and
social graphs, and the matrix variants give the same score without sampling
noise.

**Community detection and visualisation.** The top two or three SVD
components of the walk matrix are a spectral embedding; plotting them shows
the community structure directly. The demo's two cliques are the smallest
version of this.

**Recommendation.** Users and items form a bipartite graph; a random walk
alternates between the two sides, and the learned vectors place users near
items they interact with. The same idea appears in Pinterest's PinSage and in
many production recommender systems, usually with a GNN on top.

**Biological networks.** Protein–protein interaction graphs, gene regulatory
networks, and drug–target graphs are small enough for the matrix variants and
noisy enough that the sampled variant's regularisation helps. The embeddings
feed downstream classifiers for function prediction and drug repurposing.

**Where it is a trap.** DeepWalk ignores node features, so it loses to a GCN
or GAT when features carry the signal. It assumes homophily: walks mix
neighbours, so a graph where edges connect dissimilar nodes (a bipartite
recommendation graph, a heterophilous citation network) needs a different
walk or a signed model. It is transductive, so a new node requires a retrain
or a fold-in. And the matrix variants are cubic, so they do not scale to
millions of nodes.

## References

- Perozzi, Al-Rfou, and Skiena, *DeepWalk: Online Learning of Social
  Representations*, KDD 2014. Random-walk corpora, skip-gram training, and
  the original node-classification benchmarks.
- Mikolov, Sutskever, Chen, Corrado, and Dean, *Distributed Representations
  of Words and Phrases and their Compositionality*, NeurIPS 2013. Skip-gram
  with negative sampling and the unigram\(^{3/4}\) noise distribution.
- Qiu, Dong, Ma, Li, Wang, and Tang, *NetMF: Network Embedding as Matrix
  Factorization*, WSDM 2018. The closed-form matrix that DeepWalk implicitly
  factorises, and the log-volume normalisation.
- Levy and Goldberg, *Neural Word Embedding as Implicit Matrix
  Factorization*, NeurIPS 2014. The word2vec matrix view that NetMF ports to
  graphs.
- Grover and Leskovec, *node2vec: Scalable Feature Learning for Networks*,
  KDD 2016. Biased walks with return and in-out parameters; DeepWalk is the
  uniform special case.
- Hamilton, *Graph Representation Learning*, Morgan and Claypool 2020. The
  survey that places random-walk methods among the shallow embeddings.
