# Graph isomorphism network — sum aggregation and the 1-WL ceiling

A graph neural network can only be as good as the distinctions its aggregation
can see. Two graphs with the same degree sequence and the same local colour
pattern are invisible to every message-passing layer, however deep or wide.
The graph isomorphism network (GIN) of Xu et al. is the architecture that
makes this limit explicit: with sum aggregation and an injective update it
attains the discriminative power of 1-WL colour refinement, and no
message-passing network can go beyond that without changing the aggregation.

This atom builds graph classification on four variants. `gin` is the full
model: sum over the open neighbourhood, a two-layer MLP update, a learnable
epsilon, and a sum readout. `sum_agg` keeps the sum but replaces the MLP with
a single linear layer and drops epsilon. `mean_agg` replaces both the
aggregation and the readout with means, which is the cardinality-blind
baseline. `wl_test` skips learning altogether and classifies a 1-WL colour
histogram with a linear head; it is the ceiling that the other three are
trying to reach.

The demo checks each update rule against a hand-computed value, matches every
analytic gradient against finite differences, and then trains all four
variants on a star-counting task. GIN and the WL histogram reach 1.000 on the
held-out graphs; the linear sum variant also reaches 1.000 because ReLU plus a
sum can still count; the mean variant collapses to 0.250. A separate check
shows a six-cycle and two disjoint triangles receiving identical 1-WL
histograms and identical GIN embeddings, which is the ceiling in action.

## Intuition

A message-passing layer has three jobs. The message function decides what one
node says to one neighbour. The aggregator pools the neighbour messages into
one vector. The update function combines that vector with the node's own
state. On an undirected graph with no edge features, the message is just the
neighbour's state, and the only real choice is the aggregator.

```text
        h_u^(l)   h_w^(l)
             \     /
              \   /
               sum            order-free, counts multiplicity
                |
       (1 + eps) h_v^(l)      the node keeps its own state
                |
             MLP (2 layers)
                |
            h_v^(l+1)
```

Sum, mean, and max are all permutation-invariant, so all three are legal
aggregators. They differ in what they forget. Max forgets how many neighbours
share the largest value. Mean forgets how many neighbours there are at all:
one neighbour with feature \(a\) and five neighbours with feature \(a\) give
the same mean. Sum remembers both the value and the count. For a task where
the answer depends on the size of a neighbourhood — how many leaves a star
has, how many atoms of a given type a molecule contains — sum is the only one
of the three that can work.

The update has a second job: it must not confuse the node's own state with a
neighbour's state. Multiplying the centre by \(1+\epsilon\) gives the model a
learnable weight for the centre relative to the sum of the neighbours. The
original GIN uses a fixed scalar; here it is a parameter, initialised at zero.

Finally, the readout pools all node states into one graph vector. Sum is the
GIN choice, for the same reason: it preserves the size of the graph. Mean is
cheaper and scale-free, but it throws away the information that distinguishes
a star with two leaves from a star with four.

## Variants

- **`gin`** — sum aggregation over the open neighbourhood,
  \(\phi(z)=W_2\,\mathrm{ReLU}(W_1z+b_1)+b_2\), one learnable
  \(\epsilon^{(l)}\) per layer, and a sum readout.
- **`sum_agg`** — the same sum aggregation with a single linear update
  \(h'=\mathrm{ReLU}(W_s h + W_n\,\mathrm{sum})\). No epsilon, no second
  linear layer. It isolates how much of the result comes from the sum alone.
- **`mean_agg`** — mean aggregation and a mean readout. Every node of a star
  gets the same embedding regardless of the number of leaves, so the model
  cannot count.
- **`wl_test`** — no message passing and no training of a graph network: the
  model builds the 1-WL colour history for every node, histograms it, and
  fits a linear softmax classifier on the histogram. It is the ceiling the
  other variants are measured against, and it is also a useful baseline on
  real data.

All four share the same graph contract: a graph is a `(n, edges, features)`
triple, edges are integer pairs in \([0,n)\), self-loops and duplicate edges
are rejected, and every graph in a dataset has the same feature width.

## Derivation

### The layer

Write \(h_v^{(l)}\in R^{d_l}\) for the state of node \(v\) at layer \(l\),
with \(d_0\) the input feature width. One GIN layer is

$$
h_v^{(l+1)}
= \phi^{(l)}\!\left((1+\epsilon^{(l)})\,h_v^{(l)}
+ \sum_{u\in\mathcal{N}(v)} h_u^{(l)}\right)
\qquad (1)$$

where \(\mathcal{N}(v)\) is the open neighbourhood and \(\phi^{(l)}\) is a
two-layer perceptron applied to every node independently:

$$
\phi^{(l)}(z)
= W_2^{(l)}\,\mathrm{ReLU}\!\left(W_1^{(l)}z+b_1^{(l)}\right)+b_2^{(l)}.
\qquad (2)$$

The inner sum is the aggregation; \((1+\epsilon)h_v\) is the self term. It is
convenient to name the pre-MLP vector

$$
s_v^{(l)}
= (1+\epsilon^{(l)})\,h_v^{(l)}
+ \sum_{u\in\mathcal{N}(v)} h_u^{(l)}.
\qquad (3)$$

The input projection is a linear map
\(h_v^{(0)}=W_{\mathrm{in}}x_v+b_{\mathrm{in}}\) from the feature width to the
hidden width.

The sum is over the open neighbourhood, so an isolated node has \(s_v=(1+\epsilon)h_v\).
That is not a special case in the code: the neighbour list is empty and the
aggregation returns a zero vector.

### Sum, mean, and what a multiset remembers

A multiset is a set with multiplicities. The neighbour states form a multiset,
and a permutation-invariant aggregator is a function on multisets. An
aggregator is **injective** if two different multisets never receive the same
output.

The mean is not injective. For any values \(a,b\),

$$
\mathrm{mean}\{a,a,b\}
= \mathrm{mean}\{a,b\}
= \frac{2a+b}{3},
\qquad (4)$$

so a node cannot tell whether it has two neighbours or three. The sum does
distinguish them:

$$
\mathrm{sum}\{a,a,b\}=2a+b
\neq a+b=\mathrm{sum}\{a,b\}.
\qquad (5)$$

This is the whole argument in one line, and it is what the star-counting demo
measures. A star with \(k\) leaves gives the centre \(k\) copies of the leaf
feature; the mean sees one copy, the sum sees \(k\).

The sum is not injective on arbitrary real vectors: \(\{1,3\}\) and \(\{2,2\}\)
both sum to four. The GIN theorem is an existence statement. If the node
features come from a countable universe, there is an injective map into a
sufficiently wide vector space, and a multilayer perceptron can approximate
it. The guarantee is that the architecture *can* represent an injective
update, not that every trained instance does. This distinction matters in
practice and is taken up again under failure modes.

### The 1-WL ceiling

One-dimensional Weisfeiler–Leman colour refinement starts with a colour
\(c_v^{(0)}\) for every node, usually the node label or the degree. At each
round every node hashes its own colour together with the multiset of its
neighbours' colours:

$$
c_v^{(t+1)}
= \mathrm{HASH}\!\left(c_v^{(t)},\;
\{c_u^{(t)} : u\in\mathcal{N}(v)\}\right).
\qquad (6)$$

The braces denote a multiset: order does not matter, multiplicity does. After
each round, collect the histogram of colours,

$$
H_G^{(t)}(c)
= \#\{v\in V : c_v^{(t)}=c\},
\qquad (7)$$

and call two graphs 1-WL equivalent when their histograms agree at every
round:

$$
G_1\equiv_{\mathrm{WL}}G_2
\iff
H_{G_1}^{(t)}=H_{G_2}^{(t)}
\text{ for all } t.
\qquad (8)$$

The GIN layer is a differentiable copy of (6). Suppose after layer \(l\) the
node states separate exactly the WL colours:

$$
h_v^{(l)}=h_u^{(l)}
\iff
c_v^{(l)}=c_u^{(l)}.
\qquad (9)$$

Then the multiset of neighbour states is determined by the multiset of
neighbour colours. If the sum separates distinct multisets and \(\phi\) is
injective, the new state separates exactly the pairs

$$
\left(c_v^{(l)},\;\{c_u^{(l)} : u\in\mathcal{N}(v)\}\right),
\qquad (10)$$

which is precisely the input to the WL hash. By induction, the GIN partition
is at least as fine as the WL partition at every layer. The converse holds
for the same reason in reverse: 1-WL simulates any layer whose aggregation
depends only on the multiset of neighbour states, so no such layer can split a
WL colour class. Hence

$$
\text{power of GIN}
=
\text{power of 1-WL}.
\qquad (11)$$

The theorem has two practical consequences. A GIN cannot distinguish two
\(k\)-regular graphs that share the same node features, because 1-WL
assigns
every node the same colour from the first round. It also cannot count triangles,
because the triangle count is not a function of the rooted subtree that 1-WL
sees. The demo makes the first consequence concrete with a six-cycle and two
disjoint triangles.

### Epsilon

The scalar \(\epsilon^{(l)}\) weights the centre relative to the sum. With
\(\epsilon=0\) the centre and every neighbour have coefficient one; with
\(\epsilon>0\) the centre dominates; with \(\epsilon\to-1\) the centre
disappears and the layer becomes a pure neighbourhood average (up to scale).
The original paper uses a fixed \(\epsilon\), shows that the choice does not
change the 1-WL power for graph-level tasks, and reports slightly better fits
with a learnable value. The implementation follows that: one scalar per
layer, initialised at zero, updated by Adam when `learn_epsilon` is true.

The gradient is short because \(s_v\) is linear in \(\epsilon\):

$$
\frac{\partial \mathcal{L}}{\partial \epsilon^{(l)}}
= \sum_{v\in V}
\left\langle
\frac{\partial \mathcal{L}}{\partial s_v^{(l)}},
h_v^{(l)}
\right\rangle.
\qquad (12)$$

### Readout, classifier, and loss

After \(L\) layers, the node states are pooled into a graph vector. The sum
readout is

$$
h_G=\sum_{v\in V} h_v^{(L)},
\qquad (13)$$

and the mean readout is

$$
h_G=\frac{1}{n}\sum_{v\in V} h_v^{(L)}.
\qquad (14)$$

A linear softmax head maps the graph vector to class logits
\(z=W_{\mathrm{out}}h_G+b_{\mathrm{out}}\), with

$$
p_k=\frac{\exp(z_k)}{\sum_{j=1}^{K}\exp(z_j)}.
\qquad (15)$$

For a dataset of \(G\) graphs with labels \(y_g\), the loss is the mean
cross-entropy

$$
\mathcal{L}
=-\frac{1}{G}\sum_{g=1}^{G}\log p_{y_g}.
\qquad (16)$$

### Backward pass

Write \(a_{1,v}=W_1s_v+b_1\) for the pre-activation of the first linear
layer and \(d_v=\partial\mathcal{L}/\partial a_{1,v}\) for its gradient
after the ReLU. The parameter gradients are the usual matrix products summed
over nodes:

$$
\frac{\partial \mathcal{L}}{\partial W_1}
=\sum_{v\in V} d_v\,s_v^{\top},
\qquad
\frac{\partial \mathcal{L}}{\partial W_2}
=\sum_{v\in V} \frac{\partial\mathcal{L}}{\partial h_v^{(l+1)}}\,
\mathrm{ReLU}(a_{1,v})^{\top}.
\qquad (17)$$

The gradient that flows back to the previous layer has two parts: the direct
path through the centre and the scattered path through every neighbour that
summed \(h_v\):

$$
\frac{\partial \mathcal{L}}{\partial h_v^{(l)}}
=(1+\epsilon^{(l)})\frac{\partial \mathcal{L}}{\partial s_v^{(l)}}
+\sum_{u\in\mathcal{N}(v)}
\frac{\partial \mathcal{L}}{\partial s_u^{(l)}}.
\qquad (18)$$

In code, the second term is a loop over the edges: for every node \(v\), add
\(\partial\mathcal{L}/\partial s_v\) to the gradient of each neighbour. The
loop visits each undirected edge once from each end, which is exactly the
sum over \(u\in\mathcal{N}(v)\).

The linear variants follow the same pattern. With
\(a_v=W_sh_v+W_n\,\mathrm{agg}_v+b\) and
\(\mathrm{agg}_v=\frac{1}{n_v}\sum_{u\in\mathcal{N}(v)}h_u\),

$$
\frac{\partial \mathcal{L}}{\partial h_v}
=W_s^{\top}\frac{\partial \mathcal{L}}{\partial a_v}
+\sum_{u\in\mathcal{N}(v)}
\frac{1}{n_u}W_n^{\top}\frac{\partial \mathcal{L}}{\partial a_u}.
\qquad (19)$$

The factor \(1/n_u\) is present only for the mean variant. The code groups the
scatter by the source node: for node \(v\), it adds
\(W_n^{\top}\partial\mathcal{L}/\partial a_v\) divided by \(n_v\) to every
neighbour, which is the same set of terms.

### Adam

The optimiser is full-batch Adam with weight decay added to the gradient of
the weight matrices only:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\qquad (20)$$

$$
\theta_t
=\theta_{t-1}
-\eta\,\frac{m_t/(1-\beta_1^t)}
{\sqrt{v_t/(1-\beta_2^t)}+\delta}.
\qquad (21)$$

The biases and the epsilon scalars are not decayed. The defaults are
\(\beta_1=0.9\), \(\beta_2=0.999\), \(\delta=10^{-8}\), learning rate
\(0.05\), and weight decay \(5\times10^{-4}\).

## Code walkthrough

### Graphs and neighbour lists

`_check_graph` is the whole input contract in one place. It accepts a
three-tuple, normalises the edge array, rejects self-loops and duplicates,
and checks that the feature matrix has one row per node:

```python
def _check_graph(graph) -> tuple:
    """Validate one (n, edges, features) graph and normalise its arrays."""
    if not isinstance(graph, (tuple, list)) or len(graph) != 3:
        raise ValueError("a graph is a (n, edges, features) triple")
    n, edges, features = graph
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
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[0] != n or x.shape[1] < 1:
        raise ValueError(f"features must have shape ({n}, d) with d >= 1")
    if not np.all(np.isfinite(x)):
        raise ValueError("features must be finite")
    return n, e, x
```

Duplicate detection uses a set of sorted endpoint pairs, so \((0,1)\) and
\((1,0)\) count as the same edge. Rejecting rather than merging is deliberate:
a multigraph with parallel edges is a different object, and silently summing
the duplicates would change the degree. `_check_graphs` applies the same
contract to a list and adds the requirement that every graph share a feature
width, because the first linear map is shared.

`_nbrs` turns the edge list into one array per node. Every edge is written in
both directions:

```python
def _nbrs(n: int, edges: np.ndarray) -> list:
    """Neighbour lists excluding the node itself."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    return [np.asarray(a, dtype=int) for a in adj]
```

No self-loops means the node itself never appears, which is the GIN
convention: the self term is the separate \((1+\epsilon)h_v\), not a diagonal
entry in the adjacency.

### Sum and mean aggregation

`_aggregate` is the only place where the aggregator is chosen. It loops over
nodes, gathers the neighbour rows, and reduces along the node axis:

```python
def _aggregate(values: np.ndarray, nbrs, mode: str) -> np.ndarray:
    """Sum or mean over the open neighbourhood; empty means zero."""
    out = np.zeros_like(values, dtype=float)
    for v, nb in enumerate(nbrs):
        if nb.size == 0:
            continue
        rows = values[nb]
        out[v] = rows.sum(axis=0) if mode == "sum" else rows.mean(axis=0)
    return out
```

An empty neighbour list leaves a zero row. The `dtype=float` keeps the
reduction safe for integer-valued inputs; without it, assigning a mean into an
integer output would truncate. `nbrs[v]` is an integer array, so `values[nb]`
is fancy indexing and produces a copy of the neighbour rows.

### Parameters

`_init_params` builds one set of tensors for all graphs. The input map is
shared, the layer weights are indexed by depth, and the output map is sized by
the number of classes:

```python
    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        width = self.graphs[0][2].shape[1]
        h = self.hidden

        def mat(fan_in: int, shape: tuple) -> np.ndarray:
            return rng.normal(0.0, np.sqrt(1.0 / fan_in), shape)

        self.params["W_in"] = mat(width, (h, width))
        self.params["b_in"] = np.zeros(h)
        for layer in range(self.layers):
            if self.variant == "gin":
                self.params[f"W1_{layer}"] = mat(h, (h, h))
                self.params[f"b1_{layer}"] = np.zeros(h)
                self.params[f"W2_{layer}"] = mat(h, (h, h))
                self.params[f"b2_{layer}"] = np.zeros(h)
                if self.learn_epsilon:
                    self.params[f"eps_{layer}"] = np.array(self.epsilon)
            else:
                self.params[f"W_s_{layer}"] = mat(h, (h, h))
                self.params[f"W_n_{layer}"] = mat(h, (h, h))
                self.params[f"b_{layer}"] = np.zeros(h)
        self.params["W_out"] = mat(h, (self.n_classes, h))
        self.params["b_out"] = np.zeros(self.n_classes)
```

The scale is He-style: standard deviation \(1/\sqrt{\text{fan-in}}\). The
biases start at zero. `epsilon` is stored as a zero-dimensional array so that
`fit` can update it in place with the same code path as a matrix. When
`learn_epsilon` is false the key is absent, and the forward pass falls back to
the constructor argument.

For `wl_test` the parameters are different: the input is a colour histogram
with one entry per training colour, plus one bucket for unseen colours. There
is no input map, no layer weights, and no epsilon; `_build_wl_vocab` creates
only `W_out` and `b_out`.

### The GIN forward pass

`_forward_graph` projects the features once and then runs the chosen layer at
every depth. The GIN branch is a direct transcription of (1) and (2):

```python
    def _forward_graph(self, graph) -> tuple:
        n, edges, x = graph
        nbrs = _nbrs(n, edges)
        h = x @ self.params["W_in"].T + self.params["b_in"]
        caches = []
        for layer in range(self.layers):
            if self.variant == "gin":
                agg = _aggregate(h, nbrs, "sum")
                eps = float(self.params.get(f"eps_{layer}", self.epsilon))
                combined = (1.0 + eps) * h + agg
                a1 = (combined @ self.params[f"W1_{layer}"].T
                      + self.params[f"b1_{layer}"])
                r = _relu(a1)
                h_new = (r @ self.params[f"W2_{layer}"].T
                         + self.params[f"b2_{layer}"])
                caches.append((nbrs, h, agg, combined, a1, r))
            else:
                mode = "mean" if self.variant == "mean_agg" else "sum"
                agg = _aggregate(h, nbrs, mode)
                a = (h @ self.params[f"W_s_{layer}"].T
                     + agg @ self.params[f"W_n_{layer}"].T
                     + self.params[f"b_{layer}"])
                h_new = _relu(a)
                caches.append((nbrs, h, agg, a))
            h = h_new
        pooled = (h.mean(axis=0) if self.variant == "mean_agg"
                  else h.sum(axis=0))
        logits = self.params["W_out"] @ pooled + self.params["b_out"]
        return logits, (n, x, caches, h, pooled, nbrs)
```

Every intermediate needed by the backward pass is stored in `caches`: the
neighbour list, the previous state, the aggregate, the pre-MLP sum, the
pre-activation, and the ReLU output. Nothing is recomputed.

The pooled vector is the sum over nodes for `gin` and `sum_agg`, and the mean
for `mean_agg`. The logits are a linear map of that vector. A batch of graphs
is not stacked into one big block; each graph is a separate call, which keeps
the indexing simple and is fine at the sizes this atom targets.

`wl_test` takes the other branch. `_forward_wl` builds the colour histogram
and applies the linear head:

```python
    def _forward_wl(self, graph) -> tuple:
        n, e, x = graph
        hist = np.zeros(self.n_colors)
        for sig in _wl_signatures(n, e, x, self.layers):
            hist[self.wl_vocab.get(sig, self.wl_unknown)] += 1.0
        logits = self.params["W_out"] @ hist + self.params["b_out"]
        return logits, (hist,)
```

The histogram is the only feature. A colour that never appeared in training
lands in the shared `wl_unknown` bucket, which is the right behaviour for a
transductive baseline and the wrong behaviour for a model that must generalise
to new node labels.

### The 1-WL signature

`_wl_signatures` returns the full colour history of every node, not a
compressed integer colour. The history is a nested tuple: the initial colour
is the degree paired with the rounded feature vector, and each layer wraps the
previous colour together with the sorted neighbour colours:

```python
def _wl_signatures(n: int, edges: np.ndarray, features: np.ndarray,
                   layers: int) -> list:
    """Canonical 1-WL colour history for every node."""
    nbrs = _nbrs(n, edges)
    feats = [tuple(np.round(row, 8)) for row in features]
    colours = [(int(nbrs[v].size), feats[v]) for v in range(n)]
    for _ in range(layers):
        colours = [
            (colours[v], tuple(sorted(colours[u] for u in nbrs[v])))
            for v in range(n)
        ]
    return colours
```

Two nodes have the same signature exactly when they have the same colour at
every round. The nested form is canonical without a hash table: the neighbour
tuples are sorted, and Python compares tuples lexicographically, so equal
multisets produce equal nested tuples. The initial colour includes the degree
in addition to the features; this is redundant for 1-WL, since the first
neighbour multiset already reveals the count, but it makes the first round
informative even when the feature vectors are constant.

The price of storing the full history is size. A signature at depth \(L\)
contains the whole unrolled subtree of radius \(L\), which can grow
exponentially with \(L\) on a regular graph. The compressed WL algorithm
replaces each signature by an integer label and runs in linear time per
round. The atom uses the history because the demo needs to compare exact
signatures and because two layers on small graphs are cheap.

`_wl_histograms` is the free-function version used by the demo. It builds one
shared vocabulary over a list of graphs, sorts the keys for determinism, and
counts occurrences. `GIN._build_wl_vocab` does the same on the training set
only and reserves one extra bucket for unseen colours.

### The backward pass

The GIN branch of `_backward` follows (17) and (18). The readout gradient is
split evenly for the mean variant and copied for the sum variant; then the
layers are walked in reverse:

```python
        n, x, caches, h, pooled, _ = cache
        grads["W_out"] += np.outer(dlogits, pooled)
        grads["b_out"] += dlogits
        dpooled = self.params["W_out"].T @ dlogits
        if self.variant == "mean_agg":
            dh = np.tile(dpooled / n, (n, 1))
        else:
            dh = np.tile(dpooled, (n, 1))
        for layer in range(self.layers - 1, -1, -1):
            if self.variant == "gin":
                nbrs, h_prev, agg, combined, a1, r = caches[layer]
                grads[f"W2_{layer}"] += dh.T @ r
                grads[f"b2_{layer}"] += dh.sum(axis=0)
                dr = dh @ self.params[f"W2_{layer}"]
                da1 = dr * _relu_grad(a1)
                grads[f"W1_{layer}"] += da1.T @ combined
                grads[f"b1_{layer}"] += da1.sum(axis=0)
                dcombined = da1 @ self.params[f"W1_{layer}"]
                eps = float(self.params.get(f"eps_{layer}", self.epsilon))
                if f"eps_{layer}" in grads:
                    grads[f"eps_{layer}"] += float(
                        np.sum(dcombined * h_prev))
                dh_prev = dcombined * (1.0 + eps)
                for v, nb in enumerate(nbrs):
                    for u in nb:
                        dh_prev[u] += dcombined[v]
                dh = dh_prev
```

The order inside the layer is the reverse of the forward pass: the second
linear layer, its ReLU, the first linear layer, the epsilon, then the scatter
into the neighbours. `dh.T @ r` sums the outer products over nodes, which is
the matrix form of (17). The epsilon gradient is the inner product of
`dcombined` with `h_prev`, summed over nodes; the parameter is a
zero-dimensional array, so its gradient is accumulated with `+=` on a scalar
target.

The scatter loop is deliberately explicit. `dcombined[v]` is the gradient of
node \(v\)'s combined vector; every neighbour \(u\) received that vector in
its sum, so the same gradient is added to `dh_prev[u]`. With a symmetric
neighbour list, each edge is visited from both endpoints.

The linear variants share the same readout code and differ only in the layer
block:

```python
            else:
                nbrs, h_prev, agg, a = caches[layer]
                da = dh * _relu_grad(a)
                grads[f"W_s_{layer}"] += da.T @ h_prev
                grads[f"W_n_{layer}"] += da.T @ agg
                grads[f"b_{layer}"] += da.sum(axis=0)
                dh_prev = da @ self.params[f"W_s_{layer}"]
                dagg = da @ self.params[f"W_n_{layer}"]
                for v, nb in enumerate(nbrs):
                    if nb.size == 0:
                        continue
                    share = (dagg[v] / nb.size
                             if self.variant == "mean_agg" else dagg[v])
                    for u in nb:
                        dh_prev[u] += share
                dh = dh_prev
```

The ReLU derivative is applied once, to the pre-activation, before any of the
weight gradients are formed. The mean branch divides each source gradient by
the source's degree before scattering, which is the \(1/n_u\) factor in (19).

### Training

`loss_and_grads` runs one forward and one backward pass per graph, accumulating
both the loss and the parameter gradients. The softmax uses the max-shifted
form for stability:

```python
    def loss_and_grads(self) -> tuple:
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        loss = 0.0
        g_count = len(self.graphs)
        for g, graph in enumerate(self.graphs):
            logits, cache = self._forward(graph)
            y = int(self.labels[g])
            z = logits - logits.max()
            prob = np.exp(z)
            prob /= prob.sum()
            loss -= float(np.log(prob[y] + 1e-12)) / g_count
            dlogits = prob.copy()
            dlogits[y] -= 1.0
            dlogits /= g_count
            self._backward(dlogits, cache, grads)
        return loss, grads
```

`dlogits` is the gradient of the cross-entropy with respect to the logits:
the softmax probability with one subtracted at the true class, divided by the
number of graphs. The division by `g_count` makes the accumulated gradient the
gradient of the mean loss, matching (16).

`fit` is a plain Adam loop. Every parameter tensor gets its own first and
second moment, weight decay is added to the gradient of matrices whose names
start with `W`, and the bias correction uses the step counter:

```python
    def fit(self) -> GIN:
        """Full-batch Adam on the graph classification loss."""
        state = {k: (np.zeros_like(v), np.zeros_like(v))
                 for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.epochs):
            loss, grads = self.loss_and_grads()
            self.steps += 1
            for k, g in grads.items():
                if k.startswith("W"):
                    g = g + self.weight_decay * self.params[k]
                m, v = state[k]
                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * g * g
                state[k] = (m, v)
                mhat = m / (1.0 - b1 ** self.steps)
                vhat = v / (1.0 - b2 ** self.steps)
                self.params[k] = self.params[k] - self.lr * mhat / (
                    np.sqrt(vhat) + eps)
            self.loss_history.append(loss)
        return self
```

The `W` prefix also matches `W_in`, `W_out`, `W_s`, `W_n`, `W1`, and `W2`.
It does not match `b1`, `b2`, `b_out`, or `eps`, which is the intended
partition. `loss_history` is the full-batch loss before each update, so the
first entry is the initial loss and the last is the loss after the final
update.

### What the demo checks

The first block isolates the aggregator on a star with two and four leaves.
Every node has feature one, so the centre's sum is the number of leaves and
its mean is one:

```text
== sum versus mean on a star ==
  2 leaves: centre sum=2 mean=1
  4 leaves: centre sum=4 mean=1
```

The second block pins the full GIN update to a closed form. With one hidden
unit, all weights equal to one, zero biases, and \(\epsilon=0\), the layer
computes \(h_v'=(1+\deg(v))\cdot 1\). Summing over the star gives
\((1+k)+2k=3k+1\):

```text
== GIN update closed form ==
  2 leaves: (1+eps)h + sum gives pooled 7
  4 leaves: (1+eps)h + sum gives pooled 13
```

The third block removes the MLP and keeps only the linear aggregation. With
`W_s = 0` and `W_n = 1`, the pooled value is the sum of the neighbour counts:
the centre sees \(k\) and each leaf sees one, so the total is \(2k\). The mean
variant divides each node's aggregate by its degree first and then averages
the node states, so every node sees one and the pooled value is one:

```text
== linear sum and mean ==
  sum_agg   pooled for 2 and 4 leaves: [4.0, 8.0]
  mean_agg  pooled for 2 and 4 leaves: [1.0, 1.0]
```

The fourth block is the ceiling. A six-cycle and two disjoint triangles are
both 2-regular with six nodes and no triangles through any node, so 1-WL
assigns every node the same colour at every round. The histograms are equal,
and a randomly initialised GIN produces the same graph vector for both. A
path and a triangle have different degree profiles, so their histograms
differ:

```text
== 1-WL ceiling ==
  cycle and two triangles share the WL histogram and the GIN vector
  a path and a triangle get different WL histograms
```

The fifth block checks every analytic gradient against a central difference
with step \(10^{-6}\). The graphs are a four-node path with two-dimensional
features, a triangle, and a four-leaf star; the labels are two classes. The
loop perturbs each parameter entry, evaluates the loss on both sides, and
restores the original value. It covers every tensor, including the epsilon
scalars of `gin`:

```text
== finite-difference gradients ==
  gin       worst error 8.8e-11
  sum_agg   worst error 7.8e-11
  mean_agg  worst error 8.8e-11
  wl_test   worst error 3.2e-11
```

The star-counting task is the end-to-end test. There are four classes, one per
leaf count from two to five, with four copies of each graph. Three copies of
each class are used for training and one for testing, so the model sees twelve
graphs and is scored on four. The architecture is two layers with eight hidden
units, trained for 200 full-batch Adam steps at learning rate 0.05:

```text
== star counting ==
  gin       train=1.000 test=1.000 loss=2.4295->0.0177
  sum_agg   train=1.000 test=1.000 loss=9.9169->0.1849
  mean_agg  train=0.250 test=0.250 loss=1.4504->1.3863
  wl_test   train=1.000 test=1.000 loss=1.3863->0.0017
```

The mean variant is the informative failure. Every node of every star has
feature one and mean aggregate one, so the layer maps all nodes to the same
embedding; the mean readout then maps every graph to the same vector, and the
classifier can only predict one class. Its accuracy is one quarter, the
fraction of the test set in that class. The sum variants keep the count and
separate all four classes. `wl_test` starts from a sufficient statistic and
therefore fits almost perfectly; `gin` has to learn the counting function and
ends at a larger loss while still classifying every graph correctly.

The initial loss of `sum_agg` is much larger than the others. The unnormalised
sum readout adds one hidden vector per node, so the logits of a six-node star
are several times larger than those of a mean-pooled model. Adam corrects the
scale in the first few steps; the final loss is small and the accuracy is
perfect.

The refusals block wraps 25 malformed calls and counts those that raise. The
cases cover the graph contract (empty list, wrong label length, label out of
range, zero nodes, self-loop, duplicate edge, endpoint out of range, feature
row count, non-integer endpoint, non-finite feature, width mismatch), the
hyperparameters (one class, unknown variant, zero hidden width, zero layers,
infinite epsilon, non-boolean `learn_epsilon`, zero epochs, zero learning
rate, negative weight decay, negative seed), and the inspection API (wrong
label shape, label out of range, missing labels for new graphs, malformed
graph passed to `logits`). The output is

```text
== refusals ==
  25 of 25 malformed calls refused
```

and the script ends with `gin demo passed`.

## Complexity

Let \(n\) be the number of nodes, \(m\) the number of undirected edges, \(d\)
the input feature width, \(h\) the hidden width, \(L\) the number of layers,
\(K\) the number of classes, and \(G\) the number of graphs.

| Stage | Time per graph | Memory |
|:--|:--|:--|
| Input projection | \(O(ndh)\) | \(O(nh)\) |
| Aggregation, one layer | \(O(mh)\) | \(O(nh)\) |
| MLP update, one layer | \(O(nh^2)\) | \(O(nh)\) |
| Readout | \(O(nh)\) | \(O(h)\) |
| Classifier | \(O(Kh)\) | \(O(K)\) |
| Backward, one layer | \(O(nh^2+mh)\) | \(O(nh)\) |
| WL signature, one layer | \(O(\sum_v \lvert S_L(v)\rvert)\) | \(O(n)\) colours |

The forward cost per graph is \(O(ndh+L(nh^2+mh)+nh+Kh)\). The backward pass
has the same leading term, so one epoch over \(G\) graphs costs
\(O(G\,(ndh+L(nh^2+mh)))\). The aggregation is linear in the edges because
each edge contributes one vector addition; the quadratic term comes from the
\(h\times h\) matrices and is independent of the graph structure.

The memory column is the peak for the stage. Training stores the caches for
every layer: previous state, aggregate, combined vector, pre-activation, and
ReLU output, so the per-graph activation memory is \(O(Lnh)\). The parameters
are \(O(Lh^2+dh+Kh)\), independent of the graph size.

The WL row is different in kind. The implementation stores the unrolled
subtree \(S_L(v)\) at every node, whose size is bounded by the number of nodes within
distance \(L\), and can be exponential in \(L\) on a regular tree. The
compressed algorithm, which replaces each signature by an integer and hashes
the multiset, is \(O((n+m)L)\). At the two layers used here the constant is
small, but a production WL baseline should use the compressed form. Because
the vocabulary is shared across the dataset, the histogram width is the
number of distinct colours in the training set plus one unknown bucket, not a
function of \(n\).

## Failure modes

**The 1-WL ceiling is real.** Any two \(k\)-regular graphs with the same number
of nodes and the same initial colours receive the same 1-WL histogram, so GIN
cannot separate them. The
six-cycle and the two triangles are the smallest example in the demo. More
generally, GIN cannot count triangles, cannot detect a chordless four-cycle,
and cannot distinguish strongly regular graphs with the same parameters. The
fix is to change the architecture, not the training: \(k\)-WL, substructure
counts, distance encodings, or random node features. A useful diagnostic is to
train `wl_test` on the same split; if a GNN does not beat it, the extra
machinery is not using structure beyond 1-WL.

**Mean aggregation erases cardinality.** The star demo is the clean case.
Degree-normalised GCN-style layers have the same blind spot: they are good at
relative neighbourhood patterns and bad at counting. If the target depends on
the number of neighbours, use sum or a concatenation of sum and mean.

**The sum readout scales with graph size.** A large graph contributes more
terms to the pooled vector, so its logits are larger and its loss dominates
the batch. The demo's `sum_agg` starts at a loss of 9.9 for this reason.
Normalising the readout or using a learned attention pool fixes the scale but
changes what the model can represent; a sum followed by a linear map is the
GIN choice precisely because it preserves size.

**The theorem is an existence statement.** A trained GIN can collapse two
distinct colours into the same embedding if the weights are not injective.
Nothing in the loss enforces injectivity, and a small hidden width makes
collisions likely. If exact separation matters, widen the layer, check the
rank of the node embeddings, or compare against `wl_test`. The gap between
the two is a direct measure of how much the learned model has lost.

**Epsilon at minus one removes the centre.** The constructor accepts any
finite epsilon, including \(-1\), which zeroes the self term. That is a legal
linear layer but a poor default; keep the initial value at zero and let the
gradient move it, or constrain it away from \(-1\) in application code.

**Duplicate edges are rejected, not merged.** A multigraph with parallel edges
is a different object from a simple graph, and summing the duplicates would
silently change the degree. Convert to a weighted simple graph before building
the model.

**Feature rounding in the WL baseline.** `_wl_signatures` rounds continuous
features to eight decimals before hashing. Two nodes whose features differ by
less than \(10^{-8}\) are treated as equal. For one-hot or integer features
this is exact; for continuous features it is a resolution choice, and a very
fine distinction can disappear. The GIN variants do not round, so they can
separate what `wl_test` cannot.

**Unseen colours at test time.** `wl_test` maps a colour that was not in the
training vocabulary to one shared unknown bucket. It is a transductive
baseline: good for a fixed graph collection, weak for a new graph with new
node labels. The message-passing variants generalise continuously because
their input is the feature vector, not a colour id.

## Applications

**Molecular property prediction.** GIN was introduced for graph
classification, and molecular datasets are its natural home: atoms are nodes,
bonds are edges, and the label is a property such as solubility, toxicity, or
binding affinity. Sum aggregation counts functional groups; the sum readout
counts atoms. The TU dataset collection (MUTAG, PTC, PROTEINS, IMDB-BINARY)
is the standard benchmark, and GIN is a strong baseline on all of them.

**Program analysis and type inference.** Control-flow graphs, abstract syntax
trees, and data-flow graphs are graphs with heterogeneous node labels. A GIN
layer can propagate type information or taint labels through the graph, and
the sum aggregation respects the fact that a node with three callers is
different from a node with one. The 1-WL limit is a feature here: two programs
with the same local structure should receive the same embedding.

**Combinatorial reasoning.** Graph neural networks for SAT, ILP, and planning
use message passing over the constraint graph. GIN-style sum aggregation is
common when the number of constraints matters, and the WL analogy explains
which formulas the network can and cannot distinguish.

**A diagnostic baseline for new architectures.** The cheapest experiment on
any new graph dataset is to train `wl_test` and a small GIN. If a graph
transformer or a higher-order network does not beat them, its extra capacity
is not being used on structure that 1-WL can already see. Reporting the WL
baseline is now standard practice in graph benchmark papers.

**Graph-level representation learning.** The pooled graph vector from a GIN is
a general-purpose embedding. It is used as a state representation in
reinforcement learning over graphs, as a feature for downstream regression,
and as the encoder in molecular generative models. The sum readout makes the
embedding sensitive to graph size, which is often exactly what the downstream
task needs.

## References

1. Xu, K., Hu, W., Leskovec, J., and Jegelka, S. *How Powerful are Graph
   Neural Networks?* International Conference on Learning Representations
   (ICLR), 2019. arXiv:1810.00826. The GIN layer, the epsilon term, the
   sum/mean/max comparison, and the 1-WL theorem.
2. Weisfeiler, B. and Leman, A. *A reduction of a graph to a canonical form
   and an algebra arising during this reduction.* Nauchno-Technicheskaya
   Informatsiya, Series 2, 1968. The original colour-refinement procedure.
3. Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R.,
   and Smola, A. *Deep Sets.* Advances in Neural Information Processing
   Systems (NeurIPS), 2017. The permutation-invariant sum-decomposition that
   underlies the injectivity argument.
4. Gilmer, J., Schoenholz, S., Riley, P., Vinyals, O., and Dahl, G. *Neural
   Message Passing for Quantum Chemistry.* International Conference on
   Machine Learning (ICML), 2017. The general message-passing framework that
   GIN specialises.
5. Morris, C., Ritzert, M., Fey, M., Hamilton, W., Lenssen, J., Rattan, G.,
   and Grohe, M. *Weisfeiler and Leman Go Neural: Higher-order Graph Neural
   Networks.* AAAI Conference on Artificial Intelligence, 2019. The
   \(k\)-WL hierarchy and the limits of 1-WL message passing.
6. Kipf, T. and Welling, M. *Semi-Supervised Classification with Graph
   Convolutional Networks.* ICLR, 2017. The mean-aggregation contrast case.
7. Shervashidze, N., Schweitzer, P., van Leeuwen, E., Mehlhorn, K., and
   Borgwardt, K. *Weisfeiler-Lehman Graph Kernels.* Journal of Machine
   Learning Research, 12:2539–2561, 2011. The WL subtree kernel and the
   histogram construction used by `wl_test`.
8. Errica, F., Podda, M., Bacciu, D., and Micheli, A. *A Fair Comparison of
   Graph Neural Networks for Graph Classification.* ICLR, 2020. The
   evaluation protocol and the case for simple baselines on small datasets.
