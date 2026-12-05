# GraphSAGE — inductive node embeddings by neighbour aggregation

GraphSAGE learns a function, not a table. A node's vector is built from its
own features and a summary of its neighbours, using weights shared by every
node. That one design choice makes the model inductive: a node that was not
in the training graph, or an entirely new graph, is scored by running the same
aggregator and the same linear layers. Nothing is looked up by node id.

This atom implements one GraphSAGE layer followed by a linear softmax head.
The layer is the part that matters; stacking it is a loop. The first four
variants are four answers to the only real question in the layer: how do you
summarise a set of neighbour vectors? `mean` averages them, `pool` takes a
learned coordinate-wise maximum, `lstm` reads them as a sequence, and
`gcn_agg` folds the self feature into a normalised average. The last two,
`inductive` and `mini_batch`, keep the mean aggregator and change the
neighbourhood cap and the optimiser loop, so the demo can test new-graph
prediction and batched training without inventing new mathematics.

The demo checks the aggregators against hand-computed rows, checks the
analytic gradients against finite differences, trains all six variants on a
four-class graph, and scores a second graph drawn from the same distribution.
It also checks that `mean` and `inductive` agree when no node exceeds the
neighbour cap.

## Intuition

A node's label usually depends on its neighbours. A citation paper is
classified by the papers it cites; a user's interests are predicted from
their friends; a molecule's atom is typed by the atoms it bonds to. The
simplest use of that signal is to average the neighbours' features and
classify the result. GraphSAGE keeps the average as one option but makes the
summary a learned function, so the model can decide which neighbour
statistics matter.

The important shift is from transductive to inductive. node2vec and DeepWalk
learn one embedding per node. If a new node arrives, there is no vector for
it, and the usual fix is to retrain. GraphSAGE learns \(W_s\), \(W_n\), and
the classifier weights; a new node brings its own features and edges, and
the forward pass produces its vector. The training graph only supplies
examples of how to aggregate.

A second shift is that the aggregator must be permutation-invariant, because
a set of neighbours has no order. Mean, pool, and the GCN average satisfy
that by construction. The LSTM does not, so it is trained on a fresh random
permutation of the neighbours each epoch and used as a rich, order-sensitive
function rather than a principled set function. The paper includes it as an
empirical option, not because graphs have sequences.

One layer gives a one-hop receptive field: a node sees its neighbours, not
its neighbours' neighbours. That is enough to show the mechanism and to keep
the backward pass readable. A deeper model would call the same block once
per layer.

## Variants

| Variant | Aggregator | Training | Pick it when |
|:--|:--|:--|:--|
| `mean` | mean of neighbour features | full batch | cheap baseline |
| `lstm` | LSTM over a random order | full batch | order matters |
| `pool` | max of ReLU projections | full batch | feature detectors |
| `gcn_agg` | normalised self + neighbours | full batch | GCN-style average |
| `inductive` | mean, cap 10 | full batch | new-graph scoring |
| `mini_batch` | mean, cap 5 | batches | large graphs |

`inductive` and `mini_batch` are configurations, not new aggregation
functions. The first pins `max_neighbors=10`; the second pins
`max_neighbors=5` and switches `fit` to sample a batch of labelled nodes per
step. Passing `max_neighbors` explicitly overrides either default. The demo
checks the equivalence: on a graph whose maximum degree is 10, `mean` and
`inductive` initialise from the same seed, see the same neighbours, and
produce identical logits.

The aggregators trade bias for variance. Mean assumes every neighbour is
equally useful and averages away noise; it is the most stable and the
cheapest. Pool learns a projection and keeps the strongest response per
coordinate, which can separate neighbours that carry different signals, but
the max is non-smooth and its gradient is sparse. The LSTM can model
interactions between neighbours, at the cost of an order-dependent function
and a much larger computation. The GCN aggregator is the normalised average
with a self-loop; it is the closest to the original GCN and has no separate
self projection.

## Derivation

Let \(G=(V,E)\) be an undirected graph with \(n=|V|\) nodes and \(m=|E|\)
edges. Node \(v\) has a feature vector \(x_v\in R^d\). A subset
\(V_L\subseteq V\) carries labels \(y_v\in\{1,\dots,C\}\). The other nodes
are unlabelled but still take part in the graph and in their neighbours'
aggregates.

### One layer

The layer computes a neighbourhood summary \(a_v\), combines it with the
node's own feature, applies a ReLU, and feeds a linear classifier:

$$a_v=\mathrm{AGG}\left(\{x_u:u\in N(v)\}\right) \qquad (1)$$

$$h_v=\mathrm{ReLU}\left(W_s x_v+W_n a_v+b\right) \qquad (2)$$

$$z_v=W_o h_v+b_o,\qquad p_v=\mathrm{softmax}(z_v) \qquad (3)$$

The parameters are \(W_s\in R^{h\times d}\), \(W_n\in R^{h\times a}\),
\(b\in R^h\), \(W_o\in R^{C\times h}\), and \(b_o\in R^C\). The width
\(a\) is \(d\) for the mean and GCN aggregators and `agg_hidden` for pool
and LSTM. The same weights are used at every node, which is what makes the
model inductive and keeps the parameter count independent of \(n\).
Equations (1)--(3) describe the mean, pool, and LSTM path; `gcn_agg`
replaces (1)--(2) with (7)--(8), where the self feature is inside the
aggregate.

Equation (2) is equivalent to concatenating the self and neighbour vectors
and multiplying by one block matrix:

$$W[x_v;a_v]+b=W_s x_v+W_n a_v+b \qquad (4)$$

with \(W=[W_s\;W_n]\). The code keeps the two projections separate because
the gradients are easier to read, but the equivalence explains why this is
still the GraphSAGE "concat" variant.

### Loss

Only labelled nodes contribute to the objective:

$$L=-\frac{1}{|V_L|}\sum_{v\in V_L}\log p_{v,y_v} \qquad (5)$$

For a batch \(B\subseteq V_L\), the code uses \(|B|\) in place of \(|V_L|\)
and averages the per-node losses. Unlabelled nodes in the batch, if any,
have zero gradient; `fit` never puts them in a batch.

### Aggregators

The mean aggregator is

$$a_v=\frac{1}{|N(v)|}\sum_{u\in N(v)}x_u \qquad (6)$$

with \(a_v=0\) when \(N(v)=\emptyset\). An isolated node is therefore
classified from its own features alone. The implementation averages the
standardised features, not the raw ones, because \(x_v\) in equation (2) is
also standardised.

The GCN aggregator includes the self feature in the average and divides by
the number of terms:

$$a_v=\frac{1}{1+|N(v)|}\left(x_v+\sum_{u\in N(v)}x_u\right) \qquad (7)$$

$$h_v=\mathrm{ReLU}\left(W_g a_v+b_g\right) \qquad (8)$$

This is the GraphSAGE GCN variant, not the symmetric propagation of the
original GCN. The original uses \(D^{-1/2}(A+I)D^{-1/2}\), which weights a
high-degree neighbour less; equation (7) uses a row-normalised mean, which
weights every neighbour equally. The difference matters on graphs with hubs,
and it is the reason the variant is named `gcn_agg` rather than `gcn`.

The pool aggregator projects each neighbour, applies a ReLU, and takes the
coordinate-wise maximum:

$$a_v=\max_{u\in N(v)}\mathrm{ReLU}\left(W_p x_u+b_p\right) \qquad (9)$$

where the max is elementwise over the `agg_hidden` coordinates. For an empty
neighbourhood, \(a_v=0\). The max makes the aggregator invariant to
permutation and lets each coordinate select a different neighbour.

The LSTM aggregator reads the neighbours in some order
\((x_1,\dots,x_T)\), with \(T=|N(v)|\), and returns the final hidden state.
With gates packed into \(W_x\in R^{4a\times d}\), \(U_h\in R^{4a\times a}\),
and \(b\in R^{4a}\):

$$\begin{aligned}
i_t&=\sigma(W_i x_t+U_i h_{t-1}+b_i)\\
f_t&=\sigma(W_f x_t+U_f h_{t-1}+b_f)\\
o_t&=\sigma(W_o x_t+U_o h_{t-1}+b_o)\\
g_t&=\tanh(W_g x_t+U_g h_{t-1}+b_g)\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t\\
h_t&=o_t\odot\tanh(c_t)
\end{aligned} \qquad (10)$$

and \(a_v=h_T\). The initial \(h_0\) and \(c_0\) are zero. The code shuffles
the neighbour list during training, so the LSTM sees a different order each
epoch; at inference it uses the sorted adjacency, which is deterministic but
not the random permutations seen in training. That mismatch is a real
limitation, discussed below.

### Backward pass

Let \(\delta_v=\partial L/\partial z_v\). For a labelled node,

$$\delta_v=\frac{1}{|B|}\left(p_v-e_{y_v}\right) \qquad (11)$$

and for an unlabelled node \(\delta_v=0\). The classifier and the hidden
layer then follow the usual chain rule:

$$\frac{\partial L}{\partial W_o}=\sum_v\delta_v h_v^\top,\qquad
\frac{\partial L}{\partial b_o}=\sum_v\delta_v \qquad (12)$$

$$\frac{\partial L}{\partial h_v}=W_o^\top\delta_v \qquad (13)$$

$$\delta_v^{\mathrm{pre}}=\frac{\partial L}{\partial h_v}
\odot\mathbf{1}[h_v>0] \qquad (14)$$

$$\frac{\partial L}{\partial W_s}=\sum_v\delta_v^{\mathrm{pre}}x_v^\top,
\qquad
\frac{\partial L}{\partial W_n}=\sum_v\delta_v^{\mathrm{pre}}a_v^\top
\qquad (15)$$

$$\frac{\partial L}{\partial a_v}=W_n^\top\delta_v^{\mathrm{pre}} \qquad (16)$$

The ReLU derivative is zero at \(h_v=0\), matching the code's `h > 0.0`.
For `gcn_agg`, equations (15) and (16) are replaced by a single projection
of \(a_v\): the self feature is already inside \(a_v\), so only \(W_g\) and
\(b_g\) receive gradients.

The mean aggregator has no parameters, so its backward pass stops at
\(\partial L/\partial a_v\); features are inputs, not parameters. The pool
aggregator routes each coordinate's gradient to the neighbour that won the
max. Let \(s_{u,j}=\mathrm{ReLU}((W_p x_u+b_p)_j)\) and
\(u(v,j)=\arg\max_{w\in N(v)}s_{w,j}\). Then

$$\frac{\partial L}{\partial W_p}
=\sum_v\sum_{j=1}^{a}\mathbf{1}[s_{u(v,j),j}>0]
\,\frac{\partial L}{\partial a_{v,j}}x_{u(v,j)}^\top
\qquad (17)$$

A tie picks the first maximum, so the subgradient is one valid choice, not a
unique one.

For the LSTM, let \(dh_t=\partial L/\partial h_t\) and
\(dc_t=\partial L/\partial c_t\). Starting from \(dh_T=\partial L/\partial
a_v\) and \(dc_T=0\),

$$do_t=dh_t\odot\tanh(c_t) \qquad (18)$$

$$dc_t\leftarrow dc_t+dh_t\odot o_t\odot(1-\tanh^2(c_t)) \qquad (19)$$

$$df_t=dc_t\odot c_{t-1},\quad
di_t=dc_t\odot g_t,\quad
dg_t=dc_t\odot i_t \qquad (20)$$

$$dc_{t-1}=dc_t\odot f_t \qquad (21)$$

$$\begin{aligned}
dz_t=\big[&di_t\odot i_t\odot(1-i_t),\\
&df_t\odot f_t\odot(1-f_t),\\
&do_t\odot o_t\odot(1-o_t),\\
&dg_t\odot(1-g_t^2)\big]
\end{aligned} \qquad (22)$$

$$\begin{aligned}
dh_{t-1}&=U_h^\top dz_t\\
dW_x&=\sum_t dz_t x_t^\top\\
dU_h&=\sum_t dz_t h_{t-1}^\top\\
db&=\sum_t dz_t
\end{aligned} \qquad (23)$$

The order of the four blocks in equation (22) is the same as the order in
which the gates are sliced from `z` in the forward pass. A mismatch there is
the classic silent LSTM bug: the loss still decreases, but the wrong gate
gets the gradient.

### Optimiser

The code uses Adam with L2 weight decay added to the gradient of every
matrix whose name starts with `W` or `U`:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2 \qquad (24)$$

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t} \qquad (25)$$

$$\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\qquad (26)$$

with \(\beta_1=0.9\), \(\beta_2=0.999\), and \(\epsilon=10^{-8}\). Biases are
not decayed. The step counter is global across epochs and batches, so the
bias correction is correct for mini-batch training as well.

### Why a new graph works

Nothing in equations (1)--(3) refers to a node id. The parameters are shared,
the aggregator reads only features and edges, and the classifier is a linear
map. For a new graph \(G'\) with the same feature dimension, compute
\(a'_v\) from \(G'\), apply the same \(W_s,W_n,b,W_o,b_o\), and read the
softmax. The number of nodes can differ; only \(d\) must match. The code's
`predict_graph` does exactly this, reusing the training mean and standard
deviation rather than recomputing them on the new graph.

## Code walkthrough

`GraphSAGE.__init__` validates the graph, standardises the features, builds
sorted adjacency lists, and initialises the parameters for the chosen
variant. `fit` runs Adam; `predict` and `predict_graph` run the forward pass
on the training graph and on a new one.

### Adjacency, sorted once

```python
        self.nbrs = [[] for _ in range(self.n)]
        for i, j in self.edges:
            self.nbrs[i].append(int(j))
            self.nbrs[j].append(int(i))
        for nb in self.nbrs:
            nb.sort()
```

The sort is not cosmetic. It fixes the order the LSTM sees at inference and
makes the pool argmax break ties deterministically. During training the
sampler may shuffle or subsample this list, but the underlying order is
stable.

### Standardisation is part of the model

```python
        self.mu = x.mean(axis=0)
        self.sigma = x.std(axis=0)
        self.sigma[self.sigma < 1e-12] = 1.0
        self.X = (x - self.mu) / self.sigma
```

A constant feature would otherwise divide by zero, so its scale is pinned to
1. The mean and standard deviation are computed on the graph passed to the
constructor. That is the training graph in a correct split; computing them
on all nodes, test nodes included, leaks the test distribution into the
weights.

### One parameter set per variant

```python
        if self.variant == "gcn_agg":
            p["W_gcn"] = rng.normal(0.0, np.sqrt(2.0 / f), (h, f))
            p["b_gcn"] = np.zeros(h)
        else:
            p["W_self"] = rng.normal(0.0, np.sqrt(2.0 / f), (h, f))
            p["b"] = np.zeros(h)
```

The He scale \(\sqrt{2/f}\) keeps the pre-activations of a ReLU layer of
width \(f\) at unit variance. The pool and LSTM branches add their own
matrices; `gcn_agg` deliberately has no `W_self`, because its aggregate
already contains the self feature.

### Sampling and truncation

```python
        if self.max_neighbors is not None and len(nb) > self.max_neighbors:
            if rng is None:
                nb = nb[:self.max_neighbors]
            else:
                nb = [int(x) for x in rng.choice(
                    nb, size=self.max_neighbors, replace=False)]
        if shuffle and len(nb) > 1:
            rng.shuffle(nb)
```

Training samples without replacement when the cap bites; inference
truncates the sorted list. Sampling without replacement is what the paper
does for its fixed-size neighbourhoods, and it keeps every neighbour's
chance of appearing equal within an epoch. The shuffle is only used by the
LSTM variant.

### The GCN aggregate

```python
        if self.variant == "gcn_agg":
            a = np.zeros((m, self.f))
            for k, v in enumerate(nodes):
                nb = nbr_lists[k]
                a[k] = ((X[v] + X[nb].sum(axis=0)) / (1.0 + len(nb))
                        if nb else X[v])
            return a, None
```

The denominator is \(1+\deg(v)\), and the numerator contains \(x_v\) once.
An isolated node returns \(x_v\), not zero, because the self term is the only
term. The `if nb` branch is the difference between this and the mean
aggregator, which returns zero for an empty neighbourhood.

### The mean aggregate

```python
        a = np.zeros((m, self.f))
        for k, nb in enumerate(nbr_lists):
            if nb:
                a[k] = X[nb].mean(axis=0)
        return a, None
```

This is the baseline in four lines. It is permutation-invariant by
construction and has no parameters. The zero row for an isolated node is
intentional: the self projection in `_forward` still gives the node a
representation.

### Pool caches the winner

```python
                z = X[nb] @ p["W_pool"].T + p["b_pool"]
                pooled = _relu(z)
                j = pooled.argmax(axis=0)
                a[k] = pooled[j, np.arange(self.agg_hidden)]
```

`j[col]` is the row of the neighbour that attained the maximum in column
`col`. The backward pass needs exactly this index to scatter the gradient
back to the winning neighbour. `argmax` returns the first maximum on ties,
so the tie-breaking rule is deterministic given the sorted neighbour list.

### LSTM forward: four gates, one matrix

```python
        for x in seq:
            z = p["W_x"] @ x + p["U_h"] @ h + p["b_lstm"]
            i = _sigmoid(z[:a])
            f = _sigmoid(z[a:2 * a])
            o = _sigmoid(z[2 * a:3 * a])
            g = np.tanh(z[3 * a:])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            cache.append((x, h, c, i, f, o, g, tc))
            h, c = h_new, c_new
```

The four gate blocks are stacked in the order input, forget, output, cell.
The cache stores the gate activations and the previous state, not the raw
pre-activation `z`; the backward pass needs \(i,f,o,g,\tanh(c_t)\) and can
reconstruct the rest. Slicing is the only thing that separates the gates,
so the block order must be identical in `_lstm_backward`.

### Forward: self plus neighbourhood

```python
        a, agg_cache = self._aggregate(nodes, nbr_lists, X)
        if self.variant == "gcn_agg":
            h = _relu(a @ p["W_gcn"].T + p["b_gcn"])
        else:
            h = _relu(X[nodes] @ p["W_self"].T + a @ p["W_neigh"].T + p["b"])
        logits = h @ p["W_out"].T + p["b_out"]
```

For every variant except `gcn_agg`, the node's own features and the
aggregate go through separate projections and are added before the ReLU.
That is equation (4): the sum is a concatenation with a block weight matrix,
written without materialising the concatenation.

### Stable softmax and the zero rows

```python
        z = logits[mask]
        z = z - z.max(axis=1, keepdims=True)
        prob = np.exp(z)
        prob /= prob.sum(axis=1, keepdims=True)
        rows = np.flatnonzero(mask)
        loss = float(-np.mean(np.log(prob[np.arange(rows.size), y[mask]]
                                      + 1e-12)))
        dlogits = np.zeros_like(logits)
        dlogits[rows] = prob
        dlogits[rows, y[mask]] -= 1.0
        dlogits /= rows.size
```

Subtracting the row maximum before `exp` is the standard guard against
overflow; it does not change the softmax. `rows` are positions in the batch,
not node ids. Unlabelled rows stay zero, so they contribute nothing to the
gradient even if a caller includes them. The final division makes the loss
the mean over labelled nodes, matching equation (5).

### Backward: output layer and ReLU

```python
        grads["W_out"] = dlogits.T @ h
        grads["b_out"] = dlogits.sum(axis=0)
        dh = dlogits @ p["W_out"]
        dpre = dh * (h > 0.0)
```

`dpre` is the gradient before the ReLU. The comparison is strict, so a unit
that is exactly zero gets no gradient. This is the convention the finite
difference check in the demo validates; a different subgradient at zero
would also be valid, but it would not match the code.

### Pool backward: scatter to the argmax

```python
                nb, pooled, j = cache_k
                dz = np.zeros_like(pooled)
                for col in range(self.agg_hidden):
                    if pooled[j[col], col] > 0.0:
                        dz[j[col], col] = da[k, col]
                dW += dz.T @ self.X[nb]
                db += dz.sum(axis=0)
```

Each column has one winning neighbour, so the loop writes at most one
gradient per column. The `pooled[...] > 0` check is the ReLU derivative: if
the winning projection was non-positive, the max is zero and the gradient is
dropped. The rest of the projection receives no gradient, which is why pool
gradients are sparse.

### LSTM backward: carry the cell state

```python
        for x, h_prev, c_prev, i, f, o, g, tc in reversed(cache):
            do = dh * tc
            dc = dc + dh * o * (1.0 - tc * tc)
            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc = dc * f
            dz = np.concatenate([
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                do * o * (1.0 - o),
                dg * (1.0 - g * g),
            ])
            dW += np.outer(dz, x)
            dU += np.outer(dz, h_prev)
            db += dz
            dh = p["U_h"].T @ dz
```

`dh` at the top of the loop is the gradient arriving from the next time
step, and `dc` is the cell-state gradient carried across steps. The two
paths out of \(h_t\) are the direct output path (`do`) and the path through
\(c_t\) (`dh * o * (1 - tc^2)`). After the gate gradients are formed, `dc` is
multiplied by \(f_t\) to cross the cell-state addition. The final `dh` is the
gradient for the previous step's hidden state.

### Mini-batch training

```python
                order = rng.permutation(np.flatnonzero(mask))
                total = 0.0
                for start in range(0, len(order), self.batch_size):
                    batch = order[start:start + self.batch_size]
                    nbr_lists = [self._neighbors(int(v), rng) for v in batch]
                    loss, grads = self.loss_and_grads(batch, nbr_lists)
                    self.steps += 1
                    self._adam(grads, state, self.steps, b1, b2, eps)
                    total += loss * len(batch)
                self.loss_history.append(total / len(order))
```

Each epoch is a fresh permutation of the labelled nodes, split into batches.
The sampler takes one hop, not the paper's recursive \(K\)-hop
neighbourhood, so the cost per step is bounded by `batch_size` times the
neighbour cap. The epoch loss is weighted by batch size, which makes it the
mean over all labelled nodes even when the last batch is short.

### Inductive prediction

```python
        X = (x - self.mu) / self.sigma
        nodes = np.arange(n)
        nbr_lists = [self._sample_list(adj[v]) for v in nodes]
        logits, _ = self._forward(nodes, nbr_lists, X)
        return logits
```

`predict_graph` rebuilds the adjacency of the new graph, standardises its
features with the training statistics, and calls the same `_forward`. It
does not touch `self.nbrs` or `self.labels`, and no parameter is indexed by a
node id, so the new graph may have a different number of nodes. Only the
feature width must match.

## Complexity

Let \(n\) be nodes, \(m\) edges, \(d\) input features, \(h\) hidden width,
\(a\) the aggregator width, \(C\) classes, \(L\) labelled nodes, \(B\) the
batch size, and \(K\) the neighbour cap. The adjacency build is
\(O(n+m)\), standardisation is \(O(nd)\), and the output layer is
\(O(nCh)\) per pass.

| Variant | Time per epoch | Extra memory |
|:--|:--|:--|
| `mean` | \(O(ndh+md+nCh)\) | \(O(nh+nd)\) |
| `gcn_agg` | \(O(ndh+md+nCh)\) | \(O(nh+nd)\) |
| `pool` | \(O(mda+nha+ndh+nCh)\) | \(O(ma+nh)\) |
| `lstm` | \(O(ma(d+a)+nha+ndh+nCh)\) | \(O(m(d+a)+nh)\) |
| `mini_batch` | \(O(L(Kd+dh+Ch))\) | \(O(BKd+Bh)\) |

The mean and GCN rows are dominated by \(ndh\) on sparse graphs and by
\(md\) on dense ones. Pool adds a factor \(a\) on every edge because each
neighbour is projected before the max. The LSTM adds \(a^2\) per edge for
the recurrent matrix; it is the most expensive variant and the only one
whose cost grows with the square of the aggregator width.

The memory column is the part that bites in practice. The full-batch pool
and LSTM store one cache per edge for the backward pass, so pool memory is
\(O(ma)\) and LSTM memory is \(O(m(d+a))\), not \(O(na)\). On a graph with a
heavy-tailed degree distribution, a handful of hubs can dominate both time
and memory.
`max_neighbors` caps the per-node list, and `mini_batch` caps the number of
nodes in the cache, at the cost of sampling noise.

Adam stores two moments per parameter, so its memory is twice the parameter
count. The parameter count itself is independent of \(n\):
\(O(dh+hC)\) for mean, plus \(O(da+ah)\) for pool, plus \(O(ad+a^2+ah)\) for
LSTM.

## Failure modes

**Hub explosion.** By default, the full-batch variants do not cap the degree.
A node with \(10^4\) neighbours makes the mean aggregate cost \(10^4d\) and
the LSTM aggregate cost \(10^4a(d+a)\); a few such nodes can dominate an
epoch. The
symptom is a long tail in per-node time and, for pool and LSTM, a cache that
grows with \(m\).
`max_neighbors` fixes the cost but introduces sampling variance, and a cap
that is too small can drop the very neighbours that determine the label.
Plot the degree histogram before choosing a cap.

**One-hop blindness.** One layer sees only direct neighbours. A node whose
label is determined by a two-hop pattern, or a graph where labelled nodes are
far from the nodes you care about, will underfit. Stacking layers expands
the receptive field, but repeated mean aggregation also makes neighbouring
embeddings more similar; after a few layers the classifier sees almost the
same vector everywhere. The diagnostic is accuracy and average pairwise
cosine similarity as a function of depth. Residual connections and
different aggregators delay the collapse; they do not remove it.

**Standardisation leakage.** `__init__` computes `mu` and `sigma` from every
node in the graph it is given. If that graph includes the test nodes, their
feature distribution has already influenced the weights. The symptom is a
cross-validation score that drops when you move the standardisation inside
the split. Split the nodes first, construct the model on the training
subgraph, and pass the held-out features to `predict_graph`; the training
statistics are stored on the model for exactly that reason.

**LSTM order mismatch.** Neighbours are a set, but the LSTM reads a sequence.
Training shuffles the order each epoch; inference uses the sorted order.
The model can learn an order-dependent function that happens to work on the
training permutations and then sees a different distribution at test time.
The diagnostic is the spread of predictions over several random
permutations of the same neighbourhood. If the spread is large, use mean or
pool, or average the LSTM over permutations at inference.

**Isolated and low-degree nodes.** Mean and pool return zero for an empty
neighbourhood, so an isolated node is classified from its own features
alone. If those features are weak, no amount of graph structure helps. The
same effect appears at degree one, where the single neighbour dominates the
aggregate. Count the degree-0 and degree-1 nodes and report accuracy on them
separately; a good overall score can hide a completely uninformative
minority.

**Class imbalance and batch noise.** The loss is a plain mean over labelled
nodes, so a rare class contributes little. In mini-batch training, a batch
can contain no examples of a rare class, and the neighbour cap adds a second
source of variance. The symptom is a loss curve that is smooth on average
but produces different predictions across seeds. Use stratified batches,
class weights, or a larger batch size; check per-class recall, not just
accuracy.

## Applications

GraphSAGE is the right tool when the graph changes and the features are
available at prediction time. Citation networks gain new papers every day;
a fraud system sees new accounts and new transactions; a recommendation
system sees new users and items. A transductive embedding would need a
retraining pass for each new node, while GraphSAGE applies the stored
weights to the new local neighbourhood.

It is also a strong baseline for molecular and protein graphs, where atoms
or residues have features and the label is a property of the whole graph or
of a node. The mean and pool aggregators are cheap enough to run on many
small graphs, and the inductive property lets a model trained on one set of
molecules score a new assay without rebuilding an embedding table. This
atom's head is node-level; a graph-level task adds a readout that pools the
node vectors before the softmax.

The mini-batch variant is the one to use when the graph does not fit in
memory. Sampling one hop is enough for a one-layer model; a deeper model
needs recursive sampling, which is the main engineering difference between
this atom and a production system such as PyTorch Geometric's neighbour
loader.

The trap is using GraphSAGE on a graph where the edges are not informative
or where neighbours are heterophilous. Mean aggregation assumes that
neighbours are similar enough to average; on a graph where edges connect
opposite classes, the aggregate cancels the signal. The diagnostic is
simple: compare the model against a feature-only classifier. If the graph
does not improve the score, the aggregator is not helping, and a GAT or a
relation-aware MPNN is a better next try.

GraphSAGE also does not model edge features or edge directions. If the
edges carry types, weights, or timestamps, use an MPNN or a relational GNN;
if the task is link prediction, the classifier head here is trained for node
labels, not for pairs.

## References

1. Hamilton, W. L., Ying, R., and Leskovec, J. "Inductive Representation
   Learning on Large Graphs." *NeurIPS*, 2017. arXiv:1706.02216. The original
   GraphSAGE paper: neighbourhood sampling, the aggregators, and the
   inductive experiments.
2. Kipf, T. N. and Welling, M. "Semi-Supervised Classification with Graph
   Convolutional Networks." *ICLR*, 2017. arXiv:1609.02907. The GCN whose
   normalised propagation motivates the `gcn_agg` variant.
3. Hamilton, W. L. *Graph Representation Learning*. Morgan & Claypool, 2020.
   A compact book-length treatment that places GraphSAGE next to GCN, GAT,
   and the spectral methods.
4. Zhou, J. et al. "Graph Neural Networks: A Review of Methods and
   Applications." *AI Open*, 2020. arXiv:1812.08434. A broad survey with a
   useful taxonomy of aggregators and training regimes.
