# Graph attention network — learned edge weights and multi-head pooling

A graph convolutional network multiplies by a fixed, degree-normalised
adjacency matrix. A graph attention network learns the matrix instead: every
edge gets a scalar weight computed from the two endpoint features, and the
weights in each row are a softmax over the neighbourhood. The graph decides
which pairs may interact; the features decide how much.

This atom implements one GAT layer followed by a linear softmax head. The
layer is the part that matters; stacking it is a loop. Five variants cover
the published choices: `gat` is the single-head additive score from the
original paper, `gatv2` moves the nonlinearity inside the score so attention
can depend on the query, `multi_head` averages several independent heads at
the readout, `edge_features` adds a learned edge term, and `sparse` keeps
only the top-k scores per node. The first two differ in how the score is
computed, `multi_head` repeats it, `edge_features` adds edge evidence, and
`sparse` changes which scores survive.

The demo checks a hand-computed attention row, shows the GATv2 ranking flip
that GAT cannot express, matches every analytic gradient against finite
differences, trains all five variants on a 40-node four-class graph, and
verifies the exact equivalences that the variants imply: one head equals
`gat`, zero edge features equal `gat`, and `sparse` with a large enough `k`
equals `gat`.

## Intuition

Attention is a soft adjacency matrix. In a GCN the weight on edge \((v,u)\)
is \(1/\sqrt{d_vd_u}\), a function of degrees only. In a GAT the weight is
\(\alpha_{vu}\), a function of the two feature vectors. A node can therefore
listen to one neighbour for one task and ignore it for another, and the same
weights are reused at every node, so the model stays inductive.

The layer computes three things per edge: a score, a normalised weight, and a
weighted sum. The score compares the centre and the neighbour through learned
projections. The softmax runs over the centre's neighbourhood, so
the weights compete. The weighted sum is the new feature. Every node also
attends to itself, which gives the layer a residual path and guarantees that
the softmax is never empty.

```text
x_v ──W──► p_v ─┐
                ├─► score ─► softmax ─► α ─► Σ α p_u ─► ELU ─► h_v
x_u ──W──► p_u ─┘
```

The score is the main place where the variants differ. GAT uses
\(\mathrm{LeakyReLU}(a_l\cdot p_v+a_r\cdot p_u)\). That is a sum of one term
that depends only on the centre and one that depends only on the neighbour.
If both terms are on the positive side of the kink, the ranking of two
neighbours is independent of the centre: the centre contributes the same
constant to both scores. GATv2 applies a linear map to the pair, then a
nonlinearity, then a dot product with \(a\). The nonlinearity sees
the sum, so the ranking can change with the query. The demo constructs two
queries where GAT keeps the same winner and GATv2 switches.

Multi-head attention repeats the whole score-softmax-sum block with
independent parameters. The heads see the same graph and the same features
but learn different similarity functions. In a hidden layer the paper
concatenates the head outputs; in the final layer it averages them, which
keeps the classifier width at \(h\) instead of \(Kh\). This atom has one
layer, so `multi_head` uses the final-layer rule and averages. The other
variants are single-head by construction.

Two extensions change the score rather than the head count.
`edge_features` adds \(a_e\cdot r_{vu}\), where \(r_{vu}\) is a feature
vector attached to the undirected edge; the self-loop uses a zero vector.
`sparse` keeps the top-k scores in each row and sets the rest to \(-\infty\)
before the softmax. With \(k\) at least the maximum degree, the mask does
nothing and `sparse` is exactly `gat`.

## Variants

| Variant | Score | Heads | Pick when |
|:--|:--|:--:|:--|
| `gat` | additive | 1 | Default; strong baseline. |
| `gatv2` | pair nonlinearity | 1 | Ranking depends on query. |
| `multi_head` | `gat` per head | \(K\) | One pattern is not enough. |
| `edge_features` | `gat` + edge term | 1 | Edges carry types or weights. |
| `sparse` | `gat`, top-k kept | 1 | Hubs dominate. |

`heads` defaults to four for `multi_head` and one for every other variant.
Passing `heads > 1` to a single-head variant raises; the variant name is the
contract, and silently ignoring the argument would hide a mistake. The
`multi_head` readout is the mean of the head outputs, not a concatenation.
That is the paper's final-layer rule; concatenation belongs to hidden layers,
where another projection follows.

`edge_features` expects an array of shape `(len(edges), f_e)`. Row \(i\)
belongs to `edges[i]`, and the same vector is used in both directions. A
self-loop has no row, so its edge vector is zero and the edge term contributes
nothing; the additive term still lets the node attend to itself. Passing edge
features to any other variant raises, and so does omitting them for
`edge_features`.

`sparse` defaults to `top_k=2`. The mask is applied per node and per head
after the score and before the softmax. A node with degree at most \(k\)
keeps every neighbour, so the variant degrades gracefully to `gat`. The
top-k operation is piecewise constant: the selected set can jump when two
scores cross, and the gradient treats the set as fixed. That is the price of
hard sparsity; the failure-modes section returns to it.

## Derivation

Let \(N(v)=\{v\}\cup\{u:(v,u)\in E\}\) be the closed neighbourhood. The
graph is undirected, so every edge appears in both rows. There are \(K\)
heads of width \(h\), \(d\) input features, and \(C\) classes. For head
\(k\),

$$N(v)=\{v\}\cup\{u:(v,u)\in E\} \qquad (1)$$

$$p_v^k=W_k x_v+b_k,\qquad W_k\in R^{h\times d} \qquad (2)$$

$$e_{vu}^k=\mathrm{LeakyReLU}\left(
a_l^k\cdot p_v^k+a_r^k\cdot p_u^k\right) \qquad (3)$$

$$\alpha_{vu}^k=\frac{\exp(e_{vu}^k)}
{\sum_{w\in N(v)}\exp(e_{vw}^k)} \qquad (4)$$

$$o_v^k=\sum_{u\in N(v)}\alpha_{vu}^k p_u^k \qquad (5)$$

$$h_v=\mathrm{ELU}\left(\frac{1}{K}\sum_{k=1}^{K}o_v^k\right) \qquad (6)$$

$$z_v=W_o h_v+b_o,\qquad p_v=\mathrm{softmax}(z_v) \qquad (7)$$

$$L=-\frac{1}{|B|}\sum_{v\in B}\log p_{v,y_v} \qquad (8)$$

Equation (6) is the `multi_head` readout. For a single-head variant \(K=1\)
and the mean is the identity, so the same line covers `gat`, `gatv2`,
`edge_features`, and `sparse`. The classifier sees width \(h\) in every
case; only the number of attention patterns changes.

GATv2 replaces (2)--(3) with a score that applies the nonlinearity before
the dot product:

$$e_{vu}^k=a^k\cdot\mathrm{LeakyReLU}
\left(W_l^k x_v+W_r^k x_u+b^k\right) \qquad (9)$$

The two projections are separate, so the centre and the neighbour can be
mapped differently, but the LeakyReLU is applied to their sum. That is what
makes the score depend on the pair rather than on each endpoint alone.
`edge_features` keeps the additive score and adds one term:

$$e_{vu}=\mathrm{LeakyReLU}\left(a_l\cdot p_v+a_r\cdot p_u
+a_e\cdot r_{vu}\right) \qquad (10)$$

where \(r_{vu}\) is the edge vector and \(r_{vv}=0\). The self-loop still
competes in the softmax; it simply has no edge evidence. For `sparse`, let
\(S_v\) be the \(k\) largest scores in row \(v\). Then

$$S_v=\mathrm{top}_k\left(\{e_{vu}:u\in N(v)\}\right),\qquad
\alpha_{vu}=0\ \text{if}\ u\notin S_v \qquad (11)$$

and the softmax in (4) runs over \(S_v\). If \(k\ge|N(v)|\), the mask is the
identity and the variant is `gat`.

### Backward pass

Let \(\delta_v=\partial L/\partial z_v\). For a labelled node,

$$\delta_v=\frac{1}{|B|}\left(p_v-e_{y_v}\right) \qquad (12)$$

and for an unlabelled node \(\delta_v=0\). The classifier and the layer then
follow the usual chain rule:

$$\frac{\partial L}{\partial W_o}=\sum_v\delta_v h_v^\top,\qquad
\frac{\partial L}{\partial b_o}=\sum_v\delta_v \qquad (13)$$

$$\frac{\partial L}{\partial h_v}=W_o^\top\delta_v \qquad (14)$$

For `multi_head`, the ELU sees the mean of the head outputs. Write
\(\bar o_v=\frac{1}{K}\sum_k o_v^k\). Then

$$\frac{\partial L}{\partial o_v^k}=
\begin{cases}
\frac{1}{K}\frac{\partial L}{\partial h_v}\odot
\mathrm{ELU}'(\bar o_v), & \text{multi-head},\\
\frac{\partial L}{\partial h_v}\odot\mathrm{ELU}'(o_v^1), & \text{single head}.
\end{cases} \qquad (15)$$

The attention and value paths start from \(do_v^k=\partial L/\partial
o_v^k\):

$$\frac{\partial L}{\partial\alpha_{vu}^k}
=do_v^k\cdot p_u^k \qquad (16)$$

$$\frac{\partial L}{\partial e_{vu}^k}
=\alpha_{vu}^k\left(
\frac{\partial L}{\partial\alpha_{vu}^k}
-\sum_{w\in N(v)}\alpha_{vw}^k
\frac{\partial L}{\partial\alpha_{vw}^k}\right) \qquad (17)$$

Equation (17) is the softmax Jacobian applied row by row. The subtraction
is what makes the gradients of a row sum to zero: increasing one weight
must decrease the others. A naive implementation that skips the subtraction
still trains, but the attention drifts and the gradients no longer match
finite differences.

Write \(dq_{vu}^k\) for the score gradient after the LeakyReLU. For the
additive score (3),

$$\begin{aligned}
\frac{\partial L}{\partial a_l^k}
&=\sum_v\sum_{u\in N(v)}dq_{vu}^k\,p_v^k,\\
\frac{\partial L}{\partial a_r^k}
&=\sum_v\sum_{u\in N(v)}dq_{vu}^k\,p_u^k,\\
\frac{\partial L}{\partial p_v^k}
&=\sum_{u\in N(v)}dq_{vu}^k\,a_l^k,\\
\frac{\partial L}{\partial p_u^k}
&=dq_{vu}^k\,a_r^k
\end{aligned} \qquad (18)$$

For GATv2, let \(q_{vu}^k=p_{l,v}^k+p_{r,u}^k\),
\(r_{vu}^k=\mathrm{LeakyReLU}(q_{vu}^k)\), and
\(de_{vu}^k=\partial L/\partial e_{vu}^k\). Then

$$\begin{aligned}
\frac{\partial L}{\partial a^k}
&=\sum_v\sum_{u\in N(v)}de_{vu}^k\,r_{vu}^k,\\
dq_{vu}^k&=de_{vu}^k\,a^k\odot
\mathrm{LeakyReLU}'\left(q_{vu}^k\right),\\
\frac{\partial L}{\partial p_{l,v}^k}
&=\sum_{u\in N(v)}dq_{vu}^k,\qquad
\frac{\partial L}{\partial p_{r,u}^k}=dq_{vu}^k
\end{aligned} \qquad (19)$$

The value path is easy to forget because it does not involve the score:

$$\frac{\partial L}{\partial p_u^k}
\leftarrow \frac{\partial L}{\partial p_u^k}
+\alpha_{vu}^k\,do_v^k \qquad (20)$$

Finally, the projection is shared by every node, so its gradient sums over
both roles, centre and neighbour:

$$\frac{\partial L}{\partial W_k}
=\sum_{n=1}^{N}\frac{\partial L}{\partial p_n^k}
\left(x_n\right)^\top,\qquad
\frac{\partial L}{\partial b_k}
=\sum_{n=1}^{N}\frac{\partial L}{\partial p_n^k} \qquad (21)$$

For GATv2, (21) applies separately to \(W_l\) and \(W_r\); the bias belongs
to the left projection only, so its gradient is the sum of
\(\partial L/\partial p_{l,v}^k\). The edge term in (10) adds
\(\partial L/\partial a_e=\sum dq_{vu}r_{vu}\) and no parameter gradient
for \(r\), because edge features are inputs.

## Code walkthrough

The file is one layer. `__init__` validates the graph and builds the closed
neighbourhoods, `_forward` computes the scores and the weighted sums,
`_backward` mirrors that computation, and `fit` is a full-batch Adam loop.
The walkthrough follows that order and points at the line that would be
wrong in a naive implementation.

### Edges and self-loops

`_check_edges` rejects self-loops because the layer adds them itself. If the
input already contained one, the self term would appear twice in the softmax
and the layer would count it twice.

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
        raise ValueError("self-loops are added by the layer, not the input")
    if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
        raise ValueError("duplicate edges; merge them first")
    return e
```

The duplicate check uses a set of sorted pairs. Without it, two copies of
the same edge would double that neighbour's score, and the attention row
would no longer correspond to the graph.

### One head or many

```python
        if heads is None:
            heads = 4 if variant == "multi_head" else 1
        if (not isinstance(heads, (int, np.integer))
                or isinstance(heads, bool) or heads < 1):
            raise ValueError("heads must be an integer >= 1")
        if variant != "multi_head" and heads != 1:
            raise ValueError("heads > 1 belongs to the multi_head variant")
```

The `heads=None` default is resolved before validation. `multi_head` gets
four heads; everything else gets one. The next check makes the variant name
authoritative: `GAT(..., variant="gat", heads=4)` raises instead of silently
dropping three heads.

### Closed neighbourhoods

```python
        self.nbrs = [[v] for v in range(self.n)]
        for i, j in self.edges:
            self.nbrs[int(i)].append(int(j))
            self.nbrs[int(j)].append(int(i))
        for nb in self.nbrs:
            nb.sort()
        self.edge_row = {
            (min(int(i), int(j)), max(int(i), int(j))): k
            for k, (i, j) in enumerate(self.edges)
        }
```

`[[v] for v in range(n)]` puts the self-loop first. The edge loop appends
both directions, and `nb.sort()` makes the order deterministic, which the
demo and the finite-difference check rely on. `edge_row` maps an unordered
pair to its row in `edge_features`; the self-loop has no row and is handled
by `_edge_vector`.

### Parameters

```python
    def _init_params(self, rng) -> dict:
        K, h, d = self.heads, self.hidden, self.f
        p = {}
        if self.variant == "gatv2":
            p["W_l"] = rng.normal(0.0, np.sqrt(2.0 / d), (K, h, d))
            p["W_r"] = rng.normal(0.0, np.sqrt(2.0 / d), (K, h, d))
            p["b"] = np.zeros((K, h))
            p["a"] = rng.normal(0.0, 0.1, (K, h))
        else:
            p["W"] = rng.normal(0.0, np.sqrt(2.0 / d), (K, h, d))
            p["b"] = np.zeros((K, h))
            width = 2 * h + self.edge_dim
            p["a"] = rng.normal(0.0, 0.1, (K, width))
        p["W_out"] = rng.normal(0.0, np.sqrt(2.0 / self.out_dim),
                                (self.n_classes, self.out_dim))
        p["b_out"] = np.zeros(self.n_classes)
        return p
```

The projection is He-initialised with variance \(2/d\), the bias starts at
zero, and the attention vector starts small (\(0.1\)). A small \(a\) keeps
the initial scores near zero, so the first softmax is close to uniform; a
large \(a\) would make the layer commit to arbitrary neighbours before it has
seen a gradient. `out_dim` is \(h\) for `multi_head` and \(Kh\) for the
others, with \(K=1\) in the single-head variants, which is why the classifier
shape changes with the variant.

### Projections

```python
        h = self.hidden
        if self.variant == "gatv2":
            P_l = np.einsum("khd,nd->knh", p["W_l"], self.X)
            P_l = P_l + p["b"][:, None, :]
            P_r = np.einsum("khd,nd->knh", p["W_r"], self.X)
            proj = (P_l, P_r)
        else:
            P = np.einsum("khd,nd->knh", p["W"], self.X)
            P = P + p["b"][:, None, :]
            proj = P
```

`einsum("khd,nd->knh", ...)` computes every head for every node in one call.
The result is indexed `[head, node, feature]`. GATv2 has two projections,
one for the centre and one for the neighbour; the other variants share one
projection between both roles.

### The additive score

```python
                a_l = p["a"][:, :h]
                a_r = p["a"][:, h:2 * h]
                q = np.einsum("kh,kh->k", P[:, v, :], a_l)[:, None]
                q = q + np.einsum("knh,kh->kn", P[:, nb, :], a_r)
                if self.variant == "edge_features":
                    e = np.stack([self._edge_vector(int(v), int(u))
                                  for u in nb])
                    q = q + np.einsum("kf,nf->kn", p["a"][:, 2 * h:], e)
                else:
                    e = np.zeros((deg, 0))
                s = _leaky(q, self.leaky_slope)
```

`P[:, v, :]` is the centre's projection, shape `(K, h)`. The first
`einsum` contracts it with `a_l` and produces `(K,)`; `[:, None]` turns that
into `(K, 1)` so it broadcasts across the degree. The second `einsum`
contracts every neighbour's projection with `a_r` and produces `(K, deg)`.
The sum is the score before the LeakyReLU. For `edge_features`, the third
term stacks one edge vector per neighbour and contracts it with the tail of
`a`.

The self-loop is in `nb`, so it gets a score and competes in the softmax.
Its edge vector is zero, so the edge term contributes nothing; the additive
term still lets the node attend to itself.

### The GATv2 score

```python
            if self.variant == "gatv2":
                q = P_l[:, v, :][:, None, :] + P_r[:, nb, :]
                r = _leaky(q, self.leaky_slope)
                s = np.einsum("kdh,kh->kd", r, p["a"])
                e = np.zeros((deg, 0))
```

The difference from the additive score is the order: `P_l[v] + P_r[u]` is
computed first, then the LeakyReLU, then the dot product with `a`. The
nonlinearity sees the pair, so the ranking of two neighbours can change when
the centre changes. The additive score applies the nonlinearity to a sum of
two independent terms; if both are positive, the centre adds the same
constant to every neighbour and the ranking is fixed.

### Top-k sparsification

```python
            if self.variant == "sparse" and self.top_k < deg:
                keep = np.argpartition(s, -self.top_k, axis=1)[:, -self.top_k:]
                masked = np.full_like(s, -np.inf)
                np.put_along_axis(
                    masked, keep, np.take_along_axis(s, keep, axis=1),
                    axis=1)
                s = masked
```

`argpartition` finds the \(k\) largest scores per head without sorting the
whole row. `put_along_axis` copies only those scores into a matrix of
\(-\infty\); `exp(-\infty)` is zero, so the softmax ignores the rest. The
`top_k < deg` guard avoids the work when every neighbour fits.

The mask is applied before the softmax, not after. Masking after would leave
the kept weights summing to less than one; masking before renormalises them.

### Softmax and readout

```python
            s = s - s.max(axis=1, keepdims=True)
            alpha = np.exp(s)
            alpha /= alpha.sum(axis=1, keepdims=True)
            if self.variant == "gatv2":
                o = np.einsum("kd,kdh->kh", alpha, P_r[:, nb, :])
            else:
                o = np.einsum("kd,kdh->kh", alpha, P[:, nb, :])
            h_pre[i] = (o.mean(axis=0) if self.variant == "multi_head"
                        else o.ravel())
            caches.append((int(v), nb, q, alpha, e))
```

The row maximum is subtracted before `exp`; without it, a large score
overflows and the row becomes `nan`. `alpha @ P[nb]` is the weighted sum.
`multi_head` averages the head outputs, so `h_pre[i]` has width \(h\); the
single-head variants ravel the `(1, h)` output to the same width. The cache
stores `q`, `alpha`, `nb`, and `e` because the backward pass needs all four.

### Classifier backward

```python
        K, h = self.heads, self.hidden
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        H = _elu(h_pre)
        grads["W_out"] = dlogits.T @ H
        grads["b_out"] = dlogits.sum(axis=0)
        dh = dlogits @ p["W_out"] * _elu_grad(h_pre)
```

`H` is the post-ELU output, which the classifier weight gradient needs. `dh`
multiplies by `_elu_grad(h_pre)`, the derivative at the pre-activation, not
at the output. Using the post-ELU `H` where the derivative belongs is a
common bug; the derivative is \(1\) for positive inputs and \(\exp(x)\)
for negative ones, not the output itself.

### Softmax and value backward

```python
            do = (np.tile(dh[i] / K, (K, 1))
                  if self.variant == "multi_head"
                  else dh[i].reshape(K, h))
            for k in range(K):
                P_nb = (P_r[k, nb, :] if self.variant == "gatv2"
                        else P[k, nb, :])
                dalpha = P_nb @ do[k]
                ds = alpha[k] * (dalpha - alpha[k] @ dalpha)
```

`do` is the gradient with respect to each head's output. For `multi_head`,
the same vector is divided by \(K\) and tiled; for a single head it is
reshaped. `dalpha` is the gradient before the softmax, and `ds` applies the
softmax Jacobian. The line `dP[...] += alpha * do` in the next block is the
value path from equation (20); it is independent of the score and easy to
omit. The finite-difference check catches the omission immediately.

### Score backward, additive

```python
                else:
                    dP[k, nb, :] += alpha[k][:, None] * do[k]
                    dq = ds * _leaky_grad(q[k], self.leaky_slope)
                    grads["a"][k, :h] += dq.sum() * P[k, v, :]
                    grads["a"][k, h:2 * h] += dq @ P[k, nb, :]
                    if self.variant == "edge_features":
                        grads["a"][k, 2 * h:] += dq @ e
                    dP[k, v, :] += dq.sum() * p["a"][k, :h]
                    dP[k, nb, :] += dq[:, None] * p["a"][k, h:2 * h]
```

`dq` is the score gradient after the LeakyReLU. The gradient for `a_l` is
`dq.sum() * P[k, v, :]`, not `dq @ P[k, v, :]`: `P[k, v, :]` is constant
across the neighbours, so the sum of `dq` multiplies the whole vector. The
gradient for `a_r` is `dq @ P[k, nb, :]`, a genuine contraction over the
neighbour axis. The two `dP` lines mirror the two roles of the projection:
the centre contributes through `a_l`, each neighbour through `a_r`.

### Score backward, GATv2

```python
                if self.variant == "gatv2":
                    dP_r[k, nb, :] += alpha[k][:, None] * do[k]
                    da = ds @ _leaky(q[k], self.leaky_slope)
                    dr = ds[:, None] * p["a"][k]
                    dq = dr * _leaky_grad(q[k], self.leaky_slope)
                    grads["a"][k] += da
                    dP_l[k, v, :] += dq.sum(axis=0)
                    dP_r[k, nb, :] += dq
```

`r` is the post-LeakyReLU pair representation. `da` contracts `ds` with
`r`; `dr` broadcasts `a` across the neighbours; `dq` applies the LeakyReLU
derivative. The centre's projection gets the sum of `dq` over neighbours,
and each neighbour's projection gets its own row.

### Projection gradients

```python
        if self.variant == "gatv2":
            grads["W_l"] = np.einsum("knh,nd->khd", dP_l, self.X)
            grads["W_r"] = np.einsum("knh,nd->khd", dP_r, self.X)
            grads["b"] = dP_l.sum(axis=1)
        else:
            grads["W"] = np.einsum("knh,nd->khd", dP, self.X)
            grads["b"] = dP.sum(axis=1)
        return grads
```

`einsum("knh,nd->khd", dP, X)` sums over nodes and contracts the feature
axis. The bias gradient is the sum over nodes. For GATv2, `b` is added only
to `P_l`, so `grads["b"]` comes from `dP_l`; `P_r` has no bias.

### Training

```python
        for _ in range(self.epochs):
            loss, grads = self.loss_and_grads(nodes)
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
```

The loop is full-batch: every labelled node is in every update, so `steps`
equals `epochs`. Weight decay is added to the gradient of every matrix whose
name starts with `W`; the attention vectors `a` and the biases are not
decayed. Adam's bias correction uses `self.steps`, which starts at zero and
is incremented before the update, so the first step divides by \(1-0.9^1\),
not by zero.

### Inspecting attention

```python
        _, cache = self._forward(nodes)
        caches = cache[1]
        A = np.zeros((self.heads, len(nodes), self.n))
        for i, (_v, nb, _q, alpha, _e) in enumerate(caches):
            A[:, i, nb] = alpha
        return A
```

`attention_weights` runs the forward pass and scatters each row's `alpha`
into a dense `(heads, len(nodes), n)` array. Non-neighbours stay zero. Every
row sums to one because the softmax runs over the closed neighbourhood. This
is the array to plot or to check for collapse; a row with \(1/\deg(v)\)
everywhere means the layer is ignoring the features.

### What the demo checks

```python
    gat = GAT(n, edges, x, None, n_classes=2, variant="gat", hidden=2,
              seed=0)
    _identity_params(gat)
    got = gat.attention_weights([1])[0, 0]
    q = np.array([0.0, 1.0, -1.0])
    expected = _softmax(np.where(q >= 0.0, q, 0.2 * q))
    assert np.allclose(got, expected)
```

The closed-form block sets \(W=I\), \(b=0\), \(a_l=(1,0)\), \(a_r=(0,1)\),
and compares the attention row for node 1 with a hand-computed softmax. The
expected scores are \(0\), \(1\), and \(-1\); the LeakyReLU turns the last
one into \(-0.2\). The `edge_features` block repeats the check with edge
values \(2\) and \(-1\) and \(a_e=0.5\).

```python
    for query, static_winner, dynamic_winner in [
            ((-10.0, 0.0), 1, 2), ((0.0, -10.0), 1, 1)]:
        static.X[0] = query
        dynamic.X[0] = query
        a_static = static.attention_weights([0])[0, 0]
        a_dynamic = dynamic.attention_weights([0])[0, 0]
        assert int(np.argmax(a_static[1:])) + 1 == static_winner
        assert int(np.argmax(a_dynamic[1:])) + 1 == dynamic_winner
```

The dynamic block uses a star with two leaves. For the first query, GAT
keeps leaf 1 on top; GATv2 switches to leaf 2. For the second query, both
pick leaf 1. The assertions are on the argmax of the attention row, not on
the raw scores, because the softmax preserves order.

```python
    one = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
              variant="multi_head", heads=1, hidden=8, seed=1)
    assert all(np.array_equal(base.params[k], one.params[k])
               for k in base.params)
    assert np.allclose(base.predict(), one.predict())
```

The invariant block checks the exact equivalences. `multi_head` with one
head has the same parameter shapes and the same initialisation order as
`gat`, so the parameters are equal, not merely close. Zero edge features
make the edge term vanish, and a large `top_k` makes the mask the identity.
The permutation test rebuilds the graph under a random relabelling and
checks that logits and attention permute with it.

## Complexity

Let \(n\) be nodes, \(m\) undirected edges, \(d\) input features, \(h\) the
head width, \(K\) the number of heads, \(C\) classes, \(f_e\) the edge
feature width, and \(E\) epochs. The closed neighbourhood has \(n+2m\)
entries: one self term per node and two directions per edge.

Per epoch, the projections cost \(O(Kndh)\), the scores and values cost
\(O(K(n+m)h)\), the softmax costs \(O(K(n+m))\), and the classifier costs
\(O(nCh)\). The `multi_head` readout averages to width \(h\), so the
classifier does not pay a factor of \(K\). `edge_features` adds
\(O(Kmf_e)\). The total is

$$O\left(Kndh+K(n+m)h+nCh+Kmf_e\right) \qquad (22)$$

per epoch, times \(E\) for training. For `sparse`, add \(O(Km)\) on
average for the top-k mask. The backward pass has the same asymptotic cost
with a larger constant; it stores the projections and the attention rows, so
memory is \(O(K(nh+m))\) plus the Adam state.

| Variant | Time per epoch | Extra memory |
|:--|:--|:--|
| `gat` | \(O(ndh+mh+nCh)\) | \(O(nh+m)\) |
| `gatv2` | \(O(ndh+mh+nCh)\) | \(O(nh+m)\) |
| `multi_head` | \(O(Kndh+Kmh+nCh)\) | \(O(K(nh+m))\) |
| `edge_features` | \(O(ndh+mh+nCh+mf_e)\) | \(O(nh+m)\) |
| `sparse` | \(O(ndh+mh+nCh+m)\) | \(O(nh+m)\) |

`sparse` uses `argpartition`, which is \(O(\deg)\) on average and
\(O(\deg^2)\) per node in the worst case; a heap-based top-k is
\(O(\deg\log k)\). The table uses the average. The dense attention matrix returned by
`attention_weights` is \(O(Kn^2)\), but the training loop never materialises
it.

The dominant term depends on the graph. On a sparse graph with
\(m=O(n)\), the projections \(Kndh\) dominate when \(d\) or \(h\) is large.
On a dense graph with \(m=O(n^2)\), the score and value terms dominate and
the layer is quadratic. A single high-degree hub with degree \(D\) adds
\(O(KDh)\) to every epoch, which is why full-batch GAT is rarely used on
power-law graphs without neighbour sampling.

## Failure modes

**Attention collapse.** If the features are constant, uninformative, or
washed out by standardisation, every score is nearly equal and each row
becomes \(1/\deg(v)\). The layer is then a degree-normalised average, and
extra heads do not help because they all see the same features. The
diagnostic is the row entropy of `attention_weights`: it sits near
\(\log\deg(v)\), and the maximum weight is near \(1/\deg(v)\). Fix the
features or the initialisation before adding capacity.

**Top-k churn.** `sparse` selects a set, not a weight. When two scores
cross, the selected set jumps and the loss can jump with it; the gradient
treats the mask as fixed, so it is biased around the boundary. The
diagnostic is a row that always has exactly \(k\) nonzeros but whose
nonzeros change identity between epochs, often with a spike in the loss.
Use a larger \(k\), a soft top-k, or no sparsity if the graph is small.

**Hub blow-up.** Full-batch attention costs \(O(\deg(v)h)\) per node per
head. A power-law graph with a few \(10^4\)-degree hubs spends most of its
time on those rows and stores \(O(mh)\) attention caches. The diagnostic is a
heavy-tailed per-node time profile and a dense \(O(Kn^2)\) matrix if
`attention_weights` is called. Sample neighbours (the GraphSAGE answer) or
switch to a sparse implementation.

**Over-smoothing with depth.** One layer sees one hop. Stacking many GAT
layers makes connected nodes' representations converge, because each layer
is a convex combination of neighbours followed by a shared linear map.
Attention does not prevent this; it only chooses the weights. The diagnostic
is a pairwise feature distance that shrinks with depth and an accuracy curve
that peaks at two or three layers. Residual connections, jumping knowledge,
and dropout are the usual fixes.

**Static attention in `gat`.** The additive score cannot change the ranking
of two neighbours when both pre-activations are positive: the centre adds
the same constant to both. The diagnostic is a query perturbation that
leaves the argmax unchanged while the neighbour features are unchanged.
`gatv2` is the fix, not a bug fix; the limitation is in the score, not in
the implementation.

**Edge-feature leakage.** If an edge feature encodes the label, for example
a flag that says two nodes share a community, the model learns the shortcut
and fails when the feature is missing or noisy at test time. The diagnostic
is a large drop when edge features are shuffled or ablated. Remove the
leaky feature, add noise, or make sure it is available at inference.

## Applications

**Citation networks.** Cora, Citeseer, and Pubmed are the standard node
classification benchmarks: papers are nodes, citations are edges, and the
bag-of-words vector is the feature. Attention lets a paper weigh the
citations that are relevant to its topic instead of averaging all of them.
The transductive setting is the easy case; the inductive case needs features
for the new papers.

**Social and user-item graphs.** A user's interests are predicted from the
users and items they interact with. GAT is a natural encoder for a
recommender system's bipartite graph, and `edge_features` can carry the
interaction type, timestamp, or rating. New users and items are handled
inductively if they arrive with features.

**Molecules and proteins.** Atoms are nodes, bonds are edges, and the label
is an atom type or a graph-level property. `edge_features` is the variant
that matters here: bond order, distance, and angle are informative, and the
plain `gat` score throws them away. A graph-level task adds a readout that
pools the node vectors before the classifier.

**Traffic and sensor networks.** Sensors are nodes and road segments or
proximity are edges. Attention can weigh upstream and downstream sensors
differently, and edge features can encode distance or travel time. The
graph is usually weighted and directed in reality; this atom treats it as
undirected, so a directed version needs separate in/out projections.

**Fraud and transaction graphs.** Accounts are nodes and transactions are
edges. Fraud rings are dense subgraphs, so a node's neighbours are
informative, and edge features (amount, time, merchant category) are often
the strongest signal. The class imbalance is severe, so per-class recall is
a better diagnostic than accuracy.

**Where it is a trap.** A dense graph makes the attention matrix quadratic;
a graph with no informative node features reduces to a structural baseline;
a very deep GAT over-smooths; and a static graph cannot model edges that
appear and disappear. For those cases, use a GCN or GraphSAGE with
sampling, structural features, residual connections, or a temporal graph
model instead.

## References

- Veličković, Cucurull, Casanova, Romero, Liò, and Bengio, *Graph Attention
  Networks*, ICLR 2018. The additive score, the multi-head layer, and the
  citation-network experiments.
- Brody, Alon, and Yahav, *How Attentive are Graph Attention Networks?*,
  ICLR 2022. The static-versus-dynamic argument and the GATv2 score.
- Gong and Cheng, *Exploiting Edge Features for Graph Neural Networks*,
  CVPR 2019. Edge-conditioned attention and the edge-feature term.
- Hamilton, Ying, and Leskovec, *Inductive Representation Learning on Large
  Graphs*, NeurIPS 2017. Neighbour sampling, the answer to hub blow-up.
- Zhou, Cui, Hu, Zhang, Yang, Liu, Wang, Li, and Sun, *Graph Neural
  Networks: A Review of Methods and Applications*, AI Open 2020. The survey
  that places GAT among the spectral and spatial families.


