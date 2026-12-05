# Message passing neural network — the general layer behind graph networks

Every graph neural network in this chapter is the same loop wearing different
clothes. A node sends a vector to each neighbour, the neighbours' vectors are
pooled into one vector, and the node replaces its state with a function of the
old state and the pooled vector. The loop is called message passing, and the
MPNN of Gilmer et al. is its general form: a learned message function, a
permutation-invariant aggregator, and a learned update function.

This atom implements one such layer followed by a linear softmax head. Four
variants fill in the three functions differently. `mpnn` uses a two-layer MLP
on `[h_v, h_u, e]`, sums the messages, and updates with a GRU. `edge_conv`
lets the edge feature generate the matrix that multiplies the neighbour.
`interaction_network` updates an explicit edge state first and pools those
states into the node. `message_passing` is the minimal linear layer, with
sum, mean, or max aggregation. The first three differ in what a message is;
the last differs in how messages are pooled.

The demo checks each piece against a hand-computed value: the three
aggregators on a three-node path and on a star where max mixes coordinates,
the GRU update gate in both saturated states, the shared filter of `edge_conv`
when there are no edge features, and an interaction-network edge state that
changes with its edge feature. It then
matches every analytic gradient against finite differences, trains all four
variants on a 40-node four-class graph, and checks permutation equivariance
and the sum/mean equivalence on a regular graph.

## Intuition

A message-passing layer has three jobs. The message function decides what one
node says to one neighbour. The aggregator pools the neighbour messages into
one vector. The update function combines that vector with the node's own
state. The only hard constraint is that the aggregator must be
permutation-invariant: the neighbour set has no order, so the pooled vector
must not depend on the order in which the edges happen to be stored.

```text
              h_u^0, e_vu
                   |
                   v
            +-------------+
   h_v^0 -->| message M   |--> m_vu
            +-------------+
                   |
                   v
        a_v = AGG_{u in N(v)} m_vu
                   |
                   v
            +-------------+
   h_v^0 -->| update U    |--> h_v'
            +-------------+
```

Sum, mean, and max are the three standard aggregators, and they encode
different things. Sum keeps multiplicity: two neighbours with the same vector
count twice, and the result grows with degree. Mean divides by the degree, so
it normalises the scale but forgets how many neighbours contributed. Max
keeps the strongest coordinate from any neighbour, which is useful when one
neighbour is decisive but loses the count and mixes coordinates from
different neighbours. A sum aggregator with an injective message function is
the most expressive of the three on multisets; mean and max are not
injective, and the GIN atom makes that argument precise.

The four variants are four answers to "what is a message?". `mpnn` makes the
message a learned MLP of the centre, the neighbour, and the edge feature, and
uses a GRU to decide how much of the old state to keep. `edge_conv` makes the
edge feature generate a matrix, so the message is a learned linear map of the
neighbour; the edge changes the transform rather than adding a term.
`interaction_network` gives every edge its own state, updates that state
first, and pools the edge states into the node. `message_passing` removes the
MLPs entirely and keeps a linear update, which makes it the baseline that
shows what the extra machinery buys.

Every variant includes the node itself in the closed neighbourhood. That self
term is a residual path: the node can always copy its own state, and the
aggregation is never empty. `edge_conv` gives the self term a separate matrix
instead of running the edge filter on a zero vector, because a filter
evaluated at zero is a constant shared by every node, not a learned self
transform.

## Variants

| Variant | Message | Update | Pick when |
|:--|:--|:--|:--|
| `mpnn` | MLP of `[h_v,h_u,e]` | GRU | Edge features and a gated state. |
| `edge_conv` | `F(e) h_u` | linear + ReLU | Edges change the transform. |
| `interaction_network` | edge MLP, then pool | node MLP | Edge states matter. |
| `message_passing` | `h_u` | linear + ReLU | A fast baseline. |

`hidden` is the width of the layer output and of every message. `msg_hidden`
is the width of the internal MLPs: the message MLP in `mpnn`, the filter net
in `edge_conv`, and the edge and node MLPs in `interaction_network`. The
shared projection `W_x` maps the input features to width `hidden` before any
variant-specific work, so the classifier always sees the same width.

`edge_features` has shape `(len(edges), f_e)` and is optional for the first
three variants. Row \(i\) belongs to `edges[i]`, and the same vector is used in
both directions. A self-loop has no row, so its edge vector is zero.
`message_passing` rejects edge features: its message is the neighbour vector
itself, and accepting an argument it would ignore hides a mistake. Passing
`aggregate` to any other variant also raises; the variant name is the
contract.

`aggregate` selects sum, mean, or max for `message_passing` and defaults to
sum. The mean divides by the closed degree, so the self term counts once in
the denominator. The max is componentwise, so different coordinates can come
from different neighbours; the demo shows a star where the two coordinates
are won by two different leaves. The max is piecewise constant and its
gradient is routed to one neighbour per coordinate, which the failure-modes
section returns to.

`mpnn` uses the GRU of the original paper: the aggregated message is the
input, the projected node state is the hidden state, and the update gate
interpolates between them. `edge_conv` evaluates its filter net once per
undirected edge and reuses the matrix in both directions. `interaction_network`
evaluates its edge MLP once per directed edge, because the edge state depends
on which endpoint is the centre.

## Derivation

Let \(n\) be the number of nodes, \(m\) the number of undirected edges, \(d\)
the input width, \(h\) the layer width, \(m_h\) the width of the internal
MLPs, \(f_e\) the edge feature width, and \(C\) the number of classes. The
closed neighbourhood is

$$N(v)=\{v\}\cup\{u:(v,u)\in E\} \qquad (1)$$

and every variant starts from the same projected feature

$$h_v^0=W_x x_v+b_x,\qquad W_x\in R^{h\times d} \qquad (2)$$

The general layer is a message, an aggregation, and an update:

$$m_{vu}=M\left(h_v^0,h_u^0,e_{vu}\right) \qquad (3)$$

$$a_v=\mathrm{AGG}_{u\in N(v)}m_{vu} \qquad (4)$$

$$h_v'=U\left(h_v^0,a_v\right) \qquad (5)$$

### The MPNN update

`mpnn` uses a two-layer message MLP, a sum, and a GRU. The message sees the
centre, the neighbour, and the edge feature:

$$u_{vu}=\left[h_v^0;h_u^0;e_{vu}\right] \qquad (6)$$

$$m_{vu}=W_{m2}\mathrm{ReLU}\left(W_{m1}u_{vu}+b_{m1}\right)+b_{m2}
\qquad (7)$$

$$a_v=\sum_{u\in N(v)}m_{vu} \qquad (8)$$

The GRU takes \(a_v\) as its input and \(h_v^0\) as its state:

$$r_v=\sigma\left(W_{ir}a_v+b_{ir}+W_{hr}h_v^0+b_{hr}\right) \qquad (9)$$

$$z_v=\sigma\left(W_{iz}a_v+b_{iz}+W_{hz}h_v^0+b_{hz}\right) \qquad (10)$$

$$\tilde h_v=\tanh\left(W_{in}a_v+b_{in}
+r_v\odot\left(W_{hn}h_v^0+b_{hn}\right)\right) \qquad (11)$$

$$h_v'=(1-z_v)\odot\tilde h_v+z_v\odot h_v^0 \qquad (12)$$

The reset gate \(r_v\) decides how much of the old state enters the
candidate; the update gate \(z_v\) interpolates between the candidate and the
old state. A saturated \(z_v=1\) copies the old state and a saturated
\(z_v=0\) writes the candidate, which is exactly what the demo checks.

### Edge-conditioned convolution

`edge_conv` maps the edge feature to an \(h\times h\) matrix with a small
filter network, then applies that matrix to the neighbour:

$$F_{vu}=\mathrm{reshape}_{h\times h}\left(
W_{f2}\mathrm{ReLU}\left(W_{f1}e_{vu}+b_{f1}\right)+b_{f2}\right)
\qquad (13)$$

$$h_v'=\mathrm{ReLU}\left(W_{self}h_v^0+b_{self}
+\sum_{u\in N(v)\setminus\{v\}}F_{vu}h_u^0\right) \qquad (14)$$

The self term has its own matrix \(W_{self}\) and is excluded from the
filtered sum. When \(f_e=0\), the filter net sees a constant input and
produces the same \(F\) for every edge; the layer degenerates to a shared
linear neighbour transform plus a separate self transform.

### Interaction networks

`interaction_network` updates the edge state first and pools the updated
states into the node:

$$e_{vu}'=W_{e2}\mathrm{ReLU}\left(
W_{e1}\left[h_v^0;h_u^0;e_{vu}\right]+b_{e1}\right)+b_{e2} \qquad (15)$$

$$a_v=\sum_{u\in N(v)}e_{vu}' \qquad (16)$$

$$h_v'=W_{v2}\mathrm{ReLU}\left(
W_{v1}\left[h_v^0;a_v\right]+b_{v1}\right)+b_{v2} \qquad (17)$$

The self edge uses \(e_{vv}=0\), so the node's own state still enters the
edge MLP and the pooled vector. The difference from `mpnn` is what is pooled:
`mpnn` pools transformed neighbour states, while the interaction network
pools edge states that have their own dynamics.

### The plain message-passing baseline

`message_passing` removes the MLPs and keeps a linear update. The three
aggregators are

$$a_v=\begin{cases}
\sum_{u\in N(v)}h_u^0, & \text{sum},\\
\frac{1}{|N(v)|}\sum_{u\in N(v)}h_u^0, & \text{mean},\\
\max_{u\in N(v)}h_u^0, & \text{max},
\end{cases} \qquad (18)$$

and the update is

$$h_v'=\mathrm{ReLU}\left(W_s h_v^0+W_n a_v+b\right) \qquad (19)$$

The max in (18) is componentwise. On a regular graph of closed degree \(D\),
sum with \(W_n/D\) equals mean with \(W_n\); the demo checks that identity
exactly.

### Classifier and loss

The readout is a linear softmax over the layer output:

$$z_v=W_o h_v'+b_o,\qquad p_v=\mathrm{softmax}(z_v) \qquad (20)$$

$$L=-\frac{1}{|B|}\sum_{v\in B}\log p_{v,y_v} \qquad (21)$$

where \(B\) is the set of labelled nodes. Nothing in the layer depends on
\(C\); the classifier is the only place where the class count appears.

### Backward pass

Let \(\delta_v=\partial L/\partial z_v\). For a labelled node,

$$\delta_v=\frac{1}{|B|}\left(p_v-e_{y_v}\right) \qquad (22)$$

and for an unlabelled node \(\delta_v=0\). The classifier gradients and the
gradient that enters the layer are

$$\frac{\partial L}{\partial W_o}=\sum_v\delta_v\left(h_v'\right)^\top,
\qquad
\frac{\partial L}{\partial b_o}=\sum_v\delta_v \qquad (23)$$

$$\frac{\partial L}{\partial h_v'}=W_o^\top\delta_v \qquad (24)$$

For `message_passing`, write \(d_v\) for the pre-activation gradient:

$$d_v=\frac{\partial L}{\partial h_v'}\odot
1\left[W_s h_v^0+W_n a_v+b>0\right] \qquad (25)$$

$$\frac{\partial L}{\partial W_s}=\sum_v d_v\left(h_v^0\right)^\top,\quad
\frac{\partial L}{\partial W_n}=\sum_v d_v a_v^\top,\quad
\frac{\partial L}{\partial b}=\sum_v d_v \qquad (26)$$

The aggregation sends \(W_n^\top d_v\) back to the neighbours:

$$\frac{\partial L}{\partial h_u^0}+=
\begin{cases}
W_n^\top d_v, & \text{sum},\\
\frac{1}{|N(v)|}W_n^\top d_v, & \text{mean},\\
\text{one coordinate per }u, & \text{max}.
\end{cases} \qquad (27)$$

For max, let \(g=W_n^\top d_v\). Coordinate \(j\) sends \(g_j\) to the
neighbour that attains the maximum in coordinate \(j\). Ties route to the
first maximiser, which is the behaviour of `argmax` in the forward pass.

For `mpnn`, the GRU backward starts from \(d_v=\partial L/\partial h_v'\):

$$dz_v=d_v\odot\left(h_v^0-\tilde h_v\right),\qquad
d\tilde h_v=d_v\odot\left(1-z_v\right),\qquad
dh_v^{direct}=d_v\odot z_v \qquad (28)$$

$$d\tilde a_v=d\tilde h_v\odot\left(1-\tilde h_v^2\right) \qquad (29)$$

$$dW_{in}=\sum_v d\tilde a_v a_v^\top,\qquad
db_{in}=\sum_v d\tilde a_v,\qquad
d\left(W_{hn}h_v^0+b_{hn}\right)=d\tilde a_v\odot r_v \qquad (30)$$

$$dr_v=d\tilde a_v\odot\left(W_{hn}h_v^0+b_{hn}\right),\qquad
dr_v^{pre}=dr_v\odot r_v\odot\left(1-r_v\right) \qquad (31)$$

$$dz_v^{pre}=dz_v\odot z_v\odot\left(1-z_v\right) \qquad (32)$$

Then \(da_v\) collects \(W_{ir}^\top dr_v^{pre}+W_{iz}^\top dz_v^{pre}
+W_{in}^\top d\tilde a_v\), and \(dh_v^0\) collects the matching
\(W_{h\ast}^\top\) terms plus \(dh_v^{direct}\). The message MLP then runs
the same chain rule once per neighbour:

$$dm_{vu}=da_v,\qquad
dW_{m2}=\sum_v da_v\left(\sum_{u\in N(v)}r_{vu}\right)^\top,\qquad
db_{m2}=\sum_v|N(v)|\,da_v \qquad (33)$$

$$dr_{vu}=W_{m2}^\top da_v,\qquad
du_{vu}=\left(dr_{vu}\odot1\left[a_{vu}>0\right]\right)W_{m1} \qquad (34)$$

$$\frac{\partial L}{\partial h_v^0}+=\sum_{u\in N(v)}du_{vu}[:h],\qquad
\frac{\partial L}{\partial h_u^0}+=du_{vu}[h:2h] \qquad (35)$$

The centre appears in every message it sends, so its gradient gets the sum
over the neighbourhood; each neighbour gets its own row.

For `edge_conv`, let \(d_v\) be the pre-activation gradient of (14). The
filter matrix is used in both directions, so its gradient is the sum over
both uses:

$$dF_{vu}=d_v\left(h_u^0\right)^\top,\qquad
dW_{self}=\sum_v d_v\left(h_v^0\right)^\top,\qquad
db_{self}=\sum_v d_v \qquad (36)$$

The filter net is a two-layer MLP with a linear output, so

$$dW_{f2}=\sum_{(v,u)}\mathrm{vec}\left(dF_{vu}\right)r_{vu}^\top,\qquad
db_{f2}=\sum_{(v,u)}\mathrm{vec}\left(dF_{vu}\right) \qquad (37)$$

$$dr_{vu}=W_{f2}^\top\mathrm{vec}\left(dF_{vu}\right),\qquad
da_{vu}=dr_{vu}\odot1\left[a_{vu}>0\right] \qquad (38)$$

$$dW_{f1}=\sum_{(v,u)}da_{vu}e_{vu}^\top,\qquad
db_{f1}=\sum_{(v,u)}da_{vu} \qquad (39)$$

For `interaction_network`, write
\(a_v^{pre}=W_{v1}[h_v^0;a_v]+b_{v1}\). The node MLP runs first:

$$da_v^{pre}=\left(W_{v2}^\top d_v\right)\odot1\left[a_v^{pre}>0\right],
\qquad
dW_{v1}=\sum_v da_v^{pre}\left[h_v^0;a_v\right]^\top \qquad (40)$$

$$d\left[h_v^0;a_v\right]=W_{v1}^\top da_v^{pre},\qquad
de_{vu}'=da_v \qquad (41)$$

Write \(a_{vu}^{e,pre}=W_{e1}[h_v^0;h_u^0;e_{vu}]+b_{e1}\). Then the edge
MLP runs once per neighbour:

$$da_{vu}^{e,pre}=\left(W_{e2}^\top de_{vu}'\right)
\odot1\left[a_{vu}^{e,pre}>0\right],
\qquad
dW_{e1}=\sum_{(v,u)}da_{vu}^{e,pre}\left[h_v^0;h_u^0;e_{vu}\right]^\top
\qquad (42)$$

$$du_{vu}=W_{e1}^\top da_{vu}^{e,pre} \qquad (43)$$

Finally, the shared projection sums over every node:

$$\frac{\partial L}{\partial W_x}=\sum_v\frac{\partial L}{\partial h_v^0}
\left(x_v\right)^\top,\qquad
\frac{\partial L}{\partial b_x}=\sum_v\frac{\partial L}{\partial h_v^0}
\qquad (44)$$

## Code walkthrough

The file is one layer. `__init__` validates the graph and builds the closed
neighbourhoods, `_forward` branches on the variant, `_backward` mirrors that
branch, and `fit` is a full-batch Adam loop. The walkthrough follows the data
through one node and points at the lines where the variants diverge.

### Edges and self-loops

`_check_edges` rejects self-loops because the layer adds them itself. If the
input already contained one, the self term would appear twice and the
aggregation would count it twice.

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

The duplicate check uses a set of sorted pairs. Without it, two copies of the
same edge would double that neighbour's message, and the pooled vector would
no longer correspond to the graph.

### Parameters

The shared projection and the readout are allocated for every variant. The
message MLP and the six GRU matrices are allocated only for `mpnn`:

```python
        if self.variant == "mpnn":
            p["W_m1"] = rng.normal(0.0, np.sqrt(1.0 / (2 * h + fe)),
                                   (mh, 2 * h + fe))
            p["b_m1"] = np.zeros(mh)
            p["W_m2"] = rng.normal(0.0, np.sqrt(1.0 / mh), (h, mh))
            p["b_m2"] = np.zeros(h)
            for gate in ("r", "z", "n"):
                p[f"W_i{gate}"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
                p[f"b_i{gate}"] = np.zeros(h)
                p[f"W_h{gate}"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
                p[f"b_h{gate}"] = np.zeros(h)
```

`W_m1` maps the concatenated pair to `msg_hidden`, `W_m2` maps back to
`hidden`, and the GRU has one input matrix and one state matrix per gate.
The biases start at zero, so the first update is close to a coin flip between
the candidate and the old state.

The edge-conditioned filter produces `hidden * hidden` numbers per edge:

```python
        elif self.variant == "edge_conv":
            p["W_self"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
            p["b_self"] = np.zeros(h)
            p["W_f1"] = rng.normal(0.0, np.sqrt(1.0 / max(fe, 1)),
                                   (mh, fe))
            p["b_f1"] = np.zeros(mh)
            p["W_f2"] = rng.normal(0.0, np.sqrt(1.0 / mh), (h * h, mh))
            p["b_f2"] = np.zeros(h * h)
```

The filter net is intentionally small: `W_f1` maps the edge feature to
`msg_hidden`, and `W_f2` maps that to the flattened matrix. The self term
gets a full `hidden x hidden` matrix of its own, because it is not an edge.

### One filter per undirected edge

`_edge_filters` evaluates the filter net once per undirected edge and returns
the matrices, the pre-activations, and the ReLU outputs. The forward pass
uses the matrices; the backward pass uses the cached pre-activations.

```python
    def _edge_filters(self):
        """Evaluate the edge-conditioned filter net once per undirected edge."""
        p = self.params
        a = self.edge_feat @ p["W_f1"].T + p["b_f1"]
        r = _relu(a)
        flat = r @ p["W_f2"].T + p["b_f2"]
        return flat.reshape(len(self.edges), self.hidden, self.hidden), a, r
```

The reshape is `(m, h, h)`, so `filters[0][k]` is the matrix for edge `k`.
The same matrix is used when the edge is traversed in either direction, which
is why the filter is evaluated once rather than once per directed edge.

### The MPNN forward pass

The `mpnn` branch builds one row per neighbour, runs the message MLP, sums
the rows, and feeds the sum into the GRU:

```python
            if self.variant == "mpnn":
                e = np.stack([self._edge_vector(int(v), int(u)) for u in nb])
                u = np.concatenate(
                    [np.broadcast_to(hv, (deg, h)), h0[nb], e], axis=1)
                a1 = u @ p["W_m1"].T + p["b_m1"]
                r1 = _relu(a1)
                msg = r1 @ p["W_m2"].T + p["b_m2"]
                m = msg.sum(axis=0)
                gate_r = _sigmoid(
                    m @ p["W_ir"].T + p["b_ir"]
                    + hv @ p["W_hr"].T + p["b_hr"])
                gate_z = _sigmoid(
                    m @ p["W_iz"].T + p["b_iz"]
                    + hv @ p["W_hz"].T + p["b_hz"])
                hn = hv @ p["W_hn"].T + p["b_hn"]
                cand = np.tanh(
                    m @ p["W_in"].T + p["b_in"] + gate_r * hn)
                out[i] = (1.0 - gate_z) * cand + gate_z * hv
                caches.append((int(v), nb, u, a1, m, gate_r, gate_z,
                               cand, hn, hv))
```

`np.broadcast_to(hv, (deg, h))` repeats the centre's vector for every
neighbour without copying it; `concatenate` then makes the actual
`(deg, 2h + f_e)` matrix. `msg.sum(axis=0)` is the sum aggregator. The two
gates are computed before the candidate because the candidate uses the reset
gate. The cache stores `u`, `a1`, `m`, and the gate values; the backward pass
needs all of them.

### The edge-conditioned forward pass

The `edge_conv` branch starts from the self transform and adds one filtered
neighbour at a time:

```python
            elif self.variant == "edge_conv":
                acc = p["W_self"] @ hv + p["b_self"]
                for u in nb:
                    if u == v:
                        continue
                    fvu = filters[0][self.edge_row[(min(v, u), max(v, u))]]
                    acc = acc + fvu @ h0[u]
                out[i] = _relu(acc)
                caches.append((int(v), nb, acc, hv))
```

The loop skips `u == v` because the self term is already in `acc`. Looking up
`filters[0][k]` inside the loop is a dictionary lookup and a small matmul; the
filter itself was computed once outside the node loop. The ReLU is applied
after the whole sum, not per neighbour.

### The interaction-network forward pass

The interaction network builds an edge state for every neighbour, pools the
states, and runs the node MLP:

```python
            elif self.variant == "interaction_network":
                e = np.stack([self._edge_vector(int(v), int(u)) for u in nb])
                ue = np.concatenate(
                    [np.broadcast_to(hv, (deg, h)), h0[nb], e], axis=1)
                ae = ue @ p["W_e1"].T + p["b_e1"]
                re = _relu(ae)
                edge = re @ p["W_e2"].T + p["b_e2"]
                m = edge.sum(axis=0)
                uv = np.concatenate([hv, m])
                av = p["W_v1"] @ uv + p["b_v1"]
                out[i] = p["W_v2"] @ _relu(av) + p["b_v2"]
                caches.append((int(v), nb, ue, ae, uv, av, hv))
```

The edge MLP sees the same `[h_v, h_u, e]` layout as `mpnn`, but its output is
an edge state rather than a message. The node MLP sees `[h_v, m]`, where `m`
is the pooled edge state. The self edge is in `nb` with a zero edge vector,
so it contributes through the edge MLP rather than through a separate matrix.

### The plain message-passing forward pass

The `message_passing` branch has no MLP. It picks an aggregator, pools the
neighbour states, and applies a linear layer:

```python
            else:
                nbh = h0[nb]
                if self.aggregate == "sum":
                    m = nbh.sum(axis=0)
                    pick = None
                elif self.aggregate == "mean":
                    m = nbh.mean(axis=0)
                    pick = None
                else:
                    pick = nbh.argmax(axis=0)
                    m = nbh[pick, np.arange(h)]
                a = p["W_s"] @ hv + p["W_n"] @ m + p["b"]
                out[i] = _relu(a)
                caches.append((int(v), nb, a, m, pick, hv))
        logits = out @ p["W_out"].T + p["b_out"]
        return logits, (nodes, caches, h0, filters, out)
```

For max, `argmax(axis=0)` returns one neighbour index per coordinate and
`nbh[pick, np.arange(h)]` gathers the winning coordinate. The result is a
vector whose first coordinate may come from one neighbour and whose second
coordinate may come from another. `pick` is cached only for max; the other
aggregators store `None`.

### The GRU backward pass

The GRU backward is the longest chain in the file. It starts from the output
gradient and works backwards through the update, the candidate, and the two
gates:

```python
            if self.variant == "mpnn":
                (_v, nb, u, a1, m, gate_r, gate_z, cand,
                 hn, hv) = caches[i]
                dout = dh[i]
                dz = dout * (hv - cand)
                dn = dout * (1.0 - gate_z)
                dhv = dout * gate_z
                dn_pre = dn * (1.0 - cand * cand)
                grads["W_in"] += np.outer(dn_pre, m)
                grads["b_in"] += dn_pre
                dhn = dn_pre * gate_r
                grads["W_hn"] += np.outer(dhn, hv)
                grads["b_hn"] += dhn
                dr = dn_pre * hn
                dm = p["W_in"].T @ dn_pre
                dhv += p["W_hn"].T @ dhn
                dr_pre = dr * gate_r * (1.0 - gate_r)
                grads["W_ir"] += np.outer(dr_pre, m)
                grads["b_ir"] += dr_pre
                grads["W_hr"] += np.outer(dr_pre, hv)
                grads["b_hr"] += dr_pre
                dm += p["W_ir"].T @ dr_pre
                dhv += p["W_hr"].T @ dr_pre
                dz_pre = dz * gate_z * (1.0 - gate_z)
                grads["W_iz"] += np.outer(dz_pre, m)
                grads["b_iz"] += dz_pre
                grads["W_hz"] += np.outer(dz_pre, hv)
                grads["b_hz"] += dz_pre
                dm += p["W_iz"].T @ dz_pre
                dhv += p["W_hz"].T @ dz_pre
                r1 = _relu(a1)
                grads["W_m2"] += np.outer(dm, r1.sum(axis=0))
                grads["b_m2"] += nb.size * dm
                dr1 = np.broadcast_to(dm, (nb.size, h)) @ p["W_m2"]
                da1 = dr1 * _relu_grad(a1)
                grads["W_m1"] += da1.T @ u
                grads["b_m1"] += da1.sum(axis=0)
                du = da1 @ p["W_m1"]
                dhv += du[:, :h].sum(axis=0)
                dh0[nb] += du[:, h:2 * h]
                dh0[v] += dhv
```

`dz` multiplies the output gradient by `hv - cand`, the derivative of the
interpolation with respect to the update gate. `dn` multiplies by `1 - z`.
`dhv` starts with the direct path `dout * gate_z` and accumulates the gate
and message paths. `dn_pre` applies the tanh derivative. The two `dh0` lines
are the two roles of the projection: the centre contributes through the first
half of `du`, and each neighbour through the second half.

### The edge-conditioned backward pass

The edge-conditioned backward accumulates one filter gradient per undirected
edge. The forward pass used the same filter for both directions, so the
backward pass adds both contributions:

```python
            elif self.variant == "edge_conv":
                _v, nb, acc, hv = caches[i]
                da = dh[i] * _relu_grad(acc)
                grads["W_self"] += np.outer(da, hv)
                grads["b_self"] += da
                dh0[v] += p["W_self"].T @ da
                for u in nb:
                    if u == v:
                        continue
                    k = self.edge_row[(min(v, u), max(v, u))]
                    dfilter[k] += np.outer(da, h0[u])
                    dh0[u] += filters[0][k].T @ da
```

`dfilter[k] += np.outer(da, h0[u])` is the gradient of the matrix with
respect to the output: the outer product of the pre-activation gradient and
the neighbour vector. `dh0[u] += filters[0][k].T @ da` is the matching
gradient for the neighbour. The self term uses `W_self`, so it does not touch
`dfilter`.

The filter net itself is a small MLP. Its backward pass flattens the matrix
gradient, runs the linear output layer, applies the ReLU derivative, and
finishes at the edge features:

```python
        if self.variant == "edge_conv":
            af = filters[1]
            rf = filters[2]
            dflat = dfilter.reshape(len(self.edges), h * h)
            grads["W_f2"] = dflat.T @ rf
            grads["b_f2"] = dflat.sum(axis=0)
            dr2 = dflat @ p["W_f2"]
            da1f = dr2 * _relu_grad(af)
            grads["W_f1"] = da1f.T @ self.edge_feat
            grads["b_f1"] = da1f.sum(axis=0)
```

`dflat` has shape `(m, h * h)`, matching the filter net's output. `rf` is the
cached ReLU output of the first layer, which the `W_f2` gradient needs. The
edge features are inputs, so there is no gradient for `edge_feat`.

### The interaction-network backward pass

The interaction network runs the node MLP backward first, then distributes
the pooled gradient to the edge states, then runs the edge MLP backward:

```python
            elif self.variant == "interaction_network":
                (_v, nb, ue, ae, uv, av, hv) = caches[i]
                dout = dh[i]
                re = _relu(ae)
                grads["W_v2"] += np.outer(dout, _relu(av))
                grads["b_v2"] += dout
                dav = p["W_v2"].T @ dout * _relu_grad(av)
                grads["W_v1"] += np.outer(dav, uv)
                grads["b_v1"] += dav
                duv = p["W_v1"].T @ dav
                dhv = duv[:h]
                dm = duv[h:]
                grads["W_e2"] += np.outer(dm, re.sum(axis=0))
                grads["b_e2"] += nb.size * dm
                dre = np.broadcast_to(dm, (nb.size, h)) @ p["W_e2"]
                dae = dre * _relu_grad(ae)
                grads["W_e1"] += dae.T @ ue
                grads["b_e1"] += dae.sum(axis=0)
                due = dae @ p["W_e1"]
                dhv += due[:, :h].sum(axis=0)
                dh0[nb] += due[:, h:2 * h]
                dh0[v] += dhv
```

`dav` is the pre-activation gradient of the node MLP. `duv` splits into the
node's own state and the pooled edge state. Every edge state gets the same
`dm`, because the pool is a sum. `due` splits into the centre and the
neighbour, exactly as in `mpnn`.

### The plain message-passing backward pass

The linear layer is easy; the aggregation is the part with three cases:

```python
            else:
                _v, nb, a, m, pick, hv = caches[i]
                da = dh[i] * _relu_grad(a)
                grads["W_s"] += np.outer(da, hv)
                grads["W_n"] += np.outer(da, m)
                grads["b"] += da
                dh0[v] += p["W_s"].T @ da
                g = p["W_n"].T @ da
                if self.aggregate == "sum":
                    dh0[nb] += g
                elif self.aggregate == "mean":
                    dh0[nb] += g / nb.size
                else:
                    np.add.at(dh0, (nb[pick], np.arange(h)), g)
```

Sum sends the same `g` to every neighbour. Mean divides by the closed degree.
Max routes coordinate \(j\) of `g` to the neighbour that won coordinate \(j\)
in the forward pass. `np.add.at` is used for the max case because two
coordinates can select the same neighbour, and ordinary fancy indexing would
overwrite one of the contributions instead of adding them.

### Training

`fit` is full-batch Adam. Every labelled node is in every update, so `steps`
equals `epochs`. Weight decay is added to every matrix whose name starts with
`W`; the biases are not decayed.

```python
    def fit(self) -> MPNN:
        """Full-batch Adam on the labelled nodes."""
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
```

The bias correction uses `self.steps`, which is incremented before the update,
so the first step divides by \(1-0.9^1\), not by zero. The loss history is
kept for the demo and for plotting.

### What the demo checks

The closed-form block sets `W_x = I`, zeroes the linear layer, and compares
the three aggregators with hand-computed rows:

```python
    print("== closed-form message passing ==")
    n = 3
    edges = [(0, 1), (1, 2)]
    x = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    expected = {"sum": [3.0, 0.0], "mean": [1.0, 0.0], "max": [2.0, 1.0]}
    for agg in ("sum", "mean", "max"):
        model = MPNN(n, edges, x, None, n_classes=2,
                     variant="message_passing", aggregate=agg, hidden=2,
                     epochs=1, seed=0)
        _identity_x(model)
        model.params["W_s"][:] = 0.0
        model.params["W_n"][:] = np.eye(2)
        model.params["b"][:] = 0.0
        model.params["W_out"] = np.eye(2)
        model.params["b_out"][:] = 0.0
        got = model.logits([1])[0]
        assert np.allclose(got, expected[agg])
        print(f"  {agg:4s} node 1: {_fmt(got)}")
```

For the three-node path, node 1 has neighbours 0, 1, and 2 with features
`[1,0]`, `[0,1]`, and `[2,-1]`. Sum is `[3,0]`, mean is `[1,0]`, and max is
`[2,1]`. The three values are different, so the check distinguishes the
aggregators rather than just exercising them.

The GRU block saturates the update gate in both directions:

```python
    print("\n== GRU update gate ==")
    gru = MPNN(n, edges, x, None, n_classes=2, variant="mpnn", hidden=2,
               msg_hidden=2, epochs=1, seed=0)
    _identity_x(gru)
    for key in gru.params:
        if key.startswith("W_m") or key.startswith("b_m"):
            gru.params[key][:] = 0.0
        if key.startswith(("W_i", "b_i", "W_h", "b_h")):
            gru.params[key][:] = 0.0
    gru.params["W_out"] = np.eye(2)
    gru.params["b_out"][:] = 0.0
    gru.params["b_iz"][:] = 40.0
    got = gru.logits([1])[0]
    assert np.allclose(got, x[1])
    print(f"  z=1 keeps the state: {_fmt(got)}")
    gru.params["b_iz"][:] = -40.0
    gru.params["b_ir"][:] = -40.0
    got = gru.logits([1])[0]
    assert np.allclose(got, 0.0)
    print(f"  z=0, r=0 writes zero: {_fmt(got)}")
```

With `b_iz = 40`, \(z\) is numerically 1 and the layer copies the old state.
With `b_iz = -40` and `b_ir = -40`, \(z\) and \(r\) are numerically 0, the
candidate is `tanh(0) = 0`, and the layer writes zero. Both checks are exact
to floating-point tolerance, and they pin the direction of the gate: a sign
error would swap the two cases.

The max block uses a star whose two leaves win different coordinates:

```python
    print("\n== max aggregation ==")
    star = MPNN(3, [(0, 1), (0, 2)],
                np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]]), None,
                n_classes=2, variant="message_passing", aggregate="max",
                hidden=2, epochs=1, seed=0)
    _identity_x(star)
    star.params["W_s"][:] = 0.0
    star.params["W_n"][:] = np.eye(2)
    star.params["b"][:] = 0.0
    star.params["W_out"] = np.eye(2)
    star.params["b_out"][:] = 0.0
    got = star.logits([0])[0]
    assert np.allclose(got, [2.0, 3.0])
    print(f"  coordinatewise max: {_fmt(got)}")
```

Leaf 1 is `[2,0]` and leaf 2 is `[0,3]`, so the componentwise max at the
centre is `[2,3]`. No single neighbour has that vector, which is exactly the
point: max mixes coordinates, while sum and mean mix whole vectors.

The gradient block compares every analytic gradient with a central finite
difference:

```python
    print("\n== finite differences ==")
    n_g = 6
    edges_g = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]
    x_g = rng.normal(size=(n_g, 3))
    y_g = np.array([0, 1, 2, 0, 1, 2])
    ef_g = rng.normal(size=(len(edges_g), 2))
    for variant, agg in [("mpnn", "sum"), ("edge_conv", "sum"),
                         ("interaction_network", "sum"),
                         ("message_passing", "sum"),
                         ("message_passing", "max")]:
        kw = dict(n_classes=3, variant=variant, hidden=3, msg_hidden=4,
                  aggregate=agg, epochs=1, seed=1)
        if variant != "message_passing":
            kw["edge_features"] = ef_g
        model = MPNN(n_g, edges_g, x_g, y_g, **kw)
        _loss, grads = model.loss_and_grads()
        worst = 0.0
        for key in model.params:
            numeric = _numeric_grad(model, key)
            worst = max(worst, float(np.max(np.abs(grads[key] - numeric))))
        assert worst < 1e-6
        print(f"  {variant} ({agg}): {worst:.1e}")
```

The finite-difference loop perturbs one parameter at a time and restores it
after the two loss evaluations. The worst error is printed for each variant;
the assertion is `1e-6`, well above the observed `1e-10` and well below any
real bug.

The training block holds out eight of the forty nodes:

```python
    print("\n== node classification ==")
    n_c, edges_c, x_c, y_c, ef_c = _community_graph()
    split = np.random.default_rng(1).permutation(n_c)
    train = split[:32]
    test = split[32:]
    y_train = np.full(n_c, -1)
    y_train[train] = y_c[train]
    for variant in VARIANTS:
        kw = dict(n_classes=4, variant=variant, hidden=8, msg_hidden=8,
                  epochs=200, lr=0.05, seed=0)
        if variant != "message_passing":
            kw["edge_features"] = ef_c
        model = MPNN(n_c, edges_c, x_c, y_train, **kw).fit()
        train_acc = model.accuracy(train, y_c[train])
        test_acc = model.accuracy(test, y_c[test])
        assert train_acc == 1.0 and test_acc == 1.0
        print(f"  {variant:20s} train={train_acc:.3f} test={test_acc:.3f} "
              f"loss={model.loss_history[0]:.4f}->"
              f"{model.loss_history[-1]:.4f}")
```

All four variants reach 1.000 on the training nodes and 1.000 on the held-out
nodes. The initial losses differ because the variants have different numbers
of layers and different initialisations, but every variant drives its loss
below `0.001` in 200 epochs. The held-out accuracy is the check that matters:
a model that memorised the training labels would not generalise to the eight
nodes it never saw.

## Complexity

Let \(n\) be nodes, \(m\) undirected edges, \(d\) input features, \(h\) the
layer width, \(m_h\) the internal MLP width, \(f_e\) the edge feature width,
and \(E\) epochs. The shared projection costs \(O(ndh)\) per epoch, and the
classifier costs \(O(nCh)\).

| Variant | Time per epoch | Memory |
|:--|:--|:--|
| `mpnn` | \(O(ndh+m(2h+f_e)m_h+nh^2)\) | \(O(m(2h+f_e)+nh)\) |
| `edge_conv` | \(O(ndh+m(f_e+h^2)m_h+mh^2)\) | \(O(mh^2+nh)\) |
| `interaction_network` | \(O(ndh+m(2h+f_e)m_h+nhm_h)\) | \(O(m(2h+f_e)+nh)\) |
| `message_passing` | \(O(ndh+nh^2+mh)\) | \(O(nh+m)\) |

For `mpnn`, the message MLP costs \(O((2h+f_e)m_h)\) per directed edge, the
sum costs \(O(mh)\), and the GRU costs \(O(nh^2)\). For `edge_conv`, the
filter net costs \(O((f_e+h^2)m_h)\) per undirected edge and the matrix
application costs \(O(mh^2)\); the \(mh^2\) memory for the filters is the
reason this variant is rarely used with a wide hidden layer. For
`interaction_network`, the edge MLP costs \(O((2h+f_e)m_h)\) per directed
edge and the node MLP costs \(O(2hm_h)\) per node. `message_passing` has no
MLP and is linear in the number of edges.

The backward pass has the same asymptotic cost with a larger constant. It
stores the per-edge message inputs for `mpnn`, the filter matrices for
`edge_conv`, and the edge states for `interaction_network`, which is why the
memory column is larger than the forward pass alone would suggest.

## Failure modes

**Over-smoothing with depth.** One layer sees one hop. Stacking many layers
makes connected nodes' representations converge, because each update is a
combination of neighbours followed by a shared map. The diagnostic is a
pairwise feature distance that shrinks with depth and an accuracy curve that
peaks at two or three layers. Residual connections, jumping knowledge, and
dropout are the usual fixes.

**Degree bias of sum.** Sum aggregation grows with degree, so a hub's message
dominates and low-degree nodes are drowned out. Mean normalises the scale but
erases the degree; max keeps the strongest neighbour but loses the count.
The diagnostic is a gap between accuracy on low-degree and high-degree nodes,
or gradient norms that grow with degree. Use mean or max, scale the messages
by degree, or sample neighbours as GraphSAGE does.

**Max ties and hard routing.** The max is piecewise constant. When two
neighbours tie in a coordinate, the gradient goes to the first maximiser
chosen by `argmax`, not to both. The diagnostic is identical neighbour
features and unstable gradients across runs. Use sum, or replace the hard max
with a softmax-weighted pool.

**GRU saturation.** Large pre-activations push \(z\) or \(r\) to 0 or 1, where
the sigmoid derivative is nearly zero. The layer then stops updating and the
loss plateaus. The diagnostic is a gate histogram concentrated at the ends.
Use a smaller initialisation, layer normalisation, or a learning-rate warmup.

**Edge-feature leakage.** If an edge feature encodes the label, for example a
flag that says two nodes share a community, the model learns the shortcut and
fails when the feature is missing or noisy at test time. The diagnostic is a
large drop when edge features are shuffled or ablated. Remove the leaky
feature, add noise, or make sure it is available at inference.

**The edge-conditioned filter is quadratic in width.** `edge_conv` produces
\(h^2\) numbers per edge. With \(h=64\) and a million edges, the filter cache
is about 33 GB before any activations. The diagnostic is memory that grows with
\(mh^2\) and a forward pass dominated by the filter net. Use a low-rank or
diagonal filter, a smaller \(h\), or a different variant.

**Standardisation leakage.** The constructor computes `mu` and `sigma` on
every node, including the held-out nodes. In the transductive demo this is
harmless, but an inductive deployment must fit the scaler on the training
nodes only. The diagnostic is a suspiciously small gap between train and test
that disappears when the scaler is refitted. The demo's held-out split is a
label split, not a feature split, so it does not catch this.

**Deep interaction networks.** Edge states are recomputed at every layer, and
without a residual path the node state can be overwritten. The diagnostic is
an edge-state norm that grows or vanishes with depth. Residual connections and
layer normalisation are the usual fixes.

## Applications

**Molecules and quantum chemistry.** Atoms are nodes, bonds are edges, and the
target is an atom type, a bond type, or a graph-level energy. The MPNN paper
introduced the message/aggregate/update vocabulary on exactly this task, and
bond order, distance, and aromaticity are natural edge features. A graph-level
readout pools the node vectors before the classifier.

**Proteins and interaction networks.** Residues or atoms are nodes, contacts
are edges, and edge features carry distances and angles. Interaction networks
were introduced for predicting the dynamics of physical systems, where edge
states are the forces and the node update is the next position. The same
structure appears in molecular dynamics surrogates and scene understanding.

**Point clouds and scene graphs.** A k-nearest-neighbour graph turns a point
cloud into a graph; edge features are relative positions or distances.
`edge_conv` is the natural variant because the geometry changes the transform,
and a deep stack of edge-conditioned layers is the idea behind several point
cloud architectures.

**Citation and social networks.** Papers or users are nodes, citations or
follows are edges, and features are text or profile vectors. The plain
`message_passing` baseline is fast and strong on these graphs, and the
edge-feature variants are useful when the relation type matters, for example
citation versus co-author versus hyperlink.

**Combinatorial optimisation.** Graph matching, routing, and scheduling can be
written as message passing over candidate edges, with the edge state carrying
the cost or the constraint. The interaction-network variant is the closest
fit, because the edge state is the object being optimised rather than a
passing signal.

**Where it is a trap.** A dense graph makes every layer quadratic in the node
count; a graph with no informative node features reduces to a structural
baseline; a very deep stack over-smooths; and a static graph cannot model
edges that appear and disappear. For those cases, use neighbour sampling, a
GCN or GAT with sparse attention, structural features, or a temporal graph
model instead.

## References

- Gilmer, Schoenholz, Riley, Vinyals, and Dahl, *Neural Message Passing for
  Quantum Chemistry*, ICML 2017. The message/aggregate/update formulation, the
  GRU update, and the molecular benchmarks.
- Battaglia, Pascanu, Lai, Rezende, and Kavukcuoglu, *Interaction Networks for
  Learning about Objects, Relations and Physics*, NeurIPS 2016. Explicit edge
  states and the two-stage edge-then-node update.
- Simonovsky and Komodakis, *Dynamic Edge-Conditioned Filters in Convolutional
  Neural Networks on Graphs*, CVPR 2017. The filter network that maps an edge
  feature to a weight matrix.
- Li, Zemel, Brockschmidt, and Tarlow, *Gated Graph Sequence Neural Networks*,
  ICLR 2016. Gated updates for graph states, the ancestor of the GRU variant.
- Hamilton, *Graph Representation Learning*, Morgan and Claypool 2020. The
  survey that places message passing among the spectral and spatial families.
- Sanchez-Gonzalez, Godwin, Pfaff, Ying, Leskovec, and Battaglia, *Learning to
  Simulate Complex Physics with Graph Networks*, ICML 2020. A modern
  interaction-network application with learned edge states.
