# Graph convolutional network — from the spectral filter to the layer

A graph convolution replaces each node's feature vector with a weighted average
of its neighbours' features, then applies a learned linear map. The averaging
matrix is a normalised adjacency, and the spectral derivation explains which
normalisation: start from a filter in the graph Fourier basis, approximate it by
a first-order polynomial, and renormalise the self-loop so that the largest
eigenvalue stays at one. The result is the Kipf-Welling layer
$H'=\sigma(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}HW)$.

This atom keeps five views of that idea. `spectral_gcn` is the exact Fourier
filter, with one learnable coefficient per eigenvalue. `normalized_adjacency` is
the no-self-loop operator $D^{-1/2}AD^{-1/2}$. `self_loop` is the row-stochastic
$\tilde D^{-1}(A+I)$. `gcn` is the symmetric renormalised layer with a fully
labelled sanity check. `node_classification` is the same layer trained on six
labels out of twelve. The demo checks the spectra, the identity
$I-L_{\mathrm{sym}}=D^{-1/2}AD^{-1/2}$, the first-order Chebyshev identity, and
the semi-supervised accuracy.

## Intuition

A graph convolution is a neighbour average with learned weights. Each node $i$
has a feature vector $x_i$. The layer computes $PXW$, where $P$ is an
$n\times n$ propagation matrix and $W$ is a $d\times h$ weight matrix. $P$
decides which neighbours matter; $W$ decides which feature directions matter.
Stack two layers with a ReLU between them and each output sees two hops of
neighbourhood.

The spectral view starts from the graph Laplacian.
$L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$ is symmetric and positive semidefinite,
so it has an orthonormal eigenbasis $U$ and eigenvalues
$0=\lambda_1\le\cdots\le\lambda_n\le2$. The eigenvectors are the graph's
frequencies: a smooth vector puts most of its energy on small eigenvalues. A
spectral filter $g$ scales each frequency, $y=Ug(\Lambda)U^\top x$.

A general $g$ costs $n$ parameters and an eigendecomposition. The GCN's
approximation is a polynomial in $\Lambda$: a first-order expansion uses only
$I$ and $\Lambda$, which in the node domain is the identity and the Laplacian,
i.e., one hop. With the right coefficients, the first-order filter is
$I-L_{\mathrm{sym}}=D^{-1/2}AD^{-1/2}$: a neighbour average with no self-loop.

The Kipf-Welling layer adds the self-loop and renormalises. The naive
$I+P_{\mathrm{sym}}$ has eigenvalues in $[0,2]$; the top eigenvalue 2 doubles the
component along $\sqrt d$ at every layer. The renormalised
$\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ has top eigenvalue 1, with eigenvector
$\sqrt{\tilde d}$, so the scale is preserved. The self-loop also removes the
$-1$ eigenvalue that a bipartite graph gives $P_{\mathrm{sym}}$: on the path of
four nodes, $P_{\mathrm{sym}}$ has $-1.000000$ and the renormalised operator has
$-0.228714$.

The task is semi-supervised node classification. A few nodes are labelled, the
rest are not, and the graph is the only bridge between them. The loss is
cross-entropy on the labelled nodes; the propagation carries the gradient to the
unlabelled ones. The demo's graph has 12 nodes in three communities, 6 labels,
and the model recovers all 12.

```text
   x_0 ──┐
   x_1 ──┼──▶ P X W_1 ──▶ ReLU ──▶ P (...) W_2 ──▶ softmax
   x_2 ──┘
```

## Variants

| Variant | Propagation | Model | Shows |
|:--|:--|:--|:--|
| `gcn` | $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ | all labels | renormalised |
| `spectral_gcn` | $U\mathrm{diag}(\theta)U^\top$ | 1 layer | Fourier filter |
| `normalized_adjacency` | $D^{-1/2}AD^{-1/2}$ | 2 layers | no self-loop |
| `self_loop` | $\tilde D^{-1}\tilde A$ | 2 layers | row-stochastic |
| `node_classification` | same as `gcn` | 2 layers, masked | semi-supervised |

**`gcn`** is the symmetric renormalisation $\tilde D^{-1/2}\tilde A\tilde
D^{-1/2}$, the layer in the paper. It has top eigenvalue 1 and no $-1$ mode, but
it is not positive semidefinite: the community graph's minimum eigenvalue is
$-0.3000$, and the path's is $-0.228714$. The demo trains it with all 12 labels
to isolate the operator; it reaches 100%.

**`spectral_gcn`** learns one coefficient per eigenvalue. It is the historical
spectral network: $Y=U\mathrm{diag}(\theta)U^\top XW+b$, with $n$ filter
parameters. The demo trains it with the same cross-entropy and Adam, and it
reaches 100% on the 12 nodes. The cost is the eigendecomposition, $O(n^3)$, and
the filter is global: changing one eigenvalue changes every node.

**`normalized_adjacency`** is the no-self-loop operator
$P_{\mathrm{sym}}=D^{-1/2}AD^{-1/2}$. It has zero diagonal and eigenvalues in
$[-1,1]$. It is the first-order Chebyshev filter with
$\theta_0=0,\theta_1=-1$. On a bipartite graph it has eigenvalue $-1$, so two
layers can alternate sign. The demo's path of four nodes shows $-1.000000$.

**`self_loop`** is the row-stochastic operator $\tilde D^{-1}\tilde A$. It is
not symmetric, but it is similar to the symmetric renormalisation via
$\tilde D^{1/2}$, so the spectra match. The demo's table shows row sums of 1 and
the same eigenvalues as `gcn`; the two-layer model reaches 100%.

**`node_classification`** uses the same propagation with only 6 labels, two per
class. The unlabelled nodes contribute no loss, but their features are
propagated, so the weights still see the graph. The demo reaches 100% on all 12
nodes, which is the point of the semi-supervised setting.

The three propagation matrices, measured on the community graph:

```text
   matrix                  sym  row sum   min eig   max eig
   normalized_adjacency   True   varies   -0.7242    1.0000
   gcn                    True   varies   -0.3000    1.0000
   self_loop             False        1   -0.3000    1.0000
```

The no-self-loop operator has the most negative spectrum; the self-loop halves
its magnitude and removes the $-1$ mode on a bipartite graph. The two
renormalisations have identical spectra, as the similarity promises.

The five trained models, first and last loss and accuracy on the labelled nodes
and on all 12:

```text
   variant                    loss       ->  labelled    all
   gcn                      1.2572   0.0097     1.000  1.000
   normalized_adjacency     1.2393   0.0079     1.000  1.000
   self_loop                1.2578   0.0098     1.000  1.000
   spectral_gcn             1.6528   0.0019     1.000  1.000
   node_classification      1.2372   0.0119     1.000  1.000
```

The graph is easy enough that every variant classifies all 12 nodes. The
differences that matter are the spectra and the cost, not the accuracy on this
fixture.

## Derivation

### The graph Fourier transform

Let $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}=U\Lambda U^\top$ with $U$ orthogonal.
The graph Fourier transform of $x$ is $\hat x=U^\top x$, and a spectral filter is

$$y=Ug(\Lambda)U^\top x \qquad (1)$$

where $g(\Lambda)$ applies $g$ to each eigenvalue. This is the graph analogue of
the convolution theorem: the filter is diagonal in the Fourier basis, so it
scales each frequency independently.

### The first-order Chebyshev approximation

A general $g$ costs $n$ parameters and an eigendecomposition. Approximate it by a
polynomial. The Chebyshev variable is
$\tilde\Lambda=2\Lambda/\lambda_{\max}-I$; since
$\lambda_{\max}(L_{\mathrm{sym}})\le2$, $\tilde\Lambda=\Lambda-I$. The
first-order expansion is

$$g(\Lambda)\approx\theta_0I+\theta_1(\Lambda-I) \qquad (2)$$

so

$$y\approx\theta_0x+\theta_1(L_{\mathrm{sym}}-I)x \qquad (3)$$

which is $(\theta_0-\theta_1)x+\theta_1L_{\mathrm{sym}}x$. With $\theta_0=0$ and
$\theta_1=-1$, (3) is $(I-L_{\mathrm{sym}})x=P_{\mathrm{sym}}x$. The demo's
`chebyshev([0, -1])` matches `P_sym @ x` to 0.

The lesson is that a first-order spectral filter is a one-hop operation:
identity plus Laplacian. Higher orders give $K$-hop neighbourhoods, which is the
Defferrard et al. Chebyshev network. The GCN keeps only the first order and
learns the weights.

### The GCN layer

Kipf and Welling set $\theta_0=\theta_1=\theta$, one scalar per feature channel,
and replace $I+P_{\mathrm{sym}}$ by the renormalised
$\tilde P=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$. The layer is

$$H'=\sigma(\tilde PHW) \qquad (4)$$

and two layers are

$$Z=\tilde P\,\mathrm{ReLU}(\tilde PXW_1)W_2 \qquad (5)$$

with biases omitted. The demo uses exactly (5), with biases.

Why renormalise? $I+P_{\mathrm{sym}}$ has eigenvalues in $[0,2]$. Its top
eigenvalue 2 has eigenvector $\sqrt d$, so applying it repeatedly doubles the
norm of that component:

$$(I+P_{\mathrm{sym}})^k\sqrt d=2^k\sqrt d \qquad (6)$$

The renormalised operator fixes the top eigenvalue at 1:

$$\tilde P\sqrt{\tilde d}=\sqrt{\tilde d} \qquad (7)$$

so the scale is stable. The self-loop also makes the walk aperiodic. On a
bipartite graph, $P_{\mathrm{sym}}$ has eigenvalue $-1$, so a two-layer model
alternates between the two sides. $\tilde P$ has no $-1$ eigenvalue because
every node has a positive self-loop. It is still not positive semidefinite: the
community graph's minimum eigenvalue is $-0.3000$. The renormalisation controls
the top of the spectrum, not the sign of the bottom.

### The self-loop operator

Define $\tilde A=A+I$ and $\tilde d=\tilde A\mathbf{1}=d+\mathbf{1}$. Then

$$\tilde P=\tilde D^{-1/2}\tilde A\tilde D^{-1/2} \qquad (8)$$

$$P_{\mathrm{rw}}=\tilde D^{-1}\tilde A \qquad (9)$$

are similar:

$$\tilde P=\tilde D^{1/2}P_{\mathrm{rw}}\tilde D^{-1/2} \qquad (10)$$

so they have the same eigenvalues. $P_{\mathrm{rw}}$ is row-stochastic; $\tilde P$
is symmetric. The demo asserts the spectra match to round-off and that
$P_{\mathrm{rw}}$ rows sum to 1. The diagonal of $\tilde P$ is
$1/\tilde d_i$, not 1: the self-loop contributes one to $\tilde A_{ii}$, but the
normalisation divides by $\tilde d_i$.

### The spectral model

The `spectral_gcn` variant learns the filter directly:

$$Y=U\,\mathrm{diag}(\theta)\,U^\top XW+b \qquad (11)$$

with $\theta$ of length $n$, $W$ of shape $(d,c)$, and $b$ of shape $(c,)$. Let
$Q=U^\top XW$ and $G=U^\top\partial L/\partial Y$. The gradient is

$$\frac{\partial L}{\partial\theta_k}=\sum_i G_{ik}Q_{ik} \qquad (12)$$

and the weight gradient is $X^\top U\,\mathrm{diag}(\theta)G$. The demo trains it
with the same cross-entropy and Adam. The cost is $O(n^3)$ for the
eigendecomposition and $O(n^2d+ndc)$ per step.

### The semi-supervised loss

Only labelled nodes contribute to the loss:

$$L=-\frac{1}{|V_L|}\sum_{i\in V_L}\log
\frac{\exp(z_{i,y_i})}{\sum_c\exp(z_{i,c})} \qquad (13)$$

plus $\lambda/2(\lVert W_1\rVert^2+\lVert W_2\rVert^2)$. The gradient at an
unlabelled node is zero at the output, but the propagation mixes labelled and
unlabelled features, so the weights still learn from the graph. The demo's six
labels out of twelve are enough for 100% accuracy on all twelve.

### Backprop through a layer

For one layer $H=PXW$, the gradients are

$$dW=(PX)^\top dH,\qquad dX=P^\top dH\,W^\top \qquad (14)$$

The two-layer version is the chain rule; the only graph-specific line is the
transpose $P^\top$ in the backward pass. For the symmetric variants $P^\top=P$,
but for `self_loop` it is not, so the code uses `p.T` everywhere.

## Code walkthrough

The class owns the graph, the features and the labels. `propagation` builds the
matrix, `laplacian` and `_eigh` provide the Fourier basis, `spectral_filter` and
`chebyshev` expose the two spectral views, and `fit` trains either the two-layer
spatial model or the one-layer spectral model. The propagation dispatch is where
the five variants become three matrices plus one filter:

```python
        if v == "normalized_adjacency":
            d = a.sum(axis=1)
            inv = np.zeros(self.n)
            inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
            return inv[:, None] * a * inv[None, :]
        at = a + np.eye(self.n)
        if v == "self_loop":
            return at / at.sum(axis=1)[:, None]
        deg = at.sum(axis=1)
        inv = 1.0 / np.sqrt(deg)
        return inv[:, None] * at * inv[None, :]
```

The three matrices differ by two choices: add $I$ or not, and normalise by the
row sum or symmetrically. `inv[:, None] * a * inv[None, :]` is the
$D^{-1/2}AD^{-1/2}$ sandwich; `at / at.sum(axis=1)[:, None]` is the row-stochastic
$\tilde D^{-1}\tilde A$. The last two lines are the symmetric renormalisation
that gives `gcn` and `node_classification`.

The Laplacian is the bridge to the spectral view:

```python
    def laplacian(self, normalized: bool = True) -> np.ndarray:
        """(n, n) Laplacian, symmetric-normalised by default."""
        a = self.adjacency()
        d = a.sum(axis=1)
        if not normalized:
            return np.diag(d) - a
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
        return np.eye(self.n) - inv[:, None] * a * inv[None, :]
```

`L_sym = I - P_sym`, so the eigendecomposition is shared by the filter and by
the identity `spectral_filter(1 - lambda) == P_sym @ x`. The `inv` is zero for
an isolated node, which leaves a 1 on that diagonal; the propagation matrix
$P_{\mathrm{sym}}$ has a zero row there instead. The self-loop variants handle
the isolated node with a self-edge.

The filter itself is three lines:

```python
        lam, u = self._eigh()
        g = np.asarray(response(lam), dtype=float)
        if g.shape != lam.shape:
            raise ValueError("response must return one value per eigenvalue")
        if not np.all(np.isfinite(g)):
            raise ValueError("response must be finite")
        return (u * g) @ u.T
```

`u * g` scales the columns of $U$ by the filter values, and `@ u.T` transforms
back, which is (1) with a diagonal $g(\Lambda)$. The response is a callable, so
the demo can pass `lambda v: 1 - v` and `lambda v: 1 / (1 + v)` without a new
class. `_eigh` caches the decomposition because the graph never changes.

The first-order Chebyshev helper is the exact bridge to the GCN:

```python
        lap = self.laplacian(True)
        return c[0] * x + c[1] * ((lap - np.eye(self.n)) @ x)
```

The Chebyshev variable is $\Lambda-I$ because $\lambda_{\max}(L_{\mathrm{sym}})
\le2$. With `c = [0, -1]`, this is $(I-L_{\mathrm{sym}})x=P_{\mathrm{sym}}x$,
which the demo asserts. The same expansion with learnable coefficients is the
Defferrard network; the GCN fixes the coefficients and learns the feature map.

The two-layer forward pass is the paper's (5):

```python
        p = self.propagation()
        z1 = p @ x @ params["W1"] + params["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = p @ h1 @ params["W2"] + params["b2"]
        return z2, (x, p, z1, h1)
```

The propagation is applied twice with the same $P$; the ReLU is the only
nonlinearity. The cache holds $x$, $P$, $z_1$ and $h_1$ for the backward pass.
The `spectral_gcn` branch above this block uses
`u @ (theta[:, None] * (u.T @ z))` instead, which is (11).

The backward pass is the chain rule with $P^\top$:

```python
        grads = {
            "W2": (p @ h1).T @ d2 + wd * params["W2"],
            "b2": d2.sum(axis=0),
        }
        dh1 = p.T @ (d2 @ params["W2"].T)
        dz1 = dh1 * (z1 > 0.0)
        grads["W1"] = (p @ x).T @ dz1 + wd * params["W1"]
        grads["b1"] = dz1.sum(axis=0)
        return loss, grads
```

For the symmetric variants $P^\top=P$, but `self_loop` is not symmetric, so
using `p.T` is not optional. The ReLU derivative is the mask `z1 > 0.0`. The
weight decay is added to the weight gradients only, not to the biases.

The spectral model has its own backward pass, and the filter gradient is the
elementwise product of two Fourier transforms:

```python
        q = u.T @ z
        dr = u.T @ dy
        grads = {
            "W": x.T @ (u @ (params["theta"][:, None] * dr))
                 + wd * params["W"],
            "b": dy.sum(axis=0),
            "theta": (dr * q).sum(axis=1),
        }
        return loss, grads
```

`q` is $U^\top XW$, `dr` is $U^\top\partial L/\partial Y$, and `theta`'s gradient
is their product summed over nodes, which is (12). The `W` gradient transforms
the filtered gradient back to the node domain and then applies $X^\top$.

The mask is the only difference between the fully and semi-supervised variants:

```python
        mask = self.labels >= 0
        if not mask.any():
            raise ValueError("at least one label is required")
        if self.variant == "gcn" and not mask.all():
            raise ValueError("gcn needs every node labelled")
```

`gcn` is the fully labelled sanity check; `node_classification` accepts the
`-1` entries and trains on the rest. Both use the same `_loss_and_grad` and the
same Adam loop, so the comparison isolates the supervision, not the optimiser.

## Complexity

With $n$ nodes, $m$ edges, $d$ input features, $h$ hidden units and $c$ classes,
in dense storage:

| Operation | Time | Memory |
|:--|:--|:--|
| adjacency | $O(n^2+m)$ | $O(n^2)$ |
| one propagation matrix | $O(n^2)$ | $O(n^2)$ |
| one layer forward | $O(n^2d+ndh)$ | $O(n^2+nd+dh)$ |
| two layers | $O(n^2d+ndh+nhc)$ | $O(n^2+nd+dh+hc)$ |
| one backward pass | same order as forward | same order |
| spectral filter | $O(n^3)$ for `eigh`, then $O(n^2d)$ | $O(n^2)$ |
| training | epochs times one forward and backward | — |

The dense $n\times n$ propagation is the cost of this implementation, not of the
layer. A sparse implementation multiplies by the adjacency in $O(m)$ and never
forms $P$; the layer cost becomes $O(md+ndh)$. The spectral variant is the
exception: the eigendecomposition is genuinely $O(n^3)$ and the filter has $n$
parameters, which is why the spatial layer replaced it. The demo's $n=12$,
$d=2$, $h=8$, $c=3$ runs five 400-epoch models in about 0.3 s of CPU.

## Failure modes

**Oversmoothing.** Repeated propagation makes node features converge to the same
vector. The limit is the top eigenvector $\sqrt{\tilde d}$, and after enough
layers every node in a connected component has the same representation.
Diagnose by measuring the pairwise variance of the hidden features as depth
grows; it falls. The demo uses two layers, where the three communities are still
separable.

**The self-loop is not a positivity fix.** $\tilde P$ has eigenvalues in
$(-1,1]$, not $[0,1]$. The community graph's minimum is $-0.3000$, so the
negative modes are still there. The self-loop removes the $-1$ bipartite mode
and fixes the top eigenvalue at 1; it does not make the operator positive
semidefinite.

**The no-self-loop operator is unstable on bipartite graphs.** $P_{\mathrm{sym}}$
has eigenvalue $-1$ on a bipartite graph, so two layers can flip the sign of the
top mode and the representation alternates. The path of four nodes shows
$-1.000000$. If the graph is bipartite, use the self-loop renormalisation.

**Isolated nodes.** $P_{\mathrm{sym}}$ gives an isolated node a zero row, so it
is ignored by every layer. $\tilde P$ and $P_{\mathrm{rw}}$ give it a self-loop,
so it keeps its own features. The demo prints both rows: the no-self-loop row is
zero, the self-loop row is the unit vector.

**The spectral variant does not scale.** The eigendecomposition is $O(n^3)$ and
the filter has $n$ parameters. It is a historical reference, not a production
method. Use the spatial layer or a Chebyshev truncation for large graphs.

**Dense adjacency.** $O(n^2)$ memory at $n=10^6$ is 8 TB. The algorithm is
sparse; this implementation is not. Neighbour sampling (GraphSAGE) is the usual
escape for graphs that do not fit.

**Label leakage.** The semi-supervised split must be by node, not by feature. If
a labelled node's features are duplicated in an unlabelled node, the accuracy is
optimistic. The demo uses a fixed split and a separate truth array for the
held-out evaluation.

**Class imbalance.** The loss averages over labelled nodes, so a rare class with
one label contributes one term and can be ignored. The demo requires at least
one label per class, but that is a floor, not a fix. Check per-class recall
before trusting the overall accuracy.

**Feature scale.** The propagation averages features, so unscaled features with
different units dominate the distance. Standardise the features before building
the graph or the model. The demo's two dimensions are already on the same
scale.

## Applications

- **Citation networks.** Cora, Citeseer and Pubmed are the canonical benchmark:
  bag-of-words features, citation edges, and a few labelled papers per class.
  The GCN's semi-supervised setting was designed for exactly this.
- **Molecular property prediction.** Atoms are nodes, bonds are edges, and the
  convolution aggregates local chemistry. The same layer is a building block in
  drug discovery and materials screening.
- **Recommendation.** User-item graphs are bipartite; a graph convolution
  propagates preferences across users and items, and the self-loop keeps a
  node's own history.
- **Traffic forecasting.** Sensors are nodes and the road network is the graph;
  spatial-temporal GCNs stack a graph layer with a recurrent or convolutional
  time model.
- **Knowledge graphs.** Entities and relations form a heterogeneous graph; graph
  convolutions learn embeddings that respect the local neighbourhood.
- **Point clouds and meshes.** A k-nearest-neighbour graph turns a point cloud
  into a graph, and the convolution aggregates local geometry.
- **Fraud detection.** Transaction graphs are sparse and imbalanced; label
  propagation with a few confirmed frauds is the semi-supervised use case.
- **The trap.** A GCN is a low-pass filter with learned weights, not a universal
  graph isomorphism test. It cannot distinguish some non-isomorphic graphs (see
  `gin`), and it assumes homophily: neighbours tend to share labels. On a
  heterophilous graph, the neighbour average can hurt, and the self-loop or a
  signed propagation is the repair.

## References

- Hammond, Vandergheynst & Gribonval, *Wavelets on graphs via spectral graph
  theory*, Applied and Computational Harmonic Analysis, 2011.
- Shuman, Narang, Frossard, Ortega & Vandergheynst, *The emerging field of
  signal processing on graphs*, IEEE Signal Processing Magazine, 2013.
- Bruna, Zaremba, Szlam & LeCun, *Spectral networks and locally connected
  networks on graphs*, ICLR, 2014.
- Defferrard, Bresson & Vandergheynst, *Convolutional neural networks on graphs
  with fast localized spectral filtering*, NeurIPS, 2016.
- Kipf & Welling, *Semi-supervised classification with graph convolutional
  networks*, ICLR, 2017.
- Wu, Cui, Chen, Pan & Yu, *A comprehensive survey on graph neural networks*,
  IEEE Transactions on Neural Networks and Learning Systems, 2021.
- Chen, Lin, Li, Li, Zhou & Sun, *Measuring and relieving the over-smoothing
  problem for graph neural networks from the topological view*, AAAI, 2020.
- Hamilton, *Graph Representation Learning*, Morgan & Claypool, 2020.
