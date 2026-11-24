# Label propagation — harmonic functions, clamping and spreading

Label propagation classifies the unlabelled nodes of a graph from a handful of
labelled ones. There are no features: the graph is the model, and the only
signal is that neighbours should have similar scores. The exact solution is the
harmonic function that matches the labels on the boundary and satisfies the
mean-value property everywhere else. Clamping reaches the same function by
repeated neighbour averaging, label spreading relaxes the hard boundary into a
ridge problem, and SOR solves the harmonic system faster than Jacobi.

This atom keeps four views of that idea. `harmonic` solves the boundary-value
problem directly. `clamping` is the Zhu-Ghahramani iteration with hard labels.
`label_spreading` is the Zhou et al. soft version with a closed form.
`iterative` runs successive over-relaxation on the same harmonic system. The
demo checks six closed-form fixtures, the maximum principle, the energy
minimum, the contraction rate, the ridge identity and the $\alpha\to1$ limit,
then compares all four variants on a 12-node semi-supervised task.

## Intuition

Think of the labels as fixed temperatures on a metal plate. The unlabelled
nodes are interior points, and heat flows along the edges until the plate
reaches equilibrium. At equilibrium every interior point is the average of its
neighbours: that is the mean-value property, and it is exactly the harmonic
equation. The boundary temperatures are the labels.

```text
   f=0       0.25      0.50      0.75      f=1
    ●─────────○─────────○─────────○─────────●
   label                                  label
```

On the path of five nodes the equilibrium is linear: $0,1/4,1/2,3/4,1$. On a
star with leaf labels $0,0,1$ the centre is $1/3$. On a complete graph the
unlabelled node sees every labelled node and takes their mean. The graph
decides the interpolation; the labels only set the boundary.

The random-walk view is the same picture. A token at an unlabelled node steps
to a neighbour with probability proportional to the edge weight. The harmonic
score is the probability that the walk hits a class-$c$ label before any other
label. Clamping simulates that walk: propagate the scores, then pin the
labelled rows back to their one-hot values.

Label spreading softens the boundary. Instead of forcing the labelled rows to
stay fixed, it adds a quadratic penalty that pulls every score toward its
one-hot target. The graph term smooths, the penalty anchors, and $\alpha$
decides the balance. At $\alpha=0$ the scores are the labels; at $\alpha\to1$
the graph term wins and the labels wash out.

SOR is a numerical view. The harmonic equations are a sparse linear system;
Jacobi updates every node from the previous sweep, Gauss-Seidel updates in
place, and over-relaxation extrapolates past the Gauss-Seidel value. All three
reach the same fixed point, at different speeds.

## Variants

| Variant | Scores | Labels | Solver |
|:--|:--|:--|:--|
| `harmonic` | exact | hard | dense solve |
| `clamping` | iterated | hard | random walk |
| `label_spreading` | soft | soft | dense solve |
| `iterative` | exact | hard | SOR sweeps |

**`harmonic`** solves $L_{UU}F_U=W_{UL}Y_L$ for the unlabelled block. The
solution is unique when every connected component contains at least one label;
the demo refuses a graph with an unlabelled component. The scores obey the
maximum principle: with one-hot boundaries they lie in $[0,1]$ and each row
sums to one. The demo checks the path, the cycle, the star, the complete graph
and a weighted path against their closed forms, and the path's residual is
$1.11\times10^{-16}$.

**`clamping`** iterates $F\leftarrow SF$ with $S=D^{-1}W$ and resets the
labelled rows after every step. It converges to the same harmonic function, but
only geometrically. On the path of five nodes the error contracts by
$\rho(S_{UU})=1/\sqrt2=0.707107$ per step; the demo measures exactly that ratio
and needs 85 steps to reach $10^{-13}$. On the 12-node graph it needs 27 steps
with six labels and 47 with three.

**`label_spreading`** solves the ridge problem with the symmetric normalised
adjacency. It never clamps, so it is well posed even when a component has no
label, and its scores are soft: rows do not sum to one. The demo's $\alpha$
sweep shows the trade-off. At $\alpha=0.1,0.5,0.9$ the 12-node task is perfect;
at $0.99$ accuracy falls to $0.833$, and at $0.9999$ to $0.667$, because the
label information is washed out by the graph's stationary distribution.

**`iterative`** runs SOR on the harmonic system, with labelled rows fixed. At
$\omega=1$ it is Gauss-Seidel; at $\omega>1$ it over-relaxes. On the 12-node
graph the sweep counts are 43, 26, 16, 36 and 109 for
$\omega=0.8,1.0,1.2,1.5,1.8$; the best is $\omega=1.2$ with 16 sweeps. All five
reach the direct solution within $5\times10^{-11}$. The optimal $\omega$ depends
on the spectrum, so this ranking is a property of the fixture, not a universal
rule.

The label-spreading sweep on the 12-node graph, three labels out of twelve:

```text
   alpha    accuracy  row sums (first three nodes)
   0.1      1.000     [0.904, 0.057, 0.030]
   0.5      1.000     [0.588, 0.208, 0.160]
   0.9      1.000     [0.337, 0.274, 0.290]
   0.99     0.833     [0.282, 0.276, 0.316]
   0.9999   0.667     [0.276, 0.276, 0.318]
```

The row sums are not probabilities. They shrink as $\alpha$ grows, and at
$\alpha=0.1$ the first labelled node has mass $0.904$ rather than one. The
argmax is still meaningful, but a threshold on a score is not a calibrated
probability.

## Derivation

### The Dirichlet energy

Let $W$ be the symmetric weighted adjacency, $D=\mathrm{diag}(d)$ with
$d_i=\sum_jw_{ij}$, and $L=D-W$. For a score matrix $F$ with one column per
class, define

$$E(F)=\tfrac12\mathrm{tr}(F^\top LF)
=\tfrac12\sum_c F_c^\top LF_c \qquad (1)$$

Since $F^\top LF=\sum_{i<j}w_{ij}\lVert F_i-F_j\rVert^2$, this is half the
weighted squared difference across edges. For a binary problem the two columns
are $f$ and $\mathbf{1}-f$, and $E(F)=f^\top Lf=\sum_{i<j}w_{ij}(f_i-f_j)^2$.
On the five-node path $f=(0,1/4,1/2,3/4,1)$, every edge differs by $1/4$, so
$E=4\cdot(1/4)^2=0.25$. The demo prints $0.250000$.

The harmonic solution minimizes $E$ subject to the boundary labels:

$$(LF)_i=0\quad i\in U,\qquad F_i=Y_i\quad i\in L \qquad (2)$$

In block form, with $L$ ordered as labelled then unlabelled,

$$\begin{pmatrix}L_{LL}&L_{LU}\\L_{UL}&L_{UU}\end{pmatrix}
\begin{pmatrix}Y_L\\F_U\end{pmatrix}
=\begin{pmatrix}\ast\\0\end{pmatrix} \qquad (3)$$

The second block is $L_{UL}Y_L+L_{UU}F_U=0$. Because $L_{UL}=-W_{UL}$,

$$L_{UU}F_U=-L_{UL}Y_L=W_{UL}Y_L \qquad (4)$$

$L_{UU}$ is the grounded Laplacian: the Laplacian of the graph with the
labelled nodes deleted, plus the weights from unlabelled to labelled nodes on
the diagonal. It is positive definite if every component has a label. To see
this, write

$$x^\top L_{UU}x=\sum_{i<j}w_{ij}(x_i-x_j)^2
+\sum_{i\in U,\,j\in L}w_{ij}x_i^2 \qquad (5)$$

for a vector $x$ supported on the unlabelled nodes. A zero value forces $x$
constant on each component and zero at every node adjacent to a label; a
component with a label therefore has $x=0$. Without a label, the constant
vector is a null vector and the system is singular, which is why `harmonic`
refuses that case.

### The mean-value property

Row $i$ of (2) is $d_iF_i-\sum_jw_{ij}F_j=0$, so

$$F_i=\frac{1}{d_i}\sum_jw_{ij}F_j,\qquad i\in U \qquad (6)$$

The harmonic value is the weighted average of the neighbours. This is the
discrete analogue of the mean-value theorem for harmonic functions, and it is
the update that clamping and SOR approximate. It also gives the maximum
principle: no interior value can exceed the largest boundary value or fall
below the smallest, because an average lies between its inputs. With one-hot
labels, every score is in $[0,1]$, and the class columns sum to one because the
constant vector is harmonic and matches the boundary.

### Clamping as a fixed-point iteration

Let $S=D^{-1}W$ be the row-stochastic random walk. Clamping computes

$$F^{(t+1)}=SF^{(t)},\qquad S=D^{-1}W,
\qquad F^{(t+1)}_L=Y_L \qquad (7)$$

On the unlabelled block, the error $e^{(t)}=F^{(t)}-F^\ast$ satisfies

$$e^{(t+1)}=F^{(t+1)}-F^\ast=S_{UU}e^{(t)} \qquad (8)$$

so

$$\lVert e^{(t)}\rVert_2\le\rho(S_{UU})^t\lVert e^{(0)}\rVert_2 \qquad (9)$$

The rate is the spectral radius of the unlabelled block, not of the full walk.
On the five-node path with labels at both ends, $S_{UU}$ is the $3\times3$
tridiagonal matrix with $1/2$ on the sub- and super-diagonal, whose eigenvalues
are $0,\pm1/\sqrt2$.
The demo measures the error ratio $0.707107$ against $\rho=0.707107$ and
asserts they agree to $10^{-3}$. The iteration is Jacobi: every unlabelled row
uses the previous sweep.

### Label spreading

Label spreading replaces the hard constraint with a penalty. With
$\mu=(1-\alpha)/\alpha$, minimize

$$J(F)=\tfrac12\sum_{i,j}w_{ij}
\lVert F_i/\sqrt{d_i}-F_j/\sqrt{d_j}\rVert^2
+\mu\sum_i\lVert F_i-Y_i\rVert^2 \qquad (10)$$

The first term is $F^\top L_{\mathrm{sym}}F$ with
$L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2}$. The gradient is
$2L_{\mathrm{sym}}F+2\mu(F-Y)$, so the optimum satisfies

$$L_{\mathrm{sym}}F+\mu(F-Y)=0 \qquad (11)$$

and therefore

$$F=\mu(\mu I+L_{\mathrm{sym}})^{-1}Y
=(1-\alpha)(I-\alpha S)^{-1}Y,\qquad \mu=\frac{1-\alpha}{\alpha}
\qquad (12)$$

where $S=D^{-1/2}WD^{-1/2}$. The ridge form is
$F=(I+L_{\mathrm{sym}}/\mu)^{-1}Y$; the demo checks both forms against the
direct solve to $1.11\times10^{-16}$, and checks the gradient condition to
$10^{-10}$.

Unlike $L_{UU}$, the matrix $I-\alpha S$ is always invertible for
$\alpha<1$: the eigenvalues of $S$ lie in $[-1,1]$, so those of
$I-\alpha S$ lie in $[1-\alpha,1+\alpha]$. That is why label spreading works on
a component with no label, while the harmonic solve refuses it. The price is
that the labels are no longer exact: a labelled node can have a score below
one.

As $\alpha\to1$, $\mu\to0$ and the graph term dominates. On a connected graph
the top eigenvector of $S$ is $\sqrt d/\lVert\sqrt d\rVert$, so the inverse
collapses onto that eigenspace:

$$F\to\frac{\sqrt{d}\sqrt{d}^\top Y}{\mathbf{1}^\top d} \qquad (13)$$

The limit depends only on the degree distribution and the total labelled mass,
not on which node carries which label. The demo's limit errors are
$1.77\times10^{-3}$ at $\alpha=0.999$ and $1.77\times10^{-4}$ at $0.9999$: they
halve when $1-\alpha$ halves.

### SOR on the harmonic system

Write the unlabelled equations as $d_iF_i=\sum_jw_{ij}F_j$. A Gauss-Seidel
sweep updates one node at a time, using the newest values; SOR extrapolates:

$$F_i\leftarrow(1-\omega)F_i+\frac{\omega}{d_i}\sum_jw_{ij}F_j
\qquad (14)$$

For $0<\omega<2$ the iteration converges on a symmetric positive definite
system. The residual after a sweep is

$$r^{(t)}=\max_{i\in U}\lVert(LF^{(t)})_i\rVert_\infty \qquad (15)$$

and the demo stops when $r^{(t)}<10^{-10}$. At $\omega=1$ this is exactly
Gauss-Seidel. At $\omega=1.2$ the 12-node fixture needs 16 sweeps instead of
26; at $\omega=1.8$ it needs 109, because the over-relaxation is too
aggressive for this spectrum. The 3x3 grid with $\omega=1.5$ needs 42 sweeps
and matches the direct solve to $1.52\times10^{-13}$.

### Prediction

The class is the largest score:

$$\hat y_i=\mathrm{argmax}_c F_{ic} \qquad (16)$$

For the hard variants the labelled rows are exactly one-hot, so the training
labels are reproduced. For label spreading they are not, and a labelled node
can in principle be predicted wrong; the demo's $\alpha$ sweep is a reminder
that the soft version trades training accuracy for a well-posed problem.

## Code walkthrough

The class owns the graph and the labels. `harmonic` solves the boundary-value
problem, `clamping` iterates the walk, `spreading` solves the ridge system, and
`iterative` runs SOR. The graph operators are shared: `laplacian` builds
$D-W$, `normalized_adjacency` builds $D^{-1/2}WD^{-1/2}$, and `random_walk`
builds $D^{-1}W$.

The harmonic solve is five lines. The boundary indices are separated from the
unlabelled ones, and the right-hand side is the weighted sum of the labelled
one-hot rows:

```python
        u = np.flatnonzero(unlab)
        bnd = np.flatnonzero(lab)
        lap = self.laplacian()
        f = y.copy()
        f[u] = np.linalg.solve(lap[np.ix_(u, u)],
                               self.adjacency()[np.ix_(u, bnd)] @ y[bnd])
```

`lap[np.ix_(u, u)]` is $L_{UU}$ and `self.adjacency()[np.ix_(u, bnd)]` is
$W_{UL}$; `y[bnd]` is $Y_L$. The solve is dense, which is the main scalability
limit of this atom. The labelled rows of `f` are already the one-hot rows, so
only the unlabelled block is overwritten.

The feasibility check is a breadth-first search over the components. A
component with no label would make $L_{UU}$ singular, so the solver refuses
before the solve:

```python
    def _require_labels_per_component(self) -> None:
        lab = self.labels >= 0
        for comp in self.components():
            if not lab[comp].any():
                raise ValueError("every component needs at least one label")
```

`components()` is the only graph traversal in the atom. It uses an explicit
stack, so a long chain does not hit the recursion limit. The same check is used
by `clamping` and `iterative`; `spreading` skips it because its system is
always invertible.

Clamping is the fixed-point iteration of (7). The walk is applied to every
node, then the labelled rows are reset. The loop stops when the largest change
falls below `tol`:

```python
        for _ in range(self.max_iter):
            new = s @ f
            new[lab] = y[lab]
            change = float(np.abs(new - f).max())
            hist.append(change)
            f = new
            if change < self.tol:
                break
```

The `else` branch after the loop raises if the budget is exhausted, so a
non-converged run is never silently returned. `self.history` stores the change
per step; the demo uses a separate exact-error loop to measure the contraction
rate, because the change is not the error.

Label spreading is one linear solve. The matrix is $I-\alpha S$ and the
right-hand side is $(1-\alpha)Y$:

```python
        s = self.normalized_adjacency()
        f = np.linalg.solve(np.eye(self.n) - self.alpha * s,
                            (1.0 - self.alpha) * y)
```

This is (12) verbatim. The code does not form the inverse; `np.linalg.solve`
factors the matrix. For a large sparse graph the same equation is solved with
a sparse direct or iterative method, and the identity
$I-\alpha S=(1-\alpha)I+\alpha L_{\mathrm{sym}}$ gives the Laplacian form.

SOR is the in-place sweep of (14). The inner loop updates one node at a time,
so later nodes in the sweep see the new values of earlier ones:

```python
        for _ in range(self.max_iter):
            for i in u:
                f[i] = ((1.0 - self.omega) * f[i]
                        + self.omega * (a[i] @ f) / d[i])
            res = float(np.abs(a[u] @ f - d[u][:, None] * f[u]).max())
            hist.append(res)
            if res < self.tol:
                break
```

`a[i] @ f` is $\sum_jw_{ij}F_j$ for all classes at once, and `d[i]` is the
weighted degree. The residual is the row-wise harmonic residual on the
unlabelled nodes, which is (15). At $\omega=1$ the first line is exactly the
mean-value update; at $\omega>1$ it extrapolates.

The energy and residual methods are the two diagnostics used by the demo:

```python
        return 0.5 * float(np.sum(f * (self.laplacian() @ f)))
```

This is (1) without forming the trace explicitly: `f * (lap @ f)` is the
elementwise product whose sum is $\mathrm{tr}(F^\top LF)$. `residual` returns
the largest entry of $(LF)_U$, which is zero at the harmonic solution. The
demo's path residual is $1.11\times10^{-16}$.

The dispatch is the only place the variant name is read:

```python
        if self.variant == "harmonic":
            self.scores = self.harmonic()
        elif self.variant == "clamping":
            self.scores = self.clamping()
        elif self.variant == "label_spreading":
            self.scores = self.spreading()
        else:
            self.scores = self.iterative()
```

All four solvers return an $(n,c)$ score matrix and store it in `self.scores`,
so `predict`, `accuracy`, `energy` and `residual` are shared. The variants
differ only in how the scores are computed, not in how they are read.

## Complexity

With $n$ nodes, $m$ edges, $c$ classes, $n_U$ unlabelled nodes and $k$
iterations, in dense storage:

| Operation | Time | Memory |
|:--|:--|:--|
| adjacency | $O(n^2+m)$ | $O(n^2)$ |
| components | $O(n^2)$ | $O(n)$ |
| harmonic solve | $O(n_U^3+n_U^2c)$ | $O(n^2+nc)$ |
| clamping | $O(kn^2c)$ | $O(n^2+nc)$ |
| label spreading | $O(n^3+n^2c)$ | $O(n^2+nc)$ |
| SOR | $O(kn^2c)$ | $O(n^2+nc)$ |

The dense adjacency is the memory bottleneck. The algorithms are sparse: the
harmonic solve is a sparse linear system, clamping is a sparse matrix-vector
product, and SOR is a sparse sweep. A sparse implementation would store $O(m)$,
run `components` in $O(n+m)$, and replace each dense product by $O(mc)$ per
sweep. It would also solve with a sparse factorisation or a preconditioned
Krylov method. The demo's $n=12$ is small enough that the dense solve is
instant; the whole demo runs in about $0.07$ s of wall time.

The iteration counts matter more than the asymptotic constants. On the path,
clamping needs 85 steps because $\rho(S_{UU})=0.707$; on a long path with one
label the rate approaches $1-O(1/n^2)$ and the iteration becomes impractical.
The direct solve is $O(n_U^3)$ but needs no tuning. SOR sits between them: each
sweep is cheap, but the optimal $\omega$ is graph-dependent.

## Failure modes

**A component with no label.** $L_{UU}$ is singular, so the harmonic system has
no unique solution. The demo's two-component graph refuses in `harmonic`,
`clamping` and `iterative`; `label_spreading` returns zero rows on the
unlabelled component, which predicts class 0 arbitrarily. Check components
before choosing a solver.

**High $\alpha$ washes out the labels.** The limit (13) is the degree-weighted
class mass, not a local interpolation. On the 12-node graph the accuracy falls
from $1.000$ at $\alpha=0.9$ to $0.833$ at $0.99$ and $0.667$ at $0.9999$.
Tune $\alpha$ on a validation split; do not assume that more spreading is
better.

**Scores are not probabilities.** Label spreading rows sum to $0.904$, $0.057$
and $0.030$ at $\alpha=0.1$, not to one. The argmax is meaningful; a threshold
on a score is not. Calibrate on held-out data if a probability is needed.

**Slow convergence.** The clamping rate is $\rho(S_{UU})$. If the unlabelled
region is connected to the labels by a narrow bridge, the rate is close to one
and the iteration needs many sweeps. The demo's path is fast ($0.707$), but a
long chain is not. Use the direct solve or SOR when the budget matters.

**The optimal $\omega$ is unknown.** SOR diverges outside $0<\omega<2$, and the
best $\omega$ depends on the spectrum. The demo's $1.2$ is a property of the
12-node fixture. A safe default is $\omega=1$ (Gauss-Seidel), with a residual
check and a fallback to the direct solve.

**Homophily is an assumption.** Every edge is a smoothing constraint. If
neighbours tend to have different labels, the harmonic solution averages them
and can be worse than a feature-based classifier. The graph must encode
similarity, not mere proximity. On a bipartite graph, the random walk has
eigenvalue $-1$, so the clamping iteration can alternate sign from step to
step; the harmonic fixed point is still well defined, but the smoothing is not
necessarily helpful.

**Isolated nodes.** A labelled isolated node keeps its one-hot row. An
unlabelled isolated node is a component with no label, so the hard solvers
refuse it; label spreading gives it a zero row. Handle isolated nodes before
building the graph.

**Class imbalance and missing classes.** `fit` requires at least one label per
class, but one label is a floor, not a fix. A rare class can be outvoted by the
graph's majority, and the accuracy is then misleading. Check per-class recall
and confusion, not just the overall fraction.

**Dense storage.** The adjacency is $O(n^2)$; at $n=10^6$ that is terabytes.
The algorithm is sparse and the implementation is not. Use a sparse adjacency
and a sparse solve for anything larger than a few thousand nodes.

**Label leakage.** The split must be by node. If a labelled node's features or
neighbours are duplicated in the unlabelled set, the accuracy is optimistic.
The demo keeps a separate `truth` array for the held-out evaluation.

**Conditioning.** $L_{UU}$ can be ill-conditioned on a long chain with one
label; the direct solve loses digits. The residual is the cheap check: if
$\lVert(LF)_U\rVert$ is not near machine precision, the solve is suspect.

## Applications

- **Semi-supervised classification.** A few labelled documents, images or
  papers and a similarity graph; label propagation is the original
  graph-based semi-supervised method and still a strong baseline.
- **Seed expansion.** Given a handful of known fraudsters, bots or
  interesting entities, propagate their labels through a transaction or
  interaction graph to find the rest.
- **Image segmentation.** Pixels are nodes and edge weights measure colour
  similarity; the user's scribbles are labels. Grady's random-walker
  segmentation is exactly the harmonic solve.
- **Recommendation.** Users and items form a bipartite graph; propagating a
  user's preferences across the graph is a cheap collaborative filter, though
  the homophily assumption is weak on the user-item side.
- **Entity resolution.** Records are nodes and similarity links are edges;
  a few confirmed matches propagate to candidate pairs.
- **Active learning.** The harmonic scores give an uncertainty signal: nodes
  near $0.5$ are the ones whose label would change the solution most. Query
  those labels next.
- **Community detection.** Label propagation is also a clustering algorithm
  (see `community`); the semi-supervised version seeds the communities with
  known members.
- **The trap.** Label propagation ignores features. If the graph is noisy or
  the labels are few, a feature-based model (a GCN, or a kNN graph built from
  features) can do better. The graph is the model; a bad graph cannot be fixed
  by a better solver.

## References

- Zhu & Ghahramani, *Learning from labeled and unlabeled data with label
  propagation*, Technical Report CMU-CALD-02-107, Carnegie Mellon University,
  2002.
- Zhu, Ghahramani & Lafferty, *Semi-supervised learning using Gaussian fields
  and harmonic functions*, ICML, 2003.
- Zhou, Bousquet, Lal, Weston & Schölkopf, *Learning with local and global
  consistency*, NeurIPS, 2004.
- Bengio, Delalleau & Le Roux, *Label propagation and quadratic criterion*, in
  *Semi-Supervised Learning*, MIT Press, 2006.
- Grady, *Random walks for image segmentation*, IEEE Transactions on Pattern
  Analysis and Machine Intelligence, 2006.
- von Luxburg, *A tutorial on spectral clustering*, Statistics and Computing,
  2007.
- Hamilton, *Graph Representation Learning*, Morgan & Claypool, 2020.
