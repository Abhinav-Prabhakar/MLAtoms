# PageRank — the random surfer, five ways to steer it

A random surfer follows links forever, but with probability $1-\alpha$ she
ignores the graph and jumps to a page drawn from a teleport distribution $v$.
Her long-run fraction of time on page $j$ is the PageRank score $r_j$. The
scores solve one linear system, $r=\alpha P^\top r+(1-\alpha)v$, and every
variant in this atom is a choice of $P$ or of $v$: uniform teleport is the
classical algorithm, a concentrated $v$ is personalised search, several $v$'s
are topic-sensitive ranking, and edge weights change $P$.

The implementation keeps the transition matrix row-stochastic, replaces the row
of a dangling node by $v$ so that no mass leaks, and checks the iteration
against a direct solve. The demo pins five closed forms: a hub with five
symmetric leaves, a directed path with a teleport at one end, a weighted fork, a
uniform cycle, and the linearity of the topic mix. The measured ten-step
contraction on the hub is $0.85^{10}$ to ten digits.

## Intuition

At each tick the surfer is at some page $i$. With probability $\alpha$ she picks
an outgoing edge in proportion to its weight; with probability $1-\alpha$ she
teleports to a page drawn from $v$. Let $r_j$ be the probability that she is at
$j$ after the walk has settled. The flow into $j$ is the sum over every
in-neighbour $i$ of $r_i$ times the chance of taking $i\to j$, plus the teleport
flow:

$$r_j=\alpha\sum_i r_i P_{ij}+(1-\alpha)v_j \qquad (1)$$

```text
   0 ──▶ 1 ──▶ 2 ──▶ 3 ──▶ 4
   ▲                       │
   └──── all of 4's mass ──┘
         goes to v = e_0
```

The damping factor is a memory knob. At $\alpha=0$ the surfer teleports every
step and the answer is $v$ itself. As $\alpha\to1$ she follows links for longer
and the answer approaches the stationary distribution of $P$. The mean number of
link steps before a teleport is $\alpha/(1-\alpha)$: 5.67 at $\alpha=0.85$ and 99
at $\alpha=0.99$. That is why the standard value is close to $0.85$ — long
enough to reward link structure, short enough that the iteration mixes.

The teleport vector is the steering wheel. Uniform $v$ is classical PageRank.
Concentrating $v$ on a seed asks "how important is each node *to this seed*".
Several teleport vectors, one per topic, ask the same question once per topic
and mix the answers. The mix is exact because the map from $v$ to $r$ is linear.

Dangling nodes are the one implementation trap. A page with no out-links would
either trap the surfer or leak her probability mass. The convention here is that
at a dangling page she always teleports, so the corresponding row of $P$ is $v$
itself. That keeps $P$ row-stochastic and the total mass at one.

## Variants

| Variant | $P$ | $v$ | What it answers |
|:--|:--|:--|:--|
| `power_iteration` | unweighted | uniform | the baseline score |
| `damping` | unweighted | uniform | how $\alpha$ trades rank for mixing |
| `personalized` | unweighted | user vector | proximity to a seed |
| `weighted` | weighted | uniform | edge strengths change flow |
| `topic_sensitive` | unweighted | $k$ vectors | one ranking per topic, mixed |

**`power_iteration`** is the default. It never forms $G$; each step is one
matrix-vector product with $P^\top$ plus the teleport term. On the hub at
$\alpha=0.85$ it converges in 172 steps to an L1 change below $10^{-12}$, and
the hub score matches $(1+5\alpha)/(6(1+\alpha))$ to $2\times10^{-13}$.

**`damping`** is the same iteration with $G$ materialised, plus a sweep over
$\alpha$. The explicit matrix makes the column-stochastic property checkable and
is the view in which the spectrum is obvious: $G$ has eigenvalue 1 and
$\alpha\lambda_i(P^\top)$ for the rest. The sweep:

```text
   alpha   hub score   closed form   steps   L1 from 1/6
    0.00    0.166667     0.166667       1        0.0000
    0.25    0.300000     0.300000      21        0.2667
    0.50    0.388889     0.388889      41        0.4444
    0.75    0.452381     0.452381      98        0.5714
    0.85    0.472973     0.472973     172        0.6126
    0.95    0.491453     0.491453     545        0.6496
    0.99    0.498325     0.498325    2779        0.6633
```

At $\alpha=0$ the answer is uniform after one step. At $\alpha=0.99$ the hub
score is 0.498325, close to the $\alpha\to1$ limit of $1/2$, and the iteration
needs 2779 steps for the same tolerance.

**`personalized`** sets $v=e_s$. The score is large near $s$ and decays with the
probability of walking from $s$ to the node before teleporting. On the directed
path with $v=e_0$ and $\alpha=0.85$, the scores are 0.269641, 0.229195, 0.194816,
0.165593, 0.140754. The seed keeps at least $1-\alpha$ of the mass, and a uniform
$v$ recovers ordinary PageRank exactly.

**`weighted`** replaces the out-degree by the weighted out-degree. The fork sends
three quarters of node 0's mass to node 2, so node 2 outranks node 1 despite both
having one in-edge: 0.360135 against 0.153378. Scaling every weight by a
constant leaves the scores unchanged, and equal weights reproduce the unweighted
graph.

**`topic_sensitive`** solves once per topic vector and mixes the answers. With
two three-node clusters, topic 0 puts mass 0.669954 on its own cluster and its
top three nodes are [1, 0, 2]; topic 1 mirrors it with [4, 3, 5]:

```text
   node    topic 0    topic 1
      0   0.200157   0.133177
      1   0.294594   0.138154
      2   0.175203   0.058716
      3   0.133177   0.200157
      4   0.138154   0.294594
      5   0.058716   0.175203
```

A 50/50 mix is exactly ordinary PageRank, because the average of the two
teleport vectors is uniform. A 0.3/0.7 mix matches a direct solve of the mixed
teleport to $4\times10^{-14}$.

## Derivation

### From the walk to the linear system

Let $w_{ij}\ge0$ be the weight of edge $i\to j$ and
$d_i^{\mathrm{out}}=\sum_j w_{ij}$. The transition matrix is

$$P_{ij}=\frac{w_{ij}}{d_i^{\mathrm{out}}} \qquad (2)$$

with the dangling convention below. If $r$ is a column vector of occupancy
probabilities, one step of the walk is $P^\top r$: the mass at $j$ is the sum
over in-neighbours $i$ of $r_iP_{ij}$. Adding the teleport term gives

$$r'=\alpha P^\top r+(1-\alpha)v \qquad (3)$$

At a fixed point $r'=r$, so

$$(I-\alpha P^\top)r=(1-\alpha)v \qquad (4)$$

The matrix is invertible because $\lVert\alpha P^\top\rVert_1=\alpha<1$ in the
induced 1-norm (every column of $P^\top$ sums to 1), so the Neumann series
converges:

$$r=(1-\alpha)\sum_{k\ge0}\alpha^k(P^\top)^k v \qquad (5)$$

Read (5) as a mixture over walk length: with probability $(1-\alpha)\alpha^k$
the surfer takes exactly $k$ link steps before teleporting, and the $k$-th term
is the distribution after those steps. Summing (3) at the fixed point gives
$\mathbf{1}^\top r=1$ whenever $P$ is row-stochastic, so the solution is a
probability vector.

### Why the iteration converges

Let $e_k=r_k-r^*$. Subtracting (3) at the fixed point gives
$e_{k+1}=\alpha P^\top e_k$, hence

$$\lVert e_k\rVert_1\le\alpha^k\lVert e_0\rVert_1 \qquad (6)$$

because $\lVert P^\top x\rVert_1\le\lVert x\rVert_1$. The bound is attained
whenever $P^\top$ has an eigenvalue of magnitude 1 other than 1 — a directed
cycle, or the hub's $-1$ mode. The hub's eigenvalues are $1,-1,0,0,0,0$, so after
the zero modes die the error is exactly $C\alpha^k$; the demo's ten-step ratio is
0.1968744043, which is $0.85^{10}$ to ten digits. Periodic graphs oscillate on
the way down, but the envelope is still $\alpha^k$.

### The Google matrix

Materialise the iteration as one matrix:

$$G=\alpha P^\top+(1-\alpha)v\mathbf{1}^\top \qquad (7)$$

Then $r=Gr$. $G$ is column-stochastic:
$\mathbf{1}^\top G=\alpha\mathbf{1}^\top+(1-\alpha)\mathbf{1}^\top
=\mathbf{1}^\top$. Its eigenvalues are 1, with eigenvector $r^*$, and
$\alpha\lambda_i(P^\top)$ for every eigenvalue $\lambda_i\ne1$. The proof is one
line: if $P^\top u=\lambda u$ with $\lambda\ne1$, then $\mathbf{1}^\top u=0$
(eigenvectors for $\lambda\ne1$ are orthogonal to the left eigenvector
$\mathbf{1}$), so $Gu=\alpha\lambda u$. If $P^\top$ has a repeated eigenvalue 1 —
one per recurrent class — the extra sum-zero directions become $\alpha$.

The teleport term therefore collapses the eigenvalue-1 eigenspace to a single
stationary vector, even when $P$ is reducible. On the subspace orthogonal to
$\mathbf{1}$, $G$ is just $\alpha P^\top$, so the spectral gap of $G$ is
$1-\alpha\lvert\lambda_2\rvert$ and the asymptotic convergence rate is
$\alpha\lvert\lambda_2\rvert\le\alpha$. That is the quantitative version of
"teleport makes the chain irreducible and aperiodic": if $v$ has full support,
the chain is irreducible, and the self-loop created by the teleport makes it
aperiodic.

### Closed forms

**Hub.** Nodes 0 through 5, with 0 pointing at each leaf and each leaf pointing
back. By symmetry the five leaves share a score $l$. The balance equations are

$$r_0=5\alpha l+\frac{1-\alpha}{6} \qquad (8)$$

$$l=\frac{\alpha r_0}{5}+\frac{1-\alpha}{6} \qquad (9)$$

Substituting (9) into (8) gives

$$r_0=\frac{1+5\alpha}{6(1+\alpha)},\qquad l=\frac{1-r_0}{5} \qquad (10)$$

At $\alpha=0.85$ this is 0.472973 and 0.105405, and the demo matches to
$2\times10^{-13}$. At $\alpha\to1$ the hub takes half the mass and each leaf a
tenth.

**Directed path with a seed.** The nodes are $0\to1\to\cdots\to n-1$, node $n-1$
is dangling, and $v=e_0$. The dangling node sends all its mass to 0, so the
balance equations are $r_0=\alpha r_{n-1}+1-\alpha$ and $r_k=\alpha r_{k-1}$ for
$k\ge1$. Hence $r_k=\alpha^k r_0$ and $r_0=\alpha^n r_0+1-\alpha$, which gives

$$r_k=\alpha^k\,\frac{1-\alpha}{1-\alpha^n},\qquad k=0,\dots,n-1 \qquad (11)$$

The seed's own score is $r_0=(1-\alpha)/(1-\alpha^n)>1-\alpha$, and the scores
decrease geometrically along the path. At $n=5$, $\alpha=0.85$: 0.269641,
0.229195, 0.194816, 0.165593, 0.140754.

**Weighted fork.** Node 0 sends to 1 with weight 1 and to 2 with weight 3, and
both leaves return to 0. Thus $P_{01}=1/4$ and $P_{02}=3/4$, so
$r_1=\alpha r_0/4+(1-\alpha)/3$ and
$r_2=3\alpha r_0/4+(1-\alpha)/3$. At the fixed point $r_0=r_1+r_2$, which solves
to

$$r_0=\frac{1+2\alpha}{3(1+\alpha)} \qquad (12)$$

At $\alpha=0.85$: $r_0=0.486486$, $r_1=0.153378$, $r_2=0.360135$. The 3:1 edge
weight becomes a 2.35:1 score ratio, not 3:1, because both leaves return all
their mass to the same hub.

### Linearity and topic mixing

If $v=\theta v_1+(1-\theta)v_2$, then by (4)

$$r=\theta r_1+(1-\theta)r_2 \qquad (13)$$

where $r_i$ solves the system with $v_i$. This is exact for any real $\theta$,
not just convex combinations, because the map $v\mapsto r$ is linear. The demo
checks a 0.3/0.7 mix against a direct solve to $4\times10^{-14}$, and checks that
a 50/50 mix of two cluster teleports equals ordinary PageRank — their average is
uniform.

### Dangling nodes

Let $D$ be the set of nodes with no outgoing edge. If their rows of $P$ are left
at zero, one step loses

$$\text{lost}=\alpha\sum_{i\in D}r_i \qquad (14)$$

of the mass, because the dangling rows contribute nothing to $P^\top r$. The
repair is to replace each dangling row by $v$: at a dangling node the surfer
always teleports, so the row is a probability distribution and $P$ stays
stochastic. The demo's three-node path loses 0.283333 in one step from uniform,
which is exactly $\alpha/3$, and the repaired step keeps 1.000000. The repaired
step equals the leaky step plus $\alpha r_Dv$.

## Code walkthrough

The class is a small state machine. The constructor validates the graph and the
variant's teleport data, `transition` builds $P$, `solve` is the exact reference,
`_matfree` and `_explicit` are the two iterations, `fit` dispatches and stores,
and `combine` mixes topics. The variant branch is the only place where the five
variants diverge at construction:

```python
        if variant == "personalized":
            if teleport is None:
                raise ValueError("personalized needs a teleport vector")
            self.teleport = self._distribution(teleport, "teleport")
        elif variant == "topic_sensitive":
            if topics is None:
                raise ValueError("topic_sensitive needs a topics matrix")
            t = np.asarray(topics, dtype=float)
            if t.ndim != 2 or t.shape[1] != self.n:
                raise ValueError(f"topics must have shape (k, {self.n})")
            if t.shape[0] < 2:
                raise ValueError("topic_sensitive needs at least two topics")
            self.topics = np.stack([self._distribution(row, "topic row")
                                    for row in t])
```

`_distribution` normalises, so a teleport vector need not sum to 1, and it
rejects negative mass. Topic rows are normalised one at a time, then stacked;
`fit` will solve each row and `combine` will mix the results.

The transition matrix is where the dangling convention lives:

```python
        a = self.adjacency()
        out = a.sum(axis=1)
        p = np.zeros_like(a)
        live = out > 0.0
        p[live] = a[live] / out[live, None]
        if fix_dangling:
            p[~live] = self._vector(teleport)
        return p
```

`out` is the weighted out-degree. The boolean `live` is the whole fix: rows with
positive out-degree are normalised by broadcasting, rows with zero out-degree are
overwritten by $v$. `fix_dangling=False` exists so the demo can show the leak;
production code should leave it on.

The Google matrix is one broadcast, and the direct solve is (4) verbatim:

```python
        v = self._vector(teleport)
        p = self.transition(v, fix_dangling)
        return self.alpha * p.T + (1.0 - self.alpha) * v[:, None]
```

```python
        v = self._vector(teleport)
        p = self.transition(v)
        return np.linalg.solve(np.eye(self.n) - self.alpha * p.T,
                               (1.0 - self.alpha) * v)
```

`v[:, None]` is the $n\times1$ column, so the second term broadcasts across every
column of $\alpha P^\top$; that is the $v\mathbf{1}^\top$ of (7). The solve is
$O(n^3)$ and is only the reference; the algorithm is the iteration. Having both
is what makes the convergence assertions exact rather than self-referential.

The matfree loop takes the transpose once, outside the loop:

```python
        pt = self.transition(v).T
        r = v.copy()
        history = []
        for step in range(1, self.max_iter + 1):
            new = self.alpha * (pt @ r) + (1.0 - self.alpha) * v
            history.append(float(np.abs(new - r).sum()))
            r = new
            if history[-1] < self.tol:
                return r, step, history
        raise RuntimeError(f"no convergence in {self.max_iter} iterations")
```

The convergence test is the L1 change between successive iterates, not the
distance to the unknown fixed point; for a contraction the two differ by at most
$1/(1-\alpha)$. `history` is returned so the demo can inspect the contraction
ratio, and `sweep` exposes the same loop with a fixed budget:

```python
        v = self._vector(teleport)
        pt = self.transition(v).T
        r = v.copy()
        for _ in range(int(steps)):
            r = self.alpha * (pt @ r) + (1.0 - self.alpha) * v
        return r
```

`fit` is one loop over one or $k$ teleport vectors, and `combine` is the
matrix-vector product of (13):

```python
        vectors = (self.topics if self.variant == "topic_sensitive"
                   else [self._base_vector()])
        rows, counts, last = [], [], []
        for v in vectors:
            run = self._explicit if self.variant == "damping" else self._matfree
            r, steps, history = run(v)
            rows.append(r)
            counts.append(steps)
            last = history
        self.vector = rows[0] if len(rows) == 1 else np.stack(rows)
        self.iterations = max(counts)
        self.history = last
        return self.vector
```

```python
        if self.variant != "topic_sensitive" or self.vector is None:
            raise RuntimeError("combine needs a fitted topic_sensitive model")
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(self.vector),):
            raise ValueError(f"weights must have length {len(self.vector)}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or w.sum() <= 0.0:
            raise ValueError("weights must be non-negative with positive sum")
        return (w / w.sum()) @ self.vector
```

`damping` is the only variant that takes the `_explicit` branch; the other four
are matfree. For a single vector the fitted shape is $(n,)$, for topics it is
$(k,n)$. `iterations` is the worst count over topics, which is the number a user
actually waits for. `combine` normalises the weights, so `[1, 1]` and `[0.5,
0.5]` are the same mix, and it rejects negative weights so the result stays a
probability vector.

## Complexity

With $n$ nodes, $m$ edges and $k$ topics, in dense storage:

| Operation | Time | Memory |
|:--|:--|:--|
| build $P$ | $O(n^2+m)$ | $O(n^2)$ |
| one matfree step | $O(n^2)$ dense, $O(m)$ sparse | $O(n^2)$ here |
| direct solve | $O(n^3)$ | $O(n^2)$ |
| explicit $G$ | $O(n^2)$ | $O(n^2)$ |
| topic-sensitive | $k$ times the single-vector cost | $O(kn)$ scores |
| steps to tolerance | $O(\log(1/\mathrm{tol})/\log(1/\alpha))$ | — |

The dense $n\times n$ matrix is the cost of this implementation, not of the
algorithm. A production PageRank multiplies by the sparse adjacency in $O(m)$ and
never materialises $P$ or $G$. The iteration count is the real currency: at
$\alpha=0.85$ and tolerance $10^{-12}$ the hub needs 172 steps, at $\alpha=0.99$
it needs 2779, a factor of 16 for a damping change of 0.14. The $1/(1-\alpha)$
horizon explains it: 6.7 steps versus 100.

## Failure modes

**Dangling nodes leak mass.** If their rows are left at zero, the scores sum to
less than 1 and the missing mass is $\alpha$ times the dangling occupancy.
Diagnose with `r.sum()` and `transition(fix_dangling=False).sum(axis=1)`. Repair
by replacing the dangling rows with $v$.

**$\alpha=1$ is not PageRank.** The system $I-P^\top$ is singular for a
reducible graph, the stationary distribution is not unique, and the iteration
does not contract. The constructor refuses $\alpha=1$. Use $\alpha\le0.99$ and a
direct solve if you need the limit.

**Periodic graphs oscillate.** A directed cycle has $P^\top$ eigenvalues on the
unit circle, so the error alternates sign and the iterate is not monotone even
though its norm decays. The uniform cycle is the extreme case: every variant
returns $1/5$ after one step, so there is nothing to see. The hub's $-1$ mode
shows the oscillation with a clean $\alpha^k$ envelope.

**The teleport support is the reachable set.** With $\alpha<1$, every node
reachable from the support of $v$ gets positive mass; nodes outside it can still
be zero. That is a feature for personalised search — far nodes are irrelevant —
and a bug if you expected a global ranking. Check the support of $r$ against the
graph's reachable set.

**Weights are relative.** Scaling all weights by a constant leaves $P$ unchanged,
and a zero or negative weight is rejected. A weight of $10^{-12}$ is effectively
an absent edge, but the graph still has the edge, so the node is not dangling.

**Duplicate edges.** The constructor rejects them. Parallel edges should be
merged into one weighted edge; keeping both would silently double the transition
probability and change the stationary distribution.

**Self-loops are legal.** Unlike `graph_basics`, this atom allows $i\to i$. A
self-loop counts as an outgoing edge, so the node is not dangling, and it can
make a periodic chain aperiodic. The topic graph uses 2-cycles for that reason.

**A small budget raises.** `max_iter` that is too small raises `RuntimeError`
rather than returning a half-converged vector. That is deliberate: a silent short
answer is worse than an exception. The refusal list includes a one-step budget on
a two-node graph.

**Ranking ties are arbitrary.** The hub's five leaves have identical scores;
`rank` uses a stable sort, so the order is deterministic but carries no meaning.
Do not read importance into the order within a tie.

**Dense memory does not scale.** $O(n^2)$ at $n=10^6$ is 8 TB. The algorithm is
sparse; this implementation is not.

## Applications

- **Web search.** The original PageRank scores pages by the stationary
  probability of the link graph; the teleport term is the "random jump" that
  keeps spiders and dead ends from trapping the surfer.
- **Personalised search and recommendation.** Put $v$ on a user's history or a
  seed item and the scores measure proximity in the graph. This is the same
  primitive as a random walk with restart.
- **Topic-sensitive ranking.** Precompute one vector per topic and mix them at
  query time; Haveliwala's paper is the canonical reference.
- **Trust and spam.** TrustRank teleports to a curated set of trusted pages, so
  mass that only reaches a spam farm through dubious links stays small.
- **Local graph clustering.** Push and round a personalised PageRank vector to
  find a good cut around a seed in time proportional to the cut, not the graph.
- **Graph embeddings and GNNs.** Personalised PageRank vectors are node features,
  and APPNP/PPRGo use the same propagation as a fixed-point layer.
- **Citation and social networks.** Paper ranks, follower ranks, and
  influence scores are PageRank with different teleport vectors and weights.
- **Biological networks.** Seed a disease gene and rank the rest of the
  interactome by proximity; the teleport vector is the prior.
- **NLP.** TextRank runs the same walk on a sentence-similarity graph and reads
  the stationary scores as sentence importance.

The trap is treating a personalised score as a global importance measure. It is
a proximity score, and it depends on the seed and on $\alpha$. Two papers with
the same global rank can have very different personalised ranks, which is the
point of the variant, not a bug.

## References

- Brin & Page, *The anatomy of a large-scale hypertextual web search engine*,
  Computer Networks, 1998.
- Page, Brin, Motwani & Winograd, *The PageRank citation ranking: bringing order
  to the web*, Stanford Technical Report, 1999.
- Haveliwala, *Topic-sensitive PageRank*, WWW, 2002.
- Jeh & Widom, *Scaling personalized web search*, WWW, 2003.
- Boldi, Santini & Vigna, *PageRank as a function of the damping factor*, WWW,
  2005.
- Andersen, Chung & Lang, *Local graph partitioning using PageRank vectors*,
  FOCS, 2006.
- Langville & Meyer, *Google's PageRank and Beyond: The Science of Search Engine
  Rankings*, Princeton University Press, 2006.
- Berkhin, *A survey on PageRank computing*, Internet Mathematics, 2005.
- Gleich, *PageRank beyond the web*, SIAM Review, 2015.
