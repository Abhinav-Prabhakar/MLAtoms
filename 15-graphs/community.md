# Community detection — modularity, Leiden, Infomap and label propagation

Community detection partitions a graph into groups that are denser inside than
between. Unlike clustering on feature vectors, there is no coordinate system:
the graph is the only input, and "dense" is defined relative to a null model
that preserves the degrees. Modularity makes that null model explicit: the
expected weight of an edge between $i$ and $j$ is $d_id_j/2m$, and a good
community is a set of nodes whose internal weight exceeds the expectation.

This atom keeps six answers to the same question. `louvain` maximises
modularity by greedy local moves and aggregation. `leiden` adds a refinement
step that splits badly connected communities. `girvan_newman` is divisive: it
removes the edge that the most shortest paths cross. `label_propagation` is
asynchronous plurality voting among neighbours. `infomap` minimises the
description length of a random walk. `modularity` is Newman's greedy merge.

The demo checks closed forms on a two-clique graph ($Q=19/42$), a ring of four
cliques ($Q=17/28$), a weighted path, the resolution crossover, the betweenness
of a tree, and the map equation of a two-node graph. It then compares all six
variants on the Zachary karate club, where the ground-truth split is known and
maximum modularity is not the truth.

## Intuition

Start with the picture the whole atom is built around: two dense cliques joined
by a single bridge.

```text
   ┌─ community 1 ─┐              ┌─ community 2 ─┐
   │  ●─●─●─●      │              │  ●─●─●─●      │
   │  │×│×│×│      │─── bridge ───│  │×│×│×│      │
   │  ●─●─●─●      │              │  ●─●─●─●      │
   └───────────────┘              └───────────────┘
```

Cut the bridge and you have the answer. The hard part is defining what makes a
cut good when the graph has no obvious bottleneck. Modularity compares the
weight inside each group with the weight you would expect if the edges were
rewired at random while keeping every degree fixed. Inside a clique the actual
weight is far above the expectation; across the bridge it is far below. The
partition that maximises the excess is the community structure.

The null model is the configuration model. Node $i$ has degree $d_i$, and a
stub from $i$ meets a stub from $j$ with probability proportional to $d_j$.
The expected weight between $i$ and $j$ is therefore $d_id_j/2m$, where $m$ is
the total edge weight. High-degree nodes dominate the score: their null weight
is large, so they need proportionally more internal weight to look surprising.
It is also why modularity has a resolution limit, discussed below.

A second view is the random walk. Drop a token on a node and let it step to a
neighbour with probability proportional to the edge weight. In a good
community the walk stays inside for a long time, because most edges lead back
in. Infomap turns this into a compression problem: design a two-level code for
the walk, one codebook for communities and one for nodes inside each
community, and minimise the description length. Louvain's aggregation is the
same idea in a different dress: collapse each community to a supernode and
repeat, which is a coarse-graining of the walk.

A third view is betweenness. The bridge in the picture lies on every shortest
path from the left clique to the right one. Remove the edge with the largest
betweenness, recompute, repeat: the graph falls apart at its bottlenecks.
Girvan-Newman is that divisive procedure. It is slower than Louvain but it
produces a whole dendrogram, and it needs no objective function.

A fourth view is contagion. Give every node its own label, then let each node
adopt the most common label among its neighbours. Dense groups reach a
consensus quickly; the labels stop at the bridges. Label propagation is the
cheapest of the six, and the least stable: ties and sweep order decide the
outcome, and a single label can take over the whole graph.

Finally, resolution. Modularity's null model has a built-in scale. At
$\gamma=1$ the two cliques are separate. Lower $\gamma$ makes the null term
cheaper and merges them; higher $\gamma$ makes small groups look surprising and
splits them further. On the two-clique graph the split beats the single
community exactly when $\gamma>2/21$, as the derivation shows. The resolution
is a lens, not a property of the data.

## Variants

| Variant | Objective | Search | Structure |
|:--|:--|:--|:--|
| `louvain` | modularity | local moves, aggregation | hierarchy |
| `leiden` | modularity | Louvain plus refinement | partition |
| `girvan_newman` | edge betweenness | remove max, keep best $Q$ | dendrogram |
| `label_propagation` | none | plurality voting | partition |
| `infomap` | map equation | greedy module moves | partition |
| `modularity` | modularity | greedy pair merges | dendrogram |

**`louvain`** is the default. Each node starts in its own community; nodes are
visited in random order and moved to the neighbouring community with the
largest positive modularity gain. When no move helps, each community is
collapsed to a weighted supernode and the process repeats. On the two-clique
graph it finds $Q=19/42$ and two communities, and on the ring of four $K_4$s it
finds $Q=17/28$ and four. On the karate club it reaches $Q=0.416749$ with four
communities at seed 3, against $Q=0.358892$ for the historical two-faction
split.

**`leiden`** keeps Louvain's local moving but refines the final partition:
inside each community it runs the same local-moving step on the induced
subgraph, then accepts the refinement if modularity does not decrease. On the
demo's eight-node graph the refinement step applied to the single-community
partition recovers the two $K_4$s and raises $Q$ from $0$ to
$11/26=0.423077$. The refinement is what turns "connected" into "well
connected": a community held together by one internal edge can be split
without hurting the objective.

**`girvan_newman`** computes edge betweenness with Brandes' algorithm, removes
the edge with the largest value, and records the connected components after
each removal. It keeps the partition with the best modularity seen. On a path
of four nodes the middle edge has betweenness $4$ and the outer edges $3$; on
a star every edge has $3$. On the two-clique graph the bridge has betweenness
$25$ and is removed first. On the karate club it settles on three communities
with $Q=0.364809$.

**`label_propagation`** gives every node a unique label and sweeps in random
order. A node adopts a label with the largest total weight among its
neighbours; ties are broken uniformly at random. It reaches a local plurality
fixed point, which the demo verifies node by node. It recovers both planted
fixtures exactly, but on the karate club seed 0 collapses to a single
community ($Q=0$); seed 3 finds the two-faction split with $Q=0.358892$ and
NMI $0.837$. The instability is the method, not a bug.

**`infomap`** minimises the two-level map equation. It starts from singletons
and moves a node to a neighbouring module whenever the description length
falls. On two nodes in one community the length is $1$ bit; with each node in
its own module it is $3$ bits. On the two-clique graph the split partition
costs $2.642755$ bits, one community costs $3.315668$, and singletons cost
$5.315668$. On the karate club it prefers seven small modules, because the map
equation rewards a short code rather than a large modularity.

**`modularity`** is Newman's greedy merge. It starts from singletons and
repeatedly joins the pair with the largest positive modularity gain, recording
the best partition along the way. It is the easiest of the six to state and
slower than Louvain, but it produces a full dendrogram. On both planted
fixtures it recovers the exact partition, and on the karate club it gives
$Q=0.396861$ with four communities.

## Derivation

### Modularity as a null-model excess

Let $A$ be the symmetric weighted adjacency, $d_i=\sum_jA_{ij}$ the weighted
degree, and $m=\frac12\sum_{ij}A_{ij}$ the total edge weight. The
configuration model keeps the degree sequence and randomises the edges, so the
expected weight between $i$ and $j$ is $d_id_j/2m$. Modularity sums the excess
over pairs that share a community:

$$Q=\frac{1}{2m}\sum_{i,j}\left(A_{ij}
-\gamma\frac{d_id_j}{2m}\right)\delta(c_i,c_j) \qquad (1)$$

The resolution $\gamma$ scales the null term. Writing $e_c$ for the internal
weight of community $c$ (each edge counted once) and
$\Sigma_c=\sum_{i\in c}d_i$,

$$Q=\sum_c\left[\frac{e_c}{m}
-\gamma\left(\frac{\Sigma_c}{2m}\right)^2\right] \qquad (2)$$

because $\frac{1}{2m}\sum_{i,j\in c}A_{ij}=e_c/m$ and the null part is
$(\Sigma_c/2m)^2$. In matrix form, with $Y$ the $n\times k$ one-hot membership
matrix,

$$B=A-\gamma\frac{dd^\top}{2m},\qquad
Q=\frac{1}{2m}\mathrm{tr}(Y^\top BY) \qquad (3)$$

At $\gamma=1$, $B\mathbf{1}=d-d=0$: the constant vector is a null vector and
every row of $B$ sums to zero. That is why adding a constant to every score
does not change $Q$, and why the modularity matrix always has a zero
eigenvalue. For $\gamma\neq1$ the row sums are $(1-\gamma)d_i$, so the
null-space property is special to the default resolution.

### Two cliques and the resolution crossover

Two $K_5$s joined by one edge have $n=10$ and $m=10+10+1=21$. In the planted
split each community has $e_c=10$ and $\Sigma_c=20+1=21$, so

$$Q=2\left(\frac{10}{21}
-\gamma\left(\frac{21}{42}\right)^2\right)
=\frac{20}{21}-\frac{\gamma}{2} \qquad (4)$$

At $\gamma=1$ this is $19/42=0.452381$, the demo's value. A single community
has $e=m$ and $\Sigma=2m$, so its score is $1-\gamma$. The split beats it when

$$\frac{20}{21}-\frac{\gamma}{2}>1-\gamma
\iff \gamma>\frac{2}{21} \qquad (5)$$

Low resolution therefore favours large communities, and high resolution
favours small ones. This is the resolution limit in miniature: the null term
grows with the square of the community degree, so on a large graph a pair of
small cliques can be cheaper to merge than to keep apart. Fortunato and
Barthélemy showed that the effect persists at $\gamma=1$ for cliques whose size
grows with the graph.

The same algebra gives the gain of merging two communities $A$ and $B$:

$$\Delta Q=\frac{e_{AB}}{m}
-\gamma\frac{\Sigma_A\Sigma_B}{(2m)^2} \qquad (6)$$

Every greedy method in this atom is a way of finding a positive value of (6)
without testing all pairs.

### Louvain's local move

Move node $i$ from its community `cur` to a neighbouring community $c$. Let
$w_c$ be the weight from $i$ to $c$ (excluding any self-loop), $k_i=d_i$, and
$\Sigma_c$ the degree sum before the move. The internal weight changes by
$w_c-w_{cur}$ and the penalty changes by the difference of two squares, so

$$\Delta Q=\frac{w_c-w_{cur}}{m}
-\gamma\frac{k_i\left(\Sigma_c-\Sigma_{cur}+k_i\right)}{2m^2} \qquad (7)$$

The self-loop cancels because it belongs to $i$ in both the old and the new
community. The implementation keeps the self-loop on the diagonal of the
aggregated adjacency so that degrees stay correct, but removes it from $w$ when
it evaluates (7). A move is accepted only when the gain exceeds `tol`, so a
sweep ends at a local optimum.

After a level, each community becomes one node. With $P$ the $n\times k$
one-hot membership matrix,

$$A'=P^\top AP,\qquad d'=P^\top d \qquad (8)$$

The diagonal of $A'$ holds twice the internal weight of each community, which
is exactly what the degree bookkeeping needs. Modularity is invariant under
this coarsening, so every level starts from the previous level's $Q$ and can
only improve it. Since $Q$ is bounded above, the hierarchy converges. The
implementation also compares the result with the one-community and singleton
partitions, so it never returns a partition worse than those two.

### Label propagation

Give every node a unique label and sweep in random order. Node $i$ adopts the
label with the largest incident weight:

$$c_i\leftarrow\mathrm{argmax}_c
\sum_{j\in N(i)}w_{ij}\,\delta(c_j,c) \qquad (9)$$

Ties are broken uniformly. The update uses the labels already changed in the
current sweep, so the iteration is asynchronous. A fixed point is a partition
in which every node is at a local plurality; the demo checks that condition
directly. There is no global objective, which is why the method is fast and
why it can settle in a single giant community: once one label has a majority
at a bridge, it can sweep the other side.

### Girvan-Newman and edge betweenness

For a source $s$, let $\sigma_{sv}$ be the number of shortest paths from $s$ to
$v$ and $\delta_s(v)$ the dependency of $s$ on $v$. Brandes' recurrence is

$$\delta_s(v)=\sum_{w:\,v\in\mathrm{pred}(w)}
\frac{\sigma_{sv}}{\sigma_{sw}}\left(1+\delta_s(w)\right) \qquad (10)$$

and the betweenness of edge $(v,w)$ is the sum of
$\sigma_{sv}(1+\delta_s(w))/\sigma_{sw}$ over sources, halved for an
undirected graph. The implementation uses Dijkstra with edge length $1/w$, so
a strong similarity is a short edge. On a tree, removing an edge splits the
graph into components of size $a$ and $b$, and every unordered pair across the
cut uses that edge:

$$B(e)=ab \qquad (11)$$

For the path $0-1-2-3$ the middle edge has $2\cdot2=4$ and the outer edges
$1\cdot3=3$; for a star every edge has $1\cdot3=3$. Girvan-Newman removes the
largest edge, recomputes all betweenness values, and records the components
after each removal. It keeps the partition with the best modularity, not the
first split.

### Infomap and the map equation

A random walk on the graph visits node $i$ with rate $p_i=d_i/2m$. Partition
the nodes into modules. The two-level code pays $q_c$ bits per step to leave
module $c$, where

$$q_c=\frac{1}{2m}\sum_{i\in c,\,j\notin c}A_{ij},
\qquad q=\sum_c q_c \qquad (12)$$

and the total visit rate of module $c$, including exits, is $q_c+p_c$ with
$p_c=\sum_{i\in c}p_i$. The description length is

$$L=qH(Q)+\sum_c(q_c+p_c)H(P_c) \qquad (13)$$

where $H$ is the Shannon entropy in bits, $Q$ is the distribution of exit
rates and $P_c$ the distribution of visits inside module $c$. For two nodes
joined by one edge, one community gives $L=H(1/2,1/2)=1$ bit; two singleton
modules give $q=1$, $H(Q)=1$ and two module terms of $1$ bit each, so
$L=3$ bits. The demo's two-clique values, $2.642755<3.315668<5.315668$, are the
same comparison on a larger graph: the planted split has the shortest code.

### Leiden refinement

Louvain can return a community that is connected but only barely: two dense
pieces held together by one edge. Leiden refines each community by running the
local-moving step on its induced subgraph, starting from singletons, and then
keeps the refinement when modularity does not decrease. On the demo's
eight-node graph the coarse partition is one community with $Q=0$; refinement
splits it into the two $K_4$s and reaches $Q=11/26=0.423077$. The full Leiden
algorithm refines at every level and re-aggregates; this atom refines the final
partition, which is the part that matters for the guarantee and keeps the code
readable.

### Comparing partitions

The demo uses normalised mutual information,

$$\mathrm{NMI}(X,Y)=\frac{2I(X;Y)}{H(X)+H(Y)},
\qquad I=\sum_{x,y}p_{xy}\log\frac{p_{xy}}{p_xp_y} \qquad (14)$$

which is $1$ for identical partitions, $0$ for independent ones, and invariant
to renaming the labels. It is a measure of agreement, not of correctness: a
partition can have high NMI with the truth and still be the wrong answer for a
downstream task.

### A weighted closed form

For the path $0-1-2-3$ with weights $1,2,3$, the degrees are $(1,3,5,3)$ and
$m=6$. The singleton partition scores

$$Q=-\left[\left(\frac{1}{12}\right)^2+\left(\frac{3}{12}\right)^2
+\left(\frac{5}{12}\right)^2+\left(\frac{3}{12}\right)^2\right]
=-\frac{11}{36} \qquad (15)$$

and the split $\{0,1\},\{2,3\}$ scores

$$Q=\frac16-\left(\frac{4}{12}\right)^2
+\frac36-\left(\frac{8}{12}\right)^2=\frac19 \qquad (16)$$

The demo checks both against the implementation. The weighted case matters
because every formula above uses degrees, not node counts: a high-degree node
carries more null weight and needs stronger evidence to justify its community.

## Code walkthrough

The class owns one graph and one algorithm choice. `fit` dispatches on
`variant`, every solver returns an integer label vector, and `modularity`,
`communities`, `connected`, `edge_betweenness` and `map_equation` are shared
diagnostics. The graph is stored as an edge list and rebuilt as a dense
adjacency on demand, which keeps the code short at the cost of $O(n^2)$ memory.

Modularity is the loop of (2). For each community it sums the block of the
adjacency, divides by $m$, and subtracts the squared degree share:

```python
        for c in range(int(y.max()) + 1):
            nodes = np.flatnonzero(y == c)
            if nodes.size == 0:
                continue
            internal = 0.5 * float(a[np.ix_(nodes, nodes)].sum())
            deg = float(d[nodes].sum())
            q += internal / m - self.resolution * (deg / (2.0 * m)) ** 2
        return float(q)
```

The `0.5` is there because `a[np.ix_(nodes, nodes)]` counts each internal edge
twice, while $e_c$ counts it once. The empty-community guard matters because
Louvain's canonicalisation can leave gaps in the label range.

Louvain's inner loop is (7). The row of the adjacency is copied, the self-loop
is zeroed, and `np.add.at` accumulates the weight from $i$ to every community
in one pass:

```python
            for i in order:
                cur = int(labels[i])
                row = a[i].copy()
                row[i] = 0.0
                w = np.zeros(n_com)
                np.add.at(w, labels, row)
                best = cur
                best_gain = 0.0
                for c in range(n_com):
                    if c == cur or tot[c] <= 0.0 or w[c] <= 0.0:
                        continue
                    gain = ((w[c] - w[cur]) / m
                            - self.resolution * d[i]
                            * (tot[c] - tot[cur] + d[i])
                            / (2.0 * m * m))
                    if gain > best_gain + self.tol:
                        best_gain = gain
                        best = c
```

The `w[c] <= 0.0` test is not just an optimisation: a move to a community with
no edge would be a disconnected jump, which Louvain's connectivity argument
does not allow. The `+ d[i]` in the penalty is the correction for removing $i$
from its old community before adding it to the new one.

Aggregation is the one-hot product of (8). It takes five lines and no loops:

```python
    def _aggregate(self, a, labels) -> tuple:
        k = int(labels.max()) + 1
        p = np.zeros((len(labels), k))
        p[np.arange(len(labels)), labels] = 1.0
        new_a = p.T @ a @ p
        return new_a, new_a.sum(axis=1)
```

`new_a` keeps the internal weight on the diagonal, so the row sums are the
community degrees. Dropping the diagonal would under-count every community's
degree and make the next level's gains wrong.

Label propagation is (9). The counts are accumulated with the edge weights, and
the tie set is sampled uniformly:

```python
                neigh = np.flatnonzero(a[i] > 0.0)
                if neigh.size == 0:
                    continue
                counts: dict = {}
                for j in neigh:
                    lab = int(labels[j])
                    counts[lab] = counts.get(lab, 0.0) + a[i, j]
                top = max(counts.values())
                tied = [c for c, v in counts.items() if v >= top - 1e-12]
                best = int(tied[rng.integers(len(tied))])
                if best != labels[i]:
                    labels[i] = best
                    changed = True
```

The random tie-break is essential. With a deterministic smallest-label rule the
karate club collapses to one community at every seed, because the smallest
label wins every tie and then sweeps the graph.

The map equation is (13). The exit rate `q_c` is the weight leaving the
community divided by $2m$, and the visit rate is the degree share:

```python
        q = float(q_c.sum())
        total = q_c + p_c
        h_q = 0.0
        if q > 0.0:
            nz = q_c > 0.0
            h_q = -float(np.sum((q_c[nz] / q) * np.log2(q_c[nz] / q)))
        h_p = 0.0
        for c in range(k):
            if total[c] <= 0.0:
                continue
            nodes = np.flatnonzero(y == c)
            terms = []
            if q_c[c] > 0.0:
                terms.append((q_c[c] / total[c]) * np.log2(q_c[c] / total[c]))
            pn = p[nodes]
            pn = pn[pn > 0.0]
            terms.extend((pn / total[c]) * np.log2(pn / total[c]))
            h_p -= float(np.sum(terms)) * total[c]
        return float(q * h_q + h_p)
```

`total` is $q_c+p_c$, the rate at which the code visits module $c$ including
exits, and `h_p` is the weighted sum of the per-module entropies. The `q > 0`
guard covers the one-community partition, where there are no exits.

Brandes' accumulation is (10). The dependency flows backward along the
predecessor lists, and the contribution is charged to the edge, not the node:

```python
            delta = np.zeros(n)
            for u in reversed(order):
                for v in pred[u]:
                    c = sigma[v] / sigma[u] * (1.0 + delta[u])
                    delta[v] += c
                    key = (min(u, v), max(u, v))
                    bc[index[key]] += c
        return 0.5 * bc
```

The final `0.5` converts ordered pairs to unordered ones. `index` maps each
canonical pair to its position, which is why the public method returns a
vector aligned with `edges`.

Girvan-Newman removes the maximum, recomputes, and keeps the best partition
seen rather than stopping at the first split:

```python
        while edges:
            bc = self.edge_betweenness(a, edges)
            order = sorted(range(len(edges)),
                           key=lambda k: (-round(float(bc[k]), 12),
                                          edges[k][0], edges[k][1]))
            i, j = edges.pop(order[0])
            a[i, j] = a[j, i] = 0.0
            labels = self._components_labels(a)
            q = self.modularity(labels)
            if q > best_q + self.tol:
                best_q = q
                best = labels
        return self._canonical(best)
```

The `round(..., 12)` and the lexicographic tie-break make the removal order
deterministic when several edges have equal betweenness. The best-$Q$ rule is
why the karate run returns three communities instead of the historical two:
the first two-way cut scores $0.349030$, and the three-way split reaches
$0.364809$.

Leiden's refinement runs the same local-moving routine on the induced
subgraph, then renumbers the sub-labels into the global label space:

```python
            sub = a[np.ix_(nodes, nodes)]
            sub_labels = self._local_moving(sub, d[nodes], m,
                                            np.arange(nodes.size), rng)
            refined[nodes] = sub_labels + offset
            offset += int(sub_labels.max()) + 1
```

The `d[nodes]` are the full-graph degrees, not the induced degrees, because
the restricted objective still uses the global null model. The `offset` keeps
the refined communities of different parents disjoint.

The dispatch is the only place the variant name is read:

```python
        if self.variant == "louvain":
            labels = self.louvain()
        elif self.variant == "leiden":
            labels = self.leiden()
        elif self.variant == "girvan_newman":
            labels = self.girvan_newman()
        elif self.variant == "label_propagation":
            labels = self.label_propagation()
        elif self.variant == "infomap":
            labels = self.infomap()
        else:
            labels = self.greedy_modularity()
        self.labels = self._canonical(labels)
        return self
```

`_canonical` renumbers the labels by first appearance, so `communities()`
returns them in node order and two runs with the same seed compare equal
without a matching step.

## Complexity

With $n$ nodes, $m$ edges, $c$ communities, $s$ sweeps and dense adjacency
storage:

| Operation | Time | Memory |
|:--|:--|:--|
| adjacency | $O(n^2)$ | $O(n^2)$ |
| modularity | $O(n^2)$ | $O(n^2)$ |
| Louvain level | $O(n^2s+n^2c)$ | $O(n^2)$ |
| greedy merge | $O(n^3)$ | $O(n^2)$ |
| label propagation | $O(ms)$ | $O(n^2)$ |
| Girvan-Newman | $O(nm^2)$ | $O(n^2)$ |
| Infomap sweep | $O(n^2m)$ | $O(n^2)$ |
| Leiden | Louvain plus refinement | $O(n^2)$ |

The dense adjacency is the memory bottleneck. Every algorithm here is sparse in
principle: Louvain's local move touches one row, label propagation touches one
neighbourhood, and Brandes' pass is $O(m)$ per source with adjacency lists. A
sparse implementation would store $O(m)$, run Louvain in $O(m)$ per sweep, and
run label propagation in $O(m)$ per sweep. The largest fixture in the demo has
34 nodes and 78 edges, so the dense products are small and the checks are
dominated by the six variant sweeps.

The iteration counts matter more than the asymptotic constants. Louvain needs
two or three levels on the demo graphs, and the aggregation step shrinks the
graph geometrically. Girvan-Newman is the outlier: it recomputes all
betweenness values after every removal, so it is the wrong tool above a few
thousand edges. Infomap's cost is dominated by evaluating the map equation for
each candidate move; a production implementation updates the entropies
incrementally instead of recomputing them.

## Failure modes

**The resolution limit.** Modularity at $\gamma=1$ prefers partitions at a
particular scale. On the karate club the historical two-faction split scores
$Q=0.358892$, while Louvain's four-community partition scores $Q=0.416749$.
Higher modularity is not the same as the ground truth. Tune $\gamma$ on a
downstream task or report a range of resolutions, not a single answer.

**Louvain's seed variance.** The greedy order changes the local optimum. On
the karate club, seeds $0$ through $5$ give $Q$ values $0.393409$,
$0.415598$, $0.415598$, $0.416749$, $0.416749$, $0.416749$, all with four
communities. Run several seeds and keep the best, or use Leiden and a
refinement step. A single run is not a result.

**Louvain cannot split.** The local move only merges, so a partition that is
locally stable but globally poor is a trap. On the two-clique graph at
$\gamma=2.5$ the singleton partition scores higher than the split, but every
within-clique merge is positive, so Louvain stops at the split and never
reaches the singletons. The fallback to the best trivial partition catches the
worst cases, not this one.

**Label propagation collapse.** A single label can sweep the whole graph. On
the karate club seed 0 returns one community with $Q=0$; seed 3 returns the
two-faction split with $Q=0.358892$ and NMI $0.837$. Random tie-breaking helps
but does not guarantee a good basin. Run it several times and score the
results, or use it only as a seed for a modularity method.

**Girvan-Newman is slow and tie-sensitive.** Each removal costs a full
betweenness pass. Equal betweenness values are common in symmetric graphs, and
the lexicographic tie-break is a choice, not a property of the data. The
best-$Q$ rule can also return a partition that is finer than the obvious cut:
on the karate club it returns three communities, not two.

**Infomap optimises a different objective.** The map equation rewards a short
code for a random walk, not a large modularity. On the karate club it returns
seven modules with $Q=0.366453$, because seven small modules compress the walk
better than four large ones. Do not compare its output to modularity numbers as
if they measured the same thing.

**The Leiden simplification.** This atom refines the final partition only. The
full algorithm refines at every level and re-aggregates, which gives a stronger
guarantee of well-connected communities. The demo's refinement check is a
demonstration of the step, not a proof of the full algorithm's guarantee.

**Isolated nodes and disconnected graphs.** An isolated node has degree zero,
so its null term is zero and its visit rate is zero. It is free in the map
equation and invisible to modularity. The constructor requires at least one
edge, and the map equation skips modules with zero total rate. Decide what an
isolated node should mean before running any of the six.

**Dense storage.** The adjacency is $O(n^2)$; at $n=10^6$ that is terabytes.
Every algorithm here is sparse in principle, and the dense implementation is
not. Use adjacency lists and a sparse solver for anything larger than a few
thousand nodes.

**Weights are similarities.** A zero weight is an absent edge, not a weak one.
The constructor rejects negative weights, self-loops and duplicate edges, and
Girvan-Newman uses $1/w$ as the shortest-path length. If the weights are
distances or costs, invert them before building the graph.

**Evaluation is not the objective.** NMI is invariant to label renaming and
easy to compute, but it needs a ground truth. Modularity is computable without
one, but it can be increased by merging weakly connected communities, which is
the resolution limit again. Report both when a ground truth exists, and inspect
the communities by hand when it does not.

## Applications

- **Social and organisational networks.** Friendship, collaboration and
  communication graphs have dense groups with sparse bridges; Louvain and
  Leiden are the standard first pass.
- **Fraud and abuse rings.** Accounts, cards and devices form a graph;
  communities that share unusual infrastructure are candidate rings, and the
  bridge edges are the ones to investigate.
- **Citation and bibliographic analysis.** Co-citation graphs cluster into
  research areas; Girvan-Newman's dendrogram shows the field's hierarchy, while
  Infomap's modules tend to follow research topics.
- **Biological modules.** Protein-protein interaction and gene co-expression
  graphs have dense functional modules; modularity and the map equation are
  both used, and the resolution sweep is part of the analysis.
- **Customer and item segmentation.** A bipartite user-item graph can be
  projected or clustered directly; the communities are segments, and the
  bridges are cross-segment demand.
- **Graph coarsening for GNNs.** Louvain's aggregation is a pooling operator:
  collapse communities, run the network on the coarse graph, and refine. The
  same hierarchy is used for graph summarisation and layout.
- **Distributed graph processing.** Partitioning a graph for a cluster is a
  community-detection problem with a balance constraint; modularity is a
  starting point, and the edge cut is the cost to minimise.
- **Image segmentation.** Pixels are nodes and colour similarity is the edge
  weight; Girvan-Newman or a modularity method finds regions without a
  feature-space clustering step.
- **The trap.** A community is a description under a null model, not a causal
  mechanism. Two algorithms can disagree on the same graph and both be right
  for their objective. Choose the objective that matches the downstream
  decision, and check the result at more than one resolution.

## References

- Newman & Girvan, *Finding and evaluating community structure in networks*,
  Physical Review E, 2004.
- Newman, *Fast algorithm for detecting community structure in networks*,
  Physical Review E, 2004.
- Newman, *Modularity and community structure in networks*, PNAS, 2006.
- Blondel, Guillaume, Lambiotte & Lefebvre, *Fast unfolding of communities in
  large networks*, Journal of Statistical Mechanics, 2008.
- Traag, Waltman & van Eck, *From Louvain to Leiden: guaranteeing well-connected
  communities*, Scientific Reports, 2019.
- Raghavan, Albert & Kumara, *Near linear time algorithm to detect community
  structures in large-scale networks*, Physical Review E, 2007.
- Rosvall & Bergstrom, *Maps of random walks on complex networks reveal
  community structure*, PNAS, 2008.
- Brandes, *A faster algorithm for betweenness centrality*, Journal of
  Mathematical Sociology, 2001.
- Fortunato & Barthélemy, *Resolution limit in community detection*, PNAS,
  2007.
- Danon, Díaz-Guilera, Duch & Arenas, *Comparing community structure
  identification*, Journal of Statistical Mechanics, 2005.
- Fortunato, *Community detection in graphs*, Physics Reports, 2010.
- Zachary, *An information flow model for conflict and fission in small
  groups*, Journal of Anthropological Research, 1977.
