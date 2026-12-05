# node2vec — biased walks, skip-gram and the matrix-factorisation view

A graph has no sentences, so node2vec writes its own. Every node starts a
random walk, the walk is a sentence, the nodes it visits are the words, and a
skip-gram model learns one vector per node from the contexts it appears in.
What separates node2vec from DeepWalk is the walk: two parameters, $p$ and
$q$, bend it between a local, breadth-first scan and a long, depth-first
exploration. The same corpus then supports two objectives, negative sampling
and hierarchical softmax, and the negative-sampling version has a clean
reading as the factorisation of a shifted pointwise mutual information
matrix.

This atom keeps four views of that idea. `node2vec` is the biased walk with
negative sampling. `deepwalk` is the uniform walk with hierarchical softmax,
the original DeepWalk recipe and the $p=q=1$ special case. `biased_walk`
produces the corpus and nothing else, so the transition law can be checked
directly. `negative_sampling` isolates the skip-gram objective. The demo
verifies the exact second-order probabilities on a path, a triangle and a
star, the $1/(4q+1)$ bridge law on two cliques, the corpus frequencies, the
Huffman code's Kraft equality and entropy bound, the negative-sampling
distribution, the collapse without negatives, and both analytic gradients
against finite differences.

## Intuition

A node's neighbours define two different notions of similarity. **Homophily**
says nodes in the same community are alike: two papers in the same subfield
cite each other, two users in the same circle follow each other. **Structural
equivalence** says nodes with the same role are alike even when they are far
apart: every bridge in a road network looks like every other bridge. A
breadth-first walk samples the immediate neighbourhood and sees roles; a
depth-first walk travels and sees communities. The $q$ parameter moves the
walk along that axis.

$p$ controls return. A small $p$ makes the walk double back, which keeps it
in a small region; a large $p$ discourages the step it just took. $q$
controls outward travel. With $q<1$ the walk prefers nodes not adjacent to
the previous one, so it moves away; with $q>1$ it prefers nodes inside the
previous triangle, so it stays. The two parameters are independent, and the
original paper tunes them on the downstream task.

```text
p=1, q=0.5   forward 1/q = 2    return 1/p = 1
0 ────── 1 ────── 2 ────── 3
         │
     prev=0, cur=1:  P(1→2) = 2/3

p=1, q=4     forward 1/q = 1/4  return 1/p = 1
0 ────── 1 ────── 2 ────── 3
         │
     prev=0, cur=1:  P(1→2) = 1/5
```

The walk is second-order because the next step depends on the previous node,
not just the current one. That single extra slot of memory is what lets the
same graph produce a local corpus or a global one. Once the corpus exists,
the graph is gone: the learner sees only centre-context pairs, exactly as a
language model sees words.

A walk of length $\ell$ with window $k$ turns one start into $\ell$ centres
and about $2k\ell$ pairs. Two nodes become similar when they appear in
similar contexts, and the context is whatever the walk puts there. If the
walk stays inside a clique, only clique members share contexts; if it crosses
bridges, the bridge nodes appear everywhere and their vectors become a
mixture.

The two training objectives differ in how they normalise the prediction. The
full softmax sums over every node, which is exact and expensive. Negative
sampling replaces the sum with a few random contrasts, and hierarchical
softmax replaces it with a path down a binary tree. Both are approximations
to the same conditional likelihood, and both push co-occurring pairs together
and random pairs apart.

## Variants

| Variant | Walk | Objective | What it isolates |
|:--|:--|:--|:--|
| `node2vec` | biased, $p$ and $q$ | negative sampling | the full method |
| `deepwalk` | uniform, $p=q=1$ | hierarchical softmax | DeepWalk's original recipe |
| `biased_walk` | biased, $p$ and $q$ | none | the walk distribution |
| `negative_sampling` | uniform by default | negative sampling | the SGNS objective |

**`node2vec`** is the method from the paper: a second-order walk with the
return and in-out parameters, then skip-gram with negative sampling. The
defaults are $p=q=1$, which is the uniform walk, and the demo uses that
setting for the quality comparison. On two $K_5$ joined by a bridge, seed $0$
gives a mean cosine of $0.525$ within a clique and $-0.120$ across cliques, a
gap of $0.645$. The four nearest neighbours of node $0$ are all in its own
clique.

**`deepwalk`** pins $p=q=1$ in the constructor, so passing $p=4,q=0.25$ does
not change the corpus, and trains with hierarchical softmax over a Huffman
tree. That is the original DeepWalk recipe: uniform truncated walks plus a
Huffman tree, before node2vec replaced the tree with negative sampling. The
demo checks the equivalence directly: the `deepwalk` corpus is identical to
the `node2vec` corpus at $p=q=1$ with the same seed, walk count and length.
The two objectives then see exactly the same pairs.

Hierarchical softmax is the stronger of the two on this fixture. With the
same corpus, dimension, window, epochs and seed, it reaches a within-clique
mean of $0.695$ and an across-clique mean of $-0.298$, a gap of $0.994$,
against $0.645$ for negative sampling. The reason is that every update walks
the whole root-to-leaf path, so a frequent node's vector is touched by many
different contexts; three sampled negatives are a coarser signal. The
comparison is controlled, but it is still one graph and one seed, not a
universal ranking.

**`biased_walk`** stops after the corpus. `fit` returns without allocating
`W`, and `similarity` raises until a training variant is used. The variant
exists so the transition law can be measured without the learner in the way.
On the two-clique graph, the exact bridge step is
$P(4\to5\mid t\in A)=1/(4q+1)$: $1/5$ at $q=1$ and $1/33=0.030303$ at $q=8$.
The corpus gives $0.0308$. The fraction of all steps that cross the bridge
falls from $0.0478$ at $q=1$ to $0.0216$ at $q=8$, which is the bias doing
what it claims.

**`negative_sampling`** is the skip-gram objective on the uniform walk by
default. It shares the trainer with `node2vec`, so with $p=q=1$ it is
DeepWalk's walk distribution with a different objective. The demo uses it for
the noise-distribution check and for the negative-free ablation. The sampler
follows $P_n(v)\propto d_v^{3/4}$: on a star with four leaves the hub gets
probability $0.4142$ and each leaf $0.1464$, and $20{,}000$ draws deviate from
that law by at most $0.0033$. Removing the negatives removes the contrast:
after 80 epochs every pair has cosine at least $0.796$, and the within/across
gap is only $0.138$. The model has learned to make everything similar, which
is the trivial optimum of a positive-only objective.

## Derivation

### The second-order walk

Let $W$ be the symmetric weighted adjacency, $d_i=\sum_jw_{ij}$, and
$P=D^{-1}W$. A first-order walk ignores history: $P(v\to x)=w_{vx}/d_v$.
node2vec makes the step depend on the previous node $t$ through

$$\alpha_{pq}(t,x)=\begin{cases}
1/p & x=t,\\
1 & w_{tx}>0,\\
1/q & \text{otherwise}.
\end{cases} \qquad (1)$$

The unnormalised weight of $v\to x$ is $w_{vx}\alpha_{pq}(t,x)$, so

$$P(x\mid t,v)=
\frac{w_{vx}\,\alpha_{pq}(t,x)}
{\sum_{x'}w_{vx'}\,\alpha_{pq}(t,x')}. \qquad (2)$$

The first step has no $t$ and uses $P$. When $p=q=1$, $\alpha\equiv1$ and (2)
is the first-order walk. The bias is multiplicative and applied after the edge
weight, so a heavy edge still attracts the walk even when $q$ penalises it.

On a path with $t=0,v=1$, the candidates are $0$ and $2$: the return has
weight $1/p$, the forward step $1/q$, so $P(1\to0)=q/(p+q)$. The demo checks
$2/3$, $1/3$ and $1/2$. In a triangle both candidates are adjacent to $t$, so
both weights are one and $q$ cancels; on a leaf there is only one candidate,
so the step is forced. On two cliques joined at $4$--$5$, node $4$ has four
neighbours in its clique and the bridge, so with $p=1$, for any previous node
$t$ in the same clique,

$$P(4\to5\mid t\in A)=\frac{1/q}{4+1/q}=\frac{1}{4q+1}.$$

For $q=1$ that is $1/5$; for $q=8$ it is $1/33=0.030303$, and the corpus
gives $0.0308$.

### Corpus and skip-gram

Run $r$ walks of length $\ell$ from every non-isolated node and slide a
window of size $k$ along each. The centre is the node at the window's middle
and the context is every other node in the window, in both directions. The
co-occurrence count $\#(u,v)$ is the number of times $v$ is a context of $u$.
The corpus is a multiset: repeated pairs count repeatedly, which is the
point.

The full softmax objective is

$$\max_{W,C}\sum_{u}\sum_{v\in C(u)}
\log\frac{\exp(w_u\cdot c_v)}
{\sum_{v'}\exp(w_u\cdot c_{v'})} \qquad (3)$$

with one centre vector $w_u$ and one context vector $c_v$ per node. The
denominator sums over every node, so a single update costs $O(n)$. Negative
sampling replaces the sum with $k$ binary decisions:

$$\ell(u,v)=-\log\sigma(w_u\cdot c_v)
-\sum_{i=1}^{k}\log\sigma(-w_u\cdot c_{k_i}) \qquad (4)$$

where each $k_i$ is drawn from

$$P_n(v)=\frac{d_v^{3/4}}{\sum_{v'}d_{v'}^{3/4}}. \qquad (5)$$

The $3/4$ exponent is a word2vec heuristic. It flattens the degree
distribution, so rare nodes are sampled more often than their degree
suggests and hubs do not dominate every update. The gradients are

$$\frac{\partial\ell}{\partial w_u}
=(\sigma(w_u\cdot c_v)-1)\,c_v
+\sum_{i=1}^{k}\sigma(w_u\cdot c_{k_i})\,c_{k_i} \qquad (6)$$

and

$$\frac{\partial\ell}{\partial c_v}=(\sigma(w_u\cdot c_v)-1)\,w_u,
\qquad
\frac{\partial\ell}{\partial c_{k_i}}=\sigma(w_u\cdot c_{k_i})\,w_u.
\qquad (7)$$

The positive term raises the score of a co-occurring pair; the negative terms
lower the score of random pairs. At equilibrium a node's vector points in the
direction of the contexts it predicts, and the dot product is a log-odds
score.

### Hierarchical softmax

Hierarchical softmax replaces the $n$-way sum with a binary tree whose leaves
are nodes. A Huffman tree over the frequencies minimises the expected code
length, so frequent nodes have short paths. Each internal node $j$ carries a
vector $\theta_j$, and the path of $v$ is a sequence of left and right turns
$\delta\in\{+1,-1\}$. Then

$$p(v\mid u)=\prod_{(j,\delta)\in\mathrm{path}(v)}
\sigma(\delta\,w_u\cdot\theta_j) \qquad (8)$$

and the loss is

$$\ell_{\mathrm{HS}}(u,v)
=-\sum_{(j,\delta)\in\mathrm{path}(v)}
\log\sigma(\delta\,w_u\cdot\theta_j). \qquad (9)$$

The gradient with respect to the centre vector is

$$\frac{\partial\ell_{\mathrm{HS}}}{\partial w_u}
=\sum_{(j,\delta)\in\mathrm{path}(v)}
\delta\,(\sigma(\delta\,w_u\cdot\theta_j)-1)\,\theta_j. \qquad (10)$$

Every leaf has probability one in total because each internal node splits its
mass into $\sigma(s)$ and $\sigma(-s)=1-\sigma(s)$. The code lengths obey the
Kraft equality

$$\sum_{v}2^{-\ell(v)}=1 \qquad (11)$$

and the expected length $L=\sum_vP(v)\ell(v)$ satisfies the entropy bound

$$H(P)\le L<H(P)+1. \qquad (12)$$

The demo checks (11) and (12) on the two-clique stationary distribution,
where $H=3.3157$ and $L=3.3810$, and checks $L=H=2$ exactly on a star. The
star is the case where Huffman is optimal: the hub gets one bit and each leaf
three, which is exactly the entropy of the distribution
$(1/2,1/8,1/8,1/8,1/8)$.

### The matrix-factorisation view

For a fixed pair, set the derivative of (4) with respect to the score
$s=w_u\cdot c_v$ to zero. The positive term contributes
$\#(u,v)(1-\sigma(s))$, and the $k$ negatives contribute
$k\#(u)P_n(v)\sigma(s)$, so

$$\sigma(w_u\cdot c_v)=
\frac{\#(u,v)}{\#(u,v)+k\,\#(u)\,P_n(v)}. \qquad (13)$$

Solving for the score gives

$$w_u\cdot c_v=\log\frac{\#(u,v)}{k\,\#(u)\,P_n(v)}
=\mathrm{PMI}(u,v)-\log k \qquad (14)$$

when $P_n(v)=\#(v)/|C|$, because
$\mathrm{PMI}(u,v)=\log\frac{\#(u,v)|C|}{\#(u)\#(v)}$. The score matrix that
the model can realise is therefore a shifted PMI matrix, and the embedding
dimension bounds its rank. This is the Levy-Goldberg result; the argument
assumes the vectors can realise any score matrix, so it describes the
objective's optimum rather than every finite run.

Our sampler uses $d^{3/4}$ rather than the corpus unigram, and it excludes
the centre and the positive context from the negative pool. The identity is
therefore approximate: the implied matrix is a degree-smoothed PMI, and the
renormalisation changes it slightly. The structure is unchanged, and it
explains why the method works at all: the walk decides which PMI cells are
sampled and how often, and the learner fills in the rest.

### What the parameters change

The second-order walk is a Markov chain on directed edges $(t,v)$. Its
stationary distribution is not $d/2m$ unless $p=q=1$, because the bias
reweights the transitions. That is the point: the corpus is a biased sample
of the graph, and the embedding inherits the bias. $q>1$ over-represents
triangles and local neighbourhoods; $q<1$ over-represents long paths and
community structure; $p<1$ over-represents returns and two-cycles. The demo's
crossing rates, $0.0478$ at $q=1$ and $0.0216$ at $q=8$, are one measurement
of that shift.

There is no unbiased choice. $p=q=1$ is DeepWalk, which is itself a choice of
uniform walks, and a uniform walk still over-represents high-degree nodes in
the corpus. The parameters are a prior on which neighbours matter, and the
only honest way to set them is a validation split of the downstream task.

## Code walkthrough

The bias is the three-case table of (1). `deepwalk` short-circuits it, which
is why the variant ignores $p$ and $q$:

```python
        if self.variant == "deepwalk":
            return 1.0
        if nxt == prev:
            return 1.0 / self.p
        if self._adj[prev, nxt] > 0.0:
            return 1.0
        return 1.0 / self.q
```

The walk keeps the last two nodes and renormalises the biased weights at each
step. The first step is drawn from the ordinary degree distribution because
there is no previous node yet:

```python
        while len(out) < length:
            prev, cur = out[-2], out[-1]
            nbrs = np.flatnonzero(self._adj[cur] > 0.0)
            if nbrs.size == 0:
                break
            bias = np.array([self._bias(prev, cur, int(v)) for v in nbrs])
            w = self._adj[cur, nbrs] * bias
            out.append(int(rng.choice(nbrs, p=w / w.sum())))
```

`transition` is the same arithmetic without sampling, after the zero checks
and the neighbour list, so the demo can compare an exact probability with a
corpus frequency:

```python
        if prev is None:
            return float(self._adj[cur, nxt] / self._deg[cur])
        bias = np.array([self._bias(prev, cur, int(v)) for v in nbrs])
        w = self._adj[cur, nbrs] * bias
        return float(self._adj[cur, nxt] * self._bias(prev, cur, nxt) / w.sum())
```

The context pairs are generated by index arithmetic rather than by slicing,
which keeps both directions and handles the ends of the walk without special
cases:

```python
        for walk in walks:
            for i, u in enumerate(walk):
                lo = max(0, i - window)
                hi = min(len(walk), i + window + 1)
                for j in range(lo, hi):
                    if j != i:
                        out.append((int(u), int(walk[j])))
```

The Huffman tree is built with a heap of weights and a counter that breaks
ties deterministically. Internal nodes get ids from $n$ upward, so a node id
below $n$ is always a leaf:

```python
        while len(heap) > 1:
            w1, _, left = heapq.heappop(heap)
            w2, _, right = heapq.heappop(heap)
            children[counter] = (left, right)
            heapq.heappush(heap, (w1 + w2, counter, counter))
            counter += 1
```

The code for each leaf is the sequence of turns from the root. The traversal
is iterative, so a degenerate tree does not hit the recursion limit:

```python
        while stack:
            node, path = stack.pop()
            if node < self.n:
                codes[node] = path
                continue
            left, right = children[node]
            stack.append((left, path + [(node, 1)]))
            stack.append((right, path + [(node, -1)]))
```

Hierarchical softmax accumulates the gradient over the path before touching
the parameters. `wu` is a snapshot, so every term in the sum uses the same
centre vector, and the inner-node updates use the same snapshot:

```python
                for node, direction in codes[v]:
                    s = direction * float(wu @ h[node])
                    loss += float(np.logaddexp(0.0, -s))
                    g = direction * (_sigmoid(s) - 1.0)
                    gw += g * h[node]
                    gh[node] = gh[node] + g * wu if node in gh else g * wu
                w[u] -= self.lr * gw
                for node, g in gh.items():
                    h[node] -= self.lr * g
```

The negative distribution is the $3/4$ power of the degree, normalised once
per training run:

```python
        d = self._deg ** self.smoothing
        total = d.sum()
        if total <= 0.0:
            raise ValueError("graph has no edges")
        return d / total
```

The sampler removes the centre and the positive context before renormalising,
so a negative is never a trivial self-pair. With `negatives=0` it returns an
empty list, which is the ablation the demo uses:

```python
        p = freq.copy()
        p[u] = 0.0
        p[v] = 0.0
        total = p.sum()
        if self.negatives == 0:
            return []
        if total <= 0.0:
            raise ValueError("no node is available as a negative")
        p /= total
        return [int(x) for x in rng.choice(self.n, size=self.negatives, p=p)]
```

The SGNS update takes one positive pair and its negatives. The centre vector
is copied first, because the positive and negative updates must all use the
pre-step value; otherwise the later terms would see a partially updated row:

```python
        wu = w[u].copy()
        s = float(wu @ c[v])
        g = _sigmoid(s) - 1.0
        loss = float(np.logaddexp(0.0, -s))
        w[u] -= self.lr * g * c[v]
        c[v] -= self.lr * g * wu
        for k in negs:
            s = float(wu @ c[k])
            g = _sigmoid(s)
            loss += float(np.logaddexp(0.0, s))
            w[u] -= self.lr * g * c[k]
            c[k] -= self.lr * g * wu
```

`fit` is the only place the variant name is read. The corpus is always
built; `biased_walk` returns before the pair list, and the two objectives
split on the variant:

```python
        self.walks = self.corpus(rng)
        if self.variant == "biased_walk":
            return self
        pairs = self.pairs(self.walks)
        if self.variant == "deepwalk":
            self._train_hs(pairs, rng)
        else:
            self._train_sgns(pairs, rng)
```

Similarity is cosine, with a zero guard for a row that never received a
gradient. An isolated node keeps its random initialisation, so its cosine is
noise; the guard only prevents a division by zero:

```python
        a, b = self.W[i], self.W[j]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(a @ b / (na * nb))
```

## Complexity

With $n$ nodes, $m$ edges, $r$ walks per node, walk length $\ell$, window $k$,
embedding dimension $d$, $P$ centre-context pairs and mean Huffman depth $h$:

| Phase | Time | Memory |
|:--|:--|:--|
| adjacency | $O(n^2+m)$ | $O(n^2)$ |
| corpus | $O(nr\ell)$ | $O(nr\ell)$ |
| pairs | $O(nr\ell k)$ | $O(nr\ell k)$ |
| SGNS epoch | $O(P(k+1)d)$ | $O(nd)$ |
| HS epoch | $O(Phd)$ | $O(nd)$ |
| similarity | $O(nd)$ per query | $O(nd)$ |

The dense adjacency is the memory bottleneck. A sparse implementation would
store $O(m)$, sample a neighbour in $O(\deg)$ or $O(\log\deg)$ with an alias
table, and replace each dense product by a sparse one. The corpus and the
pair list can be streamed, so they need not be materialised; the code builds
them because the demo inspects them. The mean code length $h$ is
$O(\log n)$ for a balanced tree and at most $n-1$ for a degenerate one;
Huffman minimises it for the given frequencies but does not guarantee
balance.

The demo has $n=10$, $m=21$, $r=10$, $\ell=10$, $k=2$, $d=8$, three
negatives and ten epochs. The corpus is 100 walks and 1,000 tokens; the
window produces 3,400 pairs. SGNS performs about
$3{,}400\times10\times4=136{,}000$ vector updates, and HS performs about
$3{,}400\times10\times3.4\approx116{,}000$ node updates, because the average
Huffman depth on this fixture is $3.4$. These are operation counts, not
timings.

The iteration count is not the whole cost. The corpus generation is linear in
the number of tokens, but the pair list is quadratic in the window and linear
in the walk length. A window of $k=5$ on the same corpus more than doubles
the number of pairs, and a walk of length $40$ more than quadruples the
corpus. The two knobs interact: a long walk with a small window sees many
local contexts, while a short walk with a large window sees the same few
nodes repeatedly.

## Failure modes

**Isolated nodes.** A node with degree zero starts no walk, has probability
zero under $P_n$, and never appears as a negative. Its row of $W$ stays at
the random initialisation, so `similarity` returns noise for it. Handle
isolated nodes separately, or add a self-loop, or drop them from the
downstream task.

**Seed variance.** The walks and the negative draws both depend on the seed.
On the two-clique fixture the SGNS gap ranges from
$0.549$ to $0.645$ over seeds $0$ to $5$, and the HS gap from $0.926$ to
$1.050$. A single run is not a result. Run several seeds and report the
spread, or fix the seed and report it.

**No negatives.** With `negatives=0` the objective has no contrast. Every
pair is a positive, so the model can make every cosine close to one: the demo
measures a minimum of $0.796$ and a within/across gap of $0.138$ after 80
epochs. Negative sampling is not an optimisation detail; it is what makes
the representation discriminative.

**$p$ and $q$ are not universal.** A small $p$ traps the walk in two-node
oscillations, so the corpus says little about the wider neighbourhood. A
small $q$ on a large graph mixes communities and washes out the local
structure that a classifier needs; a large $q$ keeps the walk inside a
triangle and misses the global community. The original paper tunes both on
the downstream task, and so should you.

**Hierarchical softmax is not free.** Each pair costs $O(h)$ node updates
($O(\log n)$ for a balanced tree) instead of $O(k)$ negative updates, and the
Huffman tree must be rebuilt if the frequencies change. On the demo's fixture
it is the better objective, but on a graph with a flat degree distribution the
tree is nearly balanced and the advantage shrinks. The choice is a budget
decision, not a law.

**Transductive leakage.** The walks use every edge, including the edges that
the downstream link-prediction task treats as test items. The embedding then
knows the answer. Remove the test edges before generating the corpus, or the
evaluation is optimistic. The same applies to node classification if the
labels influenced the graph construction.

**Disconnected components.** No walk crosses a component boundary, so the
embeddings of different components are trained on disjoint corpora. Cosine
still returns a number, but it compares vectors that never shared a context.
Compare within components, or add a weak virtual edge if a global geometry is
required.

**Degree bias.** High-degree nodes appear in more walks and in more negative
draws. The $3/4$ exponent dampens the effect but does not remove it: on a
star, the hub is the context of every walk and the leaves are nearly
interchangeable. If the task cares about leaves, reweight the corpus or use a
structural method.

**Window and length mismatch.** A window larger than the walk length just
duplicates pairs. A window of two on a walk of ten sees a five-node
neighbourhood; the same window on a walk of three sees the whole walk. Tune
the two together, and remember that the effective context is the walk, not
the graph distance.

**Evaluation is downstream.** Intrinsic cosine is a sanity check, not the
objective. A model with a larger within/across gap can still lose on a
downstream classifier if the gap comes from overfitting the walk distribution.
Report node classification or link prediction, with a held-out split.

## Applications

- **Node classification.** The original benchmarks are citation networks
  (Cora, Citeseer, Pubmed), where a logistic regression on the embeddings is
  competitive with feature-based baselines. The embedding is transductive:
  every node in the test set was walked during training.
- **Link prediction.** Cosine or dot product ranks candidate edges. Hold out
  edges before the walks, or the evaluation leaks. The matrix-factorisation
  view explains why the dot product is the natural score.
- **Community detection and visualisation.** A two-dimensional projection of
  the embeddings usually shows the communities as clusters; the walk's $q$
  parameter controls how much of the community structure survives.
- **Recommendation.** A user-item or session graph produces item2vec-style
  embeddings; the walk is the session, and the context is the items viewed
  nearby. The same negative-sampling machinery applies.
- **Anomaly detection.** A node whose vector is far from the vectors of its
  neighbours is a candidate anomaly. The score is local, so it needs a
  neighbourhood, not a global threshold.
- **Biology and chemistry.** Protein-protein interaction graphs, drug-target
  graphs and molecular graphs all admit walks. The labels are expensive, so
  the unsupervised embedding is a pretraining step.
- **Knowledge graphs.** metapath2vec generalises the walk to heterogeneous
  graphs by following typed metapaths; the skip-gram objective is unchanged.
- **Structural roles.** With $q>1$ the walk is local and the embedding
  captures role rather than community. struc2vec goes further and builds a
  hierarchy of degree sequences, but the BFS intuition is the same.
- **Graph neural networks.** The embeddings are a feature input or an
  initialisation for a GNN. The next atoms replace the walk with message
  passing and make the encoder inductive.

## References

- Perozzi, Al-Rfou & Skiena, *DeepWalk: Online learning of social
  representations*, KDD, 2014.
- Grover & Leskovec, *node2vec: Scalable feature learning for networks*,
  KDD, 2016.
- Mikolov, Sutskever, Chen, Corrado & Dean, *Distributed representations of
  words and phrases and their compositionality*, NeurIPS, 2013.
- Mikolov, Chen, Corrado & Dean, *Efficient estimation of word
  representations in vector space*, ICLR Workshop, 2013.
- Levy & Goldberg, *Neural word embedding as implicit matrix factorization*,
  NeurIPS, 2014.
- Qiu, Dong, Ma, Li, Wang & Tang, *Network embedding as matrix
  factorization: Unifying DeepWalk, LINE, PTE and node2vec*, WSDM, 2018.
- Tang, Qu, Wang, Zhang, Yan & Mei, *LINE: Large-scale information network
  embedding*, WWW, 2015.
- Dong, Chawla & Swami, *metapath2vec: Scalable representation learning for
  heterogeneous networks*, KDD, 2017.
- Ribeiro, Saverese & Figueiredo, *struc2vec: Learning node representations
  from structural identity*, KDD, 2017.
- Hamilton, Ying & Leskovec, *Inductive representation learning on large
  graphs*, NeurIPS, 2017.
- Kipf & Welling, *Semi-supervised classification with graph convolutional
  networks*, ICLR, 2017.
- Hoff, Raftery & Handcock, *Latent space approaches to social network
  analysis*, Journal of the American Statistical Association, 2002.
