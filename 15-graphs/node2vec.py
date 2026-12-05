"""node2vec — biased random walks and skip-gram embeddings.

Chapter:   15-graphs
Companion: node2vec.md
Tier 2 · 4 variants: node2vec, deepwalk, biased_walk, negative_sampling
"""

from __future__ import annotations

import heapq

import numpy as np

VARIANTS = ("node2vec", "deepwalk", "biased_walk", "negative_sampling")


def _sigmoid(x: float) -> float:
    """Logistic function without overflow."""
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    z = np.exp(x)
    return float(z / (1.0 + z))


class Node2Vec:
    """Learn node embeddings from biased random walks.

    `variant` selects the walk policy and the training objective. `p` and `q`
    are the return and in-out parameters; `deepwalk` forces both to one and
    trains with hierarchical softmax. `biased_walk` produces the corpus only.
    """

    def __init__(self, n: int, edges=(), weights=None, *,
                 variant: str = "node2vec", dim: int = 8,
                 p: float = 1.0, q: float = 1.0,
                 walks_per_node: int = 10, walk_length: int = 10,
                 window: int = 2, negatives: int = 3, epochs: int = 10,
                 lr: float = 0.05, seed: int = 0,
                 smoothing: float = 0.75) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2:
            raise ValueError("n must be an integer >= 2")
        if not isinstance(dim, (int, np.integer)) or dim < 1:
            raise ValueError("dim must be an integer >= 1")
        if not isinstance(walks_per_node, (int, np.integer)) or walks_per_node < 1:
            raise ValueError("walks_per_node must be an integer >= 1")
        if not isinstance(walk_length, (int, np.integer)) or walk_length < 2:
            raise ValueError("walk_length must be an integer >= 2")
        if not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError("window must be an integer >= 1")
        if not isinstance(negatives, (int, np.integer)) or negatives < 0:
            raise ValueError("negatives must be an integer >= 0")
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not np.isfinite(p) or p <= 0.0:
            raise ValueError("p must be positive and finite")
        if not np.isfinite(q) or q <= 0.0:
            raise ValueError("q must be positive and finite")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not np.isfinite(smoothing) or not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must lie in (0, 1]")
        self.n = int(n)
        self.variant = variant
        self.dim = int(dim)
        self.p = 1.0 if variant == "deepwalk" else float(p)
        self.q = 1.0 if variant == "deepwalk" else float(q)
        self.walks_per_node = int(walks_per_node)
        self.walk_length = int(walk_length)
        self.window = int(window)
        self.negatives = int(negatives)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.smoothing = float(smoothing)
        self.edges, self.weights = self._check_edges(edges, weights)
        if len(self.edges) == 0:
            raise ValueError("node2vec needs at least one edge")
        self._adj = np.zeros((self.n, self.n))
        i, j = self.edges[:, 0], self.edges[:, 1]
        self._adj[i, j] = self.weights
        self._adj[j, i] = self.weights
        self._deg = self._adj.sum(axis=1)
        self.stationary_distribution = self.stationary()
        self.W = None
        self.C = None
        self.H = None
        self.codes = None
        self.embeddings = None
        self.walks = None
        self.loss_history = []

    # -- input validation ----------------------------------------------------- #
    def _check_edges(self, edges, weights) -> tuple:
        e = np.asarray(list(edges))
        if e.size == 0:
            e = np.zeros((0, 2), dtype=int)
        else:
            if e.ndim != 2 or e.shape[1] != 2:
                raise ValueError("edges must be a list of (i, j) pairs")
            if not np.issubdtype(e.dtype, np.integer):
                raise ValueError("edge endpoints must be integers")
            e = e.astype(int)
            if e.min() < 0 or e.max() >= self.n:
                raise ValueError(f"edge endpoints must lie in [0, {self.n})")
            if np.any(e[:, 0] == e[:, 1]):
                raise ValueError("self-loops are not part of this graph")
            if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
                raise ValueError("duplicate edges; merge them first")
        w = np.ones(len(e)) if weights is None else np.asarray(weights, float)
        if w.shape != (len(e),):
            raise ValueError("weights must hold one value per edge")
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be positive and finite")
        return e, w

    # -- graph operators ------------------------------------------------------ #
    def adjacency(self) -> np.ndarray:
        """(n, n) symmetric adjacency with weights off the diagonal."""
        return self._adj.copy()

    def degrees(self) -> np.ndarray:
        """(n,) weighted degree, isolated nodes included."""
        return self._deg.copy()

    def total_weight(self) -> float:
        """Total edge weight m; each undirected edge is counted once."""
        return float(self.weights.sum())

    def transition_matrix(self) -> np.ndarray:
        """(n, n) first-order random walk P = D^{-1} W."""
        p = np.zeros_like(self._adj)
        nz = self._deg > 0.0
        p[nz] = self._adj[nz] / self._deg[nz][:, None]
        return p

    def stationary(self) -> np.ndarray:
        """(n,) stationary distribution d / 2m of the random walk."""
        return self._deg / (2.0 * self.total_weight())

    def _bias(self, prev: int, cur: int, nxt: int) -> float:
        """Second-order bias of the step cur -> nxt given the previous node."""
        if self.variant == "deepwalk":
            return 1.0
        if nxt == prev:
            return 1.0 / self.p
        if self._adj[prev, nxt] > 0.0:
            return 1.0
        return 1.0 / self.q

    def transition(self, prev: int | None, cur: int, nxt: int) -> float:
        """Exact probability of stepping cur -> nxt after visiting prev."""
        if self._deg[cur] <= 0.0 or self._adj[cur, nxt] <= 0.0:
            return 0.0
        nbrs = np.flatnonzero(self._adj[cur] > 0.0)
        if prev is None:
            return float(self._adj[cur, nxt] / self._deg[cur])
        bias = np.array([self._bias(prev, cur, int(v)) for v in nbrs])
        w = self._adj[cur, nbrs] * bias
        return float(self._adj[cur, nxt] * self._bias(prev, cur, nxt) / w.sum())

    # -- walks ---------------------------------------------------------------- #
    def walk(self, start: int, length: int | None = None,
             rng=None) -> list:
        """One second-order random walk from `start`."""
        if not 0 <= start < self.n:
            raise ValueError(f"start must lie in [0, {self.n})")
        rng = np.random.default_rng(self.seed) if rng is None else rng
        length = self.walk_length if length is None else int(length)
        out = [int(start)]
        if self._deg[start] <= 0.0 or length < 2:
            return out
        nbrs = np.flatnonzero(self._adj[start] > 0.0)
        out.append(int(rng.choice(nbrs, p=self._adj[start, nbrs]
                                  / self._deg[start])))
        while len(out) < length:
            prev, cur = out[-2], out[-1]
            nbrs = np.flatnonzero(self._adj[cur] > 0.0)
            if nbrs.size == 0:
                break
            bias = np.array([self._bias(prev, cur, int(v)) for v in nbrs])
            w = self._adj[cur, nbrs] * bias
            out.append(int(rng.choice(nbrs, p=w / w.sum())))
        return out

    def corpus(self, rng=None) -> list:
        """`walks_per_node` walks from every non-isolated node."""
        rng = np.random.default_rng(self.seed) if rng is None else rng
        walks = []
        for start in range(self.n):
            if self._deg[start] <= 0.0:
                continue
            for _ in range(self.walks_per_node):
                walks.append(self.walk(start, self.walk_length, rng))
        return walks

    def pairs(self, walks, window: int | None = None) -> list:
        """(center, context) pairs from a corpus, one per window position."""
        window = self.window if window is None else int(window)
        out = []
        for walk in walks:
            for i, u in enumerate(walk):
                lo = max(0, i - window)
                hi = min(len(walk), i + window + 1)
                for j in range(lo, hi):
                    if j != i:
                        out.append((int(u), int(walk[j])))
        return out

    def empirical_transition(self, walks, prev: int, cur: int) -> np.ndarray:
        """(n,) next-node frequencies after the context (prev, cur)."""
        counts = np.zeros(self.n)
        for walk in walks:
            for a, b, c in zip(walk[:-2], walk[1:-1], walk[2:], strict=True):
                if a == prev and b == cur:
                    counts[c] += 1.0
        total = counts.sum()
        if total > 0.0:
            counts /= total
        return counts

    # -- hierarchical softmax ------------------------------------------------- #
    def huffman_codes(self) -> list:
        """Huffman code per node over the stationary distribution.

        Each code is a list of `(internal node, direction)` steps from the
        root; the direction is +1 for a left turn and -1 for a right turn.
        """
        freq = self.stationary()
        active = [i for i in range(self.n) if freq[i] > 0.0]
        if len(active) < 2:
            raise ValueError("hierarchical softmax needs two active nodes")
        heap = [(float(freq[i]), i, i) for i in active]
        heapq.heapify(heap)
        children = {}
        counter = self.n
        while len(heap) > 1:
            w1, _, left = heapq.heappop(heap)
            w2, _, right = heapq.heappop(heap)
            children[counter] = (left, right)
            heapq.heappush(heap, (w1 + w2, counter, counter))
            counter += 1
        root = heap[0][2]
        codes = [[] for _ in range(self.n)]
        stack = [(root, [])]
        while stack:
            node, path = stack.pop()
            if node < self.n:
                codes[node] = path
                continue
            left, right = children[node]
            stack.append((left, path + [(node, 1)]))
            stack.append((right, path + [(node, -1)]))
        return codes

    def hs_loss(self, u: int, v: int) -> float:
        """Hierarchical-softmax loss of context v given centre u."""
        if self.W is None or self.H is None or self.codes is None:
            raise RuntimeError("fit the model first")
        total = 0.0
        for node, direction in self.codes[v]:
            s = direction * float(self.W[u] @ self.H[node])
            total += float(np.logaddexp(0.0, -s))
        return total

    def hs_grad_w(self, u: int, v: int) -> np.ndarray:
        """Gradient of `hs_loss` with respect to the centre row W[u]."""
        if self.W is None or self.H is None or self.codes is None:
            raise RuntimeError("fit the model first")
        g = np.zeros(self.dim)
        for node, direction in self.codes[v]:
            s = direction * float(self.W[u] @ self.H[node])
            g += direction * (_sigmoid(s) - 1.0) * self.H[node]
        return g

    # -- skip-gram with negative sampling ------------------------------------- #
    def noise_distribution(self) -> np.ndarray:
        """(n,) negative-sampling distribution proportional to degree^0.75."""
        d = self._deg ** self.smoothing
        total = d.sum()
        if total <= 0.0:
            raise ValueError("graph has no edges")
        return d / total

    def _negatives(self, u: int, v: int, freq, rng) -> list:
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

    def sample_negatives(self, u: int, v: int, k: int | None = None,
                         rng=None) -> list:
        """Draw k negatives from the noise distribution, excluding u and v."""
        k = self.negatives if k is None else int(k)
        rng = np.random.default_rng(self.seed) if rng is None else rng
        p = self.noise_distribution()
        p[u] = 0.0
        p[v] = 0.0
        if k == 0:
            return []
        if p.sum() <= 0.0:
            raise ValueError("no node is available as a negative")
        p /= p.sum()
        return [int(x) for x in rng.choice(self.n, size=k, p=p)]

    def sgns_loss(self, u: int, v: int, negs) -> float:
        """SGNS loss for one positive pair and a fixed negative set."""
        if self.W is None or self.C is None:
            raise RuntimeError("fit the model first")
        s = float(self.W[u] @ self.C[v])
        total = float(np.logaddexp(0.0, -s))
        for k in negs:
            total += float(np.logaddexp(0.0, self.W[u] @ self.C[k]))
        return total

    def sgns_grad_w(self, u: int, v: int, negs) -> np.ndarray:
        """Gradient of `sgns_loss` with respect to the centre row W[u]."""
        if self.W is None or self.C is None:
            raise RuntimeError("fit the model first")
        g = (_sigmoid(float(self.W[u] @ self.C[v])) - 1.0) * self.C[v]
        for k in negs:
            g = g + _sigmoid(float(self.W[u] @ self.C[k])) * self.C[k]
        return g

    def _sgns_update(self, w, c, u, v, negs) -> float:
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
        return loss

    def _train_sgns(self, pairs, rng) -> None:
        w = rng.normal(0.0, 0.1, (self.n, self.dim))
        c = np.zeros((self.n, self.dim))
        freq = self.noise_distribution()
        self.loss_history = []
        for _ in range(self.epochs):
            total = 0.0
            for idx in rng.permutation(len(pairs)):
                u, v = pairs[idx]
                total += self._sgns_update(w, c, u, v,
                                           self._negatives(u, v, freq, rng))
            self.loss_history.append(total / max(1, len(pairs)))
        self.W = w
        self.C = c
        self.embeddings = w

    def _train_hs(self, pairs, rng) -> None:
        w = rng.normal(0.0, 0.1, (self.n, self.dim))
        h = np.zeros((2 * self.n, self.dim))
        codes = self.huffman_codes()
        self.loss_history = []
        for _ in range(self.epochs):
            total = 0.0
            for idx in rng.permutation(len(pairs)):
                u, v = pairs[idx]
                wu = w[u].copy()
                gw = np.zeros(self.dim)
                gh = {}
                loss = 0.0
                for node, direction in codes[v]:
                    s = direction * float(wu @ h[node])
                    loss += float(np.logaddexp(0.0, -s))
                    g = direction * (_sigmoid(s) - 1.0)
                    gw += g * h[node]
                    gh[node] = gh[node] + g * wu if node in gh else g * wu
                w[u] -= self.lr * gw
                for node, g in gh.items():
                    h[node] -= self.lr * g
                total += loss
            self.loss_history.append(total / max(1, len(pairs)))
        self.W = w
        self.H = h
        self.codes = codes
        self.embeddings = w

    # -- training and similarity ---------------------------------------------- #
    def fit(self) -> Node2Vec:
        """Run the chosen variant; returns self."""
        rng = np.random.default_rng(self.seed)
        self.walks = self.corpus(rng)
        if self.variant == "biased_walk":
            return self
        pairs = self.pairs(self.walks)
        if self.variant == "deepwalk":
            self._train_hs(pairs, rng)
        else:
            self._train_sgns(pairs, rng)
        return self

    def similarity(self, i: int, j: int) -> float:
        """Cosine similarity of two centre embeddings."""
        if self.W is None:
            raise RuntimeError("fit the model first")
        a, b = self.W[i], self.W[j]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(a @ b / (na * nb))

    def most_similar(self, i: int, k: int = 5) -> list:
        """The k nodes with the highest cosine similarity to node i."""
        if self.W is None:
            raise RuntimeError("fit the model first")
        scores = np.array([self.similarity(i, j) for j in range(self.n)])
        scores[i] = -np.inf
        order = np.argsort(-scores)[:k]
        return [(int(j), float(scores[j])) for j in order]


def _two_cliques(k: int = 5) -> list:
    """Two K_k joined by a single bridge edge."""
    edges = []
    for c in range(2):
        base = c * k
        edges += [(base + i, base + j)
                  for i in range(k) for j in range(i + 1, k)]
    edges.append((k - 1, k))
    return edges


def demo() -> None:
    p4 = [(0, 1), (1, 2), (2, 3)]
    star = [(0, 1), (0, 2), (0, 3), (0, 4)]
    edges = _two_cliques()
    truth = np.repeat(np.arange(2), 5)

    # 1. Exact second-order transitions. On a path, the return weight is 1/p
    # and the forward weight is 1/q, so P(1 -> 0) = q / (p + q).
    m = Node2Vec(4, p4, p=1.0, q=2.0)
    assert abs(m.transition(0, 1, 0) - 2.0 / 3.0) < 1e-12
    assert abs(m.transition(0, 1, 2) - 1.0 / 3.0) < 1e-12
    m = Node2Vec(4, p4, p=2.0, q=1.0)
    assert abs(m.transition(0, 1, 0) - 1.0 / 3.0) < 1e-12
    m = Node2Vec(4, p4, p=1.0, q=1.0)
    assert abs(m.transition(0, 1, 0) - 0.5) < 1e-12
    # In a triangle both candidates are neighbours of the previous node, so
    # q drops out and the step is uniform.
    tri = [(0, 1), (1, 2), (0, 2)]
    m = Node2Vec(3, tri, p=1.0, q=2.0)
    assert abs(m.transition(0, 1, 0) - 0.5) < 1e-12
    assert abs(m.transition(0, 1, 2) - 0.5) < 1e-12
    # A leaf has one neighbour, so the walk is forced whatever p and q are.
    m = Node2Vec(5, star, p=1.0, q=2.0)
    assert m.transition(0, 1, 0) == 1.0
    # p = q = 1 is the ordinary first-order walk.
    m = Node2Vec(4, p4, p=1.0, q=1.0)
    P = m.transition_matrix()
    for prev in range(4):
        for cur in range(4):
            for nxt in range(4):
                assert abs(m.transition(prev, cur, nxt) - P[cur, nxt]) < 1e-12
    assert np.allclose(m.stationary(), [1 / 6, 1 / 3, 1 / 3, 1 / 6])

    # 2. Bridge step in the two-clique graph: node 4 has four neighbours in
    # its own clique plus the bridge, so P(4 -> 5) = 1 / (4q + 1).
    m = Node2Vec(10, edges, variant="biased_walk", p=1.0, q=8.0,
                 walks_per_node=60, walk_length=40, seed=1).fit()
    assert abs(m.transition(0, 4, 5) - 1.0 / 33.0) < 1e-12
    emp_bridge = m.empirical_transition(m.walks, 0, 4)
    assert abs(emp_bridge[5] - 1.0 / 33.0) < 0.01
    steps = sum(len(walk) - 1 for walk in m.walks)
    cross8 = sum(1 for walk in m.walks
                 for a, b in zip(walk[:-1], walk[1:], strict=True)
                 if truth[a] != truth[b]) / steps
    m = Node2Vec(10, edges, variant="biased_walk", p=1.0, q=1.0,
                 walks_per_node=60, walk_length=40, seed=1).fit()
    cross1 = sum(1 for walk in m.walks
                 for a, b in zip(walk[:-1], walk[1:], strict=True)
                 if truth[a] != truth[b]) / steps
    assert cross8 < 0.6 * cross1

    # 3. The corpus reproduces the exact law on the path.
    m = Node2Vec(4, p4, variant="biased_walk", p=1.0, q=2.0,
                 walks_per_node=400, walk_length=40, seed=0).fit()
    emp_path = m.empirical_transition(m.walks, 0, 1)
    assert abs(emp_path[0] - 2.0 / 3.0) < 0.03
    assert abs(emp_path[2] - 1.0 / 3.0) < 0.03
    assert abs(emp_path.sum() - 1.0) < 1e-12

    # 4. DeepWalk is node2vec at p = q = 1, and it ignores p and q.
    a = Node2Vec(10, edges, variant="deepwalk", walks_per_node=4,
                 walk_length=8, seed=7)
    b = Node2Vec(10, edges, p=1.0, q=1.0, walks_per_node=4,
                 walk_length=8, seed=7)
    c = Node2Vec(10, edges, variant="deepwalk", p=4.0, q=0.25,
                 walks_per_node=4, walk_length=8, seed=7)
    wa = a.corpus(np.random.default_rng(7))
    wb = b.corpus(np.random.default_rng(7))
    wc = c.corpus(np.random.default_rng(7))
    assert wa == wb == wc

    # 5. Skip-gram with negative sampling separates the two cliques.
    sgns = Node2Vec(10, edges, dim=8, walks_per_node=10, walk_length=10,
                    window=2, negatives=3, epochs=10, lr=0.05,
                    seed=0).fit()
    within = [sgns.similarity(i, j) for i in range(10) for j in range(i + 1, 10)
              if truth[i] == truth[j]]
    across = [sgns.similarity(i, j) for i in range(10) for j in range(i + 1, 10)
              if truth[i] != truth[j]]
    sgns_within, sgns_across = float(np.mean(within)), float(np.mean(across))
    sgns_gap = sgns_within - sgns_across
    assert sgns_gap > 0.3
    assert all(j < 5 for j, _ in sgns.most_similar(0, 4))

    # 6. Hierarchical softmax does the same with a Huffman tree.
    hs = Node2Vec(10, edges, variant="deepwalk", dim=8, walks_per_node=10,
                  walk_length=10, window=2, epochs=10, lr=0.05,
                  seed=0).fit()
    within = [hs.similarity(i, j) for i in range(10) for j in range(i + 1, 10)
              if truth[i] == truth[j]]
    across = [hs.similarity(i, j) for i in range(10) for j in range(i + 1, 10)
              if truth[i] != truth[j]]
    hs_within, hs_across = float(np.mean(within)), float(np.mean(across))
    hs_gap = hs_within - hs_across
    assert hs_gap > 0.5 and hs_gap > sgns_gap
    assert all(j < 5 for j, _ in hs.most_similar(0, 4))

    # 7. Huffman codes are a full binary tree: Kraft equality and the
    # entropy bound H <= L < H + 1.
    codes = hs.huffman_codes()
    assert abs(sum(2.0 ** -len(code) for code in codes) - 1.0) < 1e-12
    p = hs.stationary()
    length = sum(float(pi) * len(code) for pi, code in zip(p, codes, strict=True))
    entropy = -sum(float(pi) * np.log2(pi) for pi in p if pi > 0.0)
    assert entropy <= length < entropy + 1.0
    # On a star the frequencies are 1/2 and four 1/8s; Huffman hits the
    # entropy exactly, one bit for the hub and three for each leaf.
    s = Node2Vec(5, star, variant="deepwalk", seed=0)
    sc = s.huffman_codes()
    sp = s.stationary()
    assert abs(sum(2.0 ** -len(code) for code in sc) - 1.0) < 1e-12
    assert abs(sum(float(pi) * len(code) for pi, code in zip(sp, sc, strict=True))
               - 2.0) < 1e-12

    # 8. Negative sampling follows degree^0.75 and never draws the pair.
    ns = Node2Vec(5, star, variant="negative_sampling", seed=0)
    expected = np.array([4.0 ** 0.75, 1.0, 1.0, 1.0, 1.0])
    expected /= expected.sum()
    assert np.allclose(ns.noise_distribution(), expected)
    draws = ns.sample_negatives(1, 2, k=20000, rng=np.random.default_rng(0))
    assert 1 not in draws and 2 not in draws
    freq = np.bincount(draws, minlength=5) / len(draws)
    restricted = expected.copy()
    restricted[[1, 2]] = 0.0
    restricted /= restricted.sum()
    noise_error = float(np.max(np.abs(freq - restricted)))
    assert noise_error < 0.02

    # 9. Without negatives every pair is pushed together: the embeddings
    # become parallel and the within/across gap collapses.
    flat = Node2Vec(10, edges, variant="negative_sampling", negatives=0,
                    walks_per_node=5, walk_length=10, epochs=80, lr=0.1,
                    seed=0).fit()
    all_pairs = [flat.similarity(i, j)
                 for i in range(10) for j in range(i + 1, 10)]
    flat_gap = float(np.mean([flat.similarity(i, j) for i in range(10)
                              for j in range(i + 1, 10)
                              if truth[i] == truth[j]])
                     - np.mean([flat.similarity(i, j) for i in range(10)
                                for j in range(i + 1, 10)
                                if truth[i] != truth[j]]))
    assert min(all_pairs) > 0.7 and flat_gap < 0.2

    # 10. Both objectives have the gradients the code claims.
    g = sgns.sgns_grad_w(0, 1, [2, 3])
    fd = []
    for d in range(sgns.dim):
        old = sgns.W[0, d]
        sgns.W[0, d] = old + 1e-6
        plus = sgns.sgns_loss(0, 1, [2, 3])
        sgns.W[0, d] = old - 1e-6
        minus = sgns.sgns_loss(0, 1, [2, 3])
        sgns.W[0, d] = old
        fd.append((plus - minus) / 2e-6)
    sgns_error = float(np.max(np.abs(g - np.array(fd))))
    assert sgns_error < 1e-6
    g = hs.hs_grad_w(0, 1)
    fd = []
    for d in range(hs.dim):
        old = hs.W[0, d]
        hs.W[0, d] = old + 1e-6
        plus = hs.hs_loss(0, 1)
        hs.W[0, d] = old - 1e-6
        minus = hs.hs_loss(0, 1)
        hs.W[0, d] = old
        fd.append((plus - minus) / 2e-6)
    hs_error = float(np.max(np.abs(g - np.array(fd))))
    assert hs_error < 1e-6

    # 11. Same seed, same embeddings; and the context windows are exact.
    d1 = Node2Vec(10, edges, walks_per_node=3, walk_length=6, epochs=2,
                  seed=5).fit()
    d2 = Node2Vec(10, edges, walks_per_node=3, walk_length=6, epochs=2,
                  seed=5).fit()
    assert np.array_equal(d1.W, d2.W)
    m = Node2Vec(4, p4, window=1)
    assert m.pairs([[0, 1, 2, 3]]) == [
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)
    ]

    # 12. Bad inputs are rejected.
    for bad in ({"variant": "nope"}, {"p": 0.0}, {"q": -1.0},
                {"negatives": -1}, {"walk_length": 1}, {"dim": 0}):
        try:
            Node2Vec(4, p4, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")
    for bad_edges in ([(0, 1), (1, 0)], [(0, 0)], [(0, 4)]):
        try:
            Node2Vec(4, bad_edges)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_edges}")

    print("second-order step P(1->0): p=1,q=2 -> 2/3; p=2,q=1 -> 1/3; "
          "p=q=1 -> 1/2")
    print(f"bridge step P(0,4->5): exact {1 / 33:.6f}, "
          f"corpus {emp_bridge[5]:.4f}")
    print(f"path context (0,1): empirical [{emp_path[0]:.4f} "
          f"{emp_path[2]:.4f}] exact [0.6667 0.3333]")
    print(f"cross-clique steps: q=1 {cross1:.4f}, q=8 {cross8:.4f}")
    print(f"SGNS: within {sgns_within:.4f} across "
          f"{sgns_across:.4f} gap {sgns_gap:.4f}")
    print(f"HS:   within {hs_within:.4f} across "
          f"{hs_across:.4f} gap {hs_gap:.4f}")
    print(f"huffman: depths {sorted(len(code) for code in codes)}, "
          f"Kraft 1.0, H {entropy:.4f} <= L {length:.4f}")
    print("star huffman: L = H = 2.0 bits")
    print(f"noise max deviation over 20000 draws: {noise_error:.4f}")
    print(f"no negatives: min cosine {min(all_pairs):.4f}, gap {flat_gap:.4f}")
    print(f"gradient error: sgns {sgns_error:.2e}, hs {hs_error:.2e}")
    print("node2vec demo passed")


if __name__ == "__main__":
    demo()
