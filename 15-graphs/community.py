"""Community detection — modularity, Louvain, Leiden, Girvan-Newman, Infomap.

Chapter:   15-graphs
Companion: community.md
Tier 2 · 6 variants: louvain, leiden, girvan_newman, label_propagation,
infomap, modularity
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("louvain", "leiden", "girvan_newman", "label_propagation",
            "infomap", "modularity")


def nmi(a, b) -> float:
    """Normalised mutual information between two labelings (permutation-free)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D labelings of the same length")
    if a.size == 0:
        raise ValueError("labelings must be non-empty")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    cont = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(cont, (ai, bi), 1.0)
    p = cont / a.size
    pa = p.sum(axis=1)
    pb = p.sum(axis=0)
    nz = p > 0.0
    mi = float(np.sum(p[nz] * np.log(p[nz]
                                   / (pa[:, None] * pb[None, :])[nz])))
    ha = -float(np.sum(pa[pa > 0.0] * np.log(pa[pa > 0.0])))
    hb = -float(np.sum(pb[pb > 0.0] * np.log(pb[pb > 0.0])))
    if ha + hb == 0.0:
        return 1.0
    return 2.0 * mi / (ha + hb)


class Community:
    """Partition a fixed weighted graph into dense communities.

    `variant` selects the algorithm. `resolution` is the gamma of the
    modularity null model; `seed` makes the randomised sweeps reproducible.
    """

    def __init__(self, n: int, edges=(), weights=None, *,
                 variant: str = "louvain", resolution: float = 1.0,
                 seed: int = 0, max_iter: int = 100,
                 max_levels: int = 10, tol: float = 1e-10) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be an integer >= 1")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be an integer >= 1")
        if not isinstance(max_levels, (int, np.integer)) or max_levels < 1:
            raise ValueError("max_levels must be an integer >= 1")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not np.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("resolution must be positive and finite")
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("tol must be positive and finite")
        self.n = int(n)
        self.variant = variant
        self.resolution = float(resolution)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.max_levels = int(max_levels)
        self.tol = float(tol)
        self.edges, self.weights = self._check_edges(edges, weights)
        if len(self.edges) == 0:
            raise ValueError("community detection needs at least one edge")
        self.labels = None
        self.history: list = []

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
        a = np.zeros((self.n, self.n))
        i, j = self.edges[:, 0], self.edges[:, 1]
        a[i, j] = self.weights
        a[j, i] = self.weights
        return a

    def degrees(self) -> np.ndarray:
        """(n,) weighted degree, isolated nodes included."""
        return self.adjacency().sum(axis=1)

    def total_weight(self) -> float:
        """Total edge weight m; each undirected edge is counted once."""
        return float(self.weights.sum())

    def _canonical(self, labels) -> np.ndarray:
        y = np.asarray(labels)
        uniq, inv = np.unique(y, return_inverse=True)
        first = np.full(uniq.size, len(y), dtype=int)
        np.minimum.at(first, inv, np.arange(len(y)))
        order = np.argsort(first)
        rank = np.empty(uniq.size, dtype=int)
        rank[order] = np.arange(uniq.size)
        return rank[inv].astype(int)

    def _partition(self, labels) -> np.ndarray:
        if labels is None:
            if self.labels is None:
                raise RuntimeError("fit the model or pass a partition")
            return self.labels
        y = np.asarray(labels)
        if y.shape != (self.n,):
            raise ValueError(f"labels must have shape ({self.n},)")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be integers")
        return self._canonical(y.astype(int))

    def communities(self, labels=None) -> list:
        """Communities as lists of node indices, ordered by smallest node."""
        y = self._partition(labels)
        return [np.flatnonzero(y == c).tolist()
                for c in range(int(y.max()) + 1)]

    @property
    def n_communities(self) -> int:
        if self.labels is None:
            raise RuntimeError("fit the model first")
        return int(self.labels.max()) + 1

    def modularity(self, labels=None) -> float:
        """Newman modularity Q with resolution gamma."""
        y = self._partition(labels)
        a = self.adjacency()
        d = self.degrees()
        m = self.total_weight()
        q = 0.0
        for c in range(int(y.max()) + 1):
            nodes = np.flatnonzero(y == c)
            if nodes.size == 0:
                continue
            internal = 0.5 * float(a[np.ix_(nodes, nodes)].sum())
            deg = float(d[nodes].sum())
            q += internal / m - self.resolution * (deg / (2.0 * m)) ** 2
        return float(q)

    def modularity_matrix(self) -> np.ndarray:
        """(n, n) matrix B = A - gamma d d^T / (2m)."""
        d = self.degrees()
        m = self.total_weight()
        return self.adjacency() - self.resolution * np.outer(d, d) / (2.0 * m)

    # -- Louvain -------------------------------------------------------------- #
    def _local_moving(self, a, d, m, labels, rng) -> np.ndarray:
        labels = labels.copy()
        k = len(d)
        for _ in range(self.max_iter):
            moved = False
            order = rng.permutation(k)
            n_com = int(labels.max()) + 1
            tot = np.zeros(n_com)
            np.add.at(tot, labels, d)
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
                if best != cur:
                    tot[cur] -= d[i]
                    tot[best] += d[i]
                    labels[i] = best
                    moved = True
            if not moved:
                break
        return self._canonical(labels)

    def _aggregate(self, a, labels) -> tuple:
        k = int(labels.max()) + 1
        p = np.zeros((len(labels), k))
        p[np.arange(len(labels)), labels] = 1.0
        new_a = p.T @ a @ p
        return new_a, new_a.sum(axis=1)

    def louvain(self) -> np.ndarray:
        """Greedy modularity: local moving followed by aggregation."""
        a = self.adjacency()
        d = self.degrees()
        m = self.total_weight()
        labels = np.arange(self.n)
        orig = np.arange(self.n)
        rng = np.random.default_rng(self.seed)
        self.history = []
        for _ in range(self.max_levels):
            new = self._local_moving(a, d, m, labels, rng)
            orig = new[orig]
            q = self.modularity(orig)
            self.history.append((int(new.max()) + 1, q))
            if len(np.unique(new)) == len(d):
                break
            a, d = self._aggregate(a, new)
            labels = np.arange(len(d))
        best = orig
        best_q = self.modularity(orig)
        for cand in (np.zeros(self.n, dtype=int), np.arange(self.n)):
            q = self.modularity(cand)
            if q > best_q + self.tol:
                best, best_q = cand, q
        return self._canonical(best)

    def greedy_modularity(self) -> np.ndarray:
        """Newman's greedy merge: join the pair with the largest gain."""
        a = self.adjacency()
        d = self.degrees()
        m = self.total_weight()
        k = self.n
        labels = np.arange(k)
        cut = a.copy()
        deg = d.copy()
        best = labels.copy()
        best_q = self.modularity(labels)
        for _ in range(k - 1):
            pair = None
            best_gain = self.tol
            for i in range(k):
                if deg[i] <= 0.0:
                    continue
                for j in range(i + 1, k):
                    if deg[j] <= 0.0 or cut[i, j] <= 0.0:
                        continue
                    gain = (cut[i, j] / m
                            - self.resolution * deg[i] * deg[j]
                            / (2.0 * m * m))
                    if gain > best_gain:
                        best_gain = gain
                        pair = (i, j)
            if pair is None:
                break
            i, j = pair
            cut[i, :] += cut[j, :]
            cut[:, i] += cut[:, j]
            cut[i, i] = 0.0
            cut[j, :] = 0.0
            cut[:, j] = 0.0
            deg[i] += deg[j]
            deg[j] = 0.0
            labels[labels == j] = i
            q = self.modularity(labels)
            if q > best_q + self.tol:
                best_q = q
                best = labels.copy()
        return self._canonical(best)

    # -- label propagation ---------------------------------------------------- #
    def label_propagation(self) -> np.ndarray:
        """Raghavan et al.: adopt a heaviest neighbouring label, ties random."""
        a = self.adjacency()
        labels = np.arange(self.n)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.max_iter):
            changed = False
            for i in rng.permutation(self.n):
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
            if not changed:
                break
        return self._canonical(labels)

    # -- Infomap -------------------------------------------------------------- #
    def map_equation(self, labels=None) -> float:
        """Two-level map equation description length in bits."""
        y = self._partition(labels)
        a = self.adjacency()
        d = self.degrees()
        m = self.total_weight()
        p = d / (2.0 * m)
        k = int(y.max()) + 1
        q_c = np.zeros(k)
        p_c = np.zeros(k)
        for c in range(k):
            nodes = np.flatnonzero(y == c)
            outside = np.flatnonzero(y != c)
            q_c[c] = float(a[np.ix_(nodes, outside)].sum()) / (2.0 * m)
            p_c[c] = float(p[nodes].sum())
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

    def infomap(self) -> np.ndarray:
        """Greedy local moving on the two-level map equation."""
        a = self.adjacency()
        labels = np.arange(self.n)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.max_iter):
            changed = False
            for i in rng.permutation(self.n):
                cur = int(labels[i])
                cand = {cur}
                cand.update(int(x) for x in labels[np.flatnonzero(a[i] > 0.0)])
                best_c = cur
                best_val = float(self.map_equation(labels))
                for c in cand:
                    if c == cur:
                        continue
                    trial = labels.copy()
                    trial[i] = c
                    val = float(self.map_equation(trial))
                    if val < best_val - self.tol:
                        best_val = val
                        best_c = c
                if best_c != cur:
                    labels[i] = best_c
                    changed = True
            if not changed:
                break
        return self._canonical(labels)

    # -- Girvan-Newman -------------------------------------------------------- #
    def _components_labels(self, a) -> np.ndarray:
        labels = np.full(self.n, -1, dtype=int)
        c = 0
        for s in range(self.n):
            if labels[s] != -1:
                continue
            labels[s] = c
            stack = [s]
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(a[u] > 0.0):
                    if labels[v] == -1:
                        labels[v] = c
                        stack.append(int(v))
            c += 1
        return labels

    def edge_betweenness(self, a=None, edges=None) -> np.ndarray:
        """Brandes edge betweenness on the current (or supplied) graph.

        `edges` lists (i, j) pairs with i < j; the result has one entry per
        pair. Weights are similarities, so the shortest-path length of an
        edge is 1 / w.
        """
        if a is None:
            a = self.adjacency()
        if edges is None:
            edges = [(i, j) for i in range(self.n)
                     for j in range(i + 1, self.n) if a[i, j] > 0.0]
        n = self.n
        bc = np.zeros(len(edges))
        index = {e: k for k, e in enumerate(edges)}
        for s in range(n):
            dist = np.full(n, np.inf)
            sigma = np.zeros(n)
            pred = [[] for _ in range(n)]
            dist[s] = 0.0
            sigma[s] = 1.0
            visited = np.zeros(n, dtype=bool)
            order = []
            for _ in range(n):
                cand = np.where(visited, np.inf, dist)
                u = int(np.argmin(cand))
                if not np.isfinite(dist[u]):
                    break
                visited[u] = True
                order.append(u)
                for v in np.flatnonzero(a[u] > 0.0):
                    if visited[v]:
                        continue
                    nd = dist[u] + 1.0 / a[u, v]
                    if nd < dist[v] - 1e-12:
                        dist[v] = nd
                        sigma[v] = sigma[u]
                        pred[v] = [u]
                    elif abs(nd - dist[v]) <= 1e-12:
                        sigma[v] += sigma[u]
                        pred[v].append(u)
            delta = np.zeros(n)
            for u in reversed(order):
                for v in pred[u]:
                    c = sigma[v] / sigma[u] * (1.0 + delta[u])
                    delta[v] += c
                    key = (min(u, v), max(u, v))
                    bc[index[key]] += c
        return 0.5 * bc

    def girvan_newman(self) -> np.ndarray:
        """Remove the highest-betweenness edge and keep the best Q."""
        a = self.adjacency()
        edges = [(i, j) for i in range(self.n) for j in range(i + 1, self.n)
                 if a[i, j] > 0.0]
        best = self._components_labels(a)
        best_q = self.modularity(best)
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

    # -- Leiden --------------------------------------------------------------- #
    def _refine(self, a, d, m, labels, rng) -> np.ndarray:
        refined = np.full(len(d), -1, dtype=int)
        offset = 0
        for c in range(int(labels.max()) + 1):
            nodes = np.flatnonzero(labels == c)
            if nodes.size == 0:
                continue
            if nodes.size == 1:
                refined[nodes] = offset
                offset += 1
                continue
            sub = a[np.ix_(nodes, nodes)]
            sub_labels = self._local_moving(sub, d[nodes], m,
                                            np.arange(nodes.size), rng)
            refined[nodes] = sub_labels + offset
            offset += int(sub_labels.max()) + 1
        return refined

    def leiden(self) -> np.ndarray:
        """Louvain plus a connectivity refinement of the final partition."""
        coarse = self.louvain()
        refined = self._refine(self.adjacency(), self.degrees(),
                               self.total_weight(), coarse,
                               np.random.default_rng(self.seed))
        if self.modularity(refined) >= self.modularity(coarse) - self.tol:
            return self._canonical(refined)
        return self._canonical(coarse)

    def connected(self, labels=None) -> bool:
        """Whether every community induces a connected subgraph."""
        y = self._partition(labels)
        a = self.adjacency()
        for c in range(int(y.max()) + 1):
            nodes = np.flatnonzero(y == c)
            if nodes.size == 0:
                continue
            seen = {int(nodes[0])}
            stack = [int(nodes[0])]
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(a[u] > 0.0):
                    if y[v] == c and int(v) not in seen:
                        seen.add(int(v))
                        stack.append(int(v))
            if len(seen) != nodes.size:
                return False
        return True

    def fit(self) -> Community:
        """Run the chosen algorithm; returns self."""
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


# -- demo --------------------------------------------------------------------- #

def _two_cliques(k: int = 5) -> tuple:
    edges = []
    for c in range(2):
        b = c * k
        edges += [(b + i, b + j) for i in range(k) for j in range(i + 1, k)]
    edges.append((k - 1, k))
    return edges, np.repeat(np.arange(2), k)


def _ring(k: int = 4, size: int = 4) -> tuple:
    edges = []
    for c in range(k):
        b = c * size
        edges += [(b + i, b + j) for i in range(size)
                  for j in range(i + 1, size)]
        edges.append((b + size - 1, ((c + 1) % k) * size))
    return edges, np.repeat(np.arange(k), size)


def _karate() -> tuple:
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
             (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21),
             (0, 31), (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19),
             (1, 21), (1, 30), (2, 3), (2, 7), (2, 8), (2, 9), (2, 13),
             (2, 27), (2, 28), (2, 32), (3, 7), (3, 12), (3, 13), (4, 6),
             (4, 10), (5, 6), (5, 10), (5, 16), (6, 16), (8, 30), (8, 32),
             (8, 33), (9, 33), (13, 33), (14, 32), (14, 33), (15, 32),
             (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33),
             (21, 33), (22, 32), (22, 33), (23, 25), (23, 27), (23, 29),
             (23, 32), (24, 25), (24, 27), (24, 31), (25, 31), (26, 29),
             (26, 33), (27, 33), (28, 31), (28, 33), (29, 32), (29, 33),
             (30, 32), (30, 33), (31, 32), (31, 33), (32, 33)]
    truth = np.ones(34, dtype=int)
    truth[[0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 16, 17, 19, 21]] = 0
    return edges, truth


def demo() -> None:
    print("community detection demo")
    print("=" * 62)

    a = np.array([0, 0, 1, 1, 2, 2])
    renamed = np.array([7, 7, 3, 3, 1, 1])
    swapped = a[[0, 1, 4, 5, 2, 3]]
    assert abs(nmi(a, a) - 1.0) < 1e-12
    assert abs(nmi(a, renamed) - 1.0) < 1e-12
    assert abs(nmi(a, swapped) - 1.0) < 1e-12
    assert abs(nmi(a, np.zeros(6, dtype=int))) < 1e-12
    assert abs(nmi(a, renamed) - nmi(renamed, a)) < 1e-12
    print("nmi: identity 1.000000  constant 0.000000")

    edges, truth = _two_cliques()
    base = Community(10, edges)
    q = base.modularity(truth)
    assert abs(q - 19.0 / 42.0) < 1e-12
    assert base.total_weight() == 21.0
    print(f"two cliques: m=21 Q={q:.6f} (19/42)")

    ring_edges, ring_truth = _ring()
    ring = Community(16, ring_edges)
    qr = ring.modularity(ring_truth)
    assert abs(qr - 17.0 / 28.0) < 1e-12
    print(f"ring of K4:  m=28 Q={qr:.6f} (17/28)")

    b = base.modularity_matrix()
    assert np.allclose(b, b.T)
    assert np.allclose(b.sum(axis=1), 0.0, atol=1e-12)
    assert abs(float(b.sum())) < 1e-12
    print("modularity matrix: symmetric, every row sums to 0")

    wp = Community(4, [(0, 1), (1, 2), (2, 3)], weights=[1, 2, 3])
    assert np.allclose(wp.degrees(), [1, 3, 5, 3])
    assert abs(wp.modularity([0, 1, 2, 3]) + 11.0 / 36.0) < 1e-12
    assert abs(wp.modularity([0, 0, 1, 1]) - 1.0 / 9.0) < 1e-12
    print("weighted path: singletons -11/36  split 1/9")

    for g in (0.05, 0.5, 1.0, 1.5, 2.0):
        m = Community(10, edges, resolution=g)
        assert abs(m.modularity(truth) - (20.0 / 21.0 - g / 2.0)) < 1e-12
        assert abs(m.modularity(np.zeros(10, dtype=int)) - (1.0 - g)) < 1e-12
    assert 20.0 / 21.0 - 0.025 < 1.0 - 0.05
    assert 20.0 / 21.0 - 0.25 > 1.0 - 0.5
    print("resolution: Q_split=20/21-g/2, Q_one=1-g, crossover g=2/21")

    print("-" * 62)
    print("variant          Q        k   NMI     (two cliques)")
    for v in VARIANTS:
        m = Community(10, edges, variant=v, seed=0).fit()
        assert abs(m.modularity() - 19.0 / 42.0) < 1e-9
        assert abs(nmi(m.labels, truth) - 1.0) < 1e-12
        print(f"{v:16s} {m.modularity():.6f}  {m.n_communities}  "
              f"{nmi(m.labels, truth):.3f}")

    print("-" * 62)
    print("variant          Q        k   NMI     (ring of four K4)")
    for v in VARIANTS:
        m = Community(16, ring_edges, variant=v, seed=0).fit()
        assert abs(m.modularity() - 17.0 / 28.0) < 1e-9
        assert abs(nmi(m.labels, ring_truth) - 1.0) < 1e-12
        print(f"{v:16s} {m.modularity():.6f}  {m.n_communities}  "
              f"{nmi(m.labels, ring_truth):.3f}")

    print("-" * 62)
    kedges, ktruth = _karate()
    kbase = Community(34, kedges)
    assert len(kedges) == 78
    assert abs(kbase.modularity(ktruth) - 0.3588921761998685) < 1e-12
    print(f"karate: n=34 m=78  Q(truth)={kbase.modularity(ktruth):.6f}")
    print("variant          Q        k   NMI")
    for v in VARIANTS:
        m = Community(34, kedges, variant=v, seed=0).fit()
        print(f"{v:16s} {m.modularity():.6f}  {m.n_communities}  "
              f"{nmi(m.labels, ktruth):.3f}")

    print("-" * 62)
    print("louvain seed   Q        k")
    qs = []
    for s in range(6):
        m = Community(34, kedges, seed=s).fit()
        qs.append(m.modularity())
        print(f"  {s}            {m.modularity():.6f}  {m.n_communities}")
    assert max(qs) - min(qs) > 1e-3
    assert max(qs) > kbase.modularity(ktruth)

    print("-" * 62)
    p4 = Community(4, [(0, 1), (1, 2), (2, 3)])
    assert np.allclose(p4.edge_betweenness(), [3.0, 4.0, 3.0])
    star = Community(4, [(0, 1), (0, 2), (0, 3)])
    assert np.allclose(star.edge_betweenness(), [3.0, 3.0, 3.0])
    bc = base.edge_betweenness()
    pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)
             if base.adjacency()[i, j] > 0.0]
    bridge = pairs.index((4, 5))
    assert int(np.argmax(bc)) == bridge
    assert abs(bc[bridge] - 25.0) < 1e-12
    print(f"betweenness: P4 {p4.edge_betweenness().tolist()}  "
          f"star {star.edge_betweenness().tolist()}")
    print(f"two cliques: bridge (4,5) has max betweenness {bc[bridge]:.1f}")

    two = Community(2, [(0, 1)])
    assert abs(two.map_equation([0, 0]) - 1.0) < 1e-12
    assert abs(two.map_equation([0, 1]) - 3.0) < 1e-12
    one = base.map_equation(np.zeros(10, dtype=int))
    split = base.map_equation(truth)
    single = base.map_equation(np.arange(10))
    assert split < one < single
    print(f"map equation: split {split:.6f} < one {one:.6f} "
          f"< singleton {single:.6f}")

    e2 = ([(i, j) for i in range(4) for j in range(i + 1, 4)]
          + [(4 + i, 4 + j) for i in range(4) for j in range(i + 1, 4)]
          + [(3, 4)])
    m2 = Community(8, e2)
    coarse = np.zeros(8, dtype=int)
    refined = m2._refine(m2.adjacency(), m2.degrees(), m2.total_weight(),
                         coarse, np.random.default_rng(0))
    assert m2.modularity(refined) > m2.modularity(coarse)
    assert abs(m2.modularity(refined) - 11.0 / 26.0) < 1e-12
    print(f"refinement: one community Q=0 -> Q={m2.modularity(refined):.6f} "
          "(11/26)")

    g = Community(4, [(0, 1), (2, 3)])
    assert g.connected([0, 1, 0, 1]) is False
    assert g.connected([0, 0, 1, 1]) is True
    for v in VARIANTS:
        m = Community(16, ring_edges, variant=v, seed=0).fit()
        assert m.connected()
    print("connected: {0,2} split rejected; all six ring partitions connected")

    lp = Community(16, ring_edges, variant="label_propagation", seed=0).fit()
    adj = lp.adjacency()
    for i in range(16):
        counts: dict = {}
        for j in np.flatnonzero(adj[i] > 0.0):
            lab = int(lp.labels[j])
            counts[lab] = counts.get(lab, 0.0) + adj[i, j]
        assert counts[int(lp.labels[i])] >= max(counts.values()) - 1e-12
    print("label propagation: every node is at a local majority fixed point")

    lv = Community(34, kedges, seed=3)
    first = lv.fit().labels.copy()
    second = Community(34, kedges, seed=3).fit().labels.copy()
    assert np.array_equal(first, second)
    hist = lv.history
    assert all(hist[i + 1][1] >= hist[i][1] - 1e-9
               for i in range(len(hist) - 1))
    assert all(hist[i + 1][0] <= hist[i][0] for i in range(len(hist) - 1))
    print(f"louvain: deterministic, history {[(k, round(q, 4)) for k, q in hist]}")

    print("=" * 62)
    print("community demo passed")


if __name__ == "__main__":
    demo()
