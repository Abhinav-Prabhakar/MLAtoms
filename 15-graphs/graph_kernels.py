"""Graph kernels — whole-graph similarity without a GNN.

Chapter:   15-graphs
Companion: graph_kernels.md
Tier 3 · 4 variants: wl_subtree, random_walk, shortest_path, graphlet
"""

from __future__ import annotations

import itertools
import math
from collections import deque

import numpy as np

VARIANTS = ("wl_subtree", "random_walk", "shortest_path", "graphlet")


def _check_graph(graph) -> tuple:
    """Validate one (n, edges, labels) graph and normalise its arrays."""
    if not isinstance(graph, (tuple, list)) or len(graph) != 3:
        raise ValueError("a graph is a (n, edges, labels) triple")
    n, edges, labels = graph
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be an integer >= 1")
    n = int(n)
    e = np.asarray(list(edges))
    if e.size == 0:
        e = np.zeros((0, 2), dtype=int)
    elif e.ndim != 2 or e.shape[1] != 2:
        raise ValueError("edges must be a list of (i, j) pairs")
    if e.size and not np.issubdtype(e.dtype, np.integer):
        raise ValueError("edge endpoints must be integers")
    e = e.astype(int)
    if e.size and (e.min() < 0 or e.max() >= n):
        raise ValueError(f"edge endpoints must lie in [0, {n})")
    if e.size and np.any(e[:, 0] == e[:, 1]):
        raise ValueError("self-loops are not part of this graph")
    if len({(min(int(a), int(b)), max(int(a), int(b))) for a, b in e}) != len(e):
        raise ValueError("duplicate edges; merge them first")
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != n:
        raise ValueError(f"labels must have shape ({n},)")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be integers")
    return n, e, y.astype(int)


def _check_graphs(graphs) -> list:
    """Validate a non-empty list of labelled graphs."""
    if not isinstance(graphs, (tuple, list)) or len(graphs) == 0:
        raise ValueError("graphs must be a non-empty list")
    return [_check_graph(g) for g in graphs]


def _nbrs(n: int, edges: np.ndarray) -> list:
    """Neighbour lists excluding the node itself."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    return [np.asarray(a, dtype=int) for a in adj]


def _dense_adjacency(n: int, edges: np.ndarray) -> np.ndarray:
    a = np.zeros((n, n), dtype=float)
    for i, j in edges:
        a[int(i), int(j)] = 1.0
        a[int(j), int(i)] = 1.0
    return a


# -- Weisfeiler-Lehman subtree ------------------------------------------------- #


def _wl_histories(graphs, rounds: int, vocab=None, allow_new: bool = True):
    """Colour histories for every graph, sharing one colour vocabulary.

    Returns a list of per-graph histories, the vocabulary, and the number of
    colours. A colour that is absent from a fixed vocabulary is encoded as -1
    and later ignored.
    """
    if vocab is None:
        vocab = {}
    nbrs = [_nbrs(n, e) for n, e, _ in graphs]
    colours = []
    for n, _, labels in graphs:
        row = []
        for v in range(n):
            sig = (int(labels[v]),)
            if sig in vocab:
                row.append(vocab[sig])
            elif allow_new:
                row.append(vocab.setdefault(sig, len(vocab)))
            else:
                row.append(-1)
        colours.append(row)
    histories = [[list(row)] for row in colours]
    for _ in range(rounds):
        new = []
        for (n, _, _), nb, row in zip(graphs, nbrs, colours,
                                      strict=True):
            out = []
            for v in range(n):
                sig = (row[v], tuple(sorted(row[u] for u in nb[v])))
                if sig in vocab:
                    out.append(vocab[sig])
                elif allow_new:
                    out.append(vocab.setdefault(sig, len(vocab)))
                else:
                    out.append(-1)
            new.append(out)
        colours = new
        for g, row in enumerate(colours):
            histories[g].append(list(row))
    return histories, vocab, len(vocab)


def _wl_matrix(histories, width: int) -> np.ndarray:
    phi = np.zeros((len(histories), width))
    for g, levels in enumerate(histories):
        for row in levels:
            for colour in row:
                if colour >= 0:
                    phi[g, colour] += 1.0
    return phi


# -- random walk --------------------------------------------------------------- #


def _product_kernel(g1, g2, decay: float) -> float:
    """Exact random-walk kernel on the direct product graph."""
    n1, e1, l1 = g1
    n2, e2, l2 = g2
    a1 = _dense_adjacency(n1, e1)
    a2 = _dense_adjacency(n2, e2)
    product = np.kron(a1, a2)
    mask = np.array(
        [l1[i] == l2[j] for i in range(n1) for j in range(n2)], dtype=bool
    )
    if not mask.any():
        return 0.0
    product = product[np.ix_(mask, mask)]
    m = product.shape[0]
    radius = float(np.max(np.abs(np.linalg.eigvalsh(product))))
    if decay * radius >= 1.0:
        raise ValueError(
            "decay times the product spectral radius must be < 1"
        )
    rhs = np.ones(m)
    solution = np.linalg.solve(np.eye(m) - decay * product, rhs)
    return float(rhs @ solution)


# -- shortest path ------------------------------------------------------------- #


def _distances(n: int, edges: np.ndarray) -> np.ndarray:
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    d = np.full((n, n), np.inf)
    for s in range(n):
        d[s, s] = 0.0
        queue = deque([s])
        while queue:
            v = queue.popleft()
            for u in adj[v]:
                if np.isinf(d[s, u]):
                    d[s, u] = d[s, v] + 1.0
                    queue.append(u)
    return d


def _shortest_pairs(graph) -> list:
    """Connected unordered pairs as (distance, sorted label pair)."""
    n, e, labels = graph
    d = _distances(n, e)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(d[i, j]):
                pair = tuple(sorted((int(labels[i]), int(labels[j]))))
                out.append((float(d[i, j]), pair))
    return out


def _sp_kernel(g1, g2, gamma: float) -> float:
    pairs1 = _shortest_pairs(g1)
    pairs2 = _shortest_pairs(g2)
    total = 0.0
    for d1, p1 in pairs1:
        for d2, p2 in pairs2:
            if p1 == p2:
                total += np.exp(-gamma * (d1 - d2) ** 2)
    return float(total)


# -- graphlet ------------------------------------------------------------------ #


def _canonical_graphlet(adj: np.ndarray, k: int, cache: dict) -> tuple:
    """Lexicographically smallest upper triangle over all permutations."""
    key = tuple(int(x) for x in adj.ravel())
    if key in cache:
        return cache[key]
    best = None
    for perm in itertools.permutations(range(k)):
        bits = tuple(
            int(adj[perm[i], perm[j]])
            for i in range(k)
            for j in range(i + 1, k)
        )
        if best is None or bits < best:
            best = bits
    cache[key] = best
    return best


def _graphlet_vocab(graphs, k: int, cache: dict) -> dict:
    labels = set()
    for n, e, _ in graphs:
        if n < k:
            continue
        a = _dense_adjacency(n, e)
        for nodes in itertools.combinations(range(n), k):
            sub = a[np.ix_(nodes, nodes)]
            labels.add(_canonical_graphlet(sub, k, cache))
    return {lab: i for i, lab in enumerate(sorted(labels))}


def _graphlet_matrix(graphs, k: int, vocab: dict, cache: dict) -> np.ndarray:
    phi = np.zeros((len(graphs), len(vocab)))
    for g, (n, e, _) in enumerate(graphs):
        total = math.comb(n, k) if n >= k else 0
        if total == 0:
            continue
        a = _dense_adjacency(n, e)
        for nodes in itertools.combinations(range(n), k):
            sub = a[np.ix_(nodes, nodes)]
            lab = _canonical_graphlet(sub, k, cache)
            index = vocab.get(lab)
            if index is not None:
                phi[g, index] += 1.0 / total
    return phi


# -- kernel machine ------------------------------------------------------------ #


class GraphKernel:
    """Kernel ridge regression over one of four whole-graph kernels.

    `graphs` is a list of `(n, edges, labels)` triples and `labels` is the
    class of each graph. All kernels are positive semidefinite on graphs with
    a shared label vocabulary.

    - `wl_subtree` is the linear kernel on the concatenated 1-WL colour
      histograms of every round.
    - `random_walk` sums over pairs of walks of equal length in the direct
      product graph, with geometric discount `decay`.
    - `shortest_path` compares all pairs of connected shortest paths, with a
      Gaussian kernel on their lengths and an exact match on endpoint labels.
    - `graphlet` is the linear kernel on normalised induced-subgraph counts of
      size `k`.
    """

    def __init__(self, graphs, labels, *, n_classes: int,
                 variant: str = "wl_subtree", rounds: int = 3,
                 decay: float = 0.1, gamma: float = 1.0, k: int = 4,
                 ridge: float = 1e-3) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if (not isinstance(n_classes, (int, np.integer))
                or isinstance(n_classes, bool) or n_classes < 2):
            raise ValueError("n_classes must be an integer >= 2")
        if (not isinstance(rounds, (int, np.integer))
                or isinstance(rounds, bool) or rounds < 1):
            raise ValueError("rounds must be an integer >= 1")
        if not np.isfinite(decay) or not 0.0 < decay < 1.0:
            raise ValueError("decay must lie strictly between 0 and 1")
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be positive and finite")
        if k not in (3, 4, 5):
            raise ValueError("k must be 3, 4, or 5")
        if not np.isfinite(ridge) or ridge <= 0.0:
            raise ValueError("ridge must be positive and finite")

        self.graphs = _check_graphs(graphs)
        self.variant = variant
        self.n_classes = int(n_classes)
        self.rounds = int(rounds)
        self.decay = float(decay)
        self.gamma = float(gamma)
        self.k = int(k)
        self.ridge = float(ridge)

        y = np.asarray(labels)
        if y.ndim != 1 or len(y) != len(self.graphs):
            raise ValueError(f"labels must have shape ({len(self.graphs)},)")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be integers")
        y = y.astype(int)
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(f"labels must lie in [0, {self.n_classes})")
        self.labels = y

        self.wl_vocab = None
        self.graphlet_vocab = None
        self._graphlet_cache = {}
        self.phi_ = None
        if variant == "wl_subtree":
            histories, self.wl_vocab, width = _wl_histories(
                self.graphs, self.rounds)
            self.phi_ = _wl_matrix(histories, width)
        elif variant == "graphlet":
            self.graphlet_vocab = _graphlet_vocab(
                self.graphs, self.k, self._graphlet_cache)
            self.phi_ = _graphlet_matrix(
                self.graphs, self.k, self.graphlet_vocab,
                self._graphlet_cache)
        self.alpha = None
        self.train_kernel_ = None

    # -- feature maps --------------------------------------------------------- #
    def _features(self, graphs) -> np.ndarray:
        if self.variant == "wl_subtree":
            histories, _, _ = _wl_histories(
                graphs, self.rounds, self.wl_vocab, allow_new=False)
            return _wl_matrix(histories, len(self.wl_vocab))
        return _graphlet_matrix(
            graphs, self.k, self.graphlet_vocab, self._graphlet_cache)

    def kernel_matrix(self, a=None, b=None) -> np.ndarray:
        """Kernel matrix between two lists of graphs; defaults to training."""
        ga = self.graphs if a is None else _check_graphs(a)
        gb = ga if b is None else _check_graphs(b)
        if self.variant in ("wl_subtree", "graphlet"):
            phi_a = self._features(ga)
            phi_b = phi_a if b is None else self._features(gb)
            return phi_a @ phi_b.T
        out = np.empty((len(ga), len(gb)))
        for i, left in enumerate(ga):
            for j, right in enumerate(gb):
                if self.variant == "random_walk":
                    out[i, j] = _product_kernel(left, right, self.decay)
                else:
                    out[i, j] = _sp_kernel(left, right, self.gamma)
        return out

    # -- training ------------------------------------------------------------- #
    def fit(self) -> GraphKernel:
        """Solve the kernel ridge regression system."""
        k = self.kernel_matrix(self.graphs)
        k = 0.5 * (k + k.T)
        targets = np.zeros((len(self.graphs), self.n_classes))
        targets[np.arange(len(self.graphs)), self.labels] = 1.0
        system = k + self.ridge * np.eye(len(k))
        self.alpha = np.linalg.solve(system, targets)
        self.train_kernel_ = k
        return self

    def predict(self, graphs=None) -> np.ndarray:
        if self.alpha is None:
            raise ValueError("call fit before predict")
        if graphs is None:
            scores = self.train_kernel_ @ self.alpha
        else:
            k = self.kernel_matrix(graphs, self.graphs)
            scores = k @ self.alpha
        return scores.argmax(axis=1)

    def accuracy(self, graphs=None, labels=None) -> float:
        if graphs is None:
            if labels is None:
                y = self.labels
            else:
                y = np.asarray(labels)
                if y.shape != (len(self.graphs),):
                    raise ValueError(
                        f"labels must have shape ({len(self.graphs)},)")
        else:
            graphs = _check_graphs(graphs)
            if labels is None:
                raise ValueError("labels are required for new graphs")
            y = np.asarray(labels)
            if y.shape != (len(graphs),):
                raise ValueError(f"labels must have shape ({len(graphs)},)")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be integers")
        y = y.astype(int)
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(f"labels must lie in [0, {self.n_classes})")
        return float(np.mean(self.predict(graphs) == y))


def _path(n: int) -> tuple:
    return (n, [(i, i + 1) for i in range(n - 1)], np.zeros(n, dtype=int))


def _cycle(n: int) -> tuple:
    edges = [(i, (i + 1) % n) for i in range(n)]
    return (n, edges, np.zeros(n, dtype=int))


def _clique_star(core: str, which: int) -> tuple:
    """A four-node clique or star, with one of six shared attachments."""
    if core == "clique":
        base = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    else:
        base = [(0, 1), (0, 2), (0, 3)]
    attachments = (
        [(3, 4), (4, 5), (5, 6), (6, 7)],
        [(3, 4), (3, 5), (3, 6), (3, 7)],
        [(3, 4), (4, 5), (3, 6), (6, 7)],
        [(3, 4), (4, 5), (5, 6)],
        [(3, 4), (3, 5), (3, 6)],
        [(3, 4), (4, 5), (5, 6), (5, 7)],
    )
    edges = set(base)
    for a, b in attachments[which]:
        edges.add((min(a, b), max(a, b)))
    return (8, sorted(edges), np.zeros(8, dtype=int))


def _permute(graph, perm) -> tuple:
    n, edges, labels = graph
    out = [(int(perm[a]), int(perm[b])) for a, b in edges]
    out = [(min(a, b), max(a, b)) for a, b in out]
    new_labels = np.empty(n, dtype=int)
    for old, new in enumerate(perm):
        new_labels[new] = labels[old]
    return (n, sorted(out), new_labels)


def demo() -> None:
    print("== WL subtree closed forms ==")
    triangle = _cycle(3)
    path3 = _path(3)
    model = GraphKernel([triangle, path3], [0, 1], n_classes=2,
                        variant="wl_subtree", rounds=1)
    k = model.kernel_matrix()
    print(f"  triangle diagonal {k[0, 0]:.0f}, path diagonal {k[1, 1]:.0f}, "
          f"cross {k[0, 1]:.0f}")
    assert k[0, 0] == 18 and k[1, 1] == 14 and k[0, 1] == 12

    print("\n== random walk closed forms ==")
    decay = 0.05
    empty2 = (2, [], np.zeros(2, dtype=int))
    empty3 = (3, [], np.zeros(3, dtype=int))
    model = GraphKernel([empty2, empty3], [0, 0], n_classes=2,
                        variant="random_walk", decay=decay)
    k = model.kernel_matrix()
    print(f"  two empty graphs: {k[0, 0]:.0f}, {k[0, 1]:.0f}, {k[1, 1]:.0f}")
    assert k[0, 0] == 4 and k[0, 1] == 6 and k[1, 1] == 9
    edge = (2, [(0, 1)], np.zeros(2, dtype=int))
    model = GraphKernel([edge, edge], [0, 1], n_classes=2,
                        variant="random_walk", decay=decay)
    k = model.kernel_matrix()
    expected = 4.0 / (1.0 - decay)
    print(f"  edge against itself {k[0, 0]:.6f} (closed form {expected:.6f})")
    assert abs(k[0, 0] - expected) < 1e-12
    assert k[0, 0] == k[1, 1] == k[0, 1]

    print("\n== shortest path closed forms ==")
    gamma = 0.5
    two_edges = (4, [(0, 1), (2, 3)], np.zeros(4, dtype=int))
    model = GraphKernel([edge, two_edges, path3], [0, 0, 0], n_classes=2,
                        variant="shortest_path", gamma=gamma)
    k = model.kernel_matrix()
    expected = 5.0 + 4.0 * np.exp(-gamma)
    print(f"  edge {k[0, 0]:.1f}, two edges {k[1, 1]:.1f}, "
          f"edge to two edges {k[0, 1]:.1f}")
    print(f"  three-node path diagonal {k[2, 2]:.6f} "
          f"(closed form {expected:.6f})")
    assert k[0, 0] == 1.0 and k[1, 1] == 4.0 and k[0, 1] == 2.0
    assert abs(k[2, 2] - expected) < 1e-12

    print("\n== graphlet blind spot ==")
    tree = (5, [(0, 1), (1, 2), (0, 3), (0, 4)], np.zeros(5, dtype=int))
    cycle_plus = (5, [(0, 2), (2, 1), (1, 3), (3, 0)], np.zeros(5, dtype=int))
    three = GraphKernel([tree, cycle_plus], [0, 1], n_classes=2,
                        variant="graphlet", k=3)
    four = GraphKernel([tree, cycle_plus], [0, 1], n_classes=2,
                       variant="graphlet", k=4)
    k3 = three.kernel_matrix()
    k4 = four.kernel_matrix()
    assert np.allclose(three.phi_[0], three.phi_[1])
    assert k3[0, 0] == k3[0, 1] == k3[1, 1]
    assert not np.allclose(four.phi_[0], four.phi_[1])
    assert k4[0, 1] < k4[0, 0]
    print(f"  k=3: identical features, all kernel entries {k3[0, 0]:.2f}")
    print(f"  k=4: cross {k4[0, 1]:.2f}, diagonals {k4[0, 0]:.2f} and "
          f"{k4[1, 1]:.2f}")

    print("\n== positive semidefiniteness ==")
    graphs = ([_clique_star("clique", i) for i in range(3)]
              + [_clique_star("star", i) for i in range(3)])
    labels6 = np.array([0, 0, 0, 1, 1, 1])
    configs = (
        ("wl_subtree", {"rounds": 2}),
        ("random_walk", {"decay": 0.05}),
        ("shortest_path", {"gamma": 0.5}),
        ("graphlet", {"k": 4}),
    )
    for variant, kwargs in configs:
        model = GraphKernel(graphs, labels6, n_classes=2, variant=variant,
                            **kwargs)
        k = model.kernel_matrix()
        assert np.allclose(k, k.T)
        eigenvalue = float(np.linalg.eigvalsh(0.5 * (k + k.T)).min())
        assert eigenvalue > -1e-9
        print(f"  {variant:13s} minimum eigenvalue {eigenvalue:.1e}")

    print("\n== permutation invariance ==")
    left = _clique_star("clique", 0)
    right = _clique_star("star", 0)
    perm = [3, 0, 2, 1, 5, 4, 7, 6]
    moved = _permute(left, perm)
    for variant, kwargs in configs:
        model = GraphKernel([left], [0], n_classes=2, variant=variant,
                            **kwargs)
        original = model.kernel_matrix([left], [right])[0, 0]
        shuffled = model.kernel_matrix([moved], [right])[0, 0]
        assert abs(original - shuffled) < 1e-12
        print(f"  {variant:13s} {original:.6f} either way")

    print("\n== clique versus star classification ==")
    graphs = ([_clique_star("clique", i) for i in range(6)]
              + [_clique_star("star", i) for i in range(6)])
    labels = np.array([0] * 6 + [1] * 6)
    train = [0, 1, 2, 3, 6, 7, 8, 9]
    test = [4, 5, 10, 11]
    train_graphs = [graphs[i] for i in train]
    test_graphs = [graphs[i] for i in test]
    for variant, kwargs in configs:
        net = GraphKernel(train_graphs, labels[train], n_classes=2,
                          variant=variant, **kwargs).fit()
        tr = net.accuracy()
        te = net.accuracy(test_graphs, labels[test])
        assert tr == 1.0 and te == 1.0
        print(f"  {variant:13s} train={tr:.3f} test={te:.3f}")

    print("\n== refusals ==")
    g = _path(3)
    bad = [
        lambda: GraphKernel([], []),
        lambda: GraphKernel([g], [0, 1]),
        lambda: GraphKernel([g], [5]),
        lambda: GraphKernel([g], [0], n_classes=1),
        lambda: GraphKernel([g], [0], variant="nope"),
        lambda: GraphKernel([g], [0], rounds=0),
        lambda: GraphKernel([g], [0], decay=0.0),
        lambda: GraphKernel([g], [0], decay=1.0),
        lambda: GraphKernel([g], [0], gamma=0.0),
        lambda: GraphKernel([g], [0], k=2),
        lambda: GraphKernel([g], [0], k=6),
        lambda: GraphKernel([g], [0], ridge=0.0),
        lambda: GraphKernel([(0, [], np.zeros(0, dtype=int))], [0]),
        lambda: GraphKernel(
            [(3, [(0, 0), (1, 2)], np.zeros(3, dtype=int))], [0]),
        lambda: GraphKernel(
            [(3, [(0, 1), (1, 0)], np.zeros(3, dtype=int))], [0]),
        lambda: GraphKernel(
            [(3, [(0, 3)], np.zeros(3, dtype=int))], [0]),
        lambda: GraphKernel(
            [(3, [(0, 1)], np.zeros((3, 1), dtype=int))], [0]),
        lambda: GraphKernel(
            [(3, [(0, 1)], np.array([0.0, 1.0, 0.0]))], [0]),
        lambda: GraphKernel([g], [0]).accuracy([g], [0, 1]),
        lambda: GraphKernel([g], [0]).accuracy([g], [5]),
        lambda: GraphKernel([g], [0]).accuracy([g]),
        lambda: GraphKernel([g], [0]).kernel_matrix(
            [(0, [], np.zeros(0, dtype=int))]),
        lambda: GraphKernel([g], [0]).predict(),
        lambda: GraphKernel([g], [0]).accuracy(None, [0, 1]),
        lambda: GraphKernel(
            [(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)],
              np.zeros(4, dtype=int))],
            [0], variant="random_walk", decay=0.9).kernel_matrix(),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\ngraph_kernels demo passed")


if __name__ == "__main__":
    demo()
