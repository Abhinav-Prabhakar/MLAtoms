"""DeepWalk — random-walk embeddings and their matrix-factorisation view.

Chapter:   15-graphs
Companion: deepwalk.md
Tier 3 · 3 variants: deepwalk, truncated_walk, matrix_factorization
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("deepwalk", "truncated_walk", "matrix_factorization")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function without overflow."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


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
        raise ValueError("self-loops are not part of this graph")
    if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
        raise ValueError("duplicate edges; merge them first")
    return e


class DeepWalk:
    """Random-walk node embeddings with three views of the same object.

    `edges` is an undirected edge list on `n` nodes. The graph must have at
    least one edge and no isolated node. `deepwalk` samples walks and trains
    skip-gram with negative sampling. `truncated_walk` factorises the exact
    average of the first `walk_length` powers of the transition matrix.
    `matrix_factorization` applies the log-volume normalisation that makes
    the skip-gram objective a matrix factorisation, then factorises that.
    """

    def __init__(self, n: int, edges=(), *, variant: str = "deepwalk",
                 dim: int = 8, walk_length: int = 10,
                 walks_per_node: int = 10, window: int = 3,
                 negative: int = 5, epochs: int = 5, lr: float = 0.025,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2:
            raise ValueError("n must be an integer >= 2")
        if (not isinstance(dim, (int, np.integer))
                or isinstance(dim, bool) or dim < 1):
            raise ValueError("dim must be an integer >= 1")
        if dim > n:
            raise ValueError("dim must be at most n")
        if (not isinstance(walk_length, (int, np.integer))
                or isinstance(walk_length, bool) or walk_length < 1):
            raise ValueError("walk_length must be an integer >= 1")
        if variant == "deepwalk" and walk_length < 2:
            raise ValueError("deepwalk needs walk_length >= 2")
        if (not isinstance(walks_per_node, (int, np.integer))
                or isinstance(walks_per_node, bool) or walks_per_node < 1):
            raise ValueError("walks_per_node must be an integer >= 1")
        if (not isinstance(window, (int, np.integer))
                or isinstance(window, bool) or window < 1):
            raise ValueError("window must be an integer >= 1")
        if (not isinstance(negative, (int, np.integer))
                or isinstance(negative, bool) or negative < 1):
            raise ValueError("negative must be an integer >= 1")
        if (not isinstance(epochs, (int, np.integer))
                or isinstance(epochs, bool) or epochs < 1):
            raise ValueError("epochs must be an integer >= 1")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if (not isinstance(seed, (int, np.integer))
                or isinstance(seed, bool) or seed < 0):
            raise ValueError("seed must be an integer >= 0")
        self.n = int(n)
        self.variant = variant
        self.dim = int(dim)
        self.walk_length = int(walk_length)
        self.walks_per_node = int(walks_per_node)
        self.window = int(window)
        self.negative = int(negative)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.edges = _check_edges(edges, self.n)
        if len(self.edges) == 0:
            raise ValueError("at least one edge is required")

        self.adj = np.zeros((self.n, self.n))
        for i, j in self.edges:
            self.adj[int(i), int(j)] = 1.0
            self.adj[int(j), int(i)] = 1.0
        self.deg = self.adj.sum(axis=1)
        if self.deg.min() < 1.0:
            raise ValueError("every node must have at least one edge")
        self.transition = self.adj / self.deg[:, None]
        self.nbrs = [np.flatnonzero(self.adj[v]) for v in range(self.n)]

        self.noise = self.deg ** 0.75
        self.noise /= self.noise.sum()
        self.noise_cdf = np.cumsum(self.noise)
        self.noise_cdf[-1] = 1.0

        rng = np.random.default_rng(self.seed)
        self.W_in = rng.normal(0.0, 0.1, (self.n, self.dim))
        self.W_out = rng.normal(0.0, 0.1, (self.n, self.dim))
        self.embeddings = self.W_in.copy()
        self.loss_history = []
        self.steps = 0

    # -- helpers -------------------------------------------------------------- #
    def _as_nodes(self, nodes) -> np.ndarray:
        arr = np.asarray(nodes)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("nodes must be a non-empty 1-D sequence")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("nodes must be integers")
        arr = arr.astype(int)
        if arr.min() < 0 or arr.max() >= self.n:
            raise ValueError(f"nodes must lie in [0, {self.n})")
        if len(set(arr.tolist())) != len(arr):
            raise ValueError("nodes must be unique")
        return arr

    def _random_walks(self, rng) -> list:
        walks = []
        for _ in range(self.walks_per_node):
            for start in range(self.n):
                walk = [start]
                for _ in range(self.walk_length - 1):
                    walk.append(int(rng.choice(self.nbrs[walk[-1]])))
                walks.append(walk)
        return walks

    def _pairs(self, walks) -> list:
        pairs = []
        for walk in walks:
            for i, center in enumerate(walk):
                lo = max(0, i - self.window)
                hi = min(len(walk), i + self.window + 1)
                for j in range(lo, hi):
                    if j != i:
                        pairs.append((center, walk[j]))
        return pairs

    def _pair_loss_grads(self, center: int, context: int,
                         negatives) -> tuple:
        v = self.W_in[center]
        u = self.W_out[context]
        score = float(u @ v)
        loss = float(-_log_sigmoid(np.array(score)))
        d_pos = float(_sigmoid(np.array(score)) - 1.0)
        grad_v = d_pos * u
        grad_u = d_pos * v
        grad_neg = np.zeros((len(negatives), self.dim))
        for k, node in enumerate(negatives):
            score_k = float(self.W_out[node] @ v)
            loss -= float(_log_sigmoid(np.array(-score_k)))
            d_neg = float(_sigmoid(np.array(score_k)))
            grad_v = grad_v + d_neg * self.W_out[node]
            grad_neg[k] = d_neg * v
        return loss, grad_v, grad_u, grad_neg

    def _walk_matrix(self) -> np.ndarray:
        total = np.zeros((self.n, self.n))
        power = np.eye(self.n)
        for _ in range(self.walk_length):
            power = power @ self.transition
            total = total + power
        return total / self.walk_length

    def _netmf_matrix(self) -> np.ndarray:
        walk = self._walk_matrix()
        volume = float(self.deg.sum())
        scaled = (volume / self.negative) * walk / self.deg[None, :]
        return np.log(np.maximum(scaled, 1e-12))

    def _svd_embed(self, matrix: np.ndarray) -> np.ndarray:
        left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
        k = min(self.dim, len(singular))
        return left[:, :k] * np.sqrt(singular[:k])

    # -- training ------------------------------------------------------------- #
    def _fit_deepwalk(self) -> None:
        rng = np.random.default_rng(self.seed + 1)
        walks = self._random_walks(rng)
        pairs = self._pairs(walks)
        if not pairs:
            raise ValueError("no training pairs; increase walk_length")
        total = self.epochs * len(pairs)
        step = 0
        for _ in range(self.epochs):
            rng.shuffle(pairs)
            epoch_loss = 0.0
            for center, context in pairs:
                negatives = np.searchsorted(
                    self.noise_cdf, rng.random(self.negative))
                loss, grad_v, grad_u, grad_neg = self._pair_loss_grads(
                    center, context, negatives)
                lr = self.lr * max(0.05, 1.0 - step / total)
                self.W_in[center] -= lr * grad_v
                self.W_out[context] -= lr * grad_u
                for k, node in enumerate(negatives):
                    self.W_out[node] -= lr * grad_neg[k]
                epoch_loss += loss
                step += 1
            self.loss_history.append(epoch_loss / len(pairs))
        self.steps = step
        self.embeddings = self.W_in.copy()

    def fit(self) -> DeepWalk:
        """Compute embeddings for the selected variant."""
        if self.variant == "deepwalk":
            self._fit_deepwalk()
        elif self.variant == "truncated_walk":
            self.embeddings = self._svd_embed(self._walk_matrix())
            self.steps = 1
        else:
            self.embeddings = self._svd_embed(self._netmf_matrix())
            self.steps = 1
        return self

    # -- inspection ----------------------------------------------------------- #
    def similarity(self, nodes=None) -> np.ndarray:
        norm = np.linalg.norm(self.embeddings, axis=1)
        norm[norm < 1e-12] = 1.0
        unit = self.embeddings / norm[:, None]
        if nodes is None:
            return unit @ unit.T
        rows = self._as_nodes(nodes)
        return unit[rows] @ unit.T

    def nearest(self, node: int, k: int = 5) -> np.ndarray:
        if (not isinstance(node, (int, np.integer))
                or isinstance(node, bool) or node < 0 or node >= self.n):
            raise ValueError(f"node must be an integer in [0, {self.n})")
        if (not isinstance(k, (int, np.integer))
                or isinstance(k, bool) or k < 1 or k >= self.n):
            raise ValueError(f"k must be an integer in [1, {self.n})")
        sim = self.similarity([int(node)])[0]
        sim[int(node)] = -np.inf
        return np.argsort(-sim, kind="stable")[:k]


def _fmt(v: np.ndarray) -> str:
    return np.array2string(v, precision=4, suppress_small=True)


def _community_edges(n_cliques: int, size: int) -> list:
    edges = []
    for c in range(n_cliques):
        base = c * size
        for i in range(size):
            for j in range(i + 1, size):
                edges.append((base + i, base + j))
    for c in range(n_cliques - 1):
        edges.append((c * size, (c + 1) * size))
    return edges


def demo() -> None:
    print("== skip-gram gradients ==")
    path = [(0, 1), (1, 2), (2, 3)]
    sg = DeepWalk(4, path, variant="deepwalk", dim=2, walk_length=2,
                  walks_per_node=1, window=1, negative=2, epochs=1, seed=0)
    rng = np.random.default_rng(3)
    sg.W_in = rng.normal(size=(4, 2))
    sg.W_out = rng.normal(size=(4, 2))
    negatives = np.array([0, 3])
    _, grad_v, grad_u, grad_neg = sg._pair_loss_grads(1, 2, negatives)

    def pair_loss() -> float:
        return sg._pair_loss_grads(1, 2, negatives)[0]

    eps = 1e-6
    worst = 0.0
    for k in range(2):
        for matrix, row, analytic in ((sg.W_in, 1, grad_v),
                                      (sg.W_out, 2, grad_u),
                                      (sg.W_out, 0, grad_neg[0]),
                                      (sg.W_out, 3, grad_neg[1])):
            old = matrix[row, k]
            matrix[row, k] = old + eps
            hi = pair_loss()
            matrix[row, k] = old - eps
            lo = pair_loss()
            matrix[row, k] = old
            worst = max(worst, abs((hi - lo) / (2 * eps) - analytic[k]))
    assert worst < 1e-6
    print(f"  worst finite-difference error: {worst:.1e}")

    print("\n== random walk transitions ==")
    wm = DeepWalk(4, path, dim=2, walk_length=5, walks_per_node=2,
                  window=1, negative=1, epochs=1, seed=0)
    walks = wm._random_walks(np.random.default_rng(7))
    assert len(walks) == 8 and all(len(w) == 5 for w in walks)
    assert all(wm.adj[a, b] == 1.0 for w in walks
               for a, b in zip(w, w[1:], strict=False))
    assert sorted(w[0] for w in walks) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert np.allclose(wm.transition.sum(axis=1), 1.0)
    assert np.isclose(wm.noise.sum(), 1.0)
    assert np.isclose(wm.noise[0] / wm.noise[1], 0.5 ** 0.75)
    print(f"  {len(walks)} walks of length 5, every step on an edge")

    print("\n== truncated walk matrix ==")
    tw = DeepWalk(4, path, variant="truncated_walk", dim=2,
                  walk_length=3, seed=0)
    walk = tw._walk_matrix()
    row0 = np.array([1.0 / 6.0, 7.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0])
    assert np.allclose(walk[0], row0)
    assert np.isclose(walk[1, 2], 3.0 / 8.0)
    assert np.allclose(walk.sum(axis=1), 1.0)
    print(f"  row 0: {_fmt(walk[0])}")

    print("\n== NetMF normalisation ==")
    nm = DeepWalk(4, path, variant="matrix_factorization", dim=4,
                  walk_length=3, negative=1, seed=0)
    netmf = nm._netmf_matrix()
    assert np.isclose(netmf[0, 0], 0.0)
    assert np.isclose(netmf[0, 1], np.log(1.75))
    assert np.isclose(netmf[1, 2], np.log(1.125))
    assert np.isclose(netmf[0, 2], np.log(0.5))
    print("  M[0,1]=log(7/4), M[1,2]=log(9/8), M[0,0]=0")

    print("\n== exact SVD reconstruction ==")
    full = DeepWalk(4, path, variant="truncated_walk", dim=4,
                    walk_length=3, seed=0).fit()
    _, singular, vt = np.linalg.svd(full._walk_matrix())
    right = np.sqrt(singular)[:, None] * vt
    assert np.allclose(full.embeddings @ right, full._walk_matrix())
    low = DeepWalk(4, path, variant="truncated_walk", dim=2,
                   walk_length=3, seed=0).fit()
    resid = np.linalg.norm(
        full._walk_matrix() - low.embeddings @ right[:2])
    tail = np.sqrt((singular[2:] ** 2).sum())
    assert np.isclose(resid, tail)
    print(f"  rank-2 residual equals the discarded spectrum: {resid:.4f}")

    print("\n== community structure ==")
    edges = _community_edges(2, 5)
    dw = DeepWalk(10, edges, variant="deepwalk", dim=4, walk_length=10,
                  walks_per_node=5, window=2, negative=3, epochs=3,
                  seed=0).fit()
    assert dw.loss_history[-1] < dw.loss_history[0]
    sim = dw.similarity()
    within = np.mean([sim[i, j] for i in range(10) for j in range(10)
                      if i != j and (i < 5) == (j < 5)])
    across = np.mean([sim[i, j] for i in range(5) for j in range(5, 10)])
    assert within > 0.9 and across < 0.7
    print(f"  deepwalk            within={within:.3f} across={across:.3f}")
    for variant in ("truncated_walk", "matrix_factorization"):
        model = DeepWalk(10, edges, variant=variant, dim=4,
                         walk_length=3, seed=0).fit()
        same = all((int(model.nearest(v, 1)[0]) < 5) == (v < 5)
                   for v in range(10))
        assert same
        print(f"  {variant:20s} nearest neighbour in the same clique")

    print("\n== refusals ==")
    bad = [
        lambda: DeepWalk(4, path, variant="nope"),
        lambda: DeepWalk(1, []),
        lambda: DeepWalk(4, path, dim=5),
        lambda: DeepWalk(4, path, variant="deepwalk", walk_length=1),
        lambda: DeepWalk(4, [(0, 1), (2, 3)]),
        lambda: DeepWalk(4, []),
        lambda: DeepWalk(4, [(0, 0), (1, 2)]),
        lambda: DeepWalk(4, [(0, 1), (1, 0), (1, 2)]),
        lambda: DeepWalk(4, [(0, 1.5), (1, 2)]),
        lambda: DeepWalk(4, path, lr=0.0),
        lambda: DeepWalk(4, path, negative=0),
        lambda: DeepWalk(4, path, window=0),
        lambda: DeepWalk(4, path, walks_per_node=0),
        lambda: DeepWalk(4, path, seed=-1),
        lambda: DeepWalk(4, path).similarity([]),
        lambda: DeepWalk(4, path).similarity([0, 0]),
        lambda: DeepWalk(4, path).similarity([4]),
        lambda: DeepWalk(4, path).nearest(0, 0),
        lambda: DeepWalk(4, path).nearest(4, 2),
        lambda: DeepWalk(4, path).nearest(0, 4),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\ndeepwalk demo passed")


if __name__ == "__main__":
    demo()
