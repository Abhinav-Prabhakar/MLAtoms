"""GraphSAGE — inductive node embeddings by neighbour aggregation.

Chapter:   15-graphs
Companion: graphsage.md
Tier 2 · 6 variants: mean, lstm, pool, gcn_agg, inductive, mini_batch
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("mean", "lstm", "pool", "gcn_agg", "inductive", "mini_batch")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function without overflow."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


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


class GraphSAGE:
    """One GraphSAGE layer followed by a linear classifier.

    `features` has shape (n, d) and `labels` has shape (n,) with -1 for an
    unlabelled node. The variant chooses the aggregator; `inductive` and
    `mini_batch` additionally cap the sampled neighbourhood. Training uses
    Adam on the labelled nodes.
    """

    def __init__(self, n: int, edges=(), features=None, labels=None, *,
                 n_classes: int, variant: str = "mean", hidden: int = 16,
                 agg_hidden: int = 8, max_neighbors: int | None = None,
                 batch_size: int = 16, epochs: int = 200, lr: float = 0.05,
                 weight_decay: float = 5e-4, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2:
            raise ValueError("n must be an integer >= 2")
        if (not isinstance(n_classes, (int, np.integer))
                or isinstance(n_classes, bool) or n_classes < 2):
            raise ValueError("n_classes must be an integer >= 2")
        if (not isinstance(hidden, (int, np.integer))
                or isinstance(hidden, bool) or hidden < 1):
            raise ValueError("hidden must be an integer >= 1")
        if (not isinstance(agg_hidden, (int, np.integer))
                or isinstance(agg_hidden, bool) or agg_hidden < 1):
            raise ValueError("agg_hidden must be an integer >= 1")
        if (not isinstance(batch_size, (int, np.integer))
                or isinstance(batch_size, bool) or batch_size < 1):
            raise ValueError("batch_size must be an integer >= 1")
        if (not isinstance(epochs, (int, np.integer))
                or isinstance(epochs, bool) or epochs < 1):
            raise ValueError("epochs must be an integer >= 1")
        if (not isinstance(seed, (int, np.integer))
                or isinstance(seed, bool) or seed < 0):
            raise ValueError("seed must be an integer >= 0")
        bad_max = (not isinstance(max_neighbors, (int, np.integer))
                   or isinstance(max_neighbors, bool) or max_neighbors < 1)
        if max_neighbors is not None and bad_max:
            raise ValueError("max_neighbors must be None or an integer >= 1")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not np.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite")
        self.n = int(n)
        self.n_classes = int(n_classes)
        self.variant = variant
        self.hidden = int(hidden)
        self.agg_hidden = int(agg_hidden)
        if max_neighbors is None and variant == "inductive":
            max_neighbors = 10
        if max_neighbors is None and variant == "mini_batch":
            max_neighbors = 5
        self.max_neighbors = max_neighbors
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.edges = _check_edges(edges, self.n)
        if len(self.edges) == 0:
            raise ValueError("graphsage needs at least one edge")

        if features is None:
            raise ValueError("features are required")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n or x.shape[1] < 1:
            raise ValueError(f"features must have shape ({self.n}, d), d >= 1")
        if not np.all(np.isfinite(x)):
            raise ValueError("features must be finite")
        self.features = x
        self.f = x.shape[1]
        self.mu = x.mean(axis=0)
        self.sigma = x.std(axis=0)
        self.sigma[self.sigma < 1e-12] = 1.0
        self.X = (x - self.mu) / self.sigma

        if labels is None:
            raise ValueError("labels are required")
        y = np.asarray(labels)
        if y.shape != (self.n,):
            raise ValueError(f"labels must have shape ({self.n},)")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be integers")
        y = y.astype(int)
        if y.min() < -1 or y.max() >= self.n_classes:
            raise ValueError(f"labels must lie in [-1, {self.n_classes})")
        self.labels = y

        self.nbrs = [[] for _ in range(self.n)]
        for i, j in self.edges:
            self.nbrs[i].append(int(j))
            self.nbrs[j].append(int(i))
        for nb in self.nbrs:
            nb.sort()
        self.params = self._init_params(np.random.default_rng(self.seed))
        self.loss_history = []
        self.steps = 0

    # -- input validation ----------------------------------------------------- #
    def _as_nodes(self, nodes) -> np.ndarray:
        a = np.asarray(nodes)
        if a.dtype == bool:
            raise ValueError("nodes must be integer indices, not a mask")
        if not np.issubdtype(a.dtype, np.integer):
            raise ValueError("nodes must be integers")
        a = a.astype(int).ravel()
        if a.size == 0:
            raise ValueError("at least one node is required")
        if a.min() < 0 or a.max() >= self.n:
            raise ValueError(f"nodes must lie in [0, {self.n})")
        return a

    def _init_params(self, rng) -> dict:
        p = {}
        f, h, a = self.f, self.hidden, self.agg_hidden
        if self.variant == "gcn_agg":
            p["W_gcn"] = rng.normal(0.0, np.sqrt(2.0 / f), (h, f))
            p["b_gcn"] = np.zeros(h)
        else:
            p["W_self"] = rng.normal(0.0, np.sqrt(2.0 / f), (h, f))
            p["b"] = np.zeros(h)
            if self.variant == "pool":
                p["W_pool"] = rng.normal(0.0, np.sqrt(2.0 / f), (a, f))
                p["b_pool"] = np.zeros(a)
                p["W_neigh"] = rng.normal(0.0, np.sqrt(2.0 / a), (h, a))
            elif self.variant == "lstm":
                p["W_x"] = rng.normal(0.0, 0.1, (4 * a, f))
                p["U_h"] = rng.normal(0.0, 0.1, (4 * a, a))
                p["b_lstm"] = np.zeros(4 * a)
                p["W_neigh"] = rng.normal(0.0, np.sqrt(2.0 / a), (h, a))
            else:
                p["W_neigh"] = rng.normal(0.0, np.sqrt(2.0 / f), (h, f))
        p["W_out"] = rng.normal(0.0, np.sqrt(2.0 / h),
                                (self.n_classes, h))
        p["b_out"] = np.zeros(self.n_classes)
        return p

    # -- neighbourhoods ------------------------------------------------------- #
    def _sample_list(self, nb, rng=None, shuffle: bool = False) -> list:
        nb = list(nb)
        if self.max_neighbors is not None and len(nb) > self.max_neighbors:
            if rng is None:
                nb = nb[:self.max_neighbors]
            else:
                nb = [int(x) for x in rng.choice(
                    nb, size=self.max_neighbors, replace=False)]
        if shuffle and len(nb) > 1:
            rng.shuffle(nb)
        return nb

    def _neighbors(self, v: int, rng=None, shuffle: bool = False) -> list:
        return self._sample_list(self.nbrs[v], rng, shuffle)

    def aggregate(self, nodes, nbr_lists) -> np.ndarray:
        """Aggregate neighbour features for an explicit batch.

        `nodes` has shape (m,), `nbr_lists` holds m neighbour lists.
        Returns shape (m, f) for `gcn_agg` and (m, agg_hidden) otherwise.
        """
        nodes = self._as_nodes(nodes)
        if len(nbr_lists) != nodes.size:
            raise ValueError("one neighbour list per node is required")
        for nb in nbr_lists:
            arr = np.asarray(nb)
            if arr.size and (not np.issubdtype(arr.dtype, np.integer)
                             or arr.min() < 0 or arr.max() >= self.n):
                raise ValueError("neighbours must be integer node indices")
        return self._aggregate(nodes, nbr_lists)[0]

    # -- aggregation ---------------------------------------------------------- #
    def _aggregate(self, nodes, nbr_lists, X=None) -> tuple:
        X = self.X if X is None else X
        p = self.params
        m = len(nodes)
        if self.variant == "gcn_agg":
            a = np.zeros((m, self.f))
            for k, v in enumerate(nodes):
                nb = nbr_lists[k]
                a[k] = ((X[v] + X[nb].sum(axis=0)) / (1.0 + len(nb))
                        if nb else X[v])
            return a, None
        if self.variant == "pool":
            a = np.zeros((m, self.agg_hidden))
            caches = []
            for k, nb in enumerate(nbr_lists):
                if not nb:
                    caches.append(None)
                    continue
                z = X[nb] @ p["W_pool"].T + p["b_pool"]
                pooled = _relu(z)
                j = pooled.argmax(axis=0)
                a[k] = pooled[j, np.arange(self.agg_hidden)]
                caches.append((nb, pooled, j))
            return a, caches
        if self.variant == "lstm":
            a = np.zeros((m, self.agg_hidden))
            caches = []
            for k, nb in enumerate(nbr_lists):
                if not nb:
                    caches.append(None)
                    continue
                out, cache = self._lstm_forward(X[nb])
                a[k] = out
                caches.append(cache)
            return a, caches
        a = np.zeros((m, self.f))
        for k, nb in enumerate(nbr_lists):
            if nb:
                a[k] = X[nb].mean(axis=0)
        return a, None

    def _lstm_forward(self, seq: np.ndarray) -> tuple:
        p = self.params
        a = self.agg_hidden
        h = np.zeros(a)
        c = np.zeros(a)
        cache = []
        for x in seq:
            z = p["W_x"] @ x + p["U_h"] @ h + p["b_lstm"]
            i = _sigmoid(z[:a])
            f = _sigmoid(z[a:2 * a])
            o = _sigmoid(z[2 * a:3 * a])
            g = np.tanh(z[3 * a:])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            cache.append((x, h, c, i, f, o, g, tc))
            h, c = h_new, c_new
        return h, cache

    def _lstm_backward(self, cache, dh: np.ndarray) -> tuple:
        p = self.params
        a = self.agg_hidden
        dW = np.zeros_like(p["W_x"])
        dU = np.zeros_like(p["U_h"])
        db = np.zeros_like(p["b_lstm"])
        dc = np.zeros(a)
        for x, h_prev, c_prev, i, f, o, g, tc in reversed(cache):
            do = dh * tc
            dc = dc + dh * o * (1.0 - tc * tc)
            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc = dc * f
            dz = np.concatenate([
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                do * o * (1.0 - o),
                dg * (1.0 - g * g),
            ])
            dW += np.outer(dz, x)
            dU += np.outer(dz, h_prev)
            db += dz
            dh = p["U_h"].T @ dz
        return dW, dU, db

    # -- forward and backward ------------------------------------------------- #
    def _forward(self, nodes, nbr_lists, X=None) -> tuple:
        X = self.X if X is None else X
        p = self.params
        nodes = np.asarray(nodes, dtype=int)
        a, agg_cache = self._aggregate(nodes, nbr_lists, X)
        if self.variant == "gcn_agg":
            h = _relu(a @ p["W_gcn"].T + p["b_gcn"])
        else:
            h = _relu(X[nodes] @ p["W_self"].T + a @ p["W_neigh"].T + p["b"])
        logits = h @ p["W_out"].T + p["b_out"]
        return logits, (nodes, a, h, agg_cache)

    def _backward(self, cache, dlogits: np.ndarray) -> dict:
        nodes, a, h, agg_cache = cache
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["W_out"] = dlogits.T @ h
        grads["b_out"] = dlogits.sum(axis=0)
        dh = dlogits @ p["W_out"]
        dpre = dh * (h > 0.0)
        if self.variant == "gcn_agg":
            grads["W_gcn"] = dpre.T @ a
            grads["b_gcn"] = dpre.sum(axis=0)
            return grads
        grads["W_self"] = dpre.T @ self.X[nodes]
        grads["W_neigh"] = dpre.T @ a
        grads["b"] = dpre.sum(axis=0)
        da = dpre @ p["W_neigh"]
        if self.variant == "pool":
            dW = np.zeros_like(p["W_pool"])
            db = np.zeros_like(p["b_pool"])
            for k, cache_k in enumerate(agg_cache):
                if cache_k is None:
                    continue
                nb, pooled, j = cache_k
                dz = np.zeros_like(pooled)
                for col in range(self.agg_hidden):
                    if pooled[j[col], col] > 0.0:
                        dz[j[col], col] = da[k, col]
                dW += dz.T @ self.X[nb]
                db += dz.sum(axis=0)
            grads["W_pool"] = dW
            grads["b_pool"] = db
        elif self.variant == "lstm":
            dW = np.zeros_like(p["W_x"])
            dU = np.zeros_like(p["U_h"])
            db = np.zeros_like(p["b_lstm"])
            for k, cache_k in enumerate(agg_cache):
                if cache_k is None:
                    continue
                gw, gu, gb = self._lstm_backward(cache_k, da[k])
                dW += gw
                dU += gu
                db += gb
            grads["W_x"] = dW
            grads["U_h"] = dU
            grads["b_lstm"] = db
        return grads

    def _cross_entropy(self, logits, nodes) -> float:
        y = self.labels[np.asarray(nodes, dtype=int)]
        mask = y >= 0
        if not mask.any():
            return 0.0
        z = logits[mask]
        z = z - z.max(axis=1, keepdims=True)
        prob = np.exp(z)
        prob /= prob.sum(axis=1, keepdims=True)
        rows = np.arange(prob.shape[0])
        return float(-np.mean(np.log(prob[rows, y[mask]] + 1e-12)))

    def loss(self, nodes, nbr_lists) -> float:
        """Cross-entropy of an explicit batch."""
        logits, _ = self._forward(nodes, nbr_lists)
        return self._cross_entropy(logits, nodes)

    def loss_and_grads(self, nodes, nbr_lists) -> tuple:
        """Cross-entropy and analytic gradients for an explicit batch."""
        logits, cache = self._forward(nodes, nbr_lists)
        nodes = np.asarray(nodes, dtype=int)
        y = self.labels[nodes]
        mask = y >= 0
        if not mask.any():
            zeros = {k: np.zeros_like(v) for k, v in self.params.items()}
            return 0.0, zeros
        z = logits[mask]
        z = z - z.max(axis=1, keepdims=True)
        prob = np.exp(z)
        prob /= prob.sum(axis=1, keepdims=True)
        rows = np.flatnonzero(mask)
        loss = float(-np.mean(np.log(prob[np.arange(rows.size), y[mask]]
                                      + 1e-12)))
        dlogits = np.zeros_like(logits)
        dlogits[rows] = prob
        dlogits[rows, y[mask]] -= 1.0
        dlogits /= rows.size
        return loss, self._backward(cache, dlogits)

    # -- training ------------------------------------------------------------- #
    def _adam(self, grads, state, step, b1, b2, eps) -> None:
        for k, g in grads.items():
            if k.startswith(("W", "U")):
                g = g + self.weight_decay * self.params[k]
            m, v = state[k]
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * g * g
            state[k] = (m, v)
            mhat = m / (1.0 - b1 ** step)
            vhat = v / (1.0 - b2 ** step)
            self.params[k] = self.params[k] - self.lr * mhat / (
                np.sqrt(vhat) + eps)

    def fit(self) -> GraphSAGE:
        """Train with Adam on the labelled nodes; returns self."""
        mask = self.labels >= 0
        if not mask.any():
            raise ValueError("at least one label is required")
        rng = np.random.default_rng(self.seed)
        state = {k: (np.zeros_like(v), np.zeros_like(v))
                 for k, v in self.params.items()}
        self.loss_history = []
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.steps = 0
        for _ in range(self.epochs):
            if self.variant == "mini_batch":
                order = rng.permutation(np.flatnonzero(mask))
                total = 0.0
                for start in range(0, len(order), self.batch_size):
                    batch = order[start:start + self.batch_size]
                    nbr_lists = [self._neighbors(int(v), rng) for v in batch]
                    loss, grads = self.loss_and_grads(batch, nbr_lists)
                    self.steps += 1
                    self._adam(grads, state, self.steps, b1, b2, eps)
                    total += loss * len(batch)
                self.loss_history.append(total / len(order))
            else:
                nodes = np.flatnonzero(mask)
                nbr_lists = [self._neighbors(int(v), rng,
                                             shuffle=self.variant == "lstm")
                             for v in nodes]
                loss, grads = self.loss_and_grads(nodes, nbr_lists)
                self.steps += 1
                self._adam(grads, state, self.steps, b1, b2, eps)
                self.loss_history.append(loss)
        return self

    # -- inference ------------------------------------------------------------ #
    def predict(self, nodes=None) -> np.ndarray:
        """Logits for the given nodes of the training graph."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        nbr_lists = [self._neighbors(int(v)) for v in nodes]
        logits, _ = self._forward(nodes, nbr_lists)
        return logits

    def embed(self, nodes=None) -> np.ndarray:
        """Hidden representation for the given nodes."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        nbr_lists = [self._neighbors(int(v)) for v in nodes]
        _, cache = self._forward(nodes, nbr_lists)
        return cache[2]

    def accuracy(self, nodes=None) -> float:
        """Accuracy on the labelled nodes in the given set."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        y = self.labels[nodes]
        mask = y >= 0
        if not mask.any():
            raise ValueError("no labels in the given nodes")
        pred = self.predict(nodes[mask]).argmax(axis=1)
        return float((pred == y[mask]).mean())

    def predict_graph(self, n: int, edges, features) -> np.ndarray:
        """Logits on a new graph, using the trained weights."""
        if (not isinstance(n, (int, np.integer)) or isinstance(n, bool)
                or n < 1):
            raise ValueError("n must be an integer >= 1")
        n = int(n)
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[0] != n or x.shape[1] != self.f:
            raise ValueError(f"features must have shape ({n}, {self.f})")
        if not np.all(np.isfinite(x)):
            raise ValueError("features must be finite")
        e = _check_edges(edges, n)
        adj = [[] for _ in range(n)]
        for i, j in e:
            adj[i].append(int(j))
            adj[j].append(int(i))
        for nb in adj:
            nb.sort()
        X = (x - self.mu) / self.sigma
        nodes = np.arange(n)
        nbr_lists = [self._sample_list(adj[v]) for v in nodes]
        logits, _ = self._forward(nodes, nbr_lists, X)
        return logits


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def _community_graph(n_per: int = 10, n_classes: int = 4,
                     p_in: float = 0.5, p_out: float = 0.02,
                     noise: float = 0.5, seed: int = 0) -> tuple:
    """A labelled graph with fixed class centres and random edges."""
    rng = np.random.default_rng(seed)
    n = n_per * n_classes
    labels = np.repeat(np.arange(n_classes), n_per)
    centers = 2.0 * np.eye(n_classes)
    features = centers[labels] + rng.normal(0.0, noise, (n, n_classes))
    edges = set()
    for c in range(n_classes):
        base = c * n_per
        for i in range(n_per):
            a, b = base + i, base + (i + 1) % n_per
            edges.add((min(a, b), max(a, b)))
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if labels[i] == labels[j] else p_out
            if rng.random() < p:
                edges.add((i, j))
    return n, sorted(edges), features, labels


def _gradient_error(model, nodes, nbr_lists, probes: int = 3) -> float:
    """Largest finite-difference error over a few coordinates per parameter."""
    _, grads = model.loss_and_grads(nodes, nbr_lists)
    worst = 0.0
    for key, grad in grads.items():
        flat = grad.ravel()
        for index in range(min(probes, flat.size)):
            where = np.unravel_index(index, grad.shape)
            old = model.params[key][where]
            eps = 1e-6
            model.params[key][where] = old + eps
            plus = model.loss(nodes, nbr_lists)
            model.params[key][where] = old - eps
            minus = model.loss(nodes, nbr_lists)
            model.params[key][where] = old
            fd = (plus - minus) / (2.0 * eps)
            worst = max(worst, abs(fd - flat[index]))
    return worst


def demo() -> None:
    n = 5
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)]
    features = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [-1.0, 0.5],
        [2.0, -1.0],
    ])
    labels = np.array([0, 0, 1, 1, -1])
    nodes = np.arange(n)
    nbrs = [[1, 3], [0, 2, 3], [1, 3], [0, 1, 2], []]

    print("== aggregators ==")
    mean = GraphSAGE(n, edges, features, labels, n_classes=2,
                     variant="mean", hidden=3, seed=0)
    a = mean.aggregate(nodes, nbrs)
    assert np.allclose(a[0], mean.X[[1, 3]].mean(axis=0))
    assert np.allclose(a[4], 0.0)

    gcn = GraphSAGE(n, edges, features, labels, n_classes=2,
                    variant="gcn_agg", hidden=3, seed=0)
    a = gcn.aggregate(nodes, nbrs)
    assert np.allclose(a[0], (gcn.X[0] + gcn.X[[1, 3]].sum(axis=0)) / 3.0)
    assert np.allclose(a[4], gcn.X[4])

    pool = GraphSAGE(n, edges, features, labels, n_classes=2,
                     variant="pool", hidden=3, agg_hidden=2, seed=0)
    a = pool.aggregate(nodes, nbrs)
    z = np.maximum(pool.X[[1, 3]] @ pool.params["W_pool"].T
                   + pool.params["b_pool"], 0.0)
    assert np.allclose(a[0], z.max(axis=0))
    assert np.allclose(a[4], 0.0)

    lstm = GraphSAGE(n, edges, features, labels, n_classes=2,
                     variant="lstm", hidden=3, agg_hidden=2, seed=0)
    one = [[1], [0], [1], [0], []]
    a, _ = lstm._aggregate(nodes, one)
    z = lstm.params["W_x"] @ lstm.X[1] + lstm.params["b_lstm"]
    h = lstm.agg_hidden
    i = _sigmoid(z[:h])
    o = _sigmoid(z[2 * h:3 * h])
    g = np.tanh(z[3 * h:])
    assert np.allclose(a[0], o * np.tanh(i * g))

    forward = lstm.aggregate(nodes, nbrs)
    reverse = lstm.aggregate(nodes, [nb[::-1] for nb in nbrs])
    assert not np.allclose(forward[0], reverse[0])
    for model in (mean, gcn, pool):
        left = model.aggregate(nodes, nbrs)
        right = model.aggregate(nodes, [nb[::-1] for nb in nbrs])
        assert np.allclose(left, right)
    solo = mean.predict_graph(3, [], np.zeros((3, 2)))
    assert solo.shape == (3, 2)

    print("  mean row 0 is the neighbour average; isolated row is zero")
    print("  gcn_agg row 0 averages self and neighbours; isolated row is self")
    print("  pool row 0 is the coordinate-wise max of the ReLU projections")
    print("  lstm row 0 matches o * tanh(i * g); reversing neighbours "
          "changes it")

    print("\n== gradients ==")
    print(f"  {'variant':10s} {'loss':>8s} {'max error':>10s}")
    for variant in VARIANTS:
        model = GraphSAGE(n, edges, features, labels, n_classes=2,
                          variant=variant, hidden=4, agg_hidden=3,
                          epochs=1, seed=0)
        batch = np.arange(n)
        nbr_lists = [model._neighbors(int(v)) for v in batch]
        loss, _ = model.loss_and_grads(batch, nbr_lists)
        error = _gradient_error(model, batch, nbr_lists)
        print(f"  {variant:10s} {loss:8.4f} {error:10.2e}")
        assert error < 1e-6

    print("\n== inductive node classification ==")
    n_a, edges_a, x_a, y_a = _community_graph(seed=0)
    n_b, edges_b, x_b, y_b = _community_graph(seed=1)
    held = np.array([c * 10 + 8 for c in range(4)]
                    + [c * 10 + 9 for c in range(4)])
    train = np.setdiff1d(np.arange(n_a), held)
    old2new = {int(old): new for new, old in enumerate(train)}
    train_edges = [(old2new[a], old2new[b]) for a, b in edges_a
                   if a in old2new and b in old2new]
    print(f"  {len(train)} labelled training nodes, {len(held)} held out, "
          f"{len(train_edges)} induced edges")
    print(f"  {'variant':10s} {'train':>6s} {'held-out':>8s} "
          f"{'new graph':>9s} {'loss':>14s}")
    runs = {}
    for variant in VARIANTS:
        kwargs = {}
        if variant == "mini_batch":
            kwargs = {"batch_size": 16, "max_neighbors": 5}
        elif variant == "inductive":
            kwargs = {"max_neighbors": 10}
        model = GraphSAGE(len(train), train_edges, x_a[train], y_a[train],
                          n_classes=4, variant=variant, hidden=16,
                          agg_hidden=8, epochs=200, lr=0.05, seed=0,
                          **kwargs).fit()
        train_acc = model.accuracy()
        held_acc = float((model.predict_graph(n_a, edges_a, x_a)[held]
                          .argmax(axis=1) == y_a[held]).mean())
        new_acc = float((model.predict_graph(n_b, edges_b, x_b)
                         .argmax(axis=1) == y_b).mean())
        first, last = model.loss_history[0], model.loss_history[-1]
        print(f"  {variant:10s} {train_acc:6.3f} {held_acc:8.3f} "
              f"{new_acc:9.3f} {first:6.4f} -> {last:.4f}")
        assert last < first
        assert train_acc == 1.0
        assert held_acc >= 0.9
        assert new_acc >= 0.9
        runs[variant] = model

    assert runs["mean"].steps == 200
    assert runs["mini_batch"].steps == 400
    assert runs["mini_batch"].max_neighbors == 5
    assert runs["inductive"].max_neighbors == 10
    assert np.allclose(runs["mean"].predict_graph(n_a, edges_a, x_a),
                       runs["inductive"].predict_graph(n_a, edges_a, x_a))
    assert runs["mean"].embed().shape == (len(train), 16)

    again = GraphSAGE(len(train), train_edges, x_a[train], y_a[train],
                      n_classes=4, variant="mean", hidden=16, agg_hidden=8,
                      epochs=200, lr=0.05, seed=0).fit()
    assert np.array_equal(again.predict(), runs["mean"].predict())
    assert np.allclose(again.loss_history, runs["mean"].loss_history)
    print("  mean and inductive agree; 200 full batches versus 400 "
          "mini-batches")

    print("\n== refusals ==")

    def build(**overrides):
        kwargs = dict(n=n, edges=edges, features=features, labels=labels,
                      n_classes=2)
        kwargs.update(overrides)
        return GraphSAGE(**kwargs)

    cases = [
        lambda: build(n=1),
        lambda: build(n=2.5),
        lambda: build(n=True),
        lambda: build(n_classes=1),
        lambda: build(n_classes=2.5),
        lambda: build(n_classes=True),
        lambda: build(hidden=0),
        lambda: build(agg_hidden=0),
        lambda: build(batch_size=0),
        lambda: build(epochs=0),
        lambda: build(seed=-1),
        lambda: build(max_neighbors=0),
        lambda: build(max_neighbors=2.5),
        lambda: build(lr=0.0),
        lambda: build(lr=np.nan),
        lambda: build(weight_decay=-1.0),
        lambda: build(variant="nope"),
        lambda: build(edges=edges + [(0, 0)]),
        lambda: build(edges=edges + [(0, 1)]),
        lambda: build(edges=[(0, 5)]),
        lambda: build(edges=[(0, 1.0)]),
        lambda: build(edges=[(0, 1, 2)]),
        lambda: build(edges=[]),
        lambda: build(features=None),
        lambda: build(features=features[:, 0]),
        lambda: build(features=features[:4]),
        lambda: build(features=np.full((n, 2), np.nan)),
        lambda: build(labels=None),
        lambda: build(labels=labels[:-1]),
        lambda: build(labels=labels.astype(float)),
        lambda: build(labels=labels + 2),
        lambda: build(labels=np.full(n, -1)).fit(),
        lambda: mean.predict(np.ones(n, dtype=bool)),
        lambda: mean.predict(np.array([5])),
        lambda: mean.predict(np.array([0.0])),
        lambda: mean.accuracy(np.array([4])),
        lambda: mean.aggregate(nodes, nbrs[:-1]),
        lambda: mean.aggregate(nodes, [[5], [0], [1], [2], []]),
        lambda: mean.predict_graph(2.5, edges, features),
        lambda: mean.predict_graph(0, edges, features),
        lambda: mean.predict_graph(n, edges, features[:4]),
        lambda: mean.predict_graph(n, edges, np.full((n, 2), np.nan)),
        lambda: mean.predict_graph(n, edges + [(0, 0)], features),
        lambda: mean.predict_graph(n, edges + [(0, 1)], features),
        lambda: mean.predict_graph(n, [(0, 1.0)], features),
        lambda: mean.predict_graph(n, [(0, 5)], features),
        lambda: mean.predict_graph(n, [(0, 1, 2)], features),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\ngraphsage demo passed")


if __name__ == "__main__":
    demo()
