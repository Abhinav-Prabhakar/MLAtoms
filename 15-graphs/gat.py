"""Graph attention network — learned neighbour weights and multi-head pooling.

Chapter:   15-graphs
Companion: gat.md
Tier 2 · 5 variants: gat, gatv2, multi_head, edge_features, sparse
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("gat", "gatv2", "multi_head", "edge_features", "sparse")


def _elu(x: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=float, copy=True)
    neg = out < 0.0
    out[neg] = np.exp(out[neg]) - 1.0
    return out


def _elu_grad(x: np.ndarray) -> np.ndarray:
    g = np.ones_like(x, dtype=float)
    neg = x < 0.0
    g[neg] = np.exp(x[neg])
    return g


def _leaky(x: np.ndarray, slope: float) -> np.ndarray:
    return np.where(x >= 0.0, x, slope * x)


def _leaky_grad(x: np.ndarray, slope: float) -> np.ndarray:
    return np.where(x >= 0.0, 1.0, slope)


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
        raise ValueError("self-loops are added by the layer, not the input")
    if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
        raise ValueError("duplicate edges; merge them first")
    return e


class GAT:
    """One graph-attention layer with a linear softmax readout.

    `features` has shape (n, d), `labels` has shape (n,) with -1 for an
    unlabelled node, and `n_classes` is the number of classes. Every node
    attends to itself and to its neighbours. The variant selects the scoring
    function, the head readout, edge conditioning, or top-k sparsification.
    """

    def __init__(self, n: int, edges=(), features=None, labels=None, *,
                 n_classes=None, variant: str = "gat", hidden: int = 8,
                 heads=None, top_k=None, edge_features=None,
                 epochs: int = 200, lr: float = 0.05,
                 weight_decay: float = 5e-4, leaky_slope: float = 0.2,
                 seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be an integer >= 1")
        if (not isinstance(hidden, (int, np.integer))
                or isinstance(hidden, bool) or hidden < 1):
            raise ValueError("hidden must be an integer >= 1")
        if heads is None:
            heads = 4 if variant == "multi_head" else 1
        if (not isinstance(heads, (int, np.integer))
                or isinstance(heads, bool) or heads < 1):
            raise ValueError("heads must be an integer >= 1")
        if variant != "multi_head" and heads != 1:
            raise ValueError("heads > 1 belongs to the multi_head variant")
        if (not isinstance(epochs, (int, np.integer))
                or isinstance(epochs, bool) or epochs < 1):
            raise ValueError("epochs must be an integer >= 1")
        if (not isinstance(seed, (int, np.integer))
                or isinstance(seed, bool) or seed < 0):
            raise ValueError("seed must be an integer >= 0")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not np.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite")
        if not np.isfinite(leaky_slope) or not 0.0 < leaky_slope < 1.0:
            raise ValueError("leaky_slope must lie strictly between 0 and 1")
        if n_classes is None:
            raise ValueError("n_classes is required")
        if (not isinstance(n_classes, (int, np.integer))
                or isinstance(n_classes, bool) or n_classes < 2):
            raise ValueError("n_classes must be an integer >= 2")
        self.n = int(n)
        self.variant = variant
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.out_dim = (self.hidden if variant == "multi_head"
                        else self.heads * self.hidden)
        self.n_classes = int(n_classes)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.leaky_slope = float(leaky_slope)
        self.seed = int(seed)
        self.edges = _check_edges(edges, self.n)

        if features is None:
            raise ValueError("features are required")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n or x.shape[1] < 1:
            raise ValueError(f"features must have shape ({self.n}, d), d >= 1")
        if not np.all(np.isfinite(x)):
            raise ValueError("features must be finite")
        self.features = x
        self.mu = x.mean(axis=0)
        self.sigma = x.std(axis=0)
        self.sigma[self.sigma < 1e-12] = 1.0
        self.X = (x - self.mu) / self.sigma
        self.f = x.shape[1]

        if labels is None:
            y = -np.ones(self.n, dtype=int)
        else:
            y = np.asarray(labels)
            if y.shape != (self.n,):
                raise ValueError(f"labels must have shape ({self.n},)")
            if not np.issubdtype(y.dtype, np.integer):
                raise ValueError("labels must be integers")
            y = y.astype(int)
            if y.min() < -1 or y.max() >= self.n_classes:
                raise ValueError(f"labels must lie in [-1, {self.n_classes})")
        self.labels = y

        if variant == "edge_features":
            if edge_features is None:
                raise ValueError("edge_features are required for this variant")
            e = np.asarray(edge_features, dtype=float)
            if e.ndim != 2 or e.shape[0] != len(self.edges) or e.shape[1] < 1:
                raise ValueError(
                    "edge_features must have shape (len(edges), f_e), f_e >= 1")
            if not np.all(np.isfinite(e)):
                raise ValueError("edge_features must be finite")
            self.edge_feat = e
            self.edge_dim = e.shape[1]
        else:
            if edge_features is not None:
                raise ValueError(
                    "edge_features belong to the edge_features variant")
            self.edge_feat = None
            self.edge_dim = 0

        if variant == "sparse":
            if top_k is None:
                top_k = 2
            if (not isinstance(top_k, (int, np.integer))
                    or isinstance(top_k, bool) or top_k < 1):
                raise ValueError("top_k must be an integer >= 1")
            self.top_k = int(top_k)
        else:
            if top_k is not None:
                raise ValueError("top_k belongs to the sparse variant")
            self.top_k = None

        self.nbrs = [[v] for v in range(self.n)]
        for i, j in self.edges:
            self.nbrs[int(i)].append(int(j))
            self.nbrs[int(j)].append(int(i))
        for nb in self.nbrs:
            nb.sort()
        self.edge_row = {
            (min(int(i), int(j)), max(int(i), int(j))): k
            for k, (i, j) in enumerate(self.edges)
        }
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
        K, h, d = self.heads, self.hidden, self.f
        p = {}
        if self.variant == "gatv2":
            p["W_l"] = rng.normal(0.0, np.sqrt(2.0 / d), (K, h, d))
            p["W_r"] = rng.normal(0.0, np.sqrt(2.0 / d), (K, h, d))
            p["b"] = np.zeros((K, h))
            p["a"] = rng.normal(0.0, 0.1, (K, h))
        else:
            p["W"] = rng.normal(0.0, np.sqrt(2.0 / d), (K, h, d))
            p["b"] = np.zeros((K, h))
            width = 2 * h + self.edge_dim
            p["a"] = rng.normal(0.0, 0.1, (K, width))
        p["W_out"] = rng.normal(0.0, np.sqrt(2.0 / self.out_dim),
                                (self.n_classes, self.out_dim))
        p["b_out"] = np.zeros(self.n_classes)
        return p

    def _edge_vector(self, v: int, u: int) -> np.ndarray:
        if self.variant != "edge_features" or u == v:
            return np.zeros(self.edge_dim)
        return self.edge_feat[self.edge_row[(min(v, u), max(v, u))]]

    # -- forward -------------------------------------------------------------- #
    def _forward(self, nodes) -> tuple:
        nodes = self._as_nodes(nodes)
        p = self.params
        h = self.hidden
        if self.variant == "gatv2":
            P_l = np.einsum("khd,nd->knh", p["W_l"], self.X)
            P_l = P_l + p["b"][:, None, :]
            P_r = np.einsum("khd,nd->knh", p["W_r"], self.X)
            proj = (P_l, P_r)
        else:
            P = np.einsum("khd,nd->knh", p["W"], self.X)
            P = P + p["b"][:, None, :]
            proj = P
        caches = []
        h_pre = np.empty((len(nodes), self.out_dim))
        for i, v in enumerate(nodes):
            nb = np.asarray(self.nbrs[v], dtype=int)
            deg = nb.size
            if self.variant == "gatv2":
                q = P_l[:, v, :][:, None, :] + P_r[:, nb, :]
                r = _leaky(q, self.leaky_slope)
                s = np.einsum("kdh,kh->kd", r, p["a"])
                e = np.zeros((deg, 0))
            else:
                a_l = p["a"][:, :h]
                a_r = p["a"][:, h:2 * h]
                q = np.einsum("kh,kh->k", P[:, v, :], a_l)[:, None]
                q = q + np.einsum("knh,kh->kn", P[:, nb, :], a_r)
                if self.variant == "edge_features":
                    e = np.stack([self._edge_vector(int(v), int(u))
                                  for u in nb])
                    q = q + np.einsum("kf,nf->kn", p["a"][:, 2 * h:], e)
                else:
                    e = np.zeros((deg, 0))
                s = _leaky(q, self.leaky_slope)
            if self.variant == "sparse" and self.top_k < deg:
                keep = np.argpartition(s, -self.top_k, axis=1)[:, -self.top_k:]
                masked = np.full_like(s, -np.inf)
                np.put_along_axis(
                    masked, keep, np.take_along_axis(s, keep, axis=1),
                    axis=1)
                s = masked
            s = s - s.max(axis=1, keepdims=True)
            alpha = np.exp(s)
            alpha /= alpha.sum(axis=1, keepdims=True)
            if self.variant == "gatv2":
                o = np.einsum("kd,kdh->kh", alpha, P_r[:, nb, :])
            else:
                o = np.einsum("kd,kdh->kh", alpha, P[:, nb, :])
            h_pre[i] = (o.mean(axis=0) if self.variant == "multi_head"
                        else o.ravel())
            caches.append((int(v), nb, q, alpha, e))
        H = _elu(h_pre)
        logits = H @ p["W_out"].T + p["b_out"]
        return logits, (nodes, caches, h_pre, proj)

    # -- backward ------------------------------------------------------------- #
    def _backward(self, cache, dlogits: np.ndarray) -> dict:
        nodes, caches, h_pre, proj = cache
        p = self.params
        K, h = self.heads, self.hidden
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        H = _elu(h_pre)
        grads["W_out"] = dlogits.T @ H
        grads["b_out"] = dlogits.sum(axis=0)
        dh = dlogits @ p["W_out"] * _elu_grad(h_pre)
        if self.variant == "gatv2":
            P_l, P_r = proj
            dP_l = np.zeros_like(P_l)
            dP_r = np.zeros_like(P_r)
        else:
            P = proj
            dP = np.zeros_like(P)
        for i, (v, nb, q, alpha, e) in enumerate(caches):
            do = (np.tile(dh[i] / K, (K, 1))
                  if self.variant == "multi_head"
                  else dh[i].reshape(K, h))
            for k in range(K):
                P_nb = (P_r[k, nb, :] if self.variant == "gatv2"
                        else P[k, nb, :])
                dalpha = P_nb @ do[k]
                ds = alpha[k] * (dalpha - alpha[k] @ dalpha)
                if self.variant == "gatv2":
                    dP_r[k, nb, :] += alpha[k][:, None] * do[k]
                    da = ds @ _leaky(q[k], self.leaky_slope)
                    dr = ds[:, None] * p["a"][k]
                    dq = dr * _leaky_grad(q[k], self.leaky_slope)
                    grads["a"][k] += da
                    dP_l[k, v, :] += dq.sum(axis=0)
                    dP_r[k, nb, :] += dq
                else:
                    dP[k, nb, :] += alpha[k][:, None] * do[k]
                    dq = ds * _leaky_grad(q[k], self.leaky_slope)
                    grads["a"][k, :h] += dq.sum() * P[k, v, :]
                    grads["a"][k, h:2 * h] += dq @ P[k, nb, :]
                    if self.variant == "edge_features":
                        grads["a"][k, 2 * h:] += dq @ e
                    dP[k, v, :] += dq.sum() * p["a"][k, :h]
                    dP[k, nb, :] += dq[:, None] * p["a"][k, h:2 * h]
        if self.variant == "gatv2":
            grads["W_l"] = np.einsum("knh,nd->khd", dP_l, self.X)
            grads["W_r"] = np.einsum("knh,nd->khd", dP_r, self.X)
            grads["b"] = dP_l.sum(axis=1)
        else:
            grads["W"] = np.einsum("knh,nd->khd", dP, self.X)
            grads["b"] = dP.sum(axis=1)
        return grads

    # -- loss and training ---------------------------------------------------- #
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

    def loss(self, nodes=None) -> float:
        """Mean cross-entropy over the labelled rows of `nodes`."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        logits, _ = self._forward(nodes)
        return self._cross_entropy(logits, nodes)

    def loss_and_grads(self, nodes=None) -> tuple:
        """Cross-entropy and analytic gradients for a node subset."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        logits, cache = self._forward(nodes)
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

    def fit(self) -> GAT:
        """Full-batch Adam on the labelled nodes; returns self."""
        mask = self.labels >= 0
        if not mask.any():
            raise ValueError("at least one label is required")
        nodes = np.flatnonzero(mask)
        state = {k: (np.zeros_like(v), np.zeros_like(v))
                 for k, v in self.params.items()}
        self.loss_history = []
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.steps = 0
        for _ in range(self.epochs):
            loss, grads = self.loss_and_grads(nodes)
            self.steps += 1
            for k, g in grads.items():
                if k.startswith("W"):
                    g = g + self.weight_decay * self.params[k]
                m, v = state[k]
                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * g * g
                state[k] = (m, v)
                mhat = m / (1.0 - b1 ** self.steps)
                vhat = v / (1.0 - b2 ** self.steps)
                self.params[k] = self.params[k] - self.lr * mhat / (
                    np.sqrt(vhat) + eps)
            self.loss_history.append(loss)
        return self

    # -- inference ------------------------------------------------------------ #
    def predict(self, nodes=None) -> np.ndarray:
        """Logits for the given nodes, shape (len(nodes), n_classes)."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        logits, _ = self._forward(nodes)
        return logits

    def embed(self, nodes=None) -> np.ndarray:
        """Post-ELU layer output, shape (len(nodes), out_dim)."""
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        _, cache = self._forward(nodes)
        return _elu(cache[2])

    def accuracy(self, nodes=None, labels=None) -> float:
        """Accuracy on the labelled nodes in the given set.

        `labels` is either the full (n,) array or one label per node in
        `nodes`; it defaults to the labels seen by the model.
        """
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        if labels is None:
            y = self.labels[nodes]
        else:
            y = np.asarray(labels)
            if y.shape == (self.n,):
                y = y[nodes]
            elif y.shape != nodes.shape:
                raise ValueError("labels must have shape (n,) or (len(nodes),)")
            if not np.issubdtype(y.dtype, np.integer):
                raise ValueError("labels must be integers")
        mask = y >= 0
        if not mask.any():
            raise ValueError("no labels in the given nodes")
        pred = self.predict(nodes[mask]).argmax(axis=1)
        return float((pred == y[mask]).mean())

    def attention_weights(self, nodes=None) -> np.ndarray:
        """Dense attention, shape (heads, len(nodes), n).

        Entry [k, i, j] is the weight node `nodes[i]` puts on node `j` in
        head `k`; entries for non-neighbours are zero and every row sums to
        one.
        """
        nodes = (np.arange(self.n) if nodes is None
                 else self._as_nodes(nodes))
        _, cache = self._forward(nodes)
        caches = cache[1]
        A = np.zeros((self.heads, len(nodes), self.n))
        for i, (_v, nb, _q, alpha, _e) in enumerate(caches):
            A[:, i, nb] = alpha
        return A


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
    """A labelled graph with a ring and random edges in each community."""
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
    edges = sorted(edges)
    edge_feat = np.array([[1.0 if labels[i] == labels[j] else 0.2]
                          for i, j in edges])
    return n, edges, features, labels, edge_feat


def _gradient_error(model, nodes, probes: int = 3) -> float:
    """Largest finite-difference error over a few coordinates per parameter."""
    _, grads = model.loss_and_grads(nodes)
    worst = 0.0
    for key, grad in grads.items():
        flat = grad.ravel()
        for index in range(min(probes, flat.size)):
            where = np.unravel_index(index, grad.shape)
            old = model.params[key][where]
            eps = 1e-6
            model.params[key][where] = old + eps
            plus = model.loss(nodes)
            model.params[key][where] = old - eps
            minus = model.loss(nodes)
            model.params[key][where] = old
            fd = (plus - minus) / (2.0 * eps)
            worst = max(worst, abs(fd - flat[index]))
    return worst


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _identity_params(model, edge_dim: int = 0) -> None:
    """Set a white-box model to W = I, b = 0, a_l = (1, 0), a_r = (0, 1)."""
    d, h = model.f, model.hidden
    model.X = model.features.copy()
    model.params["W"] = np.eye(d)[None]
    model.params["b"] = np.zeros((1, h))
    width = 2 * h + edge_dim
    model.params["a"] = np.zeros((1, width))
    model.params["a"][0, 0] = 1.0
    model.params["a"][0, h + 1] = 1.0
    model.params["W_out"] = np.zeros((model.n_classes, h))
    model.params["b_out"] = np.zeros(model.n_classes)


def demo() -> None:
    print("== attention closed form ==")
    n = 3
    edges = [(0, 1), (1, 2)]
    x = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    gat = GAT(n, edges, x, None, n_classes=2, variant="gat", hidden=2,
              seed=0)
    _identity_params(gat)
    got = gat.attention_weights([1])[0, 0]
    q = np.array([0.0, 1.0, -1.0])
    expected = _softmax(np.where(q >= 0.0, q, 0.2 * q))
    assert np.allclose(got, expected)
    print(f"  gat node 1: {np.array2string(got, precision=4)}")

    efeat = np.array([[2.0], [-1.0]])
    edge = GAT(n, edges, x, None, n_classes=2, variant="edge_features",
               edge_features=efeat, hidden=2, seed=0)
    _identity_params(edge, edge_dim=1)
    edge.params["a"][0, 4] = 0.5
    got = edge.attention_weights([1])[0, 0]
    q = np.array([1.0, 1.0, -1.5])
    expected = _softmax(np.where(q >= 0.0, q, 0.2 * q))
    assert np.allclose(got, expected)
    print(f"  edge_features node 1: {np.array2string(got, precision=4)}")

    print("\n== dynamic attention ==")
    raw = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    star = [(0, 1), (0, 2)]
    static = GAT(3, star, raw, None, n_classes=2, variant="gat", hidden=2,
                 seed=0)
    _identity_params(static)
    static.params["a"] = np.array([[1.0, 0.0, 1.0, 0.0]])
    dynamic = GAT(3, star, raw, None, n_classes=2, variant="gatv2",
                  hidden=2, seed=0)
    dynamic.X = raw.copy()
    dynamic.params["W_l"] = np.eye(2)[None]
    dynamic.params["W_r"] = np.eye(2)[None]
    dynamic.params["b"] = np.zeros((1, 2))
    dynamic.params["a"] = np.ones((1, 2))
    dynamic.params["W_out"] = np.zeros((2, 2))
    dynamic.params["b_out"] = np.zeros(2)
    for query, static_winner, dynamic_winner in [
            ((-10.0, 0.0), 1, 2), ((0.0, -10.0), 1, 1)]:
        static.X[0] = query
        dynamic.X[0] = query
        a_static = static.attention_weights([0])[0, 0]
        a_dynamic = dynamic.attention_weights([0])[0, 0]
        assert int(np.argmax(a_static[1:])) + 1 == static_winner
        assert int(np.argmax(a_dynamic[1:])) + 1 == dynamic_winner
    print("  gat keeps neighbour 1 on top for both queries")
    print("  gatv2 switches to neighbour 2 when the query moves")

    print("\n== gradients ==")
    n = 5
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)]
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0],
                  [-1.0, 0.5], [2.0, -1.0]])
    y = np.array([0, 0, 1, 1, -1])
    efeat = np.array([[0.5], [0.2], [-0.3], [0.7], [0.1]])
    print(f"  {'variant':13s} {'loss':>8s} {'max error':>10s}")
    for variant in VARIANTS:
        kwargs = {}
        if variant == "multi_head":
            kwargs = {"heads": 2}
        elif variant == "edge_features":
            kwargs = {"edge_features": efeat}
        elif variant == "sparse":
            kwargs = {"top_k": 2}
        model = GAT(n, edges, x, y, n_classes=2, variant=variant,
                    hidden=3, seed=0, **kwargs)
        loss, _ = model.loss_and_grads(np.arange(n))
        error = _gradient_error(model, np.arange(n))
        print(f"  {variant:13s} {loss:8.4f} {error:10.2e}")
        assert error < 1e-6

    print("\n== node classification ==")
    n_a, edges_a, x_a, y_a, ef_a = _community_graph(seed=0)
    held = np.array([c * 10 + 8 for c in range(4)]
                    + [c * 10 + 9 for c in range(4)])
    train = np.setdiff1d(np.arange(n_a), held)
    y_train = y_a.copy()
    y_train[held] = -1
    print(f"  {len(train)} labelled training nodes, {len(held)} held out, "
          f"{len(edges_a)} edges")
    print(f"  {'variant':13s} {'train':>6s} {'held-out':>8s} "
          f"{'loss':>16s}")
    runs = {}
    for variant in VARIANTS:
        kwargs = {}
        if variant == "multi_head":
            kwargs = {"heads": 4}
        elif variant == "edge_features":
            kwargs = {"edge_features": ef_a}
        elif variant == "sparse":
            kwargs = {"top_k": 3}
        model = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
                    variant=variant, hidden=8, epochs=150, lr=0.05,
                    seed=0, **kwargs).fit()
        train_acc = model.accuracy(train)
        held_acc = model.accuracy(held, y_a)
        first, last = model.loss_history[0], model.loss_history[-1]
        print(f"  {variant:13s} {train_acc:6.3f} {held_acc:8.3f} "
              f"{first:7.4f} -> {last:.4f}")
        assert model.steps == 150
        assert last < first
        assert train_acc == 1.0
        assert held_acc >= 0.9
        runs[variant] = model

    assert runs["gat"].embed().shape == (n_a, 8)
    assert runs["multi_head"].embed().shape == (n_a, 8)
    assert runs["multi_head"].attention_weights().shape == (4, n_a, n_a)
    again = GAT(n_a, edges_a, x_a, y_train, n_classes=4, variant="gat",
                hidden=8, epochs=150, lr=0.05, seed=0).fit()
    assert np.array_equal(again.predict(), runs["gat"].predict())
    assert np.allclose(again.loss_history, runs["gat"].loss_history)
    print("  gat refit reproduces logits and loss exactly")

    print("\n== invariants ==")
    base = GAT(n_a, edges_a, x_a, y_train, n_classes=4, variant="gat",
               hidden=8, seed=1)
    one = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
              variant="multi_head", heads=1, hidden=8, seed=1)
    assert all(np.array_equal(base.params[k], one.params[k])
               for k in base.params)
    assert np.allclose(base.predict(), one.predict())

    zero_edge = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
                    variant="edge_features",
                    edge_features=np.zeros((len(edges_a), 1)),
                    hidden=8, seed=2)
    plain = GAT(n_a, edges_a, x_a, y_train, n_classes=4, variant="gat",
                hidden=8, seed=2)
    for key in ("W", "b", "W_out", "b_out"):
        zero_edge.params[key] = plain.params[key].copy()
    zero_edge.params["a"] = np.concatenate(
        [plain.params["a"], np.zeros((1, 1))], axis=1)
    assert np.allclose(zero_edge.predict(), plain.predict())

    sparse_full = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
                      variant="sparse", top_k=100, hidden=8, seed=3)
    sparse_gat = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
                     variant="gat", hidden=8, seed=3)
    assert np.allclose(sparse_full.attention_weights(),
                       sparse_gat.attention_weights())

    sparse = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
                 variant="sparse", top_k=2, hidden=8, seed=3)
    A = sparse.attention_weights()
    assert np.all((A > 0.0).sum(axis=2) == 2)
    assert np.allclose(A.sum(axis=2), 1.0)

    rng = np.random.default_rng(7)
    perm = rng.permutation(n_a)
    inv = np.empty(n_a, dtype=int)
    inv[perm] = np.arange(n_a)
    perm_edges = [(int(inv[i]), int(inv[j])) for i, j in edges_a]
    shuffled = GAT(n_a, perm_edges, x_a[perm], y_train[perm],
                   n_classes=4, variant="multi_head", heads=3, hidden=8,
                   seed=4)
    reference = GAT(n_a, edges_a, x_a, y_train, n_classes=4,
                    variant="multi_head", heads=3, hidden=8, seed=4)
    shuffled.params = {k: v.copy() for k, v in reference.params.items()}
    assert np.allclose(shuffled.predict(), reference.predict()[perm])
    assert np.allclose(shuffled.attention_weights(),
                       reference.attention_weights()[:, perm][:, :, perm])
    print("  multi_head heads=1 equals gat; zero edge features equal gat")
    print("  sparse top_k >= degree equals gat; top_k=2 keeps two per row")
    print("  permuting nodes permutes logits and attention exactly")

    print("\n== refusals ==")

    def build(**overrides):
        kwargs = dict(n=n, edges=edges, features=x, labels=y,
                      n_classes=2)
        kwargs.update(overrides)
        return GAT(**kwargs)

    cases = [
        lambda: build(variant="nope"),
        lambda: build(n=0),
        lambda: build(n=2.5),
        lambda: build(n=True),
        lambda: build(n_classes=None),
        lambda: build(n_classes=1),
        lambda: build(n_classes=2.5),
        lambda: build(n_classes=True),
        lambda: build(hidden=0),
        lambda: build(hidden=2.5),
        lambda: build(heads=0),
        lambda: build(heads=2.5),
        lambda: build(heads=2),
        lambda: build(epochs=0),
        lambda: build(seed=-1),
        lambda: build(lr=0.0),
        lambda: build(lr=np.nan),
        lambda: build(weight_decay=-1.0),
        lambda: build(leaky_slope=0.0),
        lambda: build(leaky_slope=1.0),
        lambda: build(leaky_slope=np.nan),
        lambda: build(features=None),
        lambda: build(features=np.zeros((n - 1, 2))),
        lambda: build(features=np.zeros(n)),
        lambda: build(features=np.full((n, 2), np.nan)),
        lambda: build(features=np.zeros((n, 0))),
        lambda: build(labels=np.zeros(n - 1, dtype=int)),
        lambda: build(labels=np.zeros(n)),
        lambda: build(labels=np.full(n, 2)),
        lambda: build(labels=np.zeros(n, dtype=bool)),
        lambda: build(edges=edges + [(0, 0)]),
        lambda: build(edges=edges + [(0, 1)]),
        lambda: build(edges=[(0, n)]),
        lambda: build(edges=[(0, 1.0)]),
        lambda: build(edges=[(0, 1, 2)]),
        lambda: build(variant="edge_features"),
        lambda: build(edge_features=np.zeros((len(edges), 1))),
        lambda: build(variant="edge_features",
                      edge_features=np.zeros((len(edges) - 1, 1))),
        lambda: build(variant="edge_features",
                      edge_features=np.zeros(len(edges))),
        lambda: build(variant="edge_features",
                      edge_features=np.zeros((len(edges), 0))),
        lambda: build(variant="edge_features",
                      edge_features=np.full((len(edges), 1), np.nan)),
        lambda: build(variant="sparse", top_k=0),
        lambda: build(variant="sparse", top_k=2.5),
        lambda: build(variant="sparse", top_k=True),
        lambda: build(top_k=2),
        lambda: build().predict(np.array([True] + [False] * (n - 1))),
        lambda: build().predict(np.array([0.0, 1.0])),
        lambda: build().predict(np.array([], dtype=int)),
        lambda: build().predict([n]),
        lambda: build(labels=-np.ones(n, dtype=int)).fit(),
        lambda: build(labels=-np.ones(n, dtype=int)).accuracy(),
        lambda: build().accuracy([0, 1], labels=np.array([0, 1, 0])),
        lambda: build().accuracy([0, 1], labels=np.array([0.0, 1.0])),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)
    print("\ngat demo passed")


if __name__ == "__main__":
    demo()




