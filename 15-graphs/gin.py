"""Graph isomorphism network — sum aggregation and 1-WL expressivity.

Chapter:   15-graphs
Companion: gin.md
Tier 3 · 4 variants: gin, sum_agg, mean_agg, wl_test
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("gin", "sum_agg", "mean_agg", "wl_test")


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(float)


def _check_graph(graph) -> tuple:
    """Validate one (n, edges, features) graph and normalise its arrays."""
    if not isinstance(graph, (tuple, list)) or len(graph) != 3:
        raise ValueError("a graph is a (n, edges, features) triple")
    n, edges, features = graph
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
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[0] != n or x.shape[1] < 1:
        raise ValueError(f"features must have shape ({n}, d) with d >= 1")
    if not np.all(np.isfinite(x)):
        raise ValueError("features must be finite")
    return n, e, x


def _check_graphs(graphs) -> list:
    """Validate a non-empty list of graphs with a shared feature width."""
    if not isinstance(graphs, (tuple, list)) or len(graphs) == 0:
        raise ValueError("graphs must be a non-empty list")
    out = [_check_graph(g) for g in graphs]
    width = out[0][2].shape[1]
    for _, _, x in out[1:]:
        if x.shape[1] != width:
            raise ValueError("all graphs must share the feature width")
    return out


def _nbrs(n: int, edges: np.ndarray) -> list:
    """Neighbour lists excluding the node itself."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    return [np.asarray(a, dtype=int) for a in adj]


def _aggregate(values: np.ndarray, nbrs, mode: str) -> np.ndarray:
    """Sum or mean over the open neighbourhood; empty means zero."""
    out = np.zeros_like(values, dtype=float)
    for v, nb in enumerate(nbrs):
        if nb.size == 0:
            continue
        rows = values[nb]
        out[v] = rows.sum(axis=0) if mode == "sum" else rows.mean(axis=0)
    return out


def _wl_signatures(n: int, edges: np.ndarray, features: np.ndarray,
                   layers: int) -> list:
    """Canonical 1-WL colour history for every node."""
    nbrs = _nbrs(n, edges)
    feats = [tuple(np.round(row, 8)) for row in features]
    colours = [(int(nbrs[v].size), feats[v]) for v in range(n)]
    for _ in range(layers):
        colours = [
            (colours[v], tuple(sorted(colours[u] for u in nbrs[v])))
            for v in range(n)
        ]
    return colours


def _wl_histograms(graphs, layers: int) -> np.ndarray:
    """Histogram of 1-WL colours for a list of graphs."""
    rows = [_wl_signatures(n, e, x, layers) for n, e, x in graphs]
    vocab = {}
    for row in rows:
        for sig in row:
            if sig not in vocab:
                vocab[sig] = len(vocab)
    keys = sorted(vocab)
    index = {sig: i for i, sig in enumerate(keys)}
    hist = np.zeros((len(graphs), len(keys)))
    for g, row in enumerate(rows):
        for sig in row:
            hist[g, index[sig]] += 1.0
    return hist


class GIN:
    """Graph classification with sum, mean, or 1-WL features.

    `graphs` is a list of `(n, edges, features)` triples and `labels` is the
    class of each graph. `gin` is the full model: sum aggregation over the
    open neighbourhood, a two-layer MLP update with a learnable epsilon, and
    a sum readout. `sum_agg` is the same architecture with a linear update
    and no epsilon. `mean_agg` replaces both aggregation and readout with
    means. `wl_test` skips learning and classifies a 1-WL colour histogram.
    """

    def __init__(self, graphs, labels, *, n_classes: int,
                 variant: str = "gin", hidden: int = 16, layers: int = 2,
                 epsilon: float = 0.0, learn_epsilon: bool = True,
                 epochs: int = 200, lr: float = 0.05,
                 weight_decay: float = 5e-4, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if (not isinstance(n_classes, (int, np.integer))
                or isinstance(n_classes, bool) or n_classes < 2):
            raise ValueError("n_classes must be an integer >= 2")
        if (not isinstance(hidden, (int, np.integer))
                or isinstance(hidden, bool) or hidden < 1):
            raise ValueError("hidden must be an integer >= 1")
        if (not isinstance(layers, (int, np.integer))
                or isinstance(layers, bool) or layers < 1):
            raise ValueError("layers must be an integer >= 1")
        if not np.isfinite(epsilon):
            raise ValueError("epsilon must be finite")
        if not isinstance(learn_epsilon, (bool, np.bool_)):
            raise ValueError("learn_epsilon must be a boolean")
        if (not isinstance(epochs, (int, np.integer))
                or isinstance(epochs, bool) or epochs < 1):
            raise ValueError("epochs must be an integer >= 1")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not np.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite")
        if (not isinstance(seed, (int, np.integer))
                or isinstance(seed, bool) or seed < 0):
            raise ValueError("seed must be an integer >= 0")

        self.graphs = _check_graphs(graphs)
        self.variant = variant
        self.n_classes = int(n_classes)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.epsilon = float(epsilon)
        self.learn_epsilon = bool(learn_epsilon)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)

        y = np.asarray(labels)
        if y.ndim != 1 or len(y) != len(self.graphs):
            raise ValueError(f"labels must have shape ({len(self.graphs)},)")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be integers")
        y = y.astype(int)
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(f"labels must lie in [0, {self.n_classes})")
        self.labels = y

        self.params = {}
        if self.variant == "wl_test":
            self._build_wl_vocab()
        else:
            self._init_params()
        self.loss_history = []
        self.steps = 0

    # -- parameters ----------------------------------------------------------- #
    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        width = self.graphs[0][2].shape[1]
        h = self.hidden

        def mat(fan_in: int, shape: tuple) -> np.ndarray:
            return rng.normal(0.0, np.sqrt(1.0 / fan_in), shape)

        self.params["W_in"] = mat(width, (h, width))
        self.params["b_in"] = np.zeros(h)
        for layer in range(self.layers):
            if self.variant == "gin":
                self.params[f"W1_{layer}"] = mat(h, (h, h))
                self.params[f"b1_{layer}"] = np.zeros(h)
                self.params[f"W2_{layer}"] = mat(h, (h, h))
                self.params[f"b2_{layer}"] = np.zeros(h)
                if self.learn_epsilon:
                    self.params[f"eps_{layer}"] = np.array(self.epsilon)
            else:
                self.params[f"W_s_{layer}"] = mat(h, (h, h))
                self.params[f"W_n_{layer}"] = mat(h, (h, h))
                self.params[f"b_{layer}"] = np.zeros(h)
        self.params["W_out"] = mat(h, (self.n_classes, h))
        self.params["b_out"] = np.zeros(self.n_classes)

    def _build_wl_vocab(self) -> None:
        rows = [_wl_signatures(n, e, x, self.layers)
                for n, e, x in self.graphs]
        vocab = {}
        for row in rows:
            for sig in row:
                if sig not in vocab:
                    vocab[sig] = len(vocab)
        self.wl_vocab = vocab
        self.wl_unknown = len(vocab)
        self.n_colors = len(vocab) + 1
        self.params["W_out"] = np.zeros((self.n_classes, self.n_colors))
        self.params["b_out"] = np.zeros(self.n_classes)

    def _histograms(self, graphs) -> np.ndarray:
        hist = np.zeros((len(graphs), self.n_colors))
        for g, (n, e, x) in enumerate(graphs):
            for sig in _wl_signatures(n, e, x, self.layers):
                hist[g, self.wl_vocab.get(sig, self.wl_unknown)] += 1.0
        return hist

    # -- forward -------------------------------------------------------------- #
    def _forward_graph(self, graph) -> tuple:
        n, edges, x = graph
        nbrs = _nbrs(n, edges)
        h = x @ self.params["W_in"].T + self.params["b_in"]
        caches = []
        for layer in range(self.layers):
            if self.variant == "gin":
                agg = _aggregate(h, nbrs, "sum")
                eps = float(self.params.get(f"eps_{layer}", self.epsilon))
                combined = (1.0 + eps) * h + agg
                a1 = (combined @ self.params[f"W1_{layer}"].T
                      + self.params[f"b1_{layer}"])
                r = _relu(a1)
                h_new = (r @ self.params[f"W2_{layer}"].T
                         + self.params[f"b2_{layer}"])
                caches.append((nbrs, h, agg, combined, a1, r))
            else:
                mode = "mean" if self.variant == "mean_agg" else "sum"
                agg = _aggregate(h, nbrs, mode)
                a = (h @ self.params[f"W_s_{layer}"].T
                     + agg @ self.params[f"W_n_{layer}"].T
                     + self.params[f"b_{layer}"])
                h_new = _relu(a)
                caches.append((nbrs, h, agg, a))
            h = h_new
        pooled = (h.mean(axis=0) if self.variant == "mean_agg"
                  else h.sum(axis=0))
        logits = self.params["W_out"] @ pooled + self.params["b_out"]
        return logits, (n, x, caches, h, pooled, nbrs)

    def _forward_wl(self, graph) -> tuple:
        n, e, x = graph
        hist = np.zeros(self.n_colors)
        for sig in _wl_signatures(n, e, x, self.layers):
            hist[self.wl_vocab.get(sig, self.wl_unknown)] += 1.0
        logits = self.params["W_out"] @ hist + self.params["b_out"]
        return logits, (hist,)

    def _forward(self, graph) -> tuple:
        if self.variant == "wl_test":
            return self._forward_wl(graph)
        return self._forward_graph(graph)

    # -- backward ------------------------------------------------------------- #
    def _backward(self, dlogits: np.ndarray, cache: tuple,
                  grads: dict) -> None:
        if self.variant == "wl_test":
            hist = cache[0]
            grads["W_out"] += np.outer(dlogits, hist)
            grads["b_out"] += dlogits
            return
        n, x, caches, h, pooled, _ = cache
        grads["W_out"] += np.outer(dlogits, pooled)
        grads["b_out"] += dlogits
        dpooled = self.params["W_out"].T @ dlogits
        if self.variant == "mean_agg":
            dh = np.tile(dpooled / n, (n, 1))
        else:
            dh = np.tile(dpooled, (n, 1))
        for layer in range(self.layers - 1, -1, -1):
            if self.variant == "gin":
                nbrs, h_prev, agg, combined, a1, r = caches[layer]
                grads[f"W2_{layer}"] += dh.T @ r
                grads[f"b2_{layer}"] += dh.sum(axis=0)
                dr = dh @ self.params[f"W2_{layer}"]
                da1 = dr * _relu_grad(a1)
                grads[f"W1_{layer}"] += da1.T @ combined
                grads[f"b1_{layer}"] += da1.sum(axis=0)
                dcombined = da1 @ self.params[f"W1_{layer}"]
                eps = float(self.params.get(f"eps_{layer}", self.epsilon))
                if f"eps_{layer}" in grads:
                    grads[f"eps_{layer}"] += float(
                        np.sum(dcombined * h_prev))
                dh_prev = dcombined * (1.0 + eps)
                for v, nb in enumerate(nbrs):
                    for u in nb:
                        dh_prev[u] += dcombined[v]
                dh = dh_prev
            else:
                nbrs, h_prev, agg, a = caches[layer]
                da = dh * _relu_grad(a)
                grads[f"W_s_{layer}"] += da.T @ h_prev
                grads[f"W_n_{layer}"] += da.T @ agg
                grads[f"b_{layer}"] += da.sum(axis=0)
                dh_prev = da @ self.params[f"W_s_{layer}"]
                dagg = da @ self.params[f"W_n_{layer}"]
                for v, nb in enumerate(nbrs):
                    if nb.size == 0:
                        continue
                    share = (dagg[v] / nb.size
                             if self.variant == "mean_agg" else dagg[v])
                    for u in nb:
                        dh_prev[u] += share
                dh = dh_prev
        grads["W_in"] += dh.T @ x
        grads["b_in"] += dh.sum(axis=0)

    # -- loss and training ---------------------------------------------------- #
    def loss_and_grads(self) -> tuple:
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        loss = 0.0
        g_count = len(self.graphs)
        for g, graph in enumerate(self.graphs):
            logits, cache = self._forward(graph)
            y = int(self.labels[g])
            z = logits - logits.max()
            prob = np.exp(z)
            prob /= prob.sum()
            loss -= float(np.log(prob[y] + 1e-12)) / g_count
            dlogits = prob.copy()
            dlogits[y] -= 1.0
            dlogits /= g_count
            self._backward(dlogits, cache, grads)
        return loss, grads

    def fit(self) -> GIN:
        """Full-batch Adam on the graph classification loss."""
        state = {k: (np.zeros_like(v), np.zeros_like(v))
                 for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.epochs):
            loss, grads = self.loss_and_grads()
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

    # -- inspection ----------------------------------------------------------- #
    def _as_graphs(self, graphs) -> list:
        if graphs is None:
            return self.graphs
        return _check_graphs(graphs)

    def logits(self, graphs=None) -> np.ndarray:
        graphs = self._as_graphs(graphs)
        return np.stack([self._forward(g)[0] for g in graphs])

    def predict(self, graphs=None) -> np.ndarray:
        return self.logits(graphs).argmax(axis=1)

    def embed(self, graphs=None) -> np.ndarray:
        graphs = self._as_graphs(graphs)
        if self.variant == "wl_test":
            return self._histograms(graphs)
        return np.stack([self._forward_graph(g)[1][4] for g in graphs])

    def accuracy(self, graphs=None, labels=None) -> float:
        graphs = self._as_graphs(graphs)
        if labels is None:
            if graphs is self.graphs:
                y = self.labels
            else:
                raise ValueError("labels are required for new graphs")
        else:
            y = np.asarray(labels)
            if y.shape != (len(graphs),):
                raise ValueError(f"labels must have shape ({len(graphs)},)")
            if not np.issubdtype(y.dtype, np.integer):
                raise ValueError("labels must be integers")
            y = y.astype(int)
            if y.min() < 0 or y.max() >= self.n_classes:
                raise ValueError(f"labels must lie in [0, {self.n_classes})")
        return float(np.mean(self.predict(graphs) == y))


def _star(k: int) -> tuple:
    """A centre with `k` leaves; every node has feature 1."""
    return (k + 1, [(0, i) for i in range(1, k + 1)], np.ones((k + 1, 1)))


def _cycle(n: int) -> tuple:
    edges = [(i, (i + 1) % n) for i in range(n)]
    return (n, edges, np.ones((n, 1)))


def _two_triangles() -> tuple:
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    return (6, edges, np.ones((6, 1)))


def demo() -> None:
    print("== sum versus mean on a star ==")
    for k in (2, 4):
        n, edges, x = _star(k)
        nbrs = _nbrs(n, edges)
        h = x[:, 0]
        total = _aggregate(h, nbrs, "sum")
        average = _aggregate(h, nbrs, "mean")
        assert total[0] == k and average[0] == 1.0
        print(f"  {k} leaves: centre sum={total[0]:.0f} mean={average[0]:.0f}")

    print("\n== GIN update closed form ==")
    gin = GIN([_star(2)], [0], n_classes=2, variant="gin", hidden=1,
              layers=1, epsilon=0.0, learn_epsilon=False, seed=0)
    gin.params["W_in"] = np.ones((1, 1))
    gin.params["W1_0"] = np.ones((1, 1))
    gin.params["W2_0"] = np.ones((1, 1))
    gin.params["b1_0"] = np.zeros(1)
    gin.params["b2_0"] = np.zeros(1)
    for k in (2, 4):
        got = gin.embed([_star(k)])[0, 0]
        assert got == 3 * k + 1
        print(f"  {k} leaves: (1+eps)h + sum gives pooled {got:.0f}")

    print("\n== linear sum and mean ==")
    for variant in ("sum_agg", "mean_agg"):
        model = GIN([_star(2)], [0], n_classes=2, variant=variant,
                    hidden=1, layers=1, seed=0)
        model.params["W_in"] = np.ones((1, 1))
        model.params["W_s_0"] = np.zeros((1, 1))
        model.params["W_n_0"] = np.ones((1, 1))
        model.params["b_0"] = np.zeros(1)
        got = [float(model.embed([_star(k)])[0, 0]) for k in (2, 4)]
        print(f"  {variant:9s} pooled for 2 and 4 leaves: {got}")
        if variant == "sum_agg":
            assert got == [4.0, 8.0]
        else:
            assert got == [1.0, 1.0]

    print("\n== 1-WL ceiling ==")
    cycle = _cycle(6)
    triangles = _two_triangles()
    hist = _wl_histograms([cycle, triangles], layers=2)
    assert np.array_equal(hist[0], hist[1])
    path = (3, [(0, 1), (1, 2)], np.ones((3, 1)))
    tri = (3, [(0, 1), (1, 2), (2, 0)], np.ones((3, 1)))
    other = _wl_histograms([path, tri], layers=2)
    assert not np.array_equal(other[0], other[1])
    model = GIN([cycle, triangles], [0, 1], n_classes=2, variant="gin",
                hidden=8, layers=2, epochs=1, seed=0)
    emb = model.embed()
    assert np.allclose(emb[0], emb[1])
    print("  cycle and two triangles share the WL histogram and the GIN vector")
    print("  a path and a triangle get different WL histograms")

    print("\n== finite-difference gradients ==")
    graphs = [
        (4, [(0, 1), (1, 2), (2, 3)],
         np.array([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])),
        (3, [(0, 1), (1, 2), (2, 0)],
         np.array([[0., 1.], [1., 0.], [1., 1.]])),
        (5, [(0, 1), (0, 2), (0, 3), (0, 4)], np.ones((5, 2))),
    ]
    labels = np.array([0, 1, 0])
    eps = 1e-6
    for variant in VARIANTS:
        net = GIN(graphs, labels, n_classes=2, variant=variant, hidden=3,
                  layers=2, epochs=1, seed=1)
        _, grads = net.loss_and_grads()
        worst = 0.0
        for key, grad in grads.items():
            for idx in np.ndindex(grad.shape):
                old = net.params[key][idx]
                net.params[key][idx] = old + eps
                hi, _ = net.loss_and_grads()
                net.params[key][idx] = old - eps
                lo, _ = net.loss_and_grads()
                net.params[key][idx] = old
                fd = (hi - lo) / (2.0 * eps)
                worst = max(worst, abs(fd - grad[idx]))
        assert worst < 1e-6
        print(f"  {variant:9s} worst error {worst:.1e}")

    print("\n== star counting ==")
    graphs, labels = [], []
    for k in (2, 3, 4, 5):
        for _ in range(4):
            graphs.append(_star(k))
            labels.append(k - 2)
    labels = np.array(labels)
    train = [i for i in range(16) if i % 4 != 3]
    test = [i for i in range(16) if i % 4 == 3]
    train_graphs = [graphs[i] for i in train]
    test_graphs = [graphs[i] for i in test]
    scores = {}
    for variant in VARIANTS:
        net = GIN(graphs, labels, n_classes=4, variant=variant, hidden=8,
                  layers=2, epochs=200, lr=0.05, seed=0).fit()
        tr = net.accuracy(train_graphs, labels[train])
        te = net.accuracy(test_graphs, labels[test])
        scores[variant] = (tr, te)
        print(f"  {variant:9s} train={tr:.3f} test={te:.3f} "
              f"loss={net.loss_history[0]:.4f}->{net.loss_history[-1]:.4f}")
    assert scores["gin"] == (1.0, 1.0)
    assert scores["wl_test"] == (1.0, 1.0)
    assert scores["sum_agg"] == (1.0, 1.0)
    assert scores["mean_agg"] == (0.25, 0.25)

    print("\n== refusals ==")
    bad = [
        lambda: GIN([], []),
        lambda: GIN([_star(2)], [0, 1]),
        lambda: GIN([_star(2)], [5]),
        lambda: GIN([_star(2)], [0], n_classes=1),
        lambda: GIN([_star(2)], [0], variant="nope"),
        lambda: GIN([_star(2)], [0], hidden=0),
        lambda: GIN([_star(2)], [0], layers=0),
        lambda: GIN([_star(2)], [0], epsilon=np.inf),
        lambda: GIN([_star(2)], [0], learn_epsilon=1),
        lambda: GIN([_star(2)], [0], epochs=0),
        lambda: GIN([_star(2)], [0], lr=0.0),
        lambda: GIN([_star(2)], [0], weight_decay=-1.0),
        lambda: GIN([_star(2)], [0], seed=-1),
        lambda: GIN([(0, [], np.ones((0, 1)))], [0]),
        lambda: GIN([(2, [(0, 0), (1, 0)], np.ones((2, 1)))], [0]),
        lambda: GIN([(2, [(0, 1), (1, 0)], np.ones((2, 1)))], [0]),
        lambda: GIN([(2, [(0, 2)], np.ones((2, 1)))], [0]),
        lambda: GIN([(2, [(0, 1)], np.ones((3, 1)))], [0]),
        lambda: GIN([(2, [(0, 1.5)], np.ones((2, 1)))], [0]),
        lambda: GIN([(2, [(0, 1)], np.array([[1.0], [np.nan]]))], [0]),
        lambda: GIN([(2, [(0, 1)], np.ones((2, 2))),
                     (3, [(0, 1)], np.ones((3, 3)))], [0, 0]),
        lambda: GIN([_star(2)], [0]).accuracy([_star(2)], [0, 1]),
        lambda: GIN([_star(2)], [0]).accuracy([_star(2)], [5]),
        lambda: GIN([_star(2)], [0]).accuracy([_star(2)]),
        lambda: GIN([_star(2)], [0]).logits([(0, [], np.ones((0, 1)))]),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\ngin demo passed")


if __name__ == "__main__":
    demo()
