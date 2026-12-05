"""Message passing neural network — the general layer behind graph networks.

Chapter:   15-graphs
Companion: mpnn.md
Tier 3 · 4 variants: mpnn, edge_conv, interaction_network, message_passing
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("mpnn", "edge_conv", "interaction_network", "message_passing")
AGGREGATORS = ("sum", "mean", "max")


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


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(float)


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


class MPNN:
    """One message-passing layer followed by a linear softmax head.

    `features` has shape (n, d) and `labels` has shape (n,) with -1 for an
    unlabelled node. Every node receives a message from itself and from its
    neighbours. `edge_features` has shape (len(edges), f_e) and is optional;
    the self term uses zeros for the edge feature, except in `edge_conv`,
    which gives it a separate transform. The variant selects the message
    function, the aggregation, and the update.
    """

    def __init__(self, n: int, edges=(), features=None, labels=None, *,
                 n_classes: int, variant: str = "mpnn", hidden: int = 16,
                 msg_hidden: int = 16, edge_features=None,
                 aggregate: str = "sum", epochs: int = 200,
                 lr: float = 0.05, weight_decay: float = 5e-4,
                 seed: int = 0) -> None:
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
        if (not isinstance(msg_hidden, (int, np.integer))
                or isinstance(msg_hidden, bool) or msg_hidden < 1):
            raise ValueError("msg_hidden must be an integer >= 1")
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
        if aggregate not in AGGREGATORS:
            raise ValueError(f"unknown aggregate {aggregate!r}")
        if variant != "message_passing" and aggregate != "sum":
            raise ValueError("aggregate belongs to the message_passing variant")
        self.n = int(n)
        self.variant = variant
        self.hidden = int(hidden)
        self.msg_hidden = int(msg_hidden)
        self.n_classes = int(n_classes)
        self.aggregate = aggregate
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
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

        if edge_features is None:
            e = np.zeros((len(self.edges), 0))
        else:
            if variant == "message_passing":
                raise ValueError("message_passing does not use edge features")
            e = np.asarray(edge_features, dtype=float)
            if e.ndim != 2 or e.shape[0] != len(self.edges) or e.shape[1] < 1:
                raise ValueError(
                    "edge_features must have shape (len(edges), f_e), f_e >= 1")
            if not np.all(np.isfinite(e)):
                raise ValueError("edge_features must be finite")
        self.edge_feat = e
        self.edge_dim = e.shape[1]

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

    # -- helpers -------------------------------------------------------------- #
    def _as_nodes(self, nodes) -> np.ndarray:
        if nodes is None:
            return np.arange(self.n)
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

    def _labelled(self, nodes=None) -> np.ndarray:
        nodes = self._as_nodes(nodes)
        out = nodes[self.labels[nodes] >= 0]
        if out.size == 0:
            raise ValueError("no labelled nodes in the requested set")
        return out

    def _edge_vector(self, v: int, u: int) -> np.ndarray:
        if u == v or self.edge_dim == 0:
            return np.zeros(self.edge_dim)
        return self.edge_feat[self.edge_row[(min(v, u), max(v, u))]]

    def _init_params(self, rng) -> dict:
        h, d, fe, mh = self.hidden, self.f, self.edge_dim, self.msg_hidden
        p = {
            "W_x": rng.normal(0.0, np.sqrt(1.0 / d), (h, d)),
            "b_x": np.zeros(h),
            "W_out": rng.normal(0.0, np.sqrt(1.0 / h),
                                (self.n_classes, h)),
            "b_out": np.zeros(self.n_classes),
        }
        if self.variant == "mpnn":
            p["W_m1"] = rng.normal(0.0, np.sqrt(1.0 / (2 * h + fe)),
                                   (mh, 2 * h + fe))
            p["b_m1"] = np.zeros(mh)
            p["W_m2"] = rng.normal(0.0, np.sqrt(1.0 / mh), (h, mh))
            p["b_m2"] = np.zeros(h)
            for gate in ("r", "z", "n"):
                p[f"W_i{gate}"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
                p[f"b_i{gate}"] = np.zeros(h)
                p[f"W_h{gate}"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
                p[f"b_h{gate}"] = np.zeros(h)
        elif self.variant == "edge_conv":
            p["W_self"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
            p["b_self"] = np.zeros(h)
            p["W_f1"] = rng.normal(0.0, np.sqrt(1.0 / max(fe, 1)),
                                   (mh, fe))
            p["b_f1"] = np.zeros(mh)
            p["W_f2"] = rng.normal(0.0, np.sqrt(1.0 / mh), (h * h, mh))
            p["b_f2"] = np.zeros(h * h)
        elif self.variant == "interaction_network":
            p["W_e1"] = rng.normal(0.0, np.sqrt(1.0 / (2 * h + fe)),
                                   (mh, 2 * h + fe))
            p["b_e1"] = np.zeros(mh)
            p["W_e2"] = rng.normal(0.0, np.sqrt(1.0 / mh), (h, mh))
            p["b_e2"] = np.zeros(h)
            p["W_v1"] = rng.normal(0.0, np.sqrt(1.0 / (2 * h)),
                                   (mh, 2 * h))
            p["b_v1"] = np.zeros(mh)
            p["W_v2"] = rng.normal(0.0, np.sqrt(1.0 / mh), (h, mh))
            p["b_v2"] = np.zeros(h)
        else:
            p["W_s"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
            p["W_n"] = rng.normal(0.0, np.sqrt(1.0 / h), (h, h))
            p["b"] = np.zeros(h)
        return p

    def _edge_filters(self):
        """Evaluate the edge-conditioned filter net once per undirected edge."""
        p = self.params
        a = self.edge_feat @ p["W_f1"].T + p["b_f1"]
        r = _relu(a)
        flat = r @ p["W_f2"].T + p["b_f2"]
        return flat.reshape(len(self.edges), self.hidden, self.hidden), a, r

    # -- forward -------------------------------------------------------------- #
    def _forward(self, nodes) -> tuple:
        nodes = self._as_nodes(nodes)
        p = self.params
        h = self.hidden
        h0 = self.X @ p["W_x"].T + p["b_x"]
        filters = self._edge_filters() if self.variant == "edge_conv" else None
        out = np.empty((len(nodes), h))
        caches = []
        for i, v in enumerate(nodes):
            nb = np.asarray(self.nbrs[v], dtype=int)
            deg = nb.size
            hv = h0[v]
            if self.variant == "mpnn":
                e = np.stack([self._edge_vector(int(v), int(u)) for u in nb])
                u = np.concatenate(
                    [np.broadcast_to(hv, (deg, h)), h0[nb], e], axis=1)
                a1 = u @ p["W_m1"].T + p["b_m1"]
                r1 = _relu(a1)
                msg = r1 @ p["W_m2"].T + p["b_m2"]
                m = msg.sum(axis=0)
                gate_r = _sigmoid(
                    m @ p["W_ir"].T + p["b_ir"]
                    + hv @ p["W_hr"].T + p["b_hr"])
                gate_z = _sigmoid(
                    m @ p["W_iz"].T + p["b_iz"]
                    + hv @ p["W_hz"].T + p["b_hz"])
                hn = hv @ p["W_hn"].T + p["b_hn"]
                cand = np.tanh(
                    m @ p["W_in"].T + p["b_in"] + gate_r * hn)
                out[i] = (1.0 - gate_z) * cand + gate_z * hv
                caches.append((int(v), nb, u, a1, m, gate_r, gate_z,
                               cand, hn, hv))
            elif self.variant == "edge_conv":
                acc = p["W_self"] @ hv + p["b_self"]
                for u in nb:
                    if u == v:
                        continue
                    fvu = filters[0][self.edge_row[(min(v, u), max(v, u))]]
                    acc = acc + fvu @ h0[u]
                out[i] = _relu(acc)
                caches.append((int(v), nb, acc, hv))
            elif self.variant == "interaction_network":
                e = np.stack([self._edge_vector(int(v), int(u)) for u in nb])
                ue = np.concatenate(
                    [np.broadcast_to(hv, (deg, h)), h0[nb], e], axis=1)
                ae = ue @ p["W_e1"].T + p["b_e1"]
                re = _relu(ae)
                edge = re @ p["W_e2"].T + p["b_e2"]
                m = edge.sum(axis=0)
                uv = np.concatenate([hv, m])
                av = p["W_v1"] @ uv + p["b_v1"]
                out[i] = p["W_v2"] @ _relu(av) + p["b_v2"]
                caches.append((int(v), nb, ue, ae, uv, av, hv))
            else:
                nbh = h0[nb]
                if self.aggregate == "sum":
                    m = nbh.sum(axis=0)
                    pick = None
                elif self.aggregate == "mean":
                    m = nbh.mean(axis=0)
                    pick = None
                else:
                    pick = nbh.argmax(axis=0)
                    m = nbh[pick, np.arange(h)]
                a = p["W_s"] @ hv + p["W_n"] @ m + p["b"]
                out[i] = _relu(a)
                caches.append((int(v), nb, a, m, pick, hv))
        logits = out @ p["W_out"].T + p["b_out"]
        return logits, (nodes, caches, h0, filters, out)

    # -- backward ------------------------------------------------------------- #
    def _backward(self, dlogits: np.ndarray, cache: tuple) -> dict:
        nodes, caches, h0, filters, out = cache
        p = self.params
        h = self.hidden
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["W_out"] = dlogits.T @ out
        grads["b_out"] = dlogits.sum(axis=0)
        dh = dlogits @ p["W_out"]
        dh0 = np.zeros_like(h0)
        if self.variant == "edge_conv":
            dfilter = np.zeros((len(self.edges), h, h))
        for i, v in enumerate(nodes):
            if self.variant == "mpnn":
                (_v, nb, u, a1, m, gate_r, gate_z, cand,
                 hn, hv) = caches[i]
                dout = dh[i]
                dz = dout * (hv - cand)
                dn = dout * (1.0 - gate_z)
                dhv = dout * gate_z
                dn_pre = dn * (1.0 - cand * cand)
                grads["W_in"] += np.outer(dn_pre, m)
                grads["b_in"] += dn_pre
                dhn = dn_pre * gate_r
                grads["W_hn"] += np.outer(dhn, hv)
                grads["b_hn"] += dhn
                dr = dn_pre * hn
                dm = p["W_in"].T @ dn_pre
                dhv += p["W_hn"].T @ dhn
                dr_pre = dr * gate_r * (1.0 - gate_r)
                grads["W_ir"] += np.outer(dr_pre, m)
                grads["b_ir"] += dr_pre
                grads["W_hr"] += np.outer(dr_pre, hv)
                grads["b_hr"] += dr_pre
                dm += p["W_ir"].T @ dr_pre
                dhv += p["W_hr"].T @ dr_pre
                dz_pre = dz * gate_z * (1.0 - gate_z)
                grads["W_iz"] += np.outer(dz_pre, m)
                grads["b_iz"] += dz_pre
                grads["W_hz"] += np.outer(dz_pre, hv)
                grads["b_hz"] += dz_pre
                dm += p["W_iz"].T @ dz_pre
                dhv += p["W_hz"].T @ dz_pre
                r1 = _relu(a1)
                grads["W_m2"] += np.outer(dm, r1.sum(axis=0))
                grads["b_m2"] += nb.size * dm
                dr1 = np.broadcast_to(dm, (nb.size, h)) @ p["W_m2"]
                da1 = dr1 * _relu_grad(a1)
                grads["W_m1"] += da1.T @ u
                grads["b_m1"] += da1.sum(axis=0)
                du = da1 @ p["W_m1"]
                dhv += du[:, :h].sum(axis=0)
                dh0[nb] += du[:, h:2 * h]
                dh0[v] += dhv
            elif self.variant == "edge_conv":
                _v, nb, acc, hv = caches[i]
                da = dh[i] * _relu_grad(acc)
                grads["W_self"] += np.outer(da, hv)
                grads["b_self"] += da
                dh0[v] += p["W_self"].T @ da
                for u in nb:
                    if u == v:
                        continue
                    k = self.edge_row[(min(v, u), max(v, u))]
                    dfilter[k] += np.outer(da, h0[u])
                    dh0[u] += filters[0][k].T @ da
            elif self.variant == "interaction_network":
                (_v, nb, ue, ae, uv, av, hv) = caches[i]
                dout = dh[i]
                re = _relu(ae)
                grads["W_v2"] += np.outer(dout, _relu(av))
                grads["b_v2"] += dout
                dav = p["W_v2"].T @ dout * _relu_grad(av)
                grads["W_v1"] += np.outer(dav, uv)
                grads["b_v1"] += dav
                duv = p["W_v1"].T @ dav
                dhv = duv[:h]
                dm = duv[h:]
                grads["W_e2"] += np.outer(dm, re.sum(axis=0))
                grads["b_e2"] += nb.size * dm
                dre = np.broadcast_to(dm, (nb.size, h)) @ p["W_e2"]
                dae = dre * _relu_grad(ae)
                grads["W_e1"] += dae.T @ ue
                grads["b_e1"] += dae.sum(axis=0)
                due = dae @ p["W_e1"]
                dhv += due[:, :h].sum(axis=0)
                dh0[nb] += due[:, h:2 * h]
                dh0[v] += dhv
            else:
                _v, nb, a, m, pick, hv = caches[i]
                da = dh[i] * _relu_grad(a)
                grads["W_s"] += np.outer(da, hv)
                grads["W_n"] += np.outer(da, m)
                grads["b"] += da
                dh0[v] += p["W_s"].T @ da
                g = p["W_n"].T @ da
                if self.aggregate == "sum":
                    dh0[nb] += g
                elif self.aggregate == "mean":
                    dh0[nb] += g / nb.size
                else:
                    np.add.at(dh0, (nb[pick], np.arange(h)), g)

        if self.variant == "edge_conv":
            af = filters[1]
            rf = filters[2]
            dflat = dfilter.reshape(len(self.edges), h * h)
            grads["W_f2"] = dflat.T @ rf
            grads["b_f2"] = dflat.sum(axis=0)
            dr2 = dflat @ p["W_f2"]
            da1f = dr2 * _relu_grad(af)
            grads["W_f1"] = da1f.T @ self.edge_feat
            grads["b_f1"] = da1f.sum(axis=0)
        grads["W_x"] = dh0.T @ self.X
        grads["b_x"] = dh0.sum(axis=0)
        return grads

    # -- loss and training ---------------------------------------------------- #
    def loss_and_grads(self, nodes=None) -> tuple:
        nodes = self._labelled(nodes)
        logits, cache = self._forward(nodes)
        y = self.labels[nodes]
        z = logits - logits.max(axis=1, keepdims=True)
        prob = np.exp(z)
        prob /= prob.sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(prob[np.arange(len(nodes)), y] + 1e-12))
        dlogits = prob.copy()
        dlogits[np.arange(len(nodes)), y] -= 1.0
        dlogits /= len(nodes)
        return float(loss), self._backward(dlogits, cache)

    def fit(self) -> MPNN:
        """Full-batch Adam on the labelled nodes."""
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

    def logits(self, nodes=None) -> np.ndarray:
        nodes = self._as_nodes(nodes)
        return self._forward(nodes)[0]

    def predict(self, nodes=None) -> np.ndarray:
        return self.logits(nodes).argmax(axis=1)

    def accuracy(self, nodes=None, labels=None) -> float:
        nodes = self._as_nodes(nodes)
        if labels is None:
            y = self.labels[nodes]
        else:
            y = np.asarray(labels)
            if y.shape != (len(nodes),):
                raise ValueError(f"labels must have shape ({len(nodes)},)")
            if not np.issubdtype(y.dtype, np.integer):
                raise ValueError("labels must be integers")
            y = y.astype(int)
            if y.min() < -1 or y.max() >= self.n_classes:
                raise ValueError(f"labels must lie in [-1, {self.n_classes})")
        mask = y >= 0
        if not np.any(mask):
            raise ValueError("no labelled nodes in the requested set")
        return float(np.mean(self.predict(nodes)[mask] == y[mask]))


# -- demo --------------------------------------------------------------------- #
def _fmt(v: np.ndarray) -> str:
    return np.array2string(v, precision=4, suppress_small=True)


def _identity_x(model: MPNN) -> None:
    model.X = model.features.copy()
    model.params["W_x"] = np.eye(model.hidden, model.f)
    model.params["b_x"] = np.zeros(model.hidden)


def _numeric_grad(model: MPNN, key: str, eps: float = 1e-6) -> np.ndarray:
    base = model.params[key]
    grad = np.zeros_like(base)
    it = np.nditer(base, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = base[idx]
        base[idx] = old + eps
        plus, _ = model.loss_and_grads()
        base[idx] = old - eps
        minus, _ = model.loss_and_grads()
        base[idx] = old
        grad[idx] = (plus - minus) / (2.0 * eps)
    return grad


def _community_graph(seed: int = 0, n: int = 40, k: int = 4,
                     p_in: float = 0.5, p_out: float = 0.02,
                     dim: int = 6) -> tuple:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k), n // k)
    centres = rng.normal(0.0, 2.0, (k, dim))
    x = centres[labels] + rng.normal(0.0, 0.7, (n, dim))
    edges = set()
    for v in range(n):
        edges.add((min(v, (v + 1) % n), max(v, (v + 1) % n)))
    for v in range(n):
        for u in range(v + 1, n):
            p = p_in if labels[v] == labels[u] else p_out
            if rng.random() < p:
                edges.add((v, u))
    edges = sorted(edges)
    left = x[[i for i, _ in edges]]
    right = x[[j for _, j in edges]]
    dist = np.linalg.norm(left - right, axis=1)
    edge_feat = (1.0 / (1.0 + dist))[:, None]
    return n, edges, x, labels, edge_feat


def _permute_graph(n, edges, x, y, edge_feat, perm):
    inv = np.argsort(perm)
    row = {(min(i, j), max(i, j)): k for k, (i, j) in enumerate(edges)}
    new_edges = sorted({
        (min(int(perm[i]), int(perm[j])), max(int(perm[i]), int(perm[j])))
        for i, j in edges
    })
    new_edge_feat = np.stack([
        edge_feat[row[(min(int(inv[a]), int(inv[b])),
                       max(int(inv[a]), int(inv[b])))]]
        for a, b in new_edges
    ])
    new_x = np.empty_like(x)
    new_x[perm] = x
    new_y = np.empty_like(y)
    new_y[perm] = y
    return new_edges, new_x, new_y, new_edge_feat


def demo() -> None:
    print("== closed-form message passing ==")
    n = 3
    edges = [(0, 1), (1, 2)]
    x = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    expected = {"sum": [3.0, 0.0], "mean": [1.0, 0.0], "max": [2.0, 1.0]}
    for agg in ("sum", "mean", "max"):
        model = MPNN(n, edges, x, None, n_classes=2,
                     variant="message_passing", aggregate=agg, hidden=2,
                     epochs=1, seed=0)
        _identity_x(model)
        model.params["W_s"][:] = 0.0
        model.params["W_n"][:] = np.eye(2)
        model.params["b"][:] = 0.0
        model.params["W_out"] = np.eye(2)
        model.params["b_out"][:] = 0.0
        got = model.logits([1])[0]
        assert np.allclose(got, expected[agg])
        print(f"  {agg:4s} node 1: {_fmt(got)}")

    print("\n== GRU update gate ==")
    gru = MPNN(n, edges, x, None, n_classes=2, variant="mpnn", hidden=2,
               msg_hidden=2, epochs=1, seed=0)
    _identity_x(gru)
    for key in gru.params:
        if key.startswith("W_m") or key.startswith("b_m"):
            gru.params[key][:] = 0.0
        if key.startswith(("W_i", "b_i", "W_h", "b_h")):
            gru.params[key][:] = 0.0
    gru.params["W_out"] = np.eye(2)
    gru.params["b_out"][:] = 0.0
    gru.params["b_iz"][:] = 40.0
    got = gru.logits([1])[0]
    assert np.allclose(got, x[1])
    print(f"  z=1 keeps the state: {_fmt(got)}")
    gru.params["b_iz"][:] = -40.0
    gru.params["b_ir"][:] = -40.0
    got = gru.logits([1])[0]
    assert np.allclose(got, 0.0)
    print(f"  z=0, r=0 writes zero: {_fmt(got)}")

    print("\n== edge-conditioned filter ==")
    ecc = MPNN(n, edges, x, None, n_classes=2, variant="edge_conv",
               hidden=2, msg_hidden=2, epochs=1, seed=0)
    _identity_x(ecc)
    ecc.params["W_self"][:] = 0.0
    ecc.params["b_self"][:] = 0.0
    ecc.params["W_f2"][:] = 0.0
    ecc.params["b_f1"][:] = 1.0
    ecc.params["b_f2"][:] = np.eye(2).ravel()
    ecc.params["W_out"] = np.eye(2)
    ecc.params["b_out"][:] = 0.0
    assert np.allclose(ecc.logits([0])[0], [0.0, 1.0])
    assert np.allclose(ecc.logits([1])[0], [3.0, 0.0])
    print("  no edge features: one shared filter for every edge")

    print("\n== interaction network edge states ==")
    efeat = np.array([[1.0], [2.0]])
    inet = MPNN(n, edges, x, None, n_classes=2,
                variant="interaction_network", hidden=2, msg_hidden=2,
                edge_features=efeat, epochs=1, seed=0)
    _identity_x(inet)
    inet.params["W_e1"][:] = 0.0
    inet.params["W_e1"][0, 0] = 1.0
    inet.params["W_e1"][0, 2] = 1.0
    inet.params["W_e1"][1, 4] = 1.0
    inet.params["b_e1"][:] = 0.0
    inet.params["W_e2"] = np.eye(2)
    inet.params["b_e2"][:] = 0.0
    inet.params["W_v1"][:] = 0.0
    inet.params["W_v1"][0, 0] = 1.0
    inet.params["W_v1"][1, 3] = 1.0
    inet.params["b_v1"][:] = 0.0
    inet.params["W_v2"] = np.eye(2)
    inet.params["b_v2"][:] = 0.0
    inet.params["W_out"] = np.eye(2)
    inet.params["b_out"][:] = 0.0
    got = inet.logits([0])[0]
    assert np.allclose(got, [1.0, 1.0])
    print(f"  edge feature 1.0: {_fmt(got)}")
    other = MPNN(n, edges, x, None, n_classes=2,
                 variant="interaction_network", hidden=2, msg_hidden=2,
                 edge_features=np.array([[2.0], [2.0]]), epochs=1, seed=0)
    for key in inet.params:
        other.params[key] = inet.params[key].copy()
    other.X = other.features.copy()
    got = other.logits([0])[0]
    assert np.allclose(got, [1.0, 2.0])
    print(f"  edge feature 2.0: {_fmt(got)}")

    print("\n== permutation equivariance ==")
    rng = np.random.default_rng(11)
    n_p = 8
    edges_p = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
               (7, 0), (0, 4)]
    x_p = rng.normal(size=(n_p, 3))
    y_p = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    ef_p = rng.normal(size=(len(edges_p), 2))
    perm = rng.permutation(n_p)
    new_edges, new_x, new_y, new_ef = _permute_graph(
        n_p, edges_p, x_p, y_p, ef_p, perm)
    for variant in VARIANTS:
        kw = dict(n_classes=3, variant=variant, hidden=4, msg_hidden=4,
                  epochs=1, seed=5)
        if variant != "message_passing":
            kw["edge_features"] = ef_p
        base = MPNN(n_p, edges_p, x_p, y_p, **kw)
        if variant != "message_passing":
            kw["edge_features"] = new_ef
        other = MPNN(n_p, new_edges, new_x, new_y, **kw)
        for key in base.params:
            other.params[key] = base.params[key].copy()
        assert np.allclose(other.logits()[perm], base.logits())
        print(f"  {variant:20s} logits permute with the nodes")

    print("\n== sum and mean on a regular graph ==")
    n_r = 6
    edges_r = [(i, (i + 1) % n_r) for i in range(n_r)]
    x_r = rng.normal(size=(n_r, 2))
    y_r = np.array([0, 1, 0, 1, 0, 1])
    mean_model = MPNN(n_r, edges_r, x_r, y_r, n_classes=2,
                      variant="message_passing", aggregate="mean",
                      hidden=3, epochs=1, seed=3)
    sum_model = MPNN(n_r, edges_r, x_r, y_r, n_classes=2,
                     variant="message_passing", aggregate="sum",
                     hidden=3, epochs=1, seed=3)
    for key in mean_model.params:
        sum_model.params[key] = mean_model.params[key].copy()
    sum_model.params["W_n"] = mean_model.params["W_n"] / 3.0
    assert np.allclose(sum_model.logits(), mean_model.logits())
    print("  sum with W_n/3 equals mean on a 3-regular graph")

    print("\n== max aggregation ==")
    star = MPNN(3, [(0, 1), (0, 2)],
                np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]]), None,
                n_classes=2, variant="message_passing", aggregate="max",
                hidden=2, epochs=1, seed=0)
    _identity_x(star)
    star.params["W_s"][:] = 0.0
    star.params["W_n"][:] = np.eye(2)
    star.params["b"][:] = 0.0
    star.params["W_out"] = np.eye(2)
    star.params["b_out"][:] = 0.0
    got = star.logits([0])[0]
    assert np.allclose(got, [2.0, 3.0])
    print(f"  coordinatewise max: {_fmt(got)}")

    print("\n== finite differences ==")
    n_g = 6
    edges_g = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]
    x_g = rng.normal(size=(n_g, 3))
    y_g = np.array([0, 1, 2, 0, 1, 2])
    ef_g = rng.normal(size=(len(edges_g), 2))
    for variant, agg in [("mpnn", "sum"), ("edge_conv", "sum"),
                         ("interaction_network", "sum"),
                         ("message_passing", "sum"),
                         ("message_passing", "max")]:
        kw = dict(n_classes=3, variant=variant, hidden=3, msg_hidden=4,
                  aggregate=agg, epochs=1, seed=1)
        if variant != "message_passing":
            kw["edge_features"] = ef_g
        model = MPNN(n_g, edges_g, x_g, y_g, **kw)
        _loss, grads = model.loss_and_grads()
        worst = 0.0
        for key in model.params:
            numeric = _numeric_grad(model, key)
            worst = max(worst, float(np.max(np.abs(grads[key] - numeric))))
        assert worst < 1e-6
        print(f"  {variant} ({agg}): {worst:.1e}")

    print("\n== node classification ==")
    n_c, edges_c, x_c, y_c, ef_c = _community_graph()
    split = np.random.default_rng(1).permutation(n_c)
    train = split[:32]
    test = split[32:]
    y_train = np.full(n_c, -1)
    y_train[train] = y_c[train]
    for variant in VARIANTS:
        kw = dict(n_classes=4, variant=variant, hidden=8, msg_hidden=8,
                  epochs=200, lr=0.05, seed=0)
        if variant != "message_passing":
            kw["edge_features"] = ef_c
        model = MPNN(n_c, edges_c, x_c, y_train, **kw).fit()
        train_acc = model.accuracy(train, y_c[train])
        test_acc = model.accuracy(test, y_c[test])
        assert train_acc == 1.0 and test_acc == 1.0
        print(f"  {variant:20s} train={train_acc:.3f} test={test_acc:.3f} "
              f"loss={model.loss_history[0]:.4f}->"
              f"{model.loss_history[-1]:.4f}")

    print("\n== refusals ==")
    y3 = np.array([0, 1, -1])
    base = MPNN(3, [(0, 1)], x, y3, n_classes=2, epochs=1)
    bad = [
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, variant="gnn"),
        lambda: MPNN(1, [], np.zeros((1, 2)), None, n_classes=2),
        lambda: MPNN(True, [], np.zeros((1, 2)), None, n_classes=2),
        lambda: MPNN(2.5, [], np.zeros((2, 2)), None, n_classes=2),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=1),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=True),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2.5),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, hidden=0),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, hidden=True),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, hidden=2.5),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, msg_hidden=0),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, msg_hidden=2.5),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, epochs=0),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, epochs=2.5),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, seed=-1),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, seed=1.5),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, lr=0.0),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, lr=np.inf),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, lr=np.nan),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2, weight_decay=-1.0),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     weight_decay=np.inf),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     aggregate="median"),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     variant="mpnn", aggregate="mean"),
        lambda: MPNN(3, [(0, 1)], None, None, n_classes=2),
        lambda: MPNN(3, [(0, 1)], np.zeros(3), None, n_classes=2),
        lambda: MPNN(3, [(0, 1)], np.zeros((2, 2)), None, n_classes=2),
        lambda: MPNN(3, [(0, 1)], np.zeros((3, 0)), None, n_classes=2),
        lambda: MPNN(3, [(0, 1)], np.full((3, 2), np.nan), None,
                     n_classes=2),
        lambda: MPNN(3, [(0, 1)], x, np.array([0, 1]), n_classes=2),
        lambda: MPNN(3, [(0, 1)], x, np.array([0.0, 1.0, -1.0]),
                     n_classes=2),
        lambda: MPNN(3, [(0, 1)], x, np.array([0, 1, -2]), n_classes=2),
        lambda: MPNN(3, [(0, 1)], x, np.array([0, 1, 2]), n_classes=2),
        lambda: MPNN(3, [(0, 0)], x, None, n_classes=2),
        lambda: MPNN(3, [(0, 1), (1, 0)], x, None, n_classes=2),
        lambda: MPNN(3, [(0, 3)], x, None, n_classes=2),
        lambda: MPNN(3, [(0, -1)], x, None, n_classes=2),
        lambda: MPNN(3, [(0.0, 1.0)], x, None, n_classes=2),
        lambda: MPNN(3, [(0, 1, 2)], x, None, n_classes=2),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     edge_features=np.zeros((2, 1))),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     edge_features=np.zeros(1)),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     edge_features=np.zeros((1, 0))),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     edge_features=np.full((1, 1), np.nan)),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2,
                     variant="message_passing",
                     edge_features=np.zeros((1, 1))),
        lambda: base.logits([0, 0]),
        lambda: base.logits([3]),
        lambda: base.logits([]),
        lambda: base.accuracy([0], [0, 1]),
        lambda: base.accuracy([0], [0.5]),
        lambda: base.accuracy([0], [5]),
        lambda: base.accuracy([2]),
        lambda: MPNN(3, [(0, 1)], x, None, n_classes=2).loss_and_grads(),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\nmpnn demo passed")


if __name__ == "__main__":
    demo()
