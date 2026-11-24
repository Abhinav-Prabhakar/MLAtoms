"""Graph convolutional network — from the spectral filter to the layer.

Chapter:   15-graphs
Companion: gcn.md
Tier 1 · 5 variants: gcn, spectral_gcn, normalized_adjacency, self_loop,
node_classification
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("gcn", "spectral_gcn", "normalized_adjacency", "self_loop",
            "node_classification")


class GCN:
    """A two-layer graph convolutional network on a fixed undirected graph.

    `features` has shape (n, d), `labels` has shape (n,) with -1 for an
    unlabelled node, and `n_classes` is the number of classes. The variant
    chooses the propagation matrix; `spectral_gcn` trains a one-layer spectral
    filter instead of the two-layer spatial model.
    """

    def __init__(self, n: int, edges=(), weights=None, features=None,
                 labels=None, *, n_classes=None, variant: str = "gcn",
                 hidden: int = 8, seed: int = 0, lr: float = 0.05,
                 epochs: int = 300, weight_decay: float = 5e-4) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be an integer >= 1")
        if not isinstance(hidden, (int, np.integer)) or hidden < 1:
            raise ValueError("hidden must be an integer >= 1")
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not np.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite")
        self.n = int(n)
        self.variant = variant
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.edges, self.weights = self._check_edges(edges, weights)

        if features is None:
            raise ValueError("features are required")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n or x.shape[1] < 1:
            raise ValueError(f"features must have shape ({self.n}, d), d >= 1")
        if not np.all(np.isfinite(x)):
            raise ValueError("features must be finite")
        self.features = x
        self.n_classes = self._check_classes(n_classes)
        self.labels = self._check_labels(labels)
        self.params = None
        self.losses: list = []
        self._eigen = None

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
                raise ValueError("self-loops are added internally; drop them")
            if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
                raise ValueError("duplicate edges; merge them first")
        w = np.ones(len(e)) if weights is None else np.asarray(weights, float)
        if w.shape != (len(e),):
            raise ValueError("weights must hold one value per edge")
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be positive and finite")
        return e, w

    def _check_classes(self, n_classes):
        if n_classes is None:
            return None
        if (not isinstance(n_classes, (int, np.integer))
                or isinstance(n_classes, bool) or n_classes < 2):
            raise ValueError("n_classes must be an integer >= 2")
        return int(n_classes)

    def _check_labels(self, labels):
        if labels is None:
            return None
        y = np.asarray(labels)
        if y.shape != (self.n,):
            raise ValueError(f"labels must have shape ({self.n},)")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be integers")
        y = y.astype(int)
        if self.n_classes is None:
            raise ValueError("n_classes is required when labels are given")
        if y.min() < -1 or y.max() >= self.n_classes:
            raise ValueError(f"labels must lie in -1..{self.n_classes - 1}")
        return y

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

    def laplacian(self, normalized: bool = True) -> np.ndarray:
        """(n, n) Laplacian, symmetric-normalised by default."""
        a = self.adjacency()
        d = a.sum(axis=1)
        if not normalized:
            return np.diag(d) - a
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
        return np.eye(self.n) - inv[:, None] * a * inv[None, :]

    def spectrum(self, normalized: bool = True) -> np.ndarray:
        """Sorted eigenvalues of the (normalised) Laplacian."""
        return np.linalg.eigvalsh(self.laplacian(normalized))

    def _eigh(self) -> tuple:
        """Cached eigendecomposition of the normalised Laplacian."""
        if self._eigen is None:
            self._eigen = np.linalg.eigh(self.laplacian(True))
        return self._eigen

    def propagation(self, variant=None) -> np.ndarray:
        """Return the (n, n) propagation matrix for a variant."""
        v = self.variant if variant is None else variant
        if v not in VARIANTS:
            raise ValueError(f"unknown variant {v!r}")
        if v == "spectral_gcn":
            if self.params is not None:
                _, u = self._eigh()
                return (u * self.params["theta"]) @ u.T
            return self.spectral_filter_matrix(lambda lam: 1.0 / (1.0 + lam))
        a = self.adjacency()
        if v == "normalized_adjacency":
            d = a.sum(axis=1)
            inv = np.zeros(self.n)
            inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
            return inv[:, None] * a * inv[None, :]
        at = a + np.eye(self.n)
        if v == "self_loop":
            return at / at.sum(axis=1)[:, None]
        deg = at.sum(axis=1)
        inv = 1.0 / np.sqrt(deg)
        return inv[:, None] * at * inv[None, :]

    def spectral_filter_matrix(self, response) -> np.ndarray:
        """(n, n) matrix U diag(response(lambda)) U^T of L_sym."""
        lam, u = self._eigh()
        g = np.asarray(response(lam), dtype=float)
        if g.shape != lam.shape:
            raise ValueError("response must return one value per eigenvalue")
        if not np.all(np.isfinite(g)):
            raise ValueError("response must be finite")
        return (u * g) @ u.T

    def spectral_filter(self, x, response) -> np.ndarray:
        """Apply the spectral filter to (n, d) features."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n:
            raise ValueError(f"x must have shape ({self.n}, d)")
        return self.spectral_filter_matrix(response) @ x

    def chebyshev(self, x, coeffs) -> np.ndarray:
        """First-order Chebyshev filter with Lambda_tilde = Lambda - I."""
        c = np.asarray(coeffs, dtype=float)
        if c.shape != (2,):
            raise ValueError("coeffs must have shape (2,)")
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n:
            raise ValueError(f"x must have shape ({self.n}, d)")
        lap = self.laplacian(True)
        return c[0] * x + c[1] * ((lap - np.eye(self.n)) @ x)

    # -- model ---------------------------------------------------------------- #
    def _init_params(self, rng) -> dict:
        d = self.features.shape[1]
        h, c = self.hidden, self.n_classes
        return {
            "W1": rng.normal(0.0, np.sqrt(2.0 / (d + h)), (d, h)),
            "b1": np.zeros(h),
            "W2": rng.normal(0.0, np.sqrt(2.0 / (h + c)), (h, c)),
            "b2": np.zeros(c),
        }

    def _spectral_params(self, rng) -> dict:
        d = self.features.shape[1]
        lam = self._eigh()[0]
        return {
            "W": rng.normal(0.0, np.sqrt(2.0 / (d + self.n_classes)),
                            (d, self.n_classes)),
            "b": np.zeros(self.n_classes),
            "theta": 1.0 / (1.0 + lam),
        }

    def forward(self, params=None, x=None) -> tuple:
        """Return (n, n_classes) logits and a cache for the backward pass."""
        if params is None:
            params = self.params
        if params is None:
            raise RuntimeError("fit the model or pass params")
        x = self.features if x is None else np.asarray(x, dtype=float)
        if x.shape != self.features.shape:
            raise ValueError(f"x must have shape {self.features.shape}")
        if self.variant == "spectral_gcn":
            _, u = self._eigh()
            z = x @ params["W"]
            y = u @ (params["theta"][:, None] * (u.T @ z)) + params["b"]
            return y, (x, u, z)
        p = self.propagation()
        z1 = p @ x @ params["W1"] + params["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = p @ h1 @ params["W2"] + params["b2"]
        return z2, (x, p, z1, h1)

    def _cross_entropy(self, logits, mask) -> tuple:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise ValueError("at least one label is required")
        z = logits[idx]
        y = self.labels[idx]
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        loss = -float(logp[np.arange(idx.size), y].mean())
        grad = np.zeros_like(logits)
        d = np.exp(logp)
        d[np.arange(idx.size), y] -= 1.0
        grad[idx] = d / idx.size
        return loss, grad

    def _loss_and_grad(self, params, mask) -> tuple:
        logits, (x, p, z1, h1) = self.forward(params)
        loss, d2 = self._cross_entropy(logits, mask)
        wd = self.weight_decay
        loss += 0.5 * wd * (float(np.sum(params["W1"] ** 2))
                            + float(np.sum(params["W2"] ** 2)))
        grads = {
            "W2": (p @ h1).T @ d2 + wd * params["W2"],
            "b2": d2.sum(axis=0),
        }
        dh1 = p.T @ (d2 @ params["W2"].T)
        dz1 = dh1 * (z1 > 0.0)
        grads["W1"] = (p @ x).T @ dz1 + wd * params["W1"]
        grads["b1"] = dz1.sum(axis=0)
        return loss, grads

    def _spectral_loss_and_grad(self, params, mask) -> tuple:
        logits, (x, u, z) = self.forward(params)
        loss, dy = self._cross_entropy(logits, mask)
        wd = self.weight_decay
        loss += 0.5 * wd * float(np.sum(params["W"] ** 2))
        q = u.T @ z
        dr = u.T @ dy
        grads = {
            "W": x.T @ (u @ (params["theta"][:, None] * dr))
                 + wd * params["W"],
            "b": dy.sum(axis=0),
            "theta": (dr * q).sum(axis=1),
        }
        return loss, grads

    def fit(self) -> GCN:
        """Train with full-batch Adam; returns self."""
        if self.labels is None:
            raise ValueError("fit needs labels")
        mask = self.labels >= 0
        if not mask.any():
            raise ValueError("at least one label is required")
        if self.variant == "gcn" and not mask.all():
            raise ValueError("gcn needs every node labelled")
        if self.n_classes is None:
            raise ValueError("n_classes is required")
        present = np.unique(self.labels[mask])
        if present.size != self.n_classes:
            raise ValueError("every class needs at least one label")
        rng = np.random.default_rng(self.seed)
        if self.variant == "spectral_gcn":
            params = self._spectral_params(rng)
            loss_fn = self._spectral_loss_and_grad
        else:
            params = self._init_params(rng)
            loss_fn = self._loss_and_grad
        state = {k: (np.zeros_like(v), np.zeros_like(v))
                 for k, v in params.items()}
        self.losses = []
        b1, b2, eps = 0.9, 0.999, 1e-8
        for step in range(1, self.epochs + 1):
            loss, grads = loss_fn(params, mask)
            self.losses.append(loss)
            for k, g in grads.items():
                m, v = state[k]
                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * g * g
                state[k] = (m, v)
                mhat = m / (1.0 - b1 ** step)
                vhat = v / (1.0 - b2 ** step)
                params[k] = params[k] - self.lr * mhat / (np.sqrt(vhat) + eps)
        self.params = params
        return self

    def predict(self) -> np.ndarray:
        """(n,) predicted class per node."""
        if self.params is None:
            raise RuntimeError("fit the model first")
        logits, _ = self.forward()
        return logits.argmax(axis=1)

    def accuracy(self, mask=None) -> float:
        """Fraction correct on `mask`, which defaults to the labelled nodes."""
        if self.labels is None:
            raise ValueError("accuracy needs labels")
        if self.params is None:
            raise RuntimeError("fit the model first")
        if mask is None:
            mask = self.labels >= 0
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n,):
            raise ValueError(f"mask must have shape ({self.n},)")
        return float(np.mean(self.predict()[mask] == self.labels[mask]))


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def community_graph() -> list:
    """Three 4-node communities (a cycle plus a chord) with three bridges."""
    edges = []
    for c in range(3):
        b = 4 * c
        edges += [(b, b + 1), (b + 1, b + 2), (b + 2, b + 3),
                  (b + 3, b), (b, b + 2)]
    edges += [(1, 4), (5, 8), (9, 2)]
    return edges


def community_data() -> tuple:
    """(features, truth, labels, labelled) for the 12-node graph."""
    rng = np.random.default_rng(0)
    truth = np.repeat(np.arange(3), 4)
    means = np.array([[2.0, 0.0], [0.0, 2.0], [-2.0, -2.0]])
    features = means[truth] + rng.normal(0.0, 0.35, (12, 2))
    labelled = np.array([True, True, False, False] * 3)
    labels = np.where(labelled, truth, -1)
    return features, truth, labels, labelled


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def demo() -> None:
    edges = community_graph()
    features, truth, labels, labelled = community_data()
    n = 12

    print("== propagation matrices ==")
    g = GCN(n, edges, features=features, labels=truth, n_classes=3)
    d = g.degrees()
    ps = g.propagation("normalized_adjacency")
    pt = g.propagation("gcn")
    pr = g.propagation("self_loop")
    print(f"  {'matrix':24s} {'sym':>5s} {'row sum':>8s} {'min eig':>9s} "
          f"{'max eig':>9s}")
    for name, p in (("normalized_adjacency", ps), ("gcn", pt),
                    ("self_loop", pr)):
        sym = bool(np.abs(p - p.T).max() < 1e-12)
        rows = "1" if np.allclose(p.sum(axis=1), 1.0) else "varies"
        ev = np.linalg.eigvalsh(p) if sym else np.linalg.eigvals(p).real
        print(f"  {name:24s} {str(sym):>5s} {rows:>8s} {ev.min():9.4f} "
              f"{ev.max():9.4f}")
    assert np.allclose(ps, ps.T) and np.allclose(np.diag(ps), 0.0)
    assert np.allclose(ps @ np.sqrt(d), np.sqrt(d))
    assert np.allclose(pt, pt.T)
    assert np.allclose(pt @ np.sqrt(1.0 + d), np.sqrt(1.0 + d))
    assert np.allclose(pr.sum(axis=1), 1.0)
    assert np.allclose(np.sort(np.linalg.eigvals(pr).real),
                       np.sort(np.linalg.eigvalsh(pt)))
    assert abs(np.linalg.eigvalsh(pt)[-1] - 1.0) < 1e-12
    assert np.linalg.eigvalsh(pt).min() > -1.0
    assert np.linalg.eigvalsh(ps).min() >= -1.0 - 1e-12
    assert abs(np.linalg.eigvalsh(np.eye(n) + ps)[-1] - 2.0) < 1e-12

    print("  path 4 (bipartite):")
    p4 = GCN(4, [(0, 1), (1, 2), (2, 3)], features=np.eye(4),
             labels=np.array([0, 0, 1, 1]), n_classes=2)
    p4_sym = p4.propagation("normalized_adjacency")
    p4_til = p4.propagation("gcn")
    print(f"    min eig P_sym {np.linalg.eigvalsh(p4_sym)[0]:.6f}, "
          f"P_tilde {np.linalg.eigvalsh(p4_til)[0]:.6f}")
    assert abs(np.linalg.eigvalsh(p4_sym)[0] + 1.0) < 1e-12
    assert np.linalg.eigvalsh(p4_til)[0] > -1.0 + 1e-9

    print("  isolated node 2:")
    iso = GCN(3, [(0, 1)], features=np.eye(3),
              labels=np.array([0, 0, 1]), n_classes=2)
    iso_sym = iso.propagation("normalized_adjacency")
    iso_til = iso.propagation("gcn")
    iso_rw = iso.propagation("self_loop")
    print(f"    P_sym row {iso_sym[2].tolist()}")
    print(f"    P_tilde row {iso_til[2].tolist()}")
    assert np.allclose(iso_sym[2], 0.0)
    assert np.allclose(iso_til[2], [0.0, 0.0, 1.0])
    assert np.allclose(iso_rw[2], [0.0, 0.0, 1.0])

    print("\n== spectral filter ==")
    lap = g.laplacian(True)
    lam = g.spectrum(True)
    print(f"  lambda = {' '.join(f'{v:6.3f}' for v in lam)}")
    one = g.spectral_filter(features, lambda v: np.ones_like(v))
    passthrough = g.spectral_filter(features, lambda v: 1.0 - v)
    cheb = g.chebyshev(features, [0.0, -1.0])
    assert np.allclose(one, features)
    assert np.allclose(passthrough, ps @ features)
    assert np.allclose(cheb, ps @ features)
    assert np.allclose(g.spectral_filter_matrix(lambda v: v), lap)
    f = g.spectral_filter_matrix(lambda v: 1.0 / (1.0 + v))
    assert np.allclose(f, f.T)
    assert np.allclose(f @ lap, lap @ f)
    e0 = float(np.sum(features * (lap @ features)))
    y = f @ features
    e1 = float(np.sum(y * (lap @ y)))
    print(f"  low-pass Dirichlet energy {e0:.3f} -> {e1:.3f}")
    assert e1 < e0
    print("  filter 1 is the identity; filter 1-lambda is P_sym; "
          "Chebyshev agrees")

    print("\n== node classification ==")
    print(f"  {'variant':22s} {'loss':>8s} {'->':>8s} {'labelled':>9s} "
          f"{'all':>6s}")
    runs = {}
    for variant, use_mask in (
        ("gcn", False),
        ("normalized_adjacency", False),
        ("self_loop", False),
        ("spectral_gcn", False),
        ("node_classification", True),
    ):
        lab = labels if use_mask else truth
        model = GCN(n, edges, features=features, labels=lab, n_classes=3,
                    variant=variant, hidden=8, seed=0, lr=0.05, epochs=400)
        model.fit()
        pred = model.predict()
        acc_lab = float(np.mean(pred[labelled] == truth[labelled]))
        acc_all = float(np.mean(pred == truth))
        print(f"  {variant:22s} {model.losses[0]:8.4f} "
              f"{model.losses[-1]:8.4f} {acc_lab:9.3f} {acc_all:6.3f}")
        assert model.losses[-1] < model.losses[0]
        assert acc_lab == 1.0
        assert acc_all > 0.9
        runs[variant] = model
    print(f"  gcn predictions {runs['gcn'].predict().tolist()}")
    print(f"  truth           {truth.tolist()}")
    assert np.array_equal(runs["gcn"].predict(), truth)
    assert np.array_equal(runs["node_classification"].predict(), truth)

    again = GCN(n, edges, features=features, labels=truth, n_classes=3,
                variant="gcn", hidden=8, seed=0, lr=0.05, epochs=400).fit()
    assert np.array_equal(again.predict(), runs["gcn"].predict())
    assert np.allclose(again.losses, runs["gcn"].losses)

    print("\n== refusals ==")
    cases = [
        lambda: GCN(0, edges, features=features, labels=truth, n_classes=3),
        lambda: GCN(2.5, edges, features=features, labels=truth, n_classes=3),
        lambda: GCN(True, edges, features=features, labels=truth, n_classes=3),
        lambda: GCN(n, edges + [(0, 0)], features=features, labels=truth,
                    n_classes=3),
        lambda: GCN(n, edges + [(0, 1)], features=features, labels=truth,
                    n_classes=3),
        lambda: GCN(n, [(0, 12)], features=features, labels=truth, n_classes=3),
        lambda: GCN(n, [(0, 1.0)], features=features, labels=truth,
                    n_classes=3),
        lambda: GCN(n, edges, weights=[1.0], features=features, labels=truth,
                    n_classes=3),
        lambda: GCN(n, edges, weights=np.zeros(len(edges)), features=features,
                    labels=truth, n_classes=3),
        lambda: GCN(n, edges, weights=-np.ones(len(edges)), features=features,
                    labels=truth, n_classes=3),
        lambda: GCN(n, edges, features=None, labels=truth, n_classes=3),
        lambda: GCN(n, edges, features=features[:, 0], labels=truth,
                    n_classes=3),
        lambda: GCN(n, edges, features=features[:5], labels=truth,
                    n_classes=3),
        lambda: GCN(n, edges, features=np.full((n, 2), np.nan), labels=truth,
                    n_classes=3),
        lambda: GCN(n, edges, features=features, labels=truth[:-1],
                    n_classes=3),
        lambda: GCN(n, edges, features=features, labels=truth.astype(float),
                    n_classes=3),
        lambda: GCN(n, edges, features=features, labels=truth + 3,
                    n_classes=3),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=1),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=2.5),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    hidden=0),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    epochs=0),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    seed=-1),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    lr=0.0),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    lr=np.nan),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    weight_decay=-1.0),
        lambda: GCN(n, edges, features=features, labels=truth, n_classes=3,
                    variant="nope"),
        lambda: GCN(n, edges, features=features, labels=None,
                    n_classes=3).fit(),
        lambda: GCN(n, edges, features=features, labels=labels, n_classes=3,
                    variant="gcn").fit(),
        lambda: GCN(3, [(0, 1)], features=np.eye(3),
                    labels=np.array([0, -1, -1]), n_classes=2).fit(),
        lambda: GCN(n, edges, features=features, labels=truth,
                    n_classes=3).predict(),
        lambda: GCN(n, edges, features=features, labels=truth,
                    n_classes=3).accuracy(),
        lambda: g.propagation("nope"),
        lambda: g.spectral_filter(features[:5], lambda v: v),
        lambda: g.chebyshev(features, [1.0]),
        lambda: g.spectral_filter(features, lambda v: v[:-1]),
        lambda: g.spectral_filter(features,
                                  lambda v: np.full_like(v, np.nan)),
        lambda: runs["gcn"].accuracy(np.ones(5, dtype=bool)),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\ngcn demo passed")


if __name__ == "__main__":
    demo()
