"""Label propagation — harmonic functions, clamping and spreading.

Chapter:   15-graphs
Companion: label_propagation.md
Tier 2 · 4 variants: harmonic, clamping, label_spreading, iterative
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("harmonic", "clamping", "label_spreading", "iterative")


class LabelPropagation:
    """Semi-supervised labels on a fixed weighted graph.

    `labels` has shape (n,) with -1 for an unlabelled node and 0..c-1 for a
    labelled one. The variant picks the solver: `harmonic` solves the
    boundary-value problem exactly, `clamping` iterates the random walk with
    hard labels, `label_spreading` solves the soft ridge problem, and
    `iterative` runs SOR on the harmonic system.
    """

    def __init__(self, n: int, edges=(), weights=None, labels=None, *,
                 n_classes: int | None = None, variant: str = "harmonic",
                 alpha: float = 0.2, omega: float = 1.0,
                 max_iter: int = 1000, tol: float = 1e-10) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be an integer >= 1")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be an integer >= 1")
        if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if not np.isfinite(omega) or not 0.0 < omega < 2.0:
            raise ValueError("omega must lie in (0, 2)")
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("tol must be positive and finite")
        self.n = int(n)
        self.variant = variant
        self.alpha = float(alpha)
        self.omega = float(omega)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.edges, self.weights = self._check_edges(edges, weights)
        self.n_classes = self._check_classes(n_classes)
        self.labels = self._check_labels(labels)
        self.scores = None
        self.steps = 0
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

    def laplacian(self, normalized: bool = False) -> np.ndarray:
        """(n, n) combinatorial Laplacian, or its symmetric normalisation."""
        a = self.adjacency()
        d = a.sum(axis=1)
        if not normalized:
            return np.diag(d) - a
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
        return np.eye(self.n) - inv[:, None] * a * inv[None, :]

    def normalized_adjacency(self) -> np.ndarray:
        """(n, n) symmetric normalised adjacency D^-1/2 A D^-1/2."""
        a = self.adjacency()
        d = a.sum(axis=1)
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
        return inv[:, None] * a * inv[None, :]

    def random_walk(self) -> np.ndarray:
        """(n, n) row-stochastic D^-1 A; isolated rows are zero."""
        a = self.adjacency()
        d = a.sum(axis=1)
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / d[d > 0]
        return inv[:, None] * a

    def components(self) -> list:
        """Connected components as sorted lists of node indices."""
        a = self.adjacency()
        seen = np.zeros(self.n, dtype=bool)
        comps = []
        for start in range(self.n):
            if seen[start]:
                continue
            seen[start] = True
            stack = [start]
            comp = []
            while stack:
                i = stack.pop()
                comp.append(i)
                for j in np.flatnonzero(a[i] > 0.0):
                    if not seen[j]:
                        seen[j] = True
                        stack.append(int(j))
            comps.append(sorted(comp))
        return comps

    def _one_hot(self) -> tuple:
        lab = self.labels >= 0
        y = np.zeros((self.n, self.n_classes))
        y[np.flatnonzero(lab), self.labels[lab]] = 1.0
        return y, lab

    def _require_labels_per_component(self) -> None:
        lab = self.labels >= 0
        for comp in self.components():
            if not lab[comp].any():
                raise ValueError("every component needs at least one label")

    # -- solvers -------------------------------------------------------------- #
    def harmonic(self) -> np.ndarray:
        """Exact harmonic solution with hard boundary labels."""
        y, lab = self._one_hot()
        if not lab.any():
            raise ValueError("at least one label is required")
        self._require_labels_per_component()
        unlab = ~lab
        if not unlab.any():
            return y.copy()
        u = np.flatnonzero(unlab)
        bnd = np.flatnonzero(lab)
        lap = self.laplacian()
        f = y.copy()
        f[u] = np.linalg.solve(lap[np.ix_(u, u)],
                               self.adjacency()[np.ix_(u, bnd)] @ y[bnd])
        self.steps = 0
        self.history = []
        return f

    def clamping(self) -> np.ndarray:
        """Zhu-Ghahramani iteration: walk, then reset the labelled rows."""
        y, lab = self._one_hot()
        if not lab.any():
            raise ValueError("at least one label is required")
        self._require_labels_per_component()
        s = self.random_walk()
        f = y.copy()
        hist = []
        for _ in range(self.max_iter):
            new = s @ f
            new[lab] = y[lab]
            change = float(np.abs(new - f).max())
            hist.append(change)
            f = new
            if change < self.tol:
                break
        else:
            raise RuntimeError("clamping did not converge")
        self.steps = len(hist)
        self.history = hist
        return f

    def spreading(self) -> np.ndarray:
        """Zhou et al. label spreading: soft labels, no clamping."""
        y, lab = self._one_hot()
        if not lab.any():
            raise ValueError("at least one label is required")
        s = self.normalized_adjacency()
        f = np.linalg.solve(np.eye(self.n) - self.alpha * s,
                            (1.0 - self.alpha) * y)
        self.steps = 1
        self.history = []
        return f

    def iterative(self) -> np.ndarray:
        """SOR sweeps on the harmonic system, labelled rows fixed."""
        y, lab = self._one_hot()
        if not lab.any():
            raise ValueError("at least one label is required")
        self._require_labels_per_component()
        a = self.adjacency()
        d = a.sum(axis=1)
        u = np.flatnonzero(~lab)
        f = y.copy()
        if u.size == 0:
            self.steps = 0
            self.history = []
            return f
        hist = []
        for _ in range(self.max_iter):
            for i in u:
                f[i] = ((1.0 - self.omega) * f[i]
                        + self.omega * (a[i] @ f) / d[i])
            res = float(np.abs(a[u] @ f - d[u][:, None] * f[u]).max())
            hist.append(res)
            if res < self.tol:
                break
        else:
            raise RuntimeError("iterative did not converge")
        self.steps = len(hist)
        self.history = hist
        return f

    # -- model ---------------------------------------------------------------- #
    def fit(self) -> LabelPropagation:
        """Run the chosen solver; returns self."""
        if self.labels is None:
            raise ValueError("fit needs labels")
        lab = self.labels >= 0
        if not lab.any():
            raise ValueError("at least one label is required")
        if np.unique(self.labels[lab]).size != self.n_classes:
            raise ValueError("every class needs at least one label")
        if self.variant == "harmonic":
            self.scores = self.harmonic()
        elif self.variant == "clamping":
            self.scores = self.clamping()
        elif self.variant == "label_spreading":
            self.scores = self.spreading()
        else:
            self.scores = self.iterative()
        return self

    def predict(self) -> np.ndarray:
        """(n,) class with the largest score per node."""
        if self.scores is None:
            raise RuntimeError("fit the model first")
        return self.scores.argmax(axis=1)

    def accuracy(self, truth=None, mask=None) -> float:
        """Fraction correct; defaults to the labelled nodes."""
        if self.scores is None:
            raise RuntimeError("fit the model first")
        if truth is None:
            if self.labels is None:
                raise ValueError("accuracy needs labels")
            truth = self.labels
            if mask is None:
                mask = truth >= 0
        truth = np.asarray(truth)
        if truth.shape != (self.n,):
            raise ValueError(f"truth must have shape ({self.n},)")
        if mask is None:
            mask = np.ones(self.n, dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n,):
            raise ValueError(f"mask must have shape ({self.n},)")
        if not mask.any():
            raise ValueError("mask must select at least one node")
        return float(np.mean(self.predict()[mask] == truth[mask]))

    def energy(self, scores=None) -> float:
        """Dirichlet energy 1/2 tr(F^T L F)."""
        f = self.scores if scores is None else np.asarray(scores, float)
        if f is None:
            raise RuntimeError("fit the model first")
        if f.shape != (self.n, self.n_classes):
            raise ValueError(f"scores must have shape ({self.n}, "
                             f"{self.n_classes})")
        return 0.5 * float(np.sum(f * (self.laplacian() @ f)))

    def residual(self, scores=None) -> float:
        """Largest harmonic residual on the unlabelled nodes."""
        f = self.scores if scores is None else np.asarray(scores, float)
        if f is None:
            raise RuntimeError("fit the model first")
        if f.shape != (self.n, self.n_classes):
            raise ValueError(f"scores must have shape ({self.n}, "
                             f"{self.n_classes})")
        unlab = self.labels < 0
        if not unlab.any():
            return 0.0
        return float(np.abs((self.laplacian() @ f)[unlab]).max())


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def path(n: int) -> list:
    """Edges of the path 0 - 1 - ... - (n-1)."""
    return [(i, i + 1) for i in range(n - 1)]


def cycle(n: int) -> list:
    """Edges of the cycle 0 - 1 - ... - (n-1) - 0."""
    return [(i, (i + 1) % n) for i in range(n)]


def star(k: int) -> list:
    """Edges of the star with centre 0 and k leaves."""
    return [(0, i) for i in range(1, k + 1)]


def complete(n: int) -> list:
    """Edges of the complete graph K_n."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def grid(rows: int, cols: int) -> list:
    """Edges of a rows-by-cols four-neighbour grid, row-major."""
    edges = []
    for i in range(rows):
        for j in range(cols):
            u = i * cols + j
            if i + 1 < rows:
                edges.append((u, (i + 1) * cols + j))
            if j + 1 < cols:
                edges.append((u, i * cols + j + 1))
    return edges


def community_graph() -> list:
    """Three 4-node communities (a cycle plus a chord) with three bridges."""
    edges = []
    for c in range(3):
        b = 4 * c
        edges += [(b, b + 1), (b + 1, b + 2), (b + 2, b + 3),
                  (b + 3, b), (b, b + 2)]
    edges += [(1, 4), (5, 8), (9, 2)]
    return edges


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
    print("== harmonic functions ==")
    p5 = LabelPropagation(5, path(5), labels=[0, -1, -1, -1, 1],
                          n_classes=2).fit()
    print(f"  path 5       {np.round(p5.scores[:, 1], 6).tolist()}")
    assert np.allclose(p5.scores[:, 1], [0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(p5.scores.sum(axis=1), 1.0)
    assert p5.residual() < 1e-12
    assert p5.scores.min() >= 0.0 and p5.scores.max() <= 1.0

    p3 = LabelPropagation(3, path(3), labels=[0, -1, -1], n_classes=2)
    f3 = p3.harmonic()
    print(f"  path 3       {np.round(f3[:, 0], 6).tolist()}")
    assert np.allclose(f3[:, 0], 1.0)

    st = LabelPropagation(4, star(3), labels=[-1, 0, 0, 1],
                          n_classes=2).fit()
    print(f"  star centre  {np.round(st.scores[0], 6).tolist()}")
    assert np.allclose(st.scores[0], [2.0 / 3.0, 1.0 / 3.0])

    c6 = LabelPropagation(6, cycle(6), labels=[0, -1, -1, 1, -1, -1],
                          n_classes=2).fit()
    print(f"  cycle 6      {np.round(c6.scores[:, 1], 6).tolist()}")
    assert np.allclose(c6.scores[:, 1], [0.0, 1.0 / 3.0, 2.0 / 3.0,
                                         1.0, 2.0 / 3.0, 1.0 / 3.0])

    k5 = LabelPropagation(5, complete(5), labels=[0, 0, 1, 1, -1],
                          n_classes=2).fit()
    print(f"  K5 node 4    {np.round(k5.scores[4], 6).tolist()}")
    assert np.allclose(k5.scores[4], [0.5, 0.5])

    wp = LabelPropagation(3, path(3), weights=[1.0, 3.0],
                          labels=[0, -1, 1], n_classes=2).fit()
    print(f"  weighted P3  {np.round(wp.scores[1], 6).tolist()}")
    assert np.allclose(wp.scores[1], [0.25, 0.75])

    print(f"  P5 residual  {p5.residual():.2e}")
    e = p5.energy()
    perturbed = p5.scores.copy()
    perturbed[1, 1] += 0.3
    print(f"  P5 energy    {e:.6f} < {p5.energy(perturbed):.6f}")
    assert e < p5.energy(perturbed)

    print("\n== clamping ==")
    cl = LabelPropagation(5, path(5), labels=[0, -1, -1, -1, 1],
                          n_classes=2, variant="clamping", tol=1e-13).fit()
    print(f"  path 5       {cl.steps} steps, error "
          f"{np.abs(cl.scores - p5.scores).max():.2e}")
    assert np.abs(cl.scores - p5.scores).max() < 1e-10

    s = cl.random_walk()
    y = np.zeros((5, 2))
    y[[0, 4], [0, 1]] = 1.0
    f = y.copy()
    errs = []
    for _ in range(40):
        f = s @ f
        f[[0, 4]] = y[[0, 4]]
        errs.append(np.linalg.norm(f - p5.scores))
    u = np.flatnonzero(cl.labels < 0)
    rho = float(np.abs(np.linalg.eigvals(s[np.ix_(u, u)])).max())
    ratio = errs[21] / errs[20]
    print(f"  error ratio  {ratio:.6f} vs rho(S_UU) {rho:.6f}")
    assert abs(ratio - rho) < 1e-3

    edges = community_graph()
    truth = np.repeat(np.arange(3), 4)
    labels6 = np.array([0, 0, -1, -1, 1, 1, -1, -1, 2, 2, -1, -1])
    labels3 = np.array([0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1])
    for name, lab in (("6 labels", labels6), ("3 labels", labels3)):
        m = LabelPropagation(12, edges, labels=lab, n_classes=3,
                             variant="clamping").fit()
        print(f"  {name:9s}    {m.steps:3d} steps, accuracy "
              f"{m.accuracy(truth):.3f}")
        assert m.accuracy(truth) == 1.0

    print("\n== label spreading ==")
    ref = LabelPropagation(12, edges, labels=labels3, n_classes=3).fit()
    assert np.allclose(ref.scores.sum(axis=1), 1.0)
    assert ref.scores.min() >= 0.0 and ref.scores.max() <= 1.0
    accs = []
    for a in (0.1, 0.5, 0.9, 0.99, 0.9999):
        m = LabelPropagation(12, edges, labels=labels3, n_classes=3,
                             variant="label_spreading", alpha=a).fit()
        accs.append(m.accuracy(truth))
        print(f"  alpha {a:<7} accuracy {m.accuracy(truth):.3f}  "
              f"row sums {np.round(m.scores.sum(axis=1)[:3], 3).tolist()}")
    assert accs[0] == 1.0
    assert accs[-1] < 0.9

    m = LabelPropagation(12, edges, labels=labels3, n_classes=3,
                         variant="label_spreading", alpha=0.3).fit()
    y = np.zeros((12, 3))
    y[np.flatnonzero(labels3 >= 0), labels3[labels3 >= 0]] = 1.0
    lhs = (np.eye(12) - 0.3 * m.normalized_adjacency()) @ m.scores
    assert np.allclose(lhs, 0.7 * y)
    mu = 0.7 / 0.3
    ridge = np.linalg.solve(mu * np.eye(12) + m.laplacian(True), mu * y)
    print(f"  ridge identity error {np.abs(m.scores - ridge).max():.2e}")
    assert np.allclose(m.scores, ridge)
    grad = m.laplacian(True) @ m.scores + mu * (m.scores - y)
    assert np.abs(grad).max() < 1e-10

    d = m.degrees()
    limit = np.sqrt(d)[:, None] * (np.sqrt(d) @ y) / d.sum()
    far = LabelPropagation(12, edges, labels=labels3, n_classes=3,
                           variant="label_spreading", alpha=0.999).fit()
    near = LabelPropagation(12, edges, labels=labels3, n_classes=3,
                            variant="label_spreading", alpha=0.9999).fit()
    err_far = np.abs(far.scores - limit).max()
    err_near = np.abs(near.scores - limit).max()
    print(f"  limit error {err_far:.2e} at 0.999, {err_near:.2e} at 0.9999")
    assert err_near < 3e-4
    assert 9.0 < err_far / err_near < 11.0

    split = LabelPropagation(4, [(0, 1), (2, 3)], labels=[0, 1, -1, -1],
                             n_classes=2)
    assert _refused(split.harmonic)
    soft = LabelPropagation(4, [(0, 1), (2, 3)], labels=[0, 1, -1, -1],
                            n_classes=2, variant="label_spreading").fit()
    print(f"  unlabelled component: harmonic refuses, spreading "
          f"{np.round(soft.scores[2:], 6).tolist()}")
    assert np.abs(soft.scores[2:]).max() < 1e-12

    print("\n== iterative (SOR) ==")
    print(f"  {'omega':>6} {'steps':>6} {'residual':>10} {'error':>10}")
    best = None
    for om in (0.8, 1.0, 1.2, 1.5, 1.8):
        m = LabelPropagation(12, edges, labels=labels3, n_classes=3,
                             variant="iterative", omega=om).fit()
        err = np.abs(m.scores - ref.scores).max()
        print(f"  {om:6.1f} {m.steps:6d} {m.residual():10.2e} "
              f"{err:10.2e}")
        assert err < 1e-8 and m.residual() < 1e-9
        if best is None or m.steps < best[1]:
            best = (om, m.steps)
    print(f"  best omega {best[0]} with {best[1]} sweeps")
    assert best[0] == 1.2

    g = LabelPropagation(9, grid(3, 3), labels=[0] + [-1] * 7 + [1],
                         n_classes=2, variant="iterative", omega=1.5,
                         tol=1e-12).fit()
    h = LabelPropagation(9, grid(3, 3), labels=[0] + [-1] * 7 + [1],
                         n_classes=2).fit()
    print(f"  grid 3x3     {g.steps} sweeps, error "
          f"{np.abs(g.scores - h.scores).max():.2e}")
    assert np.abs(g.scores - h.scores).max() < 1e-10

    print("\n== semi-supervised accuracy ==")
    print(f"  {'variant':16s} {'steps':>6} {'labelled':>9} {'all':>6}")
    for variant in VARIANTS:
        m = LabelPropagation(12, edges, labels=labels3, n_classes=3,
                             variant=variant).fit()
        acc_lab = m.accuracy(truth, labels3 >= 0)
        acc_all = m.accuracy(truth)
        print(f"  {variant:16s} {m.steps:6d} {acc_lab:9.3f} {acc_all:6.3f}")
        assert acc_lab == 1.0 and acc_all == 1.0

    perm = np.array([5, 0, 7, 2, 9, 4, 11, 6, 1, 10, 3, 8])
    inv = np.argsort(perm)
    perm_edges = [(int(inv[u]), int(inv[v])) for u, v in edges]
    pm = LabelPropagation(12, perm_edges, labels=labels3[perm],
                          n_classes=3).fit()
    print(f"  permutation error {np.abs(pm.scores - ref.scores[perm]).max():.2e}")
    assert np.allclose(pm.scores, ref.scores[perm])

    print("\n== refusals ==")
    cases = [
        lambda: LabelPropagation(0, edges, labels=labels3, n_classes=3),
        lambda: LabelPropagation(2.5, edges, labels=labels3, n_classes=3),
        lambda: LabelPropagation(True, edges, labels=labels3, n_classes=3),
        lambda: LabelPropagation(12, edges + [(0, 0)], labels=labels3,
                                 n_classes=3),
        lambda: LabelPropagation(12, edges + [(0, 1)], labels=labels3,
                                 n_classes=3),
        lambda: LabelPropagation(12, [(0, 12)], labels=labels3, n_classes=3),
        lambda: LabelPropagation(12, [(0, 1.0)], labels=labels3, n_classes=3),
        lambda: LabelPropagation(12, edges, weights=[1.0], labels=labels3,
                                 n_classes=3),
        lambda: LabelPropagation(12, edges, weights=np.zeros(len(edges)),
                                 labels=labels3, n_classes=3),
        lambda: LabelPropagation(12, edges, weights=-np.ones(len(edges)),
                                 labels=labels3, n_classes=3),
        lambda: LabelPropagation(12, edges, weights=np.full(len(edges),
                                                           np.nan),
                                 labels=labels3, n_classes=3),
        lambda: LabelPropagation(12, edges, labels=labels3[:-1],
                                 n_classes=3),
        lambda: LabelPropagation(12, edges, labels=labels3.astype(float),
                                 n_classes=3),
        lambda: LabelPropagation(12, edges, labels=labels3 + 3, n_classes=3),
        lambda: LabelPropagation(12, edges, labels=np.full(12, -2),
                                 n_classes=3),
        lambda: LabelPropagation(12, edges, labels=labels3),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=1),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=2.5),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 variant="nope"),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 alpha=0.0),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 alpha=1.0),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 alpha=-0.1),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 alpha=np.nan),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 omega=0.0),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 omega=2.0),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 omega=np.nan),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 max_iter=0),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 tol=0.0),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 tol=np.nan),
        lambda: LabelPropagation(12, edges, labels=None,
                                 n_classes=3).fit(),
        lambda: LabelPropagation(12, edges, labels=np.full(12, -1),
                                 n_classes=3).fit(),
        lambda: LabelPropagation(12, edges, labels=np.where(labels3 == 2, -1,
                                                            labels3),
                                 n_classes=3).fit(),
        lambda: LabelPropagation(12, edges, labels=labels3,
                                 n_classes=3).predict(),
        lambda: LabelPropagation(12, edges, labels=labels3,
                                 n_classes=3).accuracy(truth),
        lambda: split.harmonic(),
        lambda: split.clamping(),
        lambda: split.iterative(),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 variant="clamping", max_iter=1).fit(),
        lambda: LabelPropagation(12, edges, labels=labels3, n_classes=3,
                                 variant="iterative", max_iter=1).fit(),
        lambda: ref.accuracy(truth[:5]),
        lambda: ref.accuracy(truth, np.zeros(12, dtype=bool)),
        lambda: ref.energy(np.zeros((5, 3))),
        lambda: ref.residual(np.zeros((5, 3))),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\nlabel_propagation demo passed")


if __name__ == "__main__":
    demo()
