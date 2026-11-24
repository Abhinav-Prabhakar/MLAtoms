"""PageRank — the random surfer, five ways to steer it.

Chapter:   15-graphs
Companion: pagerank.md
Tier 1 · 5 variants: power_iteration, damping, personalized, weighted,
topic_sensitive
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("power_iteration", "damping", "personalized", "weighted",
            "topic_sensitive")


class PageRank:
    """PageRank on a directed graph, with an explicit teleport distribution.

    The score vector `r` solves r = alpha * P^T r + (1 - alpha) * v, where P is
    the row-stochastic transition matrix and v is the teleport distribution.
    Dangling nodes (no outgoing edge) send their mass to v instead of losing it.
    """

    def __init__(self, n: int, edges=(), weights=None, *,
                 variant: str = "power_iteration", alpha: float = 0.85,
                 teleport=None, topics=None, max_iter: int = 1000,
                 tol: float = 1e-12) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be an integer >= 1")
        if not np.isfinite(alpha) or not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must lie in [0, 1)")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be an integer >= 1")
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("tol must be positive and finite")
        self.n = int(n)
        self.variant = variant
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.edges, self.weights = self._check_edges(edges, weights)

        if variant == "personalized":
            if teleport is None:
                raise ValueError("personalized needs a teleport vector")
            self.teleport = self._distribution(teleport, "teleport")
        elif variant == "topic_sensitive":
            if topics is None:
                raise ValueError("topic_sensitive needs a topics matrix")
            t = np.asarray(topics, dtype=float)
            if t.ndim != 2 or t.shape[1] != self.n:
                raise ValueError(f"topics must have shape (k, {self.n})")
            if t.shape[0] < 2:
                raise ValueError("topic_sensitive needs at least two topics")
            self.topics = np.stack([self._distribution(row, "topic row")
                                    for row in t])
        else:
            if teleport is not None or topics is not None:
                raise ValueError(f"{variant} does not take a teleport")
        if variant == "weighted" and weights is None:
            raise ValueError("weighted needs edge weights")
        self.vector = None
        self.iterations = 0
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
            if len({(int(a), int(b)) for a, b in e}) != len(e):
                raise ValueError("duplicate edges; merge them first")
        if weights is None:
            if self.variant == "weighted":
                raise ValueError("weighted needs edge weights")
            return e, np.ones(len(e))
        if self.variant != "weighted":
            raise ValueError("only the weighted variant takes edge weights")
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(e),):
            raise ValueError("weights must hold one value per edge")
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be positive and finite")
        return e, w

    def _distribution(self, values, name: str) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        if v.shape != (self.n,):
            raise ValueError(f"{name} must have length {self.n}")
        if not np.all(np.isfinite(v)) or np.any(v < 0.0):
            raise ValueError(f"{name} must be non-negative and finite")
        total = v.sum()
        if total <= 0.0:
            raise ValueError(f"{name} must have positive mass")
        return v / total

    # -- matrices ------------------------------------------------------------- #
    def adjacency(self) -> np.ndarray:
        """(n, n) adjacency, binary or weighted depending on the variant."""
        a = np.zeros((self.n, self.n))
        i, j = self.edges[:, 0], self.edges[:, 1]
        a[i, j] = self.weights
        return a

    def transition(self, teleport=None, fix_dangling: bool = True
                   ) -> np.ndarray:
        """Row-stochastic P, P[i, j] = chance of moving i -> j.

        With `fix_dangling`, rows of nodes with no outgoing edge are replaced
        by the teleport distribution, so the matrix stays stochastic.
        """
        a = self.adjacency()
        out = a.sum(axis=1)
        p = np.zeros_like(a)
        live = out > 0.0
        p[live] = a[live] / out[live, None]
        if fix_dangling:
            p[~live] = self._vector(teleport)
        return p

    def google(self, teleport=None, fix_dangling: bool = True) -> np.ndarray:
        """G = alpha * P^T + (1 - alpha) * v 1^T, the explicit iterate."""
        v = self._vector(teleport)
        p = self.transition(v, fix_dangling)
        return self.alpha * p.T + (1.0 - self.alpha) * v[:, None]

    def solve(self, teleport=None) -> np.ndarray:
        """Direct solve of (I - alpha P^T) r = (1 - alpha) v."""
        v = self._vector(teleport)
        p = self.transition(v)
        return np.linalg.solve(np.eye(self.n) - self.alpha * p.T,
                               (1.0 - self.alpha) * v)

    # -- iteration ------------------------------------------------------------ #
    def _vector(self, teleport=None) -> np.ndarray:
        if teleport is None:
            return np.full(self.n, 1.0 / self.n)
        return self._distribution(teleport, "teleport")

    def _base_vector(self) -> np.ndarray:
        if self.variant == "personalized":
            return self.teleport
        return np.full(self.n, 1.0 / self.n)

    def _matfree(self, v: np.ndarray) -> tuple:
        pt = self.transition(v).T
        r = v.copy()
        history = []
        for step in range(1, self.max_iter + 1):
            new = self.alpha * (pt @ r) + (1.0 - self.alpha) * v
            history.append(float(np.abs(new - r).sum()))
            r = new
            if history[-1] < self.tol:
                return r, step, history
        raise RuntimeError(f"no convergence in {self.max_iter} iterations")

    def _explicit(self, v: np.ndarray) -> tuple:
        g = self.google(v)
        r = v.copy()
        history = []
        for step in range(1, self.max_iter + 1):
            new = g @ r
            history.append(float(np.abs(new - r).sum()))
            r = new
            if history[-1] < self.tol:
                return r, step, history
        raise RuntimeError(f"no convergence in {self.max_iter} iterations")

    def sweep(self, steps: int, teleport=None) -> np.ndarray:
        """Run exactly `steps` power iterations from the teleport vector.

        Useful for watching convergence: unlike `fit`, this never raises on a
        fixed iteration budget, and it does not touch the fitted state.
        """
        if (not isinstance(steps, (int, np.integer)) or isinstance(steps, bool)
                or steps < 0):
            raise ValueError("steps must be an integer >= 0")
        v = self._vector(teleport)
        pt = self.transition(v).T
        r = v.copy()
        for _ in range(int(steps)):
            r = self.alpha * (pt @ r) + (1.0 - self.alpha) * v
        return r

    def fit(self) -> np.ndarray:
        """Return (n,) scores, or (k, n) for topic_sensitive."""
        vectors = (self.topics if self.variant == "topic_sensitive"
                   else [self._base_vector()])
        rows, counts, last = [], [], []
        for v in vectors:
            run = self._explicit if self.variant == "damping" else self._matfree
            r, steps, history = run(v)
            rows.append(r)
            counts.append(steps)
            last = history
        self.vector = rows[0] if len(rows) == 1 else np.stack(rows)
        self.iterations = max(counts)
        self.history = last
        return self.vector

    def combine(self, weights) -> np.ndarray:
        """Mix topic scores; PageRank is linear in the teleport vector."""
        if self.variant != "topic_sensitive" or self.vector is None:
            raise RuntimeError("combine needs a fitted topic_sensitive model")
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(self.vector),):
            raise ValueError(f"weights must have length {len(self.vector)}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or w.sum() <= 0.0:
            raise ValueError("weights must be non-negative with positive sum")
        return (w / w.sum()) @ self.vector

    def rank(self) -> np.ndarray:
        if self.vector is None or self.variant == "topic_sensitive":
            raise RuntimeError("rank needs a single fitted vector")
        return np.argsort(-self.vector, kind="stable")


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def directed_cycle(n: int) -> list:
    """Edges of 0 -> 1 -> ... -> n-1 -> 0; uniform is stationary."""
    return [(i, (i + 1) % n) for i in range(n)]


def directed_path(n: int) -> list:
    """Edges of 0 -> 1 -> ... -> n-1; node n-1 is dangling."""
    return [(i, i + 1) for i in range(n - 1)]


def hub(leaves: int = 5) -> list:
    """A hub pointing at every leaf, every leaf pointing back at the hub."""
    return ([(0, i) for i in range(1, leaves + 1)]
            + [(i, 0) for i in range(1, leaves + 1)])


def weighted_fork() -> tuple:
    """0 sends 1/4 of its mass to 1 and 3/4 to 2; both return to 0."""
    edges = [(0, 1), (0, 2), (1, 0), (2, 0)]
    return edges, [1.0, 3.0, 1.0, 1.0]


def topic_graph() -> tuple:
    """Two aperiodic clusters joined by a one-way bridge in each direction."""
    edges = [(0, 1), (1, 0), (1, 2), (2, 1),
             (3, 4), (4, 3), (4, 5), (5, 4), (2, 3), (5, 0)]
    topics = np.array([[1, 1, 1, 0, 0, 0],
                       [0, 0, 0, 1, 1, 1]], dtype=float)
    return edges, topics


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _refused(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return True
    return False


def _rows(a: np.ndarray) -> list:
    return [" ".join("." if abs(x) < 1e-12 else f"{x:.3f}" for x in row)
            for row in a]


def demo() -> None:
    alpha = 0.85

    print("== uniform cycle ==")
    cyc = directed_cycle(5)
    runs = {
        "power_iteration": PageRank(5, cyc),
        "damping": PageRank(5, cyc, variant="damping"),
        "personalized": PageRank(5, cyc, variant="personalized",
                                  teleport=np.ones(5)),
        "weighted": PageRank(5, cyc, weights=np.ones(5),
                             variant="weighted"),
        "topic_sensitive": PageRank(5, cyc, variant="topic_sensitive",
                                    topics=np.ones((2, 5))),
    }
    print(f"  {'variant':16s} {'max |r - 1/5|':>15s} {'steps':>6s}")
    for name, m in runs.items():
        r = m.fit()
        err = float(np.abs(r - 0.2).max())
        print(f"  {name:16s} {err:15.1e} {m.iterations:6d}")
        assert err < 1e-12

    print("\n== a hub and its leaves ==")
    hb = PageRank(6, hub(), alpha=alpha)
    r = hb.fit()
    closed_hub = (1.0 + 5.0 * alpha) / (6.0 * (1.0 + alpha))
    closed_leaf = (1.0 - closed_hub) / 5.0
    print(f"  {'node':>4s} {'score':>10s} {'closed form':>12s} "
          f"{'error':>9s}")
    for node in range(6):
        want = closed_hub if node == 0 else closed_leaf
        print(f"  {node:4d} {r[node]:10.6f} {want:12.6f} "
              f"{abs(r[node] - want):9.1e}")
        assert abs(r[node] - want) < 1e-12
    assert abs(r.sum() - 1.0) < 1e-12
    assert hb.rank().tolist() == [0, 1, 2, 3, 4, 5]
    print(f"  rank: {hb.rank().tolist()}, steps {hb.iterations}")

    print("\n== damping ==")
    print(f"  {'alpha':>5s} {'hub score':>10s} {'closed form':>12s} "
          f"{'steps':>6s} {'L1 from 1/6':>12s}")
    previous = -1.0
    for a in (0.0, 0.25, 0.5, 0.75, 0.85, 0.95, 0.99):
        m = PageRank(6, hub(), variant="damping", alpha=a, max_iter=6000)
        ra = m.fit()
        want = (1.0 + 5.0 * a) / (6.0 * (1.0 + a))
        dev = float(np.abs(ra - 1.0 / 6.0).sum())
        print(f"  {a:5.2f} {ra[0]:10.6f} {want:12.6f} {m.iterations:6d} "
              f"{dev:12.4f}")
        assert abs(ra[0] - want) < 1e-12
        assert ra[0] > previous
        previous = ra[0]
        assert np.allclose(m.google().sum(axis=0), 1.0)
        direct = PageRank(6, hub(), alpha=a, max_iter=6000).fit()
        assert np.allclose(ra, direct, atol=1e-12)
    assert abs(PageRank(6, hub(), alpha=0.0).fit()[0] - 1.0 / 6.0) < 1e-12

    print("\n== convergence is geometric ==")
    exact = hb.solve()
    base = float(np.abs(hb.sweep(0) - exact).sum())
    print(f"  {'steps':>5s} {'L1 error':>12s} {'error / alpha^k':>17s}")
    for k in (0, 1, 2, 5, 10, 20, 40):
        err = float(np.abs(hb.sweep(k) - exact).sum())
        print(f"  {k:5d} {err:12.3e} {err / alpha**k:17.6f}")
        assert abs(err / alpha**k - base) < 1e-9
    ratio = float(np.abs(hb.sweep(20) - exact).sum()
                  / np.abs(hb.sweep(10) - exact).sum())
    print(f"  ten-step contraction: {ratio:.10f}  "
          f"alpha^10 = {alpha**10:.10f}")
    assert abs(ratio - alpha**10) < 1e-10

    print("\n== personalised teleport ==")
    path = directed_path(5)
    pm = PageRank(5, path, variant="personalized",
                  teleport=[1, 0, 0, 0, 0], alpha=alpha)
    rp = pm.fit()
    closed = np.array([alpha**k * (1.0 - alpha) / (1.0 - alpha**5)
                       for k in range(5)])
    print(f"  {'node':>4s} {'score':>10s} {'closed form':>12s} "
          f"{'error':>9s}")
    for k in range(5):
        print(f"  {k:4d} {rp[k]:10.6f} {closed[k]:12.6f} "
              f"{abs(rp[k] - closed[k]):9.1e}")
        assert abs(rp[k] - closed[k]) < 1e-12
    assert abs(rp.sum() - 1.0) < 1e-12
    assert rp[0] > 1.0 - alpha
    assert np.all(np.diff(rp) < 0.0)
    uniform_tp = PageRank(5, path, variant="personalized",
                          teleport=np.ones(5)).fit()
    assert np.allclose(uniform_tp, PageRank(5, path).fit(), atol=1e-12)
    print(f"  mass at the teleport node {rp[0]:.6f} > 1 - alpha = "
          f"{1.0 - alpha:.6f}")
    print("  uniform teleport reproduces ordinary PageRank")

    print("\n== weighted edges ==")
    fork_edges, fork_weights = weighted_fork()
    wm = PageRank(3, fork_edges, weights=fork_weights,
                  variant="weighted", alpha=alpha)
    rw = wm.fit()
    r0 = (1.0 + 2.0 * alpha) / (3.0 * (1.0 + alpha))
    r1 = alpha * r0 / 4.0 + (1.0 - alpha) / 3.0
    r2 = 3.0 * alpha * r0 / 4.0 + (1.0 - alpha) / 3.0
    print(f"  {'node':>4s} {'score':>10s} {'closed form':>12s} "
          f"{'error':>9s}")
    for node, want in enumerate((r0, r1, r2)):
        print(f"  {node:4d} {rw[node]:10.6f} {want:12.6f} "
              f"{abs(rw[node] - want):9.1e}")
        assert abs(rw[node] - want) < 1e-12
    print("  transition rows:")
    for row in _rows(wm.transition()):
        print("   ", row)
    assert np.allclose(wm.transition()[0], [0.0, 0.25, 0.75])
    equal = PageRank(3, fork_edges, weights=np.ones(4),
                     variant="weighted").fit()
    assert np.allclose(equal, PageRank(3, fork_edges).fit(), atol=1e-12)
    scaled = PageRank(3, fork_edges, weights=2.0 * np.array(fork_weights),
                      variant="weighted").fit()
    assert np.allclose(scaled, rw, atol=1e-12)
    print("  equal weights = unweighted; scaling all weights changes nothing")

    print("\n== topic sensitive ==")
    topic_edges, topics = topic_graph()
    tm = PageRank(6, topic_edges, variant="topic_sensitive", topics=topics,
                  max_iter=3000)
    scores = tm.fit()
    print(f"  {'node':>4s} {'topic 0':>10s} {'topic 1':>10s}")
    for node in range(6):
        print(f"  {node:4d} {scores[0, node]:10.6f} "
              f"{scores[1, node]:10.6f}")
    assert abs(scores[0].sum() - 1.0) < 1e-12
    assert abs(scores[1].sum() - 1.0) < 1e-12
    mass0 = float(scores[0, :3].sum())
    mass1 = float(scores[1, 3:].sum())
    print(f"  cluster A mass under topic 0: {mass0:.6f}")
    print(f"  cluster B mass under topic 1: {mass1:.6f}")
    assert mass0 > 0.5 and mass1 > 0.5
    assert abs(mass0 - mass1) < 1e-12
    print(f"  top 3 for topic 0: {np.argsort(-scores[0])[:3].tolist()}")
    print(f"  top 3 for topic 1: {np.argsort(-scores[1])[:3].tolist()}")
    theta = 0.3
    mixed = theta * tm.topics[0] + (1.0 - theta) * tm.topics[1]
    assert np.allclose(tm.combine([theta, 1.0 - theta]), tm.solve(mixed),
                       atol=1e-12)
    plain = PageRank(6, topic_edges).fit()
    assert np.allclose(tm.combine([1.0, 1.0]), plain, atol=1e-12)
    print("  mixing teleports is linear; a 50/50 mix is ordinary PageRank")
    print(f"  {'theta':>5s} {'cluster A mass':>15s}")
    previous = -1.0
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = tm.combine([t, 1.0 - t])
        mass = float(m[:3].sum())
        print(f"  {t:5.2f} {mass:15.6f}")
        assert mass > previous
        previous = mass

    print("\n== dangling nodes ==")
    dm = PageRank(3, [(0, 1), (1, 2)], alpha=alpha)
    p_fix = dm.transition()
    p_leak = dm.transition(fix_dangling=False)
    print("  P with dangling mass sent to the teleport vector:")
    for row in _rows(p_fix):
        print("   ", row)
    print("  P with the dangling row left at zero:")
    for row in _rows(p_leak):
        print("   ", row)
    assert np.allclose(p_fix.sum(axis=1), 1.0)
    assert np.allclose(p_leak.sum(axis=1), [1.0, 1.0, 0.0])
    rd = dm.fit()
    assert abs(rd.sum() - 1.0) < 1e-12
    v = np.full(3, 1.0 / 3.0)
    leaked = alpha * (p_leak.T @ v) + (1.0 - alpha) * v
    kept = alpha * (p_fix.T @ v) + (1.0 - alpha) * v
    print(f"  one step from uniform: total mass {leaked.sum():.6f} "
          f"(leaky) vs {kept.sum():.6f} (fixed)")
    assert abs(leaked.sum() - (1.0 - alpha * v[2])) < 1e-12
    assert abs(kept.sum() - 1.0) < 1e-12
    assert np.allclose(kept, leaked + alpha * v[2] * v)

    print("\n== refusals ==")
    cases = [
        lambda: PageRank(0),
        lambda: PageRank(2.5),
        lambda: PageRank(True),
        lambda: PageRank(3, [(0, 3)]),
        lambda: PageRank(3, [(-1, 0)]),
        lambda: PageRank(3, [(0, 1), (0, 1)]),
        lambda: PageRank(3, [(0, 1, 2)]),
        lambda: PageRank(3, [(0.0, 1.0)]),
        lambda: PageRank(3, [(0, 1)], weights=[1.0]),
        lambda: PageRank(3, [(0, 1)], variant="weighted"),
        lambda: PageRank(3, [(0, 1)], weights=[0.0], variant="weighted"),
        lambda: PageRank(3, [(0, 1)], weights=[-1.0], variant="weighted"),
        lambda: PageRank(3, [(0, 1)], weights=[np.nan],
                         variant="weighted"),
        lambda: PageRank(3, [(0, 1)], weights=[1.0, 2.0],
                         variant="weighted"),
        lambda: PageRank(3, variant="nope"),
        lambda: PageRank(3, alpha=1.0),
        lambda: PageRank(3, alpha=-0.1),
        lambda: PageRank(3, alpha=np.nan),
        lambda: PageRank(3, max_iter=0),
        lambda: PageRank(3, max_iter=2.5),
        lambda: PageRank(3, tol=0.0),
        lambda: PageRank(3, tol=np.nan),
        lambda: PageRank(3, variant="personalized"),
        lambda: PageRank(3, variant="personalized", teleport=[1.0, 0.0]),
        lambda: PageRank(3, variant="personalized",
                         teleport=[1.0, -1.0, 0.0]),
        lambda: PageRank(3, variant="personalized",
                         teleport=[0.0, 0.0, 0.0]),
        lambda: PageRank(3, variant="power_iteration",
                         teleport=[1.0, 0.0, 0.0]),
        lambda: PageRank(3, variant="topic_sensitive"),
        lambda: PageRank(3, variant="topic_sensitive",
                         topics=[[1, 0, 0]]),
        lambda: PageRank(3, variant="topic_sensitive",
                         topics=[[1, 0], [0, 1]]),
        lambda: PageRank(3, variant="topic_sensitive",
                         topics=[[0, 0, 0], [1, 0, 0]]),
        lambda: PageRank(3, variant="topic_sensitive",
                         topics=[[1, -1, 0], [0, 1, 0]]),
        lambda: PageRank(2, [(0, 1)], max_iter=1, tol=1e-15).fit(),
        lambda: PageRank(3).rank(),
        lambda: PageRank(3).sweep(-1),
        lambda: PageRank(3, variant="power_iteration").combine([1.0]),
        lambda: tm.combine([1.0]),
        lambda: tm.combine([-1.0, 2.0]),
        lambda: tm.combine([0.0, 0.0]),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\npagerank demo passed")


if __name__ == "__main__":
    demo()
