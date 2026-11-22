"""Graph basics — one matrix, many questions.

Chapter:   15-graphs
Companion: graph_basics.md
Tier 1 · 6 variants: adjacency, degrees, laplacian, normalized_laplacian,
components, spectral_gap
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("adjacency", "degrees", "laplacian", "normalized_laplacian",
            "components", "spectral_gap")

TOL = 1e-10


# --------------------------------------------------------------------------- #
# Building a graph
# --------------------------------------------------------------------------- #
class Graph:
    """An undirected, weighted, simple graph on `n` nodes.

    `edges` is a list of (i, j) integer pairs with 0 <= i, j < n and i != j;
    `weights` is one positive number per edge (all ones by default). Duplicate
    edges and self-loops are rejected rather than summed, because both would
    silently change the degree convention the Laplacian relies on.
    """

    def __init__(self, n: int, edges=(), weights=None) -> None:
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be an integer >= 1")
        self.n = int(n)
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
                raise ValueError("self-loops are not supported")
            if len({(min(a, b), max(a, b)) for a, b in e}) != len(e):
                raise ValueError("duplicate edges; merge them first")
        w = np.ones(len(e)) if weights is None else np.asarray(weights, float)
        if w.shape != (len(e),):
            raise ValueError("weights must hold one value per edge")
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be positive and finite")
        self.edges = e
        self.weights = w

    # -- representations ------------------------------------------------------ #
    def adjacency(self) -> np.ndarray:
        """(n, n) symmetric matrix, 0 on the diagonal, weights off it."""
        a = np.zeros((self.n, self.n))
        i, j = self.edges[:, 0], self.edges[:, 1]
        a[i, j] = self.weights
        a[j, i] = self.weights
        return a

    def degrees(self) -> np.ndarray:
        """(n,) weighted degree of every node, isolated nodes included."""
        d = np.zeros(self.n)
        np.add.at(d, self.edges[:, 0], self.weights)
        np.add.at(d, self.edges[:, 1], self.weights)
        return d

    def laplacian(self) -> np.ndarray:
        """D - A: row sums zero, positive semidefinite."""
        return np.diag(self.degrees()) - self.adjacency()

    def normalized_laplacian(self) -> np.ndarray:
        """I - D^{-1/2} A D^{-1/2}, with a 0 row for an isolated node.

        The usual definition puts 1 on the diagonal of an isolated node; this
        one puts 0, so that every zero eigenvalue still means one component.
        """
        d = self.degrees()
        inv = np.zeros(self.n)
        inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
        sym = -(inv[:, None] * self.adjacency() * inv[None, :])
        np.fill_diagonal(sym, (d > 0).astype(float))
        return sym

    # -- invariants ----------------------------------------------------------- #
    def components(self) -> tuple:
        """(labels, k): component id per node in 0..k-1, and k itself."""
        a = self.adjacency()
        labels = -np.ones(self.n, dtype=int)
        k = 0
        for start in range(self.n):
            if labels[start] >= 0:
                continue
            labels[start] = k
            stack = [start]
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(a[u] > 0):
                    if labels[v] < 0:
                        labels[v] = k
                        stack.append(int(v))
            k += 1
        return labels, k

    def is_connected(self) -> bool:
        return self.components()[1] == 1

    def spectrum(self, normalized: bool = False) -> np.ndarray:
        """Sorted eigenvalues of the (normalised) Laplacian."""
        matrix = (self.normalized_laplacian() if normalized
                  else self.laplacian())
        return np.linalg.eigvalsh(matrix)

    def spectral_gap(self, normalized: bool = False) -> float:
        """Second-smallest eigenvalue: 0 when disconnected."""
        if self.n < 2:
            raise ValueError("a spectral gap needs at least two nodes")
        return max(float(self.spectrum(normalized)[1]), 0.0)

    def fiedler(self) -> np.ndarray:
        """Eigenvector of the second-smallest Laplacian eigenvalue."""
        if self.n < 2:
            raise ValueError("a Fiedler vector needs at least two nodes")
        if not self.is_connected():
            raise ValueError("the Fiedler vector is ambiguous when disconnected")
        _, vectors = np.linalg.eigh(self.laplacian())
        v = vectors[:, 1]
        return v if v[0] >= 0 else -v

    # -- the variant table ---------------------------------------------------- #
    def build(self, variant: str = "adjacency"):
        """Return the object named by `variant`; see VARIANTS."""
        if variant == "adjacency":
            return self.adjacency()
        if variant == "degrees":
            return self.degrees()
        if variant == "laplacian":
            return self.laplacian()
        if variant == "normalized_laplacian":
            return self.normalized_laplacian()
        if variant == "components":
            return self.components()
        if variant == "spectral_gap":
            return self.spectral_gap()
        raise ValueError(f"unknown variant {variant!r}")

    def __repr__(self) -> str:
        return f"Graph(n={self.n}, edges={len(self.edges)})"


# --------------------------------------------------------------------------- #
# Fixtures: graphs whose spectra are known in closed form
# --------------------------------------------------------------------------- #
def path(n: int) -> Graph:
    return Graph(n, [(i, i + 1) for i in range(n - 1)])


def cycle(n: int) -> Graph:
    return Graph(n, [(i, (i + 1) % n) for i in range(n)])


def complete(n: int) -> Graph:
    return Graph(n, [(i, j) for i in range(n) for j in range(i + 1, n)])


def star(leaves: int) -> Graph:
    return Graph(leaves + 1, [(0, i) for i in range(1, leaves + 1)])


def two_triangles_plus_isolated() -> Graph:
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    return Graph(7, edges)


def barbell() -> Graph:
    """Two triangles joined by a single bridge."""
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3)]
    return Graph(6, edges)


def grid(rows: int, cols: int) -> Graph:
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    return Graph(rows * cols, edges)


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
    return [" ".join("." if abs(x) < 1e-12 else f"{x:g}" for x in row)
            for row in a]


def _cut_edges(g: Graph, labels: np.ndarray) -> int:
    return int(np.sum(labels[g.edges[:, 0]] != labels[g.edges[:, 1]]))


def demo() -> None:
    p5, c6, k5, st = path(5), cycle(6), complete(5), star(4)
    split = two_triangles_plus_isolated()
    barb, g9 = barbell(), grid(3, 3)
    fixtures = [("path 5", p5), ("cycle 6", c6), ("complete 5", k5),
                ("star 4", st), ("barbell", barb),
                ("2 triangles + isolated", split), ("grid 3x3", g9)]

    print("== fixtures ==")
    print(f"  {'graph':24s} {'n':>3s} {'m':>3s} {'deg':>7s} {'comp':>5s} "
          f"{'gap':>7s} {'lam_max':>8s}")
    for name, g in fixtures:
        d = g.degrees()
        labels, k = g.components()
        span = f"{int(d.min())}/{int(d.max())}"
        print(f"  {name:24s} {g.n:3d} {len(g.edges):3d} {span:>7s}  {k:5d} "
              f"{g.spectral_gap():7.4f} {g.spectrum()[-1]:8.4f}")
        for variant in VARIANTS:
            g.build(variant)
    labels, k = split.components()
    assert np.array_equal(labels, [0, 0, 0, 1, 1, 1, 2]) and k == 3
    assert g9.spectral_gap() > 0.0

    print("\n== adjacency and degrees ==")
    a = p5.adjacency()
    print("  path 5")
    for row in _rows(a):
        print("   ", row)
    assert np.array_equal(a, a.T) and np.all(np.diag(a) == 0.0)
    assert np.array_equal(a.sum(axis=1), p5.degrees())
    assert np.all(p5.degrees() == np.array([1, 2, 2, 2, 1.0]))
    assert np.all(st.degrees() == np.array([4, 1, 1, 1, 1.0]))
    assert all(np.all(g.degrees() == g.adjacency().sum(axis=1))
               for _, g in fixtures)
    for _, g in fixtures:
        assert abs(g.degrees().sum() - 2.0 * g.weights.sum()) < TOL
    print("  sum of degrees = 2m:", ", ".join(
        f"{g.degrees().sum():.0f}" for _, g in fixtures))

    wpath = Graph(4, [(0, 1), (1, 2), (2, 3)], weights=[1.0, 2.0, 3.0])
    assert np.allclose(wpath.degrees(), [1.0, 3.0, 5.0, 3.0])
    assert np.allclose(wpath.adjacency()[2], [0.0, 2.0, 0.0, 3.0])

    print("\n== laplacian ==")
    rng = np.random.default_rng(0)
    for name, g in fixtures:
        lap = g.laplacian()
        assert np.allclose(lap, np.diag(g.degrees()) - g.adjacency())
        assert np.abs(lap.sum(axis=1)).max() < TOL
        x = rng.normal(size=g.n)
        energy = float(x @ lap @ x)
        direct = float(sum(w * (x[i] - x[j]) ** 2 for (i, j), w
                           in zip(g.edges, g.weights, strict=True)))
        assert abs(energy - direct) < 1e-9, (name, energy, direct)
        ev = g.spectrum()
        assert ev[0] > -1e-9
        assert ev[-1] <= 2.0 * g.degrees().max() + 1e-9
    print(f"  x^T L x = sum_ij w_ij (x_i - x_j)^2 on all {len(fixtures)} "
          f"fixtures")
    print("  eigenvalues >= 0; lambda_max <= 2 d_max")

    print("\n== exact spectra ==")
    print(f"  {'graph':24s} {'max |L - closed form|':>22s}")
    closed = {
        "cycle 6": np.sort([2 - 2 * np.cos(2 * np.pi * k / 6) for k in range(6)]),
        "path 5": np.sort([2 - 2 * np.cos(np.pi * k / 5) for k in range(5)]),
        "complete 5": np.array([0.0, 5, 5, 5, 5]),
        "star 4": np.array([0.0, 1, 1, 1, 5]),
    }
    for name, want in closed.items():
        g = dict(fixtures)[name]
        err = float(np.abs(g.spectrum() - want).max())
        print(f"  {name:24s} {err:22.1e}")
        assert err < 1e-10
    assert abs(k5.spectral_gap() - 5.0) < TOL
    assert abs(st.spectral_gap() - 1.0) < TOL
    assert abs(c6.spectral_gap() - 1.0) < TOL
    assert abs(p5.spectral_gap() - (2 - 2 * np.cos(np.pi / 5))) < 1e-12

    print("\n== components are the nullity ==")
    for name, g in fixtures:
        labels, k = g.components()
        zeros = int(np.sum(g.spectrum() < 1e-8))
        zeros_sym = int(np.sum(g.spectrum(normalized=True) < 1e-8))
        print(f"  {name:24s} components {k}  nullity {zeros}  "
              f"normalised {zeros_sym}")
        assert zeros == k == zeros_sym
        assert (g.spectral_gap() == 0.0) == (k > 1)

    print("\n== normalised laplacian ==")
    assert np.allclose(c6.normalized_laplacian(), c6.laplacian() / 2.0)
    assert np.allclose(k5.normalized_laplacian(), k5.laplacian() / 4.0)
    for _, g in fixtures:
        sym = g.normalized_laplacian()
        ev = g.spectrum(normalized=True)
        nonzero = np.sum(g.degrees() > 0)
        assert abs(np.trace(sym) - nonzero) < 1e-9
        assert ev[0] > -1e-9 and ev[-1] < 2.0 + 1e-9
    d = p5.degrees()
    sim = np.diag(1.0 / np.sqrt(d)) @ p5.laplacian() @ np.diag(1.0 / np.sqrt(d))
    assert np.allclose(sim, p5.normalized_laplacian())
    assert np.allclose(np.sort(np.linalg.eigvals(np.diag(1 / d) @ p5.laplacian())),
                       p5.spectrum(normalized=True))
    print("  trace = nodes with a neighbour; spectrum in [0, 2]; "
          "similar to D^-1 L")
    print(f"  cycle 6 gap: L {c6.spectral_gap():.3f}, "
          f"normalised {c6.spectral_gap(True):.3f}")

    print("\n== fiedler vector ==")
    for name, g in (("path 5", p5), ("barbell", barb)):
        v = g.fiedler()
        v = np.where(np.abs(v) < 1e-9, 0.0, v)
        side = (v >= 0).astype(int)
        print(f"  {name:8s} v = {' '.join(f'{x:6.3f}' for x in v)}")
        print(f"  {'':8s} sides {side.tolist()}, cut {_cut_edges(g, side)}")
        assert _cut_edges(g, side) == 1
    assert np.array_equal((p5.fiedler() >= 0).astype(int), [1, 1, 1, 0, 0])
    sides = np.flatnonzero(np.where(np.abs(barb.fiedler()) < 1e-9, 0.0,
                                    barb.fiedler()) >= 0)
    assert set(sides.tolist()) in ({0, 1, 2}, {3, 4, 5})

    print("\n== spanning trees (matrix-tree theorem) ==")
    want = {"path 5": 1, "cycle 6": 6, "complete 5": 125, "star 4": 1,
            "grid 3x3": 192}
    for name, trees in want.items():
        g = dict(fixtures)[name]
        minor = g.laplacian()[1:, 1:]
        count = int(round(float(np.linalg.det(minor))))
        print(f"  {name:24s} {count:6d}  (det of a cofactor)")
        assert count == trees
    assert abs(float(np.linalg.det(split.laplacian()[1:, 1:]))) < 1e-9

    print("\n== refusals ==")
    cases = [
        lambda: Graph(0),
        lambda: Graph(2.5),
        lambda: Graph(True),
        lambda: Graph(3, [(0, 3)]),
        lambda: Graph(3, [(-1, 0)]),
        lambda: Graph(3, [(1, 1)]),
        lambda: Graph(3, [(0, 1), (1, 0)]),
        lambda: Graph(3, [(0, 1, 2)]),
        lambda: Graph(3, [(0.0, 1.0)]),
        lambda: Graph(3, [(0, 1)], weights=[0.0]),
        lambda: Graph(3, [(0, 1)], weights=[-1.0]),
        lambda: Graph(3, [(0, 1)], weights=[np.nan]),
        lambda: Graph(3, [(0, 1)], weights=[1.0, 2.0]),
        lambda: Graph(3).build("nope"),
        lambda: Graph(1).spectral_gap(),
        lambda: Graph(1).fiedler(),
        lambda: Graph(4, [(0, 1)]).fiedler(),
        lambda: Graph(4, [(0, 1), (1, 2)]).fiedler(),
        lambda: cycle(2),
    ]
    refused = sum(_refused(case) for case in cases)
    print(f"  {refused} of {len(cases)} malformed calls refused")
    assert refused == len(cases)

    print("\ngraph_basics demo passed")


if __name__ == "__main__":
    demo()
