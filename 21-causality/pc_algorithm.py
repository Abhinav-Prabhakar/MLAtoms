"""PC algorithm — constraint-based discovery with Fisher-z CI tests.

Chapter:   21-causality
Companion: pc_algorithm.md
Tier 2 · 5 variants: pc, fci, rfci, cpdag, conditional_independence
"""

from __future__ import annotations

import itertools
import math

import numpy as np

VARIANTS = ("pc", "fci", "rfci", "cpdag", "conditional_independence")


def _check_x(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("x must be a 2-D array (n_samples, n_variables)")
    if arr.shape[0] < 30 or arr.shape[1] < 2:
        raise ValueError("need n >= 30 rows and at least 2 columns")
    if arr.shape[0] <= arr.shape[1] + 5:
        raise ValueError("need n > d + 5 for partial-correlation tests")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    if np.any(arr.std(axis=0) == 0.0):
        raise ValueError("every column must have positive variance")
    return arr


def _norm_sf(value: float) -> float:
    return 0.5 * math.erfc(value / math.sqrt(2.0))


def _meek_closure(directed: np.ndarray, undirected: np.ndarray):
    """Meek rules 1-3 closure of a partially directed graph."""
    d = directed.copy()
    u = undirected.copy()
    n = len(d)

    def adjacent(a: int, b: int) -> bool:
        return bool(d[a, b] or d[b, a] or u[a, b])

    def orient(a: int, b: int) -> bool:
        if d[b, a]:
            return False
        if u[a, b]:
            u[a, b] = u[b, a] = False
            d[a, b] = True
            return True
        return False

    for _ in range(100):
        changed = False
        for a, b, c in itertools.permutations(range(n), 3):
            # R1: a -> b - c, a not adjacent c  ==>  b -> c.
            if d[a, b] and u[b, c] and not adjacent(a, c):
                changed = orient(b, c) or changed
            # R2: a -> b -> c, a - c  ==>  a -> c.
            if d[a, b] and d[b, c] and u[a, c]:
                changed = orient(a, c) or changed
        for a in range(n):
            for b in range(n):
                if not u[a, b]:
                    continue
                # R3: a - b with a-c, a-d, c -> b, d -> b, c,d unadjacent.
                into_b = [k for k in range(n)
                          if k != a and d[k, b] and u[a, k]]
                done = False
                for c, dd in itertools.combinations(into_b, 2):
                    if not adjacent(c, dd):
                        changed = orient(a, b) or changed
                        done = True
                        break
                if done:
                    break
        if not changed:
            break
    return d, u


class PCAlgorithm:
    """PC-style skeleton discovery from conditional independence tests.

    Parameters
    ----------
    variant : one of VARIANTS
        `pc` is the skeleton phase plus v-structure orientation.
        `cpdag` additionally closes the oriented graph under Meek rules
        1-3. `fci` adds a second pruning pass over subsets of neighbours
        of neighbours (an approximation of FCI's possible-d-separation
        phase; see the companion notes). `rfci` re-checks separating sets
        around unshielded triples before orienting colliders. 
        `conditional_independence` exposes the Fisher-z test itself;
        fitting still runs the skeleton search so tests can be inspected
        against the estimated graph.
    alpha : float, default 0.01
        Significance level of each Fisher-z test.
    max_level : int, default 3
        Largest conditioning-set size in the skeleton search.

    Notes
    -----
    `fit(x)` takes (n, d). Attributes: `skeleton_` (d, d) 0/1 symmetric,
    `directed_` (d, d) with directed_[i, j] = 1 for i -> j, `undirected_`
    for the remaining edges, `sepsets_` dict mapping (i, j) to the set
    that separated them, `covariance_`. For `cpdag`, `directed_` and
    `undirected_` hold the Meek-closed graph.
    """

    def __init__(
        self, variant: str = "pc", *, alpha: float = 0.01, max_level: int = 3
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not np.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if not isinstance(max_level, (int, np.integer)) or max_level < 0:
            raise ValueError("max_level must be a non-negative integer")
        self.variant = variant
        self.alpha = float(alpha)
        self.max_level = int(max_level)
        self.skeleton_: np.ndarray | None = None
        self.directed_: np.ndarray | None = None
        self.undirected_: np.ndarray | None = None
        self.sepsets_: dict[tuple[int, int], tuple[int, ...]] = {}
        self.covariance_: np.ndarray | None = None
        self._n: int = 0
        self._d: int = 0

    # -- independence test ------------------------------------------------- #
    def conditional_independence(self, i: int, j: int, given=()):
        """Fisher-z test of i indep j given `given`.

        Returns (partial_correlation, p_value). `given` is a tuple of
        column indices. Requires a prior fit (uses its covariance).
        """
        if self.covariance_ is None:
            raise RuntimeError("call fit before conditional_independence")
        for name, idx in (("i", i), ("j", j)):
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                raise ValueError(f"{name} must be an integer index")
            if not 0 <= int(idx) < self._d:
                raise ValueError(f"{name} index out of range")
        given_tuple = tuple(int(g) for g in given)
        if len(set(given_tuple)) != len(given_tuple):
            raise ValueError("conditioning indices must be distinct")
        if int(i) in given_tuple or int(j) in given_tuple:
            raise ValueError("conditioning set cannot contain i or j")
        if int(i) == int(j):
            raise ValueError("i and j must differ")
        cols = [int(i), int(j), *given_tuple]
        sub = self.covariance_[np.ix_(cols, cols)]
        try:
            precision = np.linalg.inv(sub)
        except np.linalg.LinAlgError as error:
            raise ValueError("conditioning set is collinear") from error
        denom = np.sqrt(max(precision[0, 0] * precision[1, 1], 1e-300))
        rho = float(np.clip(-precision[0, 1] / denom, -0.999999, 0.999999))
        dof = self._n - len(given_tuple) - 3
        if dof <= 0:
            raise ValueError("sample too small for this conditioning set")
        z_stat = 0.5 * math.log((1.0 + rho) / (1.0 - rho)) * math.sqrt(dof)
        p_value = 2.0 * _norm_sf(abs(z_stat))
        return rho, float(np.clip(p_value, 0.0, 1.0))

    def _independent(self, i: int, j: int, given) -> bool:
        _, p_value = self.conditional_independence(i, j, given)
        return p_value > self.alpha

    # -- skeleton search --------------------------------------------------- #
    def _skeleton(self, adj: np.ndarray, extra_pass: bool = False) -> np.ndarray:
        for level in range(self.max_level + 1):
            snapshot = adj.copy()  # PC-stable: freeze neighbours per level.
            for i in range(self._d):
                for j in range(i + 1, self._d):
                    if not snapshot[i, j]:
                        continue
                    removed = False
                    for base in (i, j):
                        others = [k for k in range(self._d)
                                  if snapshot[base, k] and k != j
                                  and k != i]
                        if len(others) < level:
                            continue
                        for cond in itertools.combinations(others, level):
                            if self._independent(i, j, cond):
                                adj[i, j] = adj[j, i] = False
                                self.sepsets_[(i, j)] = tuple(cond)
                                removed = True
                                break
                        if removed:
                            break
                    _ = extra_pass
        return adj

    def _fci_extra_pass(self, adj: np.ndarray) -> np.ndarray:
        for i in range(self._d):
            for j in range(i + 1, self._d):
                if not adj[i, j]:
                    continue
                pool = set()
                for base in (i, j):
                    for k in np.flatnonzero(adj[base]):
                        if k not in (i, j):
                            pool.add(int(k))
                            pool.update(
                                int(m) for m in np.flatnonzero(adj[k])
                                if m not in (i, j)
                            )
                pool_list = sorted(pool)
                for size in range(0, min(self.max_level, len(pool_list)) + 1):
                    hit = False
                    for cond in itertools.combinations(pool_list, size):
                        if self._independent(i, j, cond):
                            adj[i, j] = adj[j, i] = False
                            self.sepsets_[(i, j)] = tuple(cond)
                            hit = True
                            break
                    if hit:
                        break
        return adj

    def _orient_colliders(self, adj: np.ndarray) -> np.ndarray:
        directed = np.zeros_like(adj)
        for k in range(self._d):
            neighbours = [m for m in range(self._d) if adj[k, m]]
            for i, j in itertools.combinations(neighbours, 2):
                if adj[i, j]:
                    continue
                sep = self.sepsets_.get((min(i, j), max(i, j)), ())
                if self.variant == "rfci":
                    # Re-check: only orient when no neighbour set separates
                    # the endpoints (a cheap RFCI-style guard).
                    blockers = [m for m in range(self._d)
                                if adj[i, m] and m != k]
                    if any(self._independent(i, j, (m,))
                           for m in blockers):
                        continue
                if k not in sep:
                    directed[i, k] = 1
                    directed[j, k] = 1
        undirected = adj.copy()
        both = (directed == 1) | (directed.T == 1)
        undirected[both] = 0
        np.fill_diagonal(undirected, 0)
        return directed, undirected

    def fit(self, x) -> PCAlgorithm:
        """Run skeleton search and orientation. x: (n, d) -> self."""
        arr = _check_x(x)
        self._n, self._d = arr.shape
        centred = arr - arr.mean(axis=0)
        self.covariance_ = centred.T @ centred / max(self._n - 1, 1)
        adj = np.ones((self._d, self._d), dtype=int)
        np.fill_diagonal(adj, 0)
        self.sepsets_ = {}
        adj = self._skeleton(adj)
        if self.variant == "fci":
            adj = self._fci_extra_pass(adj)
        self.skeleton_ = adj.copy()
        directed, undirected = self._orient_colliders(adj)
        if self.variant == "cpdag":
            directed, undirected = _meek_closure(directed, undirected)
        self.directed_ = directed
        self.undirected_ = undirected
        return self

    def skeleton_edges(self) -> set[tuple[int, int]]:
        """Undirected skeleton edges as (i, j) with i < j."""
        if self.skeleton_ is None:
            raise RuntimeError("call fit before skeleton_edges")
        return {(i, j) for i in range(self._d) for j in range(i + 1, self._d)
                if self.skeleton_[i, j]}


def main() -> None:
    rng = np.random.default_rng(21)
    n, d = 3000, 5
    # True DAG: 0->1, 0->2, 1->3, 2->3, 3->4 with strong linear edges.
    noise = rng.normal(scale=0.6, size=(n, d))
    x = np.empty((n, d))
    x[:, 0] = noise[:, 0]
    x[:, 1] = 1.2 * x[:, 0] + noise[:, 1]
    x[:, 2] = 1.2 * x[:, 0] + noise[:, 2]
    x[:, 3] = 1.1 * x[:, 1] + 1.1 * x[:, 2] + noise[:, 3]
    x[:, 4] = 1.2 * x[:, 3] + noise[:, 4]
    true_edges = {(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)}
    print("== PC discovery: true skeleton 0-1, 0-2, 1-3, 2-3, 3-4 ==")

    results = {}
    for variant in ("pc", "fci", "rfci", "cpdag"):
        model = PCAlgorithm(variant=variant, alpha=0.01, max_level=3).fit(x)
        est = model.skeleton_edges()
        tp = len(est & true_edges)
        precision = tp / max(len(est), 1)
        recall = tp / len(true_edges)
        results[variant] = model
        print(f"  {variant:5s} edges {sorted(est)} "
              f"precision {precision:.2f} recall {recall:.2f}")
        assert precision >= 0.8 and recall >= 0.8, variant
    pc = results["pc"]
    assert pc.directed_[1, 3] == 1 and pc.directed_[2, 3] == 1, "collider"
    assert pc.directed_[3, 1] == 0 and pc.directed_[3, 2] == 0
    cpdag = results["cpdag"]
    print(f"  cpdag directed 3->4: {cpdag.directed_[3, 4]}, "
          f"collider kept: {cpdag.directed_[1, 3] and cpdag.directed_[2, 3]}")
    assert cpdag.directed_[1, 3] == 1 and cpdag.directed_[2, 3] == 1
    assert cpdag.directed_[3, 4] == 1  # Meek R1 from the collider child.

    ci_model = PCAlgorithm(variant="conditional_independence").fit(x)
    rho_marg, p_marg = ci_model.conditional_independence(1, 2)
    rho_cond, p_cond = ci_model.conditional_independence(1, 2, (0,))
    rho_chain, p_chain = ci_model.conditional_independence(1, 4, (3,))
    print(f"  CI test 1-2: marginal rho {rho_marg:.3f} p {p_marg:.2e}; "
          f"given 0 rho {rho_cond:.3f} p {p_cond:.3f}")
    print(f"  CI test 1-4 given 3: rho {rho_chain:.3f} p {p_chain:.3f}")
    assert p_marg < 0.01 and p_cond > 0.01
    assert p_chain > 0.01

    refused = 0
    bad_calls = [
        lambda: PCAlgorithm(variant="ges"),
        lambda: PCAlgorithm(alpha=0.0),
        lambda: PCAlgorithm(alpha=1.0),
        lambda: PCAlgorithm(max_level=-1),
        lambda: PCAlgorithm().fit(x[:10]),
        lambda: PCAlgorithm().fit(x[:, :1]),
        lambda: PCAlgorithm().fit(np.column_stack([x, np.ones(n)])),
        lambda: PCAlgorithm().conditional_independence(0, 1),
        lambda: PCAlgorithm().fit(x).conditional_independence(0, 0),
        lambda: PCAlgorithm().fit(x).conditional_independence(0, 9),
        lambda: PCAlgorithm().fit(x).conditional_independence(0, 1, (0,)),
        lambda: PCAlgorithm().skeleton_edges(),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("pc_algorithm demo passed")


if __name__ == "__main__":
    main()
