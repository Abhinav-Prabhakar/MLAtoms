"""Score-based discovery — BIC hill-climbing, GES-style and order search.

Chapter:   21-causality
Companion: score_based_discovery.md
Tier 3 · 4 variants: ges, hill_climbing, order_search, bic_score
"""

from __future__ import annotations

import itertools

import numpy as np

VARIANTS = ("ges", "hill_climbing", "order_search", "bic_score")


def _check_x(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("x must be a 2-D array (n_samples, n_variables)")
    if arr.shape[0] < 30 or arr.shape[1] < 2:
        raise ValueError("need n >= 30 rows and at least 2 columns")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    if np.any(arr.std(axis=0) == 0.0):
        raise ValueError("every column must have positive variance")
    return arr


def _is_acyclic(adj: np.ndarray) -> bool:
    """Kahn topological check for a directed adjacency matrix."""
    indegree = adj.sum(axis=0).astype(int).copy()
    remaining = list(range(len(adj)))
    progress = True
    while remaining and progress:
        progress = False
        for node in list(remaining):
            if indegree[node] == 0:
                remaining.remove(node)
                indegree -= adj[node].astype(int)
                progress = True
    return len(remaining) == 0


class ScoreBasedDiscovery:
    """Greedy DAG search maximising a decomposable Gaussian BIC score.

    Parameters
    ----------
    variant : one of VARIANTS
        `bic_score` exposes the local/total BIC score only (fit stores
        the data; the graph stays empty). `hill_climbing` takes the best
        single add/delete/reverse move at each step. `ges` runs a
        forward-addition then backward-deletion phase search in DAG
        space (a scope-limiting simplification of GES, which searches
        equivalence classes). `order_search` hill-climbs node orderings,
        selecting each node's parents greedily among its predecessors.
    max_parents : int, default 3
        Maximum parents per node during search.
    seed : int, default 0
        Accepted for consistency; search is deterministic.

    Notes
    -----
    `fit(x)` takes (n, d) and stores `adjacency_` (d, d, 1 for i -> j)
    and `score_` (higher is better). `score_graph(adjacency)` recomputes
    the total BIC for any candidate graph; `local_score(node, parents)`
    is the decomposable per-node term.
    """

    def __init__(
        self, variant: str = "hill_climbing", *, max_parents: int = 3, seed: int = 0
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(max_parents, (int, np.integer)) or max_parents < 0:
            raise ValueError("max_parents must be a non-negative integer")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.max_parents = int(max_parents)
        self.seed = int(seed)
        self._x: np.ndarray | None = None
        self._cache: dict[tuple[int, tuple[int, ...]], float] = {}
        self.adjacency_: np.ndarray | None = None
        self.score_: float | None = None
        self.order_: tuple[int, ...] | None = None

    # -- BIC score --------------------------------------------------------- #
    def local_score(self, node: int, parents) -> float:
        """Gaussian BIC (higher better) for one node given its parents."""
        if self._x is None:
            raise RuntimeError("call fit before local_score")
        parents_tuple = tuple(sorted(int(p) for p in parents))
        key = (int(node), parents_tuple)
        if key in self._cache:
            return self._cache[key]
        x = self._x
        n = len(x)
        target = x[:, node]
        if parents_tuple:
            design = np.column_stack(
                [np.ones(n)] + [x[:, p] for p in parents_tuple])
        else:
            design = np.ones((n, 1))
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        rss = float(resid @ resid)
        rss = max(rss, 1e-300)
        score = -0.5 * n * np.log(rss / n)
        score -= 0.5 * (len(parents_tuple) + 1) * np.log(n)
        self._cache[key] = float(score)
        return float(score)

    def score_graph(self, adjacency) -> float:
        """Total BIC score of a candidate adjacency matrix (d, d)."""
        if self._x is None:
            raise RuntimeError("call fit before score_graph")
        adj = np.asarray(adjacency, dtype=int)
        if adj.shape != (self._x.shape[1], self._x.shape[1]):
            raise ValueError("adjacency must be square with one row per variable")
        if not np.all(np.isin(adj, (0, 1))) or np.any(np.diag(adj)):
            raise ValueError("adjacency must be 0/1 with a zero diagonal")
        if not _is_acyclic(adj):
            raise ValueError("adjacency must be acyclic")
        total = 0.0
        for node in range(adj.shape[0]):
            parents = tuple(np.flatnonzero(adj[:, node]).tolist())
            total += self.local_score(node, parents)
        return float(total)

    def _parents_of(self, adj, node: int) -> tuple[int, ...]:
        return tuple(np.flatnonzero(adj[:, node]).tolist())

    def _delta(self, adj, node: int, new_parents) -> float:
        return (self.local_score(node, tuple(sorted(new_parents)))
                - self.local_score(node, self._parents_of(adj, node)))

    # -- moves ------------------------------------------------------------- #
    def _neighbour_moves(self, adj):
        d = len(adj)
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                if adj[i, j]:
                    removed = adj.copy()
                    removed[i, j] = 0
                    yield removed, [(i, j)]
                    if not adj[j, i]:
                        reversed_graph = adj.copy()
                        reversed_graph[i, j] = 0
                        reversed_graph[j, i] = 1
                        if _is_acyclic(reversed_graph):
                            yield reversed_graph, [(i, j), (j, i)]
                elif not adj[j, i]:
                    if len(self._parents_of(adj, j)) >= self.max_parents:
                        continue
                    added = adj.copy()
                    added[i, j] = 1
                    if _is_acyclic(added):
                        yield added, [(i, j)]

    def _hill_climb(self, adj: np.ndarray, allow_reverse: bool) -> np.ndarray:
        current = self.score_graph(adj)
        for _ in range(200):
            best_gain, best_adj = 1e-9, None
            for candidate, _changed in self._neighbour_moves(adj):
                # Without reversals, keep only single-edge moves.
                if not allow_reverse and int(np.sum(candidate != adj)) != 1:
                    continue
                gain = self.score_graph(candidate) - current
                if gain > best_gain:
                    best_gain, best_adj = gain, candidate
            if best_adj is None:
                break
            adj, current = best_adj, current + best_gain
        return adj

    def _greedy_parents(self, order, node: int) -> tuple[int, ...]:
        predecessors = [p for p in order[:order.index(node)]]
        chosen: list[int] = []
        current = self.local_score(node, ())
        for _ in range(min(self.max_parents, len(predecessors))):
            best_p, best_score = None, current + 1e-9
            for p in predecessors:
                if p in chosen:
                    continue
                cand = self.local_score(node, tuple(sorted(chosen + [p])))
                if cand > best_score:
                    best_p, best_score = p, cand
            if best_p is None:
                break
            chosen.append(best_p)
            current = best_score
        return tuple(sorted(chosen))

    def _order_score(self, order):
        adj = np.zeros((self._x.shape[1], self._x.shape[1]), dtype=int)
        total = 0.0
        for node in order:
            parents = self._greedy_parents(order, node)
            total += self.local_score(node, parents)
            for p in parents:
                adj[p, node] = 1
        return total, adj

    def _search_order(self) -> tuple[tuple[int, ...], np.ndarray]:
        d = self._x.shape[1]
        order = tuple(range(d))
        best_score, best_adj = self._order_score(order)
        for _ in range(50):
            improved = False
            for a, b in itertools.combinations(range(d), 2):
                candidate = list(order)
                candidate[a], candidate[b] = candidate[b], candidate[a]
                candidate_t = tuple(candidate)
                score, adj = self._order_score(candidate_t)
                if score > best_score + 1e-9:
                    order, best_score, best_adj = candidate_t, score, adj
                    improved = True
            if not improved:
                break
        return order, best_adj

    # -- fit --------------------------------------------------------------- #
    def fit(self, x) -> ScoreBasedDiscovery:
        """Search (or store, for bic_score). x: (n, d) -> self."""
        arr = _check_x(x)
        self._x = arr
        self._cache = {}
        d = arr.shape[1]
        adj = np.zeros((d, d), dtype=int)
        self.order_ = None
        if self.variant == "hill_climbing":
            adj = self._hill_climb(adj, allow_reverse=True)
        elif self.variant == "ges":
            for _ in range(3):
                before = adj.copy()
                adj = self._forward_phase(adj)
                adj = self._backward_phase(adj)
                if np.array_equal(before, adj):
                    break
        elif self.variant == "order_search":
            self.order_, adj = self._search_order()
        self.adjacency_ = adj
        self.score_ = self.score_graph(adj)
        return self

    def _forward_phase(self, adj: np.ndarray) -> np.ndarray:
        current = self.score_graph(adj)
        for _ in range(200):
            best_gain, best_adj = 1e-9, None
            d = len(adj)
            for i in range(d):
                for j in range(d):
                    if i == j or adj[i, j] or adj[j, i]:
                        continue
                    if len(self._parents_of(adj, j)) >= self.max_parents:
                        continue
                    cand = adj.copy()
                    cand[i, j] = 1
                    if not _is_acyclic(cand):
                        continue
                    gain = self.score_graph(cand) - current
                    if gain > best_gain:
                        best_gain, best_adj = gain, cand
            if best_adj is None:
                break
            adj, current = best_adj, current + best_gain
        return adj

    def _backward_phase(self, adj: np.ndarray) -> np.ndarray:
        current = self.score_graph(adj)
        for _ in range(200):
            best_gain, best_adj = 1e-9, None
            d = len(adj)
            for i in range(d):
                for j in range(d):
                    if not adj[i, j]:
                        continue
                    cand = adj.copy()
                    cand[i, j] = 0
                    gain = self.score_graph(cand) - current
                    if gain > best_gain:
                        best_gain, best_adj = gain, cand
            if best_adj is None:
                break
            adj, current = best_adj, current + best_gain
        return adj

    def skeleton_edges(self) -> set[tuple[int, int]]:
        """Undirected edges (i, j), i < j, present in either direction."""
        if self.adjacency_ is None:
            raise RuntimeError("call fit before skeleton_edges")
        d = len(self.adjacency_)
        edges = set()
        for i in range(d):
            for j in range(i + 1, d):
                if self.adjacency_[i, j] or self.adjacency_[j, i]:
                    edges.add((i, j))
        return edges

    @property
    def score(self) -> float:
        if self.score_ is None:
            raise RuntimeError("call fit before reading the score")
        return self.score_


def main() -> None:
    rng = np.random.default_rng(41)
    n, d = 3000, 5
    noise = rng.normal(scale=0.6, size=(n, d))
    x = np.empty((n, d))
    x[:, 0] = noise[:, 0]
    x[:, 1] = 1.2 * x[:, 0] + noise[:, 1]
    x[:, 2] = 1.2 * x[:, 0] + noise[:, 2]
    x[:, 3] = 1.1 * x[:, 1] + 1.1 * x[:, 2] + noise[:, 3]
    x[:, 4] = 1.2 * x[:, 3] + noise[:, 4]
    true_edges = {(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)}
    true_adj = np.zeros((d, d), dtype=int)
    for i, j in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]:
        true_adj[i, j] = 1
    print("== score-based discovery: true DAG 0->1, 0->2, 1->3, 2->3, 3->4 ==")

    scorer = ScoreBasedDiscovery(variant="bic_score").fit(x)
    true_score = scorer.score_graph(true_adj)
    empty_score = scorer.score_graph(np.zeros((d, d), dtype=int))
    print(f"  BIC true graph {true_score:.1f} vs empty {empty_score:.1f}")
    assert true_score > empty_score + 100
    assert scorer.adjacency_.sum() == 0

    results = {}
    for variant in ("hill_climbing", "ges", "order_search"):
        model = ScoreBasedDiscovery(variant=variant, max_parents=3).fit(x)
        est = model.skeleton_edges()
        tp = len(est & true_edges)
        precision = tp / max(len(est), 1)
        recall = tp / len(true_edges)
        results[variant] = model
        acyclic = _is_acyclic(model.adjacency_)
        print(f"  {variant:13s} edges {sorted(est)} precision {precision:.2f} "
              f"recall {recall:.2f} acyclic {acyclic} score {model.score_:.1f}")
        assert precision >= 0.6 and recall >= 0.8, variant
        assert acyclic
        assert model.score_ >= true_score - 60.0, variant

    refused = 0
    bad_calls = [
        lambda: ScoreBasedDiscovery(variant="pc"),
        lambda: ScoreBasedDiscovery(max_parents=-1),
        lambda: ScoreBasedDiscovery(seed=-1),
        lambda: ScoreBasedDiscovery().fit(x[:10]),
        lambda: ScoreBasedDiscovery().fit(x[:, :1]),
        lambda: ScoreBasedDiscovery().local_score(0, ()),
        lambda: ScoreBasedDiscovery().fit(x).score_graph(np.ones((3, 3), int)),
        lambda: ScoreBasedDiscovery().score,
    ]
    cyclic = true_adj.copy()
    cyclic[4, 0] = 1
    bad_calls.append(lambda: scorer.score_graph(cyclic))
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("score_based_discovery demo passed")


if __name__ == "__main__":
    main()
