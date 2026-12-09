"""do-calculus — backdoor/frontdoor identification on small named graphs.

Chapter:   21-causality
Companion: do_calculus.md
Tier 1 · 5 variants: backdoor, frontdoor, adjustment_set, d_separation,
counterfactual
"""

from __future__ import annotations

import itertools

import numpy as np

VARIANTS = (
    "backdoor",
    "frontdoor",
    "adjustment_set",
    "d_separation",
    "counterfactual",
)

Edges = list[tuple[str, str]]


def _validate_graph(nodes, edges) -> list[str]:
    node_list = list(nodes)
    if len(node_list) < 2 or len(set(node_list)) != len(node_list):
        raise ValueError("nodes must be at least two distinct names")
    for parent, child in edges:
        if parent not in node_list or child not in node_list:
            raise ValueError(f"edge {(parent, child)} uses an unknown node")
        if parent == child:
            raise ValueError("self-loops are not allowed in a DAG")
    return node_list


def _parents(edges: Edges, node: str) -> list[str]:
    return [parent for parent, child in edges if child == node]


def _ancestors(edges: Edges, focus: set[str]) -> set[str]:
    seen = set(focus)
    frontier = list(focus)
    while frontier:
        current = frontier.pop()
        for parent in _parents(edges, current):
            if parent not in seen:
                seen.add(parent)
                frontier.append(parent)
    return seen


def _descendants(edges: Edges, node: str) -> set[str]:
    seen: set[str] = set()
    frontier = [node]
    while frontier:
        current = frontier.pop()
        for parent, child in edges:
            if parent == current and child not in seen:
                seen.add(child)
                frontier.append(child)
    return seen


def d_separated(nodes, edges, x: str, y: str, given=()) -> bool:
    """True when x and y are d-separated given `given` in the DAG.

    Moralisation of the ancestral graph: keep ancestors of
    {x, y} ∪ given, marry parents, drop the conditioned nodes, then test
    undirected connectivity. `given` is a tuple of node names.
    """
    node_list = _validate_graph(nodes, edges)
    given_set = set(given)
    for node in (x, y, *given_set):
        if node not in node_list:
            raise ValueError(f"unknown node {node!r}")
    if x == y:
        raise ValueError("x and y must differ")
    if x in given_set or y in given_set:
        raise ValueError("conditioning nodes must differ from x and y")
    keep = _ancestors(edges, {x, y} | given_set)
    adjacency: dict[str, set[str]] = {node: set() for node in keep}
    for parent, child in edges:
        if parent in keep and child in keep:
            adjacency[parent].add(child)
            adjacency[child].add(parent)
    for node in keep:
        parents = [p for p in _parents(edges, node) if p in keep]
        for first, second in itertools.combinations(parents, 2):
            adjacency[first].add(second)
            adjacency[second].add(first)
    for node in given_set:
        adjacency.pop(node, None)
    seen = {x}
    frontier = [x]
    while frontier:
        current = frontier.pop()
        if current == y:
            return False
        for neighbour in adjacency.get(current, set()):
            if neighbour not in given_set and neighbour not in seen:
                seen.add(neighbour)
                frontier.append(neighbour)
    return y not in seen


def is_valid_adjustment_set(nodes, edges, treatment, outcome, adjustment) -> bool:
    """Backdoor-criterion check for a candidate adjustment set.

    Valid when no adjusted variable descends from treatment and the set
    blocks every backdoor path, tested as d-separation in the graph with
    outgoing treatment edges removed.
    """
    node_list = _validate_graph(nodes, edges)
    adj_set = set(adjustment)
    if treatment not in node_list or outcome not in node_list:
        raise ValueError("treatment and outcome must be nodes in the graph")
    if treatment == outcome:
        raise ValueError("treatment and outcome must differ")
    if treatment in adj_set or outcome in adj_set:
        raise ValueError("adjustment set cannot contain treatment or outcome")
    if adj_set & _descendants(edges, treatment):
        return False
    mutilated = [(p, c) for p, c in edges if p != treatment]
    return d_separated(node_list, mutilated, treatment, outcome, tuple(adj_set))


def find_adjustment_set(nodes, edges, treatment, outcome, candidates):
    """Smallest valid subset of `candidates`, or None if there is none."""
    options = list(candidates)
    if len(set(options)) != len(options):
        raise ValueError("candidates must be distinct")
    for size in range(len(options) + 1):
        for subset in itertools.combinations(options, size):
            if is_valid_adjustment_set(nodes, edges, treatment, outcome, subset):
                return subset
    return None


def _as_columns(data, names, expected_n: int | None = None) -> tuple[dict, int]:
    columns = {}
    n_found = expected_n
    for name in names:
        values = np.asarray(data[name], dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError(f"data[{name!r}] must be a finite 1-D array")
        if n_found is None:
            n_found = len(values)
        elif len(values) != n_found:
            raise ValueError("all data columns must have the same length")
        columns[name] = values
    return columns, int(n_found)


def backdoor_effect(data, treatment: str, outcome: str, adjustment=()) -> float:
    """Linear backdoor adjustment: coefficient of treatment given `adjustment`.

    `data` maps node names to (n,) arrays. The estimate is the treatment
    coefficient in outcome ~ treatment + adjustment, which equals the
    g-formula functional when the outcome model is linear.
    """
    names = [treatment, outcome, *adjustment]
    columns, n = _as_columns(data, names)
    t = columns[treatment]
    if not np.all(np.isin(t, (0.0, 1.0))):
        raise ValueError("treatment must be binary 0/1 for backdoor_effect")
    blocks = [np.ones(n), t]
    blocks.extend(columns[name] for name in adjustment)
    design = np.column_stack(blocks)
    coef, *_ = np.linalg.lstsq(design, columns[outcome], rcond=None)
    return float(coef[1])


def frontdoor_effect(treatment, mediator, outcome) -> float:
    """Frontdoor functional for discrete treatment, mediator and outcome.

    P(y | do(t)) = sum_m P(m | t) sum_t' P(y | m, t') P(t'), evaluated
    from empirical frequencies; the effect is the mean outcome difference
    between setting treatment to 1 and to 0. Arrays are (n,) discrete.
    """
    t = np.asarray(treatment)
    m = np.asarray(mediator)
    y = np.asarray(outcome)
    if t.ndim != 1 or m.ndim != 1 or y.ndim != 1:
        raise ValueError("treatment, mediator and outcome must be 1-D")
    if not (len(t) == len(m) == len(y)) or len(t) < 20:
        raise ValueError("arrays must align and hold at least 20 units")
    t_levels = np.unique(t)
    if len(t_levels) != 2 or set(t_levels.tolist()) != {0, 1}:
        vals = [float(v) for v in t_levels]
        if set(vals) != {0.0, 1.0}:
            raise ValueError("frontdoor_effect needs a binary 0/1 treatment")
    m_levels, y_levels = np.unique(m), np.unique(y)
    if len(m_levels) < 2 or len(y_levels) < 1:
        raise ValueError("mediator needs >=2 levels, outcome >=1")

    def prob(mask, total_mask) -> float:
        denom = float(total_mask.sum())
        return float(mask.sum()) / denom if denom else 0.0

    means = {}
    for t_value in (0, 1):
        total = 0.0
        p_t = float((t == t_value).mean())
        for m_value in m_levels:
            p_m_given_t = prob((m == m_value) & (t == t_value), t == t_value)
            inner = 0.0
            for y_value in y_levels:
                p_y = 0.0
                for t_other in (0, 1):
                    corner = (m == m_value) & (t == t_other)
                    p_y += prob(corner & (y == y_value), corner) * float(
                        (t == t_other).mean()
                    )
                inner += float(y_value) * p_y
            total += p_m_given_t * inner
        means[t_value] = total
        _ = p_t
    return float(means[1] - means[0])


def counterfactual(equations, observed: dict, intervention: dict) -> dict:
    """Abduction–action–prediction for a linear structural causal model.

    `equations` maps each node, in topological order, to
    (intercept, {parent: coefficient}); `observed` gives every node's
    realised value; `intervention` replaces a node's equation with a
    constant. Exogenous residuals are recovered from the observed data,
    held fixed, and propagated through the intervened model.
    """
    if not equations:
        raise ValueError("equations must not be empty")
    missing = [node for node in equations if node not in observed]
    if missing:
        raise ValueError(f"observed is missing nodes {missing}")
    unknown = [node for node in intervention if node not in equations]
    if unknown:
        raise ValueError(f"intervention names unknown nodes {unknown}")
    residuals = {}
    for node, (intercept, coef) in equations.items():
        predicted = float(intercept) + sum(
            float(weight) * float(observed[parent])
            for parent, weight in coef.items()
        )
        residuals[node] = float(observed[node]) - predicted
    result = {}
    for node, (intercept, coef) in equations.items():
        if node in intervention:
            result[node] = float(intervention[node])
            continue
        value = float(intercept) + residuals[node]
        for parent, weight in coef.items():
            if parent not in result:
                raise ValueError(
                    "equations must be in topological order: "
                    f"{parent!r} appears after {node!r}"
                )
            value += float(weight) * result[parent]
        result[node] = float(value)
    return result


class DoCalculus:
    """Named-graph identification tools, selected by `variant`.

    Scope is deliberately small: d-separation by ancestral moralisation,
    backdoor-criterion validation and search over subsets of a candidate
    list, the discrete frontdoor functional, and linear-Gaussian
    counterfactuals by abduction. This is not a complete implementation
    of Pearl's do-calculus proof system.
    """

    def __init__(self, variant: str = "backdoor") -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant

    def d_separated(self, nodes, edges, x, y, given=()) -> bool:
        return d_separated(nodes, edges, x, y, given)

    def is_valid_adjustment_set(
        self, nodes, edges, treatment, outcome, adjustment
    ) -> bool:
        return is_valid_adjustment_set(
            nodes, edges, treatment, outcome, adjustment
        )

    def find_adjustment_set(self, nodes, edges, treatment, outcome, candidates):
        return find_adjustment_set(
            nodes, edges, treatment, outcome, candidates
        )

    def backdoor_effect(self, data, treatment, outcome, adjustment=()) -> float:
        return backdoor_effect(data, treatment, outcome, adjustment)

    def frontdoor_effect(self, treatment, mediator, outcome) -> float:
        return frontdoor_effect(treatment, mediator, outcome)

    def counterfactual(self, equations, observed, intervention) -> dict:
        return counterfactual(equations, observed, intervention)


def main() -> None:
    rng = np.random.default_rng(3)
    print("== do-calculus: backdoor, frontdoor, d-separation, counterfactual ==")

    # Backdoor graph: Z -> T, Z -> Y, T -> Y. True effect of T is 2.
    nodes = ["Z", "T", "Y"]
    edges = [("Z", "T"), ("Z", "Y"), ("T", "Y")]
    n = 8000
    z = rng.normal(size=n)
    t = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.9 * z)))).astype(float)
    y = 2.0 * t + 1.5 * z + rng.normal(scale=0.7, size=n)
    data = {"Z": z, "T": t, "Y": y}
    naive = float(y[t == 1].mean() - y[t == 0].mean())
    adjusted = DoCalculus("backdoor").backdoor_effect(data, "T", "Y", ("Z",))
    print(f"  backdoor: naive {naive:.3f}, Z-adjusted {adjusted:.3f} "
          f"(true 2.000)")
    assert abs(adjusted - 2.0) < 0.12 and abs(naive - 2.0) > 0.3

    searcher = DoCalculus("adjustment_set")
    found = searcher.find_adjustment_set(nodes, edges, "T", "Y", ["Z"])
    valid_z = searcher.is_valid_adjustment_set(nodes, edges, "T", "Y", ("Z",))
    valid_none = searcher.is_valid_adjustment_set(nodes, edges, "T", "Y", ())
    print(f"  adjustment search finds {found}; (Z,) valid: {valid_z}; "
          f"() valid: {valid_none}")
    assert found == ("Z",) and valid_z and not valid_none

    # Frontdoor graph: U -> T, U -> Y, T -> M -> Y. True effect 0.225.
    fd_nodes = ["U", "T", "M", "Y"]
    fd_edges = [("U", "T"), ("U", "Y"), ("T", "M"), ("M", "Y")]
    assert searcher.find_adjustment_set(
        fd_nodes, fd_edges, "T", "Y", ["M"]
    ) is None
    nf = 40000
    u = rng.random(nf) < 0.5
    t_f = rng.random(nf) < np.where(u, 0.8, 0.2)
    m_f = rng.random(nf) < np.where(t_f, 0.75, 0.25)
    p_y = 0.15 + 0.45 * m_f + 0.30 * u
    y_f = (rng.random(nf) < p_y).astype(float)
    fd_naive = float(y_f[t_f].mean() - y_f[~t_f].mean())
    fd_effect = DoCalculus("frontdoor").frontdoor_effect(
        t_f.astype(int), m_f.astype(int), y_f
    )
    print(f"  frontdoor: naive {fd_naive:.3f}, frontdoor functional "
          f"{fd_effect:.3f} (true 0.225)")
    assert abs(fd_effect - 0.225) < 0.05

    # d-separation: chain, fork, collider.
    sep = DoCalculus("d_separation")
    chain = (["A", "B", "C"], [("A", "B"), ("B", "C")])
    collider = (["A", "B", "C"], [("A", "B"), ("C", "B")])
    print(f"  chain A _||_ C | B: {sep.d_separated(*chain, 'A', 'C', ('B',))}; "
          f"marginally: {sep.d_separated(*chain, 'A', 'C')}")
    print(f"  collider A _||_ C: {sep.d_separated(*collider, 'A', 'C')}; "
          f"given B: {sep.d_separated(*collider, 'A', 'C', ('B',))}")
    assert sep.d_separated(*chain, "A", "C", ("B",))
    assert not sep.d_separated(*chain, "A", "C")
    assert sep.d_separated(*collider, "A", "C")
    assert not sep.d_separated(*collider, "A", "C", ("B",))

    # Counterfactual: M = 0.5 + X + e_M, Y = 1 + 2M + 0.5X + e_Y.
    equations = {
        "X": (0.0, {}),
        "M": (0.5, {"X": 1.0}),
        "Y": (1.0, {"M": 2.0, "X": 0.5}),
    }
    observed = {"X": 2.0, "M": 3.0, "Y": 8.7}
    cf = DoCalculus("counterfactual").counterfactual(
        equations, observed, {"X": 0.0}
    )
    print(f"  counterfactual X:=0 gives M={cf['M']:.3f} (1.000), "
          f"Y={cf['Y']:.3f} (3.700)")
    assert abs(cf["M"] - 1.0) < 1e-9 and abs(cf["Y"] - 3.7) < 1e-9

    refused = 0
    bad_calls = [
        lambda: DoCalculus(variant="intervene"),
        lambda: d_separated(["A"], [], "A", "A"),
        lambda: d_separated(["A", "B"], [("A", "C")], "A", "B"),
        lambda: is_valid_adjustment_set(nodes, edges, "T", "Y", ("T",)),
        lambda: backdoor_effect({"T": t, "Y": y}, "T", "Y", ("Z",)),
        lambda: frontdoor_effect(t_f[:10], m_f[:10], y_f[:10]),
        lambda: counterfactual(equations, {"X": 2.0}, {"X": 0.0}),
        lambda: counterfactual(equations, observed, {"Q": 1.0}),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError, KeyError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("do_calculus demo passed")


if __name__ == "__main__":
    main()
