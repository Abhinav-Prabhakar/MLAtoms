# Score-based discovery

`score_based_discovery.py` · Causality · Tier 3 · 4 variants

## Intuition

The BIC of the true graph is 7648.1 against −2551.2 for the empty graph.
Hill climbing and the GES-style search both reach score 7640.1 with
precision 0.71 and recall 1.00 — two extra edges, $(0,3)$ and $(1,2)$ —
while order search finds the exact skeleton (precision and recall 1.00)
at the true graph's own score. Greedy edge moves and greedy orderings
land in different local optima from the same score; that contrast is the
point of putting both in one file.

## Variants

| Variant | Search space | Moves | When to pick it |
|:--|:--|:--|:--|
| `bic_score` | none — scoring only | — | comparing candidate graphs under one score |
| `hill_climbing` | DAG space | best single add/delete/reverse evaluated each step | a single greedy DAG search from the empty graph |
| `ges` | DAG space, forward then backward phases (simplified) | additions only, then deletions only | a phase-structured search is wanted |
| `order_search` | node orderings | swaps of positions in the ordering | ordering local optima are the concern |

`ges` here is explicitly a scope-limited simplification: real GES searches
over Markov equivalence classes with insert/delete operators on completed
PDAGs; this implementation alternates forward-addition and backward-deletion
hill climbs directly in DAG space.

## Derivation

For Gaussian linear models the score decomposes over nodes. The local BIC
of node $j$ given parent set $\mathrm{pa}_j$ (higher is better) is

$$
s_j(\mathrm{pa}_j) = -\tfrac{1}{2}n\log\frac{\mathrm{RSS}_j(\mathrm{pa}_j)}{n} -\tfrac{1}{2}\bigl(\lvert\mathrm{pa}_j\rvert+1\bigr)\log n,
\qquad (1)$$

where $\mathrm{RSS}_j$ is the residual sum of squares from regressing
$X_j$ on its parents with an intercept. The total score of a DAG $G$ sums
the local terms,

$$
S(G) = \sum_{j=1}^{d} s_j(\mathrm{pa}_j),
\qquad (2)$$

and decomposability is what makes search feasible: adding edge $i\to j$
changes only $s_j$, so move gains are computed from one local re-evaluation
(and cached here). Every candidate move must keep the graph acyclic, which
is checked by a Kahn topological test before the move is scored. Order
search fixes a permutation $\pi$ and lets each node's parents be chosen
only among its predecessors in $\pi$, greedily maximising the local score;
swapping two positions in $\pi$ proposes a neighbouring ordering.

## Code walkthrough

The local score is equation (1) with a per-node cache, since the search
revisits most parent sets many times:

```python
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        rss = float(resid @ resid)
        rss = max(rss, 1e-300)
        score = -0.5 * n * np.log(rss / n)
        score -= 0.5 * (len(parents_tuple) + 1) * np.log(n)
        self._cache[key] = float(score)
        return float(score)
```

Hill climbing evaluates every legal neighbour and takes the best gain;
reversals are single moves that delete and add simultaneously:

```python
        for _ in range(200):
            best_gain, best_adj = 1e-9, None
            for candidate, _changed in self._neighbour_moves(adj):
                # Without reversals, keep only single-edge moves.
                if not allow_reverse and int(np.sum(candidate != adj)) != 1:
                    continue
                gain = self.score_graph(candidate) - current
```

The GES-style forward phase is additions only, with the parent cap and
acyclicity checked before scoring:

```python
                    if len(self._parents_of(adj, j)) >= self.max_parents:
                        continue
                    cand = adj.copy()
                    cand[i, j] = 1
                    if not _is_acyclic(cand):
                        continue
                    gain = self.score_graph(cand) - current
```

Order search proposes swaps and keeps them only on strict improvement:

```python
            for a, b in itertools.combinations(range(d), 2):
                candidate = list(order)
                candidate[a], candidate[b] = candidate[b], candidate[a]
                candidate_t = tuple(candidate)
                score, adj = self._order_score(candidate_t)
                if score > best_score + 1e-9:
                    order, best_score, best_adj = candidate_t, score, adj
                    improved = True
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| One local score (cached) | $O(np^2)$ OLS at $p$ parents; $O(1)$ on cache hit | $O(np)$ |
| One hill-climb sweep | $O(d^2)$ candidate moves, each a total-score recompute via cache | $O(d^2)$ cache |
| `ges` phases | up to three forward/backward alternations | $O(d^2)$ |
| One order-score evaluation | $d$ greedy parent selections at $O(dp)$ local scores | $O(d^2)$ |
| `order_search` | 50 swap sweeps at $O(d^2)$ order evaluations | $O(d^2)$ |

The searches are exponential-avoiding heuristics: worst-case cost is
polynomial in $d$ for the sweeps performed, but nothing guarantees the
global optimum.

## Failure modes

1. **Local optima are real, and visible here.** Hill climbing and `ges`
   stall at 7640.1 with two spurious edges, 8 points of BIC below the
   true graph's 7648.1. A score gap that small is within search noise;
   reporting the greedy graph as the data's verdict overstates certainty.
2. **Gaussian BIC assumes linear-Gaussian data.** Nonlinear or
   non-Gaussian mechanisms are scored by their best linear approximation;
   edges can appear or vanish accordingly. Compare with `lingam.py` when
   non-Gaussianity is plausible.
3. **Equivalence classes are not distinguished.** Markov-equivalent DAGs
   share a BIC score; the search returns whichever orientation it reached
   first. `pc_algorithm.py`'s `cpdag` is the honest output form.
4. **`max_parents` caps the truth.** With the default cap of 3, any node
   with four true parents is unrecoverable; raising the cap widens the
   search and the false-edge risk.
5. **GES is simplified, as flagged.** No equivalence-class operators, so
   the `ges` label promises a phase structure, not Chickering's algorithm.
   Its identical result to hill climbing here (same edges, same score)
   underlines how much of the behaviour is the shared acyclicity-respecting
   greedy move set.

## Applications

- **Graph comparison.** `bic_score` ranks hypothesised DAGs on one
  commensurable scale before any search runs.
- **Large-$d$ screening.** Score searches scale further than exhaustive
  constraint-based ones when $d$ is in the tens.
- **Ordering discovery.** `order_search` is the right tool when a causal
  order is the primary object and parents follow from it.
- **Ensemble structure learning.** Running several searches and keeping
  edges that agree (all three here agree on the five true edges) is a
  practical stability heuristic.

## References

- Chickering, D. M. (2002). Optimal structure identification with greedy
  search. *Journal of Machine Learning Research* 3 — GES and equivalence
  class search, of which `ges` above is a simplification.
- Schwartz, G. (1978). Estimating the dimension of a model. *Annals of
  Statistics* 6(2) — the BIC penalty in (1).
- Hauser, A. & Bühlmann, P. (2012). Characterization and greedy learning
  of interventional Markov equivalence classes of directed acyclic graphs.
  *Journal of Machine Learning Research* 13 — ordering-based search theory.
