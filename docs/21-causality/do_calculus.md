# do-calculus

`do_calculus.py` · Causality · Tier 1 · 5 variants

## Intuition

On the confounded backdoor graph the naive contrast is 3.179, but adjusting for
$Z$ gives 2.015 against a true effect of 2.000, and the search finds the valid
set `("Z",)` automatically. Identification is the question of whether a
graphical condition — a blocked backdoor path, a frontdoor mediator — turns an
interventional query $P(Y \mid \mathrm{do}(T=t))$ into a formula over
observational distributions. This atom implements the two classical
graphical routes (backdoor and frontdoor), the search for adjustment sets,
d-separation, and one linear counterfactual calculation.

## Variants

| Variant | Tool | Graph assumption | When to pick it |
|:--|:--|:--|:--|
| `backdoor` | linear backdoor adjustment | all confounders measured and in the set | the usual case: adjust for a valid set |
| `frontdoor` | frontdoor functional from empirical frequencies | unmeasured $T$--$Y$ confounding, but a mediator intercepting all directed paths | no valid adjustment set exists, yet a mediator does |
| `adjustment_set` | backdoor-criterion check and smallest-subset search | candidate list supplied by the analyst | choosing what to adjust for, given a graph |
| `d_separation` | ancestral moralisation connectivity test | DAG given explicitly | verifying independence claims in a graph |
| `counterfactual` | abduction--action--prediction on a linear SCM | linear equations, topological order | unit-level "what would have happened" for one observed unit |

The scope is stated plainly in the class docstring and repeated here: this is
**not** a complete implementation of Pearl's do-calculus proof system. There
is no general identification algorithm (no hedge criterion, no ID algorithm),
no search over graphs, and the estimators are restricted as the table says.
What is implemented exactly is the backdoor criterion, subset search over a
candidate list, the discrete frontdoor functional, d-separation, and linear
counterfactuals.

## Derivation

Intervening on $T$ replaces its conditional distribution by a point mass; for
a DAG over $V$ the interventional distribution factorises as

$$
P(V \setminus \{T\} \mid \mathrm{do}(T=t)) =
\prod_{V_i \ne T} P(v_i \mid \mathrm{pa}_i),
\qquad (1)$$

with $T$'s own factor removed. A set $Z$ satisfying the backdoor criterion —
no member descended from $T$, and every backdoor path from $T$ to $Y$ blocked
— identifies the effect by standardisation,

$$
P(Y=y \mid \mathrm{do}(T=t)) =
\sum_z P(Y=y \mid T=t, Z=z)\,P(Z=z),
\qquad (2)$$

tested in the graph with $T$'s outgoing edges removed. The `backdoor`
estimator evaluates (2) under a linear outcome model, where it reduces to the
treatment coefficient in $Y \sim T + Z$. When no adjustment set works but a
mediator $M$ intercepts every directed $T \to Y$ path, with no unblocked
backdoor paths from $T$ to $M$ or $M$ to $Y$, the frontdoor functional
identifies the effect without measuring the confounder $U$:

$$
P(y \mid \mathrm{do}(t)) =
\sum_m P(m \mid t) \sum_{t'} P(y \mid m, t')\,P(t'),
\qquad (3)$$

evaluated here from empirical frequencies for discrete $M$ and $Y$ and binary
$T$. D-separation is tested by ancestral moralisation: restrict to ancestors
of $\{X, Y\} \cup S$, marry parents, delete $S$, and check undirected
connectivity. A counterfactual in a linear structural causal model recovers
each exogenous residual by abduction,

$$
e_v = v - \left(a_v + \sum_{u \in \mathrm{pa}_v} w_{vu}\,u\right),
\qquad (4)$$

holds the residuals fixed, replaces the intervened node's equation by a
constant, and propagates the values forward in topological order.

## Code walkthrough

The backdoor check is two conditions: no adjusted variable may descend from
treatment, and treatment and outcome must be d-separated given the set in the
graph with outgoing treatment edges removed:

```python
    if adj_set & _descendants(edges, treatment):
        return False
    mutilated = [(p, c) for p, c in edges if p != treatment]
    return d_separated(node_list, mutilated, treatment, outcome, tuple(adj_set))
```

The search enumerates subsets by increasing size, so the first valid set found
is a smallest one — exponential in the candidate list, which is why the API
takes candidates from the analyst:

```python
    for size in range(len(options) + 1):
        for subset in itertools.combinations(options, size):
            if is_valid_adjustment_set(nodes, edges, treatment, outcome, subset):
                return subset
    return None
```

The backdoor estimator is the linear special case of equation (2):

```python
    blocks = [np.ones(n), t]
    blocks.extend(columns[name] for name in adjustment)
    design = np.column_stack(blocks)
    coef, *_ = np.linalg.lstsq(design, columns[outcome], rcond=None)
    return float(coef[1])
```

Abduction for the counterfactual is a single subtraction per node — the
residual is computed against the *observed* parents, then reused under the
intervention:

```python
    residuals = {}
    for node, (intercept, coef) in equations.items():
        predicted = float(intercept) + sum(
            float(weight) * float(observed[parent])
            for parent, weight in coef.items()
        )
        residuals[node] = float(observed[node]) - predicted
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `d_separation` | $O(\lvert V\rvert + \lvert E\rvert)$ per query | $O(\lvert V\rvert + \lvert E\rvert)$ |
| `adjustment_set` search | $O(2^{\lvert C\rvert} \cdot$ d-separation$)$ | $O(\lvert V\rvert + \lvert E\rvert)$ |
| `backdoor` | $O(n d^2)$ least squares | $O(nd)$ |
| `frontdoor` | $O(n \lvert M\rvert \lvert Y\rvert)$ frequency passes | $O(n)$ |
| `counterfactual` | $O(\lvert V\rvert + \lvert E\rvert)$ | $O(\lvert V\rvert)$ |

The exponential term is the subset search; it is honest about being for small
named graphs and short candidate lists.

## Failure modes

1. **Wrong graph, confidently wrong answer.** Every check here is relative to
   the supplied DAG. If the graph omits a confounder, `find_adjustment_set`
   happily returns `()` — valid in the stated graph, wrong in the world.
2. **Linear backdoor only.** `backdoor_effect` returns a regression
   coefficient; it equals the g-formula functional (2) only when the outcome
   model is linear in $T$ and $Z$. Nonlinear confounding needs standardisation
   over a fitted outcome model, not a coefficient.
3. **Frontdoor is discrete and sparse-cell fragile.** Equation (3) is
   evaluated from raw frequencies over $(M, Y, T)$ cells. With many mediator
   levels or continuous outcomes the cells empty out and the functional is
   estimated from noise; smoothing or modelling is not implemented.
4. **Collider conditioning.** D-separation is exact for the graph, including
   the collider case in the demo: $A$ and $C$ are independent until $B$ is
   conditioned on. Adjusting for a collider (or its descendant) in a real
   analysis opens a path the backdoor check would only catch if the collider
   is in the graph.
5. **Counterfactuals are linear-SCM only.** Abduction by subtraction assumes
   additive linear equations with invertible noise. For nonlinear or
   non-invertible mechanisms the cross-world quantity is not recovered by
   holding residuals fixed.

## Applications

- **Choosing adjustment sets.** Given a defensible DAG, `adjustment_set`
  certifies a set (or proves none of the candidates works) before any
  estimation is attempted.
- **Unmeasured confounding with a mechanism.** Smoking $\to$ tar deposits
  $\to$ cancer is Pearl's frontdoor example: the mediator does the work the
  missing confounder measurement cannot.
- **Graph sanity checks.** `d_separation` verifies the independence the
  analyst believes the graph implies, catching collider and chain mistakes.
- **Unit-level what-ifs.** The linear counterfactual answers "this unit,
  had $X$ been 0" exactly (demo: $M=1.000$, $Y=3.700$) for auditable linear
  mechanisms.

## References

- Pearl, J. (1995). Causal diagrams for empirical research. *Biometrika*
  82(4) — d-separation, graph surgery and the backdoor criterion.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*, 2nd ed.
  Cambridge University Press, ch. 3 — do-calculus, frontdoor criterion and
  the three-step counterfactual.
- Shpitser, I. & Pearl, J. (2006). Identification of conditional
  interventional distributions. *Proceedings of UAI* — the boundary of what
  the backdoor/frontdoor routes above do not cover.
