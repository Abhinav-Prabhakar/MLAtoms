# PC algorithm

`pc_algorithm.py` · Causality · Tier 2 · 5 variants

## Intuition

On the demo graph $0\to1$, $0\to2$, $1\to3$, $2\to3$, $3\to4$ every variant
recovers the exact skeleton $\{(0,1),(0,2),(1,3),(2,3),(3,4)\}$ with
precision and recall both 1.00. The method never regresses on an outcome:
it deletes an edge whenever some conditioning set renders its endpoints
independent, then orients what the deletions imply. Variables 1 and 2 are
marginally dependent ($\rho = 0.600$, $p = 2.22\times10^{-315}$) but
independent given their common cause 0 ($\rho = 0.020$, $p = 0.285$) — that
single contrast is the whole skeleton search in miniature.

## Variants

| Variant | What it adds | Output graph | When to pick it |
|:--|:--|:--|:--|
| `pc` | skeleton search plus v-structure orientation | partially directed graph with colliders oriented | causal sufficiency is plausible and a graph is wanted |
| `cpdag` | Meek-rule closure of the `pc` graph | completed partially directed acyclic graph | the equivalence class, not one member, is the honest answer |
| `fci` | a second pruning pass over neighbours of neighbours | partially directed graph | latent confounding and selection bias cannot be ruled out |
| `rfci` | a separating-set re-check before orienting colliders | partially directed graph | collider orientation should be conservative |
| `conditional_independence` | the Fisher-$z$ test itself, on a fitted skeleton | test result per query | inspecting individual independence claims |

Scope is flagged plainly: `fci` here is a simplified second pass (subsets of
the neighbours-of-neighbours pool), not FCI's possible-d-separation search
with its circle-edge orientation rules, and `rfci` here is a cheap
sepset re-check, not the full RFCI procedure. No bidirected edges are
produced and latent variables are not represented.

## Derivation

The Fisher-$z$ test converts a sample partial correlation $\hat\rho_{ij\mid S}$
into a standard normal statistic,

$$
z = \frac{1}{2}\log\frac{1+\hat\rho_{ij\mid S}}{1-\hat\rho_{ij\mid S}}\sqrt{n-\lvert S\rvert-3},
\qquad (1)$$

and the edge $i-j$ survives only if no tested conditioning set makes the
test insignificant at level $\alpha$. The search proceeds by conditioning-set
size $\ell = 0, 1, 2, \ldots$: at each level every remaining edge is tested
against subsets of its endpoints' current neighbours, and a separating set
is recorded when independence is found. Freezing the neighbour sets within
a level (PC-stable) makes the result independent of variable ordering.

Orientation then uses the separating sets. For an unshielded triple
$i - k - j$ with $i$ and $j$ non-adjacent, $k$ is a collider
$i\to k\leftarrow j$ exactly when $k$ is absent from the set that separated
$i$ and $j$,

$$
i\to k\leftarrow j \quad\Longleftrightarrow\quad k\notin\mathrm{sepset}(i,j),
\qquad (2)$$

because a non-collider middle variable must lie in every separating set.
Meek's rules close the graph under forced orientations; rule 1, used in the
demo, is

$$
a\to b - c,\ a\ \text{not adjacent to}\ c \ \Longrightarrow\ b\to c,
\qquad (3)$$

which is how `cpdag` orients $3\to4$ from the collider at 3.

## Code walkthrough

The partial correlation comes from inverting the relevant covariance
submatrix — the test needs no regressions:

```python
        cols = [int(i), int(j), *given_tuple]
        sub = self.covariance_[np.ix_(cols, cols)]
        try:
            precision = np.linalg.inv(sub)
        except np.linalg.LinAlgError as error:
            raise ValueError("conditioning set is collinear") from error
        denom = np.sqrt(max(precision[0, 0] * precision[1, 1], 1e-300))
        rho = float(np.clip(-precision[0, 1] / denom, -0.999999, 0.999999))
```

Equation (1) is the next three lines:

```python
        dof = self._n - len(given_tuple) - 3
        if dof <= 0:
            raise ValueError("sample too small for this conditioning set")
        z_stat = 0.5 * math.log((1.0 + rho) / (1.0 - rho)) * math.sqrt(dof)
        p_value = 2.0 * _norm_sf(abs(z_stat))
        return rho, float(np.clip(p_value, 0.0, 1.0))
```

The skeleton search freezes neighbours per level; note the snapshot line,
which is the PC-stable modification:

```python
        for level in range(self.max_level + 1):
            snapshot = adj.copy()  # PC-stable: freeze neighbours per level.
            for i in range(self._d):
                for j in range(i + 1, self._d):
                    if not snapshot[i, j]:
                        continue
```

Collider orientation is equation (2) with the RFCI guard inlined:

```python
                if k not in sep:
                    directed[i, k] = 1
                    directed[j, k] = 1
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| One Fisher-$z$ test at conditioning size $\ell$ | $O(\ell^3)$ submatrix inverse | $O(\ell^2)$ |
| Skeleton search to level $L$ | $O(d^2 \binom{d}{\le L} \ell^3)$ worst case | $O(d^2)$ |
| `fci` extra pass | one more sweep over neighbour-of-neighbour subsets | $O(d^2)$ |
| Collider orientation | $O(d^3)$ triple scan | $O(d^2)$ |
| Meek closure (`cpdag`) | up to 100 sweeps at $O(d^3)$ | $O(d^2)$ |

The combinatorics in the conditioning sets, not the linear algebra, are
the binding constraint: `max_level` is the practical speed dial.

## Failure modes

1. **Faithfulness and sufficiency are assumed, not checked.** `pc` and
   `cpdag` assume no latent confounders and no selection bias. The `fci`
   second pass prunes more edges but produces no bidirected edges, so a
   latent confounder can still be reported as a direct edge.
2. **Fisher-$z$ assumes linearity and Gaussianity.** Partial correlations
   vanish only for linear-Gaussian independence. A nonlinear dependence
   with zero linear partial correlation deletes a true edge.
3. **$\alpha$ and `max_level` are load-bearing.** At $\alpha = 0.01$ the
   demo is exact, but smaller samples flip borderline tests, and a
   separating set larger than `max_level = 3` is never tried, leaving
   spurious edges in place.
4. **Orientation errors compound.** One wrong sepset flips a collider,
   Meek's rules then propagate the mistake, and the CPDAG can orient an
   edge backwards with full confidence. Skeleton accuracy (1.00 here) does
   not certify arrowheads beyond the colliders.
5. **Near-determinism breaks the test.** Highly correlated columns make
   the submatrix inverse ill-conditioned; the code raises on exact
   singularity but near-singular partial correlations are still unstable.

## Applications

- **Exploratory structure learning.** A skeleton with colliders is the
  fastest defensible first graph from observational data.
- **Equivalence-class reporting.** `cpdag` states exactly which arrows the
  data cannot distinguish, which is the correct output for Markov-equivalent
  members.
- **Independence auditing.** `conditional_independence` checks a specific
  claimed independence $\rho$ and $p$ before it enters a downstream model.
- **Latent-confounding screening.** The `fci`/`rfci` passes are a cheap
  sensitivity check on how much of the skeleton survives wider conditioning
  pools.

## References

- Spirtes, P., Glymour, C. & Scheines, R. (2000). *Causation, Prediction,
  and Search*, 2nd ed. MIT Press — the PC and FCI algorithms.
- Meek, C. (1995). Causal inference and causal explanation with background
  knowledge. *Proceedings of UAI* — the closure rules used by `cpdag`.
- Colombo, D. & Maathuis, M. H. (2014). Order-independent constraint-based
  causal structure learning. *Journal of Machine Learning Research* 15 —
  PC-stable freezing and the RFCI variant.
