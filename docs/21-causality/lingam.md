# LiNGAM

`lingam.py` · Causality · Tier 3 · 4 variants

## Intuition

With exponential (non-Gaussian) errors, all three static variants recover
the order $[0,1,2,3]$ and the exact edge set
$\{(1,0),(2,1),(3,0),(3,2)\}$ in (child, parent) form, with standardised
coefficients 0.77, 0.80, 1.02 and −0.39. Non-Gaussianity is the identifying
resource: where a Gaussian linear model leaves the direction of every edge
ambiguous within its Markov equivalence class, skewed errors make the
causal direction the one whose residuals are independent of the cause.
The VAR variant recovers contemporaneous coefficients
$B_{10} = 0.55$, $B_{21} = 0.57$ and lag diagonal $[0.46, 0.43, 0.28]$
against true $[0.5, 0.4, 0.3]$.

## Variants

| Variant | Identification route | Extra output | When to pick it |
|:--|:--|:--|:--|
| `direct_lingam` | sequential independence of residuals | full coefficient matrix on predecessors | the standard default; no ICA optimisation |
| `ica_lingam` | FastICA unmixing permuted to near-triangular | same coefficients via the mixing matrix | an ICA cross-check on the direct order is wanted |
| `parsimonious` | direct order, BIC subset per node | sparse coefficients | true parent sets are small relative to the order |
| `var_lingam` | VAR(1) reduced form, DirectLiNGAM on residuals | `lag_coef_` structural lag matrix | rows are a time series with contemporaneous effects |

## Derivation

The linear non-Gaussian acyclic model writes each variable as a linear
combination of its causal predecessors plus an independent non-Gaussian
error,

$$
x_i = \sum_{j \,:\, j \prec i} B_{ij}x_j + e_i,
\qquad (1)$$

or in matrix form $x = Bx + e$ with $B$ permutable to strictly lower
triangular. If at most one error is Gaussian, the model is fully
identifiable — including all directions — which is precisely the freedom
Gaussian score and constraint methods lack.

DirectLiNGAM finds the exogenous variable first: regressing every other
variable on candidate $x_j$ leaves residuals that are correlated with
$x_j$ through nonlinear dependence unless $x_j$ is exogenous. The score
sums absolute correlations with squares, cubes and $\tanh$ transforms as a
cheap mutual-information proxy,

$$
D(a,b) = \sum_{g,h}\left\lvert\mathrm{corr}\bigl(g(a), h(b)\bigr)\right\rvert,
\qquad (2)$$

over transform pairs $(g,h)$ from identity, square, cube and $\tanh$;
the candidate minimising total dependence with others' residuals becomes
first in the order, is regressed out of the rest, and the procedure repeats.
ICA-LiNGAM instead unmixes by FastICA to get a mixing matrix $A$, permutes
rows and columns to make $A$ as lower-triangular as possible (minimising
squared upper-triangular mass over all permutations), rescales the diagonal
to 1, and reads off $B = I - \tilde A^{-1}$ in permuted coordinates.
Parsimonious selection replaces the full predecessor regression of (1) by
the BIC-best subset of predecessors for each node. For VAR-LiNGAM the
reduced form $x_t = \Pi x_{t-1} + u_t$ is fit first; DirectLiNGAM on the
residuals $u_t$ gives the contemporaneous $B$, and structural lag
coefficients follow as

$$
x_t = Bx_t + \Gamma x_{t-1} + e_t
\ \Longrightarrow\
\Gamma = (I-B)\Pi.
\qquad (3)$$

Coefficients are reported in standardised units (columns standardised
before fitting), so magnitudes are comparable across variables but are not
the original-scale effects.

## Code walkthrough

The dependence measure of equation (2) — linear correlation is zero by
construction after regressing out the candidate, hence the nonlinear transforms:

```python
    return (
        _corr_abs(a, b**2)
        + _corr_abs(a**2, b)
        + _corr_abs(a, np.tanh(b))
        + _corr_abs(np.tanh(a), b)
        + _corr_abs(a**3, b)
        + _corr_abs(a, b**3)
    )
```

The order search picks the least-dependent candidate, then residualises:

```python
        chosen = min(scores, key=scores.get)
        order.append(chosen)
        remaining.remove(chosen)
        for i in remaining:
            _beta, resid = _regress_on(data[:, chosen], data[:, i])
            data[:, i] = resid
```

Parsimonious fitting is an exhaustive BIC subset search over predecessors
(per node, so exponential in position but $d\le8$ here):

```python
            for size in range(len(preds) + 1):
                for subset in itertools.combinations(preds, size):
                    design = np.column_stack(
                        [np.ones(n)] + [z[:, p] for p in subset])
                    beta, *_ = np.linalg.lstsq(design, z[:, node],
                                                rcond=None)
```

VAR-LiNGAM is equation (3) in two lines after the reduced-form fit:

```python
        reduced = pi[1:].T  # Pi[i, j]: lag j -> current i.
        self.lag_coef_ = (np.eye(len(order)) - coef) @ reduced
        return order, coef
```

## Complexity

| Operation | Time | Memory |
|:--|:--|:--|
| `direct_lingam` order | $O(d^3)$ residual regressions at $O(n)$ each | $O(nd)$ |
| `ica_lingam` | FastICA 300 deflation steps at $O(nd)$ plus $O((d!)^2)$ permutation search | $O(nd)$ |
| `parsimonious` subsets | $O(2^d)$ per node worst case | $O(nd)$ |
| `var_lingam` | one VAR OLS plus a DirectLiNGAM order | $O(nd)$ |

The $(d!)^2$ permutation search in ICA-LiNGAM caps practical use at the
enforced $d\le8$; DirectLiNGAM is polynomial and is the scalable route.

## Failure modes

1. **Gaussian errors destroy identification.** If innovations are
   (near-)Gaussian, residuals are independent in both directions and the
   order is arbitrary. The demo's exponential errors are what make the
   exact recovery here possible; with Gaussian noise the same code
   returns a confident, wrong order.
2. **Latent confounding violates acyclic independence.** A hidden common
   cause correlates errors, and DirectLiNGAM attributes the correlation
   to whichever direction minimises dependence — a wrong edge with no
   warning flag.
3. **ICA permutation search is the weak link.** Minimising upper-triangular
   mass over permutations is a heuristic proxy for triangularity; with
   several plausible permutations the lowest-cost one need not be causal.
   Here it agrees with the direct order, which is a check, not a guarantee.
4. **Standardised coefficients.** `coef_` is in standardised units
   (0.77 does not mean a 1-unit original-scale effect). Pruning at
   `prune = 0.15` is likewise on the standardised scale.
5. **VAR-LiNGAM assumes VAR(1) and time-ordered rows.** Higher-order lags
   or shuffled rows silently corrupt both the contemporaneous order and
   $\Gamma = (I-B)\Pi$. Collinear or constant columns are refused up front
   by a rank check.

## Applications

- **Fully oriented linear graphs.** When errors are plausibly
  non-Gaussian (exponential waiting times, skewed measurements), LiNGAM
  orients edges that PC leaves undirected.
- **Macroeconomic time series.** `var_lingam` separates contemporaneous
  channels from lagged propagation in VAR data.
- **Sparse mechanism discovery.** `parsimonious` BIC subsets give sparse
  parent sets suited to reporting a mechanism rather than a dense order fit.
- **Cross-checking constraint methods.** Agreement between LiNGAM's order
  and a PC skeleton is meaningful corroboration from different assumptions.

## References

- Shimizu, S., Hoyer, P. O., Hyvärinen, A. & Kerminen, A. J. (2006). A
  linear non-Gaussian acyclic model for causal discovery. *Journal of
  Machine Learning Research* 7 — ICA-LiNGAM and identifiability.
- Shimizu, S. et al. (2011). DirectLiNGAM: a direct method for learning a
  linear non-Gaussian structural equation model. *Journal of Machine
  Learning Research* 12 — the sequential residual-independence order search.
- Hyvärinen, A. & Smith, S. M. (2013). Pairwise likelihood ratios for
  estimation of non-Gaussian structural equation models. *Journal of
  Machine Learning Research* 14 — likelihood-ratio direction measures
  related to (2).
