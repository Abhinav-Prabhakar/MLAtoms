# Partial least squares — PLS1, PLS2, NIPALS, SIMPLS, kernel

`pls.py` · Linear models · Tier 3 · 5 variants

On a rank-3 latent-factor design ($n = 160$, $d = 24$, noise sd
0.5), all four univariate paths — `pls1`, `nipals`, `simpls`,
`kernel_pls` — reach test RMSE 0.503, land within
$1.3 \times 10^{-15}$ of each other in predictions, and on the
multivariate version all five variants agree to three decimals at
RMSE 0.306. A noiseless rank-3 case is reproduced at
$3.1 \times 10^{-16}$ with three components.

| Variant | Univariate RMSE | Notes |
|:--|:--:|:--|
| `pls1` | 0.503 | per-output closed-form weights |
| `nipals` | 0.503 | power iteration, agrees exactly |
| `simpls` | 0.503 | SVD of $X^{\mathrm{T}}Y$, deflated |
| `kernel_pls` | 0.503 | Gram-matrix scores, mapped back |
| `pls2` | 0.306 (multi) | joint weights for multivariate $Y$ |

## Intuition

### Directions that carry covariation, not just variance

Principal component regression keeps directions of large $X$
variance, whether or not they predict $y$. PLS instead chooses
each component along the direction of maximum covariance with the
response, deflates, and repeats. A few components then span the
part of $X$ that matters for $Y$, which is why three components
capture a rank-3 latent world almost perfectly.

### Five algorithms, one subspace

`pls1`, `nipals`, `simpls` and `kernel_pls` differ in bookkeeping,
not in the components they extract (up to signs and rotations that
cancel in predictions). The demo's near-zero prediction gaps are
the empirical proof; disagreements at the third decimal in older
implementations usually trace to stopping tolerances, not theory.

## Variants

| Variant | Mechanism |
|:--|:--|
| `pls1` | closed-form weights, one fit per output |
| `pls2` | joint NIPALS components for matrix $Y$ |
| `nipals` | the NIPALS iteration exposed directly |
| `simpls` | de Jong SVD extraction with deflation |
| `kernel_pls` | Gram matrices $XX^{\mathrm{T}}$, $YY^{\mathrm{T}}$ |

`pls1` fits each output separately; for multivariate $Y$ it behaves
like `pls2` only if the outputs share components. `nipals` is
literally the `pls2` engine under its own name.

## Derivation

### Latent components and loadings

Each component has weight vector $w_a$, score $t_a = Xw_a$,
$X$-loading $p_a$ and $Y$-loading $q_a$. With stacked matrices
$W$, $P$, $Q$ the primal coefficient is

$$
B = W (P^{\mathrm{T}} W)^{-1} Q^{\mathrm{T}},
\qquad (1)$$

the same map for every variant in this file. Scores for new data
use $W^{*} = W(P^{\mathrm{T}}W)^{-1}$ when needed.

### PLS1 weights

For a scalar $y$ the first weight is the normalised cross-covariance,

$$
w \propto X^{\mathrm{T}} y,
\qquad (2)$$

then $X$ and $y$ are deflated by their projections on $t$ and the
process repeats. `pls1` runs this per output column.

### NIPALS iteration

NIPALS alternates $w \propto X_r^{\mathrm{T}} u$,
$t = X_r w$, $q \propto Y_r^{\mathrm{T}} t$, $u \leftarrow Y_r q$
normalised, until $u$ stabilises — a power iteration for the
leading singular pair of $X_r^{\mathrm{T}} Y_r$ — then deflates both
residual blocks. `pls2` and `nipals` share this code path.

### SIMPLS

SIMPLS takes $w$ directly as the leading left singular vector of
$X_r^{\mathrm{T}} Y_r$, orthogonalises it against previous
loadings (so scores stay mutually orthogonal after deflation),
and proceeds. No inner iteration is needed.

### Kernel PLS

Dayal-MacGregor kernel PLS runs the same alternation on Gram
matrices: scores come from $K = XX^{\mathrm{T}}$ with deflation by
projection, $Y$ scores from the degraded $Y$ block, and the primal
coefficient is recovered as the minimum-norm map sending $X$ to
the fitted values (scores lie in the column space of $X$). This
keeps $n \times n$ work even when $d$ is huge, at the cost of an
$n \times n$ Gram matrix.

## Code walkthrough

Equation (1) is one helper used by every primal variant:

```python
    def _coef_from(self, W, P, Q) -> np.ndarray:
        middle = np.linalg.solve(P.T @ W, Q.T)
        return W @ middle
```

The NIPALS power iteration, deflating both blocks:

```python
            W[:, a], P[:, a], Q[:, a] = w, p, q_load
            Xr = Xr - np.outer(t, p)
            Yr = Yr - np.outer(t, q_load)
```

SIMPLS replaces the iteration with one SVD per component:

```python
            U, _s, _Vt = np.linalg.svd(Xr.T @ Yr, full_matrices=False)
            w = U[:, 0].copy()
```

Kernel PLS deflates the Gram matrix by projection off each score:

```python
            proj = np.eye(n) - np.outer(t, t)
            K = proj @ K @ proj
```

and recovers the primal coefficient from the fitted values:

```python
        fitted = T @ (gram_inv @ T.T @ Yc)
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `pls1` / `nipals` | $O(k(nd + \text{iter} \cdot nd))$ | $O(nd)$ |
| `simpls` | $O(k(nd + d^2 m))$ | $O(dm)$ extra |
| `kernel_pls` | $O(n^2 d + k n^2)$ | $O(n^2)$ |

## Failure modes

1. **Components must exist.** Asking for more components than the
   effective rank produces zero scores; the code raises rather
   than returning noise directions. Reduce `n_components`.
2. **`pls1` on multivariate $Y$ is not joint.** Separate fits can
   waste components when outputs share latent factors; use
   `pls2`/`simpls` there (the demo's multi RMSE is identical
   across variants only because the factors genuinely are shared).
3. **Scaling changes the answer.** `scale=True` standardises $X$
   columns first; with wildly different column units the two
   choices give different subspaces. Neither is "correct" in the
   abstract — it is a modelling choice the caller must own.
4. **Kernel PLS is $O(n^2)$ memory.** The Gram matrix is fine at
   the demo's $n = 160$ and painful at $n = 10^5$; use NIPALS.
5. **Signs and rotations are arbitrary.** Individual weight and
   loading vectors can flip sign between algorithms; only
   predictions (and the coefficient in (1)) are comparable.

## Applications

Spectroscopy and chemometrics (the original PLS habitat),
genomics with $d \gg n$, process monitoring, and any regression
where predictors are many, collinear, and driven by a few latent
factors that also drive the response.

## References

- Wold (1975), *Path Models with Latent Variables: The
  NIPALS Approach*. In Quantitative Sociology.
- de Jong (1993), *SIMPLS: An Alternative Approach to Partial
  Least Squares Regression*. Chemometrics and Intelligent
  Laboratory Systems.
- Dayal and MacGregor (1997), *Improved PLS Algorithms*.
  Journal of Chemometrics.
- Geladi and Kowalski (1986), *Partial Least-Squares Regression:
  A Tutorial*. Analytica Chimica Acta.
- Rosipal and Kramer (2006), *Overview and Recent Advances in
  Partial Least Squares*. In Data Mining and Knowledge Discovery
  Handbook.
