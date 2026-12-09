# Robust regression — Huber, IRLS, RANSAC, Theil-Sen, LAD, Tukey

`robust_regression.py` · Linear models · Tier 2 · 6 variants

On 160 points in 3 dimensions with true coefficients
$(2, -1.5, 0.5)$, intercept $1$ and noise sd $0.3$, replacing 25
responses by shifts of $6$ to $10$ in random directions moves OLS to
a maximum coefficient error of $0.380$. Every robust variant below
stays under $0.07$ except the multivariate repeated median ($0.354$):

| Variant | Max coefficient error |
|:--|--:|
| `huber` | 0.058 |
| `irls_huber` | 0.064 |
| `ransac` | 0.031 |
| `theil_sen` | 0.354 |
| `lad` | 0.057 |
| `tukey_biweight` | 0.032 |

## Intuition

### Cap the influence, do not delete the data

Huber and Tukey losses replace the quadratic penalty on a large
residual by a linear (Huber) or vanishing (Tukey) one. A gross outlier
then pulls the fit with bounded force instead of unbounded force.
LAD goes further in spirit: the median-like L1 loss is indifferent to
how far away an outlier sits.

### Sample consensus instead of influence functions

RANSAC never computes a robust loss. It bets that a minimal subset
drawn at random is clean, scores every candidate by a truncated
loss, and refits on the inliers. Theil-Sen takes the opposite route:
enumerate every pairwise slope and take the median, so up to half
the pairs can be contaminated before the estimate breaks.

## Variants

| Variant | Loss or mechanism | Demo error |
|:--|:--|--:|
| `huber` | Huber loss, MAD scale re-estimated each IRLS step | 0.058 |
| `irls_huber` | Huber loss, scale fixed once from OLS residuals | 0.064 |
| `ransac` | minimal subsets, truncated-loss score, inlier refit | 0.031 |
| `theil_sen` | median pairwise slope; repeated median if $d > 1$ | 0.354 |
| `lad` | summed absolute residuals, smoothed IRLS | 0.057 |
| `tukey_biweight` | redescending Tukey loss, Huber start | 0.032 |

`huber` and `irls_huber` minimise the same objective; they differ
only in whether the robust scale is refreshed each iteration or held
at its initial MAD value. Their fitted coefficients differ by at
most $0.0095$ in the demo.

## Derivation

### Huber loss and IRLS weights

With standardised residual $u = r/(s)$ at robust scale $s$,

$$
\rho_\delta(u) =
\begin{cases}
\frac{1}{2}u^2, & |u| \le \delta, \\
\delta|u| - \frac{1}{2}\delta^2, & |u| > \delta,
\end{cases}
\qquad (1)$$

whose derivative $\psi(u) = \mathrm{clip}(u, -\delta, \delta)$ gives
IRLS weights

$$
w_i = \frac{\psi(u_i)}{u_i} =
\begin{cases}
1, & |u_i| \le \delta, \\
\delta/|u_i|, & |u_i| > \delta,
\end{cases}
\qquad (2)$$

and each step solves a weighted least squares problem with those
weights. The scale $s = 1.4826 \cdot \mathrm{MAD}(r)$ is itself
robust, with the constant making it consistent for Gaussian data.

### Tukey biweight and LAD

The Tukey loss redescends to a constant beyond $c$:

$$
w_i = \left(1 - \left(\frac{u_i}{c}\right)^2\right)^2
\mathbf{1}\{|u_i| < c\},
\qquad (3)$$

so sufficiently gross outliers get exactly zero weight. LAD instead
minimises $\sum_i |r_i|$; the code smooths it to
$\sum_i \sqrt{r_i^2 + \varepsilon^2}$ with $\varepsilon$ tied to the
scale, giving weights $1/\sqrt{r_i^2 + \varepsilon^2}$.

### Theil-Sen and repeated median

For one feature the slope is the median of all pairwise slopes,

$$
\hat{\beta} = \mathrm{median}_{i < j}
\frac{y_j - y_i}{x_j - x_i},
\qquad
\hat{b} = \mathrm{median}_i\,(y_i - \hat{\beta} x_i),
\qquad (4)$$

exact on the demo line $1 + 2x$ with one $+20$ outlier (slope $2$,
intercept $1$ to machine precision). For several features the code
uses Siegel's repeated median coordinatewise:

$$
\hat{\beta}_j = \mathrm{median}_i \; \mathrm{median}_{k \ne i}
\frac{y_k - y_i}{x_{kj} - x_{ij}},
\qquad (5)$$

which is why its multivariate demo error ($0.354$) is worse than the
loss-based fits: the coordinatewise medians ignore correlation
between features.

### RANSAC score

A candidate $\beta$ is scored by the truncated (MSAC) loss

$$
S(\beta) = \sum_i \min\left(r_i(\beta)^2, \tau^2\right),
\qquad (6)$$

with inlier threshold $\tau$; the winner is refitted by OLS on its
inliers. With contamination fraction $q$ and minimal subsets of size
$p$, one trial is clean with probability $(1-q)^p$, so 400 trials at
$q = 25/160$ and $p = 4$ fail with probability below $10^{-30}$.

## Code walkthrough

The Huber and Tukey weights are one-liners over standardised
residuals:

```python
def huber_weights(resid, scale: float, delta: float) -> np.ndarray:
    """Huber IRLS weights for residuals, shape (n,)."""
    u = np.abs(resid) / max(scale, 1e-12)
    return np.where(u <= delta, 1.0, delta / np.maximum(u, 1e-12))
```

The $1\text{e-}12$ floors are load-bearing: an exactly interpolated
fit has MAD scale zero, and without the floor every weight is NaN
rather than a converged answer.

All three IRLS variants share the loop; only the weight line changes:

```python
            if self.variant == "tukey_biweight":
                weights = tukey_weights(resid, scale, self.tukey_c)
            elif self.variant == "lad":
                eps = max(1e-3 * scale, 1e-8)
                weights = 1.0 / np.sqrt(resid**2 + eps**2)
                weights = weights / weights.max()
            else:
                weights = huber_weights(resid, scale, self.delta)
```

Normalising the LAD weights by their maximum does not change the
weighted least squares solution (weights are homogeneous), but keeps
the next scale estimate on a sane footing. Tukey is started from the
Huber fit (see `fit`), because its loss is non-convex and a raw OLS
start can converge to a local minimum that throws away good points.

RANSAC scores candidates by equation (6):

```python
            resid = y - Xa @ cand
            score = float(np.sum(np.minimum(resid**2, thresh**2)))
```

Truncation is what makes the score robust: a candidate far from an
outlier pays $\tau^2$ for it, never more, so gross points cannot
outvote the consensus.

The one-feature Theil-Sen slope is equation (4) verbatim in spirit:

```python
            slope = float(np.median(slopes))
            return np.array([slope]), float(np.median(y - slope * x))
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| IRLS variants | $O(T nd^2)$, $T$ steps | $O(nd)$ |
| `ransac` | $O(\text{trials} \cdot nd)$ | $O(nd)$ |
| `theil_sen` ($d=1$) | $O(n^2)$ pairs | $O(n^2)$ if $n \le 350$ |

## Failure modes

1. **Bad leverage points.** All loss-based variants here bound
   influence in $y$ only. A point with extreme $x$ and a moderate
   residual still owns the fit; bounded-influence (GM) estimators or
   leverage diagnostics are needed on top.
2. **Scale breakdown.** The MAD scale breaks when more than half the
   residuals are contaminated. The demo's 16% contamination is far
   inside the safe region; at 60% every variant here fails.
3. **Tukey local minima.** The redescending loss has many stationary
   points. The Huber start mitigates this but does not remove it:
   with clustered outliers a Tukey fit can lock onto the cluster.
4. **RANSAC threshold units.** $\tau$ is in units of $y$. The demo
   passes $\tau = 1.5$ knowingly; the default ($2.5 \times$ MAD of
   OLS residuals) can be badly wrong when OLS is already dragged.
5. **Multivariate Theil-Sen is only a coordinatewise extension.**
   Repeated median is not the multivariate median-of-slopes in any
   joint sense, and its demo error ($0.354$) shows the cost.

## Applications

Sensor fusion and metrology with occasional gross errors, financial
returns with crash days, and any regression where a handful of
misrecorded rows must not own the coefficients. RANSAC is the
default when contamination can exceed what a fixed robust loss
tolerates and a consensus structure (a homography, a line) exists.

## References

- Huber (1964), *Robust Estimation of a Location Parameter*.
  Annals of Mathematical Statistics.
- Theil (1950), *A Rank-Invariant Method of Linear and Quadratic
  Regression*. Indagationes Mathematicae.
- Sen (1968), *Estimates of the Regression Coefficient Based on
  Kendall's Tau*. Journal of the American Statistical Association.
- Fischler and Bolles (1981), *Random Sample Consensus: A Paradigm
  for Model Fitting with Applications to Image Analysis and
  Automated Cartography*. Communications of the ACM.
- Siegel (1982), *Robust Regression Using Repeated Medians*.
  Biometrika.
- Koenker and Bassett (1978), *Regression Quantiles*. Econometrica.
- Rousseeuw and Leroy (1987), *Robust Regression and Outlier
  Detection*. Wiley.
