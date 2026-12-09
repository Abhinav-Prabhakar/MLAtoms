# Isotonic regression — PAVA, calibration, boosting

`isotonic.py` · Linear models · Tier 2 · 5 variants

PAVA reproduces the brute-force isotonic optimum on a nine-point
case (SSE 3.0212), recovers $x^3$ at fitted RMSE 0.0173 against
noise sd 0.05, and as a calibration map cuts RMSE to the true
$s^2$ curve from 0.1821 (raw scores) to 0.0235.

| Variant | Demo result |
|:--|:--|
| `pava` | equals brute-force optimum, SSE 3.0212 |
| `isotonic_l2` | weighted pooling hand case gives 1.0 |
| `decreasing` | recovers $1 - x^2$ at RMSE 0.0147 |
| `calibration_map` | RMSE 0.0235 vs raw 0.1821 |
| `isotonic_boost` | RMSE 0.1455 stage 1, 0.0280 stage 40 |

## Intuition

### Monotonicity is a constraint, pooling is the algorithm

Fit a non-decreasing sequence to noisy values by least squares and
the answer is a step function: wherever the data violate the
order, neighbours are averaged into blocks until violations
disappear. Pool adjacent violators is exact and finite; it needs
no iteration tolerance.

### Calibration is isotonic regression in disguise

A calibrated score $s$ satisfies $\mathrm{E}[y \mid s] = s$. If the
score-to-outcome relationship is monotone but warped, the
isotonic fit of outcome on score is exactly the recalibration
map. `calibration_map` is that fit with both axes checked in
$[0, 1]$ and predictions clipped there.

## Variants

| Variant | Mechanism |
|:--|:--|
| `pava` | unweighted PAVA on grouped means |
| `isotonic_l2` | weighted PAVA with exposure weights |
| `decreasing` | PAVA applied to negated $y$ |
| `calibration_map` | isotonic on $[0,1]$, output clipped |
| `isotonic_boost` | shrunken stagewise PAVA on quantile bins |

Direct variants group identical $x$ into weighted means, run PAVA
on the groups, and predict by linear interpolation between knots
(constant outside). `isotonic_boost` is a stagewise approximation
on coarse bins, not the exact solution — see the Derivation.

## Derivation

### The isotonic problem

Minimise weighted squared error over monotone values,

$$
\min_{f_0 \le f_1 \le \cdots \le f_{n-1}}
\sum_{i=0}^{n-1} w_i (y_i - f_i)^2,
\qquad (1)$$

where block averages with weights $w_i$ are the only candidates
the optimum ever uses.

### Pooling step

Whenever two adjacent blocks violate the order, replace them by
their weight-averaged pooled value

$$
v = \frac{W_1 v_1 + W_2 v_2}{W_1 + W_2},
\qquad (2)$$

and repeat. Each pool strictly reduces the number of blocks, so
the algorithm ends after at most $n$ merges; the output is
the exact optimum of (1), which the demo checks against
brute-force enumeration of all block partitions at $n = 9$.

### Decreasing case

Negating $y$ turns a decreasing fit into an increasing one;
error is unchanged because squaring removes the sign. The demo
recovers $1 - x^2$ (decreasing on $[0, 1]$) at RMSE 0.0147 this way.

### Stagewise boost

`isotonic_boost` bins $x$ into quantile bins, starts from the
grand mean, and repeatedly fits PAVA to bin-mean residuals,
adding a shrunken step ($\times$ `boost_lr` by default behaviour)
and re-projecting through PAVA:

$$
g \leftarrow \mathrm{PAVA}\left(g + \eta \, \mathrm{PAVA}(r)\right),
\qquad (3)$$

with $r$ the current bin residuals. Shrinkage spreads the fit
over stages (RMSE 0.1455 after one stage, 0.0280 after forty),
which regularises where the exact fit would chase noise; the
price is that it is only an approximation to (1).

## Code walkthrough

The pooling loop is equation (2) with bookkeeping:

```python
        while len(block_value) >= 2 and block_value[-2] > block_value[-1]:
            w_new = block_weight[-2] + block_weight[-1]
            v_new = (
                block_value[-2] * block_weight[-2]
                + block_value[-1] * block_weight[-1]
            ) / w_new
```

Decreasing fits negate and negate back, one line each way:

```python
    if decreasing:
        return -pava(-values, weights=weights, decreasing=False)
```

Grouping before fitting is what makes repeated $x$ values exact
rather than order-dependent:

```python
            ux, inverse = np.unique(xs, return_inverse=True)
            gw = np.bincount(inverse, weights=ws)
            gm = np.bincount(inverse, weights=ws * ys) / gw
            fitted_u = pava(gm, weights=gw, decreasing=decreasing)
```

Prediction is interpolation between the fitted knots:

```python
        out = np.interp(x, self.x_thresholds_, self.y_thresholds_)
        if self.variant == "calibration_map":
            out = np.clip(out, 0.0, 1.0)
        return out
```

The boost stage pools binned residuals, shrinks, and re-projects:

```python
            step = pava(rsum / counts, weights=counts)
            values = pava(values + self.boost_lr * step, weights=counts)
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `pava` | $O(n)$ blocks scan | $O(n)$ |
| direct variants | $O(n \log n)$ sort plus $O(n)$ | $O(n)$ |
| `isotonic_boost` | $O(\text{stages} \cdot n)$ | $O(n)$ |

## Failure modes

1. **Flat regions are features, not bugs.** The exact fit is a
   step function; linear interpolation between knots smooths the
   steps for prediction but the fitted values themselves are
   flat. Do not read slopes into them.
2. **Interpolation between knots is a choice.** `predict` connects
   knots linearly. For calibration the conventional map is the
   step function; the demo's RMSE figures use this code's linear
   interpolation consistently.
3. **Boost is approximate.** `isotonic_boost` on coarse bins can
   leave residual non-monotonicity inside bins and never matches
   the exact SSE of (1); use `pava` when exactness matters.
4. **Weights must be positive.** Zero or negative weights change
   (2) from an average into an extrapolation; they are refused.
5. **Extrapolation is constant.** Outside the training range the
   prediction is the end block value. Isotonic regression has no
   mechanism to extend a trend, and should not be asked to.

## Applications

Probability calibration of classifiers, monotone dose-response and
pricing curves, ranking with a monotone link, and any setting
where the only defensible assumption is "more $x$, more $y$" and
the shape must be learned rather than imposed.

## References

- Barlow, Bartholomew, Bremner and Brunk (1972), *Statistical
  Inference Under Order Restrictions*. Wiley.
- Ayer, Brunk, Ewing, Reid and Silverman (1955), *An Empirical
  Distribution Function for Sampling with Incomplete Information*.
  Annals of Mathematical Statistics.
- Robertson, Wright and Dykstra (1988), *Order Restricted
  Statistical Inference*. Wiley.
- Platt (1999), *Probabilistic Outputs for Support Vector
  Machines and Comparisons to Regularized Likelihood Methods*.
  In Advances in Large Margin Classifiers.
- Niculescu-Mizil and Caruana (2005), *Predicting Good
  Probabilities with Unsupervised Learning*. ICML.
