# Fuzzy c-means

`fuzzy_cmeans.py` · Clustering · Tier 2 · 4 variants

## Intuition

On three blobs plus three far outliers, all four variants score ARI
1.000 on the inliers. The behaviours differ where it matters:
possibilistic typicalities sum to a mean of 0.38 on inliers and 0.00
on outliers (outliers belong nowhere), while noise clustering puts a
mean noise membership of 0.94 on the outliers and labels all three as
noise. FCM's objective falls monotonically to 296.88 in 6 iterations.
Fuzzy clustering replaces hard assignments by degrees of belonging;
the variants differ in what those degrees are allowed to do.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `fcm` | Bezdek alternating optimisation | graded memberships, rows sum to 1 |
| `possibilistic` | typicalities, scale $\eta_k$ | outliers belong nowhere |
| `gustafson_kessel` | covariance-adapted distances | elongated, rotated clusters |
| `noise_clustering` | noise cluster at $\delta$ | far points must not distort |

## Derivation

FCM minimises, over memberships $U$ and centres $V$,

$$
J_m(U,V) = \sum_{i=1}^{n}\sum_{k=1}^{K} u_{ik}^{m}\, \|x_i - v_k\|^2,
\qquad \sum_k u_{ik} = 1,\; m > 1 \qquad (1)$$

Setting the Lagrangian derivative to zero gives the membership update

$$
u_{ik} = \left[\sum_{q=1}^{K}
\left(\frac{\|x_i-v_k\|}{\|x_i-v_q\|}\right)^{\frac{2}{m-1}}\right]^{-1}
\qquad (2)$$

and the centre update is the $u_{ik}^m$-weighted mean. Each step
minimises (1) over its block, so the objective is non-increasing —
the demo asserts this on `objective_history_`.

Possibilistic c-means (Krishnapuram & Keller) drops the row-sum
constraint and adds a penalty $\eta_k(1-t_{ik})^m$ keeping typicalities
away from both 0 and 1:

$$
t_{ik} = \frac{1}{1 + \left( \|x_i-v_k\|^2 / \eta_k \right)^{\frac{1}{m-1}}}
\qquad (3)$$

with $\eta_k$ the within-cluster weighted mean squared distance.
Rows of $T$ need not sum to 1, which is exactly the outlier behaviour
measured above. This implementation initialises $\eta$ from a first
FCM-like membership step; pure PCM from random centres is known to
collapse clusters onto each other, and the companion note states the
initialisation plainly rather than hiding it.

Gustafson–Kessel replaces Euclidean distance by a covariance-adapted
one, $d_{ik}^2 = (x_i-v_k)^{\top} A_k (x_i-v_k)$ with
$A_k = \det(F_k)^{1/d} F_k^{-1}$ (the determinant normalisation keeps
volumes comparable across clusters), where $F_k$ is the
$u_{ik}^m$-weighted covariance, regularised by `reg_covar`.
Noise clustering (Dave) adds a $(K{+}1)$-th column at constant squared
distance $\delta^2$ to every centre; rows still sum to 1 across real
and noise memberships, and a point is labelled $-1$ when the noise
membership wins.

## Code walkthrough

The membership update is (2) with squared distances, so the exponent
is $1/(m-1)$:

```python
        exponent = 1.0 / (self.m - 1.0)
        ratio2 = safe[:, :, None] / safe[:, None, :]
        denom = (ratio2 ** exponent).sum(axis=2)
        U = 1.0 / np.maximum(denom, EPS)
```

`ratio2[i, j, q]` is $d_{ij}^2/d_{iq}^2$; summing over $q$ and
inverting gives (2). The denominator is floored at `EPS` only where
distances are nonzero — points sitting exactly on a centre are handled
by the zero-distance branch below, which splits membership equally
among coincident centres instead of dividing by zero.

```python
        if has_zero.any():
            U[has_zero] = 0.0
            rows = np.nonzero(has_zero)[0]
            counts = zero[rows].sum(axis=1)
            U[rows[:, None], np.nonzero(zero[rows])[1]] = (
                1.0 / counts[:, None]
            ).ravel()
```

Centres are the $u^m$-weighted means:

```python
    def _centres(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        powered = weights ** self.m
        totals = np.maximum(powered.sum(axis=0), EPS)
        return (powered.T @ X) / totals[:, None]
```

Typicalities are (3), one line:

```python
    def _typicalities(self, d2: np.ndarray, eta: np.ndarray) -> np.ndarray:
        exponent = 1.0 / (self.m - 1.0)
        scale = np.maximum(eta, EPS)[None, :]
        return 1.0 / (1.0 + (d2 / scale) ** exponent)
```

## Complexity

Per iteration $O(nKd)$ for distances and centres, plus $O(nK^2)$ for
the vectorised membership ratios in `fcm`/`noise_clustering` as
written (an $n \times K \times K$ block). Gustafson–Kessel adds
$O(Kd^3)$ for the covariance inverses per iteration. Memory is
$O(nK)$ beyond the ratio block.

## Failure modes

1. **$m$ is a real modelling choice.** As $m \to 1^{+}$ memberships
   harden to k-means; as $m$ grows they wash out toward uniform and
   centres coincide. The defaults ($m=2$) are a convention, not a
   law; check the membership entropy on your data.
2. **Possibilistic collapse.** Without the FCM initialisation used
   here, PCM can grow coincident clusters (all centres on the densest
   region). The stated initialisation mitigates, not eliminates, this.
3. **Gustafson–Kessel singularities.** A cluster whose weighted
   covariance is near-singular gets a huge adapted distance scale;
   `reg_covar` floors the eigenvalues but a genuinely degenerate
   cluster (collinear points) still distorts its neighbours. Watch
   `covariances_` conditioning.
4. **Noise distance $\delta$ is a threshold in disguise.** Too small
   and genuine fringe points are labelled noise; too large and the
   noise cluster never wins. The demo's $\delta = 2.0$ separates
   outliers at distance $\ge 8$ from centres; real data needs the
   same separation argument made explicitly.

## Applications

- **Soft segmentation.** Image and medical segmentation where boundary
  pixels genuinely belong to two tissues; memberships are the output,
  not a nuisance.
- **Outlier-aware grouping.** `possibilistic` and `noise_clustering`
  keep far points from dragging centres while still clustering the
  bulk — the demo's three outliers barely move the inlier ARI.
- **Elliptical clusters.** `gustafson_kessel` where clusters are
  rotated ellipses of different orientations, the case Euclidean FCM
  systematically cuts across.

## References

- Bezdek, *Pattern Recognition with Fuzzy Objective Function
  Algorithms*, 1981, Plenum — FCM and the alternating optimisation.
- Dunn, *A Fuzzy Relative of the ISODATA Process and Its Use in
  Detecting Compact Well-Separated Clusters*, 1973, J. Cybernetics —
  the first fuzzy c-means.
- Krishnapuram & Keller, *A Possibilistic Approach to Clustering*,
  1993, IEEE Transactions on Fuzzy Systems — possibilistic c-means.
- Gustafson & Kessel, *Fuzzy Clustering with a Fuzzy Covariance
  Matrix*, 1979, IEEE CDC — adaptive-norm clustering.
- Dave, *Fuzzy Clustering with a Noise Cluster*, 1991, Pattern
  Recognition Letters — the noise cluster construction.
