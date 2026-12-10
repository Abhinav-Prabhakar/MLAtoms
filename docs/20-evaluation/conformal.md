# Conformal prediction

`conformal.py` · Evaluation · Tier 2 · 7 variants

## Intuition

Split conformal on the demo's heteroscedastic regression (noise scale
$0.25 + 0.25x$, plus a group shift of $0.5$) covers at `0.905` over 200
trials against a nominal `0.900`, with mean interval width `3.706`. Pooled
calibration is marginally honest and conditionally useless: the same
intervals cover group 0 at `0.998` and group 1 at `0.803`, while Mondrian
calibration puts both groups back at `0.906`/`0.912`. Adaptive and
conformalised-quantile intervals are both narrower on average (`2.898` and
`2.907`) because they spend width where the noise actually is: at $x = 2.9$
their widths are `5.60×` and `4.50×` those at $x = 0.1$.

The one idea is rank exchangeability. Hold out calibration points, score
how badly the model missed each one, and ask where a new point's score
would rank among them. If calibration and test points are exchangeable,
that rank is uniform, so returning the labels whose scores rank in the
top $1 - \alpha$ is a guarantee, not an estimate. Jackknife+ and CV+
buy back the wasted half of the data by calibrating on leave-one-out and
out-of-fold residuals; full conformal refits on each candidate label;
Mondrian calibrates inside each group; the last two variants change the
score so that one threshold works conditionally.

## Variants

| Variant | Calibration data | Score | Width behaviour |
|:--|:--|:--|:--|
| `split` | held-out half | $\lvert y - \hat\mu(x)\rvert$ | constant width |
| `full` | all data, refit per candidate | refit incl. $(x, y)$ | adapts, expensive |
| `jackknife_plus` | leave-one-out residuals | $\hat\mu_{-i}(x) \pm R_i$ | adapts |
| `cv_plus` | out-of-fold residuals | fold models $\pm R_i$ | adapts, $K$ fits |
| `mondrian` | held-out half, per group | abs. residual per group | per-group width |
| `adaptive` | held-out half | residual $/ \hat\sigma(x)$ | width $\propto \hat\sigma$ |
| `conformalized_quantile` | held-out | max miss to quantile edges | follows quantiles |

`split` is the default: one fit, one calibration pass, exact marginal
coverage. `jackknife_plus` and `cv_plus` matter when data are scarce
enough that spending 40% on calibration hurts the point model;
`cv_plus` trades a little exactness for $K$ fits instead of $n$.
`mondrian` is mandatory when a marginal guarantee hides a group that
never covers (the demo's `0.803`). `adaptive` is the right choice when
the noise scale varies smoothly with $x$ and a scale model estimates it
well. `conformalized_quantile` (CQR) is the most direct: fit the two
quantiles the answer needs, then let conformal repair whatever the
quantile fit got wrong. `full` is the reference construction the others
approximate; it is included because it is the definition, and it is
exact, but its `O(grid × test)` refits make it a small-data tool here.

## Derivation

### Split conformal and the rank argument

Fit $\hat\mu$ on a proper training set, compute nonconformity scores on
$n$ calibration points, and take the corrected empirical quantile

$$
s_i = \lvert y_i - \hat\mu(x_i)\rvert, \qquad
\hat q = \mathrm{Quantile}_{(1-\alpha)\lceil (n+1)/n \rceil}
\{s_1, \ldots, s_n\},
\qquad (1)$$
$$
C(x_{n+1}) = \bigl[\hat\mu(x_{n+1}) - \hat q,\;
\hat\mu(x_{n+1}) + \hat q\bigr].
\qquad (2)$$

Under exchangeability the test score $s_{n+1}$ is equally likely to take
any of the $n+1$ ranks among the pooled scores, so

$$
\mathbb{P}\bigl(y_{n+1} \in C(x_{n+1})\bigr)
= \mathbb{P}\bigl(\mathrm{rank}(s_{n+1}) \le \lceil (n+1)(1-\alpha) \rceil\bigr)
\ge 1 - \alpha,
\qquad (3)$$

which is (1)'s correction: $\lceil (n+1)(1-\alpha) \rceil$ rather than
$\lfloor n(1-\alpha) \rfloor$ is what turns an empirical quantile into a
guarantee (and costs nothing asymptotically).

### Jackknife+

Let $\hat\mu_{-i}$ be the fit without point $i$ and
$R_i = \lvert y_i - \hat\mu_{-i}(x_i) \rvert$. The interval is

$$
C^{jack}(x) = \Bigl[
\mathrm{Quantile}_{\alpha}\{\hat\mu_{-i}(x) - R_i\},\;
\mathrm{Quantile}_{1-\alpha}\{\hat\mu_{-i}(x) + R_i\}
\Bigr],
\qquad (4)$$

with the empirical quantiles over $i = 1, \ldots, n$ carrying the same
$(n+1)$ correction on each side. The worst-case guarantee is
$1 - 2\alpha$, not $1 - \alpha$; in practice it covers near nominal
(`0.912` in the demo at $\alpha = 0.1$, width `3.623` against split's
`3.706`). CV+ replaces leave-one-out fits by $K$ fold fits and scores
each point against the model that excluded its fold; the quantiles in
(4) are then over points, with the fold model of each point predicting
the test $x$.

### Mondrian (group-conditional) calibration

Repeat (1)–(3) inside each group $g$ separately:

$$
\hat q_g = \mathrm{Quantile}_{1-\alpha}
\{s_i : i \in \mathrm{calibration},\ g_i = g\},
\qquad
C(x) = \bigl[\hat\mu(x) - \hat q_g,\ \hat\mu(x) + \hat q_g\bigr]
\ \text{for } x \in g.
\qquad (5)$$

Exchangeability within each group gives $\mathbb{P}(y \in C(x) \mid g)
\ge 1 - \alpha$ per group — the demo's `0.906`/`0.912` against the pooled
`0.998`/`0.803`. Unseen groups fall back to the pooled quantile.

### Locally adaptive scores

Normalise by an estimated scale $\hat\sigma(x)$ fitted on out-of-fold
residuals of the proper training set, and calibrate the normalised score:

$$
s_i = \frac{\lvert y_i - \hat\mu(x_i)\rvert}{\hat\sigma(x_i)}, \qquad
C(x) = \bigl[\hat\mu(x) - \hat q\,\hat\sigma(x),\;
\hat\mu(x) + \hat q\,\hat\sigma(x)\bigr].
\qquad (6)$$

Marginal coverage is exact for *any* $\hat\sigma$ fitted independently of
the calibration set; a good $\hat\sigma$ only buys conditional coverage
and narrower average width where the noise is small (the `5.60×` width
ratio in the demo tracks the planted $\sigma(x)$ ratio of about `4.8×`
between $x = 2.9$ and $x = 0.1$, plus the group term).

### Conformalised quantile regression

Fit quantile regressors $\hat q_{\alpha/2}$ and $\hat q_{1-\alpha/2}$ on
the proper training set, score calibration points by

$$
E_i = \max\bigl(\hat q_{lo}(x_i) - y_i,\ y_i - \hat q_{hi}(x_i)\bigr),
\qquad
\hat Q = \mathrm{Quantile}_{1-\alpha}\{E_1, \ldots, E_n\},
\qquad (7)$$
$$
C(x) = \bigl[\hat q_{lo}(x) - \hat Q,\ \hat q_{hi}(x) + \hat Q\bigr],
\qquad (8)$$

with the $(n+1)$ correction on $\hat Q$. If the quantile fits are
perfect, $E_i \le 0$ typically and $\hat Q \approx 0$; the conformal step
only pays for the quantile fit's mistakes, which is why CQR keeps
conditional coverage when the noise shape — not just its scale — varies
with $x$ (demo width `2.907`, coverage `0.903`).

## Code walkthrough

The corrected quantile is three lines, and the `ceil((n+1)(1-alpha))`
index is the whole finite-sample guarantee:

```python
def _conformal_level(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1-alpha) quantile of calibration scores."""
    n = scores.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(scores)[k - 1])
```

Jackknife+ stores all leave-one-out coefficients, then reads quantiles
only at prediction time:

```python
        loo_pred = np.diag(_augment(X) @ coefs.T)
        self.resid_loo_ = np.abs(y - loo_pred)
```

`np.diag` picks out exactly the held-out predictions
$\hat\mu_{-i}(x_i)$ from the $n \times n$ matrix of every model on every
point — one matrix multiply instead of $n$ prediction calls. At predict
time the same trick transposes: each test point gets $n$ candidate
bounds $\hat\mu_{-i}(x) \pm R_i$, and `_indexed_quantile` takes the
$\alpha$ and $1-\alpha$ order statistics with the corrections in (4).

CV+ is the same skeleton with fold coefficients:

```python
        if self.variant == "cv_plus":
            fold_preds = _augment(X) @ self.fold_coefs_.T  # (n_test, K)
            preds = fold_preds[:, self.fold_id_].T         # (n, n_test)
```

Row $i$ of `preds` is the model that excluded point $i$'s fold,
evaluated at the test point — that alignment (point residuals from its
own excluding model) is what makes the CV+ quantiles valid.

Mondrian calibration is per-group score collection:

```python
        self.qhat_by_group_ = {
            g: _conformal_level(s, self.alpha)
            for g, s in scores_by_group.items()
        }
        self.qhat_ = _conformal_level(resid, self.alpha)
```

The pooled `qhat_` is only the fallback for groups unseen at fit time;
each known group uses the quantile of its own scores, which is (5).

The adaptive scale model is fitted on out-of-fold training residuals
(never on calibration residuals), then the normalised calibration
scores give one global $\hat q$:

```python
        sigma_cal = self._sigma(X[cal])
        resid = np.abs(y[cal] - _ridge_predict(X[cal], self.coef_))
        self.qhat_ = _conformal_level(resid / sigma_cal, self.alpha)
```

Fitting $\hat\sigma$ in-sample on the proper training set would shrink
it toward the points the base model already fits; out-of-fold residuals
keep the scale honest, and calibration then fixes the global level.

CQR's score is the worst of the two one-sided misses:

```python
            lo = _ridge_predict(X[cal], self.qlo_coef_)
            hi = _ridge_predict(X[cal], self.qhi_coef_)
            scores = np.maximum(lo - y[cal], y[cal] - hi)
            self.qhat_ = _conformal_level(scores, alpha)
```

A point inside $[\hat q_{lo}, \hat q_{hi}]$ scores non-positive and can
only shrink $\hat Q$; points outside pay their distance to the nearer
edge. That asymmetry is why (8) can narrow a good quantile fit instead
of only widening it.

Full conformal refits per candidate label and accepts the candidate
when its score sits inside the pooled corrected quantile:

```python
                coef = _ridge_fit(Xa, ya, self.ridge)
                scores = np.abs(ya - _ridge_predict(Xa, coef))
                thresh = np.sort(scores)[k - 1]
                if scores[-1] <= thresh:
                    accepted.append(cand)
```

`thresh` is the $k$-th smallest pooled score with
$k = \lceil (n+1)(1-\alpha) \rceil$; the accepted grid points form the
interval, so its endpoints are grid values (the demo's `full` width
`3.325` on 16 test points is grid-resolution limited).

## Complexity

Let $n$ be rows, $d$ features, $m$ test points, $G$ the full-conformal
grid, $K$ folds. Ridge fits cost $O(nd^2 + d^3)$ each.

| Variant | Fit | Predict interval | Memory |
|:--|:--|:--|:--|
| `split`, `mondrian`, `adaptive` | $O(1)$ fits (adaptive: $K$) | $O(md)$ | $O(d)$ |
| `full` | $O(1)$ fit | $O(Gm(nd^2))$ refits | $O(nd)$ stored data |
| `jackknife_plus` | $n$ fits | $O(mnd)$ | $O(nd)$ LOO coefficients |
| `cv_plus` | $K$ fits | $O(mnd)$ | $O(Kd + n)$ |
| `conformalized_quantile` | 3 quantile fits | $O(md)$ | $O(d)$ |

Quantile fits use Nelder-Mead on the pinball loss (about 900 iterations
of $O(nd)$ work here) — cheap for the demo's $d = 1$, the obvious place
to upgrade the base learner at larger $d$.

## Failure modes

1. **Exchangeability fails.** Time drift, covariate shift, sorted or
   grouped data, and test points drawn differently from calibration all
   break the rank argument in (3) silently: coverage degrades with no
   warning in the output. Reweighting (weighted conformal) or
   recalibration on recent data is the repair; no variant here does it.
2. **Calibration data leak into the fit.** Scoring points the base model
   trained on underestimates residuals and shrinks intervals. Split,
   adaptive and CQR all keep calibration disjoint from every fitted
   component (including $\hat\sigma$ and the quantile fits); `full`
   refits including the candidate label precisely to avoid this.
3. **Too few calibration points.** With $n_{cal} = 19$ and
   $\alpha = 0.1$ the corrected quantile is already the maximum score;
   below $n_{cal} < 1/\alpha$ granularity dominates and intervals are
   either maximally wide or (if the correction is dropped) invalid.
   Jackknife+/CV+ exist for exactly this regime.
4. **Marginal is not conditional.** Split conformal guarantees (3) on
   average over $x$; the demo's pooled `0.803` on the noisy group is the
   failure. Mondrian fixes known groups; adaptive/CQR fix smooth
   heteroscedasticity; nothing here guarantees coverage at a point.
5. **Small groups in Mondrian.** Per-group coverage needs per-group
   calibration points; a group with 6 calibration rows gets the maximum
   score as its quantile. The demo asserts the pooled fallback only for
   unseen groups.
6. **Jackknife+ worst case is $1 - 2\alpha$.** The $1 - \alpha$
   behaviour in the demo (`0.912`) is typical, not guaranteed; unstable
   learners (trees, feature selection) can approach the worst case.
7. **Quantile crossing and extrapolation (CQR).** Independently fitted
   $\hat q_{lo}, \hat q_{hi}$ can cross outside the data range; the
   implementation orders the endpoints, but a badly extrapolating
   quantile fit produces widening that calibration cannot fully repair
   far from the data.
8. **Grid artefacts in `full`.** Endpoints are candidate-grid values;
   a coarse grid under- or over-states width by up to one grid step,
   and labels outside the expanded grid are truncated silently (the
   fallback interval is then used).

## Applications

- **Prediction intervals with a guarantee.** Any regressor gains
  finite-sample marginal coverage with no noise assumption — the default
  interval for deployment gates and risk limits.
- **Scarce-data regression.** Jackknife+/CV+ when a calibration split
  would starve the fit (small clinical or engineering datasets).
- **Heteroscedastic targets.** Adaptive and CQR intervals when error
  grows with the level (volatility, dose, volume): width belongs where
  the noise is.
- **Group-conditional reporting.** Mondrian when regulators or customers
  need coverage per segment, not just on average.
- **Model-agnostic wrapping.** The score/calibrate split wraps any
  fit/predict pair; swapping ridge for a forest changes nothing above.

## References

- Vovk, Gammerman and Shafer, *Algorithmic Learning in a Random World*,
  2005 — the conformal framework, full/transductive construction and
  Mondrian taxonomy.
- Lei, Robins, Wasserman, Infanger and Kamisetty, *Distribution-Free
  Predictive Inference for Regression*, 2018, Journal of the American
  Statistical Association — split conformal with the finite-sample
  correction in (1).
- Barber, Candès, Ramdas and Tibshirani, *Predictive Inference with the
  Jackknife+*, 2021, Annals of Statistics — equation (4) and the
  $1 - 2\alpha$ worst-case bound; CV+ is defined there too.
- Romano, Patterson and Candès, *Conformalized Quantile Regression*,
  2019, NeurIPS — equations (7)–(8).
- Lei and Wasserman, *Distribution-Free Prediction Bands for
  Non-Parametric Regression*, 2014, Journal of the Royal Statistical
  Society B — the locally adaptive/normalised score behind (6).
- Tibshirani, Foygel Barber, Candès and Ramdas, *Conformal Prediction
  and Conditional Coverage*, 2019, Journal of the Royal Statistical
  Society B — why marginal coverage is not conditional coverage
  (failure mode 4).
