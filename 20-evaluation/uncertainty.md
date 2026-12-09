# Uncertainty estimation

`uncertainty.py` · Evaluation · Tier 2 · 6 variants

## Intuition

On $y = \sin(1.5x) + (0.15 + 0.15\lvert x\rvert)\varepsilon$ with 180
training rows, every variant fits in-distribution about equally well
(RMSE `0.323`–`0.361`, except the linear quantile model at `0.523`) and
puts roughly 90% of test points inside a 90% interval (`0.867`–`0.938`
across variants). They separate out of distribution: at $x \in [3, 4.5]$
the mean epistemic standard deviation is `0.832` for MC dropout, `0.605`
for deep ensembles, `0.737` for the GP (saturating at the prior standard
deviation `0.801` by $\lvert x\rvert = 8$), `2.134` for evidential, and
effectively `0` for quantile regression by construction, while SWAG's
diagonal approximation reports only `0.047`.

The organising split is between uncertainty about the *function*
(epistemic: reducible with data, large where data are absent) and
uncertainty in the *observation* (aleatoric: irreducible noise).
Deep ensembles read epistemic uncertainty as disagreement between
independently trained models; MC dropout and SWAG read it as
disagreement inside one model's approximate posterior; the GP computes
it exactly for its prior; evidential regression stores it in a
pseudo-count; quantile regression refuses the question and reports only
the noise width. The demo's ensemble check is the practical one: test
points in the high-uncertainty half have MAE `0.291` against the
low-uncertainty half's `0.224`, so the ranking carries signal a point
prediction cannot.

## Variants

| Variant | Epistemic source | Aleatoric source |
|:--|:--|:--|
| `mc_dropout` | spread over dropout masks | train residual sd |
| `deep_ensembles` | spread over members | train residual sd |
| `quantile_regression` | none (reported as 0) | (q90 − q10) / 2.563 |
| `evidential` | $\beta / (\nu(\alpha-1))$ | $\beta / (\alpha-1)$ |
| `gaussian_process` | GP latent posterior variance | fitted noise variance |
| `swag` | spread over sampled weights | train residual sd |

Pick by what you will do with the number. `deep_ensembles` is the
strong default for neural point models. `gaussian_process` is exact
and the right tool for $n$ up to a few hundred, where its OOD growth is
a theorem rather than an empirical hope. `evidential` gives a closed-form
split from a single forward pass at prediction time, in exchange for a
fragile training objective. `mc_dropout` costs nothing at training
retrofit time but its spread is a knob (the dropout rate), not a
calibration. `quantile_regression` answers "how wide is the noise" and
must not be quoted as epistemic uncertainty. `swag` is the cheap
posterior lid on an existing SGD run.

## Derivation

Write the predictive variance as a sum (the law of total variance over
the posterior over functions):

$$
\mathrm{Var}(y \mid x, \mathcal{D}) =
\underbrace{\mathbb{E}_{\theta}\bigl[\mathrm{Var}(y \mid x, \theta)
\bigr]}_{\text{aleatoric}}
+
\underbrace{\mathrm{Var}_{\theta}\bigl(\mathbb{E}[y \mid x, \theta]
\bigr)}_{\text{epistemic}},
\qquad (1)$$

and every variant below is a different way to evaluate the second term,
with the first term usually a fitted noise scale.

**MC dropout.** Training with dropout and leaving it on at prediction
time samples masks $m_t$ from the variational distribution; the
predictive mean and variance over $T$ passes are

$$
\hat\mu(x) = \frac{1}{T}\sum_{t=1}^{T} f_{m_t}(x), \qquad
\hat\sigma_{epi}^2(x) = \frac{1}{T}\sum_{t=1}^{T}
\bigl(f_{m_t}(x) - \hat\mu(x)\bigr)^2.
\qquad (2)$$

**Deep ensembles.** The same two sample moments over $M$ independently
initialised (here also bootstrap-resampled) members replace the masks:

$$
\hat\mu(x) = \frac{1}{M}\sum_{j=1}^{M} f_j(x), \qquad
\hat\sigma_{epi}^2(x) = \frac{1}{M}\sum_{j=1}^{M}
\bigl(f_j(x) - \hat\mu(x)\bigr)^2.
\qquad (3)$$

**Quantile regression.** Fit $\hat q_\tau$ by minimising the pinball loss

$$
\rho_\tau(y - q) = (y - q)\bigl(\tau - \mathbf{1}[y < q]\bigr),
\qquad (4)$$

and read a Gaussian-equivalent scale off the interquantile width, since
for a normal $q_{0.9} - q_{0.1} = 2 \times 1.2816\,\sigma$:

$$
\sigma_{alea}(x) \approx \frac{\hat q_{0.9}(x) - \hat q_{0.1}(x)}{2.5631}.
\qquad (5)$$

**Evidential regression.** Place a Normal-Inverse-Gamma prior over
$(\mu, \sigma^2)$ with parameters $(\gamma, \nu, \alpha, \beta)$ emitted
by the network. Marginalising gives a Student-t predictive with

$$
\mathrm{Var}_{alea} = \frac{\beta}{\alpha - 1}, \qquad
\mathrm{Var}_{epi} = \frac{\beta}{\nu(\alpha - 1)}, \qquad
\mathrm{Var}_{total} = \frac{\beta}{\alpha - 1}
\left(1 + \frac{1}{\nu}\right),
\qquad (6)$$

valid for $\alpha > 1$; the implementation floors $\nu$ at 1 via
$\nu = 1 + e^{(\cdot)}$ because an unfloored head drives
$\nu \to 0$ and explodes the epistemic term (failure mode 3).

**Gaussian process.** With kernel $K$ over training inputs and noise
variance $\sigma_n^2$, the latent posterior at a test point is Gaussian
with

$$
\mu_*(x) = k_*^{\top}(K + \sigma_n^2 I)^{-1} y, \qquad
v_*(x) = k(x, x) - k_*^{\top}(K + \sigma_n^2 I)^{-1} k_*,
\qquad (7)$$

$\mu_*$ is the mean, $v_*$ the epistemic variance, $\sigma_n^2$ the
aleatoric part; the length scale and noise are chosen by marginal
likelihood over a small grid. Far from the data $k_* \to 0$, so
$v_* \to k(x, x)$ — the demo's `0.801` by construction.

**SWAG.** Collecting SGD iterates $\theta_1, \ldots, \theta_S$ along a
constant-learning-rate phase fits a Gaussian to the trajectory,

$$
\bar\theta = \frac{1}{S}\sum_{s=1}^{S} \theta_s, \qquad
\hat\Sigma = \frac{1}{S}\sum_{s=1}^{S}
(\theta_s - \bar\theta)(\theta_s - \bar\theta)^{\top}
\quad\text{(diagonal here)},
\qquad (8)$$

and predictive spread is the variance over samples
$\theta \sim \mathcal{N}(\bar\theta, \hat\Sigma)$. The original SWAG
uses a low-rank-plus-diagonal covariance; this implementation keeps the
diagonal only, which understates correlated weight directions and shows
up in the demo as the smallest epistemic numbers of any variant
(`0.011` in distribution).

## Code walkthrough

MC dropout differs from a plain net only at prediction: the same mask
mechanism used in training is reapplied per sample.

```python
        if self.variant == "mc_dropout":
            params = self.params_list_[0]
            preds = np.stack(
                [
                    _mlp_forward(params, Xs, rng, self.dropout)[0]
                    for _ in range(self.mc_samples)
                ]
            )
```

Each `_mlp_forward` call with a dropout rate draws a fresh mask and
applies inverted-dropout scaling, so `preds` is a sample from (2) and
its standard deviation is the epistemic term. The RNG is seeded from
`seed + 7919`, so repeated `predict` calls return identical spreads —
a requirement, since an unseeded sampler would make the *reported*
uncertainty itself noisy run to run.

Deep ensembles train members on bootstrap rows with independent
initialisation:

```python
            idx = child.integers(0, n, n) if self.bootstrap else np.arange(n)
            params = _mlp_init(child, Xs.shape[1], self.hidden)
            params = _adam_train(
                params, Xs[idx], ys[idx], child, self.iters, self.lr
            )
```

The child RNG streams fold initialisation, resampling and training
randomness together: members differ in all three, which is what makes
their disagreement (3) a usable epistemic estimate rather than shared
bias. Passing `bootstrap=False` keeps the initialisation diversity and
drops the resampling diversity.

SWAG continues training with plain SGD and snapshots the weights:

```python
            if t >= sgd_iters // 2 and t % 5 == 0:
                snapshots.append(_copy_params(params))
```

Snapshots are copied (not referenced — `_copy_params` is a deep copy,
because the next SGD step mutates the arrays in place). The second half
of the SGD phase is used so the trajectory has settled into the basin;
the step size must be large enough that the iterates actually move, or
the fitted variance is exactly zero and the variant silently degenerates
to a point network.

The evidential head is trained on the marginal Student-t NLL. The
gradient block is the derivation's core:

```python
            D = np.column_stack(
                [
                    d_mu,
                    d_nu * (nu - 1.0),
                    d_alpha * (alpha - 1.0),
                    d_beta * beta,
                ]
            ) / n
```

`D` holds derivatives with respect to the raw outputs
$[\mu, \log(\nu - 1), \log(\alpha - 1), \log\beta]$; the factors
$\nu - 1$ and $\alpha - 1$ are the chain rule through the exponential
parameterisations, and dividing by $n$ makes the gradient a mean, so
the Adam step size is independent of dataset size.

The GP picks hyperparameters by exact marginal likelihood, requiring a
Cholesky factor per grid point:

```python
                alpha_vec = np.linalg.solve(
                    L.T, np.linalg.solve(L, ys)
                )
                ll = -0.5 * float(ys @ alpha_vec) - float(
                    np.sum(np.log(np.diag(L)))
                )
```

Two triangular solves give the posterior weights; the log-determinant
comes from the Cholesky diagonal as $2\sum_i \log L_{ii}$, so $\sum_i
\log L_{ii}$ is its half — exactly the penalty term in (7)'s marginal
likelihood. Failed Cholesky factors are skipped, not fatal.

All variants funnel into one variance sum:

```python
        total = np.sqrt(epi**2 + alea**2)
        return {
            "mean": mean,
            "epistemic": epi,
            "aleatoric": alea,
            "total": total,
```

`decompose` always returns standard deviations, with variances under
`epistemic_var`/`aleatoric_var`; `predict` is the two-tuple projection.
For the MLP variants the aleatoric term is a single homoscedastic
residual scale (failure mode 4) — the split is still returned, but the
aleatoric part does not vary with $x$.

## Complexity

Let $n$ rows, $d$ inputs, $h$ hidden units, $T$ iterations, $M$ members
or samples, $G$ grid points.

| Variant | Fit | Predict | Memory |
|:--|:--|:--|:--|
| `mc_dropout` | $O(T \cdot ndh)$ | $O(T_{mc} \cdot dh)$ per row | $O(dh)$ |
| `deep_ensembles` | $O(M \cdot T \cdot ndh)$ | $O(Mdh)$ per row | $O(Mdh)$ |
| `quantile_regression` | 3 simplex fits, $O(G \cdot nd)$ | $O(nd)$ | $O(d)$ |
| `evidential` | $O(T \cdot ndh)$, $h \times 4$ head | $O(dh)$ per row | $O(dh)$ |
| `gaussian_process` | $O(G \cdot n^3)$ exact | $O(n^2)$ per row | $O(n^2)$ |
| `swag` | $O(T \cdot ndh)$ | $O(T_{mc} \cdot dh)$ per row | $O(dh)$ |

The GP's cap of 800 rows in code is the $O(n^3)$ wall made explicit.

## Failure modes

1. **Ensemble members can agree and be wrong.** Deep ensembles measure
   disagreement among models trained the same way; under distribution
   shift they extrapolate together (here the OOD epistemic `0.605` is
   still far below the evidential `2.134`). Diversity of architecture
   or data view, not just seed, is what buys honest OOD spread.
2. **MC dropout's spread is a prior choice.** The dropout rate sets the
   variational family; $p = 0.2$ here is arbitrary. Too small and the
   epistemic term vanishes in distribution (`0.185` mean sd is already
   mostly the mask noise), too large and accuracy pays.
3. **Evidential heads explode at the boundary.** As
   $\alpha \to 1^+$ the aleatoric variance $\beta/(\alpha - 1) \to
   \infty$ and the Student-t predictive becomes extremely heavy-tailed;
   as $\nu \to 0$ the epistemic term diverges. The $\nu \ge 1$ floor
   here contains the second; the first is contained only by the
   evidence regulariser and early stopping. Audit fitted $\alpha$
   before trusting the split.
4. **Homoscedastic aleatoric terms.** The three MLP variants report one
   residual scale for every $x$. On the demo's heteroscedastic noise
   that misallocates width: intervals are too wide where noise is low
   and too narrow where it is high, even though the epistemic ranking
   still works. A variance head (or quantile/GP variants) is the fix.
5. **Quantile epistemic is silently zero.** `quantile_regression`
   reports `epistemic = 0`; a consumer who reads `total` as epistemic
   out of distribution gets a width that grows only because the fitted
   quantile slopes extrapolate, not because the model knows it is lost.
6. **GP kernel misspecification.** An RBF GP's variance saturates at
   the prior away from data (good) but inside the data hull it is only
   as honest as the kernel: a periodic truth under an RBF kernel gets
   confident wrong bumps between observations.
7. **SWAG diagonal collapse.** Keeping only $\mathrm{diag}(\hat\Sigma)$
   discards the correlations that make sampled functions vary coherently;
   the demo's `0.011`/`0.047` epistemic means are an understatement, not
   a measurement. The SGD step must also be large enough to move —
   frozen snapshots give a silent zero.
8. **Interval calibration is not automatic.** The demo's 90% intervals
   use mean $\pm 1.645\,\hat\sigma_{total}$; for the evidential
   Student-t that Gaussian multiplier undercovers the tails (`0.867`
   observed). Recalibrate the multiplier on held-out data, or use the
   predictive quantiles directly.

## Applications

- **Active learning / selective labelling.** Query points with high
  epistemic uncertainty; ignore points whose uncertainty is aleatoric.
- **OOD and drift alarms.** Epistemic spread on live traffic is a
  cheap distribution-shift signal (ensembles and GP especially).
- **Risk-aware deployment.** Abstain or route to a human when total
  uncertainty crosses a cost-derived threshold.
- **Bayesian optimisation adjacent tasks.** GP posterior variance is
  the acquisition input; ensembles serve when a GP no longer fits.
- **Model comparison.** Mean epistemic error on a test set separates
  "needs more data" from "needs a better model class".

## References

- Gal and Ghahramani, *Dropout as a Bayesian Approximation: Representing
  Model Uncertainty in Deep Learning*, 2016, ICML — equation (2).
- Lakshminarayanan, Pritzel and Blundell, *Simple and Scalable Predictive
  Uncertainty Estimation using Deep Ensembles*, 2017, NeurIPS —
  equation (3).
- Kendall and Gal, *What Uncertainties Do We Need in Bayesian Deep
  Learning for Computer Vision?*, 2018, NeurIPS — the epistemic/
  aleatoric split in (1) and its pitfalls.
- Amini, Schwarting, Soleimany and Rus, *Deep Evidential Regression*,
  2020, NeurIPS — the Normal-Inverse-Gamma head and equation (6).
- Rasmussen and Williams, *Gaussian Processes for Machine Learning*,
  2006, MIT Press — equation (7) and marginal-likelihood selection.
- Maddox, Izmailov, Garipov, Vetrov and Wilson, *A Simple Baseline for
  Bayesian Uncertainty via Parameter Space Noise*, 2019, NeurIPS —
  SWAG and equation (8).
- Malinin and Gales, *Predictive Uncertainty Estimation via Prior
  Networks*, 2018, NeurIPS — the wider evidential family this atom's
  head sits in.
