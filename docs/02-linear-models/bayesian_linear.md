# Bayesian linear regression — conjugate, ARD, spike-slab

`bayesian_linear.py` · Linear models · Tier 2 · 7 variants

With truth $\beta = (3, -2, 0, 0, 1, 0)$, noise sd 0.5 and
$n = 200$, the conjugate posterior mean equals the ridge solution
to $2.2 \times 10^{-16}$; evidence-based fits recover
$\hat\sigma = 0.513$ and every coefficient within 0.035; ARD sends
the true-zero precisions to $10^{12}$ against at most 0.966 for the
signals; and 90% predictive intervals cover fresh data at 0.905.

| Variant | Demo result |
|:--|:--|
| `conjugate` | posterior mean $=$ ridge, diff $2.2\text{e-}16$ |
| `bayesian_ridge` | max coef error 0.035, $\hat\sigma$ 0.513 |
| `ards` | zero-coef precisions $10^{12}$, signals ≤ 0.966 |
| `empirical_bayes` | same optimum as ridge evidence path |
| `predictive` | 90% coverage 0.905 on 2000 fresh points |
| `spike_slab` | PIPs 1, 1, 0.013, 0.012, 1, 0.013 |
| `horseshoe` | coefs within 0.035; global scale 0.860 |

## Intuition

### Ridge is a posterior mean wearing a disguise

Put a Gaussian prior $w \sim N(0, \alpha^{-1} I)$ on slopes and
Gaussian noise on $y$, and the posterior is Gaussian whose mean is
exactly the ridge solution with penalty $\sigma^2 \alpha$. The
Bayesian layer adds three things ridge lacks: a posterior
covariance (hence predictive intervals), a way to learn $\alpha$
and $\sigma$ from the data, and priors that can switch individual
slopes off.

### Sparsity from priors, not penalties

ARD gives each slope its own precision and lets evidence drive
irrelevant ones to infinity. Spike-and-slab mixes a point mass at
zero with a wide slab and reports inclusion probabilities.
Horseshoe shrinks through heavy-tailed local scales. All three
say "most coefficients are nothing, a few are large", but they
disagree about how hard to assert it.

## Variants

| Variant | Mechanism |
|:--|:--|
| `conjugate` | fixed $\alpha$, $\sigma$; closed-form posterior |
| `bayesian_ridge` | MacKay evidence updates for $\alpha$, $\sigma^2$ |
| `ards` | per-coefficient precisions by evidence |
| `empirical_bayes` | grid search on marginal likelihood |
| `predictive` | conjugate fit read as predictive law |
| `spike_slab` | exact enumeration of all $2^d$ models |
| `horseshoe` | Gibbs sampling at known $\sigma$ |

The intercept is handled by centring $X$ and $y$, so priors act on
slopes only. `spike_slab` refuses $d > 16$ because exact
enumeration is $2^d$ work; `horseshoe` treats $\sigma$ as known.

## Derivation

### Conjugate posterior

With $w \sim N(0, A^{-1})$, $A = \mathrm{diag}(\alpha_j)$, and
$y \mid w \sim N(Xw, \sigma^2 I)$ on centred data,

$$
\Sigma = \left(\frac{X^{\mathrm{T}}X}{\sigma^2} + A\right)^{-1},
\qquad
\mu = \Sigma \frac{X^{\mathrm{T}}y}{\sigma^2},
\qquad (1)$$

and $\mu$ is the ridge solution with penalty matrix $\sigma^2 A$.
The demo's $\alpha = 4$, $\sigma = 0.5$ gives
$\lambda = \sigma^2\alpha = 1$ and agreement to $2.2 \times 10^{-16}$.

### Evidence updates

MacKay's fixed-point updates use the effective number of
well-determined parameters $\gamma = \sum_j (1 - \alpha\Sigma_{jj})$:

$$
\alpha \leftarrow \frac{\gamma}{\mu^{\mathrm{T}}\mu},
\qquad
\sigma^2 \leftarrow
\frac{\|y - X\mu\|^2}{n - \gamma},
\qquad (2)$$

iterated to convergence (`bayesian_ridge`, shared $\alpha$). ARD
applies the same update per coefficient,
$\alpha_j \leftarrow (1 - \alpha_j\Sigma_{jj})/\mu_j^2$, which is
why a slope the data do not need acquires precision $10^{12}$ —
the update's fixed point at $\mu_j = 0$.

### Empirical Bayes by grid

`empirical_bayes` maximises the same marginal likelihood directly:
in the eigenbasis of $X^{\mathrm{T}}X$ the log-evidence is a sum
over eigenvalues, so a shrinking 21-by-21 grid over
$(\log\alpha, \log\sigma^2)$ costs almost nothing per evaluation.
It lands on the same optimum as the iterative path
($\alpha = 0.429$, $\hat\sigma = 0.513$ in the demo).

### Predictive distribution

For a new $x$,

$$
y_{\mathrm{new}} \sim N\left(x^{\mathrm{T}}\mu,\;
\sigma^2 + x^{\mathrm{T}}\Sigma x\right),
\qquad (3)$$

so interval width grows away from the centre of the design. The
demo's mean predictive sd is 0.508 — mostly noise, slightly more
than $\sigma = 0.5$ — and coverage is 0.905 at nominal 90%.

### Spike and slab

Each slope is in with prior probability $\pi$ and drawn from
$N(0, \tau^2)$ if in, exactly 0 if out. Enumerating all $2^d$
models gives posterior model probabilities from marginal
likelihoods; inclusion probabilities sum them. The demo's PIPs are
essentially 1 for the three true signals and at most 0.013 for the
zeros, and the posterior mean is the probability-weighted average
of model means, which is why its max error is also 0.035. The
mixture covariance used for predictions is the exact mixture
second moment minus the outer product of the mean.

### Horseshoe Gibbs

Local scales $\lambda_j$ and global $\tau$ are half-Cauchy in the
original formulation; here the Makalic-Schmidt auxiliary
inverse-gamma representation makes every conditional conjugate, so
Gibbs sampling is a sequence of Gaussian and gamma draws at fixed
$\sigma$. The demo recovers $(3.013, -1.965, 1.017)$ for the three
signals and shrinks the zeros to within 0.011, with posterior mean
global scale 0.860. It is the only sampled (hence seed-dependent)
variant; assertions on it use loose tolerances deliberately.

## Code walkthrough

The shared posterior is equation (1):

```python
        A = (Xc.T @ Xc) / sigma2 + np.diag(np.asarray(prec, dtype=float))
        cov = np.linalg.inv(A)
        mean = cov @ (Xc.T @ yc) / sigma2
```

One evidence update is equation (2):

```python
            gamma = float(np.sum(1.0 - alpha * np.diag(cov)))
            gamma = float(np.clip(gamma, 0.0, n))
            denom = float(mean @ mean)
            alpha_new = gamma / denom if denom > 0 else 1e12
```

Spike-slab scores every model by its log marginal likelihood:

```python
            log_prior = k * np.log(pi) + (d - k) * np.log1p(-pi)
```

and averages with posterior weights to get PIPs:

```python
        pip = np.zeros(d)
        for mask in range(1 << d):
            if weights[mask] > 0:
                for j in range(d):
                    if mask >> j & 1:
                        pip[j] += weights[mask]
```

A horseshoe sweep draws $w$ from its Gaussian conditional:

```python
            w = mean + L @ rng.normal(size=d)
            scale_lam = 1.0 / nu + w**2 / (2.0 * tau2)
            lam2 = scale_lam / rng.gamma(1.0, size=d)
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `conjugate` / `predictive` | $O(nd^2 + d^3)$ | $O(d^2)$ |
| `bayesian_ridge` / `ards` | $O(\text{iter} \cdot d^3)$ | $O(d^2)$ |
| `empirical_bayes` | $O(nd^2 + \text{grid} \cdot d)$ | $O(d^2)$ |
| `spike_slab` | $O(2^d d^3)$, $d \le 16$ | $O(2^d d^2)$ |
| `horseshoe` | $O(\text{samples} \cdot d^3)$ | $O(\text{samples} \cdot d)$ |

## Failure modes

1. **Centring hides the intercept prior.** Slopes are shrunk
   toward zero; the intercept is not shrunk at all. With shifted
   features that asymmetry matters and is undocumented behaviour
   if you forget it.
2. **ARD precisions run away.** $10^{12}$ is a clip, not a belief.
   Worse, evidence updates can prune a real but correlated slope
   early and never readmit it.
3. **Enumeration caps width.** `spike_slab` refuses $d > 16$
   outright. Wider problems need a Gibbs sampler over inclusion
   indicators, which this file does not provide.
4. **$\sigma$ is known where it matters most.** Horseshoe and
   spike-slab take `sigma` as given; feeding the wrong value
   rescales every shrinkage decision downstream. Evidence variants
   estimate it, the samplers do not.
5. **MCMC noise is real.** Horseshoe means carry Monte Carlo error
   of order the posterior sd over root samples; the demo's loose
   assertions are the honest response, not tighter ones.

## Applications

Uncertainty-aware regression for calibration and experimental
design, variable selection with inclusion probabilities instead of
a single chosen model, genomics-style many-weak-signals problems
(horseshoe), and any setting where "the coefficient is probably
zero" is a finding worth reporting.

## References

- MacKay (1992), *Bayesian Interpolation*. Neural Computation.
- Bishop (2006), *Pattern Recognition and Machine Learning*,
  Springer, chapter 3.
- Faul and Tipping (2002), *Automatic Relevance Determination
  a la Bayesian*. In Machine Learning Summer School.
- Mitchell and Beauchamp (1988), *Bayesian Statistics in
  Econometrics*. Wiley.
- Carvalho, Polson and Scott (2010), *The Horseshoe Estimator
  for Sparse Signals*. Biometrika.
- Makalic and Schmidt (2015), *A Simple Sampler for the
  Horseshoe Estimator*. The American Statistician.
