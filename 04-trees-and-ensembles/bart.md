# BART — Bayesian additive regression trees by MCMC backfitting

On the demo's additive truth $f(x) = \sin(1.5 x_0) + 0.5 x_1^2 - x_2$ with
two noise features ($n = 200$, noise sd 0.3), standard `bart` reaches
RMSE 0.518 against the truth (zero-predictor baseline 1.679) and test $R^2$
0.831 after burn-in 60 + keep 90 with $m = 20$ trees; `sparse_bart` reaches
0.514 / 0.853 and spreads posterior inclusion probability 0.18–0.25 over the
three signal features against 0.11–0.24 for noise; `xbart` reaches
0.312 / 0.920 in a fraction of the sweeps. On binary data generated from a
logistic truth, `pbart` and `lbart` (longer chains: burn-in 120 + keep 180)
reach test accuracies 0.767 and 0.770. The demo deliberately runs short
chains — these are teaching-scale numbers, stated as such. Figures are from
the seeded demo in `bart.py`.

## Intuition

BART puts a prior on trees and samples from the posterior instead of
optimising. The sum of $m$ small trees is regularised by the prior itself:
deep trees are improbable, leaf values are shrunk toward zero, and the
posterior mean over MCMC samples averages away the greediness of any single
tree. Sampling is by backfitting — update one tree against the partial
residual of all the others, Gibson-style — with Metropolis grow/prune/change
moves on tree structure. Leaf values are integrated out of the acceptance
ratio (marginal likelihood), then drawn from their conjugate posterior, which
is what makes the chain mix at all at demo scale. `xbart` replaces the
Metropolis structure steps with a greedy grow-from-the-root rebuild scored by
the same integrated likelihood.

## Variants

| Variant | Likelihood / structure rule | Pick it when |
|:--|:--|:--|
| `bart` | Gaussian on standardised $y$; Gibbs $\sigma^2$ | The default regression model with uncertainty |
| `pbart` | Probit with Albert–Chib truncated-normal latents, $\sigma \equiv 1$ | Binary outcomes, probit link |
| `lbart` | Logit with logistic latents drawn by exact inverse CDF, $\sigma^2 = \pi^2/3$ fixed | Binary outcomes, logit link |
| `xbart` | Greedy marginal-likelihood grow-from-root rebuild, accepted by construction | You need BART-flavoured fits fast, at demo scale |
| `sparse_bart` | Dirichlet prior over per-variable inclusion probabilities, updated from split counts each sweep | Most features are noise and you want posterior inclusion probabilities |

This is a faithful teaching implementation with two stated simplifications:
XBART-lite accepts greedy grows by construction rather than running the full
Metropolis-within-rebuild sampler, and LBART fixes the latent variance at
$\pi^2/3$ (the variance of the standard logistic) instead of a Pólya–Gamma
augmentation. Chains in the demo are short by design; production mixing
needs far more sweeps.

## Derivation

The model is $y = \sum_{j=1}^{m} g(x; T_j, M_j) + \varepsilon$,
$\varepsilon \sim \mathcal{N}(0, \sigma^2)$, with tree prior

$$
P(\text{split at depth } h) = \alpha (1 + h)^{-\beta}, \qquad (1)$$

($\alpha = 0.95$, $\beta = 2$ by default) and leaf values
$\mu \sim \mathcal{N}(0, \sigma_\mu^2)$ with
$\sigma_\mu = 0.5 / (k\sqrt{m})$ on standardised $y$ ($k = 2$),
$1/\sqrt{m}$ for `pbart`, $1.5/\sqrt{m}$ for `lbart`. Integrating a leaf's
value out of the likelihood for residuals $r_i$ in the leaf gives the
marginal likelihood used in every Metropolis ratio,

$$
p(r \mid \sigma^2, \tau^2) = \prod_{\text{leaves } \ell} \mathcal{N}\!\left(r_\ell;\, 0,\, \sigma^2 I + \tau^2 \mathbf{1}\mathbf{1}^{\top}\right), \qquad (2)$$

evaluated per leaf through sufficient statistics $n, s_1 = \sum r_i$,
$s_2 = \sum r_i^2$ (see the walkthrough). The Metropolis acceptance for a
proposed tree $T'$ against current $T$ on partial residual $r$ is

$$
\log \alpha_{\mathrm{MH}} = \log p(r \mid T') - \log p(r \mid T) + \log P(T') - \log P(T) + \log \frac{q(T \mid T')}{q(T' \mid T)}, \qquad (3)$$

with grow/prune/change proposals drawn from the current $q$ (feature
probabilities, valid thresholds, move counts) and the reverse-$q$ ratio
computed from the same bookkeeping. Given accepted structure, leaf values
draw from their conjugate posterior

$$
\mu_\ell \mid r \sim \mathcal{N}\!\left( \frac{\tau^2 s_1}{\sigma^2 + n\tau^2},\, \frac{\tau^2 \sigma^2}{\sigma^2 + n\tau^2} \right), \qquad (4)$$

and $\sigma^2$ draws from its inverse-gamma full conditional with prior
degrees of freedom $\nu$ = `sigma_df` calibrated to a pilot ridge residual
variance. `pbart` augments with latents $z_i \sim \mathcal{N}(f(x_i), 1)$
truncated to the observed class (rejection-sampled truncated normals);
`lbart` draws $z_i = f(x_i) + \text{logistic noise}$ by exact inverse CDF on
the truncated unit interval, with $\sigma^2 = \pi^2/3$ fixed.

## Code walkthrough

The marginal likelihood (2) is one helper over sufficient statistics — this
is the function every acceptance ratio in the file calls:

```python
def _log_marginal_leaf(resid, sigma2, tau2):
    """Log marginal likelihood of one leaf with N(0, tau2) leaf prior."""
    n = resid.size
    if n == 0:
        return 0.0
    s1 = float(resid.sum())
    s2 = float((resid * resid).sum())
```

```python
    quad = s2 / sigma2 - tau2 * s1 * s1 / (sigma2 * (sigma2 + n * tau2))
    return -0.5 * (n * math.log(2.0 * math.pi * sigma2)
                   + math.log1p(n * tau2 / sigma2) + quad)
```

The acceptance ratio is (3): marginal likelihood difference, tree-prior
difference, plus the reverse-proposal correction — the term a naive
implementation gets wrong by omitting, which biases the chain toward
whatever move the proposer favours.

```python
        log_alpha = (self._log_marginal(proposal, X, resid, sigma2)
                     - self._log_marginal(tree, X, resid, sigma2)
                     + self._log_prior(proposal) - self._log_prior(tree)
                     + self._log_reverse_q(info, proposal, X, p_move_old))
        if math.log(rng.random()) < log_alpha:
            return proposal
```

Proposals are applied to a deepcopy; `_counterpart` replays the
left/right path to the target node in the copy, since deepcopy breaks
object identity — the one piece of bookkeeping that must be exactly right
or grows land on the wrong leaf.

```python
        path = search(original, [])
        if path is None:
            raise RuntimeError("proposal bookkeeping failed to locate node")
        node = proposal
        for step in path:
            node = node[step]
        return node
```

LBART's latent draw is the exact truncated-logistic inverse CDF on the
unit interval below/above zero; probit's is rejection sampling from the
truncated normal (60 rounds, then a $\pm 10^{-3}$ clamp so a pathological
draw can never flip a label):

```python
    def _draw_latent_logit(self, f, y_code, rng):
        p_below_zero = 1.0 / (1.0 + np.exp(np.clip(f, -35, 35)))
        u = rng.random(f.shape)
        lower = np.where(y_code == 1, p_below_zero, 0.0)
        upper = np.where(y_code == 1, 1.0, p_below_zero)
        uu = lower + u * (upper - lower)
        uu = np.clip(uu, 1e-12, 1.0 - 1e-12)
        return f + np.log(uu / (1.0 - uu))
```

## Complexity

Let $m$ trees, $S = $ burn-in + keep sweeps, $n$ rows, $d$ features. Each
sweep updates every tree against its partial residual: a Metropolis step
costs $O(n)$ to recompute leaf masks and marginal statistics (plus $O(n)$
per `_valid_thresholds` scan), so a fit is $O(S \, m \, n)$ with a largish
constant, and `xbart`'s greedy rebuild is $O(S \, m \, (\text{leaves} \cdot d \cdot n))$.
The demo's 150-sweep, 20-tree fits take seconds; the default $m = 50$,
300-sweep production setting is minutes — MCMC teaches, it does not hurry.
Memory is $O(\text{keep} \cdot m \cdot \text{nodes})$ for stored snapshots,
the binding constraint: prediction averages over every kept snapshot.

## Failure modes

1. **Short chains under-mix, and look fine doing it.** Test $R^2$ 0.831 at
   demo scale is not converged; doubling the chain moves the third digit
   and the interval widths move a lot more. Diagnostic: re-running with a
   different seed shifts predictions by more than the reported posterior sd.
   Treat demo fits as plumbing checks; run long chains (and check them)
   for inference.
2. **`xbart` greedy grows are accepted by construction.** XBART-lite takes
   every positive-gain grow, so it overfits structure relative to the MH
   sampler — visible in the demo as the *best* RMSE (0.312): that is the
   greediness, not superior posterior accuracy. Diagnostic: `xbart`
   beating `bart` on train fit while its spread across seeds collapses.
3. **`sparse_bart` inclusion probabilities are not variable-importance
   guarantees.** With only 20 trees and short chains, noise features 3–4
   drew 0.235 / 0.112 in the demo — overlapping the signal range. Diagnostic:
   inclusion probs near $1/d$ for everything. The Dirichlet update needs
   many sweeps of split counts to concentrate; read it as a soft ranking.
4. **The $\sigma$ prior is calibrated to a pilot ridge.** If the truth is
   far from linear, `sigma_hat2` starts too large and the early chain
   explores with inflated noise. Diagnostic: $\hat{\sigma}$ drifting down
   steadily through burn-in. Lengthen burn-in or set `sigma_df` smaller.
5. **Binary latent draws can stall at extreme $f$.** Rejection sampling for
   probit latents at $|f| \gg 0$ needs many rounds (capped at 60, then
   clamped); a systematically extreme $f$ means the trees have overshot.
   Diagnostic: many clamped latents, saturating probabilities late in the
   chain. The leaf prior $\sigma_\mu$ is the brake — do not raise it
   casually.

## Applications

BART is the right tool when uncertainty quantification matters (credible
intervals, posterior inclusion probabilities), when the response surface is
additive-ish in small trees, and at moderate $n$ where minutes of MCMC are
acceptable. It is a trap at demo-scale chains presented as converged
inference, on streaming/online data (no warm start across batches here), and
when `xbart`'s greedy fit is mistaken for a posterior sample.

## References

- Chipman, H. A., George, E. I. and McCulloch, R. E. (2010), *Bayesian
  Additive Regression Trees*. Journal of the Royal Statistical Society B
  72(4), 439–455. The tree prior (1) and backfitting sampler.
- Albert, J. H. and Chib, S. (1993), *Bayesian Analysis of Binary
  Regression*. The truncated-normal latent scheme behind `pbart`.
- He, Hahn and Carvalho (2019), XBART. Proceedings of the 22nd
  International Conference on Artificial Intelligence and Statistics
  (AISTATS), PMLR 89. Grow-from-root structure proposals.
- Hahn, P. R., Murray, J. S. and Carvalho, C. M. (2020), *Bayesian
  Regression Tree Models for Causal Inference: Regularisation, Confounding,
  and Heterogeneous Effects*. Bayesian Analysis 15(3), 965–1056. Sparsity
  priors behind `sparse_bart`.
