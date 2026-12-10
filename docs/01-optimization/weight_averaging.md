# Weight averaging — EMA, SWA, Polyak averaging and model soups

Averaging parameters along a training trajectory (or across runs) often beats
every individual point averaged: the average sits in the middle of the basin
the iterates bounce around in, where the loss is typically lower and flatter.
On the demo's noisy quadratic, Polyak averaging cuts the error from 0.510
(last iterate) to 0.145. Across runs the effect is real but modest here —
the model soup scores 0.800 against a 0.803 mean of its members, while greedy
soup finds a better pair (0.810) and rejects a corrupted model outright.

| Method | Demo result |
|:--|:--|
| `polyak` (noisy quadratic) | error 0.145 vs last iterate 0.510 |
| `swa_gaussian` | mean 9.5, variance 35.0, sample std 5.87 |
| `model_soup` (5 logistic runs) | soup 0.800 vs member mean 0.803 |
| `greedy_soup` | kept models [0, 3], accuracy 0.810 |

## Intuition

### Iterates orbit; averages land in the middle

With a constant learning rate, SGD does not converge to a point but to a
stationary cloud around the optimum. The cloud's centre is usually a better
parameter than any sampled point in it, because the loss is convex-ish near
the basin bottom: averaging cancels the noise but not the signal. EMA weights
recent iterates more (a low-pass filter with horizon $1/(1-\beta)$);
Polyak-Ruppert averaging weights them equally, which is the asymptotically
optimal weighting for SGD under mild conditions; SWA collects equal-weight
snapshots only in the constant-LR tail of training, after the trajectory has
settled into one basin.

### Averaging across runs needs a shared basin

Model soups average independently fine-tuned models. This works when the
runs start from the *same* initialisation (so they stay in one basin and
parameter averaging stays meaningful) and fails catastrophically otherwise —
two networks trained from different random seeds have permuted hidden units
and their average is garbage. Greedy soup fixes the second-order problem of
*which* runs to include: add models in validation-score order only while the
soup's score improves.

## Variants

| Variant | Average over | Weights | Pick when |
|:--|:--|:--|:--|
| `ema` | trajectory, decay $\beta$ | exponential | default tail average |
| `polyak` | trajectory after burn-in | uniform | SGD asymptotics, theory |
| `swa` | snapshots after `start_step` | uniform | constant-LR tail phase |
| `swa_gaussian` | SWA snapshots $+$ var. | uniform $+$ sampling | posterior sampling |
| `checkpoint_avg` | stored checkpoints | uniform | comparing saved runs |
| `model_soup` | independent runs | uniform | fine-tunes of one init |
| `greedy_soup` | runs, score-ordered | uniform, selective | some runs are bad |

## Derivation

### EMA and Polyak averaging

The exponential moving average discounts the past geometrically,

$$
\bar{\theta}_t=\beta\bar{\theta}_{t-1}+(1-\beta)\theta_t,
\qquad (1)$$

with effective horizon $1/(1-\beta)$ steps (the demo's check uses
$\beta=0.5$: one step moves halfway). Polyak-Ruppert averaging is the uniform
mean over iterates after a burn-in $t_0$,

$$
\bar{\theta}=\frac{1}{T-t_0}\sum_{t=t_0+1}^{T}\theta_t,
\qquad (2)$$

which removes the $O(\eta)$ noise floor of constant-step SGD: the averaged
iterate's error decays like $O(1/\sqrt{T})$ in the noise regardless of the
step size (under strong convexity).

### SWA and its Gaussian form

SWA is (2) restricted to snapshots taken in the tail phase (here: from
`start_step`, every `snapshot_every` steps — the implementation difference
from `polyak` is only *which* iterates enter the mean). The Gaussian variant
also tracks the snapshot covariance (diagonal here, by Welford's online
algorithm) and samples

$$
\theta\sim\mathcal{N}\left(\bar{\theta},
\mathrm{diag}(\hat{\sigma}^2)\right),
\qquad (3)$$

a diagonal SWAG-style posterior. On snapshots $0,\dots,19$ the demo's sample
standard deviation is 5.87 against a true snapshot std of 5.92.

### Soups

Uniform soup is $\bar{\theta}=\tfrac1m\sum_j\theta^{(j)}$. Greedy soup sorts
candidates by validation score descending and accepts candidate $j$ only if
the enlarged soup scores at least as well as the current one:

$$
\bar{\theta}_{k+1}=
\frac{k\bar{\theta}_k+\theta^{(j)}}{k+1}
\quad\text{iff}\quad
\mathrm{score}(\bar{\theta}_{k+1})\ge\mathrm{score}(\bar{\theta}_k).
\qquad (4)$$

## Code walkthrough

EMA is three lines; the seed matters — the first update *becomes* the average
rather than being decayed against zeros (which would bias towards the zero
vector for hundreds of steps at $\beta=0.999$):

```python
            if self._ema is None:
                self._ema = [arr.copy() for arr in copied]
            else:
                self._ema = [
                    self.decay * old + (1.0 - self.decay) * new
                    for old, new in zip(self._ema, copied, strict=True)
                ]
```

SWA-Gaussian maintains Welford mean and $M_2$ in the same pass that feeds the
uniform sum — one snapshot, both statistics:

```python
        for i, arr in enumerate(copied):
            delta = arr - self._welford_mean[i]
            self._welford_mean[i] = self._welford_mean[i] + delta / self._count
            delta2 = arr - self._welford_mean[i]
            self._welford_m2[i] = self._welford_m2[i] + delta * delta2
```

The order — update the mean first, then use the *new* mean for `delta2` — is
the whole Welford trick; reversing it silently corrupts the variance.

Greedy soup evaluates the *candidate* soup before committing, and compares
with `>=` so ties still grow the soup (more members, free robustness):

```python
        cand_score = float(evaluate([arr.copy() for arr in candidate]))
        if cand_score >= best_score:
            soup = candidate
            kept.append(index)
            best_score = cand_score
```

## Complexity

$P$ = total parameter count, $T$ = steps, $m$ = soup members.

| Operation | Time | Memory |
|:--|:--|:--|
| `ema` / `polyak` update | $O(P)$ | $O(P)$ |
| `swa` snapshot | $O(P)$ per snapshot | $O(P)$ |
| `swa_gaussian` snapshot | $O(P)$ | $O(P)$ mean $+$ $M_2$ |
| `checkpoint_avg` | $O(P)$ copy | $O(cP)$, $c$ checkpoints |
| `model_soup` | $O(mP)$ | $O(P)$ beyond inputs |
| `greedy_soup` | $O(mP)$ $+$ $m$ evaluations | $O(P)$ |

Everything in the demo runs in a tenth of a second. The real cost driver at
scale is `checkpoint_avg`/`greedy_soup` storage and evaluation, not the
arithmetic.

## Failure modes

1. **Averaging across basins destroys the model.** Soup members must share an
   initialisation (fine-tunes, same seed different data order). The demo's
   soup members all start at zero and differ only in minibatch order; models
   from different inits would average to near-chance accuracy. There is no
   shape error to catch this — the failure is silent.
2. **Soup is not magic on identical runs.** Here the soup (0.800) sits
   *below* the member mean (0.803): five runs of the same recipe from the
   same init are highly correlated, so there is little diversity to cancel.
   Greedy soup's win (0.810, keeping only models 0 and 3) comes from
   selection, not averaging. Expect soup gains when members are diverse
   (different hyperparameters), not when they are reruns.
3. **EMA lags a moving target.** With $\beta=0.999$ the average trails the
   iterate by ~1000 steps; read too early (before the lag clears) the EMA is
   worse than the raw parameters. The seeding choice in the walkthrough
   avoids the zero-bias version of this, not the lag itself.
4. **SWA before the tail averages the journey, not the destination.**
   Snapshots taken while the loss is still dropping average points along a
   path, and the mean lies off the path (often in higher loss). `start_step`
   exists for this; the demo's exact-mean check uses toy values, but real
   SWA needs the constant-LR phase to have actually converged into a basin.
5. **Greedy soup overfits its selection set.** Accept/reject decisions are
   made on the same validation score that reports the result; with many
   candidates the greedy path can overfit the selection split. Hold out a
   separate test set (as the demo does) before claiming a gain.
6. **Diagonal Gaussian ignores correlations.** `swa_gaussian`'s
   $\mathrm{diag}(\hat\sigma^2)$ (3) drops all cross-parameter covariance;
   samples are posterior-*flavoured*, not posterior samples. Full-covariance
   SWAG exists precisely because the diagonal version underestimates
   uncertainty along correlated directions.

## Applications

EMA of weights is the default in most production training (it is what
`torch.optim.swa_utils` and every LLM trainer's "ema" option do). SWA is the
cheap accuracy boost at the end of a cosine schedule. Polyak averaging is the
theoretical baseline in stochastic approximation. Model soups are the
standard trick for fine-tuned model zoos (one pretrained init, many
fine-tunes); greedy soup is how they are curated in practice. Checkpoint
averaging is the poor man's ensemble in classical ML pipelines, and
SWA-Gaussian/SWAG is the lightweight Bayesian-uncertainty option.

## References

- Polyak, B. T. and Juditsky, A. B. (1992). *Acceleration of Stochastic
  Approximation by Averaging*. SIAM Journal on Control and Optimization.
- Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D. and Wilson, A. G.
  (2018). *Averaging Weights Leads to Wider Optima and Better
  Generalization*. arXiv:1803.05407. (SWA)
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Goh, R., Moore, S. et
  al. (2022). *Model Soups: Averaging Weights of Multiple Fine-Tuned
  Models*. arXiv:2203.05482.
- Maddox, W. J., Izmailov, P., Garipov, T., Vetrov, D. P. and Wilson, A. G.
  (2019). *A Simple Baseline for Bayesian Uncertainty based on Deep
  Ensembles*. NeurIPS. (SWAG — the full-covariance sibling of
  `swa_gaussian`)
- Mandt, S., Hoffman, M. D. and Blei, D. M. (2017). *Stochastic Gradient
  Descent as Approximate Bayesian Inference*. Journal of Machine Learning
  Research.
