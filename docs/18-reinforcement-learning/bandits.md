# Bandits — exploration, optimism, posteriors and contexts

A bandit problem strips sequential decision-making to its core trade-off: pull
the arm you believe is best, or pull another arm to learn whether it is better.
Every algorithm in this atom answers that question differently. Epsilon-greedy
explores uniformly at random. UCB adds an optimism bonus that shrinks with the
number of pulls. Thompson sampling draws from a posterior and acts on the draw.
EXP3 keeps exponential weights and accepts adversarial rewards. LinUCB brings
contexts into the picture with a ridge regression per arm. The variants share
one interface and are compared on the same problems, so the differences in
regret come from the exploration rule and nothing else.

The plain demo is a five-armed Bernoulli bandit with means
$0.1,0.3,0.5,0.7,0.9$ run for 2,000 rounds. Pseudo-regret — the sum over rounds
of the gap between the best mean and the chosen arm's mean — is 92.8 for
epsilon-greedy, 74.4 for UCB1, 128.2 for the variance-adaptive improved UCB,
10.8 for Thompson sampling and 118.4 for EXP3. In the last 500 rounds the best
arm's share of pulls is 0.91, 0.97, 0.97, 1.00 and 0.91 respectively. The
contextual demo has four arms with unit-norm parameter vectors in four
dimensions and Gaussian contexts. Over 1,500 rounds LinUCB accumulates regret
8.2 against 765.7 for a random policy, and the epsilon-greedy shared linear
model accumulates 84.5. Thompson sampling is the most sample-efficient here by
an order of magnitude, which is typical on a stationary Bernoulli problem and
not a reason to prefer it everywhere.

## Intuition

### Regret counts mistakes in units of reward

Cumulative regret compares the reward collected with the reward the best arm
would have collected over the same rounds. It is the right score because it
prices exploration: a pull of a bad arm costs exactly the gap to the best arm,
and an algorithm that explores forever pays that gap forever. The best possible
rate for a stationary problem grows logarithmically in the number of rounds,
because the uncertain arms only need to be pulled $O(\log T)$ times before the
estimates separate. Linear growth means the algorithm never stops paying.

### Optimism is a confidence interval used as a score

UCB treats each arm's mean as uncertain and scores it by the top of its
confidence interval. An arm that has been pulled rarely has a wide interval, so
its score is high and it gets pulled; an arm pulled often has a narrow interval
centred near its true mean. The bonus $\sqrt{2\log t/n}$ is the Hoeffding bound
for rewards in $[0,1]$: with probability at least $1-t^{-4}$ per arm, the true
mean lies below the empirical mean plus the bonus. The log factor is what makes
the total number of suboptimal pulls logarithmic — as $t$ grows, every arm's
bonus grows like $\sqrt{\log t}$ unless its pull count keeps pace.

The improved variant uses the empirical variance, because a Bernoulli arm with
mean near 0 or 1 has variance far below the worst case $1/4$ that Hoeffding
assumes. An arm that always pays 0 has zero empirical variance, so its bonus
collapses to the $3\log t/n$ term and it is abandoned quickly. The price is a
more complicated bound and, on this demo, slightly worse regret than UCB1
because the variance estimate is itself noisy early on.

### Thompson sampling explores in proportion to doubt

Thompson sampling maintains a posterior over each arm's mean — a Beta
distribution for Bernoulli rewards — draws one sample per arm, and pulls the
argmax. An arm is pulled with probability equal to the posterior probability
that it is best. Exploration is therefore automatically calibrated: a doubtful
arm is sampled in proportion to how likely it is to be best, and as the
posterior concentrates the pulls concentrate too. There is no bonus to tune.
The weakness is the prior and the likelihood: with misspecified rewards (heavy
tails, changing means) the posterior can concentrate on the wrong arm with
full confidence.

### EXP3 assumes the rewards are adversarial

EXP3 belongs to the adversarial setting, where another agent may adapt the
rewards to the algorithm's choices. It maintains weights over arms, samples
from the weights mixed with a uniform floor, and updates only the chosen arm's
weight using an unbiased estimate of its reward obtained by dividing by the
probability with which it was chosen. That division is the whole trick: an arm
sampled rarely gets a large estimated reward when it does pay, which compensates
for the rounds it was skipped. The uniform floor bounds the estimate and
guarantees every arm keeps being sampled. EXP3's regret guarantee holds against
any reward sequence, at the cost of a $\sqrt{T}$ rate rather than $\log T$.

### Contexts turn arms into regressions

With contexts, the reward of an arm depends on the observed vector $x$. LinUCB
fits a ridge regression per arm and scores each arm by its predicted reward plus
an exploration bonus proportional to the posterior standard deviation
$\sqrt{x^{\top}A^{-1}x}$. The bonus is large in directions of context space the
arm has rarely seen and small where the arm is well estimated, which is the UCB
idea lifted from scalars to vectors. The shared contextual variant fits one
ridge regression over arm-block features and explores with epsilon-greedy
instead: cheaper to maintain, but the exploration is uninformed by uncertainty,
which is why its regret is ten times LinUCB's on the demo despite estimating
the parameters just as accurately (errors 0.013 against 0.016).

### One seed warning

The environment and the algorithm must not share a random stream initialised
with the same seed. Two generators with the same seed produce correlated
sequences, and the correlation can align high uniforms with particular arms,
silently biasing every reward. The demo seeds the bandit environment at 1000
and the algorithms at 0 for this reason.

## Variants

| Variant | Exploration rule | Setting | Demo task |
|:--|:--|:--|:--|
| `epsilon_greedy` | random with probability $\epsilon$ | stochastic | Bernoulli |
| `ucb1` | $\hat\mu+\sqrt{2\log t/n}$ | stochastic | Bernoulli |
| `ucb_improved` | empirical Bernstein bonus | stochastic | Bernoulli |
| `thompson` | posterior sample argmax | stochastic | Bernoulli |
| `exp3` | exponential weights, uniform floor | adversarial | Bernoulli |
| `linucb` | per-arm ridge plus optimistic bonus | contextual | linear |
| `contextual` | shared ridge, epsilon-greedy | contextual | linear |

Plain results over 2,000 rounds (best-arm share measured over the last 500):

| Variant | Pseudo-regret | Mean reward | Best-arm share |
|:--|--:|--:|--:|
| `epsilon_greedy` | 92.8 | 0.863 | 0.91 |
| `ucb1` | 74.4 | 0.867 | 0.97 |
| `ucb_improved` | 128.2 | 0.847 | 0.97 |
| `thompson` | 10.8 | 0.902 | 1.00 |
| `exp3` | 118.4 | 0.848 | 0.91 |

Contextual results over 1,500 rounds. The random-policy regret on the same
contexts is 765.7.

| Variant | Regret | $\theta$ error | Pulls |
|:--|--:|--:|:--|
| `linucb` | 8.2 | 0.016 | 397 / 351 / 338 / 414 |
| `contextual` | 84.5 | 0.013 | 418 / 344 / 313 / 425 |

`ucb_improved` explores more than UCB1 here because its second term
$3\log t/n$ dominates for low-variance arms at moderate counts. That is the
honest empirical-Bernstein behaviour at this horizon, not a bug: the bonus is
designed for the regime where variances are much smaller than $1/4$.

## Derivation

### Regret

For arm means $\mu_a$ and chosen arms $a_t$, the pseudo-regret is

$$
R_T=\sum_{t=1}^{T}\left(\mu^\star-\mu_{a_t}\right),
\qquad \mu^\star=\max_a\mu_a.
\qquad (1)$$
It is a deterministic function of the chosen arms, unlike the realised regret,
so it can be computed exactly from the history. For contextual bandits the
comparison is per round against the arm with the largest $x_t^{\top}\theta_a$.

### UCB1

Hoeffding's inequality for rewards in $[0,1]$ gives, for an arm pulled $n$
times with empirical mean $\hat\mu$,

$$
\Pr\left[\mu\ge\hat\mu+\sqrt{\frac{2\log t}{n}}\right]\le t^{-4}.
\qquad (2)$$
Choosing the arm that maximises $\hat\mu_a+\sqrt{2\log t/n_a}$ guarantees that
the true best arm is rarely underestimated, and that every suboptimal arm stops
being chosen once its bonus falls below its gap. The union bound over arms and
rounds makes the failure probability summable, which is where the $t^{-4}$
(and hence the constant 2) comes from.

### Empirical Bernstein (improved UCB)

Bernstein's inequality replaces the worst-case range with the variance. With
empirical variance $\hat V$, the improved bonus is

$$
B=\sqrt{\frac{2\hat V\log t}{n}}+\frac{3\log t}{n}.
\qquad (3)$$
The first term is the Gaussian-scale fluctuation; the second is the price of
estimating the variance itself. For a Bernoulli arm with mean near 0 or 1,
$\hat V$ is small and the bonus is much tighter than (2). The implementation
maintains $\hat V$ with Welford's online algorithm, which is exact in exact
arithmetic: after $n$ pulls the stored $M_2$ satisfies $\hat V=M_2/(n-1)$.

### Thompson sampling

For Bernoulli rewards with a $\mathrm{Beta}(\alpha_0,\beta_0)$ prior, the
posterior after $S$ successes and $F$ failures is
$\mathrm{Beta}(\alpha_0+S,\beta_0+F)$, because the Bernoulli likelihood is
conjugate to the Beta prior. The update used here is fractional,

$$
(\alpha,\beta)\leftarrow(\alpha+r,\ \beta+1-r),
\qquad (4)$$
which reduces to the count update for $r\in\{0,1\}$ and stays well-defined for
rewards in $[0,1]$. The posterior mean is $\alpha/(\alpha+\beta)$, and the
probability of pulling arm $a$ under Thompson sampling equals the posterior
probability that $a$ has the largest mean — the probability-matching property.

### EXP3

Maintain weights $w_a>0$ and sample from

$$
p_a=(1-\gamma)\frac{w_a}{\sum_b w_b}+\frac{\gamma}{K}.
\qquad (5)$$
If arm $a$ is chosen and pays $r$, form the importance-weighted estimate
$\hat r_a=r/p_a$ for that arm and $0$ for the others. This estimate is unbiased
for the arm's expected reward conditional on the history, because
$\mathbb{E}[\hat r_a]=p_a\cdot(r/p_a)=r$ over the algorithm's own sampling. The
weight update is multiplicative,

$$
w_a\leftarrow w_a\exp\left(\eta\hat r_a\right),
\qquad (6)$$
applied only to the chosen arm. The mixing $\gamma$ floors every probability at
$\gamma/K$, bounding $\hat r_a\le K/\gamma$, and $\eta$ controls how aggressively
weights move. The implementation renormalises the weights by their maximum
after each update, which leaves (5) unchanged and prevents overflow.

### LinUCB

For arm $a$ with design matrix $A_a=\lambda I+\sum x x^{\top}$ and target vector
$b_a=\sum r x$, the ridge estimate is $\hat\theta_a=A_a^{-1}b_a$ and the LinUCB
score is

$$
\mathrm{score}_a(x)=x^{\top}\hat\theta_a
+\alpha\sqrt{x^{\top}A_a^{-1}x}.
\qquad (7)$$
The square-root term is, up to constants, the width of the confidence ellipsoid
$\{\theta:\|\theta-\hat\theta_a\|_{A_a}\le\alpha\}$ in direction $x$. Maintaining
$A_a^{-1}$ directly avoids a solve per round: adding $xx^{\top}$ is the
Sherman-Morrison rank-one update

$$
(A+xx^{\top})^{-1}=A^{-1}-\frac{A^{-1}xx^{\top}A^{-1}}{1+x^{\top}A^{-1}x}.
\qquad (8)$$
The shared `contextual` variant replaces the $K$ per-arm regressions with one
regression over block features $\phi(x,a)$ that place $x$ in arm $a$'s block of
a $Kd$-dimensional vector. The same Sherman-Morrison update applies, and the
exploration is epsilon-greedy over the predictions
$\phi(x,a)^{\top}\hat\theta$.

## Code walkthrough

The file defines the two environments, five bonus and update helpers, and one
`Bandits` class whose `fit` and `fit_contextual` methods dispatch on the
variant.

### The Bernstein bonus

`_bernstein_bonus` is equation (3), guarded so the logarithm is only taken for
$t\ge2$:

```python
    log_t = np.log(round_index)
    return float(
        np.sqrt(2.0 * variance * log_t / pulls) + 3.0 * log_t / pulls
    )
```

Unpulled arms never reach this function: the selection code pulls each arm once
before any bonus is computed.

### EXP3 probabilities and weights

`_exp3_probabilities` mixes the normalised weights with the uniform floor, and
rescales by the maximum weight if the sum overflowed:

```python
    return (1.0 - mixing) * weights / total + mixing / len(weights)
```

The floor is what the demo checks: with weights $(1,2,3)$ and mixing $0.3$ the
smallest probability is $0.7/6+0.3/3$. The weight update divides the reward by
the probability that was actually used to sample the arm, stored at selection
time:

```python
            if self.variant == "exp3":
                estimate = reward / max(chosen_prob, 1e-12)
                weights[arm] *= np.exp(self.eta * estimate)
                weights /= weights.max()
```

Dividing by the current probability instead would be wrong after the weights
move, and dividing by the greedy probability would bias the estimate. The
renormalisation by the maximum is a pure rescaling: (5) is invariant to it.

### Thompson posterior

The Beta update is one line, used for both $0$ and $1$ rewards:

```python
    return alpha_post + reward, beta_post + 1.0 - reward
```

The demo verifies the counts: after the run, $\alpha+\beta$ equals the pull
count plus the two prior pseudo-observations for every arm.

### Welford statistics

Every plain variant maintains the running mean and $M_2$ for its arm, whether
or not it uses them. The update is

```python
            counts[arm] += 1
            delta = reward - means[arm]
            means[arm] += delta / counts[arm]
            m2[arm] += delta * (reward - means[arm])
```

The second line must use the pre-update mean, and the fourth must use the
post-update mean; swapping them computes a different quantity. The demo checks
the resulting means against batch means recomputed from the stored history.

### LinUCB scoring and the Sherman update

The disjoint score is (7) evaluated for every arm:

```python
                    theta = inverses[arm] @ targets[arm]
                    bonus = np.sqrt(max(float(context @ inverses[arm] @ context), 0.0))
                    scores[arm] = theta @ context + self.alpha * bonus
```

The `max(..., 0.0)` guards against a tiny negative value from rounding in the
quadratic form. After the pull, `_sherman_update` maintains the inverse:

```python
    ax = inverse @ vector
    return inverse - np.outer(ax, ax) / (1.0 + vector @ ax)
```

The demo checks this against a direct inverse of $A+xx^{\top}$ on a random
positive-definite matrix. Repeated rank-one updates accumulate rounding error,
so a production implementation would refresh the inverse periodically; at 1,500
rounds the drift is below the tolerance of every assertion here.

## Complexity

Let $K$ be the number of arms, $T$ the rounds and $d$ the context dimension.

| Operation | Time | Memory |
|:--|:--|:--|
| Epsilon-greedy round | $O(K)$ | $O(K)$ |
| UCB round | $O(K)$ | $O(K)$ |
| Thompson round | $O(K)$ Beta draws | $O(K)$ |
| EXP3 round | $O(K)$ | $O(K)$ |
| LinUCB round | $O(Kd^2)$ | $O(Kd^2)$ |
| Shared contextual round | $O((Kd)^2)$ | $O((Kd)^2)$ |

The plain demo runs 2,000 rounds against five arms and finishes before the
contextual demo starts. LinUCB's $O(Kd^2)$ per round is the reason the shared
variant exists: it pays $O(K^2d^2)$ once per round but maintains one matrix.
At the demo sizes ($K=4$, $d=4$) both are far below any measurable threshold,
and the whole file runs in a fraction of a second.

## Failure modes

1. **Epsilon-greedy never stops paying.** With fixed $\epsilon$ a fraction
   $\epsilon$ of pulls is uniform forever, so regret grows linearly at rate
   $\epsilon$ times the average gap. Decaying $\epsilon$ fixes the rate and
   sacrifices the simplicity that made the algorithm attractive.

2. **UCB1 assumes bounded rewards.** The bonus in (2) is calibrated for rewards
   in $[0,1]$. Rewards in $[0,100]$ need the bonus scaled by 100, or the
   algorithm will treat genuine differences as noise and under-explore.

3. **The improved bonus can be loose early.** With one pull the empirical
   variance is zero and the bonus is $3\log t$, which is large. The first pulls
   of every arm are therefore more exploratory than UCB1's, which is visible in
   the demo's higher regret for `ucb_improved`.

4. **Thompson with a wrong likelihood.** The Beta posterior assumes Bernoulli
   rewards. Gaussian rewards with the same mean but large variance will be
   treated as near-deterministic successes and failures, and the posterior
   concentrates far too fast. A Gaussian posterior or a fractional likelihood
   is needed there; the fractional update (4) is a partial answer, not a correct
   one.

5. **EXP3's estimate explodes without the floor.** The importance-weighted
   reward $r/p_a$ is bounded only because $p_a\ge\gamma/K$. Setting the mixing
   to zero makes a single lucky pull of a rarely sampled arm multiply its
   weight by $\exp(\eta/p_a)$ with $p_a$ arbitrarily small.

6. **EXP3 is slow by design.** Its $\sqrt{T}$ rate is the price of an
   adversarial guarantee. On a stationary problem it loses to Thompson sampling
   by an order of magnitude in regret, as the demo shows (118.4 against 10.8).

7. **LinUCB assumes linearity.** If the reward is a nonlinear function of the
   context, the ridge estimate converges to the best linear approximation and
   the bonus no longer covers the true reward. The regret then grows linearly
   in the directions where the linear model is wrong.

8. **Sherman-Morrison drift.** Maintaining $A^{-1}$ by rank-one updates is
   exact in exact arithmetic and unstable in floating point over long runs: the
   maintained matrix can lose symmetry and positive definiteness, after which
   the bonus $\sqrt{x^{\top}A^{-1}x}$ may be computed for a matrix that is not a
   covariance at all. Periodic refreshes from $A$ prevent this.

9. **Shared versus disjoint models.** The shared contextual variant pools all
   arms into one regression over block features. With ridge regularisation that
   is algebraically the disjoint model, but the epsilon-greedy exploration is
   not the optimistic bonus, so the regret differs by ten times on the demo
   even though the parameter errors are the same size.

10. **Correlated random streams.** Seeding the environment and the algorithm
    identically correlates the reward draws with the arm choices and can invert
    the ranking of the arms. The demo avoids it by seeding the environment
    separately; a caller who reuses one generator for both gets the same trap.

11. **Nonstationary means.** Every stochastic variant here assumes fixed arm
    means. If the means drift, the estimates converge to historical averages
    and the bonuses shrink towards zero around the wrong values. Discounted or
    sliding-window UCB is the standard repair.

## Applications

Bandits are the native formulation of online A/B testing, ad placement,
clinical dose-finding, pricing and recommender ranking — anywhere a decision is
repeated, feedback is immediate and there is no state beyond what has been
tried. Thompson sampling dominates practice in product experimentation because
it is simple, needs no tuning and is very sample-efficient on stationary
problems. UCB variants are common where a regret bound is part of the
deliverable. EXP3 underlies adversarial online learning and is used when the
environment is assumed to react to the algorithm.

Contextual bandits are the production form of personalisation: the context is
the user, the arms are items or slates, and LinUCB-style ridge models with
optimistic bonuses are a standard baseline before any deep model is justified.
The gap between the two contextual variants here — 8.2 against 84.5 regret at
equal parameter accuracy — is the cleanest illustration in this chapter of the
difference between knowing the model and exploring efficiently under it.

## References

- Robbins (1952), *Some Aspects of the Sequential Design of Experiments*. The
  original bandit formulation.
- Lai and Robbins (1985), *Asymptotically Efficient Adaptive Allocation Rules*.
  The logarithmic lower bound.
- Auer, Cesa-Bianchi and Fischer (2002), *Finite-time Analysis of the Multiarmed
  Bandit Problem*. UCB1 and Eq. (2)'s bound.
- Audibert, Munos and Szepesvári (2009), *Exploration-exploitation Tradeoff
  Using Variance Estimates in Multi-armed Bandits*. The empirical Bernstein
  bonus (3).
- Thompson (1933), *On the Likelihood that One Unknown Probability Exceeds
  Another in View of the Evidence of Two Animals*. Posterior sampling.
- Auer, Cesa-Bianchi, Freund and Schapire (2002), *The Nonstochastic Multiarmed
  Bandit Problem*. EXP3.
- Li, Chu, Langford and Schapire (2010), *A Contextual-Bandit Approach to
  Personalized News Article Recommendation*. LinUCB.
- Chapelle and Li (2011), *An Empirical Evaluation of Thompson Sampling*.
  Thompson sampling in practice.
- Slivkins (2019), *Introduction to Multi-Armed Bandits*. The textbook
  treatment of all of the above.
