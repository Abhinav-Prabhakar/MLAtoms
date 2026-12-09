# Zeroth-order optimisation — gradients from function values alone

When gradients are unavailable (black-box simulators, discrete systems,
non-differentiable pipelines), one can still descend: probe the function,
estimate a gradient, step. On the demo quadratic ($f^*=-0.79$ at
$x^*=(1,-0.2,0.06)$, starting value 268.5) central finite differences reach
error 0.005 in 2101 evaluations; SPSA reaches 0.477 in 2401 and its
8000-sample mean estimate is $[0.52, 31.8, 146.94]$ against the true
gradient $[2, 32, 147]$; evolution strategies reach 0.020 in 20501
evaluations; ARS reaches 0.418 in 49201. The ordering is the lesson:
evaluations buy accuracy, and variance is the price of frugality.

| Variant | Final $f$ | $\|x-x^*\|$ | Evaluations |
|:--|:--|:--|:--|
| `finite_differences` | -0.790 | 0.005 | 2101 |
| `spsa` | -0.676 | 0.477 | 2401 |
| `evolution_strategies` | -0.781 | 0.020 | 20501 |
| `ars` | 0.934 | 0.418 | 49201 |

## Intuition

### Spend evaluations where they matter

Finite differences spend $2d$ evaluations per gradient and get an exact
gradient on quadratics (demo error $6.17\times10^{-10}$). SPSA spends 2
evaluations total per step by probing along one random sign vector, and
pays with enormous variance — its mean over 8000 probes is right, each
individual probe is not. ES and ARS spend a population per step and buy
robustness: rank-based utilities (ES) ignore reward scale, and ARS keeps
only the best directions, normalised by reward spread.

### Noise changes the ranking

On a deterministic quadratic FD wins on evaluations-per-accuracy. Under
noise, FD's difference of two noisy values divided by $2h$ explodes as
$h\to0$, while SPSA/ES with fixed probe scale degrade gracefully. The
variants here are chosen for that regime, not for clean algebra.

## Variants

| Variant | Evals per step | Estimate type | Pick when |
|:--|:--|:--|:--|
| `finite_differences` | $2d$ | exact (smooth) | cheap $f$, moderate $d$ |
| `spsa` | 2 | unbiased, high variance | very expensive $f$ |
| `evolution_strategies` | $2\times$pop. | rank utilities | noisy / RL-like $f$ |
| `ars` | $2\times$pop. | top-$k$ directions | ill-conditioned, noisy |

## Derivation

### Central differences

$$
\frac{\partial f}{\partial x_i}\approx
\frac{f(x+he_i)-f(x-he_i)}{2h},
\qquad \text{error } O(h^2),
\qquad (1)$$

exact on quadratics for any $h$ (the cubic terms cancel); the demo's
$6.17\times10^{-10}$ is pure floating-point residue at $h=10^{-4}$.

### SPSA

With Rademacher $\Delta\in\{-1,1\}^d$ and probe size $c$,

$$
\hat g=\frac{f(x+c\Delta)-f(x-c\Delta)}{2c}\,\Delta,
\qquad \mathbb{E}[\hat g]=\nabla f(x)+O(c^2)\text{ cross terms}.
\qquad (2)$$

$\Delta^{-1}=\Delta$ elementwise is what makes 2 evaluations suffice.
Unbiasedness is per-coordinate only in expectation over $\Delta$; a single
$\hat g$ has variance growing with $\|\nabla f\|$ cross-terms, hence the
demo's decaying gain $a_k=a/(1+0.05k)$.

### ES and ARS updates

ES ranks $2\times$pop. antithetic rewards into utilities
$u\in[-\tfrac12,\tfrac12]$ and steps along
$\sum_j(u_j^+ - u_j^-)\,\delta_j/(2\cdot\mathrm{pop}\cdot\sigma)$.
ARS (v1 form here) normalises direction differences by the reward standard
deviation and keeps the top-$k$:

$$
\mathrm{step}=\frac1\sigma\cdot\frac1k\sum_{j\in\text{top-}k}
\frac{f(x+\sigma\delta_j)-f(x-\sigma\delta_j)}{\mathrm{std}}\,\delta_j.
\qquad (3)$$

ARS v2's $(f^++f^-)$ denominator is not used: it breaks when $f$ goes
negative, as this quadratic does ($f^*=-0.79$) — the v1 standard-deviation
normalisation is the faithful, robust core retained here.

## Code walkthrough

SPSA is two lines of substance; the Rademacher draw is the method:

```python
    delta = rng.choice(np.array([-1.0, 1.0]), size=point.size)
    slope = (float(f(point + c * delta)) - float(f(point - c * delta))) / (2.0 * c)
    return slope * delta
```

Note `slope * delta` — multiplying by $\Delta$ again (not dividing) is the
SPSA identity $\Delta^{-1}=\Delta$, and getting it wrong silently estimates
a coordinate-scrambled gradient.

ES utilities are rank-based, hence scale-free:

```python
            order = np.argsort(np.argsort(rewards))
            utilities = order / (2 * population - 1) - 0.5
            grad_est = np.zeros_like(x)
            for j, direction in enumerate(directions):
                grad_est += utilities[2 * j] * direction
                grad_est -= utilities[2 * j + 1] * direction
            grad_est /= 2 * population * sigma
```

ARS's top-$k$ selection is by $|$normalised difference$|$, not by reward:

```python
            diffs = (pairs[:, 0] - pairs[:, 1]) / spread
            best = np.argsort(-np.abs(diffs))[:top_k]
            step_vec = np.mean(
                [diffs[j] * directions[j] for j in best], axis=0
            ) / sigma
```

Finite differences instead backtrack with Armijo on the exact gradient, so
their step is monotone by construction (the only variant here with that
guarantee).

## Complexity

$d$ dimension, pop. population. FD: $2d$ evals/step, $O(d)$ memory.
SPSA: 2 evals/step, $O(d)$. ES/ARS: $2\times$pop. evals/step, $O(\mathrm{pop}\cdot d)$
direction storage transiently. Evaluation count, not flops, is the cost
model: the demo table's 2101 vs 49201 spread is the whole story.

| Variant | Evals / step | Memory |
|:--|:--|:--|
| `finite_differences` | $2d$ | $O(d)$ |
| `spsa` | 2 | $O(d)$ |
| `evolution_strategies` | $2\,\mathrm{pop}$ | $O(\mathrm{pop}\,d)$ |
| `ars` | $2\,\mathrm{pop}$ | $O(\mathrm{pop}\,d)$ |

## Failure modes

1. **FD step-size dilemma.** Small $h$ amplifies noise/roundoff
   ($6\times10^{-10}$ here only because $f$ is clean); large $h$ truncates.
   On noisy $f$ FD is the first variant to fail — SPSA/ES probe scales
   should not shrink with $h$ intuition.
2. **SPSA variance needs averaging or decay.** Single estimates are off by
   $O(\|\nabla f\|)$ per coordinate (mean of 8000 needed to land within 2
   of truth here). Without gain decay the iterate bounces; the demo's
   $1/(1+0.05k)$ decay is minimal, not optimal.
3. **ARS v2 denominator breaks on negative $f$.** Dividing by $f^++f^-$
   flips signs when rewards cross zero — exactly what happened in an early
   draft on this quadratic. The v1 spread normalisation in (3) avoids it.
4. **Rank utilities discard magnitude.** ES cannot distinguish "slightly
   better" from "vastly better" directions; on clean problems that throws
   away the signal FD uses, costing $10\times$ the evaluations here.
5. **All four are first-order in disguise.** No curvature is estimated;
   ill-conditioning (eigenvalues 1, 10, 50 here) slows every variant
   proportionally. Preconditioning a zeroth-order estimate is possible but
   is not in these variants.

## Applications

SPSA/ES/ARS are the optimisers of black-box control, hyperparameter search
with expensive evaluations, simulator/policy optimisation, and
non-differentiable pipelines. Finite differences remain right for cheap
smooth $f$ at moderate $d$. None competes with analytic gradients when
they exist — the demo's $25\times$ evaluation spread versus one analytic
gradient is the honest price list.

## References

- Spall, J. C. (1992). *Multivariate Stochastic Approximation Using a
  Simultaneous Perturbation Gradient Approximation*. IEEE Transactions on
  Automatic Control. (SPSA)
- Nesterov, Y. and Spokoiny, V. (2017). *Random Gradient-Free
  Minimization of Convex Functions*. Foundations of Computational
  Mathematics.
- Salimans, T., Ho, J., Chen, X., Sidor, S. and Such, F. (2017).
  *Evolution Strategies as a Scalable Alternative to Reinforcement
  Learning*. arXiv:1703.03903.
- Mania, H., Guy, A. and Recht, B. (2018). *Simple Random Search of
  Simple Strategies for Deep Reinforcement Learning*. NeurIPS. (ARS)
