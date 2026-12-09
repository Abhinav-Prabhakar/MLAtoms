# Exploration bonuses — counts, RND, curiosity, ICM, entropy and noise

The chain corridor isolates pure exploration: 16 states in a line, start at
the left end, reward 1 only at the far right end, everything else 0, episodes
capped at 200 steps. Nothing can be learned about the goal until it is found,
and finding it by undirected wandering is genuinely hard — a random walk from
state 0 with a reflecting barrier is still wandering the first four states
after 60 episodes. Six exploration strategies face the same budget (60
episodes, $\varepsilon$-greedy behaviour except where noted):

| Variant | First goal reached at step | Coverage (of 16) | Greedy policy reaches goal |
|:--|--:|--:|:--|
| `noise` ($\varepsilon$-greedy) | never | 4 | no |
| `count_based` | 4,677 | 16 | yes |
| `rnd` | 5,525 | 16 | no |
| `curiosity` | 3,638 | 16 | yes |
| `icm` | 9,156 | 16 | no |
| `entropy_bonus` | 111 | 16 | yes |

Every bonus method covers the whole chain; the noise baseline covers four
states. The entropy variant's step-111 arrival needs an asterisk: its
initial policy is uniform, i.e. a true random walk, and it got lucky in the
first episode — while the $\varepsilon$-greedy baseline at $Q\equiv0$ breaks
ties toward action 0 (left) permanently, handicapping undirected diffusion
(see failure mode 2). The bonus methods use that same $\varepsilon$-greedy
behaviour, so their comparison against `noise` is fair; their comparison
against `entropy_bonus` is not quite.

## Intuition

### Novelty is a reward until visited

Count-based exploration pays a bonus $\beta/\sqrt{N(s)}$ for entering a state
visited $N(s)$ times. Unvisited states pay full price; familiar ones fade.
Because bonuses enter the TD reward, Q-values form a gradient pointing
toward the frontier, and the greedy-under-bonus policy walks there
deliberately rather than diffusing. In tabular worlds this is close to
optimal exploration; in continuous ones the count must be replaced by a
density model (failure mode 5).

### Prediction error is a soft count

RND replaces the table with a network: a fixed random target function of the
state, and a predictor trained to match it on visited states. Familiar
states are predicted well (small error); novel states are not. The error is
a smooth, generalising novelty measure — no counting required, at the price
of normalisation choices and a predictor that must keep up online.
Forward-model curiosity is the same idea with the identity as the target:
predict the next state one-hot from $(s,a)$ and pay the error. Transitions
the model cannot yet predict are, definitionally, the ones not yet learned.

### ICM learns what is worth predicting

Forward prediction on raw states wastes capacity on predictable-but-
irrelevant detail (the "noisy TV" problem: a flickering screen is forever
unpredictable and forever attractive). ICM's inverse model — predict the
action from $(s,s')$ — forces the shared features $\phi$ to encode only
things actions control. The forward bonus is then measured in that feature
space. Here the raw state is already minimal, so ICM's advantage over plain
curiosity is mostly a normalisation story (failure mode 3), but the
mechanism is the one that matters at scale.

### Entropy explores actions, not states

The entropy bonus rewards a stochastic policy, which explores by never
committing. It knows nothing about which states are novel; its coverage
comes from persistent action randomisation. That is exactly right for
escaping local optima in policy space and exactly wrong for directed
state-space search — the corridor shows both faces at once.

## Variants

All Q-learning variants share $\alpha=0.3$, $\gamma=0.95$,
$\varepsilon=0.1$, bonus scale $\beta=0.3$ added to the TD reward. The
entropy variant uses tabular actor-critic with entropy coefficient 0.05 and
no $\varepsilon$.

| Variant | Bonus | Learned components | First goal | Greedy solves |
|:--|:--|:--|--:|:--|
| `count_based` | $\beta/\sqrt{N(s')}$ | none | 4,677 | yes |
| `rnd` | normalised predictor error | predictor net | 5,525 | no |
| `curiosity` | forward-model error (one-hot) | forward net | 3,638 | yes |
| `icm` | forward error in inverse-model features | 3 nets | 9,156 | no |
| `entropy_bonus` | policy entropy | actor-critic | 111 | yes |
| `noise` | none | — | never | no |

Two variants cover everything yet their greedy policies do not reach the
goal within budget (`rnd`, `icm`): their Q-values still carry bonus history,
so greedy-under-augmented-Q is not yet the extrinsic-optimal policy. A
separate extrinsic Q head (or annealing $\beta$ to zero) is the standard
repair; the demo reports the raw behaviour because that is what the simple
formulation does.

## Derivation

### Count bonus and the augmented target

With $N(s)$ the visit count of the entered state, the intrinsic reward is

$$
b(s')=\frac{\beta}{\sqrt{N(s')}},
\qquad
y=r+b(s')+\gamma(1-d)\max_a Q(s',a).
\qquad (1)$$

The $1/\sqrt{N}$ rate comes from UCB-style confidence widths: cumulative
bonus per state grows like $\sqrt{N}$, so repeatedly visiting a state is
never better than pushing on.

### RND

A fixed random network $\bar{f}$ and a trained predictor $\hat{f}$ give

$$
b(s)=\beta\,\frac{\|\hat{f}(s)-\bar{f}(s)\|^2}
{\text{running mean of }\|\hat{f}-\bar{f}\|^2},
\qquad (2)$$

clipped at $5\beta$. The normalisation is load-bearing: raw errors decay as
the predictor learns, and without rescaling the bonus vanishes long before
the frontier stops moving.

### Curiosity and ICM

Curiosity predicts the next one-hot state:

$$
b(s,a)=\beta\cdot\min\left(
\left\|\hat{s}'-s'\right\|^2\cdot|S|,\;5\right),
\qquad (3)$$

scaled by $|S|$ to put mean-squared error on a comparable footing. ICM
instead learns features $\phi$ through an inverse model
$\hat{a}=g(\phi(s),\phi(s'))$ trained by cross-entropy, and pays forward
error in feature space, normalised by its running mean like RND:

$$
b(s,a)=\beta\min\left(
\frac{\|f(\phi(s),a)-\phi(s')\|^2}{\text{running mean}},\;5\right).
\qquad (4)$$

### Entropy gradient

For softmax logits $z$ with probabilities $\pi$ and entropy
$H=-\sum_i\pi_i\log\pi_i$,

$$
\frac{\partial H}{\partial z_j}=-\pi_j\left(\log\pi_j+H\right),
\qquad (5)$$

which is what the actor-critic adds (weighted by the entropy coefficient)
to its TD-advantage policy gradient. At the end of training the entropy
variant's policy still has entropy 0.530 at the start state — stochasticity
is the exploration mechanism, abandoned only as advantages sharpen it.

## Code walkthrough

The tabular backbone (Q-learning with an augmented reward) is shared; the
variants differ only in how `bonus` is computed each step.

### The count bonus

```python
def _count_bonus(count: int, beta: float) -> float:
    """Novelty bonus beta / sqrt(count) for a state visited `count` times."""
    if count < 1:
        raise ValueError("count must be positive")
    return beta / float(np.sqrt(count))
```

### Augmented TD update

```python
                boot = 0.0 if done else float(q[next_state].max())
                target = reward + bonus + self.gamma * boot
                q[state, action] += self.alpha * (target - q[state, action])
```

Equation (1) with the bonus folded into the reward, exactly as (2)–(4)'s
bonuses are folded in by their callers.

### ICM error and normalisation

```python
        stats[0] += error
        stats[1] += 1
        mean_error = stats[0] / stats[1]
        scaled = self.beta * error / (mean_error + 1e-8)
        return float(min(scaled, 5.0 * self.beta))
```

The raw feature-space error is divided by its own running mean before
scaling by $\beta$ — without this, ICM's bonus collapsed to noise (first
goal never reached, coverage 14/16) because the encoder's feature scale
drifted during training.

### Entropy actor-critic step

```python
                grad_row -= self.entropy_coeff * (
                    -probs * (np.log(np.maximum(probs, 1e-12)) + entropy)
                )
```

This is (5) with the descent sign folded in: the optimiser descends
$-\delta\log\pi-\beta_H H$.

## Complexity

Let $|S|$ be the state count, $h$ hidden widths, $T$ total steps.

| Operation | Time | Memory |
|:--|:--|:--|
| Count update | $O(1)$ | $O(|S|)$ |
| RND step | $O(|S|h)$ target+predictor+backward | $O(h^2)$ |
| Curiosity step | $O((|S|+2)h)$ | $O(|S|h)$ |
| ICM step | $O(3)$ small backprops | $O(h^2)$ |
| Entropy step | $O(|A|)$ | $O(|S||A|)$ |
| Q-learning step | $O(1)$ | $O(|S||A|)$ |

On this corridor the whole demo (six 60-episode fits) takes about two
seconds. The expensive variants at scale are the learned bonuses, whose cost
is per-step network training — paid once per transition, forever.

## Failure modes

1. **Bonuses pollute the greedy policy.** `rnd` and `icm` achieved full
   coverage but their greedy (bonus-contaminated) Q policies do not reach
   the goal within budget. Any deployment must either anneal the bonus,
   keep a separate extrinsic Q, or act with the bonus only during training
   rollouts — the demo deliberately does none of these so the effect is
   visible.

2. **Tie-breaking handicaps the baseline.** At $Q\equiv0$, argmax always
   selects action 0, so `noise` diffuses rightward only via its
   $\varepsilon=0.1$ random moves — hence coverage stuck at 4/16. Uniform
   random tie-breaking would make `noise` a true random walk (like the
   entropy policy's start, which reached the goal at step 111 partly by
   luck). Exploration comparisons are only as fair as their tie-breaking.

3. **Prediction-error scale drift (ICM/RND).** Feature spaces and error
   magnitudes move during training; an unnormalised bonus decays or explodes
   for reasons unrelated to novelty. The running-mean normalisation fixes
   the corridor case, but the normaliser itself is a hyperparameter with
   failure modes (early errors dominate the mean).

4. **The noisy-TV trap.** Curiosity and ICM bonuses reward unpredictability,
   including stochastic transitions the agent cannot control. The corridor
   is deterministic, so the trap is absent here; in environments with
   exogenous noise these bonuses camp on the noise source. ICM's inverse
   model mitigates but does not eliminate it.

5. **Counts do not scale.** $N(s)$ needs a table (or hashing/discretisation
   in continuous spaces) and pays nothing for generalisation: two similar
   unvisited states both look novel. RND/curiosity exist precisely to buy
   generalisation at the price of the failure modes above.

6. **Bonus scale is environment-dependent.** $\beta=0.3$ against rewards of
   0/1 works here; the same value in a dense-reward task would swamp the
   extrinsic signal (the SAC/DDPG point mass would be done a disservice).
   First-goal steps (4,677 count-based) also improve markedly with a
   UCB-style behaviour rule $\arg\max_a[Q+\mathrm{bonus}]$ instead of
   bonus-in-reward-plus-$\varepsilon$-greedy; the formulation here is the
   simpler, slower one.

7. **Entropy explores locally.** The entropy policy's fast first arrival is
   a random-walk artefact of its uniform start on a 16-state chain; on a
   larger space its coverage would grow diffusively ($\sim\sqrt{t}$), not
   frontier-directed. Its retained entropy (0.530) is also a deployment
   cost: the final policy is still meaningfully stochastic.

8. **Timeouts are terminal here.** Episodes cut at 200 steps bootstrap
   nothing past the cap. In continuing tasks the same convention would bias
   values near the horizon; exploration bonuses interact with that bias
   (frontier states sit near timeouts).

## Applications

Count-based bonuses are the default in tabular and gridworld benchmarks and
the ancestor of pseudo-count density models for pixels. RND is the standard
large-scale exploration bonus for procedurally generated games (it scales
where tables cannot). ICM-style feature learning originated in visually rich
3D environments where raw-pixel prediction is hopeless. Entropy bonuses
survive inside actor-critic methods (SAC's temperature, PPO's entropy term)
as local policy-space exploration. Undirected $\varepsilon$-greedy remains
the baseline every bonus must beat — on this corridor, by 12 states of
coverage and one goal.

## References

- Strehl and Littman (2008), *An Analysis of Model-Based Interval
  Estimation for Markov Decision Processes*. MBIE-EB and the $1/\sqrt{N}$
  bonus rate.
- Tang, Houthooft, Folulco, Miconi, Zhang, Abbeel and Chen (2017),
  *#Exploration: A Study of Count-Based Exploration for Deep
  Reinforcement Learning*. Pseudo-counts from density models.
- Burda, Edwards, Storkey and Klimov (2019), *Exploration by Random Network
  Distillation*. RND; see also their *Large-Scale Study of Curiosity-Driven
  Learning* (2019), the systematic comparison of bonuses.
- Pathak, Agrawal, Efron and Darrell (2017), *Curiosity-Driven Exploration
  by Self-Supervised Prediction*. ICM and the inverse model.
- Schmidhuber (1991), *Curious Modeling of Predictable Environments*.
  Prediction-error curiosity in embryo.
- Mnih, Badia, Mirza et al. (2016), *Asynchronous Methods for Deep
  Reinforcement Learning*. The entropy-bonus actor-critic lineage.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  $\varepsilon$-greedy exploration and UCB in textbook form.
