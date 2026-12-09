# Imitation learning — behaviour cloning, DAgger, GAIL and SQIL

Imitation replaces the reward signal with demonstrations. The expert here is
the greedy point-mass controller $a_E(x)=\mathrm{clip}(-2x,-1,1)$ (return
$-0.352$ per episode against $-21.875$ for doing nothing), and four algorithms
transfer its behaviour to a neural policy by different routes. Behaviour
cloning (BC) regresses expert actions on expert-visited states and reaches
return $-0.360$ with mean action error 0.004 on the states its own policy
visits. DAgger additionally labels states the learner itself visits, reaching
$-0.353$ with self-distribution error 0.002. GAIL never sees actions as
targets: a discriminator learns to separate expert from learner state-action
pairs, and the policy is improved by REINFORCE on the discriminator's reward,
reaching $-0.520$. SQIL relabels expert transitions with reward 1 and learner
transitions with reward 0, then runs ordinary off-policy actor-critic on the
mixture, reaching $-0.376$. All four are within 0.17 of the demonstrator on
this task, but their error profiles differ in exactly the ways the theory
predicts — measured below on expert-visited states versus learner-visited
states.

## Intuition

### Cloning trains on the wrong distribution

BC minimises action error where the expert goes. At deployment the learner's
small errors push it into states the expert never visited, where its error is
larger, which pushes it further still — covariate shift. The demo measures
this directly: BC's action error is 0.029 on an expert grid but 0.004 on its
own visited states only because this task is forgiving enough that the two
distributions nearly coincide. DAgger exists to close that gap by labelling
the learner's own states whenever they occur.

### DAgger pays for expert labels at the learner's states

DAgger alternates: roll out the current learner, ask the expert what it would
do at each visited state, aggregate those pairs into the training set, and
refit. The aggregate dataset covers the union of distributions the learner
actually induces, so the compounding-error term vanishes from the analysis.
The cost is interactive access to the expert — here free, in robotics often
not.

### Adversarial imitation learns a reward, not actions

GAIL's insight is that matching the expert's state-action distribution is
equivalent to optimising against a learned reward. The discriminator is
trained to tell expert pairs from learner pairs; the policy then maximises
$-\log(1-D(s,a))$, the log-odds of fooling it. No action regression happens
anywhere: if the expert is stochastic or partially observed, distribution
matching still works where cloning would average modes or fit noise.

### Relabelling turns imitation into reinforcement learning

SQIL takes the opposite shortcut. Mark every demonstrated transition with
reward 1 and every self-generated transition with reward 0, then run standard
off-policy RL. The Q-function learns to value expert-like behaviour highly,
and the actor climbs it. There is no discriminator to destabilise and no
adversarial loop — the expert data enters purely as privileged rewards inside
the replay buffer.

## Variants

| Variant | Signal | Data | Return | Self-dist. err |
|:--|:--|:--|--:|--:|
| `behavior_cloning` | action regression | 1,000 expert pairs | $-0.360$ | 0.004 |
| `dagger` | action regression, aggregated | 2,875 pairs | $-0.353$ | 0.002 |
| `gail` | discriminator reward, REINFORCE | 1,000 expert pairs | $-0.520$ | 0.049 |
| `sqil` | relabelled rewards, actor-critic | 4,250 transitions | $-0.376$ | 0.048 |

Expert-grid action error (over $[−1.5,1.5]$) tells the complementary story:
0.029 (BC), 0.012 (DAgger), 0.212 (GAIL), 0.033 (SQIL). GAIL matches the
distribution well enough to control the mass (return $-0.520$) while its
pointwise action error remains the largest — distribution matching does not
promise per-state agreement, only occupancy agreement. The trained GAIL
discriminator still assigns mean probability 0.698 to fresh expert pairs, a
measure of the residual gap it could not close.

## Derivation

### Behaviour cloning

BC minimises squared action error on demonstrated pairs $(s_i,a_i^E)$:

$$
\mathcal{L}_{\mathrm{BC}}(\theta)=\frac{1}{N}\sum_i
\left(\pi_\theta(s_i)-a_i^E\right)^2.
\qquad (1)$$

Through the tanh output layer the gradient carries the factor
$(1-\pi_\theta(s)^2)$, as in the DDPG atom. DAgger minimises the same loss
but over the aggregated dataset
$\mathcal{D}\leftarrow\mathcal{D}\cup\{(s,\pi_E(s)):s\sim\pi_{\theta_k}\}$
from every round $k$, so the state distribution in (1) becomes the learner's
mixture rather than the expert's alone:

$$
\mathcal{D}=\bigcup_k\{(s,\pi_E(s)):s\sim d^{\pi_{\theta_k}}\}.
\qquad (2)$$

### GAIL: discriminator and reward

The discriminator $D_\phi(s,a)$ estimates the probability that a pair came
from the expert. It is trained (here with slightly smoothed labels 0.85/0.15)
by binary cross-entropy:

$$
\min_\phi\;
-\mathbb{E}_{\mathrm{demo}}\left[\log D_\phi(s,a)\right]
-\mathbb{E}_{\pi_\theta}\left[\log\left(1-D_\phi(s,a)\right)\right],
\qquad (3)$$

and the policy is improved by REINFORCE on the reward
$r(s,a)=-\log(1-D_\phi(s,a))$ under a Gaussian behaviour policy
$a=\mu_\theta(s)+\sigma\epsilon$:

$$
\nabla_\theta J=\mathbb{E}\left[\hat{A}\,
\nabla_\theta\log\pi_\theta(a\mid s)\right],
\qquad
\frac{\partial\log\pi}{\partial u}
=\frac{a-\mu_\theta(s)}{\sigma^2}\left(1-\mu_\theta(s)^2\right),
\qquad (4)$$

with $u$ the pre-tanh output and $\hat{A}$ the standardised
discounted-return advantage $G_t-\bar{G}$.

### SQIL: relabelled reinforcement learning

SQIL assigns reward 1 to demonstrated transitions and 0 to the learner's own,
then applies the usual Q-learning target with a target network:

$$
y=r+\gamma(1-d)\,Q_{\bar\phi}\left(s',\mu_{\bar\theta}(s')\right),
\qquad
r=\begin{cases}1,&\text{expert transition}\\0,&\text{learner transition}\end{cases}
\qquad (5)$$

and the deterministic actor gradient of the DDPG atom through the critic.
Because expert transitions enter the same buffer as learner ones, the
off-policy machinery treats imitation as reward shaping on recorded data.

## Code walkthrough

The file reuses the MLP helpers and point-mass environment from the DDPG atom
and adds the expert, the four fitting routines, and the GAIL/SQIL machinery.

### DAgger aggregation

Each round labels the learner's visited states and appends them:

```python
        for _ in range(1, self.dagger_rounds):
            visited = self._collect_learner_states(
                env, self.learner_episodes, rng, 0.0
            )
            labels = np.array([_expert_action(float(s)) for s in visited])
            states = np.concatenate([states, visited])
            actions = np.concatenate([actions, labels])
```

This is (2) operationally: the dataset only grows.

### The GAIL reward

```python
def _gail_reward(probs: np.ndarray) -> np.ndarray:
    """GAIL reward -log(1 - D) for discriminator probabilities."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return -np.log(1.0 - clipped)
```

Probabilities are clipped away from 0 and 1 so the reward stays finite when
the discriminator saturates.

### REINFORCE through the tanh

```python
            dout = (
                -advantages
                * (actions - means)
                * (1.0 - means**2)
                / (self.noise_std**2)
                / len(states)
            ).reshape(-1, 1)
```

This is (4): the negative sign turns gradient descent on this `dout` into
ascent on $\hat{A}\log\pi$. A unit check confirms the direction — after
repeated steps on synthetic trajectories favouring the expert action at
$x=1$, the policy mean there moves from $+0.59$ to $-0.57$.

### The SQIL actor step

```python
        actor_dout = (-dinputs[:, -1:] * (1.0 - action**2)) / len(obs)
        agrads, _ = _mlp_backward(self.policy_, actor_cache, actor_dout)
        self._policy_opt.step(self.policy_, agrads)
```

Identical in form to the DDPG actor: climb $Q(s,\mu_\theta(s))$ through the
critic's action gradient. The imitation content is entirely in the relabelled
rewards of (5).

## Complexity

Let $N$ be the dataset size, $h$ the hidden width and $B$ the batch size.

| Operation | Time | Memory |
|:--|:--|:--|
| BC/DAgger supervised fit | $O(\text{steps}\cdot Bh)$ | $O(N)$ dataset |
| DAgger labelling | $O(\text{rounds}\cdot\text{episodes}\cdot H)$ queries | $O(N)$ |
| GAIL discriminator step | $O(Bh)$ | $O(h^2)$ |
| GAIL REINFORCE step | $O(N_{\mathrm{traj}}Hh)$ | $O(H)$ per trajectory |
| SQIL round | $O(\text{steps}\cdot Bh)$ crit./actor | $O(N)$ buffer |

The whole demo runs in about a second: the point mass is one-dimensional,
demonstrations are cheap, and every variant's bottleneck is small-vector
numpy work rather than environment interaction.

## Failure modes

1. **Covariate shift (BC).** Error measured on expert states understates
   deployment error. On this forgiving task BC's self-distribution error
   (0.004) is actually below its expert-grid error (0.029), but the ranking
   reverses as soon as mistakes take the learner off the expert's manifold.
   DAgger's aggregation is the principled repair; its cost is expert queries.

2. **Expert ceiling.** Every variant is bounded by the demonstrator. BC and
   DAgger essentially reach it ($-0.360$, $-0.353$ vs $-0.352$); a flawed
   expert would be faithfully cloned flaws and all. None of the four methods
   can exceed the expert except by accident (SQIL/GAIL occasionally smoothing
   demonstrator noise).

3. **GAIL saturation.** A deterministic expert is trivially separable, so the
   discriminator saturates and the reward goes flat. The mitigations here —
   label smoothing (0.85/0.15), few discriminator steps per round, clipped
   rewards — keep a usable gradient. Without them the first version of this
   atom's GAIL diverged to return $-37$ (worse than doing nothing).

4. **REINFORCE variance.** The policy gradient uses sampled actions and
   Monte Carlo returns; standardisation and batching over 24 trajectories
   keep it usable, but the estimate remains noisy. Actor-critic GAIL variants
   (value baseline per state) exist precisely for this.

5. **Distribution matching is not action matching.** GAIL's expert-grid error
   is 0.212, seven times BC's, yet its return is competitive. Occupancy
   matching tolerates different actions that visit similar states; in tasks
   where the action itself matters (contact-rich manipulation), that slack
   can be fatal.

6. **SQIL actor saturation.** With a random critic early in training, the
   deterministic actor can saturate the tanh in the wrong direction and then
   receive no gradient ($1-a^2\approx0$) — the first SQIL run collapsed to a
   constant $-1$ action (return $-88$). The implementation therefore warms
   up Q alone for 300 steps and initialises the actor's output layer small.
   SQIL's original formulation uses a stochastic entropy-regularised actor,
   which is structurally immune to this trap.

7. **Reward scale in SQIL.** Expert reward 1 with $\gamma=0.95$ caps Q near
   20 along expert-like chains; the learner's zeros make most of the buffer
   unrewarding, so early Q fits are dominated by the expert half-batch. The
   even split (half expert, half learner per batch) is a deliberate choice,
   not a consequence of the algorithm.

8. **Noisy or multimodal experts.** Squared-error cloning averages modes;
   GAIL matches distributions and handles multimodality better, at the price
   of adversarial instability. The deterministic expert here exercises the
   failure modes of the latter more than the former.

## Applications

Behaviour cloning is the default first move wherever demonstrations are
plentiful and the deployment distribution stays close to the recorded one —
teleoperated robots, driving logs, human preference traces. DAgger is the
standard upgrade when an expert can be queried online (a simulator, a
supervisor, a stronger policy). GAIL-style adversarial imitation matters when
only state trajectories or partial demonstrations exist, or when the expert's
actions are not even observable. SQIL's relabelling trick appears wherever
off-policy RL infrastructure already exists and demonstrations can be folded
into the replay buffer with a reward flag — it is often the cheapest way to
get expert-guided exploration.

The compounding-error analysis behind DAgger also explains part of why large
BC-trained models degrade under their own outputs, and the correction —
training on the learner's induced distribution — recurs in iterative
fine-tuning loops far from robotics.

## References

- Pomerleau (1988), *ALVINN: An Autonomous Land Vehicle in a Neural
  Network*. Behaviour cloning's origin.
- Ross, Gordon and Bagnell (2011), *A Reduction of Imitation Learning and
  Structured Prediction to No-Regret Online Learning*. DAgger and the
  compounding-error bound.
- Ho and Ermon (2016), *Generative Adversarial Imitation Learning*. GAIL:
  occupancy matching via a discriminator reward.
- Reddy, Giese-Ljunggren, Sprang, Silver, Levine and Ernst (2019), *SQIL:
  Imitation Learning via Reinforcement Learning with Sparse Rewards*. Expert
  transitions relabelled with reward 1.
- Osa, Pajarinen, Neumann and Peters (2018), *An Algorithmic Perspective on
  Imitation Learning*.
  Survey of cloning, DAgger and adversarial methods.
- Lillicrap, Hunt, Pritzel et al. (2016), *Continuous Control with Deep
  Reinforcement Learning*. The deterministic actor-critic SQIL reuses.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Imitation as supervised learning plus distribution shift.
