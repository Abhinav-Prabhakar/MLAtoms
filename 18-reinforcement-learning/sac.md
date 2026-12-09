# Soft actor-critic — maximum entropy, twin critics and temperature tuning

Soft actor-critic (SAC) turns exploration into part of the objective. Instead
of maximising reward alone, the policy maximises reward plus a bonus for
entropy, weighted by a temperature $\alpha$. The bonus makes the optimal policy
stochastic: it spreads probability over every action that is nearly as good as
the best one, and concentrates only where the advantage is large compared with
$\alpha$. Two critics estimate the action values because a single critic
overestimates the actions the actor is about to prefer, and the minimum of two
independent estimates is a cheap correction. The temperature can be learned so
that the policy's entropy stays at a target that the user sets once.

This atom implements the continuous algorithm with a squashed-Gaussian actor on
one-dimensional actions, a single-critic ablation, the twin-critic version, an
automatic-temperature version, and a discrete-action version whose entropy term
is enumerated exactly. The continuous demo is a point mass on a line: the
position starts uniformly in $[-1.5,1.5]$, an action in $[-1,1]$ moves it by
half the action, and the reward is the negative squared next position. A greedy
heuristic that moves straight at the origin and stays scores $-0.352$ per
episode; doing nothing scores $-21.875$. After 3,000 environment steps all three
continuous variants settle close to the heuristic: returns of $-0.520$ (one
critic), $-0.566$ (twin critics) and $-0.504$ (automatic temperature). Their
mean actions at position $+1$ are $-0.85$, $-0.81$ and $-0.94$, and at position
$-1$ they are $+0.86$, $+0.88$ and $+0.93$. The automatic temperature falls from
1.0 to 0.021. The discrete variant learns the four-state fork: it puts
probability 1.000 on the optimal action in the start state and 0.702 in the
second state, within 0.090 of the exact policy values.

## Intuition

### Entropy is paid for, not added

The entropy bonus is not exploration noise. It is reward, bought at a price of
$\alpha$ per nat. An action that is one unit of reward worse than the best
action will be taken with probability proportional to
$\exp(-1/\alpha)$ relative to the best action. With $\alpha=0.2$ that ratio is
$\exp(-5)\approx0.007$, so the policy is nearly greedy but never quite
deterministic. With $\alpha=1$ the ratio is $0.37$ and the policy is visibly
stochastic. The temperature therefore interpolates between a greedy controller
at $\alpha\to0$ and a near-uniform policy at $\alpha\to\infty$, and the user
chooses where on that line to operate.

A stochastic optimal policy has a practical advantage: it explores in
proportion to how good the actions are. Actions that the critics believe are
good get sampled often, actions they believe are bad get sampled rarely, and
the sampling adapts as the critics improve. There is no $\epsilon$ to schedule
and no separate behaviour policy.

### The squashed Gaussian

Continuous SAC represents the policy as a Gaussian whose samples are passed
through $\tanh$, which maps them into the bounded action box $[-1,1]$. The
$\tanh$ is what makes the log-probability of the executed action different from
the log-probability of the Gaussian sample: probability mass is compressed near
the saturation points, and the density needs a Jacobian correction. Omitting
the correction quietly changes the entropy the actor optimises, because the
actor would maximise the entropy of the pre-tanh variable rather than of the
action that reaches the environment.

The reparameterisation writes the sample as $\mu+\sigma\epsilon$ with
$\epsilon$ standard normal, so gradients flow through the sample into $\mu$ and
$\sigma$. The actor loss is $\alpha\log\pi(a\mid s)-Q(s,a)$ evaluated at the
sampled action: the first term is the entropy price, the second is the critic's
valuation. Minimising it raises the probability of actions with high $Q$ and
low log-probability, which is exactly the trade-off the objective asks for.

### Two critics, one minimum

A critic trained on targets that contain a maximum overstates the value of the
best action, because noise that happens to be positive is selected and noise
that is negative is ignored. The actor then chases the overstated actions, and
the critic chases its own error. Keeping two critics with independent
initialisations and different minibatches, and using their pointwise minimum
for both the target and the actor loss, biases the estimate downwards enough to
cancel most of the selection effect. The cost is a second network and a slight
underestimation. The `sac` variant in this atom keeps one critic so the
contrast is visible; the published algorithm is the twin version.

### The temperature as a dual variable

Fixing $\alpha$ asks the user to guess the reward scale. If the rewards are
multiplied by ten, a fixed $\alpha$ becomes ten times weaker relative to them
and the policy turns greedy. The automatic variant treats the entropy target as
a constraint and $\alpha$ as its Lagrange multiplier: if the policy's entropy is
above the target, $\alpha$ falls and the entropy bonus weakens; if it is below,
$\alpha$ rises. The standard target is minus the action dimension, which for a
one-dimensional action is $-1$. The learned $\alpha$ then adapts to the reward
scale automatically, at the cost of one more feedback loop to keep stable.

## Variants

| Variant | Critics | Temperature | Actions | Demo task |
|:--|:--|:--|:--|:--|
| `sac` | one | fixed, 0.2 | squashed Gaussian | point mass |
| `twin_q` | two, minimum | fixed, 0.2 | squashed Gaussian | point mass |
| `automatic_temperature` | two, minimum | learned | squashed Gaussian | point mass |
| `sac_discrete` | two, minimum | fixed, 0.2 | categorical | fork |

The published soft actor-critic algorithm is the combination of twin critics and
automatic temperature. The variants here separate the ingredients so each one
can be measured on its own. All four share $\gamma=0.95$ (0.9 on the fork),
$\mathrm{Adam}$ at $3\times10^{-3}$, a hidden width of 32, batches of 64, a
replay buffer of 5,000 and soft target updates with $\tau=0.005$.

Continuous results, measured with the deterministic (mean) action over 13
starts:

| Variant | Return | $a(-1)$ | $a(0)$ | $a(1)$ | Mean $\sigma$ | $\alpha$ |
|:--|--:|--:|--:|--:|--:|--:|
| `sac` | $-0.520$ | $+0.860$ | $+0.102$ | $-0.847$ | 0.517 | 0.2 |
| `twin_q` | $-0.566$ | $+0.875$ | $+0.132$ | $-0.813$ | 0.497 | 0.2 |
| `automatic_temperature` | $-0.504$ | $+0.929$ | $+0.192$ | $-0.944$ | 0.254 | 0.021 |

The discrete variant puts probability 1.000 on right in state 0 and 0.702 on
left in state 1. Both are the optimal actions, and the exact value of the
learned policy is within 0.090 of the optimum (0.8800 and 1.0000). The residual
gap in state 1 is the entropy bonus at work: with $\alpha=0.2$ the policy is
paid to keep some probability on the suboptimal action, whose cost here is
small because it merely loops back to the start state.

## Derivation

### The soft Bellman equations

Augment the reward with the entropy of the policy at the current state. The
soft value of a policy $\pi$ is

$$
V^{\pi}(s)=\mathbb{E}_{\pi}\left[\sum_{t\ge0}\gamma^t
\left(r_t+\alpha\mathcal{H}\left(\pi(\cdot\mid s_t)\right)\right)\right],
\qquad (1)$$
where $\mathcal{H}$ is the Shannon entropy in nats. The soft action value
satisfies

$$
Q^{\pi}(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'\sim P(\cdot\mid s,a)}
\left[V^{\pi}(s')\right],
\qquad (2)$$
and the soft value can be written without the entropy notation as

$$
V^{\pi}(s)=\mathbb{E}_{a\sim\pi}\left[Q^{\pi}(s,a)
-\alpha\log\pi(a\mid s)\right].
\qquad (3)$$
This is an ordinary Bellman equation with a modified immediate reward, so the
usual contraction argument applies with the same discount factor. The optimal
soft policy is greedy with respect to the soft $Q$ function, which gives
$\pi^\star(a\mid s)\propto\exp(Q^\star(s,a)/\alpha)$: a Boltzmann distribution
with temperature $\alpha$.

### The actor objective

Approximating the Boltzmann policy with a parametric $\pi_\theta$, the actor
minimises the KL divergence to the Boltzmann distribution of the current
critic. Dropping terms that do not depend on $\theta$ gives the loss

$$
J_\pi(\theta)=\mathbb{E}_{s,\,a\sim\pi_\theta}
\left[\alpha\log\pi_\theta(a\mid s)-Q_\phi(s,a)\right].
\qquad (4)$$
By (3), minimising (4) is the same as maximising the soft value of the policy.
The expectation is taken over actions sampled from $\pi_\theta$ itself, which
is why a reparameterised sample is needed: the gradient must flow through the
action into the parameters.

### The squashed Gaussian and its log-density

Let the actor output a mean $\mu_\theta(s)$ and a log standard deviation
$\log\sigma_\theta(s)$, clamped to $[-5,2]$. With $\epsilon\sim\mathcal{N}(0,1)$
independent of $\theta$, the pre-tanh sample and the executed action are

$$
u=\mu+\sigma\epsilon,\qquad a=\tanh(u).
\qquad (5)$$
The density of $a$ follows from the change of variables $a=\tanh(u)$,
$da/du=1-a^2$:

$$
\log\pi(a\mid s)=\log\mathcal{N}(u;\mu,\sigma)
-\log\left(1-a^2\right).
\qquad (6)$$
The second term is the correction. It diverges as $|a|\to1$, which is correct:
a saturated action occupies a large interval of $u$, so its density in $a$ is
spread thin. The implementation adds $10^{-6}$ inside the logarithm for
numerical safety; at saturation the correction is large either way.

### Head gradients

Write the per-sample actor loss as
$\ell=\alpha\log\pi(a\mid s)-Q(s,a)$ with $a=\tanh(u)$ and
$u=\mu+\sigma\epsilon$, where $\epsilon$ is held fixed. Differentiating through
both the explicit dependence on $\mu$ and $\sigma$ and the dependence through
$u$ gives, for the Gaussian part,

$$
\frac{\partial}{\partial\mu}\log\mathcal{N}(u;\mu,\sigma)
+\frac{\partial u}{\partial\mu}
\frac{\partial}{\partial u}\log\mathcal{N}(u;\mu,\sigma)
=\frac{u-\mu}{\sigma^2}-\frac{u-\mu}{\sigma^2}=0,
\qquad (7)$$
so the Gaussian entropy does not depend on the mean, as it should. The
correction term contributes $2a$ through $u$, since
$-\log(1-\tanh^2 u)=2\log\cosh u$. Collecting the terms and using
$da/du=1-a^2$,

$$
\frac{\partial\ell}{\partial\mu}
=2\alpha a-\frac{\partial Q}{\partial a}\left(1-a^2\right),
\qquad (8)$$
$$
\frac{\partial\ell}{\partial\log\sigma}
=\alpha\left(-1+2a(u-\mu)\right)
-\frac{\partial Q}{\partial a}\left(1-a^2\right)(u-\mu).
\qquad (9)$$
The $-1$ in (9) is the derivative of the entropy with respect to the log
standard deviation. The equations are verified against finite differences in
the demo. When $\log\sigma$ is clamped, its gradient is masked to zero, which
is the correct subgradient of the clamp.

### Twin critics

With two critics $Q_{\phi_1}$ and $Q_{\phi_2}$ trained on different minibatches,
the target uses their pointwise minimum,

$$
\widehat{Q}(s,a)=\min\left(Q_{\bar\phi_1}(s,a),Q_{\bar\phi_2}(s,a)\right),
\qquad (10)$$
and the actor's $\partial Q/\partial a$ is taken through whichever critic attains
the minimum at the sampled action. The minimum of two noisy estimates is a
pessimistic estimate of the maximum, which is the direction of the classic
overestimation bias. The `sac` ablation uses $\widehat{Q}=Q_{\bar\phi_1}$ in
both places.

### Automatic temperature

Treat $\log\alpha$ as a parameter and minimise

$$
J(\alpha)=\mathbb{E}_{a\sim\pi}\left[-\alpha\log\pi(a\mid s)
-\alpha\bar{\mathcal{H}}\right],
\qquad (11)$$
where $\bar{\mathcal{H}}$ is the target entropy and the expectation is treated
as constant with respect to $\alpha$. Differentiating with respect to
$\log\alpha$ and using $d\alpha/d\log\alpha=\alpha$,

$$
\frac{\partial J}{\partial\log\alpha}
=\alpha\,\mathbb{E}\left[-\log\pi(a\mid s)-\bar{\mathcal{H}}\right],
\qquad (12)$$
so gradient descent on $\log\alpha$ (absorbing the positive factor $\alpha$
into the step size) moves the temperature down when the entropy is above target
and up when it is below. The implementation applies exactly this sign rule and
clamps $\log\alpha$ to $[-10,5]$. The default target is minus the action
dimension.

### The discrete version

For a categorical policy over $m$ actions, the entropy and the soft value are
finite sums, so nothing needs sampling:

$$
V(s)=\sum_a\pi(a\mid s)\left[Q(s,a)-\alpha\log\pi(a\mid s)\right],
\qquad (13)$$
$$
J_\pi(\theta)=\sum_a\pi_\theta(a\mid s)
\left[\alpha\log\pi_\theta(a\mid s)-Q(s,a)\right].
\qquad (14)$$
If $\pi=\mathrm{softmax}(z)$, then $\partial\pi_a/\partial z_b
=\pi_a(\delta_{ab}-\pi_b)$, and differentiating (14) gives

$$
\frac{\partial J_\pi}{\partial z_b}
=\pi_b\left[\alpha\log\pi_b-Q_b-J_\pi\right].
\qquad (15)$$
The bracket is the per-action advantage of action $b$ relative to the current
mixture: actions whose $\alpha\log\pi-Q$ is below the average receive a
negative gradient and their logits rise. The demo checks (15) against finite
differences. Enumerating all actions is exact for small action spaces; the
original discrete SAC samples actions with a Gumbel-softmax relaxation, which
is needed when $m$ is large.

### Soft target updates

The critic target uses lagged copies $\bar\phi$ of the critic parameters,
updated by Polyak averaging,

$$
\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi,
\qquad (16)$$
with $\tau=0.005$ in the demo. The lag makes the target a slowly moving
regression target and breaks the feedback loop between the critic and its own
bootstrap.

## Code walkthrough

The file defines the two environments, a small MLP with manual backpropagation
and Adam over parameter dictionaries, the replay buffer, and the `SAC` class
with separate continuous and discrete update paths.

### The squashed log-density

`_squashed_logp` is equation (6) with a numerical floor:

```python
    std = np.exp(logstd)
    gaussian = (
        -0.5 * ((pre_tanh - mean) / std) ** 2
        - logstd
        - 0.5 * np.log(2.0 * np.pi)
    )
    return gaussian - np.log(1.0 - action**2 + 1e-6)
```

The $10^{-6}$ keeps the logarithm finite when the sample saturates. It slightly
understates the correction at extreme saturation, where the true value is
already large, so the bias is negligible next to the term itself.

### The head gradients

`_actor_head_gradients` computes (8) and (9) for a batch. The critic gradient
$\partial Q/\partial a$ arrives as an argument, because it comes from
backpropagating a unit vector through whichever critic attains the minimum.

```python
    dmean = alpha * (2.0 * action) - dq_da * slack
    dlogstd = alpha * (-1.0 + 2.0 * action * (pre_tanh - mean))
    dlogstd = dlogstd - dq_da * slack * (pre_tanh - mean)
    return dmean, dlogstd
```

`slack` is $1-a^2$, the derivative of $\tanh$. The two lines for `dlogstd` are
(9) split so the entropy part and the critic part stay readable.

### The continuous update

`_update_continuous` has four blocks: target, critics, actor, temperature,
then the soft update. The target samples the next action from the current actor
and evaluates the target critics at it:

```python
        next_q = _combine_q(next_q1, next_q2, twin=self.twin)
        target = rewards + self.gamma * (~dones) * (
            next_q - self.alpha_ * next_logp[:, 0]
        )
```

`_combine_q` returns the pointwise minimum when `twin` is set and the first
critic otherwise, which is the whole difference between `sac` and `twin_q` in
the target. The critics are then regressed onto `target` with the mean squared
error gradient $2(Q-y)/N$.

For the actor, the gradient through $Q$ is routed through the minimising
critic only:

```python
        dmean, dlogstd = _actor_head_gradients(
            mean, logstd, noise, self.alpha_, dq_da.reshape(-1, 1)
        )
        inside = (raw_logstd > self.logstd_min) & (raw_logstd < self.logstd_max)
        dout = np.concatenate([dmean, dlogstd * inside], axis=1) / count
```

`inside` masks the log-standard-deviation gradient where the clamp is active.
The sampled action is recomputed with fresh noise, independent of the noise
used for the target, so the actor gradient is not correlated with the target
noise.

The temperature update is equation (12) as a sign rule:

```python
        if self.auto_alpha:
            logp = _squashed_logp(pre_tanh, mean, logstd)[:, 0]
            grad = float(np.mean(-logp - self.target_entropy))
            self.log_alpha_ = float(
                np.clip(self.log_alpha_ - self.lr * grad, -10.0, 5.0)
            )
            self.alpha_ = float(np.exp(self.log_alpha_))
```

`logp` here is the actor's own sample from this update, treated as a constant.
If the mean of $-\log\pi$ exceeds the target entropy, `grad` is positive and
$\log\alpha$ decreases.

### The discrete gradient

`_discrete_actor_gradient` is equation (15). The per-action term is
$\alpha\log\pi_a-Q_a$, the loss is its probability-weighted average, and the
gradient is the probability times the centred term:

```python
    per_action = alpha * np.log(probs + 1e-12) - q_values
    loss = np.sum(probs * per_action, axis=-1, keepdims=True)
    return probs * (per_action - loss)
```

The discrete target enumerates the soft value (13) under the target critics and
the current actor at the next state. No action is sampled for either the actor
loss or the target, which removes one source of variance relative to the
continuous version.

### Soft targets

Both update paths end with the same Polyak averaging:

```python
            for key in targets[index]:
                targets[index][key] = (1.0 - self.tau) * targets[index][key] + (
                    self.tau * qparams[index][key]
                )
```

The target dictionaries are separate copies, never aliases of the online
parameters, so the averaging actually lags.

## Complexity

Let $d$ be the observation dimension, $h$ the hidden width, $N$ the batch size
and $m$ the action count (discrete case).

| Operation | Time | Memory |
|:--|:--|:--|
| Actor forward | $O(Ndh)$ | $O(Nh)$ |
| Critic forward | $O(N(d+1)h)$ | $O(Nh)$ |
| One continuous update | $O(Ndh)$ | $O(Nh)$ plus replay |
| One discrete update | $O(N(dh+hm))$ | $O(Nm)$ |
| Replay | $O(1)$ per transition | $O(Cd)$ for capacity $C$ |
| Parameters | $O(hd+h^2)$ per network | three networks plus targets |

The demo uses $d=1$, $h=32$, $N=64$ and 3,000 steps per variant, of which 2,501
produce a gradient update after the 500-step warmup. The whole demo, including
the discrete variant and the finite-difference checks, runs in a few seconds.
The twin critics roughly double the critic cost relative to the single-critic
ablation; the actor dominates nothing here because the networks are tiny.

## Failure modes

1. **Omitting the tanh correction.** Without the $-\log(1-a^2)$ term the actor
   optimises the entropy of the pre-tanh variable. Near saturation that entropy
   can grow while the entropy of the executed action shrinks, so the policy
   becomes more deterministic than the temperature intends and the constraint in
   the automatic variant is measured on the wrong quantity.

2. **Temperature and reward scale.** A fixed $\alpha$ is only meaningful
   relative to the reward scale. Reward multiplied by ten divides the effective
   temperature by ten. The automatic variant fixes this; a fixed-$\alpha$ run
   must retune $\alpha$ whenever the rewards are rescaled.

3. **Overestimation with one critic.** The `sac` ablation takes the maximum
   implicitly through the actor loss, so positive critic noise is selected.
   On this task the effect is small because the rewards are bounded and the
   episodes short; on longer-horizon tasks it is the standard divergence route
   that the twin minimum exists to block.

4. **Underestimation with two critics.** The minimum is biased downwards. With
   a large $\alpha$ the actor loss can prefer actions the critics merely agree
   are acceptable over actions one critic rates highly, which slows learning in
   tasks where the best action is only visible to one critic early on.

5. **Log-standard-deviation clamp.** Clamping to $[-5,2]$ bounds the entropy of
   the Gaussian part between about $-3.6$ and $2.6$ nats per dimension before
   the tanh correction. A target entropy outside that range cannot be reached,
   and the automatic temperature will saturate at its own bound trying.

6. **Saturation.** When $|\mu|$ grows, $\tanh$ saturates, $1-a^2\to0$, and both
   the critic gradient and the correction gradient through the action vanish.
   The policy then stops learning about the saturated action even though its
   log-probability is still changing. Small mean initialisation and the entropy
   term keep the demo away from this regime.

7. **Target lag.** A large $\tau$ makes the target chase the online critic and
   reintroduces the feedback loop; a small $\tau$ slows credit assignment
   because the values being regressed towards describe an old policy. The demo's
   $0.005$ is the usual compromise.

8. **Replay staleness.** The buffer holds transitions from policies spanning the
   whole run. Off-policy correctness makes this legal, but early transitions
   come from the random policy and their share of each batch falls only as the
   buffer fills. In the demo the buffer is larger than the number of steps, so
   the oldest random transitions are never evicted.

9. **Termination versus truncation.** The point-mass episodes end at a fixed
   horizon and the code treats that as terminal. That is the definition of this
   task, but in a continuing task the same bit would need to bootstrap, and
   confusing the two biases every value near the horizon.

10. **Discrete enumeration cost.** The exact discrete objective costs $O(m)$ per
    state in the target and the actor loss. Fine for two actions, wasteful for
    thousands. The sampled Gumbel-softmax version trades that cost for variance.

11. **Alpha feedback delay.** The temperature is updated from the current
    batch's log-probabilities, which were produced by the pre-update actor. A
    large temperature learning rate makes $\alpha$ oscillate around the value
    that holds the entropy at target; the demo uses the actor's rate for
    $\log\alpha$, so the loop is slow relative to the policy.

## Applications

SAC is a standard off-policy algorithm for continuous control: robotics,
locomotion and manipulation benchmarks, and any setting where samples are
expensive and a stochastic policy is acceptable. The entropy bonus gives it
robust exploration without a hand-tuned noise process, and the twin critics
make it markedly more stable than a single-critic actor-critic at the same
sample count. The automatic temperature is why it is usually run without a
reward-scale search.

The same maximum-entropy objective appears in soft Q-learning and in
energy-based interpretations of imitation, where the policy is read off as a
Boltzmann distribution over an energy. The discrete variant applies wherever
the action space is a small set — game moves, bidding choices, treatment
regimes — and the exact entropy removes the sampling variance that the
continuous version cannot avoid.

In language-model fine-tuning the $\alpha\log\pi$ term plays the same role as
the KL penalty to a reference policy in PPO-based RLHF, with the temperature
controlling how far the policy may drift from uniform. The twin-critic
correction has no direct analogue there, because the reward model is trained
on preferences rather than bootstrapped.

## References

- Haarnoja, Zhou, Abbeel and Levine (2018), *Soft Actor-Critic Algorithms and
  Applications*. The maximum-entropy objective and the twin critics.
- Haarnoja, Tang, Abbeel, Levine and Haarnoja (2018), *Reinforcement Learning
  with Deep Energy-Based Policies*. The soft Bellman equations.
- Christodoulou (2019), *Soft Actor-Critic for Discrete Action Settings*. The
  enumerated discrete objective.
- Fujimoto, van Hoof and Meger (2018), *Addressing Function Approximation Error
  in Actor-Critic Methods*. Clipped double Q-learning.
- Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*. The
  optimiser used throughout.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Off-policy learning, replay and the deadly triad.
