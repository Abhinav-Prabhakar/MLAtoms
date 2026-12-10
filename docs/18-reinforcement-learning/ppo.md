# PPO — clipped surrogates, KL control and constraints

PPO answers a practical question: how far should one policy update move? A
policy-gradient step is only as good as the batch it was estimated from, and a
step that is small in parameter space can be enormous in probability space.
TRPO turns the question into a constrained optimisation and solves it with a
Fisher-matrix step. PPO keeps the trust-region idea but replaces the constraint
with a first-order surrogate: either clip the probability ratio or subtract a KL
penalty. The result needs only gradients, which is why it became the default
policy optimiser for continuous control, games and language models.

This atom implements five variants on a tabular softmax actor and a tabular
critic. `clip` uses the clipped surrogate; `kl_penalty` uses an unclipped
surrogate with a fixed KL penalty; `adaptive_kl` adjusts the penalty towards a
target divergence; `recurrent_ppo` adds the previous observation to the policy's
state; `ppo_lagrangian` adds a cost critic and a multiplier for a constraint.
Three environments separate the mechanisms: the four-state fork from the
actor-critic atom, a two-step cue-delay task, and a one-state constrained
bandit.

On the fork, all three unconstrained variants choose the optimal action in both
states after 200 updates. `clip` reaches $\pi(\text{right}\mid 0)=0.996$ and
$\pi(\text{left}\mid 1)=0.966$; its critic is within 0.0056 of the exact value
of the learned policy, and that value is within 0.0154 of the optimum. The KL
variants land within 0.016 of the optimum, and the peak mean divergence of any
update is 0.0024, below the 0.01 target. On the cue-delay task, a memoryless
policy scores 0.090 and `recurrent_ppo` scores 0.900. On the constrained bandit,
the unconstrained policy takes the risky arm with probability 0.948 and pays
cost 0.948; the Lagrangian policy takes it with probability 0.395 and pays
0.395, at a reward of 0.698 instead of 0.974. Its multiplier medians at 0.521,
close to the exact price of the constraint, 0.5.

## Intuition

### The ratio measures the step

The batch was collected under an old policy $\pi_{\mathrm{old}}$. The new policy
assigns a different probability to every action, and the ratio

$$
r_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
\qquad (1)$$

records how much the probability of the action that was actually taken has
changed. At $\theta=\theta_{\mathrm{old}}$ the ratio is one. The surrogate
objective multiplies the ratio by the advantage and averages over the batch. Its
gradient at the old parameters is the ordinary policy gradient, because the
derivative of the ratio brings down the score of the new policy, which equals
the old score at that point. The ratio is therefore a local model: it is a
first-order approximation of the new objective, and it is only trustworthy near
one.

Without a limit, the model can be exploited. If an action had a positive
advantage, the surrogate grows without bound as its probability grows, even
though the true objective is bounded by the largest possible return. The extra
growth is an artefact of extrapolating a local model. A trust region says: trust
the model inside a small interval around the old policy, and ignore it outside.

### Clipping removes the incentive to extrapolate

The clipped objective takes the minimum of the unclipped surrogate and a version
whose ratio is clamped to $[1-\epsilon,1+\epsilon]$. For a positive advantage,
the objective is flat once the ratio exceeds $1+\epsilon$, so moving further
earns nothing and the gradient is zero. For a negative advantage, the objective
is flat once the ratio falls below $1-\epsilon$, for the same reason. Inside the
interval the gradient is the ordinary advantage-weighted score.

The asymmetry matters. The clip never blocks a move back towards the old policy:
a bad action whose probability has already fallen below $1-\epsilon$ can still
recover, and the gradient returns as soon as it does. What the clip removes is
the reward for pushing further in the direction the update was already going.
That is the direction in which the local model is least trustworthy.

The clip is not a hard constraint. It is applied per sample, and a batch of
clipped samples can still move the policy a long way, especially after several
epochs on the same data. The usual safeguard is to measure the mean KL after
each epoch and stop early. This atom does not early-stop; the demo's peak
divergence is small enough that the omission does not matter, and the failure
modes discuss what happens when it does.

### KL penalties are a soft trust region

Instead of clipping, subtract a penalty proportional to the divergence between
the old and new policies. The penalty is zero at the start of the update and
grows as the policy moves. Its gradient is a restoring force towards the old
policy, weighted by the coefficient $\beta$. A large $\beta$ makes the update
timid; a small one makes it unconstrained. The adaptive variant measures the
divergence after each update and raises $\beta$ when it is above target and
lowers it when it is below. That turns a hyperparameter into a feedback loop,
though the loop still has a target, bounds and a measurement delay.

The direction of the divergence is a choice. This atom uses
$\mathrm{KL}(\pi_{\mathrm{old}}\,\|\,\pi_\theta)$, which heavily penalises
losing probability mass that the old policy had. That is the quantity that
controls the variance of the importance weights: an action the old policy
sampled often but the new policy almost never samples would produce an enormous
ratio. The reverse divergence behaves differently and is not a drop-in
replacement.

### The critic and the memory

The advantage is estimated with generalised advantage estimation, which mixes
one-step TD errors with a trace parameter $\lambda$. The critic is trained on
the same batch with the TD($\lambda$) return as its target. The actor's
advantage is held fixed during the epochs, so the ratio is the only thing that
changes within an update; the critic moves underneath it.

A memoryless policy cannot solve a task in which the cue has already
disappeared. The smallest fix is to give the policy the previous observation as
well as the current one, which makes the state the pair
$(s_t,s_{t-1})$. This is observation stacking, the same trick as frame stacking
in Atari. It is a finite memory, not a learned recurrence: it cannot compress an
arbitrary history, but it is exact for tasks whose relevant past is one step
long, and it needs no backpropagation through time.

### Constraints have a price

A constrained problem asks for reward subject to a cost. The Lagrangian adds the
cost to the reward with a multiplier $\lambda$: the agent maximises
$r-\lambda c$, and $\lambda$ is raised when the cost exceeds its limit and
lowered when it is below. The multiplier is a price. At the optimum it equals
the marginal reward that must be given up to satisfy the constraint. In the
one-state bandit the exact price is $0.5$: the risky arm pays one unit of cost
for half a unit of extra reward, so a multiplier below $0.5$ makes risk
attractive and one above $0.5$ makes it repulsive.

## Variants

| Variant | Policy objective | Extra state | Demo task |
|:--|:--|:--|:--|
| `clip` | $\min(rA,\mathrm{clip}(r)A)$ | none | fork |
| `kl_penalty` | $rA-\beta\,\mathrm{KL}$ | fixed $\beta$ | fork |
| `adaptive_kl` | $rA-\beta\,\mathrm{KL}$ | adaptive $\beta$ | fork |
| `recurrent_ppo` | clipped surrogate | previous observation | cue delay |
| `ppo_lagrangian` | clipped, $A-\lambda C$ | cost critic and $\lambda$ | bandit |

The three unconstrained variants share the actor, the critic, the GAE parameter,
the epoch count and the episode budget. `clip` reads `clip` and ignores
`beta`; the KL variants read `beta` and ignore `clip`. `adaptive_kl` also reads
`target_kl`, `kl_factor`, `beta_min` and `beta_max`. `recurrent_ppo` uses the
clipped objective and widens the policy table to $n^2$ rows. `ppo_lagrangian`
uses the clipped objective, requires an environment with a `cost` method, and
adds a cost critic, a multiplier and the `cost_limit` and `lagrangian_lr`
settings.

The fork results below use 200 iterations, 8 episodes per iteration, 4 epochs,
$\gamma=0.9$, $\lambda=0.95$ and a learning rate of 0.2. The policy column is
$\pi(\text{right}\mid 0)$ and $\pi(\text{left}\mid 1)$; the errors are measured
against exact linear solves.

| Variant | Policy | Critic error | Policy error | Extra |
|:--|:--|--:|--:|:--|
| `clip` | 0.996 / 0.966 | 0.0056 | 0.0154 | peak KL 0.0024 |
| `kl_penalty` | 0.996 / 0.966 | 0.0129 | 0.0145 | $\beta=0.5$ |
| `adaptive_kl` | 0.996 / 0.966 | 0.0055 | 0.0158 | $\beta=10^{-4}$ |

The KL variants are almost indistinguishable from the clipped one on this task.
The updates never approach the trust region, so the penalty and the clip are
inactive after the first few iterations; the adaptive coefficient decays to its
floor because the measured divergence is far below the target. The direct checks
in the demo exercise the clipping boundary and the penalty gradient, where the
training data does not.

The cue-delay task uses 120 iterations, 16 episodes, 4 epochs and a learning
rate of 0.05. A memoryless `clip` policy scores 0.090, which is sampling noise
around the chance level of zero: the decision observation is always zero, so the
policy cannot tell the two cues apart. `recurrent_ppo` scores 0.900. Its decision
rows put probability 0.954 on action 0 after cue 0 and 0.950 on action 1 after
cue 1, so it errs on about five per cent of episodes.

The bandit uses 300 iterations, 64 episodes and a learning rate of 0.02. The
unconstrained policy takes the risky arm with probability 0.948, earns 0.974 and
pays cost 0.948. The Lagrangian policy takes it with probability 0.395, earns
0.698 and pays 0.395. The exact constrained optimum is $p=0.4$ with reward
$0.5+0.5(0.4)=0.7$, so the learned policy is close. The multiplier is reported
as the median over the last 100 iterations, 0.521, because its instantaneous
value is a noisy sample of the price; the exact price is 0.5.

## Derivation

### The surrogate objective

Write the ratio as in (1). The policy gradient theorem gives

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\pi_\theta}
\left[A^{\pi_\theta}(S,A)\nabla_\theta\log\pi_\theta(A\mid S)\right],
\qquad (2)$$

where $A^{\pi_\theta}=Q^{\pi_\theta}-V^{\pi_\theta}$. Multiplying and dividing
by the old action probability turns the expectation under the new policy into
one under the old policy:

$$
\nabla_\theta J(\theta)\big|_{\theta_{\mathrm{old}}}
=\mathbb{E}_{\pi_{\mathrm{old}}}
\left[r_t(\theta_{\mathrm{old}})A_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\big|_{\theta_{\mathrm{old}}}\right]
=\mathbb{E}_{\pi_{\mathrm{old}}}\left[A_t\nabla_\theta\log\pi_\theta
(a_t\mid s_t)\big|_{\theta_{\mathrm{old}}}\right].
\qquad (3)$$

The surrogate

$$
L(\theta)=\mathbb{E}_{\pi_{\mathrm{old}}}\left[r_t(\theta)A_t\right]
\qquad (4)$$

has the same gradient at $\theta_{\mathrm{old}}$. The advantage is treated as a
constant: it was computed with the old critic on the old batch and is not
differentiated with respect to the new policy. That stop-gradient is what makes
the surrogate a local model rather than the true objective.

### The clipped objective

Define the clamp $\mathrm{clip}(x,l,u)=\min(\max(x,l),u)$. The clipped surrogate
is

$$
L^{\mathrm{clip}}(\theta)
=\mathbb{E}\left[\min\left(r_t(\theta)A_t,\,
\mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\right)\right].
\qquad (5)$$

For $A_t>0$ the minimum is $A_t\min(r_t,1+\epsilon)$: the objective rises
linearly with the ratio, then flattens. For $A_t<0$ the minimum is
$A_t\max(r_t,1-\epsilon)$: the objective falls as the ratio falls, then flattens
at the lower edge. In both cases the flat region has zero gradient, so the
update stops being rewarded for moving further away.

### The gradient

For a tabular softmax, let $z(s)$ be the logits at state $s$ and
$\pi_\theta(a\mid s)=\mathrm{softmax}(z(s))_a$. The derivative of the taken
action's probability is

$$
\frac{\partial\pi_\theta(a_t\mid s_t)}{\partial z(s_t)}
=\pi_\theta(a_t\mid s_t)\left(e_{a_t}-\pi_\theta(\cdot\mid s_t)\right),
\qquad (6)$$

where $e_{a_t}$ is the one-hot vector at the taken action. Since
$r_t=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$, the gradient of
the unclipped surrogate is

$$
\nabla_{z(s_t)}L
=A_t\,r_t\left(e_{a_t}-\pi_\theta(\cdot\mid s_t)\right).
\qquad (7)$$

Inside the trust region the clipped objective has the same gradient; outside it
the gradient is zero. The implementation multiplies (7) by a boolean mask that
encodes the two flat cases. The mask depends on the sign of the advantage, which
is why the same ratio can be active for one sample and clipped for another.

### KL penalties

The penalised objective is

$$
L^{\mathrm{KL}}(\theta)
=\mathbb{E}\left[r_t(\theta)A_t\right]
-\beta\,\mathbb{E}\left[
\mathrm{KL}\left(\pi_{\mathrm{old}}(\cdot\mid s_t)
\,\|\,\pi_\theta(\cdot\mid s_t)\right)\right].
\qquad (8)$$

At a single state, with old probabilities $o$ and new probabilities $p$,

$$
\mathrm{KL}(o\,\|\,p)=\sum_a o_a\log\frac{o_a}{p_a},
\qquad
\frac{\partial}{\partial z_b}\left[-\beta\,\mathrm{KL}(o\,\|\,p)\right]
=\beta\left(o_b-p_b\right).
\qquad (9)$$

The penalty therefore adds $\beta(o-p)$ to the logit gradient at every visited
state. It pulls the new distribution back towards the old one, with a force
proportional to the difference. The coefficient is adapted after each update:

$$
\beta\leftarrow\min(\beta_{\max},f\beta)
\ \text{if}\ \mathrm{KL}>f\delta,
\qquad
\beta\leftarrow\max(\beta_{\min},\beta/f)
\ \text{if}\ \mathrm{KL}<\delta/f,
\qquad (10)$$

where $\delta$ is the target, $f$ the factor, and the two bounds stop the
coefficient running away. Between the thresholds the coefficient is unchanged. A
target of 0.01 with $f=1.5$ means that a measured divergence above 0.015 raises
the penalty and one below 0.0067 lowers it.

### Advantages and the critic

The advantage is the generalised advantage estimate. With
$\delta_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)$,

$$
A_t=\sum_{k=0}^{T-t-1}(\gamma\lambda)^k\delta_{t+k}.
\qquad (11)$$

The sum stops at the end of the episode. Setting $\lambda=0$ gives the one-step
TD error; setting $\lambda=1$ gives the Monte Carlo advantage minus the
baseline. The trace is reset at every episode boundary because the implementation
calls the estimator once per episode.

The critic is a table $w_s$. Its target is the TD($\lambda$) return
$G_t=A_t+w_{s_t}$, so the semi-gradient update, averaged over a batch of $N$
transitions, is

$$
w_s\leftarrow w_s+\alpha_c\,\frac{1}{N}\sum_{t:\,s_t=s}A_t,
\qquad (12)$$

where the sum runs over the transitions whose state is $s$. A state that is
visited more often receives a proportionally larger total update, because each
of its transitions contributes the same amount. For $\lambda=0$ this is the
ordinary TD update; for $\lambda=1$ it is the Monte Carlo update. The cost critic
in the Lagrangian variant uses the same estimator with the cost in place of the
reward.

### Memory as part of the state

A memoryless policy sees only $s_t$. The recurrent variant sees the pair

$$
u_t=(s_t,s_{t-1}),\qquad s_{-1}=s_0,
\qquad (13)$$

and the policy table is indexed by $u_t$ instead of $s_t$. The table has $n^2$
rows, one for each pair of observations. The previous observation is reset to
the first observation of the episode, so no information crosses an episode
boundary. The critic remains a function of $s_t$ alone in every variant. That is
exact on the fork and the bandit, where the observation is the state. On the cue
task it aliases the two possible hidden contexts into one value, so the baseline
at the decision step cannot distinguish a state that is about to pay well from
one that is about to pay badly. The aliasing adds variance to the first-step
advantage estimates without biasing the second-step credit, which is where the
reward arrives. The simplification keeps the critic tabular and isolates the
memory effect in the policy.

This is exact when the task is a finite-memory POMDP whose sufficient statistic
is one step of history. It is not a general recurrence: a task that needs the
whole prefix would require a learned hidden state and backpropagation through
time. The demo chooses the finite-memory case so that the memory mechanism is
visible in isolation.

### The Lagrangian

A constrained problem is

$$
\max_\theta\ \mathbb{E}_{\pi_\theta}[R]
\quad\text{subject to}\quad
\mathbb{E}_{\pi_\theta}[C]\le d.
\qquad (14)$$

The Lagrangian relaxes the constraint with a multiplier $\lambda\ge0$:

$$
L(\theta,\lambda)
=\mathbb{E}_{\pi_\theta}\left[R-\lambda\left(C-d\right)\right].
\qquad (15)$$

For fixed $\lambda$, the policy gradient uses the advantage
$A_t-\lambda C_t$, where $C_t$ is the cost advantage from the cost critic. The
multiplier is updated by projected gradient ascent on the dual:

$$
\lambda\leftarrow
\max\left(0,\lambda+\eta\left(\mathbb{E}_{\pi_\theta}[C]-d\right)\right).
\qquad (16)$$

If the cost exceeds the limit, $\lambda$ rises and the risky actions become less
attractive; if it is below, $\lambda$ falls. The projection keeps the price
non-negative. The update is slow relative to the policy because it uses the same
batch's cost estimate and because the two updates interact.

In the bandit, the reward is $0.5+0.5p$ and the cost is $p$, where $p$ is the
probability of the risky arm. The Lagrangian is
$0.5+\lambda d+p(0.5-\lambda)$. If $\lambda<0.5$ the coefficient of $p$ is
positive and the optimum is $p=1$; if $\lambda>0.5$ it is negative and the
optimum is $p=0$; at $\lambda=0.5$ every $p$ is optimal and the constraint picks
$p=d=0.4$. The exact solution is therefore

$$
\lambda^\star=0.5,\qquad p^\star=0.4.
\qquad (17)$$

The demo's median multiplier 0.521 and policy 0.395 are close to both values.

### Exact evaluation

The fork is small enough to evaluate a policy exactly. Restricted to the
non-terminal states, with $P^\pi$ the transition matrix averaged over the
policy's actions and $r^\pi$ the expected reward vector,

$$
V^\pi=\left(I-\gamma P^\pi\right)^{-1}r^\pi.
\qquad (18)$$

The demo uses this solve to measure the critic error against the value of the
learned policy and the policy error against the optimal value. Neither number
contains sampling noise.

## Code walkthrough

The file is organised around `PPO`, with three environments, two estimators
(`_gae` and `_surrogate_gradient`), and two schedule helpers (`_adapt_beta` and
`_lagrangian_step`). The policy is a table of logits, the reward critic is a
table of values, and the cost critic is a second table of values.

### The clipped surrogate

`_surrogate_gradient` computes the new log-probabilities, the ratio and the
gradient for one epoch. The clip is a boolean mask whose comparison depends on
the sign of the advantage.

```python
    if clip is None:
        coefficient = advantages * ratio
    else:
        active = np.where(
            advantages >= 0.0,
            ratio <= 1.0 + clip,
            ratio >= 1.0 - clip,
        )
        coefficient = advantages * ratio * active
```

For a positive advantage the sample is active while the ratio is at most
$1+\epsilon$; for a negative advantage it is active while the ratio is at least
$1-\epsilon$. Multiplying by `active` zeroes the gradient in the flat region.
The result is the gradient of the min form, not of the clipped ratio alone: the
clipped ratio's own gradient would keep pushing at the boundary, which is the
behaviour the min is designed to remove.

The gradient itself is the softmax Jacobian times the coefficient. `np.add.at`
accumulates the contributions of repeated states, and dividing by `count` turns
the sum into the mean over the batch.

```python
    np.add.at(
        gradient,
        indices,
        coefficient[:, None] * (onehot - probs) / count,
    )
```

`onehot - probs` is $e_{a_t}-\pi_\theta$, and `coefficient` is
$A_t r_t$ inside the region. The same routine computes the mean KL for the
diagnostic and, when `beta` is positive, adds the penalty gradient.

```python
    if beta > 0.0:
        np.add.at(gradient, indices, beta * (old_probs - probs) / count)
    return gradient, kl
```

The penalty uses the full old distribution, not just the taken action's
probability, because the KL sums over all actions. The `1e-12` inside the
logarithm guards against a probability that underflows to zero.

### Collection and the terminal mask

`_collect` runs the episodes, stores the old probabilities and log-probabilities,
and computes the advantages after the episode ends. The terminal mask is applied
once, before every estimator sees the next value.

```python
            values = w[obs_array]
            next_values = w[next_array] * (~done_array)
            adv = _gae(
                reward_array, values, next_values, done_array, self.gamma, self.lam
            )
            ret = adv + values
```

A terminal transition contributes its reward but not its next value: the value
after termination is zero. A truncated episode is different. If the step cap is
reached without `done`, the mask is one and the advantage bootstraps from the
critic's value of the last next state. The distinction is the same one that
matters in the actor-critic atom, and it is easy to get wrong because both cases
end the loop.

The old log-probability is stored at collection time, not recomputed during the
epochs:

```python
                ep_probs.append(probs)
                ep_logp.append(float(np.log(probs[action])))
```

Recomputing it after an update would set the ratio to one and silently turn PPO
into a vanilla policy gradient. The stored value is the denominator of every
ratio in the update.

### The memory index

The recurrent variant changes only the index into the policy table and the
bookkeeping of the previous observation.

```python
                index = observation
                if self.memory:
                    index = index * n_states + previous
                probs = _softmax(theta[index])
```

The previous observation is advanced after the transition, so the next decision
sees the observation that was current before the step.

```python
                previous = observation
                observation = next_observation
```

At reset, `previous` is set to the first observation, which is the convention
used by `policy` when no previous observation is supplied. The table has
$n^2$ rows even though only a few are reachable in a given task; the unused rows
receive no gradient and stay at their initial logits.

### The critic and the multiplier

The reward and cost critics are updated inside the same epoch loop, after the
actor step. Each is a mean over the transitions of the batch.

```python
            critic = np.zeros_like(w)
            np.add.at(
                critic,
                batch["observations"],
                (batch["returns"] - w[batch["observations"]]) / count,
            )
            w += self.lr * critic
```

The cost critic is the same block with `cost_returns` and `wc`. The multiplier
is updated once per iteration, after the epochs, from the mean episode cost of
the batch that was just used.

```python
def _lagrangian_step(multiplier: float, cost: float, limit: float, lr: float) -> float:
    """Projected gradient ascent on the cost multiplier."""
    return float(max(0.0, multiplier + lr * (cost - limit)))
```

The cost advantage enters the actor's advantage before the epochs:

```python
                cadv = _gae(
                    cost_array, cost_values, cost_next, done_array, self.gamma, self.lam
                )
                cret = cadv + cost_values
                actor_adv = adv - multiplier * cadv
```

`cret` trains the cost critic; `actor_adv` is the only place the multiplier
enters the policy gradient. The reward return `ret` is computed before this
subtraction, so the reward critic learns the reward, not the penalised objective.
Mixing the two would make the critic's value depend on the current price.

### Exact evaluation

The fork's policy value is a two-by-two linear solve. The transition matrix is
built by averaging the environment's transitions over the policy's action
probabilities.

```python
    system = np.eye(len(states)) - gamma * transitions
    return np.linalg.solve(system, rewards)
```

The `if not done` guard in the loop that builds `transitions` is the same
terminal mask as in the rollout: a terminal transition contributes its reward to
`rewards` but no row to `transitions`, because the value after termination is
zero.

## Complexity

Let $n$ be the number of observations, $m$ the number of actions, $E$ the
episodes per iteration, $H$ the episode cap and $K$ the number of epochs.

| Operation | Time | Memory |
|:--|:--|:--|
| One episode | $O(Hm)$ | $O(H)$ |
| Collect one batch | $O(EHm)$ | $O(EHm)$ |
| One epoch | $O(EHm)$ | $O(EHm)$ |
| One iteration | $O(KEHm)$ | $O(EHm)$ |
| Reward critic | $O(n)$ parameters | $O(n)$ |
| Policy table | $O(nm)$ parameters | $O(nm)$ |
| Recurrent policy | $O(n^2m)$ parameters | $O(n^2m)$ |
| Exact evaluation | $O(n^3)$ | $O(n^2)$ |

The demo has $n=4$, $m=2$, $E=8$, $H=20$ and $K=4$ on the fork, so an iteration
touches at most 160 transitions and an epoch is a handful of vector operations.
The fork episodes are usually one or two steps long, so the realised batch is
much smaller than the cap. The cue-delay task uses $n=2$, $E=16$ and $H=2$; its
recurrent table has 4 rows (8 entries). The bandit uses $n=1$, $E=64$ and
$H=1$; its cost
critic has one weight.

The whole demo runs in about a second. The dominant cost is the 300 bandit
iterations with 64 episodes each, not the fork's exact solve.

## Failure modes

1. **The ratio can explode.** If the old policy gave an action a probability
   near zero, `old_logp` is very negative and the ratio is enormous when the new
   policy raises it. The clip caps the objective but not the numerical value of
   the ratio. A deep policy should compute the log-ratio directly and floor the
   old log-probability; the tabular softmax here is bounded away from zero by
   its logits.

2. **The clip does not bound the KL.** It bounds the incentive per sample, not
   the aggregate divergence. Several epochs on correlated data, or a batch in
   which the clip binds on few samples, can still move the policy far. The usual
   guard is to measure the mean KL after each epoch and stop early. The demo's
   peak divergence is 0.0024 against a 0.01 target, so the guard is not needed
   here.

3. **The KL direction matters.** Using $\mathrm{KL}(\pi_\theta\,\|\,
   \pi_{\mathrm{old}})$ instead of the other direction changes which deviations
   are penalised. The reverse divergence is mode-seeking and can collapse the
   policy onto one action. The implementation uses the direction that controls
   the importance weights.

4. **Stale old probabilities.** The ratio must use the log-probabilities stored
   at collection. Recomputing them during the epochs makes every ratio one and
   removes the trust region without any error message. This is the most common
   silent bug in a PPO implementation.

5. **The advantage scale sets the step size.** The actor step is linear in the
   advantage. Rewards ten times larger produce updates ten times larger at the
   same learning rate. Normalising the advantages per batch, or tuning the rate
   to the reward scale, is necessary when the scale is not fixed.

6. **Too many epochs.** Each epoch moves the policy away from the old
   distribution that the batch was collected from. After enough epochs the
   surrogate is no longer a local model and the clip is the only thing left
   holding the policy back. Four epochs is the usual compromise; the demo uses
   four.

7. **A fixed penalty is not tuning-free.** A large $\beta$ stalls learning and a
   small one is unconstrained. The adaptive variant replaces the constant with a
   feedback loop, but the loop has a target, a measurement delay and bounds; it
   is not the same as solving the constrained problem.

8. **The Lagrangian multiplier oscillates.** The cost estimate comes from a
   finite batch, so the multiplier is noisy. A large `lagrangian_lr` makes it
   swing and the policy overshoots; a small one leaves the constraint violated
   for a long time. The demo uses 64 episodes per iteration and reports the
   median of the last 100 multipliers because the final value is a sample, not
   the price.

9. **The constraint must match the accounting.** The code sums the step costs
   and compares the episode mean to the limit. A limit per step, per token or
   per trajectory needs a different estimator and a different multiplier. Mixing
   the units makes the constraint meaningless even when the optimiser converges.

10. **Truncation is not termination.** A time-limit cut must bootstrap from the
    last state; a true terminal state must not. Treating the two the same biases
    the critic near the cap, and the bias propagates into every advantage that
    crosses the boundary.

11. **Memory needs a reset.** The previous observation must be reset at every
    episode boundary. Carrying it across episodes leaks information and makes
    the policy's state depend on the evaluation order, so the run is neither
    Markov nor reproducible in the intended sense.

12. **One-step memory is not recurrence.** The recurrent variant solves tasks
    whose relevant history is one observation long. Longer credit assignment
    needs a learned hidden state and backpropagation through time; stacking more
    frames only pushes the horizon by a fixed amount.

## Applications

PPO is the workhorse of preference-based language-model training. In RLHF the
policy is a language model, the action is the next token, the reward comes from
a reward model, and the KL penalty keeps the model close to the supervised
checkpoint. The ratio is computed per token, the advantage is a per-token
return, and the clip stops the update from over-fitting a single batch of
comparisons. InstructGPT and most of its successors use this structure.

In games and robotics, PPO with GAE and many parallel environments is a standard
baseline. OpenAI Five and the hide-and-seek agents used it, and it is the default
optimiser in many continuous-control benchmarks because it is robust to reward
scaling and easy to distribute. The clipped objective tolerates workers whose
data arrives slightly out of date, which matters when the environments are the
bottleneck.

The constrained variant belongs to the safe-RL toolbox. Budgeted bidding,
energy management, navigation with a collision budget and recommender systems
with a cost per impression all have a reward and a constraint. The Lagrangian
formulation is the oldest and simplest way to handle them; CPO and RCPO refine
the same idea with a trust region or a recurrent critic. The multiplier is the
interpretable part: it is the price the system is willing to pay for one more
unit of the constrained quantity.

The recurrent variant is the cheap end of partially observed control. Frame
stacking is enough for many games; a GRU or LSTM policy with backpropagation
through time is the general tool. The tabular version here makes the boundary
between the two visible: one step of history is exact for the cue task and
useless for a task whose cue is ten steps back.

## References

- Williams (1992), *Simple Statistical Gradient-Following Algorithms for
  Connectionist Reinforcement Learning*. The score-function estimator and the
  ratio.
- Sutton, McAllester, Singh and Mansour (2000), *Policy Gradient Methods for
  Reinforcement Learning with Function Approximation*. The policy gradient
  theorem.
- Schulman, Levine, Abbeel, Jordan and Moritz (2015), *Trust Region Policy
  Optimization*. The constrained step that PPO approximates.
- Schulman, Moritz, Levine, Jordan and Abbeel (2016), *High-Dimensional
  Continuous Control Using Generalized Advantage Estimation*. GAE.
- Schulman, Wolski, Dhariwal, Radford and Klimov (2017), *Proximal Policy
  Optimization Algorithms*. The clipped and penalised objectives.
- Mnih, Badia, Mirza et al. (2016), *Asynchronous Methods for Deep
  Reinforcement Learning*. Parallel workers and the A3C baseline.
- Altman (1999), *Constrained Markov Decision Processes*. The Lagrangian
  formulation and the dual update.
- Achiam, Held, Tamar and Abbeel (2017), *Constrained Policy Optimization*. A
  trust-region treatment of the same constraint.
- Tessler, Mankowitz and Mannor (2019), *Reward Constrained Policy
  Optimization*. The Lagrangian actor-critic with a cost critic.
- Ouyang, Wu, Jiang et al. (2022), *Training Language Models to Follow
  Instructions with Human Feedback*. PPO with a KL penalty in RLHF.
- Huang, Dossa, Ye and Braga (2022), *The 37 Implementation Details of Proximal
  Policy Optimization*. The details that decide whether a PPO run works.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, chapters
  13 and 17. Actor-critic, eligibility traces and the policy gradient theorem.
