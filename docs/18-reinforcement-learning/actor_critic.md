# Actor-critic — bootstrapped policy gradients and GAE

Actor-critic methods keep the policy gradient of REINFORCE but replace the
Monte Carlo return with a bootstrapped estimate from a learned value function.
The policy is the actor; the value function is the critic. The critic supplies
a baseline that changes as the policy improves, and the bootstrap lets the
actor learn from partial episodes instead of waiting for the end. This atom
implements one-step, n-step, generalised advantage estimation, synchronous
A2C and asynchronous A3C on one interface.

The demo is a four-state fork. State 0 is the start; action 0 moves left into a
pit (reward -1) and action 1 moves right into state 1 (reward -0.02). From
state 1, left enters the goal (reward +1) and right returns to state 0 (reward
-0.02). The optimal policy is right in state 0 and left in state 1, with values
0.8800 and 1.0000. A tabular softmax actor and a tabular state-value critic are
trained for 300 updates with $\gamma=0.9$ and both learning rates at 0.2. All
five variants choose the optimal action in both states. The critic is within
0.021 of the exact value of the learned policy, the policy is within 0.033 of
the optimum, and A3C, which applies four worker gradients per iteration, is
closest at 0.0080.

## Intuition

REINFORCE weights the score of each action by the return that followed it. The
return is an unbiased sample, but it is a noisy one: it contains the randomness
of every later action and every later transition. The variance grows with the
horizon, and a long episode produces a gradient that points in many directions
at once. The fix is to replace the sampled return with a prediction. The critic
predicts the value of each state; the difference between the return and the
prediction is the advantage, and the advantage says how much better the action
was than the policy's usual behaviour in that state.

A one-step advantage uses the reward and the critic's value of the next state.
It has low variance because it only samples one reward, but it is biased by the
critic's error. A long n-step advantage uses more real rewards and fewer
predictions; it has less bias and more variance. Generalised advantage
estimation makes the trade-off continuous with a parameter $\lambda$, which is
the same idea as the eligibility traces of TD($\lambda$). Setting $\lambda=0$
recovers the one-step advantage; setting $\lambda=1$ recovers the Monte Carlo
advantage.

The critic is trained by the same bootstrapped targets. In the tabular case its
update is a small step towards the observed return, and it converges to the
value of the current policy. The actor and the critic therefore chase each
other: a better critic gives a better advantage, which gives a better policy,
which changes the value the critic is trying to learn. This coupling is the
source of both the method's efficiency and its instability.

A2C and A3C parallelise the collection. A2C runs several workers, averages
their gradients and applies one synchronous update. A3C lets each worker apply
its own gradient to shared parameters, so the workers read slightly stale
weights and race on the writes. The asynchronous version was the first to train
many Atari games on one multi-core machine; the synchronous version is easier
to reproduce and often just as good.

## Variants

| Variant | Advantage | Data per update | Update |
|:--|:--|:--|:--|
| `td_ac` | $\delta_t$ | 8 episodes | one step |
| `n_step_ac` | $n$-step, $n=5$ | 8 episodes | one step |
| `gae` | GAE, $\lambda=0.95$ | 8 episodes | one step |
| `a2c` | $n$-step, $n=5$ | 4 workers × 2 episodes | averaged |
| `a3c` | $n$-step, $n=5$ | 4 workers × 2 episodes | per worker |

The variants share the actor, the critic, the discount and the episode cap.
`td_ac` forces the horizon to one. `n_step_ac`, `a2c` and `a3c` read `n_step`.
`gae` reads `lam`. `a2c` and `a3c` read `workers` and `worker_episodes`; the
single-worker variants read `batch_episodes`. A3C applies one gradient per
worker, so its update count is four times A2C's even though both collect the
same number of episodes.

The critic and policy errors in the table below are measured against exact
linear solves, not against sampled estimates. The critic error compares the
learned $V$ with the value of the learned policy; the policy error compares that
value with the optimal value.

| Variant | Critic error | Policy error | Updates |
|:--|--:|--:|--:|
| `td_ac` | 0.0210 | 0.0320 | 300 |
| `n_step_ac` | 0.0055 | 0.0317 | 300 |
| `gae` | 0.0056 | 0.0318 | 300 |
| `a2c` | 0.0113 | 0.0327 | 300 |
| `a3c` | 0.0074 | 0.0080 | 1,200 |

The n-step and GAE critics are the most accurate because their targets use more
real reward and less bootstrapping. The one-step critic is the least accurate
because it relies on its own next-state estimate at every update. A3C's policy
is the closest to optimal because four gradient applications per iteration give
it an effective step size four times larger, not because asynchrony is
inherently better.

## Derivation

### The actor-critic objective

The policy gradient theorem expresses the gradient of the expected return as an
expectation of the score weighted by the action value,

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\pi}\left[Q^{\pi}(S,A)\nabla_\theta\log\pi_\theta(A\mid S)\right].
\qquad (1)$$

Subtracting a state-dependent baseline does not change the expectation, and the
natural baseline is the state value. The advantage is

$$
A^{\pi}(s,a)=Q^{\pi}(s,a)-V^{\pi}(s),
\qquad (2)$$

so the gradient can be written as

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\pi}\left[A^{\pi}(S,A)\nabla_\theta\log\pi_\theta(A\mid S)\right].
\qquad (3)$$

The actor only needs the advantage. The critic's job is to estimate it.

### The critic as a baseline

The critic is a value function $V_\phi(s)$. The one-step TD error is

$$
\delta_t=R_{t+1}+\gamma V_\phi(S_{t+1})-V_\phi(S_t).
\qquad (4)$$

If $V_\phi=V^{\pi}$, then taking the expectation over the next state gives

$$
\mathbb{E}\left[\delta_t\mid S_t=s,A_t=a\right]
=Q^{\pi}(s,a)-V^{\pi}(s)=A^{\pi}(s,a).
\qquad (5)$$

So the TD error is an unbiased estimate of the advantage when the critic is
exact. With an imperfect critic, the TD error is biased but has much lower
variance than the Monte Carlo return, because it samples one reward instead of a
whole trajectory. The critic is trained to reduce that bias.

### n-step advantages

An n-step return waits for $n$ rewards and then bootstraps:

$$
G_{t:t+n}=\sum_{k=0}^{n-1}\gamma^k R_{t+k+1}
+\gamma^n V_\phi(S_{t+n}),
\qquad (6)$$

with the bootstrap dropped if the episode ends before $t+n$. The advantage is

$$
A_{t:t+n}=G_{t:t+n}-V_\phi(S_t).
\qquad (7)$$

For $n=1$ this is the TD error. For $n$ larger than the episode length it is the
Monte Carlo advantage. The variance grows with $n$ because more rewards are
sampled; the bias falls because fewer predictions are used.

### Generalised advantage estimation

GAE applies the same geometric mixing to the TD errors:

$$
\delta_t=R_{t+1}+\gamma V_\phi(S_{t+1})-V_\phi(S_t),
\qquad (8)$$

$$
A_t^{\mathrm{GAE}}=\sum_{k=0}^{\infty}(\gamma\lambda)^k\delta_{t+k}.
\qquad (9)$$

The sum is truncated at the end of the episode. The recursion

$$
A_t^{\mathrm{GAE}}=\delta_t+\gamma\lambda A_{t+1}^{\mathrm{GAE}}
\qquad (10)$$

is what the implementation computes, walking backwards through the episode.
With $\lambda=0$ only the first TD error survives, so GAE equals `td_ac`. With
$\lambda=1$ the telescoping sum leaves

$$
A_t^{\mathrm{GAE}}=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}-V_\phi(S_t),
\qquad (11)$$

the Monte Carlo advantage. Intermediate values interpolate between the low
variance of the one-step estimate and the low bias of the Monte Carlo estimate.
The parameter $\lambda$ is not a property of the environment; it is a choice
about how much to trust the critic.

### The critic update

For a tabular critic $V(s)=w_s$, the semi-gradient update is

$$
w_s\leftarrow w_s+\alpha_c A_t,
\qquad (12)$$

because $\partial V(s)/\partial w_s=1$ and the regression target is
$A_t+V(s)$. For one-step TD this is $w_s\leftarrow w_s+\alpha_c\delta_t$. For
n-step and GAE, $A_t$ is the target minus the current value, so the same line of
code trains the critic in all variants. The update is a semi-gradient because
the target contains $V$ at another state, which is treated as constant.

### A2C and A3C

A2C collects a rollout from each of $W$ workers, computes a gradient $g_w$ from
each, and applies the average:

$$
\theta\leftarrow\theta+\alpha_a\frac{1}{W}\sum_{w=1}^{W}g_w.
\qquad (13)$$

Every worker starts from the same parameters, so the average is a lower-variance
estimate of the same gradient. A3C lets each worker apply its own gradient to
the shared parameters:

$$
\theta\leftarrow\theta+\alpha_a g_w
\qquad\text{for each }w.
\qquad (14)$$

The workers read the parameters at different times, so their gradients are
stale by an amount that depends on the race. The demo serialises the workers in
a fixed order to keep the run deterministic: all workers read the same snapshot,
then their gradients are applied one after another. That preserves the
per-worker update structure and the staleness of the local copies, but it does
not reproduce the wall-clock races of a threaded implementation.

### Exact evaluation

The demo checks the critic and the policy with the same linear system used in
the REINFORCE atom:

$$
V^{\pi}=(I-\gamma P^{\pi})^{-1}r^{\pi},
\qquad (15)$$

restricted to the non-terminal states. $P^{\pi}$ averages the transition
matrix over the policy's actions and $r^{\pi}$ averages the rewards. The solve
is exact, so the reported critic and policy errors contain no sampling noise.

## Code walkthrough

The file has the fork, the advantage estimators, the actor-critic loop and the
demo. The actor is a table of logits and the critic is a table of values, so the
whole model has eight policy parameters and four value parameters.

### Advantage estimation

`_advantages` handles the three estimators in one place. The TD branch is a
single line; the GAE branch walks backwards and accumulates the discounted TD
errors; the n-step branch sums rewards until the horizon or a terminal state.

```python
    if kind == "td":
        return rewards + gamma * next_values - values
    if kind == "gae":
        deltas = rewards + gamma * next_values - values
        out = np.zeros_like(deltas)
        running = 0.0
        for index in range(len(deltas) - 1, -1, -1):
            running = deltas[index] + gamma * lam * running
            out[index] = running
        return out
```

`next_values` is already zeroed at terminal transitions, so the TD error at the
last step is $R_T-V(S_T)$, not $R_T+\gamma V(S_{T+1})$. The GAE recursion starts
from zero at the end of each episode because `_rollout` calls the function once
per episode. Without that reset, the trace would leak across episode boundaries
and the advantage of the first state would include rewards from the previous
episode.

The n-step branch has to know whether the horizon ended because the episode
ended. If it did, the last reward is terminal and there is no bootstrap. If it
did not, the reward sum is followed by the critic's value of the state after the
last included transition.

```python
    out = np.zeros_like(rewards)
    for start in range(len(rewards)):
        total = 0.0
        power = 1.0
        end = start
        terminal = False
        for offset in range(n_step):
            if start + offset >= len(rewards):
                break
            total += power * rewards[start + offset]
            power *= gamma
            end = start + offset
            if dones[start + offset]:
                terminal = True
                break
        if not terminal:
            total += power * next_values[end]
        out[start] = total - values[start]
    return out
```

The `terminal` flag is what distinguishes a completed episode from a truncated
one. A truncated episode has no terminal reward, so it must bootstrap from the
last next state; a completed episode must not. Confusing the two is a common
source of silent bias.

### The rollout

`_rollout` samples one episode at a time, stores the five arrays, computes the
values and next values from the current critic, and calls `_advantages`.

```python
            values = w[state_array]
            next_values = w[next_array] * (~done_array)
            advantages = _advantages(
                np.asarray(rewards),
                values,
                next_values,
                done_array,
                self.gamma,
                kind=self.kind,
                n_step=self.n_step,
                lam=self.lam,
            )
```

The multiplication by `(~done_array)` is the terminal mask. It is the only place
where the terminal flag enters the value estimate, and it is applied before the
advantage calculation so every estimator sees the same zeroed next values.

### The gradients

The actor gradient is the score times the advantage. The critic gradient is the
advantage itself, because the value is tabular and its derivative with respect
to its own weight is one.

```python
    probs = _softmax(theta[states])
    target = np.zeros_like(probs)
    target[np.arange(len(states)), actions] = 1.0
    actor = np.zeros_like(theta)
    np.add.at(
        actor,
        states,
        advantages[:, None] * (target - probs) / len(states),
    )
    critic = np.zeros(n_states)
    np.add.at(critic, states, advantages / len(states))
    return actor, critic
```

Both gradients are averaged over the number of transitions, so a long episode
does not dominate a short one. The actor gradient has the same one-hot-minus-
probability form as REINFORCE; the only change is the scalar in front.

### The worker branch

A2C and A3C share the rollout code. The difference is how the per-worker
gradients are combined.

```python
                if self.variant == "a2c":
                    actor = sum(item[0] for item in gradients) / len(gradients)
                    critic = sum(item[1] for item in gradients) / len(gradients)
                    self._apply(theta, w, actor, critic)
                else:
                    for actor, critic in gradients:
                        self._apply(theta, w, actor, critic)
```

A2C averages and applies once. A3C applies each worker's gradient in turn, so
later workers in the list effectively see a slightly different global parameter
vector than earlier ones. The local snapshots were taken before any worker ran,
so every gradient is computed at the same stale parameters; the staleness is in
the application order, not in the rollout.

`_apply` is deliberately small: it is the only place that touches the global
parameters, and it counts the update.

```python
    def _apply(
        self,
        theta: np.ndarray,
        w: np.ndarray,
        actor: np.ndarray,
        critic: np.ndarray,
    ) -> None:
        theta += self.actor_lr * actor
        w += self.critic_lr * critic
        self.updates_ += 1
```

The two learning rates are separate. A critic that learns too slowly gives a
biased advantage; an actor that learns too fast chases the critic's noise. The
demo uses the same value for both because the problem is small.

### Exact evaluation

The critic and policy checks use the linear solve from the previous atom. The
transition matrix is built by averaging the environment's transitions over the
policy's action probabilities.

```python
    for position, state in enumerate(states):
        for action in range(env.n_actions):
            next_state, reward, done = env.transition(state, action)
            rewards[position] += probs[state, action] * reward
            if not done:
                transitions[position, index[next_state]] += probs[state, action]
    system = np.eye(len(states)) - gamma * transitions
    return np.linalg.solve(system, rewards)
```

The `if not done` guard is the same terminal mask as in the rollout. A terminal
transition contributes its reward to $r^\pi$ but no row to $P^\pi$, because the
value after termination is zero.

## Complexity

Let $n$ be the number of states, $m$ the number of actions, $E$ the number of
episodes per update, $H$ the episode cap and $W$ the number of workers.

| Operation | Time | Memory |
|:--|:--|:--|
| One episode | $O(Hm)$ | $O(H)$ |
| Advantage estimation | $O(H)$ per episode | $O(H)$ |
| One update, single worker | $O(EHm)$ | $O(EH)$ |
| A2C update | $O(WEHm)$ | $O(WEH)$ |
| A3C update | $O(WEHm)$ and $W$ applications | $O(WEH)$ |
| Exact evaluation | $O(n^3)$ | $O(n^2)$ |
| Parameters | $O(nm+n)$ | $O(nm+n)$ |

The demo has $n=4$, $m=2$, $E=8$, $H=20$ and $W=4$. One iteration touches at
most 160 transitions for a single-worker variant and 160 per worker for the
parallel variants, although the episodes in this fork are usually one or two
steps long. The actor has eight logits and the critic has four values. The exact
evaluation solves a $2\times2$ system.

The demo runs 300 iterations in about half a second. A3C performs 1,200
gradient applications and A2C performs 300; the difference explains why A3C's
policy is closer to the optimum at the same iteration count.

## Failure modes

1. **Critic bias becomes actor bias.** The advantage is only as good as the
   critic. A critic that underestimates the goal makes the goal-seeking action
   look mediocre, and the actor learns a timid policy. The demo's one-step
   critic has the largest error (0.021) for exactly this reason: every update
   bootstraps from its own estimate.

2. **Critic lag.** The critic is trained on the policy's data, but the policy
   changes after every update. A critic that is too slow describes an old
   policy. A critic that is too fast overfits the noise in a few episodes. The
   balance is a learning-rate choice, not a property of the algorithm.

3. **The deadly triad.** Off-policy data, bootstrapping and function
   approximation can diverge together. The tabular critic in this atom cannot
   diverge in the same way, because each state's value is updated independently,
   but a linear or neural critic can. Target networks, small step sizes and
   replay are the usual stabilisers.

4. **Terminal masking.** If the next value at a terminal transition is not
   zeroed, the critic bootstraps from a state the agent has already left. The
   error is largest when the terminal reward is large, which is exactly the case
   the critic needs to learn. The demo applies the mask once, before every
   advantage estimator.

5. **Truncation versus termination.** A time-limit cap is not a terminal state.
   A truncated episode must bootstrap from its last state; a completed episode
   must not. Treating a time limit as terminal teaches the critic that the value
   of every state near the cap is zero. The demo distinguishes the two with the
   `dones` array.

6. **Too much bootstrapping.** A one-step advantage has low variance but high
   bias when the critic is wrong. A long n-step or $\lambda=1$ advantage has low
   bias but high variance. The right value depends on the critic's accuracy and
   the horizon. The demo's n-step and GAE critics are the most accurate, but
   their policy errors are not uniformly better than the one-step policy's.

7. **A3C staleness and races.** A3C's workers read and write shared parameters
   without locks. The resulting updates are not the gradient of any single
   objective, and the run is not reproducible. The demo serialises the workers,
   so it is reproducible but not a faithful timing model. True A3C needs
   per-worker environments and a shared optimiser with atomic or lock-protected
   updates.

8. **A2C worker correlation.** Synchronous workers share the same policy, so
   their episodes are not independent samples of the policy's behaviour. More
   workers reduce the variance of the average, but they do not remove the
   correlation introduced by the shared policy and the shared environment.

9. **Advantage scale.** The actor step is linear in the advantage. Rewards that
   are ten times larger produce advantages that are ten times larger and an
   effective step size that is ten times larger. Normalising the advantages or
   tuning the actor rate to the reward scale is necessary when the scale
   changes.

10. **Policy collapse.** Without an entropy bonus or a trust region, a softmax
    policy can become nearly deterministic before the critic has seen enough of
    the state space. The demo's short episodes and moderate learning rate keep
    the probabilities away from zero and one, but a longer run would need a
    safeguard.

## Applications

Actor-critic methods are the workhorse of deep reinforcement learning. A3C
trained Atari games and continuous-control tasks on multi-core CPUs, and its
synchronous cousin A2C became a standard baseline because it is simpler to
reproduce. GAE is the advantage estimator inside PPO and TRPO, where it supplies
the low-variance signal that makes clipped or trust-region updates stable.
Maximum-entropy actor-critic methods such as SAC add an entropy term to the
objective and are among the strongest off-policy algorithms for continuous
control.

Outside games, actor-critic appears in robotics, energy management, recommender
systems and language-model fine-tuning. In RLHF the policy is a language model,
the critic estimates the value of a partially generated response, and the
advantage weights the log-probability of each token. The same structure appears
at a much larger scale: the actor is a transformer, the critic is another
transformer, and the bootstrapping target is a reward model's score.

The tabular version in this atom is a testbed. It makes the advantage
estimators, the terminal mask and the worker updates visible, and it keeps the
exact values cheap enough to check every variant.

## References

- Barto, Sutton and Anderson (1983), *Neuronlike Adaptive Elements That Can
  Solve Difficult Learning Control Problems*. The original actor-critic
  architecture.
- Sutton (1984), *Temporal Credit Assignment in Reinforcement Learning*. The
  TD error as a learning signal.
- Konda and Tsitsiklis (2000), *Actor-Critic Algorithms*. The convergence
  analysis of the two-timescale update.
- Mnih, Badia, Mirza et al. (2016), *Asynchronous Methods for Deep
  Reinforcement Learning*. A3C and the shared-parameter worker design.
- Schulman, Moritz, Levine, Jordan and Abbeel (2016), *High-Dimensional
  Continuous Control Using Generalized Advantage Estimation*. GAE and the
  bias-variance trade-off.
- Wu, Mansimov, Liao and Grosse (2017), *Scalable Trust-Region Method for Deep
  Reinforcement Learning Using Kronecker-Factored Approximation*. A2C as a
  synchronous baseline.
- Dhariwal, Hesse, Klimov et al. (2017), *OpenAI Baselines*. The reference A2C
  implementation.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, chapter
  13. The textbook treatment of actor-critic and eligibility traces.
