# REINFORCE — Monte Carlo policy gradients and variance reduction

REINFORCE optimises a policy directly. It samples complete episodes, computes
the return of every action, and moves the policy parameters in the direction
that makes the sampled actions more likely when the return is high. The
environment is never differentiated; the gradient flows through the policy's
own log-probability. This atom implements four variants on one interface:
`vanilla`, `baseline`, `returns_normalized` and `entropy_bonus`.

The demo is a four-state fork. State 0 is the start; action 0 moves left into a
pit (reward -1) and action 1 moves right into state 1 (reward -0.02). From
state 1, left enters the goal (reward +1) and right returns to state 0 (reward
-0.02). The optimal policy is right in state 0 and left in state 1, with values
0.8800 and 1.0000. A tabular softmax policy is trained for 400 updates of 16
episodes each, with $\gamma=0.9$ and a learning rate of 0.2. All four variants
choose the optimal action in both states. Their exact policy values are within
0.065 of the optimum, and the standardised-return variant is closest at 0.0064.
The baseline cuts the variance of the gradient estimate to 0.730 of the plain
estimator at the uniform policy, while the entropy bonus raises the policy
entropy from 0.213 to 0.516 nats.

## Intuition

Value-based methods learn $Q(s,a)$ and then act greedily. The policy is a
by-product: a table lookup or an argmax over the learned values. Policy
gradient methods skip that step. They parameterise the policy itself,
$\pi_\theta(a\mid s)$, and adjust $\theta$ so that actions with high return
become more probable. The policy can be stochastic in a way that is chosen, not
forced by exploration noise, and it can represent a distribution over actions
that a value table cannot.

The difficulty is that the return depends on the environment, and the
environment is not differentiable. The likelihood-ratio trick removes the
problem. If $\pi_\theta(a\mid s)$ is the probability of the sampled action,
then

$$
\nabla_\theta \pi_\theta(a\mid s)
=\pi_\theta(a\mid s)\,\nabla_\theta \log \pi_\theta(a\mid s).
\qquad (1)$$

Multiplying by the return and taking the expectation turns a derivative of a
probability into an expectation of a score. The environment only supplies
samples; all derivatives are of the policy.

The estimator is unbiased but noisy. Two episodes with the same actions can
have different returns, and the return of an episode is a single sample from a
distribution with substantial spread. A baseline subtracts a state-dependent
quantity from the return without changing the expectation, because the score
of a probability distribution integrates to zero. Standardising the returns
rescales the update to the current reward scale. An entropy bonus keeps the
policy from collapsing onto one action before it has seen enough evidence.

REINFORCE is the pure Monte Carlo version: the return is computed from a
complete episode, with no bootstrapping. It is the simplest policy gradient
method and the reference against which actor-critic methods are measured.

## Variants

| Variant | Advantage | Extra term | Entropy | V error |
|:--|:--|:--|--:|--:|
| `vanilla` | $G_t$ | none | 0.213 | 0.0216 |
| `baseline` | $G_t-b(S_t)$ | none | 0.228 | 0.0225 |
| `returns_normalized` | $(G_t-\mu)/\sigma$ | none | 0.050 | 0.0064 |
| `entropy_bonus` | $G_t$ | $-\beta\pi(\log\pi+H)$ | 0.516 | 0.0647 |

The entropy column is the sum of the policy entropies at states 0 and 1, in
nats; the maximum per state is $\log 2\approx0.693$. The error column is the
maximum absolute difference between the exact value of the learned policy and
the optimal value, over the two non-terminal states.

All variants use the same tabular softmax policy and the same return. They
differ only in the scalar that multiplies the score function, plus the entropy
term. `baseline` maintains a running mean return for each state and subtracts
it. `returns_normalized` standardises the returns of the batch to zero mean and
unit standard deviation. `entropy_bonus` adds the gradient of the policy
entropy, weighted by $\beta=0.2$.

The baseline does not reduce the final error in this run; it reduces the
variance of the gradient, which is a different quantity. With 400 updates and
16 episodes per update, both the plain and baseline estimators land near the
same policy. The standardised variant does better because dividing by the batch
standard deviation acts as a larger, adaptive step size. The entropy variant is
deliberately flatter: its error is the largest of the four, and that is the
point of the regulariser.

## Derivation

### The objective

Let $\rho$ be the distribution of start states and $d^\pi$ the discounted
state-visitation distribution induced by $\pi$. The objective is the expected
discounted return,

$$
J(\theta)=\mathbb{E}_{\pi_\theta}\left[G_0\right]
=\sum_s d^{\pi_\theta}(s)\sum_a \pi_\theta(a\mid s)Q^{\pi_\theta}(s,a).
\qquad (2)$$

Both $\pi$ and $Q^\pi$ depend on $\theta$, so differentiating naively produces
a term for the derivative of the value and a term for the derivative of the
state distribution. The policy gradient theorem says that the second term can
be absorbed, leaving only the derivative of the policy.

### The policy gradient theorem

For a policy $\pi_\theta$,

$$
\nabla_\theta J(\theta)
=\sum_s d^{\pi}(s)\sum_a Q^{\pi}(s,a)\nabla_\theta\pi(a\mid s).
\qquad (3)$$

Using (1), the derivative of the policy becomes a score,

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\pi}\left[Q^{\pi}(S,A)\nabla_\theta\log\pi(A\mid S)\right],
\qquad (4)$$

where the expectation is over states visited by $\pi$ and actions sampled from
$\pi$. A sketch of the proof starts from the Bellman equation for $V^\pi$,

$$
V^\pi(s)=\sum_a\pi(a\mid s)\left[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right].
\qquad (5)$$

Differentiating (5) produces a term with $\nabla_\theta\pi$ and a term with
$\nabla_\theta V^\pi$ on the right. Unrolling the second term along trajectories
produces the discounted visitation measure and leaves the first term as the
only policy derivative. The environment's transition probabilities never need
to be differentiated.

### The softmax score

The implementation uses a tabular softmax policy with one logit per state-action
pair,

$$
\pi(a\mid s)=\frac{\exp(\theta_{sa})}
{\sum_{b}\exp(\theta_{sb})}.
\qquad (6)$$

The score has a simple form. For the row of state $s$,

$$
\frac{\partial\log\pi(a\mid s)}{\partial\theta_{s'a'}}
=\mathbf{1}\{s=s'\}\left(\mathbf{1}\{a=a'\}-\pi(a'\mid s)\right).
\qquad (7)$$

In vector form the gradient for state $s$ is the one-hot vector of the taken
action minus the probability vector of the policy. That is exactly the
expression `target - probs` in the update.

### The REINFORCE estimator

For an episode of length $T$,

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}R_{t+k+1}
\qquad (8)$$

is the return that follows action $A_t$. The REINFORCE update for each visited
state-action pair is

$$
\theta_{sa}\leftarrow\theta_{sa}
+\alpha\,G_t\left(\mathbf{1}\{a=A_t\}-\pi(a\mid S_t)\right),
\qquad (9)$$

averaged over the timesteps in the batch. The estimator is unbiased for the
policy gradient under on-policy sampling. It is not a descent step on a fixed
loss; it is a stochastic ascent step on $J$, and its variance comes from the
full return.

### Baselines

A baseline $b(s)$ is subtracted from the return. For any function of state
alone,

$$
\mathbb{E}\left[b(S)\nabla_\theta\log\pi(A\mid S)\right]
=\sum_s d^{\pi}(s)b(s)\sum_a\pi(a\mid s)\nabla_\theta\log\pi(a\mid s)
=\sum_s d^{\pi}(s)b(s)\nabla_\theta\sum_a\pi(a\mid s)=0.
\qquad (10)$$

The last sum is the derivative of one, so the baseline contributes nothing in
expectation. It changes the variance of
$(G-b(S))\nabla_\theta\log\pi(A\mid S)$. Conditional on $S$, the score has
mean zero, so the bias is unchanged. If the score magnitude were constant, the
variance would be proportional to $\mathbb{E}[(G-b)^2]$, and

$$
\mathbb{E}\left[(G-b)^2\right]
=\mathbb{E}\left[G^2\right]-2b\,\mathbb{E}[G]+b^2,
\qquad (11)$$

would be minimised at $b=\mathbb{E}[G\mid S=s]=V^\pi(s)$. The exact minimiser
of the gradient variance weights by the squared score,
$b(s)=\mathbb{E}[Gx^2\mid S=s]/\mathbb{E}[x^2\mid S=s]$ for a scalar score
$x$, but $V^\pi(s)$ is the usual approximation because the score magnitude is
similar for the actions that remain plausible under the policy. The
implementation uses a running mean of the returns seen from each state. That
mean converges to $V^\pi(s)$ for a fixed policy but lags when the policy
changes. An action-dependent baseline is not allowed: the identity (10) needs
the sum over actions to be one.

### Normalised returns

The `returns_normalized` variant replaces the return by

$$
\tilde{G}_t=\frac{G_t-\mu}{\sigma},
\qquad (12)$$

where $\mu$ and $\sigma$ are the batch mean and standard deviation. Subtracting
$\mu$ is a constant baseline. Treated as fixed, it leaves the expected gradient
unchanged; because $\mu$ is estimated from the same batch, the procedure is a
variance-reduction heuristic rather than an exactly unbiased estimator.
Dividing by $\sigma$ is a positive rescaling of the gradient, so it changes the
effective step size rather than the direction. It makes the update robust to
the scale of the rewards. If the batch contains a single return, $\sigma=0$ and
the update vanishes; the implementation adds $10^{-8}$ to the denominator,
which still leaves a zero numerator.

### Entropy bonus

The entropy of the policy at state $s$ is

$$
H(\pi(\cdot\mid s))=-\sum_a\pi(a\mid s)\log\pi(a\mid s).
\qquad (13)$$

Maximising $J+\beta\mathbb{E}_s[H]$ adds a term that pushes the policy towards
uniform. For the softmax,

$$
\frac{\partial H}{\partial\theta_{sa}}
=-\pi(a\mid s)\left(\log\pi(a\mid s)+H(\pi(\cdot\mid s))\right).
\qquad (14)$$

The update in the code subtracts
$\beta\pi(a\mid s)(\log\pi(a\mid s)+H)$, because it is ascending the combined
objective. For the currently likely action the entropy gradient is negative, so
its logit is reduced; for the unlikely action it is positive, so its logit is
raised. The policy flattens.

### Exact evaluation

The demo checks the learned policy without Monte Carlo noise. For a fixed
stochastic policy, the value satisfies the linear system

$$
V^\pi=(I-\gamma P^\pi)^{-1}r^\pi,
\qquad (15)$$

restricted to the non-terminal states. $P^\pi$ averages the transition
probabilities over the policy's actions, and $r^\pi$ averages the rewards. With
two non-terminal states, the solve is a $2\times2$ linear system. This gives an
exact answer for the policy, so the reported error measures the policy, not the
sampling noise.

## Code walkthrough

The file has three parts: the fork environment, the policy-gradient learner,
and the demo with its exact checks. The policy is a table of logits, so the
"network" is eight numbers.

### The fork

The environment exposes a pure transition function and a stateful `step`
wrapper. Keeping the pure version makes the exact value iteration and policy
evaluation share the same source of truth.

```python
    def transition(self, state: int, action: int) -> tuple[int, float, bool]:
        """Return the next state, reward and terminal flag without mutating."""
        if not isinstance(state, (int, np.integer)) or isinstance(state, bool):
            raise ValueError("state must be an integer")
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError("action must be an integer")
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        if state == 0:
            if action == 0:
                return 3, -1.0, True
            return 1, -0.02, False
        if state == 1:
            if action == 0:
                return 2, 1.0, True
            return 0, -0.02, False
        raise ValueError("state 2 and state 3 are terminal")
```

The rewards are paid on entering the next state. The pit and goal are terminal,
so their values never enter a bootstrap. The step cost of 0.02 is small enough
that the goal still dominates, but large enough that dithering has a price.

### Rollout and returns

One rollout collects 16 episodes and returns every visited state, action and
discounted return. The returns are computed backwards, which is the standard
way to turn a reward sequence into a return sequence in one pass.

```python
        total = 0.0
        for state, action, reward in reversed(trajectory):
            total = reward + gamma * total
            states.append(state)
            actions.append(action)
            returns.append(total)
```

Every timestep of every episode becomes one training example. A long episode
contributes more examples than a short one, which matches the on-policy state
distribution: states that are visited more often should influence the gradient
more.

The episode cap is 20 steps. If the agent loops between the two rooms, the
episode ends without a terminal reward, and the collected return omits
everything after the cap. That is a truncated Monte Carlo return, not the true
return from the state; the failure-modes section returns to it.

### The update

The `_update` method selects the advantage according to the variant, builds the
score, and applies the entropy correction when requested.

```python
        if self.variant == "returns_normalized":
            advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
        elif self.variant == "baseline":
            advantages = returns - baseline[states]
        else:
            advantages = returns
        probs = _softmax(theta[states])
        target = np.zeros_like(probs)
        target[np.arange(len(states)), actions] = 1.0
        grad = advantages[:, None] * (target - probs)
        if self.variant == "entropy_bonus":
            logs = np.log(probs + 1e-12)
            entropy = -np.sum(probs * logs, axis=1)
            grad -= self.entropy_beta * probs * (logs + entropy[:, None])
        np.add.at(theta, states, self.lr * grad / len(states))
```

`target` is the one-hot vector of the action that was taken. The difference
`target - probs` is the score of (7) for every action in the row: it is
positive for the taken action and negative for the others, and its entries sum
to zero. Multiplying by the advantage and accumulating with `np.add.at` gives
the batch gradient. Dividing by the number of timesteps makes the step size
independent of the episode lengths.

The entropy line is the gradient (14). `logs` contains $\log\pi$, `entropy` is
$H$ for each visited state, and `probs * (logs + entropy[:, None])` is the
per-action entropy gradient. It is subtracted because the code ascends the
objective.

### The baseline

The baseline is a running mean, not a learned critic. The sums and counts are
kept separately so that the mean is exact and does not compound rounding.

```python
            if self.variant == "baseline":
                np.add.at(baseline_sum, states, returns)
                np.add.at(baseline_count, states, 1.0)
                seen = baseline_count > 0
                baseline[seen] = baseline_sum[seen] / baseline_count[seen]
```

The update happens after the gradient step, so the advantages in this iteration
use the previous baseline. That is a deliberate choice: the baseline is an
estimate from earlier data, and the current batch is used to improve it for the
next iteration. A baseline computed from the current batch would also be valid,
because it is still a function of state alone, but it would couple the update to
the batch's return scale.

### Reading the policy

The public methods convert logits into probabilities and entropies. They are
small, but they are what the demo uses for its checks.

```python
    def policy(self, states) -> np.ndarray:
        """Return the action probabilities for the given states."""
        states = self._check_states(states)
        return _softmax(self.theta_[states])

    def entropy(self, states) -> np.ndarray:
        """Return the policy entropy for the given states, in nats."""
        probs = self.policy(states)
        return -np.sum(probs * np.log(probs + 1e-12), axis=1)
```

The `_check_states` helper rejects non-integer states, out-of-range states and
calls before `fit`. The demo exercises all three.

### Exact policy evaluation

The check solves the Bellman equation for the learned stochastic policy. The
transition matrix and reward vector average over the policy's actions, and the
linear solve returns the values of the non-terminal states.

```python
    probs = _softmax(theta)
    states = [state for state in range(env.n_states) if state not in env.terminals]
    index = {state: position for position, state in enumerate(states)}
    rewards = np.zeros(len(states))
    transitions = np.zeros((len(states), len(states)))
    for position, state in enumerate(states):
        for action in range(env.n_actions):
            next_state, reward, done = env.transition(state, action)
            rewards[position] += probs[state, action] * reward
            if not done:
                transitions[position, index[next_state]] += probs[state, action]
    system = np.eye(len(states)) - gamma * transitions
    return np.linalg.solve(system, rewards)
```

This is (15) written out. Terminal transitions contribute their reward to
$r^\pi$ but no entry to $P^\pi$, because the value after a terminal state is
zero. The solve is exact to round-off, so the reported policy error is not a
sampling artifact.

### The variance check

To show what the baseline does, the demo freezes the policy at uniform, samples
300 batches of 16 episodes, and computes the gradient with and without the
exact value function as the baseline.

```python
        advantages = returns if baseline is None else returns - baseline[states]
        probs = _softmax(theta[states])
        target = np.zeros_like(probs)
        target[np.arange(len(states)), actions] = 1.0
```

The variance is taken across the 300 batches, entry by entry, and summed. The
ratio is 0.730: the baseline removes about 27 per cent of the variance at this
policy. The exact uniform-policy values are $-0.3630$ and $0.3266$, computed by
`_evaluate`, so the baseline is the ideal one for this experiment. The running
mean used during training estimates the same quantity.

## Complexity

Let $n$ be the number of states, $m$ the number of actions, $B$ the number of
episodes per update and $H$ the episode cap.

| Operation | Time | Memory |
|:--|:--|:--|
| One episode | $O(Hm)$ | $O(H)$ |
| One update | $O(BHm)$ | $O(BH)$ |
| Policy evaluation | $O(n^3)$ | $O(n^2)$ |
| Parameters | $O(nm)$ | $O(nm)$ |

The tabular policy has $nm=8$ logits in the demo. One update collects at most
$BH=320$ transitions and touches each one a constant number of times, so the
cost is linear in the number of samples. The exact evaluation solves a
$2\times2$ system, which is cheaper than a single gradient step.

The demo runs 400 updates of 16 episodes, at most 6,400 episodes and 128,000
transitions, in about one second. The number of gradient steps is 400, one per
batch. Compared with value iteration on the same MDP, the cost is much larger
for the same accuracy: value iteration uses a handful of sweeps over four
states. REINFORCE trades that efficiency for a policy-only representation and
an unbiased gradient.

## Failure modes

1. **Variance.** The return of an episode is a single sample. With a batch of
   16, the gradient estimate can point in a noticeably different direction from
   one batch to the next. More episodes per update, a smaller learning rate or a
   critic all reduce this. The demo's 300-batch experiment shows that even the
   plain estimator has a standard deviation comparable to its mean at the
   uniform policy.

2. **The wrong baseline.** A constant baseline is valid but does not reduce
   variance much; the useful baseline is the state value. An action-dependent
   baseline is biased, because the sum over actions in (10) no longer equals
   one. The implementation stores one number per state, which is the correct
   shape.

3. **A stale baseline.** The running mean follows the policy slowly. Early in
   training the policy changes quickly, so the baseline lags and the advantages
   are not centred. This is a bias in the variance reduction, not in the
   gradient: the baseline is still a function of state. A learned critic with
   its own learning rate is the actor-critic solution.

4. **Normalisation degeneracy.** If every return in a batch is equal, the
   standard deviation is zero and the update vanishes. The same happens near
   the end of training when the policy is nearly deterministic and every
   episode has the same length. The `1e-8` prevents a division by zero but
   cannot restore a signal that is not there.

5. **Entropy that fights the objective.** A large $\beta$ keeps the policy
   close to uniform and prevents it from exploiting a good action. A small
   $\beta$ has almost no effect. The demo's $\beta=0.2$ raises the total entropy
   from 0.213 to 0.516 and costs 0.04 in value error. Sweeping $\beta$ up to 1.0
   flattens the policy enough that the error grows further.

6. **Truncation bias.** The 20-step cap ends looping episodes without a
   terminal reward. The return then misses the rewards after the cap, so the
   value estimate for the states near the cap is biased downwards. The cap is a
   safety device, not a model of the task. Longer caps reduce the bias and
   increase the cost.

7. **Softmax saturation.** As the logits grow, the policy approaches zero or
   one and $\log\pi$ approaches $-\infty$. The score for the taken action
   becomes small, so learning slows. The `1e-12` in the log keeps the numbers
   finite, but it does not keep the gradient informative. Entropy regularisation
   or weight decay is the usual remedy.

8. **On-policy data.** The estimator assumes the actions were sampled from the
   current policy. After an update, old episodes are off-policy. Reusing them
   without importance weights changes the objective; with importance weights
   the variance can explode. REINFORCE therefore discards each batch after one
   update.

9. **Credit assignment.** Every action in an episode is weighted by the same
   return. A reward that arrives late reinforces every earlier action, even
   those that did not cause it. The baseline subtracts the state's average, but
   it cannot tell which of several actions in the same state was responsible.
   This is the motivation for actor-critic methods with per-step advantages.

10. **Learning rate and reward scale.** The update is linear in the return and
    in the learning rate. Multiplying the rewards by ten multiplies the
    effective step by ten. The normalised variant removes this sensitivity;
    the other variants need the learning rate tuned to the reward scale.

## Applications

REINFORCE is the ancestor of most policy-gradient methods. It was introduced
for connectionist reinforcement learning in the early 1990s and used for
problems where a value table was awkward and a stochastic policy was natural.
Its modern descendants include A3C, GAE, TRPO and PPO, which replace the
Monte Carlo return with a bootstrapped advantage and add trust-region or
clipping constraints. The policy-gradient objective is also the basis of the
reinforcement-learning fine-tuning stage in RLHF: a language model is the
policy, tokens are actions, and a reward model supplies the scalar return.

The method is a good fit when episodes are short, the action space is small,
and an unbiased gradient matters more than sample efficiency. It is a poor fit
for long-horizon control with sparse rewards, where the variance of the return
is enormous and a critic is essential. Continuous-control policies use a
Gaussian or squashed-Gaussian head; the score function is the same, with the
mean and scale as parameters.

In this repository, REINFORCE is the bridge from the tabular value methods to
the actor-critic family. The next atoms add a critic, then a trust region, then
clipping, and each change attacks one of the failure modes above.

## References

- Williams (1992), *Simple Statistical Gradient-Following Algorithms for
  Connectionist Reinforcement Learning*. The original REINFORCE algorithm.
- Sutton, McAllester, Singh and Mansour (2000), *Policy Gradient Methods for
  Reinforcement Learning with Function Approximation*. The policy gradient
  theorem in the form used here.
- Konda and Tsitsiklis (2000), *Actor-Critic Algorithms*. The critic as a
  baseline and the bridge to bootstrapped policy gradients.
- Williams and Peng (1991), *Function Optimization Using Connectionist
  Reinforcement Learning Algorithms*. Baselines and variance reduction.
- Mnih, Badia, Mirza et al. (2016), *Asynchronous Methods for Deep
  Reinforcement Learning*. A3C, the parallel actor-critic descendant.
- Schulman, Moritz, Levine, Jordan and Abbeel (2016), *High-Dimensional
  Continuous Control Using Generalized Advantage Estimation*. The variance
  trade-off between Monte Carlo returns and bootstrapping.
- Haarnoja, Zhou, Abbeel and Levine (2018), *Soft Actor-Critic*. Entropy
  regularisation as a maximum-entropy objective.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, chapter
  13. The textbook treatment of policy gradient methods.
