# Temporal-difference learning — TD(0), SARSA, Q-learning, traces

Temporal-difference learning is the idea that an estimate can be improved by
another estimate. Instead of waiting for the end of an episode to compute the
return, TD methods update a value towards a reward plus the value of the next
state. The target is biased while the value is wrong, but its variance is much
lower than a Monte Carlo return, and the update can be applied online. This
atom implements seven tabular variants on one interface: `td0`, `sarsa`,
`q_learning`, `expected_sarsa`, `n_step`, `sarsa_lambda` and `q_lambda`.

The demo is a three-state chain. States 0 and 1 are non-terminal; state 2 is a
goal. At state 0, action 0 moves to state 1 for a cost of 0.01, while action 1
moves to the goal for a net 0.99. At state 1 the roles are reversed. A fixed
epsilon-soft behaviour policy chooses the goal action with probability 0.65 and
the detour with probability 0.35. With a discount of 0.9, the optimal start
value is 0.9900 and the behaviour policy's start value is 0.9343. After 10,000
episodes and 15,364 updates, `td0` is within 0.0014 of the policy value, SARSA
within 0.0110, expected SARSA and Q-learning at round-off, n-step within
0.0193, SARSA(lambda) within 0.0152, and Q(lambda) at round-off. The demo also
checks the one-step and zero-lambda identities, the greedy policy, determinism
and 15 malformed calls.

## Intuition

A value function is a prediction of future reward. Monte Carlo prediction waits
until an episode ends, computes the realised return, and moves the estimate
towards it. That target is unbiased, because it is the thing being predicted,
but it is noisy: one episode is one sample of a long random sum. TD prediction
makes a different trade. It uses the reward of one step plus the current
estimate of the next state as the target:

$$
\text{target}=R_{t+1}+\gamma V(S_{t+1}).
$$

The difference between this target and the current estimate is the TD error,

$$
\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t),
$$

and the update is $V(S_t)\leftarrow V(S_t)+\alpha\delta_t$. The target contains
$V(S_{t+1})$, which is itself being learned. This is bootstrapping. It biases
the update towards whatever the current estimate believes, but it removes most
of the variance of the return, and it lets the learner update before the episode
ends. The bias disappears as the estimates improve.

For control, the same idea applies to action values. SARSA uses the action that
was actually taken next, so it evaluates the policy that generated the data,
exploration included. Q-learning uses the best action at the next state, so it
evaluates the greedy policy no matter what the behaviour policy did. That single
difference is the on-policy/off-policy distinction. Expected SARSA replaces the
sampled next action with its expectation under the policy, which keeps the
on-policy target but removes the variance of the action sample.

The chain makes the distinction concrete. At state 0, action 0 is a detour to
state 1. Its optimal value is 0.8810, because after the detour the agent can go
straight to the goal. Its value under the epsilon-soft behaviour policy is
0.8309, because 35% of the time the next action is another detour. SARSA
learns the second number; Q-learning learns the first. The gap is the price of
exploration, and neither number is wrong: they answer different questions.

Two generalisations stretch the one-step backup. An n-step return waits for $n$
rewards before bootstrapping, interpolating between TD(0) and Monte Carlo.
Eligibility traces mix all return lengths at once with a geometric weighting,
and the backward implementation carries a trace for every state-action pair so
that one TD error updates many estimates. Watkins' Q(lambda) cuts the traces
whenever the behaviour policy takes a non-greedy action, because after that
point the trajectory no longer follows the target policy.

## Variants

| Variant | Target | Reference | Error |
|:--|:--|:--|--:|
| `td0` | $r+\gamma V(s')$ | $V^\pi$ | 0.00139 |
| `sarsa` | $r+\gamma Q(s',a')$ | $Q^\pi$ | 0.01095 |
| `q_learning` | $r+\gamma\max_{a'}Q(s',a')$ | $Q^*$ | 0.00000 |
| `expected_sarsa` | $r+\gamma\sum_{a'}\pi(a'\mid s')Q(s',a')$ | $Q^\pi$ | 0.00000 |
| `n_step` | $n$-step SARSA return | $Q^\pi$ | 0.01923 |
| `sarsa_lambda` | SARSA($\lambda$) trace target | $Q^\pi$ | 0.01522 |
| `q_lambda` | Watkins Q($\lambda$) trace target | $Q^*$ | 0.00000 |

The error column is the maximum absolute difference from the exact reference
after the demo run, rounded to five decimal places. The exact references solve
the linear Bellman equation for $Q^\pi$ and run value iteration for $Q^*$.

All variants share `gamma`, `alpha`, `episodes` and `seed`. `n_step` adds
`n_step` and the two trace variants add `lam`. `td0` learns state values; the
other six learn action values and expose `state_values()` as the row maximum.
The behaviour policy is an argument to `fit`, not a property of the learner, so
the same episodes can be replayed by every variant. The off-policy variants
need the behaviour policy only to generate data; the on-policy variants also use
it as the target policy.

The zeros in the error column are not a mistake. Expected SARSA's target is a
deterministic function of the table once the policy is fixed, so with no
sampled next action there is no target noise; Q-learning's max is likewise
deterministic. The remaining error in those rows is at round-off level. The
chain's transitions and rewards are deterministic as well, so those two tables
land on their fixed points rather than near them. SARSA, n-step and
SARSA(lambda) sample the next action, so they retain a noise floor set by the
constant step size.

The demo uses a deliberately high exploration rate. At epsilon 0.7 the gap
between $Q^*$ and $Q^\pi$ is 0.0501 at the detour action, large enough to see
after 10,000 short episodes. With a smaller epsilon the gap shrinks and the
on-policy and off-policy tables become harder to distinguish.

## Derivation

### Returns and Bellman equations

For a trajectory $S_0,A_0,R_1,S_1,\ldots$, the discounted return from time $t$ is

$$
G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}.
\qquad (1)$$

The action value of a policy is the expected return,

$$
Q^\pi(s,a)=\mathbb{E}_\pi\left[G_t\mid S_t=s,A_t=a\right],
\qquad (2)$$

and it satisfies the Bellman expectation equation

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)\sum_{a'}\pi(a'\mid s')Q^\pi(s',a').
\qquad (3)$$

The optimal action value is the fixed point of the same equation with a max
instead of the policy average. Everything below is a sampled way to approach
one of these two fixed points.

### TD(0)

Let $V$ be the current estimate. After observing $(S_t,A_t,R_{t+1},S_{t+1})$,
define

$$
\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t),
\qquad
V(S_t)\leftarrow V(S_t)+\alpha\delta_t.
\qquad (4)$$

This is stochastic approximation on the Bellman equation. The expected update
is a contraction for $\gamma<1$, so with step sizes satisfying

$$
\sum_t\alpha_t=\infty,
\qquad
\sum_t\alpha_t^2<\infty,
\qquad (5)$$

and with every state visited infinitely often, the tabular estimate converges
to $V^\pi$ with probability one. A constant step size violates the second
condition. It converges instead to a neighbourhood whose width scales with
$\alpha$, which is why the demo reports errors rather than exact equality.

The bias-variance trade is the reason TD exists. A Monte Carlo target is
unbiased but has variance proportional to the episode length. A one-step TD
target has variance from one reward and one state transition, but its bias is
proportional to the error in $V(S_{t+1})$. N-step returns and traces move along
that spectrum.

### On-policy and off-policy control

SARSA applies (4) to action values and uses the action that was actually taken:

$$
\delta_t=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})-Q(S_t,A_t).
\qquad (6)$$

The pair $(S_t,A_t,S_{t+1},A_{t+1})$ gives the algorithm its name. Because the
next action is sampled from the behaviour policy, SARSA evaluates that policy,
including its exploration. Q-learning replaces the sampled next action with the
best one:

$$
\delta_t=R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')-Q(S_t,A_t).
\qquad (7)$$

The target no longer depends on the behaviour action, so the estimate converges
to $Q^*$ as long as every pair is visited often enough. Expected SARSA keeps the
on-policy target but removes the action sample:

$$
\delta_t=R_{t+1}+\gamma\sum_{a'}\pi(a'\mid S_{t+1})Q(S_{t+1},a')-Q(S_t,A_t).
\qquad (8)$$

The expectation is over the target policy. When behaviour and target coincide,
as in the demo, $\pi$ is the behaviour policy. When they differ, using the
behaviour distribution here silently evaluates the wrong policy.

### N-step returns

The one-step target bootstraps after one reward; the Monte Carlo target
bootstraps after the episode ends. The n-step return sits between them:

$$
G_{t:t+n}=\sum_{k=0}^{n-1}\gamma^k R_{t+k+1}
+\gamma^n Q(S_{t+n},A_{t+n}),
\qquad (9)$$

with the bootstrap term dropped when the episode ends at or before $t+n$. The update
is $Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha(G_{t:t+n}-Q(S_t,A_t))$. At $n=1$
this is exactly SARSA. At $n$ equal to the episode length it is Monte Carlo.
The demo checks the $n=1$ identity against the SARSA table.

### Eligibility traces

The lambda-return averages all n-step returns with a geometric weight:

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_{t:t+n}.
\qquad (10)$$

Computing it forward would require waiting for the whole episode. The backward
view is equivalent and online. Keep a trace $E_t(s,a)$ for every pair, increment
the trace of the visited pair, and update every pair in proportion to its trace:

$$
E_t(s,a)=\gamma\lambda E_{t-1}(s,a)+\mathbf{1}\{S_t=s,A_t=a\},
\qquad
Q\leftarrow Q+\alpha\delta_t E_t.
\qquad (11)$$

For on-policy SARSA(lambda), the TD error is (6). For Watkins' Q(lambda), the
error is (7) and the traces are cut whenever the next behaviour action is not
greedy with respect to the current table. The cut matters because the trace
summarises a trajectory that has stopped following the target policy; continuing
to update from it would mix the wrong distribution into the estimate. With
$\lambda=0$ the trace is only the current pair, and the algorithm reduces to its
one-step counterpart, which the demo checks for both trace variants.

### The chain's exact values

The goal pays 0.99 and every non-goal step costs 0.01. An optimal agent goes to
the goal immediately from either state, so $V^*(0)=V^*(1)=0.99$ and

$$
Q^*(0,0)=-0.01+\gamma V^*(1)=0.8810.
\qquad (12)$$

Under the epsilon-soft policy, the goal action is chosen with probability 0.65
and the detour with probability 0.35. The policy value at each state satisfies

$$
V^\pi=0.65\cdot0.99+0.35\cdot(-0.01+\gamma V^\pi),
\qquad (13)$$

which gives $V^\pi=0.9343$ and $Q^\pi(0,0)=0.8309$. The detour costs 0.0501 in
value under exploration. Q-learning reports the first number, SARSA the second.

## Code walkthrough

The file contains the environment, the rollout helper, the learner and the
demo. The learner is a single class with one table and one loop per trace
variant; the shared logic is the TD target.

### Environment and rollouts

The environment samples a next state from a transition row and returns the
expected reward of the pair.

```python
    def step(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[int, float, bool]:
        nxt = _sample(self.P[state, action], rng)
        return nxt, float(self.R[state, action]), bool(self.terminal[nxt])
```

A rollout records the states, actions and rewards until a terminal state is
entered. The terminal state is appended to the state list, so the last reward
has a next state to bootstrap from and a flag that suppresses the bootstrap.

```python
    for _ in range(max_steps):
        action = _sample(policy[state], rng)
        nxt, reward, done = env.step(state, action, rng)
        states.append(nxt)
        actions.append(action)
        rewards.append(reward)
        state = nxt
        if done:
            return (
                np.asarray(states, dtype=int),
                np.asarray(actions, dtype=int),
                np.asarray(rewards, dtype=float),
            )
    return None
```

The `max_steps` guard exists for environments that might not terminate; a
truncated rollout is discarded rather than treated as terminal, because
pretending a time limit is a terminal state biases the value downwards. The
demo has no truncations, which it asserts.

### TD(0)

The state-value update is the whole algorithm.

```python
    def _learn_values(
        self, rollout: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        states, _, rewards = rollout
        values = self.values_
        for t in range(len(rewards)):
            state = states[t]
            nxt = states[t + 1]
            target = rewards[t]
            if not self.terminal_[nxt]:
                target += self.gamma * values[nxt]
            values[state] += self.alpha * (target - values[state])
            self.updates_ += 1
```

The terminal check is the only subtle line. If `nxt` is terminal, its value is
zero by definition and the target is just the reward. Bootstrapping from a
terminal state would add a value that no future reward supports.

### One-step targets

The one-step variants share a target function and differ only in the future
term.

```python
        if self.terminal_[nxt]:
            return reward
        q = self.q_
        if self.variant == "sarsa":
            future = q[nxt, next_action]
        elif self.variant == "q_learning":
            future = float(q[nxt].max())
        else:
            future = float(policy[nxt] @ q[nxt])
        return reward + self.gamma * future
```

The `else` branch is expected SARSA. The dot product is the expectation of the
next action value under the policy row, which is exactly the sum in (8). SARSA
indexes the next action that the rollout actually took; Q-learning ignores it
and takes the maximum.

### N-step returns

The n-step target adds rewards until the horizon or the end of the episode,
then bootstraps if the horizon is still inside the episode.

```python
        for t in range(n):
            total = 0.0
            power = 1.0
            for step in range(self.n_step):
                if t + step >= n:
                    break
                total += power * rewards[t + step]
                power *= self.gamma
            if t + self.n_step < n:
                total += power * q[states[t + self.n_step], actions[t + self.n_step]]
```

`power` is $\gamma^{\text{step}}$ inside the loop and $\gamma^n$ when the loop
runs to the horizon. The
condition `t + self.n_step < n` means there are at least $n$ rewards and a
state at $t+n$ to bootstrap from. When the episode ends earlier, the loop has
already accumulated every remaining reward and no bootstrap is added.

### Traces

The trace update is the same for both variants; only the TD error and the
post-update trace rule differ.

```python
            if self.variant == "sarsa_lambda":
                future = 0.0 if done else q[nxt, actions[t + 1]]
                delta = rewards[t] + self.gamma * future - q[state, action]
                traces[state, action] += 1.0
                q += self.alpha * delta * traces
                traces *= self.gamma * self.lam
            else:
                future = 0.0 if done else float(q[nxt].max())
                delta = rewards[t] + self.gamma * future - q[state, action]
                traces[state, action] += 1.0
                q += self.alpha * delta * traces
                if done:
                    traces.fill(0.0)
                else:
                    greedy = bool(actions[t + 1] == int(np.argmax(q[nxt])))
                    if not greedy:
                        traces.fill(0.0)
                    else:
                        traces *= self.gamma * self.lam
```

`q += self.alpha * delta * traces` is the dense form of (11): every pair with a
non-zero trace is moved by the same TD error, scaled by its eligibility. Watkins'
variant then asks whether the next action was greedy. If it was not, the trace
is cleared; if it was, the trace decays as usual. The check happens after the
update, so `q[nxt]` includes the effect of the current step, which is the
standard online order.

### Exact references

The demo needs an answer key. Policy evaluation solves the linear system for
$Q^\pi$, and value iteration supplies $Q^*$.

```python
def _policy_values(
    env: TabularEnv, policy: np.ndarray, gamma: float
) -> np.ndarray:
    n, m = env.R.shape
    system = np.eye(n * m)
    for state in range(n):
        for action in range(m):
            row = state * m + action
            system[row] -= gamma * (env.P[state, action][:, None] * policy).ravel()
    q = np.linalg.solve(system, env.R.ravel())
    return q.reshape(n, m)
```

The matrix is $(nm)\times(nm)$. Row $(s,a)$ starts as the identity and subtracts
$\gamma p(s'\mid s,a)\pi(a'\mid s')$ in every column $(s',a')$, which is the
Bellman equation rearranged. With three states and two actions the system is
$6\times6$, so the exact answer is cheap.

The checks are as important as the updates:

```python
    one_step = TemporalDifference(variant="n_step", n_step=1, **common)
    one_step.fit(env, policy)
    assert np.allclose(one_step.q_, sarsa.q_, atol=1e-12)
    no_trace = TemporalDifference(variant="sarsa_lambda", lam=0.0, **common)
    no_trace.fit(env, policy)
    assert np.allclose(no_trace.q_, sarsa.q_, atol=1e-12)
```

These identities are the cheapest way to catch an indexing error in the
n-step queue or the trace decay. With $n=1$ the n-step target must equal the
SARSA target for every transition, and with $\lambda=0$ the only non-zero trace
is the pair being updated. Both checks use the same seeds, so the rollouts are
identical and the tables must match bit for bit up to round-off.

## Complexity

Let $n$ be the number of states, $m$ the number of actions, $E$ the number of
episodes and $T$ the average episode length.

| Variant | Work per update | Memory |
|:--|:--|:--|
| `td0` | $O(1)$ | $O(n)$ |
| `sarsa`, `q_learning`, `expected_sarsa` | $O(1)$ or $O(m)$ | $O(nm)$ |
| `n_step` | $O(n_{\text{step}})$ | $O(nm)$ |
| `sarsa_lambda`, `q_lambda` | $O(nm)$ dense | $O(nm)$ |

A one-step tabular update touches one entry; expected SARSA also reads the
policy row and the next state's action values, which is $O(m)$. The n-step
variant sums at most `n_step` rewards per transition. The trace variants update
the whole table on every step because the implementation keeps a dense trace
array; a sparse implementation would touch only the pairs with non-zero traces,
but the dense version is simpler and the tables here are tiny.

Total fit cost is $O(ET)$ updates times the per-update cost, plus the rollout
cost. The demo performs 15,364 updates across 10,000 episodes, so the average
episode is under two steps: the epsilon-soft policy reaches the goal quickly.
The exact references cost $O((nm)^3)$ for the linear solve and a few sweeps for
value iteration, both negligible at this size.

## Failure modes

1. **The deadly triad.** Off-policy learning, bootstrapping and function
   approximation together can diverge, even on small MDPs. Tabular Q-learning
   is safe because each pair has its own entry; a neural network that shares
   weights across pairs is not. Target networks, replay buffers and careful
   step sizes are the standard mitigations, not proofs.

2. **Exploration that never stops.** Q-learning converges to the optimal
   policy only if every pair is visited often enough. A greedy behaviour policy
   that never tries an action cannot learn its value. Epsilon-greedy with a
   decaying epsilon, or optimistic initialisation, provides the visits; the
   demo uses a fixed high epsilon so the comparison is clean.

3. **A step size that is too large or too small.** Large alpha makes the table
   jump between samples and can diverge; small alpha is stable but slow. The
   Robbins-Monro conditions in (5) are the theoretical answer for stationary
   problems; constant alpha is the practical answer for non-stationary ones,
   at the cost of a noise floor.

4. **Bootstrapping from a terminal state.** The terminal value is zero. Adding
   $\gamma V(S_{t+1})$ when $S_{t+1}$ is terminal inflates every value near the
   goal. Equally, treating a time-limit truncation as a true terminal state
   biases values downwards; truncation should either be discarded or handled
   with a bootstrap.

5. **Off-policy traces without a cut.** A trace summarises a trajectory. If the
   trajectory stops following the target policy, the trace no longer represents
   the target distribution. Watkins' cut is one fix; per-decision importance
   sampling is another. Naively applying SARSA(lambda) traces to a Q-learning
   target is biased.

6. **Expecting over the wrong policy.** Expected SARSA's target must use the
   policy being evaluated. Using the behaviour distribution while the target is
   greedy turns the update into a biased mixture and can prevent convergence to
   either policy.

7. **Lambda too close to one.** The lambda-return approaches the Monte Carlo
   return: lower bias, higher variance, and traces that stay alive for a long
   time. Large lambda with a large alpha is a common source of instability.
   Lambda near zero is safer but loses the long-range credit assignment that
   traces were meant to provide.

8. **Reward scale.** Alpha is not scale-free. Multiplying every reward by ten
   multiplies the TD errors by ten, and a step size that was stable becomes
   explosive. Normalise rewards or tune alpha after changing the reward.

9. **Non-stationarity.** A decaying step size assumes the world is fixed. If
   the environment changes, the estimate must keep moving; constant alpha or a
   floor on the schedule is the right choice, and the "converged" table is
   better read as a moving average.

## Applications

TD learning is the prediction engine behind most value-based reinforcement
learning. TD-Gammon showed that a TD-trained value function could play
backgammon at a high level; DQN replaced the table with a convolutional network
and added replay and target networks to keep the deadly triad under control.
The same critic appears inside actor-critic methods, where TD errors supply the
advantage estimates that drive the policy update.

Outside games, TD is used wherever a simulator or a logged sequence gives
delayed rewards: inventory replenishment, maintenance scheduling, clinical
treatment policies and recommendation systems that care about long-term
engagement rather than the next click. The tabular versions in this atom are
the reference implementations for those systems: they show what the estimator
is trying to compute before function approximation and engineering compromise
the guarantee.

The TD error also has a biological interpretation. Dopamine signals in the
mammalian brain resemble a reward prediction error, and TD provides a precise
computational account of how such a signal could support learning. That link
made TD one of the few algorithms with a serious neuroscience literature as
well as a machine-learning one.

## References

- Sutton (1988), *Learning to Predict by the Methods of Temporal Differences*.
  TD(0), TD(lambda) and the forward/backward equivalence.
- Watkins (1989), *Learning from Delayed Rewards*. The Q-learning update and
  its convergence conditions.
- Rummery and Niranjan (1994), *On-Line Q-Learning Using Connectionist Systems*.
  The SARSA algorithm.
- van Seijen, van Hasselt, Whiteson and Wiering (2009), *A Theoretical and
  Empirical Analysis of Expected Sarsa*. The expected-SARSA target and its
  variance reduction.
- Precup, Sutton and Singh (2000), *Eligibility Traces for Off-Policy Policy
  Evaluation*. Off-policy traces and the corrections they need.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*. The
  standard treatment of TD, n-step returns and traces.
- Baird (1995), *Residual Algorithms: Reinforcement Learning with Function
  Approximation*. The divergence example behind the deadly triad.
- Mnih et al. (2015), *Human-level Control through Deep Reinforcement
  Learning*. DQN, replay and target networks at scale.
