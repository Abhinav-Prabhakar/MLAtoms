# Deep Q-networks — replay, targets, duelling, prioritised, C51, Rainbow-lite

Deep Q-learning replaces a table with a neural network. That one change makes
the update unstable: consecutive samples are correlated, the regression target
moves with the parameters being fitted, and a small change in the weights can
change the value of many states at once. DQN's contribution is a set of
stabilisers around the same Bellman target, not a new objective. This atom
implements seven configurations on one interface: `dqn`, `double_dqn`,
`dueling`, `prioritized`, `n_step_dqn`, `c51` and `rainbow_lite`.

The demo is a six-state corridor. States 1 to 4 are non-terminal; state 0 is a
pit worth -1, state 5 is a goal worth +1, and every other move costs 0.01.
Action 0 moves left, action 1 moves right, and an episode begins uniformly in
states 1 to 4. The optimal values are 0.7019, 0.7910, 0.8900 and 1.0000, with a
mean of 0.8457 over the start states. A one-hidden-layer network with 32 ReLU
units is trained for 8,000 transitions and 7,801 gradient steps. The maximum
error against the exact values is 0.00000 for `dqn`, `double_dqn` and `dueling`,
0.00551 for `prioritized`, 0.01624 for `n_step_dqn`, 0.00010 for `c51` and
0.02811 for `rainbow_lite`. The n-step variants carry a small off-policy bias,
explained below; the others are at round-off level.

## Intuition

Tabular Q-learning stores one number per state-action pair. It cannot
generalise: a state never visited has no value, and a state space with a million
entries needs a million updates before anything is known. A neural network
shares parameters across states and interpolates between them, so experience in
one part of the space can improve estimates elsewhere. The cost is that the
update is no longer local. Changing a weight changes the value of many states,
including states whose targets have not been computed yet.

The naive combination of Q-learning and a network is unstable for three reasons,
often called the deadly triad: off-policy data, bootstrapping and function
approximation. Replay makes the data closer to independent samples and lets one
transition be reused; a target network freezes the bootstrap value for a while,
so the regression target does not chase the parameters; and the loss is written
as a supervised regression, so the machinery of stochastic gradient descent
applies. None of these is a proof of convergence. They are engineering devices
that make the fixed point reachable in practice.

The variants each attack a different failure of the baseline. Double DQN
reduces the upward bias of the max. Duelling separates the value of a state from
the advantage of each action, so the network can learn that a state is good
without relearning the same fact for every action. Prioritised replay spends
gradient steps on transitions whose error is still large. N-step returns
propagate reward faster through a long episode. C51 predicts a distribution
over returns rather than a single mean, which gives the network more signal and
makes risk-sensitive decisions possible. Rainbow-lite combines five of these
ideas and leaves out noisy networks, the sixth Rainbow component.

## Variants

| Variant | Target | Network | Replay | Error |
|:--|:--|:--|:--|--:|
| `dqn` | $r+\gamma\max_{a'}Q^-(s',a')$ | MLP | uniform | 0.00000 |
| `double_dqn` | $r+\gamma Q^-(s',\arg\max_{a'}Q(s',a'))$ | MLP | uniform | 0.00000 |
| `dueling` | $r+\gamma\max_{a'}Q^-(s',a')$ | duelling MLP | uniform | 0.00000 |
| `prioritized` | $r+\gamma\max_{a'}Q^-(s',a')$ | MLP | proportional | 0.00551 |
| `n_step_dqn` | $n$-step return | MLP | uniform | 0.01624 |
| `c51` | projected atom distribution | categorical MLP | uniform | 0.00010 |
| `rainbow_lite` | projected $n$-step | duelling categorical | proportional | 0.02811 |

The error column is the maximum absolute difference from the exact action
values after the demo run, rounded to five decimal places. `Q^-` is the target
network. The baseline loss is the Huber loss between $Q(s,a)$ and the target;
the distributional variants use a cross-entropy between atom distributions.

All variants share `gamma`, `lr`, `hidden`, `batch_size`, `buffer_size`,
`warmup`, `steps`, `target_sync`, `epsilon` and `seed`. `n_step_dqn` and
`rainbow_lite` read `n_step`; the other variants always use one-step returns.
`c51` and `rainbow_lite` read `atoms`, `v_min` and `v_max`. `prioritized` and
`rainbow_lite` read `priority_alpha` and `priority_beta`. The demo uses
$\gamma=0.9$, 32 hidden units, batch 64, a replay buffer of 2,000 transitions,
200 warm-up steps, 8,000 environment steps, a target copy every 100 steps,
$\epsilon=0.05$ and a learning rate of 0.003.

The demo's transitions are deterministic and the rewards are exact, so the
one-step variants converge to machine precision. That is deliberate: it makes
the exact values a clean answer key. The n-step variants cannot reach the same
precision because their target uses the rewards of the behaviour trajectory,
not the rewards of the greedy trajectory. With random starts and a small
exploration rate the gap is under 0.03; with a larger epsilon it grows, which is
the subject of the derivation and the failure modes.

## Derivation

### The Bellman target

For a policy $\pi$, the action value satisfies the Bellman expectation equation

$$
Q^\pi(s,a)=\mathbb{E}\left[r(s,a)+\gamma Q^\pi(s',a')\right],
\qquad a'\sim\pi(\cdot\mid s').
\qquad (1)$$

The optimal action value replaces the expectation over $a'$ with a maximum:

$$
Q^*(s,a)=\mathbb{E}\left[r(s,a)+\gamma\max_{a'}Q^*(s',a')\right].
\qquad (2)$$

Tabular Q-learning samples the expectation and moves one entry towards the
right-hand side. With a function approximator $Q_\theta$, the same move is a
regression:

$$
L(\theta)=\mathbb{E}\left[\left(r+\gamma\max_{a'}Q_{\theta^-}(s',a')
-Q_\theta(s,a)\right)^2\right],
\qquad (3)$$

where $\theta^-$ is a target network. The gradient is

$$
\nabla_\theta L=-2\,\delta\,\nabla_\theta Q_\theta(s,a),
\qquad
\delta=r+\gamma\max_{a'}Q_{\theta^-}(s',a')-Q_\theta(s,a).
\qquad (4)$$

The implementation uses the Huber loss, which is quadratic for $|\delta|\le1$
and linear beyond it, so the gradient is $\mathrm{clip}(\delta,-1,1)$.

### Why a target network is needed

If the same parameters appear on both sides of (3), the regression target moves
whenever the prediction moves. The update is chasing a point that runs away
from it. The target network breaks the feedback by holding $\theta^-$ fixed for
$C$ steps and then copying $\theta$. The cost is a lag: the target is stale by
at most $C$ updates. A small $C$ tracks the online network but brings back the
chase; a large $C$ gives a stable target that may be far from the current
estimate. The demo copies every 100 steps, a common compromise.

Replay addresses a different problem. Consecutive transitions from one episode
are highly correlated: if the agent is in the top-left corner, the next sample
is probably also near the top-left corner. A gradient step on a correlated
batch overfits that region. The buffer stores transitions and samples a batch
uniformly, which decorrelates the samples and lets rare transitions be replayed.
The buffer also makes off-policy learning possible, because old transitions
remain available after the policy has changed.

### Double Q-learning

The max in (3) is applied to noisy estimates. If each action value is perturbed
by independent noise $\epsilon_a$ with mean zero, then

$$
\mathbb{E}\left[\max_a\left(Q(s,a)+\epsilon_a\right)\right]\ge\max_a Q(s,a),
\qquad (5)$$

with strict inequality whenever at least two actions are close. The max selects
the largest upward perturbation, so the target is optimistic. The bias is
compounded by bootstrapping: an overestimated value becomes part of the next
target.

Double Q-learning decouples selection from evaluation. The online network
chooses the action,

$$
a^*=\arg\max_{a'}Q_\theta(s',a'),
\qquad (6)$$

and the target network evaluates it:

$$
y=r+\gamma Q_{\theta^-}(s',a^*).
\qquad (7)$$

If the two networks have independent errors, the selection is no longer
correlated with the evaluation noise, and the bias shrinks. Double DQN is a
one-line change to the target, but it changes the fixed point of the update and
usually improves stability.

### Duelling architecture

A duelling network splits the output into a state value $V(s)$ and an advantage
$A(s,a)$ for each action, then combines them:

$$
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal{A}|}\sum_{a'}A(s,a').
\qquad (8)$$

The subtraction resolves an identifiability problem. Adding a constant $c$ to
$V$ and subtracting $c$ from every advantage leaves $Q$ unchanged; without the
mean, the decomposition is not unique and the two streams can drift. The mean
forces the advantages to sum to zero, which pins down $V$ as the average value
of the state.

The gradient of (8) is simple. For a gradient $g_a=\partial L/\partial Q(s,a)$,

$$
\frac{\partial L}{\partial V}=\sum_a g_a,
\qquad
\frac{\partial L}{\partial A_a}=g_a-\frac{1}{|\mathcal{A}|}\sum_{a'}g_{a'}.
\qquad (9)$$

The value stream receives the sum of the action gradients; the advantage stream
receives the centred gradients. The shared trunk therefore learns a state value
that is useful for every action, while the advantage head only has to represent
differences between actions.

### Prioritised replay

Uniform replay treats every transition as equally informative. In practice, a
transition whose TD error is still large has more to teach. Prioritised replay
samples transition $i$ with probability

$$
P(i)=\frac{p_i^\alpha}{\sum_j p_j^\alpha},
\qquad p_i=|\delta_i|+\epsilon,
\qquad (10)$$

and corrects the resulting bias with an importance weight

$$
w_i=\left(NP(i)\right)^{-\beta},
\qquad (11)$$

normalised by the largest weight in the batch. With $\beta=0$ the update is
biased but has low variance; with $\beta=1$ the expectation is unbiased but the
variance can be large. The demo uses $\alpha=0.4$ and $\beta=0.4$. New
transitions receive the current maximum priority so that they are seen at least
once.

### N-step returns

A one-step target bootstraps after one reward. An $n$-step target waits for $n$
rewards:

$$
G_{t:t+n}=\sum_{k=0}^{n-1}\gamma^k R_{t+k+1}
+\gamma^n\max_{a'}Q_{\theta^-}(S_{t+n},a'),
\qquad (12)$$

with the bootstrap dropped when the episode ends before $t+n$. The target
propagates reward faster and usually has lower bias, because it relies on the
network for fewer steps. It also has higher variance, and its intermediate
rewards are the rewards of the behaviour trajectory.

That last point is subtle. The actions $A_{t+1},\ldots,A_{t+n-1}$ are sampled
from the behaviour policy, while only the final bootstrap is greedy. The
expectation of (12) is therefore not the $n$-step Bellman optimality operator.
The fixed point is a hybrid that depends on the behaviour policy. With a greedy
behaviour policy the hybrid is $Q^*$; with an exploratory policy it is biased.
The demo keeps $\epsilon=0.05$ and randomises the start state, so the bias is
small but visible. The failure-modes section returns to this point.

### C51: a distribution over returns

The value is an expectation, but the return is a random variable. C51 models
its distribution over a fixed support

$$
z_i=v_{\min}+i\,\Delta,
\qquad
\Delta=\frac{v_{\max}-v_{\min}}{K-1},
\qquad i=0,\ldots,K-1,
\qquad (13)$$

with a categorical distribution $p_\theta(z_i\mid s,a)$. The distributional
Bellman target is

$$
\mathcal{T}Z(s,a)=R(s,a)+\gamma Z(s',a^*),
\qquad (14)$$

which generally falls between the atoms. The projection $\Phi$ moves each atom's
probability to the two nearest atoms:

$$
\Phi(\hat{\mathcal{T}}Z)_i
=\sum_j p_j\left[(1-f_j)\mathbf{1}\{i=l_j\}+f_j\mathbf{1}\{i=u_j\}\right],
\qquad (15)$$

where $l_j$ and $u_j$ are the atoms below and above $r+\gamma z_j$, clipped to
the support, and $f_j$ is the fractional position between them. The network is
trained with the cross-entropy

$$
L(\theta)=-\sum_i \Phi(\hat{\mathcal{T}}Z)_i\log p_\theta(z_i\mid s,a).
\qquad (16)$$

The expected action value is recovered as $\sum_i z_i p_\theta(z_i\mid s,a)$.
For a terminal transition the target is a point mass at the reward, projected
onto the same support.

### Rainbow-lite

Rainbow combines six components: double Q-learning, prioritised replay,
duelling, multi-step returns, distributional values and noisy networks.
`rainbow_lite` implements the first five. Its network has a shared trunk and two
distributional heads, one for $V$ and one for $A$. The heads produce logits over
the atoms, which are combined before the softmax:

$$
\ell_i(s,a)=\ell_i^V(s)+\ell_i^A(s,a)-\frac{1}{|\mathcal{A}|}\sum_{a'}\ell_i^A(s,a').
\qquad (17)$$

The softmax is applied to $\ell_i$ over $i$, then the categorical loss (16) is
used. The target is the projected $n$-step distribution, with the action chosen
by the online head and evaluated by the target head. Prioritised replay samples
the transitions by their cross-entropy error.

## Code walkthrough

The file contains the corridor, the replay buffer, the network and the demo.
The network is a small MLP written with explicit forward and backward passes;
there is no autograd.

### The environment

The corridor is deliberately small enough that its optimal values can be
computed by value iteration.

```python
    def step(self, action: int) -> tuple[int, float, bool]:
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        state = self.state
        nxt = state - 1 if action == 0 else state + 1
        if nxt <= 0:
            return 0, -1.0, True
        if nxt >= 5:
            return 5, 1.0, True
        self.state = nxt
        return nxt, -0.01, False
```

The reward is paid on entering the next state, and the episode ends on entering
0 or 5. Entering the goal gives +1; entering the pit gives -1. The random start
in `reset` is what gives every state enough visits at a small exploration rate.

### Prioritised sampling

The buffer stores one priority per transition. Sampling builds a cumulative
distribution and draws indices; the importance weight corrects the
over-sampling of high-priority transitions.

```python
        if self.prioritised:
            probabilities = self.priorities[: self.size] ** self.alpha
            probabilities /= probabilities.sum()
            indices = self.rng.choice(self.size, size=batch, p=probabilities)
            weights = (self.size * probabilities[indices]) ** (-self.beta)
            weights /= weights.max()
        else:
            indices = self.rng.integers(0, self.size, size=batch)
            weights = np.ones(batch)
```

`self.size` is the number of valid entries, not the capacity. The normalisation
of the weights by their maximum keeps the largest weight at one, which makes the
effective step size independent of the batch.

### The duelling head

The forward pass computes the shared hidden layer once and then branches into
the value and advantage heads.

```python
        if self.duelling:
            v = h @ params["Wv"] + params["bv"]
            a = h @ params["Wa"] + params["ba"]
            if self.distributional:
                v = v.reshape(batch, 1, self.atoms)
                a = a.reshape(batch, self.n_actions_, self.atoms)
                logits = v + a - a.mean(axis=1, keepdims=True)
                return _softmax(logits), cache
            a = a.reshape(batch, self.n_actions_)
            return v + a - a.mean(axis=1, keepdims=True), cache
```

For the distributional case, the combination happens in logit space and the
softmax is applied afterwards. That is a design choice: combining probabilities
directly can produce negative entries, while combining logits is always a valid
categorical distribution. The two heads share the same support.

The backward pass is the chain rule through (8) and the shared trunk.

```python
            if self.distributional:
                dv = dout.sum(axis=1)
                da = dout - dout.mean(axis=1, keepdims=True)
                grads["Wv"] = h.T @ dv
                grads["bv"] = dv.sum(axis=0)
                flat = da.reshape(batch, -1)
                grads["Wa"] = h.T @ flat
                grads["ba"] = flat.sum(axis=0)
                dh = dv @ self.params_["Wv"].T + flat @ self.params_["Wa"].T
```

`dv` is the sum of the action gradients, and `da` is the centred gradient. The
same code handles the scalar case with a different reshape; the only difference
is whether the atom dimension is present.

### The C51 projection

The projection is the most delicate part of the distributional variant. Each
target atom is clipped to the support, located between two grid points, and its
probability is split between them.

```python
        if np.any(live):
            atoms = np.clip(
                rewards[live, None] + self.gamma**self.n_step * self.support,
                self.v_min,
                self.v_max,
            )
            lower = np.clip(
                np.floor((atoms - self.v_min) / self.delta).astype(int),
                0,
                self.atoms - 1,
            )
            upper = np.clip(lower + 1, 0, self.atoms - 1)
            fraction = (atoms - self.v_min) / self.delta - lower
            rows = np.where(live)[0][:, None]
            np.add.at(target, (rows, lower), next_probs[live] * (1.0 - fraction))
            np.add.at(target, (rows, upper), next_probs[live] * fraction)
```

`rows` must be the indices of the non-terminal entries, not a fresh range. A
fresh range writes the projections of later entries into the rows of earlier
terminal entries, silently losing probability mass. The demo asserts that the
returned probabilities sum to one, which catches that class of bug.

The terminal branch is a separate point mass:

```python
        if np.any(dones):
            position = np.clip(rewards[dones], self.v_min, self.v_max)
            position = (position - self.v_min) / self.delta
            lower = np.clip(np.floor(position).astype(int), 0, self.atoms - 1)
            upper = np.clip(lower + 1, 0, self.atoms - 1)
            fraction = position - lower
            rows = np.where(dones)[0]
            np.add.at(target, (rows, lower), 1.0 - fraction)
            np.add.at(target, (rows, upper), fraction)
```

A terminal transition has no future distribution to project. Its target is a
delta at the reward, spread over the two neighbouring atoms. Using the next
state's distribution here would inject the value of a state the agent has
already left.

### Double targets

The target function is shared by all variants. The double branch differs only
in where the action comes from.

```python
        next_values, _ = self._forward(self.target_, next_states)
        rows = np.arange(len(next_states))
        if self.double:
            online, _ = self._forward(self.params_, next_states)
            best = (
                (online @ self.support).argmax(axis=1)
                if self.distributional
                else online.argmax(axis=1)
            )
        else:
            best = (
                (next_values @ self.support).argmax(axis=1)
                if self.distributional
                else next_values.argmax(axis=1)
            )
        if self.distributional:
            return self._project(rewards, next_values[rows, best], dones)
        bootstrap = next_values[rows, best]
        return rewards + self.gamma**self.n_step * bootstrap * (~dones)
```

The distributional branch selects the action by the expected value of the
distribution, then projects the distribution at that action. The scalar branch
returns the usual one-step or $n$-step target. The discount is
$\gamma^{n_{\text{step}}}$, which is $\gamma$ for the one-step variants.

### N-step storage

The buffer stores one transition per environment step for the one-step
variants. The n-step variants keep a short queue and emit a transition only
when the return is complete.

```python
        if self.n_step == 1:
            self.replay_.add(state, action, reward, next_state, done)
            return
        self._pending.append((state, action, reward, next_state, done))
        if done:
            while self._pending:
                self._emit(len(self._pending), True)
        elif len(self._pending) == self.n_step:
            self._emit(self.n_step, False)
```

The emission sums the queued rewards with the discount and uses the state after
the horizon as the bootstrap state.

```python
        state, action = self._pending[0][0], self._pending[0][1]
        total = 0.0
        power = 1.0
        for index in range(horizon):
            total += power * self._pending[index][2]
            power *= self.gamma
        next_state = self._pending[horizon - 1][3]
        self.replay_.add(state, action, total, next_state, terminal)
        self._pending.popleft()
```

At the end of an episode the queue is flushed from the front, so the first
emitted transition gets the full remaining horizon and later ones get shorter
horizons. Every flushed transition is marked terminal, because none of them has
a future state to bootstrap from.

### The update

The update samples a batch, computes the target, evaluates the chosen actions
and backpropagates only through those actions.

```python
        target = self._targets(next_states, rewards, dones)
        output, cache = self._forward(self.params_, states)
        if self.distributional:
            chosen = output[rows, actions]
            errors = -np.sum(target * np.log(chosen + 1e-8), axis=1)
            dout = np.zeros_like(output)
            dout[rows, actions] = (
                (chosen - target) * weights[:, None] / len(states)
            )
        else:
            delta = output[rows, actions] - target
            errors = np.abs(delta)
            dout = np.zeros_like(output)
            dout[rows, actions] = np.clip(delta, -1.0, 1.0) * weights / len(states)
```

For the scalar variants, `dout` is zero for every action except the one that was
taken; the Huber gradient is the clipped delta. For the distributional variants,
the gradient of the cross-entropy with respect to the logits is the predicted
distribution minus the target distribution, again only for the chosen action.
The `errors` are the priorities for the next replay update.

### Target synchronisation

The training loop alternates environment steps and gradient steps, and copies
the online parameters into the target every `target_sync` steps.

```python
            if self.replay_.size >= self.warmup:
                self._update()
            if (step + 1) % self.target_sync == 0:
                self.target_ = {
                    key: value.copy() for key, value in self.params_.items()
                }
```

The warm-up matters: updating before the buffer has enough transitions would
train the same few samples repeatedly. The target copy is a full dictionary
copy, so the two networks never share arrays.

## Complexity

Let $n$ be the number of states, $m$ the number of actions, $d$ the hidden
width, $K$ the number of atoms, $B$ the batch size and $N$ the replay capacity.

| Operation | Time | Memory |
|:--|:--|:--|
| Forward, scalar | $O(d(n+m))$ | $O(d(n+m))$ |
| Forward, distributional | $O(d(n+mK))$ | $O(d(n+mK))$ |
| Backward | same as forward | same as forward |
| Uniform sample | $O(B)$ | $O(N)$ |
| Prioritised sample | $O(N+B\log N)$ | $O(N)$ |
| One gradient step | $O(Bd(n+mK))$ | $O(Bd(n+mK))$ |

The network is tiny in this atom: $n=6$, $m=2$, $d=32$ and $K=51$. The parameter
count is dominated by the output layer, which is $32\cdot102=3{,}264$ numbers
for the categorical head. The replay buffer stores 2,000 transitions; each
transition is six integers and two floats, so the buffer is negligible next to
the network.

The demo performs 7,801 gradient steps for most variants and 7,799 for
`rainbow_lite`, because the n-step queue delays the first stored transition by
two environment steps. Each step uses a batch of 64. The exact reference costs
a few thousand value-iteration sweeps over six states, which is far cheaper than
one gradient step.

## Failure modes

1. **The deadly triad.** Off-policy data, bootstrapping and function
   approximation can diverge together, even when each is stable alone. Baird's
   counterexample is the standard demonstration. Replay, target networks and
   small step sizes reduce the risk; they do not remove it. A diverging loss is
   a signal to lower the learning rate, shrink the network or increase the
   target-sync interval.

2. **Correlated replay.** A buffer that is too small, or sampling that follows
   the episode order, reintroduces the correlation the buffer was meant to
   remove. The network overfits the recent past and forgets old states. A
   capacity of at least a few thousand transitions and uniform sampling are the
   baseline; prioritised sampling changes the distribution but not the need for
   coverage.

3. **A target network that is too fast or too slow.** Copying every step
   removes the stabilising lag; copying too rarely leaves the target far from
   the online values and slows learning. The right interval depends on the
   learning rate and the environment. The demo uses 100 steps, roughly the
   length of several corridor episodes.

4. **Maximisation bias.** The max in the target picks the largest noisy action
   value, so Q-learning overestimates. Double DQN reduces the bias by choosing
   the action with the online network and evaluating it with the target
   network. The fix is not free: if the online network is badly wrong, it can
   choose a bad action, and the target will evaluate that bad action.

5. **C51 support mismatch.** Rewards outside $[v_{\min},v_{\max}]$ are clipped,
   so the distribution cannot represent them. Too few atoms make the projection
   coarse; too many atoms make the output layer large and the cross-entropy
   noisy. The support should cover the returns the agent can actually see, with
   a little margin. The demo uses $[-1.2,1.2]$ for rewards in $[-1,1]$.

6. **Prioritisation bias.** Sampling by TD error over-represents transitions
   that are hard, which can be exactly the transitions whose targets are wrong.
   Importance weights correct the bias in expectation, but the variance can be
   large. A high exponent $\alpha$ concentrates the buffer on a few samples; a
   low exponent approaches uniform replay. The demo uses 0.4 for stability.

7. **Off-policy n-step bias.** The intermediate rewards in an $n$-step return
   come from the behaviour policy, while the bootstrap is greedy. The fixed
   point is not $Q^*$ unless the behaviour is greedy. Importance sampling can
   correct the return, at the cost of variance. The practical alternatives are
   a small exploration rate, a behaviour policy close to greedy, or one-step
   targets. The demo's error of 0.016 to 0.028 is this bias, not an optimisation
   failure.

8. **Duelling identifiability.** Without the mean subtraction, the value and
   advantage streams can drift by a constant. The subtraction fixes the gauge,
   but it also means the value stream is the average over actions, not the
   value of the greedy action. Reading $V$ as the state value without accounting
   for the advantages is a common mistake.

9. **Reward scale and learning rate.** The Huber threshold and the learning
   rate are not scale-free. Multiplying the rewards by ten multiplies the TD
   errors by ten and can make Adam's fixed step size too large. Normalise the
   rewards, or tune the learning rate after changing their scale.

10. **Exploration that never covers the state space.** A greedy behaviour
    policy on a corridor with a pit may never visit the pit, so its value stays
    at the initial guess. The demo randomises the start state and keeps
    $\epsilon=0.05$, which is enough to see every state without making the
    n-step bias large.

## Applications

DQN made deep reinforcement learning practical on Atari, where the state is a
stack of pixels and the action set is small. The 2013 precursor learned seven
games from the same architecture; the 2015 paper scaled the system to 49 games
and outperformed prior methods on most of them. Double DQN, duelling,
prioritised replay and C51 each improved the benchmark, and Rainbow combined
them into a single agent that was stronger than any of its parts.

Outside games, DQN-style agents are used for discrete control and allocation:
data-centre cooling, inventory replenishment, energy storage, traffic signal
control and recommendation policies that optimise long-term engagement. The
distributional variants are attractive when the risk matters, because the
predicted distribution separates the mean from the tail. C51 is the simplest
distributional method; QR-DQN and IQN replace the fixed support with quantiles
or a continuous quantile function.

The limitations are equally important. DQN handles discrete actions; continuous
control needs actor-critic methods such as DDPG, TD3 or SAC. It is sample
hungry, sensitive to reward scale and prone to overestimation. The tabular
corridor in this atom is a testbed for the machinery, not a benchmark: it makes
the failure modes visible and the exact answer cheap to compute.

## References

- Mnih, Kavukcuoglu, Silver et al. (2015), *Human-level Control through Deep
  Reinforcement Learning*. The original DQN with replay and target networks.
- van Hasselt, Guez and Silver (2016), *Deep Reinforcement Learning with Double
  Q-Learning*. The decoupled selection and evaluation target.
- Wang, Schaul, Hessel et al. (2016), *Dueling Network Architectures for Deep
  Reinforcement Learning*. The value and advantage decomposition.
- Schaul, Quan, Antonoglou and Silver (2016), *Prioritized Experience Replay*.
  Proportional prioritisation and importance weights.
- Bellemare, Dabney and Munos (2017), *A Distributional Perspective on
  Reinforcement Learning*. C51 and the projected Bellman operator.
- Hessel, Modayil, van Hasselt et al. (2018), *Rainbow: Combining Improvements
  in Deep Reinforcement Learning*. The six-component agent.
- Baird (1995), *Residual Algorithms: Reinforcement Learning with Function
  Approximation*. The divergence example behind the deadly triad.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*. The
  Bellman equations, n-step returns and the control setting.
- Dabney, Rowland, Bellemare and Munos (2018), *Distributional Reinforcement
  Learning with Quantile Regression*. The quantile successor to C51.
