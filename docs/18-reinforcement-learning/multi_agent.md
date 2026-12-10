# Multi-agent RL — self-play, MADDPG, VDN and QMIX

Multi-agent RL is not single-agent RL with more actors. Other learning
agents make the environment itself non-stationary: the transition and reward
functions each agent faces change as the others learn. This atom covers the
three standard responses to that problem, one per setting. In rock-paper-
scissors, two independent tabular Q-learners playing each other for 20,000
rounds end with time-average policies $[0.334, 0.332, 0.333]$ and
$[0.332, 0.317, 0.351]$ — essentially the unique Nash equilibrium (uniform) —
with NashConv $0.035$. On a cooperative duo of point masses, MADDPG reaches
$-1.862$ per episode against a hand-coded heuristic's $-1.083$ and a zero
policy's $-63.542$. On an 8-cell corridor where two agents must swap ends
simultaneously, both VDN and QMIX learn a greedy joint policy that solves
the swap (18,033 and 17,318 gradient updates respectively), and QMIX's
mixing network is verified monotone in each agent's Q-value on 100 random
probes.

## Intuition

### The opponent is part of the environment — until it learns

Self-play folds the opponent into the dynamics: state is the opponent's
previous action, reward comes from the payoff matrix, and ordinary
Q-learning runs unchanged. The catch is in what converges. The *last*
iterate of self-play in a zero-sum game cycles forever (each policy is
constantly exploiting the current opponent); the *time average* is what
approaches equilibrium, exactly as in fictitious play. The demo therefore
reports average policies over the second half of training, and its NashConv
assert is about those averages, not about the greedy Q policies.

### Centralised training, decentralised execution

MADDPG's answer to non-stationarity is to give the critic everything: the
joint observation and joint action. Conditioned on all agents' actions, the
critic's target stops moving just because another agent's policy changed, so
each critic faces a stationary regression problem. The actors, by contrast,
see only their own observation — at execution time there is no centre to
consult. Training may use information that execution cannot.

### Factorise the team value so decentralised argmax is exact

VDN and QMIX attack cooperative discrete control from the value side. The
team Q-function is built from per-agent Q-values, $Q_1$ and $Q_2$, each
depending only on that agent's own observation history. Decentralised
execution needs $\arg\max_{a_1}Q_1$ and $\arg\max_{a_2}Q_2$ separately to
coincide with the joint $\arg\max$ over the team value. VDN buys this by
defining the team value as a plain sum. QMIX buys it with a monotonic mixing
network, $\partial f/\partial Q_i \ge 0$: raising any agent's individual
Q-value can never lower the team value, so joint and individual argmax
agree. Monotonicity is sufficient for this agreement, not necessary — that
restriction is the price, discussed under failure modes.

## Variants

| Variant | Setting | Coupling mechanism | Result |
|:--|:--|:--|--:|
| `self_play` | 3x3 zero-sum game | opponent folded into state | NashConv 0.035 |
| `maddpg` | duo, shared reward | centralised critics | $-1.862$ (heur. $-1.083$) |
| `vdn` | corridor swap, team reward | $Q_{tot}=Q_1+Q_2$ | solves the swap |
| `qmix` | corridor swap, team reward | monotonic mixing net | solves; monotone |

Shared network settings: hidden width 32, Adam at $0.003$, $\gamma=0.95$,
soft target coefficient $\tau=0.005$, batch 128, replay buffer 20,000,
1,000 warmup transitions. MADDPG runs 3,000 environment steps with Gaussian
exploration noise (std $0.1$). VDN/QMIX run 1,200 episodes with
$\varepsilon$-greedy behaviour decaying from 1.0 to 0.05 over the first 80%
of training; each agent observes only its own cell (one-hot over 8 cells).
Self-play runs 20,000 rounds at tabular rate $\alpha=0.15$ with
$\varepsilon$ decaying to 0.02, and counts action frequencies over the
second half only.

## Derivation

### NashConv: distance to equilibrium

For zero-sum payoff $A$ (antisymmetric, $A=-A^\top$) and mixed policies
$\pi_1,\pi_2$ with value $v=\sum_i\sum_j\pi_{1,i}A_{ij}\pi_{2,j}$ (zero at
the RPS equilibrium), exploitability is

$$
\mathrm{NashConv}(\pi_1,\pi_2)=
\left(\max_{a_1}\sum_j A_{a_1j}\pi_{2,j}-v\right)
+\left(\max_{a_2}\sum_i -A_{ia_2}\pi_{1,i}+v\right),
\qquad (1)$$
zero exactly at a Nash equilibrium. The demo's $0.035$ is small on the
payoff scale of $[-1,1]$, but note the measured policies deviate from
uniform mostly through sampling noise in the second player's average
($0.351$ on the third action).

### Self-play Q-update

Each player is a Q-learner whose state is the opponent's previous action
(index 3 at the start), updated against the matrix-game payoff:

$$
Q_i(s,a)\leftarrow Q_i(s,a)+\alpha\left[
r_i+\gamma\max_{a'}Q_i(s',a')-Q_i(s,a)\right],
\qquad (2)$$
with $s'$ the opponent's current action. The discount and the bootstrap
treat a repeated matrix game as a continuing discounted task — a modelling
choice made explicit here because it shapes what the Q-values mean (see
failure mode 2).

### MADDPG: centralised critic, deterministic actors

Agent $i$'s critic $Q_i$ takes the joint observation $s$ and joint action
$a=(a_1,a_2)$; its target uses the target policies for *both* agents:

$$
y_i=r+\gamma(1-d)\,\bar Q_i\!\left(s',\bar\mu_1(s'_1),\bar\mu_2(s'_2)\right),
\qquad
\nabla_{\theta_i}J_i\approx
\mathbb{E}\left[\nabla_{a_i}Q_i(s,a)\big|_{a_i=\mu_i(s_i)}
\nabla_{\theta_i}\mu_i(s_i)\right].
\qquad (3)$$

Only the slice of the critic gradient corresponding to agent $i$'s own
action flows into $\mu_i$; the other agent's action enters as a constant.

### VDN: additive factorisation

$$
Q_{\mathrm{tot}}(\tau,a)=Q_1(\tau_1,a_1)+Q_2(\tau_2,a_2),
\qquad (4)$$
trained by TD on the team reward with target
$r+\gamma(1-d)\sum_i\max_{a_i'}Q_i(\tau_i',a_i')$ (target networks). Both
agents receive the same TD error signal — the credit-assignment problem is
accepted, not solved.

### QMIX: monotonic mixing

$$
\frac{\partial f_s(Q_1,Q_2)}{\partial Q_i}\ge 0\quad(i=1,2)
\qquad\Longrightarrow\qquad
\arg\max_{a}f_s = \left(\arg\max_{a_1}Q_1,\;\arg\max_{a_2}Q_2\right).
\qquad (5)$$

The mixing weights are produced by a hypernetwork from the joint state and
passed through an absolute value, which enforces (5) structurally. The
second action in the conclusion is where decentralised execution comes from:
each agent maximises only its own $Q_i$.

## Code walkthrough

The file shares the DDPG atom's MLP and Adam helpers, then defines three
environments (`RockPaperScissors`, `DuoPointMass`, `TwoAgentCorridor`) and
one `MultiAgent` class whose `fit` dispatches on `variant`.

### Self-play update

```python
            for player in range(2):
                state = last[player]
                boot = float(q_values[player][targets[player]].max())
                old = q_values[player][state, actions[player]]
                q_values[player][state, actions[player]] = old + self.alpha * (
                    rewards[player] + self.gamma * boot - old
                )
```

Both players update from the same round with opposite rewards; the state
each bootstraps from is the action the opponent just played. Action
frequencies from the second half become `avg_policy1_`/`avg_policy2_`.

### MADDPG actor gradient slice

```python
                    dout = (
                        -dinputs[:, 2 + agent : 3 + agent]
                        * (1.0 - action**2)
                        / count
                    )
```

`dinputs` is $\nabla_a Q_i(s,a)$ for the full joint action; the slice
`2 + agent : 3 + agent` keeps only agent $i$'s component (the joint
observation occupies columns 0–1 of the critic input). The minus sign folds
in gradient *ascent* on $Q_i$, and $(1-\mathrm{action}^2)$ is the tanh
derivative of the deterministic actor.

### VDN target and team value

```python
            boot = np.sum(
                [q_next.max(axis=1) for q_next in q_next_t], axis=0
            )
            targets = rewards + self.gamma * (~dones) * boot
```

The bootstrap is the sum of per-agent maxima — equation (4)'s target form.
Training signal is the single team TD error $Q_1+Q_2-y$, backpropagated
identically into both agent networks.

### QMIX monotonic weights

```python
        w1 = np.abs(w1_raw).reshape(-1, 2, hidden_m)
        w2 = np.abs(w2_raw)
        pre = np.einsum("bi,bih->bh", q_values, w1) + b1
        hidden = np.maximum(pre, 0.0)
        qtot = np.einsum("bh,bh->b", hidden, w2) + b2
```

`w1` and `w2` are the hypernetwork outputs made non-negative with `abs`;
every path from $Q_i$ to $Q_{tot}$ is a product of non-negative weights and
ReLU gates, which is exactly (5). The backward pass routes
$\partial Q_{tot}/\partial Q_i$ back into each agent network.

## Complexity

Let $B$ be batch size, $h$ hidden width, $m$ QMIX mixing width
($\max(4,h/4)=8$ here), $T$ steps or rounds.

| Operation | Time | Memory |
|:--|:--|:--|
| Self-play round | $O(1)$ | $O(1)$ tables (24 entries) |
| MADDPG step | $O(Bh)$ x 4 networks | $O(\mathrm{buffer})$ |
| VDN step | $O(Bh)$ x 2 agents | $O(\mathrm{buffer}\cdot|S|)$ |
| QMIX step | $O(Bh)+O(Bm)$ mixing | $O(\mathrm{buffer}\cdot|S|)$ |

The full demo takes about 13 seconds, dominated by the two 1,200-episode
factorised fits. MADDPG's centralised critics scale linearly in agent count
for input size (joint obs plus joint action), which is the usual argument
against the approach beyond handfuls of agents.

## Failure modes

1. **Self-play converges in average, cycles in last iterate.** The greedy
   Q policies (`predict_action`) chase each other and are individually
   exploitable; only the time averages approach uniform (NashConv 0.035).
   Any deployment of the last iterate — rather than the average, or a
   policy distilled from it — inherits the cycling.

2. **The Markov-opponent fiction.** State = opponent's last action assumes
   the opponent is a Markovian part of the environment. A learning opponent
   violates stationarity, and the discounted bootstrap in (2) invents a
   continuing-task semantics for a repeated game whose real solution
   concept is the stage-game equilibrium. It works here because RPS's
   equilibrium is uniform and the average washes the fiction out.

3. **MADDPG undershoots the heuristic, and the task barely tests it.** The
   learned return $-1.862$ trails the hand-coded $-1.083$: 3,000 steps
   (2,001 updates) with single (non-twin) critics and no entropy is a short
   budget. Worse for the lesson, the duo reward is a *sum* of independent
   per-mass terms, so coordination is not actually required — each agent's
   problem is separable and centralisation buys little. A coupled reward
   (e.g. a penalty on relative position) would test the mechanism; this
   task tests the plumbing.

4. **Shared-reward credit assignment (VDN).** Both agents receive the same
   TD error from $Q_1+Q_2-y$. VDN solves the corridor because the sum can
   represent this team's value and $\varepsilon$-greedy exploration
   stumbles onto solutions; in tasks where one agent's good action must
   compensate another's bad one, the additive form has no way to say so,
   and the identical gradient signal can reinforce the wrong agent.

5. **Monotonicity is a restriction, not a free theorem (QMIX).** Equation
   (5) excludes team values where improving one agent's local Q should
   *lower* the team value in some states (non-monotonic coordination, e.g.
   exactly-one-agent-must-act tasks). QMIX gains representational freedom
   over VDN only within the monotone class; later factorisations (Qatten,
   weighted QMIX) exist precisely to relax it.

6. **The corridor is kind.** Agents may share and cross cells freely, the
   goals are static and known by construction, and each agent's observation
   (its own cell) suffices because the task needs no communication. With
   collisions, hidden goals, or aliasing observations, both factorisations
   face partial observability that the one-hot state here hides.

7. **Timeouts are terminal.** Episodes cut at 25/30 steps bootstrap nothing
   past the cap, in both the duo and the corridor. As in other atoms, that
   convention biases values near the horizon; here it also rewards
   arriving *simultaneously* before the cap in a way a continuing-task
   formulation would not.

8. **Scaling.** MADDPG's critic input grows with joint observation plus
   joint action dimension; QMIX's hypernetwork must emit weights for every
   agent and mixing unit. Both are comfortable at two agents and awkward at
   fifty, which is where parameter sharing and mean-field critics take over
   (neither implemented here).

## Applications

Self-play remains the template for zero-sum domains — board and video games
(the AlphaZero chapter's training loop is its search-based descendant) and
adversarial robustness (attacker/defender co-training). MADDPG-style
centralised training fits simulator-trained robot teams and traffic control,
where a centralised critic can be afforded offline but execution must be
local. VDN/QMIX are the standard baselines for cooperative discrete control
under partial observability, notably micromanagement benchmarks, and the
factorisation idea — decentralised argmax from a structured team value —
recurs wherever a team objective must be acted on by independent agents.

## References

- von Neumann (1928), *Zur Theorie der Gesellschaftsspiele*. Minimax and
  the equilibrium self-play chases.
- Littman (1994), *Markov Games as a Framework for Multi-Agent
  Reinforcement Learning*. The stochastic-game framing behind (2).
- Lowe, Wu, Tamar, Harb, Abbeel and Mordatch (2017), *Multi-Agent Actor-
  Critic for Mixed Cooperative-Competitive Environments*. MADDPG.
- Sunehag, Lever, Gruslys, Czarnecki, Zambaldi, Jaderberg, Lanctot, Sonnerat,
  Leibo, Tuyls and Graepel (2018), *Value-Decomposition Networks for
  Cooperative Multi-Agent Learning*. VDN and equation (4).
- Rashid, Samvelyan, Schroeder, Farquhar, Foerster and Whiteson (2018),
  *QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent
  Reinforcement Learning*. QMIX and equation (5).
- Hernandez-Leal, Kartal and Taylor (2019), *A Survey and Critique of
  Multiagent Deep Reinforcement Learning*. The survey framing.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Single-agent machinery each variant bends toward the multi-agent case.
