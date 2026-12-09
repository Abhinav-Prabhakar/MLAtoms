# Markov decision processes — value iteration, policy iteration, LP

A Markov decision process is the smallest object that captures sequential
choice under uncertainty: a set of states, a set of actions, a transition
kernel, a reward and a discount. Almost every reinforcement-learning algorithm
is an approximation to the Bellman equations of this object, so solving small
MDPs exactly is the way to see what the approximations are aiming at. This atom
implements four exact solvers on one interface: `value_iteration`,
`policy_iteration`, `modified_policy_iteration` and `linear_programming`.

The demo is a 3x3 grid with a goal that pays +1 on entry, a pit that pays -1,
a step cost of 0.01, and 10 per cent probability of slipping to either side of
the intended move. With a discount of 0.9 every variant finds the same value
function, with $v(0)=+0.442354$ from the start corner. Value iteration needs 37
sweeps; policy iteration 4; modified policy iteration 4 with five sweeps per
improvement (5 with a single sweep); the linear program solves the occupancy
formulation with a two-phase simplex run. A 2-state MDP is also checked
against brute-force enumeration of all four deterministic policies, and the LP
objective (the mean value, 0.590848) is checked against the mean of the value
function. Twelve malformed calls are refused.

## Intuition

Write $v(s)$ for the discounted reward obtained from state $s$ under the best
policy. The Bellman equation says that this number is the reward of the best
first action plus the discounted value of where that action lands:

$$
v(s)=\max_a\left\{r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)v(s')\right\}.
$$

The right-hand side is a one-step lookahead, or backup. It takes an estimate of
the future, substitutes it into every action, and keeps the best action. The
optimal value function is the unique fixed point of this operation, and the
optimal policy is the action that attains the maximum at each state.

Value iteration applies the backup to every state at once, starting from zero.
Each sweep is cheap and easy to vectorise, but the error shrinks only by a
factor of $\gamma$ per sweep, so a discount close to one means many sweeps.
Policy iteration takes the opposite trade. It commits to a policy, computes the
exact value of that policy by solving a linear system, and then acts greedily
with respect to those values. The evaluation is expensive but the policy
usually stabilises in a handful of rounds. Modified policy iteration sits
between the two: it evaluates the current policy for only $k$ sweeps before
improving, which is cheaper than a full solve and more informative than a
single backup. Large $k$ approaches policy iteration; $k=1$ is one
policy-evaluation sweep per improvement, which behaves like value iteration
with an explicit policy.

The linear program comes from a different question. Instead of asking how much
reward a state is worth, ask how often each state-action pair is visited. Those
visitation frequencies satisfy a flow conservation equation, and the total
reward is linear in them. Maximising that linear objective over the flow
polytope gives the optimal value, and the dual variables of the flow
constraints are exactly the value function. The primal solution is an
occupancy measure, not a policy, so a final greedy sweep recovers the actions.

## Variants

| Variant | Inner step | Work per step | Iterations |
|:--|:--|:--|--:|
| `value_iteration` | one Bellman backup | $O(n^2m)$ | 37 |
| `policy_iteration` | exact evaluation and greedy step | $O(n^3+n^2m)$ | 4 |
| `modified_policy_iteration` | $k$ backups and greedy step | $O(kn^2m+n^3)$ | 4 |
| `linear_programming` | two-phase simplex | simplex on $nm+n$ variables | 1 |

Here $n$ is the number of states and $m$ the number of actions. The iteration
counts are for the demo gridworld; they are not a fair benchmark, because the
cost of an iteration differs by orders of magnitude.

`value_iteration` and `policy_iteration` have no settings beyond `gamma`, `tol`
and `max_iter`. `modified_policy_iteration` adds `k`, the number of Bellman
sweeps used to evaluate a policy before improving it. `linear_programming`
ignores `tol`, `max_iter` and `k`; it runs the simplex to optimality, then
repairs the policy on states the occupancy measure does not visit. With
`gamma=0` every variant reduces to the best immediate reward, which the demo
checks as a boundary case.

All four store the same fields after `fit(P, R)`: `values_`, `policy_`, `q_`,
`n_iter_` and `residual_`. The transition array has shape
$(n,m,n)$, with `P[s, a]` a probability vector over next states, and the reward
matrix has shape $(n,m)$. The reward is the expected immediate reward of the
pair, which is why the gridworld folds the goal and pit payouts into `R` by
multiplying them by the corresponding transition probabilities.

## Derivation

### Bellman operators

For a deterministic policy $\pi$ and a value vector $v$, define

$$
(\mathcal{T}^\pi v)(s)=r(s,\pi(s))+\gamma\sum_{s'}p(s'\mid s,\pi(s))v(s')
\qquad (1)$$

and the optimality backup

$$
(\mathcal{T}v)(s)=\max_a\left\{r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)v(s')\right\}.
\qquad (2)$$

Both operators are contractions in the sup-norm. For any $u,v$ and any state,

$$
\left|\max_a f_a(u)-\max_a f_a(v)\right|
\le\max_a\left|f_a(u)-f_a(v)\right|
\le\gamma\|u-v\|_\infty,
\qquad (3)$$

because $f_a$ is affine with slope $\gamma$ and the transition probabilities sum
to one. Taking the maximum over states gives
$\|\mathcal{T}u-\mathcal{T}v\|_\infty\le\gamma\|u-v\|_\infty$. Banach's fixed
point theorem then gives a unique $v^*$ with $\mathcal{T}v^*=v^*$, and value
iteration converges to it from any starting point.

### Value iteration

Starting from $v_0=0$ and setting $v_{k+1}=\mathcal{T}v_k$ gives

$$
\|v_k-v^*\|_\infty\le\gamma^k\|v_0-v^*\|_\infty
\le\frac{\gamma^k}{1-\gamma}\max_{s,a}|r(s,a)|.
\qquad (4)$$

The implementation cannot see $v^*$, so it stops when the change between
sweeps is below `tol`:

$$
\|v_{k+1}-v^*\|_\infty
\le\frac{\gamma}{1-\gamma}\|v_{k+1}-v_k\|_\infty.
\qquad (5)$$

This is the standard a posteriori bound. It matters: stopping at a change of
$10^{-6}$ with $\gamma=0.99$ leaves an error bound of $10^{-4}$, not $10^{-6}$.
The demo uses `tol=1e-12`, so the bound is about $9\times10^{-12}$ and the
residuals printed by the variants are all below $10^{-12}$.

### Policy iteration

For a fixed policy, the value satisfies the linear Bellman equation

$$
v_\pi=r_\pi+\gamma P_\pi v_\pi,
\qquad
(I-\gamma P_\pi)v_\pi=r_\pi,
\qquad (6)$$

where $P_\pi$ has rows $p(\cdot\mid s,\pi(s))$ and $r_\pi$ has entries
$r(s,\pi(s))$. The matrix is invertible because $\gamma<1$ and the spectral
radius of a stochastic matrix is one. The implementation solves (6) directly,
which costs $O(n^3)$.

Policy improvement replaces $\pi$ with any policy $\pi'$ that is greedy with
respect to $v_\pi$. Since $\mathcal{T}^{\pi'}v_\pi=\mathcal{T}v_\pi\ge v_\pi$
and $\mathcal{T}^{\pi'}$ is monotone, $v_{\pi'}\ge v_\pi$. If the greedy policy
is $\pi$ itself, then $v_\pi$ satisfies the optimality equation and must equal
$v^*$. Each strict improvement raises at least one component of the value
vector, so no policy can repeat; with finitely many deterministic policies the
loop terminates. The worst-case bound is $m^n$ policies, but the demo needs
four iterations.

### Modified policy iteration

Modified policy iteration replaces the exact solve with $k$ applications of the
current policy's operator:

$$
v_{t+1}=(\mathcal{T}^{\pi_t})^k v_t,
\qquad
\pi_{t+1}\ \text{greedy with respect to}\ v_{t+1}.
\qquad (7)$$

With $k=1$ this is a single policy-evaluation sweep followed by a greedy
readout; with $k$ large enough it is policy iteration. A partial evaluation
means the greedy step is based on an approximation, so a stable policy is not
by itself a certificate of optimality. The implementation therefore evaluates
the stable policy exactly and checks the greedy condition once more before
returning. In the demo, $k=1$ needs 5 outer iterations and $k=100$ needs 4; the
difference is small because the gridworld is tiny.

### The occupancy linear program

Let $\mu$ be a start distribution over states, uniform in the implementation.
Define the discounted occupancy of a state-action pair as

$$
y(s,a)=\mathbb{E}_\mu\left[\sum_{t=0}^{\infty}\gamma^t
\mathbf{1}(s_t=s,a_t=a)\right].
\qquad (8)$$

Summing the one-step flow over actions gives, for every state,

$$
\sum_a y(s,a)-\gamma\sum_{s',a'}p(s\mid s',a')y(s',a')=\mu(s),
\qquad y\ge0.
\qquad (9)$$

The expected discounted reward is linear in $y$:

$$
\max_{y\ge0}\ \sum_{s,a}r(s,a)y(s,a)
\quad\text{subject to (9)}.
\qquad (10)$$

The dual assigns a multiplier $v(s)$ to each flow constraint:

$$
\min_v\ \sum_s\mu(s)v(s)
\quad\text{subject to}\quad
v(s)\ge r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)v(s').
\qquad (11)$$

The constraints say that $v$ dominates one Bellman backup of itself, so the
smallest feasible $v$ is $v^*$. Strong duality makes the two objectives equal,
which is why the demo can compare the LP objective with the mean of the value
function. The primal solution is a joint occupancy: at a state with positive
occupancy, every action with positive mass is optimal. Taking the argmax per
state therefore yields an optimal action wherever the measure visits, and the
repair sweep handles the rest.

## Code walkthrough

The file contains a small two-phase simplex, the `FiniteMDP` class with one
method per variant, and the demo. Everything is dense linear algebra on arrays
whose leading dimensions are the state and action counts.

### Value iteration

The sweep is a handful of array operations.

```python
        values = np.zeros(self.n_states_)
        for iteration in range(1, self.max_iter + 1):
            q = R + self.gamma * (P @ values)
            updated = q.max(axis=1)
            delta = float(np.max(np.abs(updated - values)))
            values = updated
            if delta < self.tol:
                q = R + self.gamma * (P @ values)
                return values, q.argmax(axis=1), iteration
```

`P @ values` contracts the last axis of the transition array with the value
vector, producing an $n\times m$ array of action values. Adding `R` and taking
the row maximum applies the Bellman backup to every state in one operation.
`delta` is the sup-norm change used by the stopping bound. The second `q` is
computed from the converged values so that the returned policy is greedy with
respect to the values that are actually returned, not the previous iterate.

### Policy evaluation

The exact solve is a single call to `np.linalg.solve`.

```python
    def _evaluate(self, P: np.ndarray, R: np.ndarray, policy: np.ndarray) -> np.ndarray:
        states = self.n_states_
        rows = np.arange(states)
        P_pi = P[rows, policy]
        R_pi = R[rows, policy]
        system = np.eye(states) - self.gamma * P_pi
        return np.linalg.solve(system, R_pi)
```

`P[rows, policy]` uses advanced indexing to pick one row per state, turning the
$(n,m,n)$ transition array into the $n\times n$ matrix $P_\pi$. The solve is
dense and costs $O(n^3)$; for large state spaces this is the step that hurts,
and iterative evaluation or a sparse solver replaces it.

### Policy improvement

Policy iteration alternates evaluation and improvement until the policy stops
changing.

```python
        policy = np.zeros(self.n_states_, dtype=int)
        for iteration in range(1, self.max_iter + 1):
            values = self._evaluate(P, R, policy)
            q = R + self.gamma * (P @ values)
            improved = q.argmax(axis=1)
            if np.array_equal(improved, policy):
                return values, policy, iteration
            policy = improved
```

The initial policy always takes action 0. `argmax` resolves ties by choosing the
lowest action index, which makes the whole procedure deterministic. The return
happens before the policy is updated, so the stored policy and values belong to
the same iterate, and the final values satisfy the Bellman equation for that
policy.

### Partial evaluation

Modified policy iteration keeps the same loop but replaces the solve with $k$
sweeps, starting from the current value estimate (zero on the first iteration).

```python
        policy = np.zeros(states, dtype=int)
        values = np.zeros(states)
        for iteration in range(1, self.max_iter + 1):
            P_pi = P[rows, policy]
            R_pi = R[rows, policy]
            for _ in range(self.k):
                values = R_pi + self.gamma * (P_pi @ values)
            q = R + self.gamma * (P @ values)
            improved = q.argmax(axis=1)
            if np.array_equal(improved, policy):
                exact = self._evaluate(P, R, policy)
                if np.array_equal(
                    (R + self.gamma * (P @ exact)).argmax(axis=1), policy
                ):
                    return exact, policy, iteration
                values = exact
            policy = improved
```

Starting from zero rather than from an exact evaluation is what makes the
sweeps do work. If the stable policy also survives an exact greedy check, it is
returned with exact values; otherwise the exact values become the new starting
point and the loop continues. The demo prints 5 iterations for $k=1$ and 4 for
$k=100$, so the interpolation is visible even on nine states.

### The occupancy LP

The constraint matrix has one column per state-action pair plus one artificial
column per state.

```python
        states, actions = P.shape[0], P.shape[1]
        n_orig = states * actions
        total = n_orig + states
        A_eq = np.zeros((states, total))
        for state in range(states):
            for action in range(actions):
                column = state * actions + action
                A_eq[state, column] += 1.0
                A_eq[:, column] -= self.gamma * P[state, action]
        A_eq[:, n_orig:] = np.eye(states)
```

Column $s\cdot m+a$ contributes $+1$ to row $s$ and
$-\gamma p(t\mid s,a)$ to every row $t$.
The artificial identity block makes the initial basis feasible: with all
original variables at zero, the artificials equal the positive right-hand side
$\mu$. Phase one maximises the negative sum of artificials, so it finds a
feasible point with no artificial mass if one exists. Phase two maximises the
reward and bars the artificial columns from entering the basis again.

The simplex itself is the textbook tableau-free version: solve the basis
system, form reduced costs from the dual, enter the most positive reduced cost,
ratio-test to find the leaving variable, repeat. It is not a production solver.
It has no anti-cycling rule, no sparse factorisation and no warm start, but it
is 30 lines and transparent.

After the solve, the occupancy is reshaped and converted to a policy.

```python
        y = x[:n_orig].reshape(states, actions)
        policy = y.argmax(axis=1)
        values = self._evaluate(P, R, policy)
        for _ in range(states):
            improved = (R + self.gamma * (P @ values)).argmax(axis=1)
            if np.array_equal(improved, policy):
                break
            policy = improved
            values = self._evaluate(P, R, policy)
```

The argmax recovers an optimal action wherever the occupancy has mass. The loop
is a policy-iteration repair for states with no mass. It stops when the policy
is greedy for its own values; the `range(states)` cap is a guard, and the
method raises if it is exhausted. The reported `n_iter_` for this variant is 1,
the number of linear programs solved, and does not count the repair sweeps.

### The demo gridworld

The gridworld's reward is assembled from the transition probabilities so that
the +1 and -1 are paid on entry, not on every step spent in a terminal state.

```python
            for probability, turn in (
                (1.0 - 2.0 * slip, 0),
                (slip, -1),
                (slip, 1),
            ):
                dr, dc = moves[(action + turn) % actions]
                nxt_row = min(max(row + dr, 0), size - 1)
                nxt_col = min(max(col + dc, 0), size - 1)
                P[state, action, nxt_row * size + nxt_col] += probability
            R[state, action] = (
                -0.01
                + P[state, action, goal]
                - P[state, action, pit]
            )
```

The three-way mixture puts $1-2\epsilon$ on the intended move and $\epsilon$ on
each perpendicular move. Moves off the grid are clamped, so walking into a wall
stays in place. Terminal states are absorbing with zero future reward; the
payout is already in the reward of the transition that enters them. Keeping
this convention straight is a common source of silent bugs: a value of 10 in a
discounted gridworld usually means the goal is paying on every step, not just
once.

The independent check is a 2-state MDP small enough to enumerate.

```python
def _enumerate_deterministic(
    P: np.ndarray, R: np.ndarray, gamma: float
) -> tuple[float, np.ndarray]:
    states, actions = R.shape
    best_value = -np.inf
    best_policy = np.zeros(states, dtype=int)
    for code in range(actions**states):
        policy = np.zeros(states, dtype=int)
        rest = code
        for state in range(states):
            policy[state] = rest % actions
            rest //= actions
        values = _policy_values(P, R, gamma, policy)
        start = float(values[0])
        if start > best_value:
            best_value = start
            best_policy = policy
    return best_value, best_policy
```

Every policy is encoded as a base-$m$ integer. The enumeration evaluates each
one exactly and keeps the best start-state value. All four solvers must match
this number and the same policy, which is a much stronger check than comparing
them only to each other.

## Complexity

Let $n$ be the number of states, $m$ the number of actions, $E$ the number of
outer iterations and $k$ the number of sweeps in modified policy iteration.

| Variant | Fit | Memory |
|:--|:--|:--|
| `value_iteration` | $O(En^2m)$ | $O(n^2m)$ |
| `policy_iteration` | $O(E(n^3+n^2m))$ | $O(n^2m+n^2)$ |
| `modified_policy_iteration` | $O(Ekn^2m+n^3)$ | $O(n^2m+n^2)$ |
| `linear_programming` | simplex on $nm+n$ variables, $n$ rows | $O(n^2m)$ |

The transition array dominates memory in every case. Value iteration has the
cheapest iteration and the largest $E$; policy iteration has the most expensive
iteration and the smallest $E$. Modified policy iteration multiplies those
extremes, with $k$ controlling the balance; its cubic solve runs only when a
policy stabilises, as an exact check. The LP has a polynomial-size constraint
matrix but simplex has exponential worst-case behaviour, and the
implementation's dense pivots make it practical only for small MDPs.

On the demo, value iteration performs 37 sweeps of $9^2\cdot4$ transition
evaluations, policy iteration performs 4 solves of a $9\times9$ system plus 4
greedy passes, and the LP has 45 columns and 9 rows.
Those counts, not the wall-clock time, are the useful measure: the array shapes
are so small that constant factors dominate any timing.

## Failure modes

1. **A discount too close to one.** The contraction factor is $\gamma$, so
   value iteration needs roughly $\log(\epsilon)/\log(\gamma)$ sweeps to reach
   error $\epsilon$. At $\gamma=0.999$ that is thousands of sweeps and the
   linear system in policy iteration becomes ill-conditioned. If the discount is
   only a device to make an infinite sum finite, consider an episodic or
   average-reward formulation instead.

2. **Reading `tol` as the error.** The stopping test bounds the change between
   sweeps, not the distance to $v^*$. Multiply by $\gamma/(1-\gamma)$ before
   claiming an accuracy. The default `tol=1e-12` is deliberately tighter than
   the demo needs.

3. **Comparing policies instead of values.** The optimal policy is not unique
   when actions tie; the optimal value function is. Two correct solvers can
   disagree on a tie-broken policy while agreeing on every value. Compare
   `values_` with a tolerance and treat policies as equal only after checking
   the greedy condition.

4. **Rewards counted at the wrong time.** An absorbing goal that pays +1 on
   every step has value $1/(1-\gamma)$, not 1. Decide whether $r(s,a)$ is paid
   on leaving $s$ or on entering $s'$, and keep the choice consistent between
   the model, the solver and the evaluation. The demo folds entry rewards into
   the preceding transition.

5. **A teaching simplex is not a solver.** The implementation has no
   anti-cycling rule, so a degenerate LP can pivot forever. It also forms dense
   basis matrices and refactorises on every iteration. For real LP work use a
   mature solver; the point here is to show that the MDP has a
   linear-programming formulation, not to compete with one.

6. **The occupancy LP returns a measure, not a policy.** States with zero
   occupancy have no information in the primal solution, and an arbitrary
   argmax there can be suboptimal. The repair loop fixes this, but any
   reimplementation that skips it will return the right objective and the wrong
   policy on some states.

7. **Exact solvers do not scale.** The transition array has $n^2m$ entries.
   A grid with a million states and four actions needs terabytes before any
   algorithm runs. Exact solvers are for small models, for testing approximate
   algorithms and for subproblems inside a larger planner.

8. **The model is an assumption.** $P$ and $R$ are treated as exact. In a real
   system they are estimated, and the optimal policy of the estimated MDP can be
   far from optimal for the real one. This is the model-error side of the
   exploration problem that the rest of the chapter attacks.

## Applications

Exact MDP solvers are the ground truth of reinforcement learning. When a new
algorithm fails on a gridworld, the first question is whether the implementation
is wrong or the algorithm is; an exact solve answers it. The same role appears
in debugging value-based agents, in checking a learned model before planning
with it, and in generating targets for supervised policy learning.

Outside RL, finite MDPs are the standard model for sequential decisions with a
small state space: inventory control, machine maintenance, queue admission,
clinical treatment regimes and option pricing with early exercise. Value
iteration is the default when the state space is small and the discount is
moderate; policy iteration is better when each evaluation is affordable and the
policy stabilises quickly; modified policy iteration is the practical middle
ground used in large-scale planning systems.

The occupancy formulation is more than a curiosity. It turns the MDP into a
linear program whose dual is the Bellman equation, which gives dual bounds on
the optimal value, a natural way to add constraints (constrained MDPs become
LPs with extra rows), and the language in which policy gradients are analysed:
the gradient of the objective with respect to policy parameters is an inner
product between the reward and the derivative of the occupancy measure. The
same flow polytope appears in inverse reinforcement learning, where the reward
is chosen to make observed behaviour near-optimal.

## References

- Bellman (1957), *Dynamic Programming*. The principle of optimality and the
  equation that carries his name.
- Howard (1960), *Dynamic Programming and Markov Processes*. Policy iteration
  and the improvement theorem.
- Manne (1960), *Linear Programming and Sequential Decisions*. The occupancy
  formulation of a discounted MDP.
- Dantzig (1963), *Linear Programming and Extensions*. The simplex method and
  its phase-one construction.
- Puterman and Shin (1978), *Modified Policy Iteration Algorithms for Discounted
  Markov Decision Problems*. The $k$-sweep interpolation and its convergence.
- Puterman (1994), *Markov Decision Processes*. The comprehensive reference for
  exact solvers, convergence bounds and the LP formulation.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*. The
  reinforcement-learning view of the same Bellman operators.
- Bertsekas (2012), *Dynamic Programming and Optimal Control, Vol. II*. Policy
  iteration, modified policy iteration and rollout methods at scale.
