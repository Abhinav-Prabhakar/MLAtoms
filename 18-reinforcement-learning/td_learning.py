"""Temporal-difference learning — TD(0), SARSA, Q-learning, traces.

Chapter:   18-reinforcement-learning
Companion: td_learning.md
Tier 1 · 7 variants: td0, sarsa, q_learning, expected_sarsa, n_step,
        sarsa_lambda, q_lambda
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "td0",
    "sarsa",
    "q_learning",
    "expected_sarsa",
    "n_step",
    "sarsa_lambda",
    "q_lambda",
)

OFF_POLICY = ("q_learning", "q_lambda")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _non_negative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _probability(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    lower = 0.0 if not positive else 1e-12
    if not np.isfinite(number) or number < lower or number > 1.0:
        message = (
            f"{name} must lie in (0, 1]"
            if positive
            else f"{name} must lie in [0, 1]"
        )
        raise ValueError(message)
    return number


def _discount(value) -> float:
    if isinstance(value, bool):
        raise ValueError("gamma must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("gamma must be a number") from error
    if not np.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError("gamma must lie in [0, 1)")
    return number


def _sample(probs: np.ndarray, rng: np.random.Generator) -> int:
    draw = float(rng.random())
    index = int(np.searchsorted(np.cumsum(probs), draw, side="right"))
    return min(index, len(probs) - 1)


class TabularEnv:
    """A finite episodic environment with expected rewards.

    `P[s, a]` is a probability vector over next states, `R[s, a]` the expected
    reward of the pair, `start` the initial state and `terminal` a boolean mask.
    An episode ends on entering a terminal state; transitions out of terminal
    states are never used, and the demo makes them absorbing.
    """

    def __init__(
        self,
        P: np.ndarray,
        R: np.ndarray,
        *,
        start: int = 0,
        terminal: np.ndarray | None = None,
    ):
        P = np.asarray(P, dtype=float)
        R = np.asarray(R, dtype=float)
        if P.ndim != 3:
            raise ValueError("P must have shape (n_states, n_actions, n_states)")
        n_states, n_actions, next_states = P.shape
        if n_states < 1 or n_actions < 1 or next_states != n_states:
            raise ValueError("P must be square in its state dimensions")
        if R.shape != (n_states, n_actions):
            raise ValueError("R must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(P)) or not np.all(np.isfinite(R)):
            raise ValueError("P and R must be finite")
        if np.any(P < 0.0):
            raise ValueError("P must be non-negative")
        if np.any(np.abs(P.sum(axis=2) - 1.0) > 1e-8):
            raise ValueError("every P[s, a] must sum to one")
        if terminal is None:
            terminal = np.zeros(n_states, dtype=bool)
        terminal = np.asarray(terminal, dtype=bool)
        if terminal.shape != (n_states,):
            raise ValueError("terminal must have one entry per state")
        if not np.any(terminal):
            raise ValueError("the environment needs at least one terminal state")
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise ValueError("start must be an integer")
        if not 0 <= int(start) < n_states:
            raise ValueError("start must be a valid state")
        if terminal[int(start)]:
            raise ValueError("start must not be terminal")
        self.P = P
        self.R = R
        self.start = int(start)
        self.terminal = terminal
        self.n_states = n_states
        self.n_actions = n_actions

    def step(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[int, float, bool]:
        nxt = _sample(self.P[state, action], rng)
        return nxt, float(self.R[state, action]), bool(self.terminal[nxt])


def _rollout(
    env: TabularEnv,
    policy: np.ndarray,
    rng: np.random.Generator,
    max_steps: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    state = env.start
    states = [state]
    actions: list[int] = []
    rewards: list[float] = []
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


class TemporalDifference:
    """Tabular TD learning with a fixed behaviour policy.

    Parameters
    ----------
    variant : one of VARIANTS
        `td0` learns state values; the others learn action values. `sarsa`,
        `expected_sarsa`, `n_step` and `sarsa_lambda` are on-policy and
        estimate the behaviour policy. `q_learning` and `q_lambda` are
        off-policy and estimate the optimal policy.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    alpha : float, default 0.1
        Constant step size in (0, 1].
    n_step : int, default 3
        Return length for `n_step`.
    lam : float, default 0.8
        Trace decay for `sarsa_lambda` and `q_lambda`.
    episodes : int, default 2000
        Number of rollouts.
    seed : int, default 0
        Seed for rollouts and tie-breaking.

    `fit(env, policy)` samples episodes from `policy` and updates the table.
    `values_` holds state values for `td0`; `q_` holds action values for the
    other variants.
    """

    def __init__(
        self,
        variant: str = "sarsa",
        *,
        gamma: float = 0.9,
        alpha: float = 0.1,
        n_step: int = 3,
        lam: float = 0.8,
        episodes: int = 2000,
        seed: int = 0,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.alpha = _probability(alpha, "alpha", positive=True)
        self.n_step = _positive_int(n_step, "n_step")
        self.lam = _probability(lam, "lam")
        self.episodes = _positive_int(episodes, "episodes")
        self.seed = _non_negative_int(seed, "seed")
        self.n_states_: int | None = None
        self.n_actions_: int | None = None
        self.values_: np.ndarray | None = None
        self.q_: np.ndarray | None = None
        self.terminal_: np.ndarray | None = None
        self.updates_: int = 0
        self.discarded_: int = 0

    def _validate_policy(
        self, env: TabularEnv, policy: np.ndarray
    ) -> np.ndarray:
        policy = np.asarray(policy, dtype=float)
        if policy.shape != (env.n_states, env.n_actions):
            raise ValueError("policy must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(policy)):
            raise ValueError("policy must be finite")
        if np.any(policy < 0.0):
            raise ValueError("policy must be non-negative")
        if np.any(np.abs(policy.sum(axis=1) - 1.0) > 1e-8):
            raise ValueError("every policy row must sum to one")
        return policy

    def fit(self, env: TabularEnv, policy: np.ndarray) -> TemporalDifference:
        if not isinstance(env, TabularEnv):
            raise ValueError("env must be a TabularEnv")
        policy = self._validate_policy(env, policy)
        self.n_states_ = env.n_states
        self.n_actions_ = env.n_actions
        self.terminal_ = env.terminal
        self.updates_ = 0
        self.discarded_ = 0
        if self.variant == "td0":
            self.values_ = np.zeros(env.n_states)
            self.q_ = None
        else:
            self.q_ = np.zeros((env.n_states, env.n_actions))
            self.values_ = None
        rng = np.random.default_rng(self.seed)
        for _ in range(self.episodes):
            rollout = _rollout(env, policy, rng)
            if rollout is None:
                self.discarded_ += 1
                continue
            if self.variant == "td0":
                self._learn_values(rollout)
            else:
                self._learn_actions(rollout, policy)
        return self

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

    def _target(
        self,
        nxt: int,
        reward: float,
        next_action: int,
        policy: np.ndarray,
    ) -> float:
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

    def _learn_actions(
        self,
        rollout: tuple[np.ndarray, np.ndarray, np.ndarray],
        policy: np.ndarray,
    ) -> None:
        states, actions, rewards = rollout
        n = len(actions)
        if self.variant in ("sarsa", "q_learning", "expected_sarsa"):
            for t in range(n):
                state, action = states[t], actions[t]
                next_action = actions[t + 1] if t + 1 < n else 0
                target = self._target(
                    states[t + 1], rewards[t], next_action, policy
                )
                self.q_[state, action] += self.alpha * (
                    target - self.q_[state, action]
                )
                self.updates_ += 1
        elif self.variant == "n_step":
            self._learn_n_step(states, actions, rewards)
        else:
            self._learn_traces(states, actions, rewards)

    def _learn_n_step(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        q = self.q_
        n = len(actions)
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
            state, action = states[t], actions[t]
            q[state, action] += self.alpha * (total - q[state, action])
            self.updates_ += 1

    def _learn_traces(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        q = self.q_
        traces = np.zeros_like(q)
        n = len(actions)
        for t in range(n):
            state, action = states[t], actions[t]
            nxt = states[t + 1]
            done = self.terminal_[nxt]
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
            self.updates_ += 1

    def _require_fitted(self) -> None:
        if self.n_states_ is None:
            raise RuntimeError("call fit before reading values")

    def state_values(self) -> np.ndarray:
        """Return the greedy state values implied by the learned table."""
        self._require_fitted()
        if self.variant == "td0":
            return self.values_.copy()
        return self.q_.max(axis=1)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _chain() -> TabularEnv:
    """Two non-terminal states and a goal: action 0 detours, action 1 scores."""
    states, actions = 3, 2
    P = np.zeros((states, actions, states))
    R = np.zeros((states, actions))
    terminal = np.zeros(states, dtype=bool)
    terminal[2] = True
    P[0, 0, 1] = 1.0
    R[0, 0] = -0.01
    P[0, 1, 2] = 1.0
    R[0, 1] = 0.99
    P[1, 0, 2] = 1.0
    R[1, 0] = 0.99
    P[1, 1, 0] = 1.0
    R[1, 1] = -0.01
    P[2, :, 2] = 1.0
    return TabularEnv(P, R, start=0, terminal=terminal)


def _behaviour(env: TabularEnv, epsilon: float = 0.7) -> np.ndarray:
    n, m = env.R.shape
    base = np.zeros(n, dtype=int)
    base[0] = 1
    policy = np.full((n, m), epsilon / m)
    policy[np.arange(n), base] += 1.0 - epsilon
    return policy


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


def _optimal_values(env: TabularEnv, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    n, m = env.R.shape
    values = np.zeros(n)
    for _ in range(10_000):
        q = env.R + gamma * (env.P @ values)
        updated = q.max(axis=1)
        if float(np.max(np.abs(updated - values))) < 1e-12:
            return env.R + gamma * (env.P @ updated), updated
        values = updated
    raise RuntimeError("value iteration did not converge")


def main() -> None:
    env = _chain()
    policy = _behaviour(env)
    gamma = 0.9
    common = {"gamma": gamma, "alpha": 0.05, "episodes": 10_000}
    q_policy = _policy_values(env, policy, gamma)
    q_optimal, values_optimal = _optimal_values(env, gamma)
    v_policy = (policy * q_policy).sum(axis=1)

    print("== chain ==")
    print(f"  {env.n_states} states, {env.n_actions} actions, gamma {gamma}")
    print("  state 2 is the goal; action 1 at 0 and action 0 at 1 pay +0.99")
    print("  behaviour is epsilon-soft with epsilon 0.7")

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = TemporalDifference(variant=variant, **common).fit(env, policy)
        models[variant] = model
        if variant == "td0":
            error = float(np.max(np.abs(model.values_ - v_policy)))
            reference = "V_pi"
        elif variant in OFF_POLICY:
            error = float(np.max(np.abs(model.q_ - q_optimal)))
            reference = "Q*"
        else:
            error = float(np.max(np.abs(model.q_ - q_policy)))
            reference = "Q_pi"
        print(
            f"  {variant:15s} {reference:5s} max error {error:.5f}"
            f"  updates {model.updates_}"
        )
        assert error < 0.02, (variant, error)
        assert model.discarded_ == 0, variant

    sarsa = models["sarsa"]
    q_learning = models["q_learning"]
    assert np.max(np.abs(models["n_step"].q_ - sarsa.q_)) > 0.0
    one_step = TemporalDifference(variant="n_step", n_step=1, **common)
    one_step.fit(env, policy)
    assert np.allclose(one_step.q_, sarsa.q_, atol=1e-12)
    no_trace = TemporalDifference(variant="sarsa_lambda", lam=0.0, **common)
    no_trace.fit(env, policy)
    assert np.allclose(no_trace.q_, sarsa.q_, atol=1e-12)
    watkins_zero = TemporalDifference(variant="q_lambda", lam=0.0, **common)
    watkins_zero.fit(env, policy)
    assert np.allclose(watkins_zero.q_, q_learning.q_, atol=1e-12)

    assert q_optimal.argmax(axis=1)[0] == 1
    assert q_optimal.argmax(axis=1)[1] == 0
    assert np.all(q_optimal + 1e-9 >= q_policy)
    assert values_optimal[0] > v_policy[0] + 0.02
    assert q_learning.q_[0, 0] > sarsa.q_[0, 0] + 0.03
    assert np.all(q_learning.state_values() >= sarsa.state_values() - 1e-9)

    again = TemporalDifference(variant="expected_sarsa", seed=0, **common)
    again.fit(env, policy)
    assert np.array_equal(again.q_, models["expected_sarsa"].q_)
    other = TemporalDifference(variant="sarsa", seed=1, **common)
    other.fit(env, policy)
    assert not np.array_equal(other.q_, sarsa.q_)

    bad_policy = policy.copy()
    bad_policy[0] *= 2.0
    bad_P = env.P.copy()
    bad_P[0, 0, 0] = 2.0
    bad_R = env.R.copy()
    bad_R[0, 0] = np.nan
    refused = 0
    bad_calls = [
        lambda: TemporalDifference(variant="monte_carlo"),
        lambda: TemporalDifference(gamma=1.0),
        lambda: TemporalDifference(alpha=0.0),
        lambda: TemporalDifference(alpha=1.5),
        lambda: TemporalDifference(n_step=0),
        lambda: TemporalDifference(lam=-0.1),
        lambda: TemporalDifference(episodes=0),
        lambda: TemporalDifference(seed=-1),
        lambda: TemporalDifference().fit(env, bad_policy),
        lambda: TemporalDifference().fit(
            TabularEnv(bad_P, env.R, terminal=env.terminal), policy
        ),
        lambda: TemporalDifference().fit(
            TabularEnv(env.P, bad_R, terminal=env.terminal), policy
        ),
        lambda: TabularEnv(env.P, env.R, start=0, terminal=None),
        lambda: TabularEnv(env.P, env.R, start=2, terminal=env.terminal),
        lambda: models["sarsa"].fit(env, policy[:-1]),
        lambda: TemporalDifference().state_values(),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print(f"  optimal start value {values_optimal[0]:+.4f}")
    print(f"  behaviour start value {v_policy[0]:+.4f}")
    print(f"  q_learning detour {q_learning.q_[0, 0]:+.4f}"
          f"  sarsa detour {sarsa.q_[0, 0]:+.4f}")
    print("  one-step n_step equals sarsa: True")
    print("  zero-lambda traces equal their base methods: True")
    print("  deterministic fit, seed changes rollouts: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("td_learning demo passed")


if __name__ == "__main__":
    main()
