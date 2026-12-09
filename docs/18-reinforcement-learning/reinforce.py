"""REINFORCE — Monte Carlo policy gradients with variance reduction.

Chapter:   18-reinforcement-learning
Companion: reinforce.md
Tier 1 · 4 variants: vanilla, baseline, returns_normalized, entropy_bonus
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("vanilla", "baseline", "returns_normalized", "entropy_bonus")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _non_negative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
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


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=-1, keepdims=True)


class Fork:
    """A two-room fork with a goal on one side and a pit on the other.

    State 0 is the start. Action 0 moves left and action 1 moves right. From
    state 0, left enters the pit (reward -1, terminal) and right enters state 1
    (reward -0.02). From state 1, left enters the goal (reward +1, terminal)
    and right returns to state 0 (reward -0.02). The optimal policy is
    therefore right in state 0 and left in state 1.
    """

    def __init__(self) -> None:
        self.n_states = 4
        self.n_actions = 2
        self.start = 0
        self.terminals = (2, 3)
        self.state = self.start

    def reset(self) -> int:
        self.state = self.start
        return self.state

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

    def step(self, action: int) -> tuple[int, float, bool]:
        next_state, reward, done = self.transition(self.state, action)
        self.state = next_state
        return next_state, reward, done


def _rollout(
    env: Fork,
    theta: np.ndarray,
    gamma: float,
    max_steps: int,
    episodes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample episodes and return every visited state, action and return."""
    states: list[int] = []
    actions: list[int] = []
    returns: list[float] = []
    for _ in range(episodes):
        state = env.reset()
        trajectory: list[tuple[int, int, float]] = []
        for _ in range(max_steps):
            probs = _softmax(theta[state])
            action = int(rng.choice(env.n_actions, p=probs))
            next_state, reward, done = env.step(action)
            trajectory.append((state, action, reward))
            state = next_state
            if done:
                break
        total = 0.0
        for state, action, reward in reversed(trajectory):
            total = reward + gamma * total
            states.append(state)
            actions.append(action)
            returns.append(total)
    return (
        np.asarray(states, dtype=int),
        np.asarray(actions, dtype=int),
        np.asarray(returns),
    )


class REINFORCE:
    """A tabular softmax policy trained by Monte Carlo policy gradients.

    Parameters
    ----------
    variant : one of VARIANTS
        `vanilla` uses the raw return. `baseline` subtracts a running mean
        return for the state. `returns_normalized` standardises the returns of
        a batch. `entropy_bonus` adds an entropy term to the objective.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    lr : float, default 0.2
        Gradient-ascent step size.
    batch_episodes : int, default 16
        Episodes collected before one update.
    iterations : int, default 400
        Number of gradient updates.
    max_steps : int, default 20
        Episode cap when no terminal state is reached.
    entropy_beta : float, default 0.2
        Weight of the entropy bonus for `entropy_bonus`; ignored otherwise.
    seed : int, default 0
        Seed for the behaviour policy.
    """

    def __init__(
        self,
        variant: str = "vanilla",
        *,
        gamma: float = 0.9,
        lr: float = 0.2,
        batch_episodes: int = 16,
        iterations: int = 400,
        max_steps: int = 20,
        entropy_beta: float = 0.2,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.lr = _positive_float(lr, "lr")
        self.batch_episodes = _positive_int(batch_episodes, "batch_episodes")
        self.iterations = _positive_int(iterations, "iterations")
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.entropy_beta = _non_negative_float(entropy_beta, "entropy_beta")
        self.seed = _seed(seed)
        self.theta_: np.ndarray | None = None
        self.baseline_: np.ndarray | None = None
        self.episodes_: int = 0
        self.updates_: int = 0
        self.transitions_: int = 0

    def fit(self, env: Fork) -> REINFORCE:
        for name in ("n_states", "n_actions", "start", "reset", "step"):
            if not hasattr(env, name):
                raise ValueError("env must provide n_states, n_actions, start, reset, step")
        n_states = _positive_int(env.n_states, "env.n_states")
        n_actions = _positive_int(env.n_actions, "env.n_actions")
        if n_states < 2 or n_actions < 2:
            raise ValueError("the environment needs at least two states and actions")
        start = env.start
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise ValueError("env.start must be an integer")
        if not 0 <= int(start) < n_states:
            raise ValueError("env.start must be a valid state")
        rng = np.random.default_rng(self.seed)
        theta = np.zeros((n_states, n_actions))
        baseline = np.zeros(n_states)
        baseline_sum = np.zeros(n_states)
        baseline_count = np.zeros(n_states)
        self.episodes_ = 0
        self.updates_ = 0
        self.transitions_ = 0
        for _ in range(self.iterations):
            states, actions, returns = _rollout(
                env, theta, self.gamma, self.max_steps, self.batch_episodes, rng
            )
            self._update(theta, baseline, states, actions, returns)
            if self.variant == "baseline":
                np.add.at(baseline_sum, states, returns)
                np.add.at(baseline_count, states, 1.0)
                seen = baseline_count > 0
                baseline[seen] = baseline_sum[seen] / baseline_count[seen]
            self.episodes_ += self.batch_episodes
            self.transitions_ += len(states)
            self.updates_ += 1
        self.theta_ = theta
        self.baseline_ = baseline
        return self

    def _update(
        self,
        theta: np.ndarray,
        baseline: np.ndarray,
        states: np.ndarray,
        actions: np.ndarray,
        returns: np.ndarray,
    ) -> None:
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

    def _check_states(self, states) -> np.ndarray:
        if self.theta_ is None:
            raise RuntimeError("call fit before reading the policy")
        array = np.asarray(states)
        if array.ndim == 0:
            array = array.reshape(1)
        if array.ndim != 1:
            raise ValueError("states must be a scalar or a one-dimensional array")
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError("states must be integers")
        if np.any(array < 0) or np.any(array >= self.theta_.shape[0]):
            raise ValueError("a state is outside the fitted range")
        return array.astype(int)

    def policy(self, states) -> np.ndarray:
        """Return the action probabilities for the given states."""
        states = self._check_states(states)
        return _softmax(self.theta_[states])

    def entropy(self, states) -> np.ndarray:
        """Return the policy entropy for the given states, in nats."""
        probs = self.policy(states)
        return -np.sum(probs * np.log(probs + 1e-12), axis=1)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _optimal_values(env: Fork, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros(env.n_states)
    q = np.zeros((env.n_states, env.n_actions))
    for _ in range(10_000):
        for state in range(env.n_states):
            if state in env.terminals:
                continue
            for action in range(env.n_actions):
                next_state, reward, done = env.transition(state, action)
                q[state, action] = reward + gamma * values[next_state] * (not done)
        updated = q.max(axis=1)
        if float(np.max(np.abs(updated - values))) < 1e-14:
            return q, updated
        values = updated
    raise RuntimeError("value iteration did not converge")


def _evaluate(theta: np.ndarray, env: Fork, gamma: float) -> np.ndarray:
    """Compute the exact value of the policy induced by softmax(theta)."""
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


def _gradient_samples(
    theta: np.ndarray,
    env: Fork,
    gamma: float,
    baseline: np.ndarray | None,
    *,
    trials: int,
    episodes: int,
    max_steps: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grads = np.zeros((trials, env.n_states, env.n_actions))
    for trial in range(trials):
        states, actions, returns = _rollout(
            env, theta, gamma, max_steps, episodes, rng
        )
        advantages = returns if baseline is None else returns - baseline[states]
        probs = _softmax(theta[states])
        target = np.zeros_like(probs)
        target[np.arange(len(states)), actions] = 1.0
        np.add.at(
            grads[trial],
            states,
            advantages[:, None] * (target - probs) / len(states),
        )
    return grads


def main() -> None:
    env = Fork()
    gamma = 0.9
    exact_q, exact_v = _optimal_values(env, gamma)
    optimal_actions = exact_q.argmax(axis=1)
    common = {
        "gamma": gamma,
        "lr": 0.2,
        "batch_episodes": 16,
        "iterations": 400,
        "max_steps": 20,
        "entropy_beta": 0.2,
        "seed": 0,
    }
    print("== fork ==")
    print(f"  {env.n_states} states, {env.n_actions} actions, gamma {gamma}")
    print("  start 0; left is a pit, right leads to state 1")
    print("  state 1; left is the goal, right returns to state 0")
    print(f"  optimal actions {optimal_actions[:2].tolist()}")
    print(f"  optimal values 0..1: {np.array2string(exact_v[:2], precision=4)}")

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = REINFORCE(variant=variant, **common).fit(env)
        models[variant] = model
        probs = model.policy([0, 1])
        values = _evaluate(model.theta_, env, gamma)
        error = float(np.max(np.abs(values - exact_v[:2])))
        entropy = float(model.entropy([0, 1]).sum())
        print(
            f"  {variant:17s} pi(right|0) {probs[0, 1]:.3f}"
            f"  pi(left|1) {probs[1, 0]:.3f}"
            f"  entropy {entropy:.3f}"
            f"  V error {error:.4f}"
        )
        assert error < 0.1, (variant, error)
        assert np.all(np.isfinite(probs))
        assert model.updates_ == common["iterations"]

    vanilla = models["vanilla"]
    normalized = models["returns_normalized"]
    entropy_model = models["entropy_bonus"]

    for model in models.values():
        probs = model.policy([0, 1])
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(probs >= 0.0)
        assert int(probs[0].argmax()) == 1
        assert int(probs[1].argmax()) == 0

    assert entropy_model.entropy([0, 1]).sum() > vanilla.entropy([0, 1]).sum() * 1.2

    theta0 = np.zeros((env.n_states, env.n_actions))
    uniform_values = _evaluate(theta0, env, gamma)
    plain = _gradient_samples(
        theta0, env, gamma, None, trials=300, episodes=16, max_steps=20, seed=1
    )
    with_baseline = _gradient_samples(
        theta0, env, gamma, uniform_values,
        trials=300, episodes=16, max_steps=20, seed=1,
    )
    plain_var = float(plain.reshape(len(plain), -1).var(axis=0).sum())
    base_var = float(with_baseline.reshape(len(plain), -1).var(axis=0).sum())
    assert base_var < plain_var
    ratio = base_var / plain_var

    again = REINFORCE(variant="vanilla", **common).fit(env)
    assert np.array_equal(again.theta_, vanilla.theta_)
    different = REINFORCE(variant="vanilla", **{**common, "seed": 1}).fit(env)
    assert not np.array_equal(different.theta_, vanilla.theta_)

    refused = 0
    bad_calls = [
        lambda: REINFORCE(variant="pg"),
        lambda: REINFORCE(gamma=1.0),
        lambda: REINFORCE(lr=0.0),
        lambda: REINFORCE(batch_episodes=0),
        lambda: REINFORCE(iterations=0),
        lambda: REINFORCE(max_steps=0),
        lambda: REINFORCE(entropy_beta=-0.1),
        lambda: REINFORCE(seed=-1),
        lambda: REINFORCE().fit(object()),
        lambda: REINFORCE().policy([0]),
        lambda: vanilla.policy([4]),
        lambda: vanilla.policy([-1]),
        lambda: vanilla.policy([0.5]),
        lambda: vanilla.entropy([4]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    vanilla_error = float(
        np.max(np.abs(_evaluate(vanilla.theta_, env, gamma) - exact_v[:2]))
    )
    normalized_error = float(
        np.max(np.abs(_evaluate(normalized.theta_, env, gamma) - exact_v[:2]))
    )
    assert normalized_error < vanilla_error

    print("== checks ==")
    print("  all four variants choose the optimal action in both states: True")
    print("  exact policy values within 0.1 of the optimum: True")
    print(
        f"  returns_normalized V error {normalized_error:.4f}"
        f" < vanilla {vanilla_error:.4f}"
    )
    print(
        "  entropy_bonus entropy"
        f" {entropy_model.entropy([0, 1]).sum():.3f}"
        f" > vanilla {vanilla.entropy([0, 1]).sum():.3f}"
    )
    print(f"  baseline cuts gradient variance to {ratio:.3f} of plain")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("reinforce demo passed")


if __name__ == "__main__":
    main()
