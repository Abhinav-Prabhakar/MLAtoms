"""Actor-critic — one-step, n-step, GAE, A2C and A3C.

Chapter:   18-reinforcement-learning
Companion: actor_critic.md
Tier 1 · 5 variants: a2c, a3c, gae, td_ac, n_step_ac
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("a2c", "a3c", "gae", "td_ac", "n_step_ac")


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


def _probability(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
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


def _advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    *,
    kind: str,
    n_step: int,
    lam: float,
) -> np.ndarray:
    """Return the advantage of every step of one episode.

    `kind` is `td` for one-step TD errors, `n_step` for truncated n-step
    returns, or `gae` for generalised advantage estimation. `next_values[t]`
    is the value of the state after transition `t`, already zeroed for terminal
    transitions.
    """
    if len(rewards) == 0:
        return np.zeros(0)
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


def _gradients(
    theta: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    n_states: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the actor and critic gradients, averaged over the batch."""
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


class ActorCritic:
    """A tabular softmax actor and a tabular state-value critic.

    Parameters
    ----------
    variant : one of VARIANTS
        `td_ac` uses one-step TD errors. `n_step_ac` uses n-step returns.
        `gae` uses generalised advantage estimation. `a2c` averages the
        gradients of several workers. `a3c` applies each worker's gradient in
        turn, simulating asynchronous updates.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    actor_lr, critic_lr : float, default 0.2
        Step sizes for the policy and the value function.
    n_step : int, default 5
        Return length for `n_step_ac`, `a2c` and `a3c`; ignored elsewhere.
    lam : float, default 0.95
        GAE trace parameter in [0, 1]; ignored outside `gae`.
    workers : int, default 4
        Worker count for `a2c` and `a3c`.
    worker_episodes : int, default 2
        Episodes collected by each worker per iteration.
    batch_episodes : int, default 8
        Episodes collected per iteration by the single-worker variants.
    iterations : int, default 300
        Number of parameter updates.
    max_steps : int, default 20
        Episode cap when no terminal state is reached.
    seed : int, default 0
        Seed for the behaviour policy.
    """

    def __init__(
        self,
        variant: str = "a2c",
        *,
        gamma: float = 0.9,
        actor_lr: float = 0.2,
        critic_lr: float = 0.2,
        n_step: int = 5,
        lam: float = 0.95,
        workers: int = 4,
        worker_episodes: int = 2,
        batch_episodes: int = 8,
        iterations: int = 300,
        max_steps: int = 20,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.actor_lr = _positive_float(actor_lr, "actor_lr")
        self.critic_lr = _positive_float(critic_lr, "critic_lr")
        self.n_step = _positive_int(n_step, "n_step")
        self.lam = _probability(lam, "lam")
        self.workers = _positive_int(workers, "workers")
        self.worker_episodes = _positive_int(worker_episodes, "worker_episodes")
        self.batch_episodes = _positive_int(batch_episodes, "batch_episodes")
        self.iterations = _positive_int(iterations, "iterations")
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.seed = _seed(seed)
        if variant in ("a2c", "a3c") and self.workers < 2:
            raise ValueError(f"{variant} needs at least two workers")
        if variant == "td_ac":
            self.kind = "td"
            self.n_step = 1
        elif variant == "gae":
            self.kind = "gae"
        else:
            self.kind = "n_step"
        self.theta_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.episodes_: int = 0
        self.updates_: int = 0
        self.transitions_: int = 0

    def fit(self, env: Fork) -> ActorCritic:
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
        w = np.zeros(n_states)
        self.episodes_ = 0
        self.updates_ = 0
        self.transitions_ = 0
        for _ in range(self.iterations):
            if self.variant in ("a2c", "a3c"):
                snapshots = [(theta.copy(), w.copy()) for _ in range(self.workers)]
                gradients = []
                for local_theta, local_w in snapshots:
                    states, actions, advantages = self._rollout(
                        env, local_theta, local_w, rng, self.worker_episodes
                    )
                    gradients.append(
                        _gradients(
                            local_theta, states, actions, advantages, n_states
                        )
                    )
                    self.episodes_ += self.worker_episodes
                    self.transitions_ += len(states)
                if self.variant == "a2c":
                    actor = sum(item[0] for item in gradients) / len(gradients)
                    critic = sum(item[1] for item in gradients) / len(gradients)
                    self._apply(theta, w, actor, critic)
                else:
                    for actor, critic in gradients:
                        self._apply(theta, w, actor, critic)
            else:
                states, actions, advantages = self._rollout(
                    env, theta, w, rng, self.batch_episodes
                )
                actor, critic = _gradients(
                    theta, states, actions, advantages, n_states
                )
                self._apply(theta, w, actor, critic)
                self.episodes_ += self.batch_episodes
                self.transitions_ += len(states)
        self.theta_ = theta
        self.w_ = w
        return self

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

    def _rollout(
        self,
        env: Fork,
        theta: np.ndarray,
        w: np.ndarray,
        rng: np.random.Generator,
        episodes: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        all_states: list[int] = []
        all_actions: list[int] = []
        all_advantages: list[float] = []
        for _ in range(episodes):
            state = env.reset()
            states: list[int] = []
            actions: list[int] = []
            rewards: list[float] = []
            next_states: list[int] = []
            dones: list[bool] = []
            for _ in range(self.max_steps):
                probs = _softmax(theta[state])
                action = int(rng.choice(env.n_actions, p=probs))
                next_state, reward, done = env.step(action)
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                next_states.append(next_state)
                dones.append(done)
                state = next_state
                if done:
                    break
            state_array = np.asarray(states, dtype=int)
            next_array = np.asarray(next_states, dtype=int)
            done_array = np.asarray(dones, dtype=bool)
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
            all_states.extend(states)
            all_actions.extend(actions)
            all_advantages.extend(advantages)
        return (
            np.asarray(all_states, dtype=int),
            np.asarray(all_actions, dtype=int),
            np.asarray(all_advantages),
        )

    def _check_states(self, states) -> np.ndarray:
        if self.theta_ is None:
            raise RuntimeError("call fit before reading the model")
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

    def values(self, states) -> np.ndarray:
        """Return the critic's value estimates for the given states."""
        states = self._check_states(states)
        return self.w_[states]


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


def main() -> None:
    env = Fork()
    gamma = 0.9
    exact_q, exact_v = _optimal_values(env, gamma)
    optimal_actions = exact_q.argmax(axis=1)
    common = {
        "gamma": gamma,
        "actor_lr": 0.2,
        "critic_lr": 0.2,
        "n_step": 5,
        "lam": 0.95,
        "workers": 4,
        "worker_episodes": 2,
        "batch_episodes": 8,
        "iterations": 300,
        "max_steps": 20,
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
        model = ActorCritic(variant=variant, **common).fit(env)
        models[variant] = model
        probs = model.policy([0, 1])
        policy_values = _evaluate(model.theta_, env, gamma)
        critic_error = float(np.max(np.abs(model.w_[:2] - policy_values)))
        policy_error = float(np.max(np.abs(policy_values - exact_v[:2])))
        print(
            f"  {variant:10s} pi(right|0) {probs[0, 1]:.3f}"
            f"  pi(left|1) {probs[1, 0]:.3f}"
            f"  critic error {critic_error:.4f}"
            f"  policy error {policy_error:.4f}"
            f"  updates {model.updates_}"
        )
        assert critic_error < 0.05, (variant, critic_error)
        assert policy_error < 0.1, (variant, policy_error)

    for model in models.values():
        probs = model.policy([0, 1])
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(probs >= 0.0)
        assert int(probs[0].argmax()) == 1
        assert int(probs[1].argmax()) == 0
        assert np.all(np.isfinite(model.values([0, 1])))

    td = models["td_ac"]
    n_step = models["n_step_ac"]
    a2c = models["a2c"]
    a3c = models["a3c"]
    gae = models["gae"]
    assert td.n_step == 1 and td.kind == "td"
    assert n_step.n_step == 5 and n_step.kind == "n_step"
    assert gae.kind == "gae" and gae.lam == 0.95
    assert a2c.updates_ == common["iterations"]
    assert a3c.updates_ == common["iterations"] * common["workers"]
    assert a2c.episodes_ == (
        common["iterations"] * common["workers"] * common["worker_episodes"]
    )
    assert a3c.episodes_ == a2c.episodes_

    rewards = np.array([-0.02, 0.5, 1.0])
    values = np.array([0.4, 0.5, 0.9])
    next_values = np.array([0.5, 0.9, 0.0])
    dones = np.array([False, False, True])
    td_adv = _advantages(
        rewards, values, next_values, dones, gamma,
        kind="td", n_step=1, lam=0.0,
    )
    one_step = _advantages(
        rewards, values, next_values, dones, gamma,
        kind="n_step", n_step=1, lam=0.0,
    )
    gae_zero = _advantages(
        rewards, values, next_values, dones, gamma,
        kind="gae", n_step=1, lam=0.0,
    )
    gae_one = _advantages(
        rewards, values, next_values, dones, gamma,
        kind="gae", n_step=1, lam=1.0,
    )
    mc = np.array([
        rewards[0] + gamma * rewards[1] + gamma**2 * rewards[2] - values[0],
        rewards[1] + gamma * rewards[2] - values[1],
        rewards[2] - values[2],
    ])
    assert np.allclose(td_adv, one_step)
    assert np.allclose(gae_zero, td_adv)
    assert np.allclose(gae_one, mc)

    again = ActorCritic(variant="a2c", **common).fit(env)
    assert np.array_equal(again.theta_, a2c.theta_)
    assert np.array_equal(again.w_, a2c.w_)
    different = ActorCritic(variant="a2c", **{**common, "seed": 1}).fit(env)
    assert not np.array_equal(different.theta_, a2c.theta_)

    refused = 0
    bad_calls = [
        lambda: ActorCritic(variant="ac"),
        lambda: ActorCritic(gamma=1.0),
        lambda: ActorCritic(actor_lr=0.0),
        lambda: ActorCritic(critic_lr=0.0),
        lambda: ActorCritic(n_step=0),
        lambda: ActorCritic(lam=1.5),
        lambda: ActorCritic(variant="a2c", workers=1),
        lambda: ActorCritic(worker_episodes=0),
        lambda: ActorCritic(batch_episodes=0),
        lambda: ActorCritic(iterations=0),
        lambda: ActorCritic(max_steps=0),
        lambda: ActorCritic(seed=-1),
        lambda: ActorCritic().fit(object()),
        lambda: ActorCritic().policy([0]),
        lambda: td.policy([4]),
        lambda: td.policy([0.5]),
        lambda: td.values([4]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  all five variants choose the optimal action in both states: True")
    print("  critic within 0.05 and policy within 0.1 of the exact values: True")
    print("  n-step with n=1 equals the one-step TD error: True")
    print("  GAE with lambda=0 equals TD, lambda=1 equals Monte Carlo: True")
    print(f"  A2C applies {a2c.updates_} averaged updates, A3C {a3c.updates_} worker updates")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("actor_critic demo passed")


if __name__ == "__main__":
    main()
