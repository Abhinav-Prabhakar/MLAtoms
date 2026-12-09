"""TRPO — natural gradients, conjugate gradients and the KL line search.

Chapter:   18-reinforcement-learning
Companion: trpo.md
Tier 2 · 3 variants: trpo, natural_pg, line_search
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("trpo", "natural_pg", "line_search")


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


def _fraction(value, name: str) -> float:
    number = _positive_float(value, name)
    if number >= 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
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


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    lam: float,
) -> np.ndarray:
    """Return generalised advantage estimates for one episode."""
    deltas = rewards + gamma * next_values - values
    out = np.zeros_like(deltas)
    running = 0.0
    for index in range(len(deltas) - 1, -1, -1):
        running = deltas[index] + gamma * lam * running
        out[index] = running
    return out


def _conjugate_gradient(
    matvec, rhs: np.ndarray, iterations: int, tol: float
) -> np.ndarray:
    """Solve `A x = rhs` for a symmetric positive-definite `A` given as a matvec."""
    solution = np.zeros_like(rhs)
    residual = rhs.astype(float).copy()
    direction = residual.copy()
    residual_sq = float(residual @ residual)
    if residual_sq == 0.0:
        return solution
    for _ in range(iterations):
        projected = matvec(direction)
        denom = float(direction @ projected)
        if denom <= 0.0 or not np.isfinite(denom):
            break
        step = residual_sq / denom
        solution += step * direction
        residual -= step * projected
        new_sq = float(residual @ residual)
        if np.sqrt(new_sq) < tol:
            break
        direction = residual + (new_sq / residual_sq) * direction
        residual_sq = new_sq
    return solution


def _policy_gradient(
    theta: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the surrogate gradient (flat) and the per-sample scores.

    The gradient is that of `mean(exp(logp_new - logp_old) * A)` evaluated at
    `theta` itself, where the old policy is the policy at `theta`, so the ratio
    is one. The score of sample `t` is the gradient of its log-probability.
    """
    count = len(states)
    probs = _softmax(theta[states])
    onehot = np.zeros_like(probs)
    onehot[np.arange(count), actions] = 1.0
    scores = np.zeros((count, theta.size))
    n_actions = theta.shape[1]
    for index in range(count):
        block = np.zeros((theta.shape[0], n_actions))
        block[states[index]] = onehot[index] - probs[index]
        scores[index] = block.ravel()
    gradient = (advantages @ scores) / count
    return gradient, scores


def _surrogate(
    theta: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    old_logp: np.ndarray,
) -> float:
    """Mean of `ratio * advantage` for a candidate parameter table."""
    logp = _log_softmax(theta[states])[np.arange(len(states)), actions]
    return float(np.mean(np.exp(logp - old_logp) * advantages))


def _kl_mean(
    theta: np.ndarray,
    states: np.ndarray,
    old_probs: np.ndarray,
) -> float:
    """Mean KL divergence from the old policy to the policy at `theta`."""
    log_new = _log_softmax(theta[states])
    log_old = np.log(old_probs + 1e-12)
    return float(np.mean(np.sum(old_probs * (log_old - log_new), axis=1)))


class Fork:
    """The four-state fork used by the actor-critic atom."""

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


class TRPO:
    """Trust-region policy optimisation with a tabular softmax policy.

    Parameters
    ----------
    variant : one of VARIANTS
        `trpo` takes a natural-gradient direction scaled to the KL radius and
        backtracks until the surrogate improves within the radius.
        `natural_pg` takes the same scaled natural step with no check.
        `line_search` applies the backtracking check to the plain policy
        gradient instead.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    lam : float, default 0.95
        GAE trace parameter in (0, 1).
    critic_lr : float, default 0.2
        Step size for the value table.
    critic_passes : int, default 4
        Critic updates per iteration.
    delta : float, default 0.02
        Mean KL radius in (0, 1).
    damping : float, default 0.001
        Diagonal added to the Fisher matrix inside conjugate gradients.
    cg_iterations : int, default 20
        Conjugate-gradient iterations per natural-gradient solve.
    cg_tol : float, default 1e-10
        Residual tolerance for conjugate gradients.
    vanilla_step : float, default 1.0
        Initial step length for `line_search`.
    backtrack : float, default 0.5
        Shrink factor in the line search, in (0, 1).
    max_backtrack : int, default 20
        Line-search attempts before keeping the old parameters.
    iterations : int, default 80
        Collect-and-update rounds.
    episodes : int, default 8
        Episodes collected per iteration.
    max_steps : int, default 20
        Episode cap when no terminal state is reached.
    seed : int, default 0
        Seed for action sampling.
    """

    def __init__(
        self,
        variant: str = "trpo",
        *,
        gamma: float = 0.9,
        lam: float = 0.95,
        critic_lr: float = 0.2,
        critic_passes: int = 4,
        delta: float = 0.02,
        damping: float = 0.001,
        cg_iterations: int = 20,
        cg_tol: float = 1e-10,
        vanilla_step: float = 1.0,
        backtrack: float = 0.5,
        max_backtrack: int = 20,
        iterations: int = 80,
        episodes: int = 8,
        max_steps: int = 20,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.lam = _fraction(lam, "lam")
        self.critic_lr = _positive_float(critic_lr, "critic_lr")
        self.critic_passes = _positive_int(critic_passes, "critic_passes")
        self.delta = _fraction(delta, "delta")
        self.damping = _positive_float(damping, "damping")
        self.cg_iterations = _positive_int(cg_iterations, "cg_iterations")
        self.cg_tol = _positive_float(cg_tol, "cg_tol")
        self.vanilla_step = _positive_float(vanilla_step, "vanilla_step")
        self.backtrack = _fraction(backtrack, "backtrack")
        self.max_backtrack = _positive_int(max_backtrack, "max_backtrack")
        self.iterations = _positive_int(iterations, "iterations")
        self.episodes = _positive_int(episodes, "episodes")
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.seed = _seed(seed)
        self.n_states_: int = 0
        self.n_actions_: int = 0
        self.theta_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.surrogate_trace_: list[float] = []
        self.kl_trace_: list[float] = []
        self.scale_trace_: list[float] = []
        self.accepted_: int = 0

    def fit(self, env: Fork) -> TRPO:
        for name in ("n_states", "n_actions", "start", "reset", "step"):
            if not hasattr(env, name):
                raise ValueError(
                    "env must provide n_states, n_actions, start, reset, step"
                )
        n_states = _positive_int(env.n_states, "env.n_states")
        n_actions = _positive_int(env.n_actions, "env.n_actions")
        if n_states < 2 or n_actions < 2:
            raise ValueError("the environment needs at least two states and actions")
        start = env.start
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise ValueError("env.start must be an integer")
        if not 0 <= int(start) < n_states:
            raise ValueError("env.start must be a valid state")
        self.n_states_ = n_states
        self.n_actions_ = n_actions
        rng = np.random.default_rng(self.seed)
        theta = np.zeros((n_states, n_actions))
        w = np.zeros(n_states)
        self.surrogate_trace_ = []
        self.kl_trace_ = []
        self.scale_trace_ = []
        self.accepted_ = 0
        for _ in range(self.iterations):
            batch = self._collect(env, theta, w, rng)
            states = batch["states"]
            actions = batch["actions"]
            advantages = batch["advantages"]
            old_probs = batch["old_probs"]
            old_logp = batch["old_logp"]
            count = len(states)
            for _ in range(self.critic_passes):
                grad_w = np.zeros(n_states)
                np.add.at(
                    grad_w,
                    states,
                    (batch["returns"] - w[states]) / count,
                )
                w += self.critic_lr * grad_w
            gradient, scores = _policy_gradient(theta, states, actions, advantages)
            fisher = scores.T @ scores / count
            old_surrogate = _surrogate(theta, states, actions, advantages, old_logp)
            if self.variant == "line_search":
                direction = gradient.copy()
                scale = self.vanilla_step
            else:
                direction = _conjugate_gradient(
                    lambda v, f=fisher: f @ v + self.damping * v,
                    gradient,
                    self.cg_iterations,
                    self.cg_tol,
                )
                denom = float(direction @ (fisher @ direction))
                scale = (
                    float(np.sqrt(2.0 * self.delta / denom)) if denom > 0.0 else 0.0
                )
            accepted = False
            if self.variant == "natural_pg":
                theta = theta + (scale * direction).reshape(theta.shape)
                accepted = True
            else:
                for _ in range(self.max_backtrack):
                    candidate = theta + (scale * direction).reshape(theta.shape)
                    kl_value = _kl_mean(candidate, states, old_probs)
                    new_surrogate = _surrogate(
                        candidate, states, actions, advantages, old_logp
                    )
                    if kl_value <= self.delta and new_surrogate >= old_surrogate:
                        theta = candidate
                        accepted = True
                        break
                    scale *= self.backtrack
            if accepted:
                self.accepted_ += 1
            self.surrogate_trace_.append(
                _surrogate(theta, states, actions, advantages, old_logp)
            )
            self.kl_trace_.append(_kl_mean(theta, states, old_probs))
            self.scale_trace_.append(scale)
        self.theta_ = theta
        self.w_ = w
        return self

    def _collect(self, env, theta, w, rng):
        n_states = self.n_states_
        n_actions = self.n_actions_
        states_all: list[int] = []
        actions_all: list[int] = []
        advantages_all: list[float] = []
        returns_all: list[float] = []
        probs_all: list[np.ndarray] = []
        logp_all: list[float] = []
        for _ in range(self.episodes):
            state = int(env.reset())
            if not 0 <= state < n_states:
                raise ValueError("env.reset returned an out-of-range state")
            states: list[int] = []
            actions: list[int] = []
            rewards: list[float] = []
            next_states: list[int] = []
            dones: list[bool] = []
            for _ in range(self.max_steps):
                probs = _softmax(theta[state])
                action = int(rng.choice(n_actions, p=probs))
                next_state, reward, done = env.step(action)
                next_state = int(next_state)
                if not 0 <= next_state < n_states:
                    raise ValueError("env.step returned an out-of-range state")
                states.append(state)
                actions.append(action)
                rewards.append(float(reward))
                next_states.append(next_state)
                dones.append(bool(done))
                state = next_state
                if done:
                    break
            state_array = np.asarray(states, dtype=int)
            next_array = np.asarray(next_states, dtype=int)
            done_array = np.asarray(dones, dtype=bool)
            values = w[state_array]
            next_values = w[next_array] * (~done_array)
            advantages = _gae(
                np.asarray(rewards),
                values,
                next_values,
                done_array,
                self.gamma,
                self.lam,
            )
            states_all.extend(states)
            actions_all.extend(actions)
            advantages_all.extend(advantages.tolist())
            returns_all.extend((advantages + values).tolist())
            episode_probs = _softmax(theta[state_array])
            probs_all.extend(episode_probs)
            logp_all.extend(
                np.log(episode_probs[np.arange(len(actions)), actions]).tolist()
            )
        return {
            "states": np.asarray(states_all, dtype=int),
            "actions": np.asarray(actions_all, dtype=int),
            "advantages": np.asarray(advantages_all),
            "returns": np.asarray(returns_all),
            "old_probs": np.asarray(probs_all),
            "old_logp": np.asarray(logp_all),
        }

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
def _evaluate(theta: np.ndarray, env: Fork, gamma: float) -> np.ndarray:
    """Compute the exact value of the policy induced by softmax(theta)."""
    probs = _softmax(theta)
    states = [s for s in range(env.n_states) if s not in env.terminals]
    index = {s: i for i, s in enumerate(states)}
    rewards = np.zeros(len(states))
    transitions = np.zeros((len(states), len(states)))
    for position, state in enumerate(states):
        for action in range(env.n_actions):
            nxt, reward, done = env.transition(state, action)
            rewards[position] += probs[state, action] * reward
            if not done:
                transitions[position, index[nxt]] += probs[state, action]
    return np.linalg.solve(np.eye(len(states)) - gamma * transitions, rewards)


def _optimal_values(env: Fork, gamma: float) -> np.ndarray:
    values = np.zeros(env.n_states)
    for _ in range(10_000):
        updated = values.copy()
        for state in (0, 1):
            best = -np.inf
            for action in range(env.n_actions):
                nxt, reward, done = env.transition(state, action)
                best = max(best, reward + gamma * values[nxt] * (not done))
            updated[state] = best
        if float(np.max(np.abs(updated - values))) < 1e-14:
            return updated
        values = updated
    raise RuntimeError("value iteration did not converge")


def main() -> None:
    env = Fork()
    gamma = 0.9
    exact = _optimal_values(env, gamma)
    print("== fork ==")
    print(f"  {env.n_states} states, {env.n_actions} actions, gamma {gamma}")
    print(f"  optimal values 0..1: {np.array2string(exact[:2], precision=4)}")

    common = {
        "gamma": gamma,
        "lam": 0.95,
        "critic_lr": 0.2,
        "critic_passes": 4,
        "delta": 0.02,
        "damping": 0.001,
        "cg_iterations": 20,
        "iterations": 80,
        "episodes": 8,
        "max_steps": 20,
        "seed": 0,
    }
    print("== variants ==")
    models = {}
    for variant in VARIANTS:
        model = TRPO(variant=variant, **common).fit(env)
        models[variant] = model
        probs = model.policy([0, 1])
        policy_values = _evaluate(model.theta_, env, gamma)
        critic_error = float(np.max(np.abs(model.w_[:2] - policy_values)))
        policy_error = float(np.max(np.abs(policy_values - exact[:2])))
        print(
            f"  {variant:12s} pi(right|0) {probs[0, 1]:.3f}"
            f"  pi(left|1) {probs[1, 0]:.3f}"
            f"  critic error {critic_error:.4f}"
            f"  policy error {policy_error:.4f}"
            f"  accepted {model.accepted_}/{common['iterations']}"
            f"  max KL {max(model.kl_trace_):.4f}"
        )
        assert int(probs[0].argmax()) == 1 and int(probs[1].argmax()) == 0
        assert critic_error < 0.05, (variant, critic_error)
        assert policy_error < 0.05, (variant, policy_error)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    for variant in ("trpo", "line_search"):
        assert max(models[variant].kl_trace_) <= common["delta"] + 1e-9
        assert models[variant].accepted_ >= 40
    assert max(models["natural_pg"].kl_trace_) > common["delta"]

    theta0 = np.zeros((4, 2))
    states = np.array([0, 1, 0, 1])
    actions = np.array([1, 0, 0, 1])
    advantages = np.array([0.5, -0.3, 0.8, 0.1])
    gradient, scores = _policy_gradient(theta0, states, actions, advantages)
    old_logp = _log_softmax(theta0[states])[np.arange(len(states)), actions]
    eps = 1e-6
    fd = np.zeros(8)
    flat = theta0.ravel()
    for j in range(8):
        plus = flat.copy()
        plus[j] += eps
        minus = flat.copy()
        minus[j] -= eps
        fd[j] = (
            _surrogate(plus.reshape(4, 2), states, actions, advantages, old_logp)
            - _surrogate(minus.reshape(4, 2), states, actions, advantages, old_logp)
        ) / (2 * eps)
    assert np.allclose(gradient, fd, atol=1e-5)

    fisher = scores.T @ scores / len(states)
    assert np.allclose(fisher, fisher.T, atol=1e-12)
    eigenvalues = np.linalg.eigvalsh(fisher)
    assert eigenvalues.min() > -1e-10
    shift = np.zeros(8)
    shift[0:2] = 1.0
    assert np.allclose(fisher @ shift, 0.0, atol=1e-12)
    damped = fisher + 0.001 * np.eye(8)
    solved = _conjugate_gradient(lambda v: damped @ v, gradient, 50, 1e-12)
    direct = np.linalg.solve(damped, gradient)
    assert np.allclose(solved, direct, atol=1e-6)
    assert np.isclose(_kl_mean(theta0, states, _softmax(theta0[states])), 0.0)

    small = {**common, "iterations": 10}
    again = TRPO(variant="trpo", **small).fit(env)
    repeat = TRPO(variant="trpo", **small).fit(env)
    assert np.array_equal(again.theta_, repeat.theta_)
    different = TRPO(variant="trpo", **{**small, "seed": 1}).fit(env)
    assert not np.array_equal(different.theta_, again.theta_)

    refused = 0
    bad_calls = [
        lambda: TRPO(variant="ppo"),
        lambda: TRPO(gamma=1.0),
        lambda: TRPO(lam=1.0),
        lambda: TRPO(critic_lr=0.0),
        lambda: TRPO(critic_passes=0),
        lambda: TRPO(delta=0.0),
        lambda: TRPO(delta=1.0),
        lambda: TRPO(damping=0.0),
        lambda: TRPO(cg_iterations=0),
        lambda: TRPO(cg_tol=0.0),
        lambda: TRPO(vanilla_step=0.0),
        lambda: TRPO(backtrack=1.0),
        lambda: TRPO(max_backtrack=0),
        lambda: TRPO(iterations=0),
        lambda: TRPO(episodes=0),
        lambda: TRPO(max_steps=0),
        lambda: TRPO(seed=-1),
        lambda: TRPO().fit(object()),
        lambda: TRPO().policy([0]),
        lambda: models["trpo"].policy([4]),
        lambda: models["trpo"].policy([0.5]),
        lambda: models["trpo"].values([4]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  all three variants choose the optimal action: True")
    print("  critic within 0.05 and policy within 0.05 of exact values: True")
    print("  surrogate gradient matches finite differences: True")
    print("  Fisher is symmetric PSD with the logit-shift nullspace: True")
    print("  conjugate gradients match the direct damped solve: True")
    print("  line-search variants respect the KL radius: True")
    print("  unchecked natural steps can leave the KL radius: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("trpo demo passed")


if __name__ == "__main__":
    main()
