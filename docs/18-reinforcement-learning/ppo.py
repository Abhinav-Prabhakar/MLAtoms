"""PPO — clipped, KL-penalised, adaptive-KL, recurrent and Lagrangian variants.

Chapter:   18-reinforcement-learning
Companion: ppo.md
Tier 1 · 5 variants: clip, kl_penalty, adaptive_kl, recurrent_ppo, ppo_lagrangian
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("clip", "kl_penalty", "adaptive_kl", "recurrent_ppo", "ppo_lagrangian")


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


def _nonnegative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _fraction(value, name: str) -> float:
    number = _positive_float(value, name)
    if number >= 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
    return number


def _unit_interval(value, name: str) -> float:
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
    """Return generalised advantage estimates for one episode.

    The trace is reset at terminal transitions, so a mid-array `done` works
    as well as the usual per-episode call.
    """
    deltas = rewards + gamma * next_values - values
    out = np.zeros_like(deltas)
    running = 0.0
    for index in range(len(deltas) - 1, -1, -1):
        carry = 0.0 if dones[index] else 1.0
        running = deltas[index] + gamma * lam * carry * running
        out[index] = running
    return out


def _adapt_beta(
    beta: float,
    kl: float,
    target: float,
    factor: float,
    low: float,
    high: float,
) -> float:
    """Move the KL coefficient towards the target divergence."""
    if not np.isfinite(kl):
        return float(beta)
    if kl > factor * target:
        return float(min(high, beta * factor))
    if kl < target / factor:
        return float(max(low, beta / factor))
    return float(beta)


def _lagrangian_step(multiplier: float, cost: float, limit: float, lr: float) -> float:
    """Projected gradient ascent on the cost multiplier."""
    return float(max(0.0, multiplier + lr * (cost - limit)))


def _surrogate_gradient(
    theta: np.ndarray,
    indices: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    old_probs: np.ndarray,
    old_logp: np.ndarray,
    *,
    clip: float | None,
    beta: float,
    count: int,
) -> tuple[np.ndarray, float]:
    """Return the policy gradient of the PPO surrogate and the mean KL.

    With `clip` set, the gradient is that of `min(r A, clip(r) A)`: zero outside
    the trust region. With `clip` None the gradient is that of
    `r A - beta KL(old || new)`.
    """
    logp_all = _log_softmax(theta[indices])
    probs = np.exp(logp_all)
    logp = logp_all[np.arange(count), actions]
    ratio = np.exp(logp - old_logp)
    if clip is None:
        coefficient = advantages * ratio
    else:
        active = np.where(
            advantages >= 0.0,
            ratio <= 1.0 + clip,
            ratio >= 1.0 - clip,
        )
        coefficient = advantages * ratio * active
    onehot = np.zeros_like(probs)
    onehot[np.arange(count), actions] = 1.0
    gradient = np.zeros_like(theta)
    np.add.at(
        gradient,
        indices,
        coefficient[:, None] * (onehot - probs) / count,
    )
    kl = float(
        np.mean(np.sum(old_probs * (np.log(old_probs + 1e-12) - logp_all), axis=1))
    )
    if beta > 0.0:
        np.add.at(gradient, indices, beta * (old_probs - probs) / count)
    return gradient, kl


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


class CueDelay:
    """Two-step memory task: see a cue, wait, then act on it.

    The first observation is the cue; the second is always zero. A policy that
    only sees the current observation cannot do better than chance. A policy
    whose state includes the previous observation can match the cue.
    """

    def __init__(self, seed: int = 0) -> None:
        self.n_states = 2
        self.n_actions = 2
        self.start = 0
        self.max_steps = 2
        self.rng = np.random.default_rng(seed)
        self.cue = 0
        self.count = 0
        self.state = 0

    def reset(self) -> int:
        self.cue = int(self.rng.integers(0, 2))
        self.count = 0
        self.state = self.cue
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]:
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        self.count += 1
        if self.count == 1:
            self.state = 0
            return 0, 0.0, False
        reward = 1.0 if action == self.cue else -1.0
        self.state = 0
        return 0, reward, True


class ConstrainedBandit:
    """One state, two actions, a reward and a cost for the risky arm."""

    def __init__(self) -> None:
        self.n_states = 1
        self.n_actions = 2
        self.start = 0
        self.rewards = (0.5, 1.0)
        self.costs = (0.0, 1.0)

    def reset(self) -> int:
        return 0

    def step(self, action: int) -> tuple[int, float, bool]:
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        return 0, float(self.rewards[action]), True

    def cost(self, state: int, action: int) -> float:
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        return float(self.costs[action])


class PPO:
    """Proximal policy optimisation with a tabular softmax policy.

    Parameters
    ----------
    variant : one of VARIANTS
        `clip` uses the clipped surrogate. `kl_penalty` uses an unclipped
        surrogate with a fixed KL penalty. `adaptive_kl` adjusts the penalty
        coefficient towards `target_kl`. `recurrent_ppo` feeds the previous
        observation into the policy table. `ppo_lagrangian` adds a cost critic
        and a multiplier that enforces `cost_limit`.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    lam : float, default 0.95
        GAE trace parameter in [0, 1].
    lr : float, default 0.05
        Step size for the actor and both critics.
    clip : float, default 0.2
        Trust-region half-width in (0, 1); ignored by the KL variants.
    beta : float, default 0.5
        Initial KL coefficient; ignored by `clip` and `recurrent_ppo`.
    target_kl : float, default 0.01
        Target mean divergence for `adaptive_kl`.
    kl_factor : float, default 1.5
        Factor by which `beta` is multiplied or divided.
    beta_min, beta_max : float
        Bounds for the adaptive coefficient.
    epochs : int, default 4
        Passes over each collected batch.
    iterations : int, default 200
        Number of collect-and-update rounds.
    episodes : int, default 8
        Episodes collected per iteration.
    max_steps : int, default 20
        Episode cap when no terminal state is reached.
    cost_limit : float, default 0.4
        Maximum mean cost per episode for `ppo_lagrangian`.
    lagrangian_lr : float, default 0.1
        Step size for the cost multiplier.
    seed : int, default 0
        Seed for action sampling.
    """

    def __init__(
        self,
        variant: str = "clip",
        *,
        gamma: float = 0.9,
        lam: float = 0.95,
        lr: float = 0.05,
        clip: float = 0.2,
        beta: float = 0.5,
        target_kl: float = 0.01,
        kl_factor: float = 1.5,
        beta_min: float = 1e-4,
        beta_max: float = 10.0,
        epochs: int = 4,
        iterations: int = 200,
        episodes: int = 8,
        max_steps: int = 20,
        cost_limit: float = 0.4,
        lagrangian_lr: float = 0.1,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.lam = _unit_interval(lam, "lam")
        self.lr = _positive_float(lr, "lr")
        if variant in ("kl_penalty", "adaptive_kl"):
            self.clip = None
        else:
            self.clip = _fraction(clip, "clip")
        self.beta = _nonnegative_float(beta, "beta")
        self.target_kl = _positive_float(target_kl, "target_kl")
        self.kl_factor = _positive_float(kl_factor, "kl_factor")
        if self.kl_factor <= 1.0:
            raise ValueError("kl_factor must exceed 1")
        self.beta_min = _nonnegative_float(beta_min, "beta_min")
        self.beta_max = _positive_float(beta_max, "beta_max")
        if self.beta_min >= self.beta_max:
            raise ValueError("beta_min must be smaller than beta_max")
        if not self.beta_min <= self.beta <= self.beta_max:
            raise ValueError("beta must lie between beta_min and beta_max")
        self.epochs = _positive_int(epochs, "epochs")
        self.iterations = _positive_int(iterations, "iterations")
        self.episodes = _positive_int(episodes, "episodes")
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.cost_limit = _nonnegative_float(cost_limit, "cost_limit")
        self.lagrangian_lr = _positive_float(lagrangian_lr, "lagrangian_lr")
        self.seed = _seed(seed)
        self.memory = variant == "recurrent_ppo"
        self.n_states_: int = 0
        self.n_actions_: int = 0
        self.theta_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.wc_: np.ndarray | None = None
        self.beta_: float = self.beta
        self.multiplier_: float = 0.0
        self.kl_: float = 0.0
        self.episode_cost_: float = 0.0
        self.kl_trace_: list[float] = []
        self.beta_trace_: list[float] = []
        self.multiplier_trace_: list[float] = []

    def fit(self, env) -> PPO:
        for name in ("n_states", "n_actions", "start", "reset", "step"):
            if not hasattr(env, name):
                raise ValueError(
                    "env must provide n_states, n_actions, start, reset, step"
                )
        n_states = _positive_int(env.n_states, "env.n_states")
        n_actions = _positive_int(env.n_actions, "env.n_actions")
        if n_actions < 2:
            raise ValueError("the environment needs at least two actions")
        start = env.start
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise ValueError("env.start must be an integer")
        if not 0 <= int(start) < n_states:
            raise ValueError("env.start must be a valid state")
        if self.variant == "ppo_lagrangian" and not hasattr(env, "cost"):
            raise ValueError("ppo_lagrangian needs env.cost(state, action)")
        self.n_states_ = n_states
        self.n_actions_ = n_actions
        rng = np.random.default_rng(self.seed)
        rows = n_states * n_states if self.memory else n_states
        theta = np.zeros((rows, n_actions))
        w = np.zeros(n_states)
        wc = np.zeros(n_states) if self.variant == "ppo_lagrangian" else None
        beta = self.beta
        multiplier = 0.0
        for _ in range(self.iterations):
            batch = self._collect(env, theta, w, wc, multiplier, rng)
            self.episode_cost_ = float(np.mean(batch["episode_costs"]))
            self.kl_ = self._train(batch, theta, w, wc, beta)
            if self.variant == "adaptive_kl":
                beta = _adapt_beta(
                    beta,
                    self.kl_,
                    self.target_kl,
                    self.kl_factor,
                    self.beta_min,
                    self.beta_max,
                )
            if self.variant == "ppo_lagrangian":
                multiplier = _lagrangian_step(
                    multiplier,
                    self.episode_cost_,
                    self.cost_limit,
                    self.lagrangian_lr,
                )
            self.kl_trace_.append(self.kl_)
            self.beta_trace_.append(beta)
            self.multiplier_trace_.append(multiplier)
        self.theta_ = theta
        self.w_ = w
        self.wc_ = wc
        self.beta_ = beta
        self.multiplier_ = multiplier
        return self

    def _collect(self, env, theta, w, wc, multiplier, rng):
        n_states = self.n_states_
        n_actions = self.n_actions_
        has_cost = hasattr(env, "cost")
        observations: list[int] = []
        indices: list[int] = []
        actions: list[int] = []
        old_probs: list[np.ndarray] = []
        old_logp: list[float] = []
        advantages: list[float] = []
        returns: list[float] = []
        cost_advantages: list[float] = []
        cost_returns: list[float] = []
        episode_costs: list[float] = []
        for _ in range(self.episodes):
            observation = int(env.reset())
            if not 0 <= observation < n_states:
                raise ValueError("env.reset returned an out-of-range state")
            previous = observation
            ep_obs: list[int] = []
            ep_idx: list[int] = []
            ep_act: list[int] = []
            ep_rew: list[float] = []
            ep_cost: list[float] = []
            ep_next: list[int] = []
            ep_done: list[bool] = []
            ep_probs: list[np.ndarray] = []
            ep_logp: list[float] = []
            for _ in range(self.max_steps):
                index = observation
                if self.memory:
                    index = index * n_states + previous
                probs = _softmax(theta[index])
                action = int(rng.choice(n_actions, p=probs))
                next_observation, reward, done = env.step(action)
                next_observation = int(next_observation)
                if not 0 <= next_observation < n_states:
                    raise ValueError("env.step returned an out-of-range state")
                cost = float(env.cost(observation, action)) if has_cost else 0.0
                ep_obs.append(observation)
                ep_idx.append(index)
                ep_act.append(action)
                ep_rew.append(float(reward))
                ep_cost.append(cost)
                ep_next.append(next_observation)
                ep_done.append(bool(done))
                ep_probs.append(probs)
                ep_logp.append(float(np.log(probs[action])))
                previous = observation
                observation = next_observation
                if done:
                    break
            obs_array = np.asarray(ep_obs, dtype=int)
            next_array = np.asarray(ep_next, dtype=int)
            done_array = np.asarray(ep_done, dtype=bool)
            reward_array = np.asarray(ep_rew, dtype=float)
            cost_array = np.asarray(ep_cost, dtype=float)
            values = w[obs_array]
            next_values = w[next_array] * (~done_array)
            adv = _gae(
                reward_array, values, next_values, done_array, self.gamma, self.lam
            )
            ret = adv + values
            if wc is None:
                actor_adv = adv
                cadv = np.zeros_like(adv)
                cret = np.zeros_like(adv)
            else:
                cost_values = wc[obs_array]
                cost_next = wc[next_array] * (~done_array)
                cadv = _gae(
                    cost_array, cost_values, cost_next, done_array, self.gamma, self.lam
                )
                cret = cadv + cost_values
                actor_adv = adv - multiplier * cadv
            observations.extend(ep_obs)
            indices.extend(ep_idx)
            actions.extend(ep_act)
            old_probs.extend(ep_probs)
            old_logp.extend(ep_logp)
            advantages.extend(actor_adv.tolist())
            returns.extend(ret.tolist())
            cost_advantages.extend(cadv.tolist())
            cost_returns.extend(cret.tolist())
            episode_costs.append(float(cost_array.sum()))
        return {
            "observations": np.asarray(observations, dtype=int),
            "indices": np.asarray(indices, dtype=int),
            "actions": np.asarray(actions, dtype=int),
            "old_probs": np.asarray(old_probs),
            "old_logp": np.asarray(old_logp),
            "advantages": np.asarray(advantages),
            "returns": np.asarray(returns),
            "cost_advantages": np.asarray(cost_advantages),
            "cost_returns": np.asarray(cost_returns),
            "episode_costs": np.asarray(episode_costs),
        }

    def _train(self, batch, theta, w, wc, beta):
        count = len(batch["actions"])
        penalty = beta if self.variant in ("kl_penalty", "adaptive_kl") else 0.0
        kl_total = 0.0
        for _ in range(self.epochs):
            gradient, kl = _surrogate_gradient(
                theta,
                batch["indices"],
                batch["actions"],
                batch["advantages"],
                batch["old_probs"],
                batch["old_logp"],
                clip=self.clip,
                beta=penalty,
                count=count,
            )
            theta += self.lr * gradient
            critic = np.zeros_like(w)
            np.add.at(
                critic,
                batch["observations"],
                (batch["returns"] - w[batch["observations"]]) / count,
            )
            w += self.lr * critic
            if wc is not None:
                cost_critic = np.zeros_like(wc)
                np.add.at(
                    cost_critic,
                    batch["observations"],
                    (batch["cost_returns"] - wc[batch["observations"]]) / count,
                )
                wc += self.lr * cost_critic
            kl_total += kl
        return kl_total / self.epochs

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
        if np.any(array < 0) or np.any(array >= self.n_states_):
            raise ValueError("a state is outside the fitted range")
        return array.astype(int)

    def policy(self, states, previous=None) -> np.ndarray:
        """Return the action probabilities for the given observations.

        For `recurrent_ppo`, `previous` is the previous observation and
        defaults to the current one, which is the convention used at reset.
        """
        states = self._check_states(states)
        if self.memory:
            if previous is None:
                previous = states
            previous = self._check_states(previous)
            if previous.shape != states.shape:
                raise ValueError("previous must have the same shape as states")
            index = states * self.n_states_ + previous
            return _softmax(self.theta_[index])
        return _softmax(self.theta_[states])

    def values(self, states) -> np.ndarray:
        """Return the critic's value estimates for the given observations."""
        states = self._check_states(states)
        return self.w_[states]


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


def _memory_score(model: PPO, seed: int, episodes: int = 200) -> float:
    env = CueDelay(seed=seed)
    rng = np.random.default_rng(seed + 1)
    total = 0.0
    for _ in range(episodes):
        observation = env.reset()
        previous = observation
        for _ in range(env.max_steps):
            if model.memory:
                probs = model.policy([observation], previous=[previous])[0]
            else:
                probs = model.policy([observation])[0]
            action = int(rng.choice(env.n_actions, p=probs))
            old = observation
            observation, reward, done = env.step(action)
            total += reward
            previous = old
            if done:
                break
    return total / episodes


def _bandit_reward_cost(model: PPO) -> tuple[float, float]:
    probs = model.policy([0])[0]
    reward = float(probs @ np.array([0.5, 1.0]))
    cost = float(probs @ np.array([0.0, 1.0]))
    return reward, cost


def main() -> None:
    fork = Fork()
    gamma = 0.9
    exact_q, exact_v = _optimal_values(fork, gamma)
    optimal_actions = exact_q.argmax(axis=1)
    print("== fork ==")
    print(f"  {fork.n_states} states, {fork.n_actions} actions, gamma {gamma}")
    print(f"  optimal actions {optimal_actions[:2].tolist()}")
    print(f"  optimal values 0..1: {np.array2string(exact_v[:2], precision=4)}")

    common = {
        "gamma": gamma,
        "lam": 0.95,
        "lr": 0.2,
        "clip": 0.2,
        "beta": 0.5,
        "target_kl": 0.01,
        "kl_factor": 1.5,
        "epochs": 4,
        "iterations": 200,
        "episodes": 8,
        "max_steps": 20,
        "seed": 0,
    }
    models = {}
    print("== fork variants ==")
    for variant in ("clip", "kl_penalty", "adaptive_kl"):
        model = PPO(variant=variant, **common).fit(fork)
        models[variant] = model
        probs = model.policy([0, 1])
        policy_values = _evaluate(model.theta_, fork, gamma)
        critic_error = float(np.max(np.abs(model.w_[:2] - policy_values)))
        policy_error = float(np.max(np.abs(policy_values - exact_v[:2])))
        print(
            f"  {variant:11s} pi(right|0) {probs[0, 1]:.3f}"
            f"  pi(left|1) {probs[1, 0]:.3f}"
            f"  critic error {critic_error:.4f}"
            f"  policy error {policy_error:.4f}"
            f"  kl peak {max(model.kl_trace_):.4f}"
            f"  beta {model.beta_:.4f}"
        )
        assert critic_error < 0.05, (variant, critic_error)
        assert policy_error < 0.1, (variant, policy_error)

    for model in models.values():
        probs = model.policy([0, 1])
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
        assert int(probs[0].argmax()) == 1
        assert int(probs[1].argmax()) == 0
        assert np.all(np.isfinite(model.values([0, 1])))

    assert models["clip"].clip == 0.2
    assert models["kl_penalty"].clip is None
    assert models["kl_penalty"].beta_ == 0.5
    assert models["adaptive_kl"].beta_ < 0.5

    print("== memory task ==")
    memory_common = {
        "gamma": 0.9,
        "lam": 0.95,
        "lr": 0.05,
        "clip": 0.2,
        "epochs": 4,
        "iterations": 120,
        "episodes": 16,
        "max_steps": 2,
        "seed": 0,
    }
    plain = PPO(variant="clip", **memory_common).fit(CueDelay(seed=0))
    recurrent = PPO(variant="recurrent_ppo", **memory_common).fit(CueDelay(seed=0))
    plain_score = _memory_score(plain, seed=1)
    recurrent_score = _memory_score(recurrent, seed=1)
    print(f"  clip reward {plain_score:+.3f}  (no memory)")
    print(f"  recurrent_ppo reward {recurrent_score:+.3f}  (previous observation)")
    assert plain_score < 0.25
    assert recurrent_score > 0.7
    assert plain_score < recurrent_score

    print("== constrained bandit ==")
    bandit = ConstrainedBandit()
    bandit_common = {
        "gamma": 0.9,
        "lam": 0.95,
        "lr": 0.02,
        "clip": 0.2,
        "epochs": 4,
        "iterations": 300,
        "episodes": 64,
        "max_steps": 1,
        "seed": 0,
    }
    unconstrained = PPO(variant="clip", **bandit_common).fit(bandit)
    constrained = PPO(
        variant="ppo_lagrangian",
        cost_limit=0.4,
        lagrangian_lr=0.1,
        **bandit_common,
    ).fit(bandit)
    base_reward, base_cost = _bandit_reward_cost(unconstrained)
    safe_reward, safe_cost = _bandit_reward_cost(constrained)
    recent = float(np.median(constrained.multiplier_trace_[-100:]))
    print(
        f"  clip            p(risky) {unconstrained.policy([0])[0, 1]:.3f}"
        f"  reward {base_reward:.3f}  cost {base_cost:.3f}"
    )
    print(
        f"  ppo_lagrangian  p(risky) {constrained.policy([0])[0, 1]:.3f}"
        f"  reward {safe_reward:.3f}  cost {safe_cost:.3f}"
        f"  multiplier {recent:.3f}"
    )
    assert base_cost > 0.8
    assert 0.3 < safe_cost < 0.5
    assert safe_reward < base_reward
    assert 0.3 < recent < 0.8
    assert np.isclose(_lagrangian_step(0.0, 0.9, 0.4, 0.1), 0.05)
    assert _lagrangian_step(0.03, 0.0, 0.4, 0.1) == 0.0
    assert _lagrangian_step(0.5, 0.4, 0.4, 0.1) == 0.5

    rewards = np.array([-0.02, 0.5, 1.0])
    values = np.array([0.4, 0.5, 0.9])
    next_values = np.array([0.5, 0.9, 0.0])
    dones = np.array([False, False, True])
    gae_zero = _gae(rewards, values, next_values, dones, gamma, 0.0)
    gae_one = _gae(rewards, values, next_values, dones, gamma, 1.0)
    td = rewards + gamma * next_values - values
    mc = np.array(
        [
            rewards[0] + gamma * rewards[1] + gamma**2 * rewards[2] - values[0],
            rewards[1] + gamma * rewards[2] - values[1],
            rewards[2] - values[2],
        ]
    )
    assert np.allclose(gae_zero, td)
    assert np.allclose(gae_one, mc)
    assert PPO(lam=0.0).lam == 0.0 and PPO(lam=1.0).lam == 1.0
    split = _gae(
        np.ones(3), np.zeros(3), np.zeros(3),
        np.array([False, True, False]), gamma, 1.0,
    )
    assert np.allclose(split, [1.0 + gamma, 1.0, 1.0])

    old = np.array([[0.5, 0.5]])
    old_log = np.array([np.log(0.5)])
    high = np.array([[3.0, 0.0]])
    low = np.array([[-3.0, 0.0]])
    near = np.array([[0.2, 0.0]])
    zero, _ = _surrogate_gradient(
        high, np.array([0]), np.array([0]), np.array([1.0]),
        old, old_log, clip=0.2, beta=0.0, count=1,
    )
    negative, _ = _surrogate_gradient(
        low, np.array([0]), np.array([0]), np.array([-1.0]),
        old, old_log, clip=0.2, beta=0.0, count=1,
    )
    inside, _ = _surrogate_gradient(
        near, np.array([0]), np.array([0]), np.array([1.0]),
        old, old_log, clip=0.2, beta=0.0, count=1,
    )
    asymmetric, _ = _surrogate_gradient(
        high, np.array([0]), np.array([0]), np.array([-1.0]),
        old, old_log, clip=0.2, beta=0.0, count=1,
    )
    assert np.allclose(zero, 0.0)
    assert np.allclose(negative, 0.0)
    assert np.max(np.abs(inside)) > 0.0
    assert np.max(np.abs(asymmetric)) > 0.0

    kl_gradient, kl_value = _surrogate_gradient(
        near, np.array([0]), np.array([0]), np.array([0.0]),
        old, old_log, clip=None, beta=0.5, count=1,
    )
    expected = 0.5 * (old[0] - _softmax(near)[0])
    assert np.allclose(kl_gradient, expected)
    assert kl_value > 0.0

    assert _adapt_beta(1.0, 0.1, 0.01, 1.5, 1e-4, 10.0) == 1.5
    assert _adapt_beta(1.0, 0.001, 0.01, 1.5, 1e-4, 10.0) < 1.0
    assert _adapt_beta(1.0, 0.01, 0.01, 1.5, 1e-4, 10.0) == 1.0

    again = PPO(variant="clip", **common).fit(fork)
    assert np.array_equal(again.theta_, models["clip"].theta_)
    assert np.array_equal(again.w_, models["clip"].w_)
    different = PPO(variant="clip", **{**common, "seed": 1}).fit(fork)
    assert not np.array_equal(different.theta_, models["clip"].theta_)

    refused = 0
    bad_calls = [
        lambda: PPO(variant="ppo"),
        lambda: PPO(gamma=1.0),
        lambda: PPO(lr=0.0),
        lambda: PPO(clip=0.0),
        lambda: PPO(clip=1.0),
        lambda: PPO(beta=-0.1),
        lambda: PPO(target_kl=0.0),
        lambda: PPO(kl_factor=1.0),
        lambda: PPO(beta_min=1.0, beta_max=0.1),
        lambda: PPO(epochs=0),
        lambda: PPO(iterations=0),
        lambda: PPO(episodes=0),
        lambda: PPO(max_steps=0),
        lambda: PPO(cost_limit=-1.0),
        lambda: PPO(lagrangian_lr=0.0),
        lambda: PPO(seed=-1),
        lambda: PPO().fit(object()),
        lambda: PPO(variant="ppo_lagrangian").fit(Fork()),
        lambda: PPO().policy([0]),
        lambda: models["clip"].policy([4]),
        lambda: models["clip"].policy([0.5]),
        lambda: models["clip"].values([4]),
        lambda: recurrent.policy([0], previous=[0, 1]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  all unconstrained variants choose the optimal action: True")
    print("  critic within 0.05 and policy within 0.1 of the exact values: True")
    print("  GAE with lambda=0 equals TD, lambda=1 equals Monte Carlo: True")
    print("  clipping zeroes the gradient outside the trust region: True")
    print("  KL penalty gradient equals beta * (old - new): True")
    print("  adaptive beta rises above target and falls below it: True")
    print("  memory separates recurrent_ppo from clip on the cue task: True")
    print("  the Lagrangian multiplier trades reward for the cost limit: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("ppo demo passed")


if __name__ == "__main__":
    main()
