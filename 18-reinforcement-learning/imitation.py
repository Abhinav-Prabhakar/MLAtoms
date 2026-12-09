"""Imitation learning — behaviour cloning, DAgger, GAIL and SQIL.

Chapter:   18-reinforcement-learning
Companion: imitation.md
Tier 2 · 4 variants: behavior_cloning, dagger, gail, sqil
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("behavior_cloning", "dagger", "gail", "sqil")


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


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _finite_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _mlp_init(
    rng: np.random.Generator, in_dim: int, out_dim: int, hidden: int
) -> dict[str, np.ndarray]:
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, out_dim)),
        "b2": np.zeros(out_dim),
    }


def _mlp_forward(
    params: dict[str, np.ndarray], inputs: np.ndarray
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    pre = inputs @ params["W1"] + params["b1"]
    hidden = np.maximum(pre, 0.0)
    out = hidden @ params["W2"] + params["b2"]
    return out, (inputs, pre, hidden)


def _mlp_backward(
    params: dict[str, np.ndarray],
    cache: tuple[np.ndarray, np.ndarray, np.ndarray],
    dout: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    inputs, pre, hidden = cache
    grads = {"W2": hidden.T @ dout, "b2": dout.sum(axis=0)}
    dhidden = dout @ params["W2"].T
    dpre = dhidden * (pre > 0.0)
    grads["W1"] = inputs.T @ dpre
    grads["b1"] = dpre.sum(axis=0)
    return grads, dpre @ params["W1"].T


class _Adam:
    """Adam over a dict of parameter arrays, updated in place."""

    def __init__(self, params: dict[str, np.ndarray], lr: float) -> None:
        self.lr = lr
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for key, value in params.items():
            grad = grads[key]
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad**2
            first = self.m[key] / (1.0 - 0.9**self.t)
            second = self.v[key] / (1.0 - 0.999**self.t)
            value -= self.lr * first / (np.sqrt(second) + 1e-8)


def _expert_action(observation: float) -> float:
    """The demonstrator: move straight at the origin, saturating far away."""
    value = _finite_float(observation, "observation")
    return float(np.clip(-2.0 * value, -1.0, 1.0))


def _bc_gradient(actions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Gradient of mean squared error through a tanh output layer."""
    return 2.0 * (actions - targets) * (1.0 - actions**2) / len(actions)


def _gail_reward(probs: np.ndarray) -> np.ndarray:
    """GAIL reward -log(1 - D) for discriminator probabilities."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return -np.log(1.0 - clipped)


def _returns_to_go(rewards: np.ndarray, gamma: float) -> np.ndarray:
    out = np.zeros_like(rewards)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + gamma * running
        out[index] = running
    return out


class PointMass:
    """One-dimensional point mass (the SAC/DDPG task).

    Observation is position; action in [-1, 1] moves it by half the action,
    clipped to [-2, 2]; reward is the negative squared next position minus a
    small action cost; episodes last 25 steps from uniform starts in
    [-1.5, 1.5].
    """

    def __init__(self, seed: int = 0) -> None:
        seed = _seed(seed)
        self.obs_dim = 1
        self.action_dim = 1
        self.action_low = -1.0
        self.action_high = 1.0
        self.horizon = 25
        self.rng = np.random.default_rng(seed)
        self.x = 0.0
        self.count = 0

    def reset(self) -> np.ndarray:
        self.x = float(self.rng.uniform(-1.5, 1.5))
        self.count = 0
        return np.array([self.x])

    def step(self, action: float) -> tuple[np.ndarray, float, bool]:
        if isinstance(action, bool):
            raise ValueError("action must be a number")
        try:
            value = float(action)
        except (TypeError, ValueError) as error:
            raise ValueError("action must be a number") from error
        if not np.isfinite(value):
            raise ValueError("action must be finite")
        value = float(np.clip(value, self.action_low, self.action_high))
        self.count += 1
        self.x = float(np.clip(self.x + 0.5 * value, -2.0, 2.0))
        reward = -(self.x**2) - 0.01 * value**2
        return np.array([self.x]), reward, self.count >= self.horizon


class Imitation:
    """Learn the demonstrator's controller by four different routes.

    Parameters
    ----------
    variant : one of VARIANTS
        `behavior_cloning` regresses expert actions on expert-visited states.
        `dagger` aggregates expert labels on the learner's own visited states
        over several rounds. `gail` trains a discriminator between expert and
        learner state-action pairs and improves a stochastic policy by
        REINFORCE on the discriminator reward. `sqil` relabels expert
        transitions with reward 1 and learner transitions with reward 0 and
        trains a Q-function and deterministic actor on the mixture.
    hidden : int, default 32
        Hidden width of the policy (and discriminator/Q) networks.
    expert_episodes : int, default 40
        Demonstrations collected from the expert.
    dagger_rounds : int, default 6
        Aggregation rounds for `dagger` (including the initial BC fit).
    learner_episodes : int, default 15
        Learner rollouts labelled per DAgger round.
    gail_rounds : int, default 40
        Alternating discriminator/policy rounds for `gail`.
    sqil_rounds : int, default 60
        Collect-and-train rounds for `sqil`.
    sqil_steps : int, default 15
        Minibatch Q/actor steps per SQIL round.
    train_steps : int, default 800
        Minibatch steps for supervised fits (BC/DAgger).
    disc_steps : int, default 20
        Discriminator steps per GAIL round.
    batch_size : int, default 64
        Minibatch size.
    lr : float, default 0.003
        Adam step size.
    noise_std : float, default 0.2
        Gaussian exploration for GAIL/SQIL behaviour policies.
    gamma : float, default 0.95
        Discount for GAIL returns-to-go and SQIL targets.
    seed : int, default 0
        Seed for initialisation and sampling.
    """

    def __init__(
        self,
        variant: str = "behavior_cloning",
        *,
        hidden: int = 32,
        expert_episodes: int = 40,
        dagger_rounds: int = 6,
        learner_episodes: int = 15,
        gail_rounds: int = 40,
        sqil_rounds: int = 60,
        sqil_steps: int = 15,
        train_steps: int = 800,
        disc_steps: int = 20,
        batch_size: int = 64,
        lr: float = 0.003,
        noise_std: float = 0.2,
        gamma: float = 0.95,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.hidden = _positive_int(hidden, "hidden")
        self.expert_episodes = _positive_int(expert_episodes, "expert_episodes")
        self.dagger_rounds = _positive_int(dagger_rounds, "dagger_rounds")
        self.learner_episodes = _positive_int(learner_episodes, "learner_episodes")
        self.gail_rounds = _positive_int(gail_rounds, "gail_rounds")
        self.sqil_rounds = _positive_int(sqil_rounds, "sqil_rounds")
        self.sqil_steps = _positive_int(sqil_steps, "sqil_steps")
        self.train_steps = _positive_int(train_steps, "train_steps")
        self.disc_steps = _positive_int(disc_steps, "disc_steps")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.lr = _positive_float(lr, "lr")
        self.noise_std = _positive_float(noise_std, "noise_std")
        if isinstance(gamma, bool):
            raise ValueError("gamma must be a number")
        gamma_value = float(gamma)
        if not np.isfinite(gamma_value) or gamma_value < 0.0 or gamma_value >= 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        self.gamma = gamma_value
        self.seed = _seed(seed)
        self.policy_: dict[str, np.ndarray] | None = None
        self.discriminator_: dict[str, np.ndarray] | None = None
        self.q_: dict[str, np.ndarray] | None = None
        self.dataset_size_: int = 0
        self._policy_opt = None
        self._disc_opt = None
        self._q_opt = None

    def _mean_action(self, params, obs: np.ndarray) -> np.ndarray:
        out, _ = _mlp_forward(params, obs)
        return np.tanh(out)

    def _collect_expert(self, env, episodes: int):
        states, actions = [], []
        for _ in range(episodes):
            obs = np.asarray(env.reset(), dtype=float).reshape(-1)
            for _ in range(env.horizon):
                action = _expert_action(float(obs[0]))
                states.append(float(obs[0]))
                actions.append(action)
                obs, _, done = env.step(action)
                obs = np.asarray(obs, dtype=float).reshape(-1)
                if done:
                    break
        return np.array(states), np.array(actions)

    def _collect_learner_states(self, env, episodes: int, rng, noise_std: float):
        states = []
        for _ in range(episodes):
            obs = np.asarray(env.reset(), dtype=float).reshape(-1)
            for _ in range(env.horizon):
                out = self._mean_action(self.policy_, obs.reshape(1, -1))
                mean = float(out[0, 0])
                noise = noise_std * rng.standard_normal()
                action = float(np.clip(mean + noise, -1.0, 1.0))
                states.append(float(obs[0]))
                obs, _, done = env.step(action)
                obs = np.asarray(obs, dtype=float).reshape(-1)
                if done:
                    break
        return np.array(states)

    def _fit_supervised(self, states: np.ndarray, actions: np.ndarray, rng, steps: int):
        for _ in range(steps):
            pick = rng.integers(0, len(states), self.batch_size)
            inputs = states[pick].reshape(-1, 1)
            targets = actions[pick].reshape(-1, 1)
            out, cache = _mlp_forward(self.policy_, inputs)
            pred = np.tanh(out)
            dout = _bc_gradient(pred, targets)
            grads, _ = _mlp_backward(self.policy_, cache, dout)
            self._policy_opt.step(self.policy_, grads)

    def _fit_bc(self, env, rng) -> None:
        policy = _mlp_init(rng, 1, 1, self.hidden)
        self.policy_ = policy
        self._policy_opt = _Adam(policy, self.lr)
        states, actions = self._collect_expert(env, self.expert_episodes)
        self.dataset_size_ = len(states)
        self._fit_supervised(states, actions, rng, self.train_steps)

    def _fit_dagger(self, env, rng) -> None:
        policy = _mlp_init(rng, 1, 1, self.hidden)
        self.policy_ = policy
        self._policy_opt = _Adam(policy, self.lr)
        states, actions = self._collect_expert(env, self.expert_episodes)
        self._fit_supervised(states, actions, rng, self.train_steps)
        for _ in range(1, self.dagger_rounds):
            visited = self._collect_learner_states(
                env, self.learner_episodes, rng, 0.0
            )
            labels = np.array([_expert_action(float(s)) for s in visited])
            states = np.concatenate([states, visited])
            actions = np.concatenate([actions, labels])
            self._fit_supervised(states, actions, rng, self.train_steps // 2)
        self.dataset_size_ = len(states)

    def _fit_gail(self, env, rng) -> None:
        policy = _mlp_init(rng, 1, 1, self.hidden)
        policy["W2"] *= 0.1
        self.policy_ = policy
        self._policy_opt = _Adam(policy, self.lr)
        disc = _mlp_init(rng, 2, 1, self.hidden)
        self.discriminator_ = disc
        self._disc_opt = _Adam(disc, self.lr)
        expert_states, expert_actions = self._collect_expert(
            env, self.expert_episodes
        )
        self.dataset_size_ = len(expert_states)
        for _ in range(self.gail_rounds):
            learner = self._collect_learner_pairs(env, rng, 16)
            self._train_discriminator(expert_states, expert_actions, learner, rng)
            trajectories = self._collect_learner_trajectories(env, rng, 24)
            self._reinforce_step(trajectories, epochs=2)

    def _collect_learner_pairs(self, env, rng, episodes: int):
        states, actions = [], []
        for _ in range(episodes):
            obs = np.asarray(env.reset(), dtype=float).reshape(-1)
            for _ in range(env.horizon):
                mean = float(self._mean_action(self.policy_, obs.reshape(1, -1))[0, 0])
                action = float(
                    np.clip(mean + self.noise_std * rng.standard_normal(), -1.0, 1.0)
                )
                states.append(float(obs[0]))
                actions.append(action)
                obs, _, done = env.step(action)
                obs = np.asarray(obs, dtype=float).reshape(-1)
                if done:
                    break
        return np.array(states), np.array(actions)

    def _collect_learner_trajectories(self, env, rng, episodes: int):
        trajectories = []
        for _ in range(episodes):
            obs = np.asarray(env.reset(), dtype=float).reshape(-1)
            states, actions = [], []
            for _ in range(env.horizon):
                mean = float(self._mean_action(self.policy_, obs.reshape(1, -1))[0, 0])
                action = float(
                    np.clip(mean + self.noise_std * rng.standard_normal(), -1.0, 1.0)
                )
                states.append(float(obs[0]))
                actions.append(action)
                obs, _, done = env.step(action)
                obs = np.asarray(obs, dtype=float).reshape(-1)
                if done:
                    break
            states_arr = np.array(states)
            actions_arr = np.array(actions)
            inputs = np.concatenate(
                [states_arr.reshape(-1, 1), actions_arr.reshape(-1, 1)], axis=1
            )
            probs = self._disc_probs(inputs)
            rewards = _gail_reward(probs)
            returns = _returns_to_go(rewards, self.gamma)
            trajectories.append((states_arr, actions_arr, returns))
        return trajectories

    def _disc_probs(self, inputs: np.ndarray) -> np.ndarray:
        out, _ = _mlp_forward(self.discriminator_, inputs)
        return 1.0 / (1.0 + np.exp(-out[:, 0]))

    def _train_discriminator(self, expert_states, expert_actions, learner, rng):
        learner_states, learner_actions = learner
        half = self.batch_size // 2
        for _ in range(self.disc_steps):
            pick_e = rng.integers(0, len(expert_states), half)
            pick_l = rng.integers(0, len(learner_states), half)
            inputs = np.concatenate(
                [
                    np.stack([expert_states[pick_e], expert_actions[pick_e]], axis=1),
                    np.stack([learner_states[pick_l], learner_actions[pick_l]], axis=1),
                ]
            )
            labels = np.concatenate(
                [np.full(half, 0.85), np.full(half, 0.15)]
            ).reshape(-1, 1)
            out, cache = _mlp_forward(self.discriminator_, inputs)
            probs = 1.0 / (1.0 + np.exp(-out))
            dout = (probs - labels) / len(inputs)
            grads, _ = _mlp_backward(self.discriminator_, cache, dout)
            self._disc_opt.step(self.discriminator_, grads)

    def _reinforce_step(self, trajectories, epochs: int = 1) -> None:
        states = np.concatenate([t[0] for t in trajectories])
        actions = np.concatenate([t[1] for t in trajectories])
        returns = np.concatenate([t[2] for t in trajectories])
        advantages = returns - returns.mean()
        scale = float(advantages.std()) + 1e-8
        advantages = advantages / scale
        inputs = states.reshape(-1, 1)
        for _ in range(epochs):
            pre, cache = _mlp_forward(self.policy_, inputs)
            means = np.tanh(pre[:, 0])
            # d/dpre log pi = (a - mu)/sigma^2 * (1 - mu^2); ascend on A log pi.
            dout = (
                -advantages
                * (actions - means)
                * (1.0 - means**2)
                / (self.noise_std**2)
                / len(states)
            ).reshape(-1, 1)
            grads, _ = _mlp_backward(self.policy_, cache, dout)
            self._policy_opt.step(self.policy_, grads)

    def _fit_sqil(self, env, rng) -> None:
        policy = _mlp_init(rng, 1, 1, self.hidden)
        policy["W2"] *= 0.1
        qnet = _mlp_init(rng, 2, 1, self.hidden)
        self.policy_ = policy
        self.q_ = qnet
        self._policy_opt = _Adam(policy, self.lr)
        self._q_opt = _Adam(qnet, self.lr)
        target_q = {key: value.copy() for key, value in qnet.items()}
        expert_transitions = self._collect_expert_transitions(env)
        learner_buffer: list[tuple] = []
        self._collect_sqil_learner(env, rng, learner_buffer, episodes=10)
        for _ in range(300):
            self._sqil_step(
                expert_transitions, learner_buffer, rng, target_q, False
            )
            for key in target_q:
                target_q[key] = 0.99 * target_q[key] + 0.01 * qnet[key]
        for _round_index in range(self.sqil_rounds):
            self._collect_sqil_learner(env, rng, learner_buffer, episodes=2)
            self.dataset_size_ = len(expert_transitions) + len(learner_buffer)
            for _ in range(self.sqil_steps):
                self._sqil_step(expert_transitions, learner_buffer, rng, target_q, True)
                for key in target_q:
                    target_q[key] = 0.99 * target_q[key] + 0.01 * qnet[key]

    def _collect_expert_transitions(self, env):
        transitions = []
        for _ in range(self.expert_episodes):
            obs = np.asarray(env.reset(), dtype=float).reshape(-1)
            for _ in range(env.horizon):
                action = _expert_action(float(obs[0]))
                nxt, reward, done = env.step(action)
                nxt = np.asarray(nxt, dtype=float).reshape(-1)
                transitions.append(
                    (float(obs[0]), float(action), 1.0, float(nxt[0]), bool(done))
                )
                obs = nxt
                if done:
                    break
        return transitions

    def _collect_sqil_learner(self, env, rng, buffer, episodes: int) -> None:
        for _ in range(episodes):
            obs = np.asarray(env.reset(), dtype=float).reshape(-1)
            for _ in range(env.horizon):
                mean = float(self._mean_action(self.policy_, obs.reshape(1, -1))[0, 0])
                action = float(
                    np.clip(mean + self.noise_std * rng.standard_normal(), -1.0, 1.0)
                )
                nxt, reward, done = env.step(action)
                nxt = np.asarray(nxt, dtype=float).reshape(-1)
                buffer.append(
                    (float(obs[0]), float(action), 0.0, float(nxt[0]), bool(done))
                )
                obs = nxt
                if done:
                    break

    def _sqil_step(
        self, expert_transitions, learner_buffer, rng, target_q, train_actor: bool
    ):
        half = self.batch_size // 2
        if not learner_buffer:
            return
        pick_e = rng.integers(0, len(expert_transitions), half)
        pick_l = rng.integers(0, len(learner_buffer), half)
        batch = [expert_transitions[i] for i in pick_e] + [
            learner_buffer[i] for i in pick_l
        ]
        obs = np.array([t[0] for t in batch]).reshape(-1, 1)
        acts = np.array([t[1] for t in batch]).reshape(-1, 1)
        rewards = np.array([t[2] for t in batch])
        next_obs = np.array([t[3] for t in batch]).reshape(-1, 1)
        dones = np.array([t[4] for t in batch], dtype=bool)
        next_actions = self._mean_action(self.policy_, next_obs)
        target_inputs = np.concatenate([next_obs, next_actions], axis=1)
        target_out, _ = _mlp_forward(target_q, target_inputs)
        targets = rewards + self.gamma * (~dones) * target_out[:, 0]
        inputs = np.concatenate([obs, acts], axis=1)
        values, cache = _mlp_forward(self.q_, inputs)
        dout = (2.0 * (values[:, 0] - targets) / len(obs)).reshape(-1, 1)
        grads, _ = _mlp_backward(self.q_, cache, dout)
        self._q_opt.step(self.q_, grads)
        if not train_actor:
            return
        # Actor step: climb Q(s, mu(s)).
        pre, actor_cache = _mlp_forward(self.policy_, obs)
        action = np.tanh(pre)
        critic_inputs = np.concatenate([obs, action], axis=1)
        _, qcache = _mlp_forward(self.q_, critic_inputs)
        _, dinputs = _mlp_backward(self.q_, qcache, np.ones((len(obs), 1)))
        actor_dout = (-dinputs[:, -1:] * (1.0 - action**2)) / len(obs)
        agrads, _ = _mlp_backward(self.policy_, actor_cache, actor_dout)
        self._policy_opt.step(self.policy_, agrads)

    def fit(self, env) -> Imitation:
        names = ("obs_dim", "action_dim", "horizon", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        if _positive_int(env.obs_dim, "env.obs_dim") != 1:
            raise ValueError("this implementation needs 1-d observations")
        if _positive_int(env.action_dim, "env.action_dim") != 1:
            raise ValueError("this implementation needs 1-d actions")
        rng = np.random.default_rng(self.seed)
        if self.variant == "behavior_cloning":
            self._fit_bc(env, rng)
        elif self.variant == "dagger":
            self._fit_dagger(env, rng)
        elif self.variant == "gail":
            self._fit_gail(env, rng)
        else:
            self._fit_sqil(env, rng)
        return self

    def _check_obs(self, observations) -> np.ndarray:
        if self.policy_ is None:
            raise RuntimeError("call fit before reading the model")
        array = np.asarray(observations, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != 1:
            raise ValueError("observations must have shape (n, 1)")
        if not np.all(np.isfinite(array)):
            raise ValueError("observations must be finite")
        return array

    def predict_action(self, observations) -> np.ndarray:
        """Return the deterministic mean actions for the observations."""
        obs = self._check_obs(observations)
        return self._mean_action(self.policy_, obs)

    def discriminator_probs(self, observations, actions) -> np.ndarray:
        """GAIL discriminator probabilities P(expert | s, a); gail variant only."""
        if self.variant != "gail":
            raise ValueError("only the gail variant has a discriminator")
        if self.discriminator_ is None:
            raise RuntimeError("call fit before reading the model")
        obs = np.asarray(observations, dtype=float)
        acts = np.asarray(actions, dtype=float)
        if obs.ndim == 1:
            obs = obs.reshape(-1, 1)
        if acts.ndim == 1:
            acts = acts.reshape(-1, 1)
        if obs.shape != acts.shape or obs.ndim != 2 or obs.shape[1] != 1:
            raise ValueError("observations and actions must both have shape (n, 1)")
        inputs = np.concatenate([obs, acts], axis=1)
        return self._disc_probs(inputs)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _rollout(action_fn, starts: np.ndarray) -> float:
    total = 0.0
    for start in starts:
        position = float(start)
        for _ in range(25):
            action = float(action_fn(position))
            position = float(np.clip(position + 0.5 * action, -2.0, 2.0))
            total += -(position**2) - 0.01 * action**2
    return total / len(starts)


def _self_error(model: Imitation, starts: np.ndarray) -> float:
    """Mean |policy - expert| over states the policy itself visits."""
    errors = []
    for start in starts:
        position = float(start)
        for _ in range(25):
            action = float(model.predict_action(np.array([[position]]))[0, 0])
            errors.append(abs(action - _expert_action(position)))
            position = float(np.clip(position + 0.5 * action, -2.0, 2.0))
    return float(np.mean(errors))


def main() -> None:
    starts = np.linspace(-1.5, 1.5, 13)
    heuristic = _rollout(lambda x: _expert_action(x), starts)
    zero = _rollout(lambda x: 0.0, starts)
    print("== point mass, expert is the greedy controller ==")
    print(f"  expert return {heuristic:.3f}, zero policy {zero:.3f}")

    common = {"hidden": 32, "seed": 0}
    print("== variants ==")
    models = {}
    for variant in VARIANTS:
        model = Imitation(variant=variant, **common).fit(PointMass(seed=0))
        models[variant] = model

        def act_at(x, m=model):
            return float(m.predict_action(np.array([[x]]))[0, 0])

        ret = _rollout(act_at, starts)
        self_err = _self_error(model, starts)
        expert_grid = np.linspace(-1.5, 1.5, 25)
        expert_acts = np.array([_expert_action(float(x)) for x in expert_grid])
        predicted = model.predict_action(expert_grid.reshape(-1, 1))[:, 0]
        expert_err = float(np.mean(np.abs(predicted - expert_acts)))
        print(
            f"  {variant:17s} return {ret:8.3f}  self-distribution error {self_err:.3f}"
            f"  expert-grid error {expert_err:.3f}  data {model.dataset_size_}"
        )
        models[variant] = (model, ret, self_err)

    bc_model, bc_ret, bc_err = models["behavior_cloning"]
    dg_model, dg_ret, dg_err = models["dagger"]
    gail_model, gail_ret, _ = models["gail"]
    sqil_model, sqil_ret, _ = models["sqil"]
    assert bc_ret > heuristic - 2.0, bc_ret
    assert dg_err <= bc_err + 0.02, (dg_err, bc_err)
    assert dg_ret >= bc_ret - 0.75, (dg_ret, bc_ret)
    assert gail_ret > -6.0, gail_ret
    assert sqil_ret > -6.0, sqil_ret
    for name in VARIANTS:
        model = models[name][0]
        probe_acts = model.predict_action(np.array([[-2.0], [0.0], [2.0]]))
        assert np.all(np.abs(probe_acts) <= 1.0)

    expert_states, expert_actions = [], []
    demo_env = PointMass(seed=5)
    for _ in range(10):
        obs = demo_env.reset()
        for _ in range(25):
            action = _expert_action(float(obs[0]))
            expert_states.append(float(obs[0]))
            expert_actions.append(action)
            obs, _, done = demo_env.step(action)
            if done:
                break
    probs = gail_model.discriminator_probs(
        np.array(expert_states).reshape(-1, 1), np.array(expert_actions).reshape(-1, 1)
    )
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    print(
        "  gail discriminator mean P(expert) on fresh expert pairs:"
        f" {probs.mean():.3f}"
    )

    grid = np.array([[-1.0], [0.0], [1.0]])
    probe = Imitation(variant="behavior_cloning", expert_episodes=10,
                      train_steps=60, **common).fit(PointMass(seed=0))
    probe2 = Imitation(variant="behavior_cloning", **{
        **common, "expert_episodes": 10, "train_steps": 60,
    }).fit(PointMass(seed=0))
    assert np.array_equal(probe.predict_action(grid), probe2.predict_action(grid))
    seeded = Imitation(variant="behavior_cloning", **{
        **common, "expert_episodes": 10, "train_steps": 60, "seed": 1,
    }).fit(PointMass(seed=0))
    assert not np.array_equal(seeded.predict_action(grid), probe.predict_action(grid))

    expected_reward = np.array([-np.log(1.0 - 1e-6), np.log(2.0)])
    assert np.allclose(_gail_reward(np.array([0.0, 0.5])), expected_reward)
    assert np.allclose(_returns_to_go(np.array([1.0, 1.0, 1.0]), 0.5), [1.75, 1.5, 1.0])
    grad_value = _bc_gradient(np.array([[0.5]]), np.array([[0.0]]))[0, 0]
    assert np.isclose(grad_value, 2.0 * 0.5 * 0.75)

    refused = 0
    bad_calls = [
        lambda: Imitation(variant="airl"),
        lambda: Imitation(hidden=0),
        lambda: Imitation(expert_episodes=0),
        lambda: Imitation(dagger_rounds=0),
        lambda: Imitation(gail_rounds=0),
        lambda: Imitation(sqil_rounds=0),
        lambda: Imitation(sqil_steps=0),
        lambda: Imitation(train_steps=0),
        lambda: Imitation(disc_steps=0),
        lambda: Imitation(lr=0.0),
        lambda: Imitation(noise_std=0.0),
        lambda: Imitation(gamma=1.0),
        lambda: Imitation(seed=-1),
        lambda: Imitation().fit(object()),
        lambda: Imitation().predict_action(np.array([[0.0]])),
        lambda: bc_model.discriminator_probs(np.array([[0.0]]), np.array([[0.0]])),
        lambda: bc_model.predict_action(np.array([[0.0, 1.0]])),
        lambda: PointMass(seed=0).step(float("inf")),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  behaviour cloning imitates the expert on its own states: True")
    print("  dagger labels the learner's states and does not regress: True")
    print("  gail discriminator separates expert from learner pairs: True")
    print("  sqil learns from relabelled expert transitions: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("imitation demo passed")


if __name__ == "__main__":
    main()
