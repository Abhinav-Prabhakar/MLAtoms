"""Soft actor-critic — maximum entropy, twin critics and temperature tuning.

Chapter:   18-reinforcement-learning
Companion: sac.md
Tier 1 · 4 variants: sac, sac_discrete, automatic_temperature, twin_q
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("sac", "sac_discrete", "automatic_temperature", "twin_q")
TWIN = ("twin_q", "automatic_temperature", "sac_discrete")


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


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=-1, keepdims=True)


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


def _combine_q(
    q1: np.ndarray, q2: np.ndarray, *, twin: bool
) -> np.ndarray:
    """Return the critic value used by the actor and the target.

    With two critics this is their pointwise minimum (clipped double Q); with
    one critic it is that critic.
    """
    return np.minimum(q1, q2) if twin else q1


def _squashed_logp(
    pre_tanh: np.ndarray, mean: np.ndarray, logstd: np.ndarray
) -> np.ndarray:
    """Log-density of a tanh-squashed Gaussian sample, correction included."""
    action = np.tanh(pre_tanh)
    std = np.exp(logstd)
    gaussian = (
        -0.5 * ((pre_tanh - mean) / std) ** 2
        - logstd
        - 0.5 * np.log(2.0 * np.pi)
    )
    return gaussian - np.log(1.0 - action**2 + 1e-6)


def _actor_head_gradients(
    mean: np.ndarray,
    logstd: np.ndarray,
    noise: np.ndarray,
    alpha: float,
    dq_da: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of `alpha * logp - Q` w.r.t. the Gaussian mean and logstd.

    `noise` is the standard-normal sample used in the reparameterisation and
    `dq_da` is dQ/da at the sampled action. The derivation is in sac.md.
    """
    std = np.exp(logstd)
    pre_tanh = mean + std * noise
    action = np.tanh(pre_tanh)
    slack = 1.0 - action**2
    dmean = alpha * (2.0 * action) - dq_da * slack
    dlogstd = alpha * (-1.0 + 2.0 * action * (pre_tanh - mean))
    dlogstd = dlogstd - dq_da * slack * (pre_tanh - mean)
    return dmean, dlogstd


def _discrete_actor_gradient(
    probs: np.ndarray, q_values: np.ndarray, alpha: float
) -> np.ndarray:
    """Gradient of `sum_a pi_a (alpha log pi_a - Q_a)` w.r.t. the logits."""
    per_action = alpha * np.log(probs + 1e-12) - q_values
    loss = np.sum(probs * per_action, axis=-1, keepdims=True)
    return probs * (per_action - loss)


class _Replay:
    """A uniform ring buffer of vector transitions."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator) -> None:
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim))
        self.actions = np.zeros(capacity)
        self.rewards = np.zeros(capacity)
        self.next_obs = np.zeros((capacity, obs_dim))
        self.dones = np.zeros(capacity, dtype=bool)
        self.size = 0
        self.position = 0

    def add(self, obs, action, reward, next_obs, done) -> None:
        index = self.position
        self.obs[index] = obs
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_obs[index] = next_obs
        self.dones[index] = done
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int) -> dict[str, np.ndarray]:
        indices = self.rng.integers(0, self.size, size=batch)
        return {
            "obs": self.obs[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "dones": self.dones[indices],
        }


class PointMass:
    """One-dimensional point mass that must settle at the origin.

    The observation is the position. The action in [-1, 1] moves the mass by
    half the action, clipped to [-2, 2]. The reward is the negative squared
    next position minus a small action cost. Episodes last 25 steps and start
    uniformly in [-1.5, 1.5]. The greedy optimum moves straight at the origin
    and then stays there.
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


class Fork:
    """The four-state fork used by the discrete SAC variant."""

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


class SAC:
    """Soft actor-critic with a one-hidden-layer MLP actor and critics.

    Parameters
    ----------
    variant : one of VARIANTS
        `sac` is the single-critic ablation with a fixed temperature.
        `twin_q` uses two critics and their minimum. `automatic_temperature`
        adds a learned temperature with twin critics. `sac_discrete` is the
        discrete-action version with twin critics and an enumerated entropy.
    gamma : float, default 0.95
        Discount factor in [0, 1).
    lr : float, default 0.003
        Adam step size for the actor, the critics and (for
        `automatic_temperature`) the log temperature.
    alpha : float, default 0.2
        Entropy temperature. For `automatic_temperature` this is the initial
        value.
    target_entropy : float or None, default None
        Entropy the automatic temperature aims for. None means minus the
        action dimension.
    hidden : int, default 32
        Width of each hidden layer.
    batch_size : int, default 64
        Transitions per gradient step.
    buffer_size : int, default 5000
        Replay capacity.
    warmup : int, default 500
        Random-action transitions before the first update.
    steps : int, default 3000
        Environment steps.
    tau : float, default 0.005
        Soft target-update coefficient in (0, 1].
    logstd_min, logstd_max : float, default -5, 2
        Clamp for the Gaussian log standard deviation.
    seed : int, default 0
        Seed for initialisation, replay and sampling.
    """

    def __init__(
        self,
        variant: str = "sac",
        *,
        gamma: float = 0.95,
        lr: float = 0.003,
        alpha: float = 0.2,
        target_entropy: float | None = None,
        hidden: int = 32,
        batch_size: int = 64,
        buffer_size: int = 5000,
        warmup: int = 500,
        steps: int = 3000,
        tau: float = 0.005,
        logstd_min: float = -5.0,
        logstd_max: float = 2.0,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.lr = _positive_float(lr, "lr")
        self.alpha_init = _positive_float(alpha, "alpha")
        if target_entropy is None:
            self.target_entropy: float | None = None
        else:
            self.target_entropy = _finite_float(target_entropy, "target_entropy")
        self.hidden = _positive_int(hidden, "hidden")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.buffer_size = _positive_int(buffer_size, "buffer_size")
        self.warmup = _positive_int(warmup, "warmup")
        self.steps = _positive_int(steps, "steps")
        self.tau = _positive_float(tau, "tau")
        if self.tau > 1.0:
            raise ValueError("tau must lie in (0, 1]")
        self.logstd_min = _finite_float(logstd_min, "logstd_min")
        self.logstd_max = _finite_float(logstd_max, "logstd_max")
        if self.logstd_min >= self.logstd_max:
            raise ValueError("logstd_min must be smaller than logstd_max")
        self.seed = _seed(seed)
        self.twin = variant in TWIN
        self.discrete = variant == "sac_discrete"
        self.auto_alpha = variant == "automatic_temperature"
        self.alpha_: float = self.alpha_init
        self.log_alpha_: float = float(np.log(self.alpha_init))
        self.obs_dim_: int = 0
        self.n_states_: int = 0
        self.n_actions_: int = 0
        self.actor_: dict[str, np.ndarray] | None = None
        self.q1_: dict[str, np.ndarray] | None = None
        self.q2_: dict[str, np.ndarray] | None = None
        self.updates_: int = 0
        self.transitions_: int = 0
        self._rng: np.random.Generator | None = None

    # ------------------------------------------------------------------ #
    # validation helpers
    # ------------------------------------------------------------------ #
    def _require_fitted(self) -> None:
        if self.actor_ is None:
            raise RuntimeError("call fit before reading the model")

    def _check_obs(
        self, observations, *, allow_scalar_state: bool = False
    ) -> np.ndarray:
        self._require_fitted()
        if self.discrete and allow_scalar_state:
            array = np.asarray(observations)
            if array.ndim == 0:
                array = array.reshape(1)
            if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
                raise ValueError("states must be a one-dimensional integer array")
            if np.any(array < 0) or np.any(array >= self.n_states_):
                raise ValueError("a state is outside the fitted range")
            out = np.zeros((len(array), self.n_states_))
            out[np.arange(len(array)), array] = 1.0
            return out
        array = np.asarray(observations, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != self.obs_dim_:
            raise ValueError("observations must have shape (n, obs_dim)")
        if not np.all(np.isfinite(array)):
            raise ValueError("observations must be finite")
        return array

    # ------------------------------------------------------------------ #
    # fitting
    # ------------------------------------------------------------------ #
    def fit(self, env) -> SAC:
        if self.discrete:
            return self._fit_discrete(env)
        return self._fit_continuous(env)

    def _fit_continuous(self, env) -> SAC:
        names = ("obs_dim", "action_dim", "action_low", "action_high", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        obs_dim = _positive_int(env.obs_dim, "env.obs_dim")
        action_dim = _positive_int(env.action_dim, "env.action_dim")
        if action_dim != 1:
            raise ValueError("this implementation needs a one-dimensional action")
        low = _finite_float(env.action_low, "env.action_low")
        high = _finite_float(env.action_high, "env.action_high")
        if low != -1.0 or high != 1.0:
            raise ValueError("actions must lie in [-1, 1]")
        if self.target_entropy is None:
            self.target_entropy = -float(action_dim)
        self.obs_dim_ = obs_dim
        self.n_actions_ = 1
        rng = np.random.default_rng(self.seed)
        self._rng = rng
        actor = _mlp_init(rng, obs_dim, 2, self.hidden)
        actor["b2"] = np.array([0.0, -0.5])
        qparams = [_mlp_init(rng, obs_dim + 1, 1, self.hidden) for _ in range(2)]
        targets = [{k: v.copy() for k, v in q.items()} for q in qparams]
        optimisers = [_Adam(actor, self.lr)] + [_Adam(q, self.lr) for q in qparams]
        replay = _Replay(self.buffer_size, obs_dim, rng)
        self.alpha_ = self.alpha_init
        self.log_alpha_ = float(np.log(self.alpha_init))
        self.updates_ = 0
        self.transitions_ = 0
        obs = self._env_obs(env.reset(), obs_dim)
        for _ in range(self.steps):
            if replay.size < self.warmup:
                action = float(rng.uniform(-1.0, 1.0))
            else:
                sampled = self._sample_continuous(actor, obs.reshape(1, -1), rng)
                action = float(sampled[0, 0])
            next_obs, reward, done = env.step(action)
            next_obs = self._env_obs(next_obs, obs_dim)
            reward = _finite_float(reward, "env reward")
            done = bool(done)
            replay.add(obs, action, reward, next_obs, done)
            self.transitions_ += 1
            obs = self._env_obs(env.reset(), obs_dim) if done else next_obs
            if replay.size >= self.warmup:
                batch = replay.sample(self.batch_size)
                self._update_continuous(
                    batch, actor, qparams, targets, optimisers, rng
                )
                self.updates_ += 1
        self.actor_ = actor
        self.q1_ = qparams[0]
        self.q2_ = qparams[1] if self.twin else None
        self._targets_ = targets[1] if self.twin else targets[0]
        return self

    @staticmethod
    def _env_obs(value, obs_dim: int) -> np.ndarray:
        array = np.asarray(value, dtype=float).reshape(-1)
        if array.shape != (obs_dim,) or not np.all(np.isfinite(array)):
            raise ValueError("env observations must be finite vectors of obs_dim")
        return array

    def _actor_continuous(self, params, obs):
        out, cache = _mlp_forward(params, obs)
        mean = out[:, :1]
        raw_logstd = out[:, 1:]
        logstd = np.clip(raw_logstd, self.logstd_min, self.logstd_max)
        return mean, logstd, raw_logstd, cache

    def _sample_continuous(self, actor, obs, rng):
        mean, logstd, _, _ = self._actor_continuous(actor, obs)
        noise = rng.standard_normal(mean.shape)
        pre_tanh = mean + np.exp(logstd) * noise
        return np.tanh(pre_tanh)

    def _q_continuous(self, params, obs, actions):
        inputs = np.concatenate([obs, actions.reshape(-1, 1)], axis=1)
        out, cache = _mlp_forward(params, inputs)
        return out[:, 0], cache

    def _update_continuous(self, batch, actor, qparams, targets, optimisers, rng):
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]
        count = len(obs)
        # --- critic target -------------------------------------------- #
        next_mean, next_logstd, _, _ = self._actor_continuous(actor, next_obs)
        next_noise = rng.standard_normal(next_mean.shape)
        next_pre = next_mean + np.exp(next_logstd) * next_noise
        next_action = np.tanh(next_pre)
        next_logp = _squashed_logp(next_pre, next_mean, next_logstd)
        next_q1, _ = self._q_continuous(targets[0], next_obs, next_action[:, 0])
        next_q2, _ = self._q_continuous(targets[1], next_obs, next_action[:, 0])
        next_q = _combine_q(next_q1, next_q2, twin=self.twin)
        target = rewards + self.gamma * (~dones) * (
            next_q - self.alpha_ * next_logp[:, 0]
        )
        # --- critics --------------------------------------------------- #
        for index in range(2 if self.twin else 1):
            value, cache = self._q_continuous(qparams[index], obs, actions)
            dout = (2.0 * (value - target) / count).reshape(-1, 1)
            grads, _ = _mlp_backward(qparams[index], cache, dout)
            optimisers[index + 1].step(qparams[index], grads)
        # --- actor ------------------------------------------------------ #
        mean, logstd, raw_logstd, cache = self._actor_continuous(actor, obs)
        noise = rng.standard_normal(mean.shape)
        pre_tanh = mean + np.exp(logstd) * noise
        sampled = np.tanh(pre_tanh)
        values = []
        caches = []
        for index in range(2 if self.twin else 1):
            value, qcache = self._q_continuous(qparams[index], obs, sampled[:, 0])
            values.append(value)
            caches.append(qcache)
        if self.twin:
            chosen = values[0] <= values[1]
            dq_da = np.zeros(count)
            for index in range(2):
                mask = chosen if index == 0 else ~chosen
                dout = mask.astype(float).reshape(-1, 1)
                _, dinputs = _mlp_backward(qparams[index], caches[index], dout)
                dq_da = np.where(mask, dinputs[:, -1], dq_da)
        else:
            _, dinputs = _mlp_backward(qparams[0], caches[0], np.ones((count, 1)))
            dq_da = dinputs[:, -1]
        dmean, dlogstd = _actor_head_gradients(
            mean, logstd, noise, self.alpha_, dq_da.reshape(-1, 1)
        )
        inside = (raw_logstd > self.logstd_min) & (raw_logstd < self.logstd_max)
        dout = np.concatenate([dmean, dlogstd * inside], axis=1) / count
        grads, _ = _mlp_backward(actor, cache, dout)
        optimisers[0].step(actor, grads)
        # --- temperature ------------------------------------------------ #
        if self.auto_alpha:
            logp = _squashed_logp(pre_tanh, mean, logstd)[:, 0]
            grad = float(np.mean(-logp - self.target_entropy))
            self.log_alpha_ = float(
                np.clip(self.log_alpha_ - self.lr * grad, -10.0, 5.0)
            )
            self.alpha_ = float(np.exp(self.log_alpha_))
        # --- soft targets ----------------------------------------------- #
        for index in range(2 if self.twin else 1):
            for key in targets[index]:
                targets[index][key] = (1.0 - self.tau) * targets[index][key] + (
                    self.tau * qparams[index][key]
                )

    def _fit_discrete(self, env) -> SAC:
        for name in ("n_states", "n_actions", "start", "reset", "step"):
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        n_states = _positive_int(env.n_states, "env.n_states")
        n_actions = _positive_int(env.n_actions, "env.n_actions")
        if n_states < 2 or n_actions < 2:
            raise ValueError("the environment needs at least two states and actions")
        start = env.start
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise ValueError("env.start must be an integer")
        if not 0 <= int(start) < n_states:
            raise ValueError("env.start must be a valid state")
        if self.target_entropy is None:
            self.target_entropy = -float(n_actions)
        self.n_states_ = n_states
        self.n_actions_ = n_actions
        self.obs_dim_ = n_states
        rng = np.random.default_rng(self.seed)
        self._rng = rng
        actor = _mlp_init(rng, n_states, n_actions, self.hidden)
        qparams = [_mlp_init(rng, n_states, n_actions, self.hidden) for _ in range(2)]
        targets = [{k: v.copy() for k, v in q.items()} for q in qparams]
        optimisers = [_Adam(actor, self.lr)] + [_Adam(q, self.lr) for q in qparams]
        replay = _Replay(self.buffer_size, n_states, rng)
        self.alpha_ = self.alpha_init
        self.log_alpha_ = float(np.log(self.alpha_init))
        self.updates_ = 0
        self.transitions_ = 0

        def onehot(state: int) -> np.ndarray:
            vector = np.zeros(n_states)
            vector[int(state)] = 1.0
            return vector

        state = int(env.reset())
        for _ in range(self.steps):
            obs = onehot(state).reshape(1, -1)
            if replay.size < self.warmup:
                action = int(rng.integers(0, n_actions))
            else:
                logits, _ = _mlp_forward(actor, obs)
                probs = _softmax(logits)[0]
                action = int(rng.choice(n_actions, p=probs))
            next_state, reward, done = env.step(action)
            if not isinstance(next_state, (int, np.integer)) or isinstance(
                next_state, bool
            ):
                raise ValueError("env.step must return an integer state")
            next_state = int(next_state)
            if not 0 <= next_state < n_states:
                raise ValueError("env.step returned an invalid state")
            reward = _finite_float(reward, "env reward")
            done = bool(done)
            replay.add(onehot(state), float(action), reward, onehot(next_state), done)
            self.transitions_ += 1
            state = int(env.reset()) if done else next_state
            if replay.size >= self.warmup:
                batch = replay.sample(self.batch_size)
                self._update_discrete(batch, actor, qparams, targets, optimisers)
                self.updates_ += 1
        self.actor_ = actor
        self.q1_ = qparams[0]
        self.q2_ = qparams[1]
        self._targets_ = targets[1]
        return self

    def _update_discrete(self, batch, actor, qparams, targets, optimisers):
        obs = batch["obs"]
        actions = batch["actions"].astype(int)
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]
        count = len(obs)
        rows = np.arange(count)
        # --- critic target: enumerated soft value ----------------------- #
        next_logits, _ = _mlp_forward(actor, next_obs)
        next_probs = _softmax(next_logits)
        next_q1, _ = _mlp_forward(targets[0], next_obs)
        next_q2, _ = _mlp_forward(targets[1], next_obs)
        next_q = _combine_q(next_q1, next_q2, twin=True)
        soft_value = np.sum(
            next_probs * (next_q - self.alpha_ * np.log(next_probs + 1e-12)), axis=1
        )
        target = rewards + self.gamma * (~dones) * soft_value
        for index in range(2):
            values, cache = _mlp_forward(qparams[index], obs)
            dout = np.zeros_like(values)
            dout[rows, actions] = (
                2.0 * (values[rows, actions] - target) / count
            )
            grads, _ = _mlp_backward(qparams[index], cache, dout)
            optimisers[index + 1].step(qparams[index], grads)
        # --- actor: enumerated entropy objective ------------------------ #
        logits, cache = _mlp_forward(actor, obs)
        probs = _softmax(logits)
        q_now1, _ = _mlp_forward(qparams[0], obs)
        q_now2, _ = _mlp_forward(qparams[1], obs)
        q_now = _combine_q(q_now1, q_now2, twin=True)
        dout = _discrete_actor_gradient(probs, q_now, self.alpha_) / count
        grads, _ = _mlp_backward(actor, cache, dout)
        optimisers[0].step(actor, grads)
        # --- soft targets ----------------------------------------------- #
        for index in range(2):
            for key in targets[index]:
                targets[index][key] = (1.0 - self.tau) * targets[index][key] + (
                    self.tau * qparams[index][key]
                )

    # ------------------------------------------------------------------ #
    # reading the model
    # ------------------------------------------------------------------ #
    def policy(self, states) -> np.ndarray:
        """Return action probabilities (discrete) for the given states."""
        if not self.discrete:
            raise ValueError("policy() needs the sac_discrete variant")
        obs = self._check_obs(states, allow_scalar_state=True)
        logits, _ = _mlp_forward(self.actor_, obs)
        return _softmax(logits)

    def mean_action(self, observations) -> np.ndarray:
        """Return the deterministic (tanh of the mean) continuous actions."""
        if self.discrete:
            raise ValueError("mean_action() needs a continuous variant")
        obs = self._check_obs(observations)
        mean, _, _, _ = self._actor_continuous(self.actor_, obs)
        return np.tanh(mean)

    def action_std(self, observations) -> np.ndarray:
        """Return the pre-tanh Gaussian standard deviations."""
        if self.discrete:
            raise ValueError("action_std() needs a continuous variant")
        obs = self._check_obs(observations)
        _, logstd, _, _ = self._actor_continuous(self.actor_, obs)
        return np.exp(logstd)

    def sample_action(self, observations) -> np.ndarray:
        """Sample actions from the squashed Gaussian policy."""
        if self.discrete:
            raise ValueError("sample_action() needs a continuous variant")
        obs = self._check_obs(observations)
        return self._sample_continuous(self.actor_, obs, self._rng)

    def q_values(self, observations, actions=None) -> np.ndarray:
        """Return critic values.

        For `sac_discrete`, `observations` are integer states and the result
        has shape (n, n_actions). For the continuous variants, `actions` are
        required and the result has shape (n,).
        """
        if self.discrete:
            if actions is not None:
                raise ValueError("discrete q_values() takes no actions")
            obs = self._check_obs(observations, allow_scalar_state=True)
            values, _ = _mlp_forward(self.q1_, obs)
            if self.q2_ is None:
                return values
            other, _ = _mlp_forward(self.q2_, obs)
            return _combine_q(values, other, twin=True)
        if actions is None:
            raise ValueError("continuous q_values() needs actions")
        obs = self._check_obs(observations)
        acts = np.asarray(actions, dtype=float)
        if acts.ndim == 1:
            acts = acts.reshape(-1, 1)
        if acts.shape != (len(obs), 1) or not np.all(np.isfinite(acts)):
            raise ValueError("actions must have shape (n, 1)")
        value, _ = self._q_continuous(self.q1_, obs, acts[:, 0])
        if self.q2_ is None:
            return value
        other, _ = self._q_continuous(self.q2_, obs, acts[:, 0])
        return _combine_q(value, other, twin=self.twin)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _deterministic_return(model: SAC, starts: np.ndarray) -> float:
    total = 0.0
    for start in starts:
        position = float(start)
        for _ in range(25):
            action = float(model.mean_action(np.array([[position]]))[0, 0])
            position = float(np.clip(position + 0.5 * action, -2.0, 2.0))
            total += -(position**2) - 0.01 * action**2
    return total / len(starts)


def _heuristic_return(starts: np.ndarray) -> float:
    total = 0.0
    for start in starts:
        position = float(start)
        for _ in range(25):
            action = float(np.clip(-2.0 * position, -1.0, 1.0))
            position = float(np.clip(position + 0.5 * action, -2.0, 2.0))
            total += -(position**2) - 0.01 * action**2
    return total / len(starts)


def _zero_return(starts: np.ndarray) -> float:
    total = 0.0
    for start in starts:
        total += sum(-(float(start) ** 2) for _ in range(25))
    return total / len(starts)


def _evaluate_discrete(theta_logits: np.ndarray, env: Fork, gamma: float) -> np.ndarray:
    probs = _softmax(theta_logits)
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


def _optimal_fork_values(gamma: float) -> np.ndarray:
    env = Fork()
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
    gamma = 0.95
    starts = np.linspace(-1.5, 1.5, 13)
    heuristic = _heuristic_return(starts)
    zero = _zero_return(starts)
    print("== point mass ==")
    print("  position in [-2, 2], action in [-1, 1], 25-step episodes")
    print(f"  greedy heuristic return {heuristic:.3f}, zero policy {zero:.3f}")

    common = {
        "gamma": gamma,
        "lr": 0.003,
        "hidden": 32,
        "batch_size": 64,
        "buffer_size": 5000,
        "warmup": 500,
        "steps": 3000,
        "tau": 0.005,
        "seed": 0,
    }
    print("== continuous variants ==")
    models = {}
    for variant, extra in (
        ("sac", {"alpha": 0.2}),
        ("twin_q", {"alpha": 0.2}),
        ("automatic_temperature", {"alpha": 1.0}),
    ):
        model = SAC(variant=variant, **{**common, **extra}).fit(PointMass(seed=0))
        models[variant] = model
        ret = _deterministic_return(model, starts)
        grid = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
        acts = model.mean_action(grid)[:, 0]
        stds = model.action_std(grid)[:, 0]
        print(
            f"  {variant:21s} return {ret:.3f}  alpha {model.alpha_:.4f}"
            f"  a(-1) {acts[0]:+.3f} a(0) {acts[2]:+.3f} a(1) {acts[4]:+.3f}"
            f"  std {stds.mean():.3f}  updates {model.updates_}"
        )
        assert ret > heuristic - 0.75, (variant, ret, heuristic)
        assert ret > zero + 5.0, (variant, ret)
        assert acts[0] > 0.3 and acts[4] < -0.3, (variant, acts)
        assert abs(acts[2]) < 0.35, (variant, acts)
        assert np.all(stds > 0.01) and np.all(stds < 3.0)
        assert np.all(np.isfinite(model.q_values(grid, np.zeros((5, 1)))))

    assert not models["sac"].twin
    assert models["twin_q"].twin
    assert models["automatic_temperature"].auto_alpha
    assert models["sac"].alpha_ == 0.2
    assert 0.0 < models["automatic_temperature"].alpha_ < 0.5

    print("== discrete variant ==")
    fork = Fork()
    exact = _optimal_fork_values(0.9)
    discrete = SAC(
        variant="sac_discrete",
        gamma=0.9,
        lr=0.003,
        alpha=0.2,
        hidden=32,
        batch_size=64,
        buffer_size=5000,
        warmup=200,
        steps=3000,
        tau=0.005,
        seed=0,
    ).fit(fork)
    probs = discrete.policy([0, 1])
    logits = np.log(probs + 1e-12)
    policy_values = _evaluate_discrete(logits, fork, 0.9)
    policy_error = float(np.max(np.abs(policy_values - exact[:2])))
    print(
        f"  sac_discrete pi(right|0) {probs[0, 1]:.3f}"
        f"  pi(left|1) {probs[1, 0]:.3f}  policy error {policy_error:.4f}"
    )
    assert int(probs[0].argmax()) == 1 and int(probs[1].argmax()) == 0
    assert policy_error < 0.15
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert probs.min() > 0.0

    # --- exact gradient checks ---------------------------------------- #
    mean = np.array([[0.3], [-0.8], [1.2]])
    logstd = np.array([[-0.4], [0.2], [-1.0]])
    noise = np.array([[0.7], [-1.1], [0.3]])
    dq = np.array([[1.3], [-0.6], [2.0]])
    alpha = 0.5
    dmean, dlogstd = _actor_head_gradients(mean, logstd, noise, alpha, dq)

    def head_loss(m, ls):
        pre = m + np.exp(ls) * noise
        return np.sum(alpha * _squashed_logp(pre, m, ls) - dq * np.tanh(pre))

    eps = 1e-6
    fd_mean = (head_loss(mean + eps, logstd) - head_loss(mean - eps, logstd)) / (
        2 * eps
    )
    fd_logstd = (head_loss(mean, logstd + eps) - head_loss(mean, logstd - eps)) / (
        2 * eps
    )
    assert np.allclose(dmean.sum(axis=0), fd_mean, atol=1e-4)
    assert np.allclose(dlogstd.sum(axis=0), fd_logstd, atol=1e-4)

    centred = _squashed_logp(mean, mean, logstd)
    expected = (
        -logstd
        - 0.5 * np.log(2.0 * np.pi)
        - np.log(1.0 - np.tanh(mean) ** 2 + 1e-6)
    )
    assert np.allclose(centred, expected)

    rng = np.random.default_rng(3)
    logits = rng.normal(size=(4, 3))
    probs = _softmax(logits)
    qvals = rng.normal(size=(4, 3))
    grad = _discrete_actor_gradient(probs, qvals, 0.4)
    fd = np.zeros_like(logits)
    for a in range(3):
        plus = logits.copy()
        plus[:, a] += eps
        minus = logits.copy()
        minus[:, a] -= eps

        def dloss(z):
            p = _softmax(z)
            return np.sum(p * (0.4 * np.log(p + 1e-12) - qvals), axis=1)

        fd[:, a] = (dloss(plus) - dloss(minus)) / (2 * eps)
    assert np.allclose(grad, fd, atol=1e-5)

    assert np.array_equal(
        _combine_q(np.array([1.0, 5.0]), np.array([3.0, 2.0]), twin=True),
        np.array([1.0, 2.0]),
    )
    assert np.array_equal(
        _combine_q(np.array([1.0, 5.0]), np.array([3.0, 2.0]), twin=False),
        np.array([1.0, 5.0]),
    )

    # --- determinism ---------------------------------------------------- #
    small = {**common, "steps": 700, "warmup": 200}
    first = SAC(variant="twin_q", alpha=0.2, **small).fit(PointMass(seed=0))
    again = SAC(variant="twin_q", alpha=0.2, **small).fit(PointMass(seed=0))
    grid = np.array([[-1.0], [0.0], [1.0]])
    assert np.array_equal(first.mean_action(grid), again.mean_action(grid))
    assert np.array_equal(
        first.q_values(grid, np.zeros((3, 1))), again.q_values(grid, np.zeros((3, 1)))
    )
    different = SAC(variant="twin_q", alpha=0.2, **{**small, "seed": 1}).fit(
        PointMass(seed=0)
    )
    assert not np.array_equal(
        different.mean_action(grid), first.mean_action(grid)
    )

    refused = 0
    bad_calls = [
        lambda: SAC(variant="soft_actor_critic"),
        lambda: SAC(gamma=1.0),
        lambda: SAC(lr=0.0),
        lambda: SAC(alpha=0.0),
        lambda: SAC(alpha=-0.1),
        lambda: SAC(hidden=0),
        lambda: SAC(batch_size=0),
        lambda: SAC(buffer_size=0),
        lambda: SAC(warmup=0),
        lambda: SAC(steps=0),
        lambda: SAC(tau=0.0),
        lambda: SAC(tau=1.5),
        lambda: SAC(logstd_min=2.0, logstd_max=-2.0),
        lambda: SAC(seed=-1),
        lambda: SAC().fit(object()),
        lambda: SAC(variant="sac_discrete").fit(PointMass()),
        lambda: SAC(variant="sac").fit(Fork()),
        lambda: SAC().mean_action(np.array([[0.0]])),
        lambda: models["sac"].policy([0]),
        lambda: models["sac"].mean_action(np.array([[0.0, 1.0]])),
        lambda: models["sac"].q_values(np.array([[0.0]])),
        lambda: discrete.mean_action([0]),
        lambda: discrete.q_values([9]),
        lambda: discrete.q_values([0.5]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  all continuous variants settle the mass near the origin: True")
    print("  squashed-Gaussian head gradients match finite differences: True")
    print("  discrete actor gradient matches finite differences: True")
    print("  twin critics take the pointwise minimum: True")
    print("  discrete SAC chooses the optimal fork actions: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("sac demo passed")


if __name__ == "__main__":
    main()
