"""TD3 — twin critics, delayed updates and target policy smoothing.

Chapter:   18-reinforcement-learning
Companion: td3.md
Tier 2 · 4 variants: td3, twin_critic, delayed_update, target_policy_smoothing
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("td3", "twin_critic", "delayed_update", "target_policy_smoothing")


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


def _soft_update_array(
    target: np.ndarray, online: np.ndarray, tau: float
) -> np.ndarray:
    """One Polyak averaging step for a single parameter array."""
    return (1.0 - tau) * target + tau * online


def _ou_update(
    state: float,
    noise: float,
    *,
    theta: float,
    sigma: float,
    dt: float,
    mean: float = 0.0,
) -> float:
    """One Euler step of an Ornstein-Uhlenbeck process with a given draw."""
    return float(
        state + theta * (mean - state) * dt + sigma * np.sqrt(dt) * noise
    )


def _smooth_target_action(
    action: np.ndarray, noise: np.ndarray, clip: float
) -> np.ndarray:
    """Smoothed target action: add clipped noise, then clip to [-1, 1]."""
    smoothed = action + np.clip(noise, -clip, clip)
    return np.clip(smoothed, -1.0, 1.0)


def _deterministic_actor_gradient(
    dq_da: np.ndarray, action: np.ndarray
) -> np.ndarray:
    """Gradient of `-Q(s, tanh(u))` with respect to the pre-tanh output `u`."""
    return -dq_da * (1.0 - action**2)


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


class TD3:
    """Twin delayed DDPG with clipped double Q-learning and target networks.

    Parameters
    ----------
    variant : one of VARIANTS
        `td3` combines twin critics, delayed actor updates and target policy
        smoothing. `twin_critic` adds only the twin critics (actor updated
        every step). `delayed_update` adds only the delay (one critic).
        `target_policy_smoothing` adds only the smoothing (one critic). All
        variants explore with Gaussian noise.
    gamma : float, default 0.95
        Discount factor in [0, 1).
    lr : float, default 0.003
        Adam step size for the actor and the critic.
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
    noise_std : float, default 0.1
        Standard deviation of the Gaussian exploration noise.
    ou_theta, ou_sigma, ou_dt : float, default 0.15, 0.2, 1.0
        Ornstein-Uhlenbeck mean-reversion rate, volatility and step size.
    smooth_noise, smooth_clip : float, default 0.2, 0.5
        Standard deviation and clipping bound for target smoothing.
    seed : int, default 0
        Seed for initialisation, replay and exploration.
    """

    def __init__(
        self,
        variant: str = "td3",
        *,
        gamma: float = 0.95,
        lr: float = 0.003,
        hidden: int = 32,
        batch_size: int = 64,
        buffer_size: int = 5000,
        warmup: int = 500,
        steps: int = 3000,
        tau: float = 0.005,
        noise_std: float = 0.1,
        ou_theta: float = 0.15,
        ou_sigma: float = 0.2,
        ou_dt: float = 1.0,
        smooth_noise: float = 0.2,
        smooth_clip: float = 0.5,
        policy_delay: int = 2,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.lr = _positive_float(lr, "lr")
        self.hidden = _positive_int(hidden, "hidden")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.buffer_size = _positive_int(buffer_size, "buffer_size")
        self.warmup = _positive_int(warmup, "warmup")
        self.steps = _positive_int(steps, "steps")
        self.tau = _positive_float(tau, "tau")
        if self.tau > 1.0:
            raise ValueError("tau must lie in (0, 1]")
        self.noise_std = _positive_float(noise_std, "noise_std")
        self.ou_theta = _positive_float(ou_theta, "ou_theta")
        self.ou_sigma = _positive_float(ou_sigma, "ou_sigma")
        self.ou_dt = _positive_float(ou_dt, "ou_dt")
        self.smooth_noise = _positive_float(smooth_noise, "smooth_noise")
        self.smooth_clip = _positive_float(smooth_clip, "smooth_clip")
        self.policy_delay = _positive_int(policy_delay, "policy_delay")
        self.seed = _seed(seed)
        self.twin = variant in ("td3", "twin_critic")
        self.delayed = variant in ("td3", "delayed_update")
        self.smoothing = variant in ("td3", "target_policy_smoothing")
        self.obs_dim_: int = 0
        self.actor_: dict[str, np.ndarray] | None = None
        self.critic_: dict[str, np.ndarray] | None = None
        self.critic2_: dict[str, np.ndarray] | None = None
        self.updates_: int = 0
        self.actor_updates_: int = 0
        self.transitions_: int = 0
        self.noise_state_: float = 0.0

    def fit(self, env: PointMass) -> TD3:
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
        self.obs_dim_ = obs_dim
        rng = np.random.default_rng(self.seed)
        actor = _mlp_init(rng, obs_dim, 1, self.hidden)
        critics = [
            _mlp_init(rng, obs_dim + 1, 1, self.hidden) for _ in range(2)
        ]
        target_actor = {key: value.copy() for key, value in actor.items()}
        target_critics = [
            {key: value.copy() for key, value in critic.items()}
            for critic in critics
        ]
        actor_opt = _Adam(actor, self.lr)
        critic_opts = [_Adam(critic, self.lr) for critic in critics]
        replay = _Replay(self.buffer_size, obs_dim, rng)
        self.updates_ = 0
        self.actor_updates_ = 0
        self.transitions_ = 0
        noise_state = 0.0
        obs = self._env_obs(env.reset(), obs_dim)
        for _ in range(self.steps):
            if replay.size < self.warmup:
                action = float(rng.uniform(-1.0, 1.0))
            else:
                action = float(self._mean_action(actor, obs.reshape(1, -1))[0, 0])
                if self.variant == "ou_noise":
                    noise_state = _ou_update(
                        noise_state,
                        float(rng.standard_normal()),
                        theta=self.ou_theta,
                        sigma=self.ou_sigma,
                        dt=self.ou_dt,
                    )
                    action += noise_state
                else:
                    action += self.noise_std * float(rng.standard_normal())
                action = float(np.clip(action, -1.0, 1.0))
            next_obs, reward, done = env.step(action)
            next_obs = self._env_obs(next_obs, obs_dim)
            reward = _finite_float(reward, "env reward")
            done = bool(done)
            replay.add(obs, action, reward, next_obs, done)
            self.transitions_ += 1
            if done:
                noise_state = 0.0
                obs = self._env_obs(env.reset(), obs_dim)
            else:
                obs = next_obs
            if replay.size >= self.warmup:
                batch = replay.sample(self.batch_size)
                self._update(
                    batch,
                    actor,
                    critics,
                    target_actor,
                    target_critics,
                    actor_opt,
                    critic_opts,
                    rng,
                )
        self.actor_ = actor
        self.critic_ = critics[0]
        self.critic2_ = critics[1] if self.twin else None
        self.noise_state_ = noise_state
        return self

    @staticmethod
    def _env_obs(value, obs_dim: int) -> np.ndarray:
        array = np.asarray(value, dtype=float).reshape(-1)
        if array.shape != (obs_dim,) or not np.all(np.isfinite(array)):
            raise ValueError("env observations must be finite vectors of obs_dim")
        return array

    def _mean_action(self, params, obs: np.ndarray) -> np.ndarray:
        out, _ = _mlp_forward(params, obs)
        return np.tanh(out)

    def _update(
        self, batch, actor, critics, target_actor, target_critics,
        actor_opt, critic_opts, rng,
    ) -> None:
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]
        count = len(obs)
        next_action = self._mean_action(target_actor, next_obs)
        if self.smoothing:
            noise = rng.normal(0.0, self.smooth_noise, next_action.shape)
            next_action = _smooth_target_action(next_action, noise, self.smooth_clip)
        target_inputs = np.concatenate([next_obs, next_action], axis=1)
        target_values = []
        for index in range(2 if self.twin else 1):
            out, _ = _mlp_forward(target_critics[index], target_inputs)
            target_values.append(out[:, 0])
        next_q = (
            np.minimum(target_values[0], target_values[1])
            if self.twin
            else target_values[0]
        )
        target = rewards + self.gamma * (~dones) * next_q
        inputs = np.concatenate([obs, actions.reshape(-1, 1)], axis=1)
        for index in range(2 if self.twin else 1):
            value, cache = _mlp_forward(critics[index], inputs)
            dout = (2.0 * (value[:, 0] - target) / count).reshape(-1, 1)
            grads, _ = _mlp_backward(critics[index], cache, dout)
            critic_opts[index].step(critics[index], grads)
        self.updates_ += 1
        if self.delayed and self.updates_ % self.policy_delay != 0:
            for index in range(2 if self.twin else 1):
                for key in target_critics[index]:
                    target_critics[index][key] = _soft_update_array(
                        target_critics[index][key], critics[index][key], self.tau
                    )
            return
        pre, actor_cache = _mlp_forward(actor, obs)
        action = np.tanh(pre)
        critic_inputs = np.concatenate([obs, action], axis=1)
        if self.twin:
            values = []
            caches = []
            for index in range(2):
                value, qcache = _mlp_forward(critics[index], critic_inputs)
                values.append(value[:, 0])
                caches.append(qcache)
            chosen = values[0] <= values[1]
            dq_da = np.zeros(count)
            for index in range(2):
                mask = chosen if index == 0 else ~chosen
                dout = mask.astype(float).reshape(-1, 1)
                _, dinputs = _mlp_backward(critics[index], caches[index], dout)
                dq_da = np.where(mask, dinputs[:, -1], dq_da)
        else:
            _, cache0 = _mlp_forward(critics[0], critic_inputs)
            _, dinputs = _mlp_backward(critics[0], cache0, np.ones((count, 1)))
            dq_da = dinputs[:, -1]
        dout = _deterministic_actor_gradient(dq_da.reshape(-1, 1), action) / count
        grads, _ = _mlp_backward(actor, actor_cache, dout)
        actor_opt.step(actor, grads)
        self.actor_updates_ += 1
        for key in target_actor:
            target_actor[key] = _soft_update_array(
                target_actor[key], actor[key], self.tau
            )
        for index in range(2 if self.twin else 1):
            for key in target_critics[index]:
                target_critics[index][key] = _soft_update_array(
                    target_critics[index][key], critics[index][key], self.tau
                )

    def _check_obs(self, observations) -> np.ndarray:
        if self.actor_ is None:
            raise RuntimeError("call fit before reading the model")
        array = np.asarray(observations, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != self.obs_dim_:
            raise ValueError("observations must have shape (n, obs_dim)")
        if not np.all(np.isfinite(array)):
            raise ValueError("observations must be finite")
        return array

    def mean_action(self, observations) -> np.ndarray:
        """Return the deterministic tanh actions for the observations."""
        obs = self._check_obs(observations)
        return self._mean_action(self.actor_, obs)

    def q_values(self, observations, actions) -> np.ndarray:
        """Return critic values for the given observations and actions."""
        obs = self._check_obs(observations)
        acts = np.asarray(actions, dtype=float)
        if acts.ndim == 1:
            acts = acts.reshape(-1, 1)
        if acts.shape != (len(obs), 1) or not np.all(np.isfinite(acts)):
            raise ValueError("actions must have shape (n, 1)")
        inputs = np.concatenate([obs, acts], axis=1)
        out, _ = _mlp_forward(self.critic_, inputs)
        if self.critic2_ is None:
            return out[:, 0]
        other, _ = _mlp_forward(self.critic2_, inputs)
        return np.minimum(out[:, 0], other[:, 0])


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


def main() -> None:
    starts = np.linspace(-1.5, 1.5, 13)
    heuristic = _rollout(lambda x: float(np.clip(-2.0 * x, -1.0, 1.0)), starts)
    zero = _rollout(lambda x: 0.0, starts)
    print("== point mass ==")
    print("  position in [-2, 2], action in [-1, 1], 25-step episodes")
    print(f"  greedy heuristic return {heuristic:.3f}, zero policy {zero:.3f}")

    common = {
        "gamma": 0.95,
        "lr": 0.003,
        "hidden": 32,
        "batch_size": 64,
        "buffer_size": 5000,
        "warmup": 500,
        "steps": 3000,
        "tau": 0.005,
        "seed": 0,
    }
    print("== variants ==")
    models = {}
    for variant in VARIANTS:
        model = TD3(variant=variant, **common).fit(PointMass(seed=0))
        models[variant] = model
        def act_at(x, m=model):
            return float(m.mean_action(np.array([[x]]))[0, 0])

        ret = _rollout(act_at, starts)
        grid = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
        acts = model.mean_action(grid)[:, 0]
        print(
            f"  {variant:24s} return {ret:.3f}"
            f"  a(-1) {acts[0]:+.3f} a(0) {acts[2]:+.3f} a(1) {acts[4]:+.3f}"
            f"  critic updates {model.updates_} actor updates {model.actor_updates_}"
        )
        assert ret > heuristic - 0.9, (variant, ret, heuristic)
        assert ret > zero + 5.0, (variant, ret)
        assert acts[0] > 0.3 and acts[4] < -0.3, (variant, acts)
        assert abs(acts[2]) < 0.4, (variant, acts)
        assert np.all(np.abs(acts) <= 1.0)
        assert np.all(np.isfinite(model.q_values(grid, np.zeros((5, 1)))))

    assert models["td3"].twin and models["td3"].delayed and models["td3"].smoothing
    assert models["twin_critic"].twin and not models["twin_critic"].delayed
    assert models["delayed_update"].delayed and not models["delayed_update"].twin
    assert models["target_policy_smoothing"].smoothing
    assert not models["target_policy_smoothing"].twin
    for name in ("td3", "delayed_update"):
        expected = models[name].updates_ // common.get("policy_delay", 2)
        assert models[name].actor_updates_ == expected, name
    for name in ("twin_critic",):
        assert models[name].actor_updates_ == models[name].updates_

    state = 1.7
    for _ in range(10):
        state = _ou_update(state, 0.0, theta=0.15, sigma=0.2, dt=1.0)
    assert np.isclose(state, 1.7 * 0.85**10)
    assert np.isclose(
        _ou_update(0.0, 2.0, theta=0.15, sigma=0.2, dt=0.25),
        0.2 * 0.5 * 2.0,
    )
    smoothed = _smooth_target_action(
        np.array([[0.9], [-0.9], [0.0]]),
        np.array([[1.0], [-1.0], [0.1]]),
        0.5,
    )
    assert np.allclose(smoothed.ravel(), [1.0, -1.0, 0.1])
    assert np.allclose(_soft_update_array(np.array([2.0]), np.array([5.0]), 0.0), [2.0])
    assert np.allclose(_soft_update_array(np.array([2.0]), np.array([5.0]), 1.0), [5.0])

    pre = np.array([[0.4], [-0.7], [1.3]])
    eps = 1e-6

    def loss(u):
        a = np.tanh(u)
        return np.sum(-(2.0 * a - 0.5 * a**2))

    action = np.tanh(pre)
    analytic = _deterministic_actor_gradient(2.0 - action, action)
    fd = np.empty_like(pre)
    for index in range(len(pre)):
        plus = pre.copy()
        plus[index, 0] += eps
        minus = pre.copy()
        minus[index, 0] -= eps
        fd[index, 0] = (loss(plus) - loss(minus)) / (2 * eps)
    assert np.allclose(analytic, fd, atol=1e-5)

    small = {**common, "steps": 700, "warmup": 200}
    first = TD3(variant="td3", **small).fit(PointMass(seed=0))
    again = TD3(variant="td3", **small).fit(PointMass(seed=0))
    grid = np.array([[-1.0], [0.0], [1.0]])
    assert np.array_equal(first.mean_action(grid), again.mean_action(grid))
    different = TD3(variant="td3", **{**small, "seed": 1}).fit(PointMass(seed=0))
    assert not np.array_equal(different.mean_action(grid), first.mean_action(grid))

    refused = 0
    bad_calls = [
        lambda: TD3(variant="sac"),
        lambda: TD3(gamma=1.0),
        lambda: TD3(lr=0.0),
        lambda: TD3(hidden=0),
        lambda: TD3(batch_size=0),
        lambda: TD3(buffer_size=0),
        lambda: TD3(warmup=0),
        lambda: TD3(steps=0),
        lambda: TD3(tau=0.0),
        lambda: TD3(tau=1.5),
        lambda: TD3(noise_std=0.0),
        lambda: TD3(ou_theta=0.0),
        lambda: TD3(ou_sigma=0.0),
        lambda: TD3(ou_dt=0.0),
        lambda: TD3(smooth_noise=0.0),
        lambda: TD3(smooth_clip=0.0),
        lambda: TD3(policy_delay=0),
        lambda: TD3(seed=-1),
        lambda: TD3().fit(object()),
        lambda: TD3().mean_action(np.array([[0.0]])),
        lambda: models["td3"].mean_action(np.array([[0.0, 1.0]])),
        lambda: models["td3"].q_values(np.array([[0.0]]), np.array([[0.0], [1.0]])),
        lambda: PointMass(seed=0).step(float("inf")),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  all four variants settle the mass near the origin: True")
    print("  delayed variants update the actor every second critic step: True")
    print("  OU update decays geometrically without noise: True")
    print("  target smoothing clips noise then action: True")
    print("  deterministic actor gradient matches finite differences: True")
    print("  soft update interpolates at tau=0 and follows at tau=1: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("td3 demo passed")


if __name__ == "__main__":
    main()
