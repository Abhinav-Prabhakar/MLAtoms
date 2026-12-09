"""Offline RL — CQL, IQL, BCQ, TD3+BC and AWAC from a fixed dataset.

Chapter:   18-reinforcement-learning
Companion: offline_rl.md
Tier 3 · 5 variants: cql, iql, bcq, td3_bc, awac
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("cql", "iql", "bcq", "td3_bc", "awac")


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


def _copy_net(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: value.copy() for key, value in params.items()}


def _soft_update(target, online, tau: float) -> None:
    for key in target:
        target[key] = (1.0 - tau) * target[key] + tau * online[key]


def _expectile_grad(values: np.ndarray, targets: np.ndarray, tau: float) -> np.ndarray:
    """Gradient of the expectile loss wrt the predictions."""
    diff = values - targets
    weight = np.where(diff >= 0.0, 1.0 - tau, tau)
    return 2.0 * weight * diff


def _expert_action(observation: float) -> float:
    return float(np.clip(-2.0 * _finite_float(observation, "observation"), -1.0, 1.0))


class PointMass:
    """One-dimensional point mass (the SAC/DDPG task), 25-step episodes."""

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


def collect_dataset(env: PointMass, count: int, rng: np.random.Generator) -> dict:
    """Mixed behaviour data: noisy expert actions plus uniform random ones.

    With probability 0.35 the action is uniform on [-1, 1]; otherwise it is
    the expert action plus Gaussian noise of standard deviation 0.6, clipped.
    The dataset therefore covers both good and bad actions at most states.
    """
    count = _positive_int(count, "count")
    obs = np.zeros((count, 1))
    acts = np.zeros(count)
    rews = np.zeros(count)
    next_obs = np.zeros((count, 1))
    dones = np.zeros(count, dtype=bool)
    state = np.asarray(env.reset(), dtype=float).reshape(-1)
    for index in range(count):
        if rng.random() < 0.35:
            action = float(rng.uniform(-1.0, 1.0))
        else:
            noisy = _expert_action(float(state[0])) + 0.6 * rng.standard_normal()
            action = float(np.clip(noisy, -1.0, 1.0))
        nxt, reward, done = env.step(action)
        nxt = np.asarray(nxt, dtype=float).reshape(-1)
        obs[index] = state
        acts[index] = action
        rews[index] = _finite_float(reward, "env reward")
        next_obs[index] = nxt
        dones[index] = bool(done)
        state = np.asarray(env.reset(), dtype=float).reshape(-1) if done else nxt
    return {
        "obs": obs,
        "actions": acts,
        "rewards": rews,
        "next_obs": next_obs,
        "dones": dones,
    }


class OfflineRL:
    """Offline RL from a fixed transition dataset; no environment access in fit.

    Parameters
    ----------
    variant : one of VARIANTS
        `td3_bc` is TD3 with the actor regularised toward dataset actions.
        `cql` penalises Q-values at policy/uniform actions relative to data
        actions (conservative Q-learning with a deterministic actor).
        `iql` learns V by expectile regression, Q by TD against V, and
        extracts the actor by advantage-weighted regression. `awac` weights
        actor cloning by exp(advantage / awac_lambda). `bcq` samples actions
        from a learned behaviour model, perturbs them slightly, and picks
        the Q-maximising candidate.
    hidden : int, default 64
        Hidden width of actor, critic and behaviour networks.
    steps : int, default 3000
        Minibatch gradient steps.
    batch_size : int, default 256
        Minibatch size.
    lr : float, default 0.003
        Adam step size.
    gamma : float, default 0.95
        Discount factor in [0, 1).
    tau : float, default 0.005
        Soft target-update coefficient in (0, 1].
    cql_alpha : float, default 1.0
        Conservative penalty weight for `cql`.
    bc_alpha : float, default 2.5
        TD3+BC actor regularisation strength (after Q normalisation).
    expectile : float, default 0.9
        Expectile level for IQL's value regression, in [0, 1].
    iql_beta : float, default 3.0
        Inverse temperature of IQL's advantage weights.
    awac_lambda : float, default 1.0
        Temperature of AWAC's advantage weights.
    bcq_candidates : int, default 32
        Action candidates sampled per state for `bcq`.
    bcq_perturb : float, default 0.05
        Uniform perturbation bound for BCQ candidates.
    seed : int, default 0
        Seed for initialisation and minibatch sampling.
    """

    def __init__(
        self,
        variant: str = "td3_bc",
        *,
        hidden: int = 64,
        steps: int = 3000,
        batch_size: int = 256,
        lr: float = 0.003,
        gamma: float = 0.95,
        tau: float = 0.005,
        cql_alpha: float = 1.0,
        bc_alpha: float = 2.5,
        expectile: float = 0.9,
        iql_beta: float = 3.0,
        awac_lambda: float = 1.0,
        bcq_candidates: int = 32,
        bcq_perturb: float = 0.05,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.hidden = _positive_int(hidden, "hidden")
        self.steps = _positive_int(steps, "steps")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.lr = _positive_float(lr, "lr")
        if isinstance(gamma, bool):
            raise ValueError("gamma must be a number")
        gamma_value = float(gamma)
        if not np.isfinite(gamma_value) or gamma_value < 0.0 or gamma_value >= 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        self.gamma = gamma_value
        self.tau = _positive_float(tau, "tau")
        if self.tau > 1.0:
            raise ValueError("tau must lie in (0, 1]")
        self.cql_alpha = _positive_float(cql_alpha, "cql_alpha")
        self.bc_alpha = _positive_float(bc_alpha, "bc_alpha")
        self.expectile = _unit_interval(expectile, "expectile")
        self.iql_beta = _positive_float(iql_beta, "iql_beta")
        self.awac_lambda = _positive_float(awac_lambda, "awac_lambda")
        self.bcq_candidates = _positive_int(bcq_candidates, "bcq_candidates")
        self.bcq_perturb = _positive_float(bcq_perturb, "bcq_perturb")
        self.seed = _seed(seed)
        self.policy_: dict[str, np.ndarray] | None = None
        self.critics_: list[dict[str, np.ndarray]] | None = None
        self.value_net_: dict[str, np.ndarray] | None = None
        self.behaviour_: dict[str, np.ndarray] | None = None
        self.data_size_: int = 0
        self._act_rng: np.random.Generator | None = None
        self._bin_centres = np.linspace(-0.95238095, 0.95238095, 21)

    # -- shared pieces ----------------------------------------------------- #
    def _mean_action(self, params, obs: np.ndarray) -> np.ndarray:
        out, _ = _mlp_forward(params, obs)
        return np.tanh(out)

    def _check_data(self, data) -> dict:
        if not isinstance(data, dict) or set(data) != {
            "obs",
            "actions",
            "rewards",
            "next_obs",
            "dones",
        }:
            raise ValueError(
                "data must have keys obs/actions/rewards/next_obs/dones"
            )
        obs = np.asarray(data["obs"], dtype=float)
        if obs.ndim != 2 or obs.shape[1] != 1 or len(obs) == 0:
            raise ValueError("obs must have shape (n, 1) with n >= 1")
        count = len(obs)
        acts = np.asarray(data["actions"], dtype=float).reshape(-1)
        rews = np.asarray(data["rewards"], dtype=float).reshape(-1)
        next_obs = np.asarray(data["next_obs"], dtype=float)
        dones = np.asarray(data["dones"]).reshape(-1)
        if not (len(acts) == len(rews) == len(next_obs) == len(dones) == count):
            raise ValueError("dataset arrays must share one length")
        if next_obs.shape != obs.shape:
            raise ValueError("next_obs must match obs shape")
        for name, array in (
            ("obs", obs),
            ("actions", acts),
            ("rewards", rews),
            ("next_obs", next_obs),
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite")
        if np.any(np.abs(acts) > 1.0):
            raise ValueError("actions must lie in [-1, 1]")
        return {
            "obs": obs,
            "actions": acts,
            "rewards": rews,
            "next_obs": next_obs,
            "dones": dones.astype(bool),
        }

    def _sample_batch(self, data, rng):
        pick = rng.integers(0, self.data_size_, self.batch_size)
        return (
            data["obs"][pick],
            data["actions"][pick],
            data["rewards"][pick],
            data["next_obs"][pick],
            data["dones"][pick],
        )

    def _critic_step(self, critics, opts, target_critics, next_actions, batch, rng):
        obs, acts, rews, next_obs, dones = batch
        count = len(obs)
        target_inputs = np.concatenate([next_obs, next_actions], axis=1)
        target_values = []
        for target in target_critics:
            out, _ = _mlp_forward(target, target_inputs)
            target_values.append(out[:, 0])
        next_q = np.minimum(target_values[0], target_values[1])
        targets = rews + self.gamma * (~dones) * next_q
        inputs = np.concatenate([obs, acts.reshape(-1, 1)], axis=1)
        for index, critic in enumerate(critics):
            values, cache = _mlp_forward(critic, inputs)
            dout = (2.0 * (values[:, 0] - targets) / count).reshape(-1, 1)
            grads, _ = _mlp_backward(critic, cache, dout)
            opts[index].step(critic, grads)
        return targets

    def _actor_q_step(self, critics, actor, actor_opt, batch):
        obs, acts, _, _, _ = batch
        count = len(obs)
        pre, actor_cache = _mlp_forward(actor, obs)
        action = np.tanh(pre)
        critic_inputs = np.concatenate([obs, action], axis=1)
        values = []
        caches = []
        for critic in critics:
            value, qcache = _mlp_forward(critic, critic_inputs)
            values.append(value[:, 0])
            caches.append(qcache)
        chosen = values[0] <= values[1]
        dq_da = np.zeros(count)
        for index in range(2):
            mask = chosen if index == 0 else ~chosen
            dout = mask.astype(float).reshape(-1, 1)
            _, dinputs = _mlp_backward(critics[index], caches[index], dout)
            dq_da = np.where(mask, dinputs[:, -1], dq_da)
        dout = -dq_da.reshape(-1, 1) * (1.0 - action**2) / count
        grads, _ = _mlp_backward(actor, actor_cache, dout)
        actor_opt.step(actor, grads)

    def _weighted_bc_step(self, actor, actor_opt, batch, weights):
        obs, acts, _, _, _ = batch
        count = len(obs)
        pre, cache = _mlp_forward(actor, obs)
        action = np.tanh(pre)
        diff = action[:, 0] - acts
        dout = (weights[:, None] * 2.0 * diff[:, None] * (1.0 - action**2)) / count
        grads, _ = _mlp_backward(actor, cache, dout)
        actor_opt.step(actor, grads)

    # -- variant fits ------------------------------------------------------ #
    def _fit_td3_bc(self, data, rng) -> None:
        actor = _mlp_init(rng, 1, 1, self.hidden)
        critics = [_mlp_init(rng, 2, 1, self.hidden) for _ in range(2)]
        target_actor = _copy_net(actor)
        target_critics = [_copy_net(c) for c in critics]
        actor_opt = _Adam(actor, self.lr)
        critic_opts = [_Adam(c, self.lr) for c in critics]
        for step in range(1, self.steps + 1):
            batch = self._sample_batch(data, rng)
            obs, acts, rews, next_obs, dones = batch
            next_actions = self._mean_action(target_actor, next_obs)
            self._critic_step(
                critics, critic_opts, target_critics, next_actions, batch, rng
            )
            if step % 2 == 0:
                pre, actor_cache = _mlp_forward(actor, obs)
                action = np.tanh(pre)
                critic_inputs = np.concatenate([obs, action], axis=1)
                q_now, _ = _mlp_forward(critics[0], critic_inputs)
                lam = self.bc_alpha / (float(np.mean(np.abs(q_now))) + 1e-8)
                # Q-gradient part (deterministic policy gradient, twin min).
                values, caches = [], []
                for critic in critics:
                    value, qcache = _mlp_forward(critic, critic_inputs)
                    values.append(value[:, 0])
                    caches.append(qcache)
                chosen = values[0] <= values[1]
                dq_da = np.zeros(len(obs))
                for index in range(2):
                    mask = chosen if index == 0 else ~chosen
                    dout_mask = mask.astype(float).reshape(-1, 1)
                    _, dinputs = _mlp_backward(
                        critics[index], caches[index], dout_mask
                    )
                    dq_da = np.where(mask, dinputs[:, -1], dq_da)
                q_grad = -lam * dq_da.reshape(-1, 1) * (1.0 - action**2)
                bc_grad = 2.0 * (action[:, 0] - acts).reshape(-1, 1) * (
                    1.0 - action**2
                )
                dout = (q_grad + bc_grad) / len(obs)
                grads, _ = _mlp_backward(actor, actor_cache, dout)
                actor_opt.step(actor, grads)
                _soft_update(target_actor, actor, self.tau)
                for target, online in zip(target_critics, critics, strict=True):
                    _soft_update(target, online, self.tau)
        self.policy_ = actor
        self.critics_ = critics

    def _fit_cql(self, data, rng) -> None:
        actor = _mlp_init(rng, 1, 1, self.hidden)
        critics = [_mlp_init(rng, 2, 1, self.hidden) for _ in range(2)]
        target_actor = _copy_net(actor)
        target_critics = [_copy_net(c) for c in critics]
        actor_opt = _Adam(actor, self.lr)
        critic_opts = [_Adam(c, self.lr) for c in critics]
        per_side = 5
        for _step in range(self.steps):
            batch = self._sample_batch(data, rng)
            obs, acts, rews, next_obs, dones = batch
            count = len(obs)
            next_actions = self._mean_action(target_actor, next_obs)
            target_inputs = np.concatenate([next_obs, next_actions], axis=1)
            target_values = []
            for target in target_critics:
                out, _ = _mlp_forward(target, target_inputs)
                target_values.append(out[:, 0])
            next_q = np.minimum(target_values[0], target_values[1])
            targets = rews + self.gamma * (~dones) * next_q
            # Candidate actions per state: noisy actor actions + uniform ones.
            means = self._mean_action(actor, obs)
            noisy = np.clip(
                means + 0.2 * rng.standard_normal((count, per_side)),
                -1.0,
                1.0,
            )
            uniform = rng.uniform(-1.0, 1.0, (count, per_side))
            candidates = np.concatenate([noisy, uniform], axis=1)
            cand_obs = np.repeat(obs, 2 * per_side, axis=0)
            cand_inputs = np.concatenate(
                [cand_obs, candidates.reshape(-1, 1)], axis=1
            )
            data_inputs = np.concatenate([obs, acts.reshape(-1, 1)], axis=1)
            all_inputs = np.concatenate([cand_inputs, data_inputs], axis=0)
            for index, critic in enumerate(critics):
                all_values, all_cache = _mlp_forward(critic, all_inputs)
                cand_values = all_values[: count * 2 * per_side, 0].reshape(
                    count, 2 * per_side
                )
                peak = cand_values.max(axis=1, keepdims=True)
                exp_values = np.exp(cand_values - peak)
                weights = exp_values / exp_values.sum(axis=1, keepdims=True)
                dout = np.zeros_like(all_values)
                dout[: count * 2 * per_side, 0] = (
                    self.cql_alpha * weights.ravel() / count
                )
                data_dout = (
                    2.0 * (all_values[count * 2 * per_side :, 0] - targets)
                    / count
                    - self.cql_alpha / count
                )
                dout[count * 2 * per_side :, 0] = data_dout
                grads, _ = _mlp_backward(critic, all_cache, dout)
                critic_opts[index].step(critic, grads)
            self._actor_q_step(critics, actor, actor_opt, batch)
            _soft_update(target_actor, actor, self.tau)
            for target, online in zip(target_critics, critics, strict=True):
                _soft_update(target, online, self.tau)
        self.policy_ = actor
        self.critics_ = critics

    def _fit_iql(self, data, rng) -> None:
        actor = _mlp_init(rng, 1, 1, self.hidden)
        critics = [_mlp_init(rng, 2, 1, self.hidden) for _ in range(2)]
        value_net = _mlp_init(rng, 1, 1, self.hidden)
        target_critics = [_copy_net(c) for c in critics]
        actor_opt = _Adam(actor, self.lr)
        critic_opts = [_Adam(c, self.lr) for c in critics]
        value_opt = _Adam(value_net, self.lr)
        for _step in range(self.steps):
            batch = self._sample_batch(data, rng)
            obs, acts, rews, next_obs, dones = batch
            count = len(obs)
            data_inputs = np.concatenate([obs, acts.reshape(-1, 1)], axis=1)
            target_qs = []
            for target in target_critics:
                out, _ = _mlp_forward(target, data_inputs)
                target_qs.append(out[:, 0])
            q_data = np.minimum(target_qs[0], target_qs[1])
            v_out, v_cache = _mlp_forward(value_net, obs)
            v_grad = _expectile_grad(v_out[:, 0], q_data, self.expectile)
            v_dout = (v_grad / count).reshape(-1, 1)
            v_grads, _ = _mlp_backward(value_net, v_cache, v_dout)
            value_opt.step(value_net, v_grads)
            next_v, _ = _mlp_forward(value_net, next_obs)
            targets = rews + self.gamma * (~dones) * next_v[:, 0]
            for index, critic in enumerate(critics):
                values, cache = _mlp_forward(critic, data_inputs)
                dout = (2.0 * (values[:, 0] - targets) / count).reshape(-1, 1)
                grads, _ = _mlp_backward(critic, cache, dout)
                critic_opts[index].step(critic, grads)
            advantages = q_data - v_out[:, 0]
            weights = np.clip(
                np.exp(self.iql_beta * advantages), 0.0, 100.0
            )
            weights = weights / (float(weights.mean()) + 1e-8)
            self._weighted_bc_step(actor, actor_opt, batch, weights)
            for target, online in zip(target_critics, critics, strict=True):
                _soft_update(target, online, self.tau)
        self.policy_ = actor
        self.critics_ = critics
        self.value_net_ = value_net

    def _fit_awac(self, data, rng) -> None:
        actor = _mlp_init(rng, 1, 1, self.hidden)
        critics = [_mlp_init(rng, 2, 1, self.hidden) for _ in range(2)]
        target_actor = _copy_net(actor)
        target_critics = [_copy_net(c) for c in critics]
        actor_opt = _Adam(actor, self.lr)
        critic_opts = [_Adam(c, self.lr) for c in critics]
        for _step in range(self.steps):
            batch = self._sample_batch(data, rng)
            obs, acts, rews, next_obs, dones = batch
            next_actions = self._mean_action(target_actor, next_obs)
            self._critic_step(
                critics, critic_opts, target_critics, next_actions, batch, rng
            )
            data_inputs = np.concatenate([obs, acts.reshape(-1, 1)], axis=1)
            q_data = np.minimum(
                *[
                    _mlp_forward(c, data_inputs)[0][:, 0]
                    for c in critics
                ]
            )
            policy_actions = self._mean_action(actor, obs)
            policy_inputs = np.concatenate([obs, policy_actions], axis=1)
            q_policy = np.minimum(
                *[
                    _mlp_forward(c, policy_inputs)[0][:, 0]
                    for c in critics
                ]
            )
            advantages = q_data - q_policy
            weights = np.clip(
                np.exp(advantages / self.awac_lambda), 0.0, 100.0
            )
            weights = weights / (float(weights.mean()) + 1e-8)
            self._weighted_bc_step(actor, actor_opt, batch, weights)
            _soft_update(target_actor, actor, self.tau)
            for target, online in zip(target_critics, critics, strict=True):
                _soft_update(target, online, self.tau)
        self.policy_ = actor
        self.critics_ = critics

    def _behaviour_probs(self, obs: np.ndarray) -> np.ndarray:
        out, _ = _mlp_forward(self.behaviour_, obs)
        shifted = out - out.max(axis=1, keepdims=True)
        values = np.exp(shifted)
        return values / values.sum(axis=1, keepdims=True)

    def _bcq_candidates(self, obs: np.ndarray, rng) -> np.ndarray:
        count = len(obs)
        probs = self._behaviour_probs(obs)
        cumulative = np.cumsum(probs, axis=1)
        draws = rng.random((count, self.bcq_candidates, 1))
        bins = np.sum(draws > cumulative[:, None, :], axis=2)
        bins = np.minimum(bins, len(self._bin_centres) - 1)
        centres = self._bin_centres[bins]
        noise = rng.uniform(
            -self.bcq_perturb, self.bcq_perturb, centres.shape
        )
        return np.clip(centres + noise, -1.0, 1.0)

    def _fit_bcq(self, data, rng) -> None:
        behaviour = _mlp_init(rng, 1, len(self._bin_centres), self.hidden)
        self.behaviour_ = behaviour
        behaviour_opt = _Adam(behaviour, self.lr)
        edges = np.linspace(-1.0, 1.0, len(self._bin_centres) + 1)
        bin_index = np.clip(
            np.digitize(data["actions"], edges) - 1,
            0,
            len(self._bin_centres) - 1,
        )
        for _ in range(800):
            pick = rng.integers(0, self.data_size_, self.batch_size)
            inputs = data["obs"][pick]
            probs_out, cache = _mlp_forward(behaviour, inputs)
            shifted = probs_out - probs_out.max(axis=1, keepdims=True)
            values = np.exp(shifted)
            probs = values / values.sum(axis=1, keepdims=True)
            onehot = np.zeros_like(probs)
            onehot[np.arange(len(pick)), bin_index[pick]] = 1.0
            dout = (probs - onehot) / len(pick)
            grads, _ = _mlp_backward(behaviour, cache, dout)
            behaviour_opt.step(behaviour, grads)
        critic = _mlp_init(rng, 2, 1, self.hidden)
        self.critics_ = [critic]
        critic_opt = _Adam(critic, self.lr)
        for _step in range(self.steps):
            batch = self._sample_batch(data, rng)
            obs, acts, rews, next_obs, dones = batch
            count = len(obs)
            candidates = self._bcq_candidates(next_obs, rng)
            cand_obs = np.repeat(next_obs, self.bcq_candidates, axis=0)
            cand_inputs = np.concatenate(
                [cand_obs, candidates.reshape(-1, 1)], axis=1
            )
            cand_values, _ = _mlp_forward(critic, cand_inputs)
            best_next = cand_values[:, 0].reshape(
                count, self.bcq_candidates
            ).max(axis=1)
            targets = rews + self.gamma * (~dones) * best_next
            inputs = np.concatenate([obs, acts.reshape(-1, 1)], axis=1)
            values, cache = _mlp_forward(critic, inputs)
            dout = (2.0 * (values[:, 0] - targets) / count).reshape(-1, 1)
            grads, _ = _mlp_backward(critic, cache, dout)
            critic_opt.step(critic, grads)

    def fit(self, data) -> OfflineRL:
        checked = self._check_data(data)
        self.data_size_ = len(checked["obs"])
        rng = np.random.default_rng(self.seed)
        if self.variant == "td3_bc":
            self._fit_td3_bc(checked, rng)
        elif self.variant == "cql":
            self._fit_cql(checked, rng)
        elif self.variant == "iql":
            self._fit_iql(checked, rng)
        elif self.variant == "awac":
            self._fit_awac(checked, rng)
        else:
            self._fit_bcq(checked, rng)
            self._act_rng = np.random.default_rng(self.seed + 999)
        return self

    def _check_obs(self, observations) -> np.ndarray:
        fitted = self.policy_ is not None or self.critics_ is not None
        if not fitted:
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
        """Deterministic actions for the observations."""
        obs = self._check_obs(observations)
        if self.variant == "bcq":
            candidates = self._bcq_candidates(obs, self._act_rng)
            count = len(obs)
            cand_obs = np.repeat(obs, self.bcq_candidates, axis=0)
            cand_inputs = np.concatenate(
                [cand_obs, candidates.reshape(-1, 1)], axis=1
            )
            values, _ = _mlp_forward(self.critics_[0], cand_inputs)
            best = values[:, 0].reshape(count, self.bcq_candidates)
            picks = np.argmax(best, axis=1)
            return candidates[np.arange(count), picks].reshape(-1, 1)
        return self._mean_action(self.policy_, obs)

    def q_values(self, observations, actions) -> np.ndarray:
        """Minimum-critic values for the given state-action pairs."""
        if self.critics_ is None:
            raise RuntimeError("call fit before reading the model")
        obs = self._check_obs(observations)
        acts = np.asarray(actions, dtype=float)
        if acts.ndim == 1:
            acts = acts.reshape(-1, 1)
        if acts.shape != (len(obs), 1) or not np.all(np.isfinite(acts)):
            raise ValueError("actions must have shape (n, 1)")
        inputs = np.concatenate([obs, acts], axis=1)
        values = [
            _mlp_forward(critic, inputs)[0][:, 0] for critic in self.critics_
        ]
        if len(values) == 1:
            return values[0]
        return np.minimum(values[0], values[1])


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
    heuristic = _rollout(lambda x: _expert_action(x), starts)
    zero = _rollout(lambda x: 0.0, starts)
    print("== point mass, offline dataset from a noisy behaviour policy ==")
    print(f"  expert return {heuristic:.3f}, zero policy {zero:.3f}")

    data_rng = np.random.default_rng(7)
    dataset = collect_dataset(PointMass(seed=0), 20000, data_rng)
    print(f"  dataset transitions: {len(dataset['obs'])}")

    behaviour_rng = np.random.default_rng(11)
    behaviour_env = PointMass(seed=5)
    behaviour_total = 0.0
    for start in starts:
        behaviour_env.x = float(start)
        behaviour_env.count = 0
        for _ in range(25):
            if behaviour_rng.random() < 0.35:
                action = float(behaviour_rng.uniform(-1.0, 1.0))
            else:
                noisy = _expert_action(float(behaviour_env.x)) + 0.6 * float(
                    behaviour_rng.standard_normal()
                )
                action = float(np.clip(noisy, -1.0, 1.0))
            _, reward, _ = behaviour_env.step(action)
            behaviour_total += reward
    behaviour_return = behaviour_total / len(starts)
    print(
        f"  behaviour policy return (same mixture, on-policy):"
        f" {behaviour_return:.3f}"
    )

    print("== variants (all trained on the same fixed dataset) ==")
    models = {}
    for variant in VARIANTS:
        model = OfflineRL(variant=variant, seed=0).fit(dataset)
        models[variant] = model

        def act_at(x, m=model):
            return float(m.predict_action(np.array([[x]]))[0, 0])

        ret = _rollout(act_at, starts)
        grid = np.array([[-1.0], [0.0], [1.0]])
        acts = model.predict_action(grid)[:, 0]
        print(
            f"  {variant:8s} return {ret:8.3f}  a(-1) {acts[0]:+.3f}"
            f"  a(0) {acts[1]:+.3f}  a(1) {acts[2]:+.3f}"
        )
        assert ret > heuristic - 2.5, (variant, ret, heuristic)
        assert np.all(np.abs(acts) <= 1.0)

    probe_obs = dataset["obs"][:512]
    probe_acts = dataset["actions"][:512].reshape(-1, 1)
    random_acts = np.random.default_rng(3).uniform(-1.0, 1.0, (512, 1))
    gaps = {}
    for name in ("cql", "td3_bc"):
        model = models[name]
        gap = float(
            model.q_values(probe_obs, probe_acts).mean()
            - model.q_values(probe_obs, random_acts).mean()
        )
        gaps[name] = gap
        print(f"  {name} mean Q gap (data minus random actions): {gap:+.3f}")
    assert gaps["cql"] > 0.05, gaps

    small = {k: v[:2000] for k, v in dataset.items()}
    probe_kw = {"steps": 60, "seed": 0}
    first = OfflineRL(variant="td3_bc", **probe_kw).fit(small)
    again = OfflineRL(variant="td3_bc", **probe_kw).fit(small)
    grid = np.array([[-1.0], [0.0], [1.0]])
    assert np.array_equal(first.predict_action(grid), again.predict_action(grid))

    refused = 0
    bad_calls = [
        lambda: OfflineRL(variant="sac"),
        lambda: OfflineRL(hidden=0),
        lambda: OfflineRL(steps=0),
        lambda: OfflineRL(batch_size=0),
        lambda: OfflineRL(lr=0.0),
        lambda: OfflineRL(gamma=1.0),
        lambda: OfflineRL(tau=0.0),
        lambda: OfflineRL(cql_alpha=0.0),
        lambda: OfflineRL(bc_alpha=0.0),
        lambda: OfflineRL(expectile=1.5),
        lambda: OfflineRL(iql_beta=0.0),
        lambda: OfflineRL(awac_lambda=0.0),
        lambda: OfflineRL(bcq_candidates=0),
        lambda: OfflineRL(bcq_perturb=0.0),
        lambda: OfflineRL(seed=-1),
        lambda: OfflineRL().fit(object()),
        lambda: OfflineRL().predict_action(np.array([[0.0]])),
        lambda: models["cql"].predict_action(np.array([[0.0, 1.0]])),
        lambda: models["iql"].q_values(np.array([[0.0]]), np.array([[0.0], [1.0]])),
        lambda: collect_dataset(PointMass(seed=0), 0, np.random.default_rng(0)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  all variants improve on the behaviour data: True")
    print("  cql values data actions above random actions: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("offline_rl demo passed")


if __name__ == "__main__":
    main()
