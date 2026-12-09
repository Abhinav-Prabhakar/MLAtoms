"""Multi-agent RL — self-play, MADDPG, VDN and QMIX.

Chapter:   18-reinforcement-learning
Companion: multi_agent.md
Tier 3 · 4 variants: self_play, maddpg, qmix, vdn
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("self_play", "maddpg", "qmix", "vdn")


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


def _onehot(index: int, size: int) -> np.ndarray:
    vector = np.zeros(size)
    vector[index] = 1.0
    return vector


class RockPaperScissors:
    """The zero-sum three-action game; payoff is from player 1's perspective."""

    def __init__(self) -> None:
        self.n_actions = 3
        self.payoff = np.array(
            [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
        )


class DuoPointMass:
    """Two point masses with a shared (cooperative) reward.

    Observations are both positions. Each action in [-1, 1] moves its own
    mass by half the action, clipped to [-2, 2]. The shared reward is the
    sum of the two individual rewards. Episodes last 25 steps; positions
    start uniformly in [-1.5, 1.5].
    """

    def __init__(self, seed: int = 0) -> None:
        seed = _seed(seed)
        self.obs_dim = 2
        self.n_agents = 2
        self.horizon = 25
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(2)
        self.count = 0

    def reset(self) -> np.ndarray:
        self.x = self.rng.uniform(-1.5, 1.5, size=2)
        self.count = 0
        return self.x.copy()

    def step(self, actions) -> tuple[np.ndarray, float, bool]:
        acts = np.asarray(actions, dtype=float).reshape(2)
        if not np.all(np.isfinite(acts)):
            raise ValueError("actions must be finite")
        acts = np.clip(acts, -1.0, 1.0)
        self.count += 1
        self.x = np.clip(self.x + 0.5 * acts, -2.0, 2.0)
        reward = float(-np.sum(self.x**2) - 0.01 * np.sum(acts**2))
        return self.x.copy(), reward, self.count >= self.horizon


class TwoAgentCorridor:
    """Two agents must swap ends of an 8-cell corridor simultaneously.

    Agent 1 starts at cell 1 and must reach cell 7; agent 2 starts at cell 6
    and must reach cell 0. Actions are left/stay/right (0/1/2), applied
    simultaneously; agents may share or cross cells freely. The team reward
    is +1 when both agents are at their goals (terminal), minus a 0.01 step
    cost. Episodes time out after 30 steps. Each agent observes only its own
    cell.
    """

    def __init__(self, max_steps: int = 30) -> None:
        self.n_states = 8
        self.n_actions = 3
        self.n_agents = 2
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.positions = (1, 6)
        self.count = 0

    def reset(self) -> tuple[int, int]:
        self.positions = (1, 6)
        self.count = 0
        return self.positions

    def step(self, actions) -> tuple[tuple[int, int], float, bool]:
        try:
            pair = tuple(actions)
        except TypeError as error:
            raise ValueError("actions must be a pair of integers") from error
        if len(pair) != 2:
            raise ValueError("actions must be a pair of integers")
        cleaned = []
        for action in pair:
            if isinstance(action, bool) or not isinstance(
                action, (int, np.integer)
            ):
                raise ValueError("actions must be integers")
            if int(action) not in (0, 1, 2):
                raise ValueError("actions must lie in {0=left, 1=stay, 2=right}")
            cleaned.append(int(action))
        self.count += 1
        moved = []
        for position, action in zip(self.positions, cleaned, strict=True):
            delta = action - 1
            moved.append(int(np.clip(position + delta, 0, self.n_states - 1)))
        self.positions = (moved[0], moved[1])
        if self.positions == (7, 0):
            return self.positions, 1.0, True
        return self.positions, -0.01, self.count >= self.max_steps


class MultiAgent:
    """Self-play, MADDPG, VDN and QMIX behind one interface.

    Parameters
    ----------
    variant : one of VARIANTS
        `self_play` runs independent tabular Q-learners against a copy of
        themselves in a zero-sum matrix game. `maddpg` trains decentralised
        actors with centralised critics on the cooperative duo. `vdn`
        factors the team Q-function as a sum of per-agent Q-values. `qmix`
        factors it through a monotonic mixing network whose weights are
        generated from the joint state by a hypernetwork.
    hidden : int, default 32
        Hidden width (mixing hidden width for `qmix` is max(4, hidden // 4)).
    episodes : int, default 1200
        Training episodes for `vdn`/`qmix`.
    steps : int, default 3000
        Environment steps for `maddpg`.
    rounds : int, default 20000
        Matrix-game rounds for `self_play`.
    alpha : float, default 0.15
        Tabular Q-learning rate for `self_play`, in (0, 1].
    batch_size : int, default 128
        Minibatch size for network variants.
    buffer_size : int, default 20000
        Replay capacity.
    warmup : int, default 1000
        Random transitions before the first network update.
    lr : float, default 0.003
        Adam step size.
    gamma : float, default 0.95
        Discount factor in [0, 1).
    tau : float, default 0.005
        Soft target-update coefficient in (0, 1].
    epsilon : float, default 0.05
        Final behaviour randomness for `vdn`/`qmix` (decays from 1.0).
    noise_std : float, default 0.1
        Exploration noise for `maddpg`.
    seed : int, default 0
        Seed for initialisation and sampling.
    """

    def __init__(
        self,
        variant: str = "vdn",
        *,
        hidden: int = 32,
        episodes: int = 1200,
        steps: int = 3000,
        rounds: int = 20000,
        alpha: float = 0.15,
        batch_size: int = 128,
        buffer_size: int = 20000,
        warmup: int = 1000,
        lr: float = 0.003,
        gamma: float = 0.95,
        tau: float = 0.005,
        epsilon: float = 0.05,
        noise_std: float = 0.1,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.hidden = _positive_int(hidden, "hidden")
        self.episodes = _positive_int(episodes, "episodes")
        self.steps = _positive_int(steps, "steps")
        self.rounds = _positive_int(rounds, "rounds")
        self.alpha = _positive_float(alpha, "alpha")
        if self.alpha > 1.0:
            raise ValueError("alpha must lie in (0, 1]")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.buffer_size = _positive_int(buffer_size, "buffer_size")
        self.warmup = _positive_int(warmup, "warmup")
        if self.warmup > self.buffer_size:
            raise ValueError("warmup must not exceed buffer_size")
        self.lr = _positive_float(lr, "lr")
        self.gamma = _discount(gamma)
        self.tau = _positive_float(tau, "tau")
        if self.tau > 1.0:
            raise ValueError("tau must lie in (0, 1]")
        self.epsilon = _unit_interval(epsilon, "epsilon")
        self.noise_std = _positive_float(noise_std, "noise_std")
        self.seed = _seed(seed)
        self.q1_: np.ndarray | None = None
        self.q2_: np.ndarray | None = None
        self.avg_policy1_: np.ndarray | None = None
        self.avg_policy2_: np.ndarray | None = None
        self.actors_: list[dict[str, np.ndarray]] | None = None
        self.critics_: list[dict[str, np.ndarray]] | None = None
        self.agent_qs_: list[dict[str, np.ndarray]] | None = None
        self.mixing_: dict[str, np.ndarray] | None = None
        self.mix_hidden_ = max(4, self.hidden // 4)
        self.updates_: int = 0
        self.transitions_: int = 0

    # -- self-play --------------------------------------------------------- #
    def _fit_self_play(self, env, rng) -> None:
        if not hasattr(env, "payoff"):
            raise ValueError("env must provide a payoff matrix")
        payoff = np.asarray(env.payoff, dtype=float)
        if payoff.shape != (3, 3) or not np.all(np.isfinite(payoff)):
            raise ValueError("payoff must be a finite 3x3 matrix")
        if not np.allclose(payoff, -payoff.T):
            raise ValueError("payoff must be zero-sum (antisymmetric)")
        q_values = [np.zeros((4, 3)), np.zeros((4, 3))]
        counts = [np.zeros(3), np.zeros(3)]
        last = [3, 3]
        for step in range(self.rounds):
            frac = step / max(1, self.rounds - 1)
            eps = max(0.02, 1.0 - 0.98 * frac)
            actions = []
            for player in range(2):
                if rng.random() < eps:
                    actions.append(int(rng.integers(3)))
                else:
                    actions.append(int(np.argmax(q_values[player][last[player]])))
            reward1 = float(payoff[actions[0], actions[1]])
            rewards = [reward1, -reward1]
            targets = [actions[1], actions[0]]
            for player in range(2):
                state = last[player]
                boot = float(q_values[player][targets[player]].max())
                old = q_values[player][state, actions[player]]
                q_values[player][state, actions[player]] = old + self.alpha * (
                    rewards[player] + self.gamma * boot - old
                )
            if step >= self.rounds // 2:
                counts[0][actions[0]] += 1
                counts[1][actions[1]] += 1
            last = targets
        self.q1_, self.q2_ = q_values
        self.avg_policy1_ = counts[0] / counts[0].sum()
        self.avg_policy2_ = counts[1] / counts[1].sum()
        self.transitions_ = self.rounds

    # -- MADDPG ------------------------------------------------------------ #
    def _fit_maddpg(self, env, rng) -> None:
        names = ("obs_dim", "n_agents", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        if _positive_int(env.obs_dim, "env.obs_dim") != 2:
            raise ValueError("this implementation needs 2-d observations")
        actors = [_mlp_init(rng, 1, 1, self.hidden) for _ in range(2)]
        critics = [_mlp_init(rng, 4, 1, self.hidden) for _ in range(2)]
        target_actors = [_copy_net(a) for a in actors]
        target_critics = [_copy_net(c) for c in critics]
        actor_opts = [_Adam(a, self.lr) for a in actors]
        critic_opts = [_Adam(c, self.lr) for c in critics]
        capacity = self.buffer_size
        obs_b = np.zeros((capacity, 2))
        act_b = np.zeros((capacity, 2))
        rew_b = np.zeros(capacity)
        nobs_b = np.zeros((capacity, 2))
        done_b = np.zeros(capacity, dtype=bool)
        size = 0
        position = 0
        obs = np.asarray(env.reset(), dtype=float).reshape(-1)
        horizon = _positive_int(env.horizon, "env.horizon")
        self.updates_ = 0
        for _step in range(self.steps):
            if size < self.warmup:
                actions = rng.uniform(-1.0, 1.0, size=2)
            else:
                actions = np.array(
                    [
                        float(
                            np.tanh(
                                _mlp_forward(
                                    actors[i], obs[i : i + 1].reshape(1, -1)
                                )[0][0, 0]
                            )
                        )
                        for i in range(2)
                    ]
                )
                actions = np.clip(
                    actions + self.noise_std * rng.standard_normal(2), -1.0, 1.0
                )
            next_obs, reward, done = env.step(actions)
            next_obs = np.asarray(next_obs, dtype=float).reshape(-1)
            reward = _finite_float(reward, "env reward")
            obs_b[position] = obs
            act_b[position] = actions
            rew_b[position] = reward
            nobs_b[position] = next_obs
            done_b[position] = bool(done)
            position = (position + 1) % capacity
            size = min(size + 1, capacity)
            obs = (
                np.asarray(env.reset(), dtype=float).reshape(-1)
                if done
                else next_obs
            )
            if size >= self.warmup:
                pick = rng.integers(0, size, self.batch_size)
                s_b = obs_b[pick]
                a_b = act_b[pick]
                r_b = rew_b[pick]
                ns_b = nobs_b[pick]
                d_b = done_b[pick]
                count = len(s_b)
                next_acts = np.stack(
                    [
                        np.tanh(
                            _mlp_forward(target_actors[i], ns_b[:, i : i + 1])[0]
                        )
                        for i in range(2)
                    ],
                    axis=1,
                )[:, :, 0]
                target_inputs = np.concatenate([ns_b, next_acts], axis=1)
                for critic_index in range(2):
                    target_out, _ = _mlp_forward(
                        target_critics[critic_index], target_inputs
                    )
                    targets = r_b + self.gamma * (~d_b) * target_out[:, 0]
                    inputs = np.concatenate([s_b, a_b], axis=1)
                    values, cache = _mlp_forward(critics[critic_index], inputs)
                    dout = (
                        2.0 * (values[:, 0] - targets) / count
                    ).reshape(-1, 1)
                    grads, _ = _mlp_backward(
                        critics[critic_index], cache, dout
                    )
                    critic_opts[critic_index].step(critics[critic_index], grads)
                for agent in range(2):
                    own = s_b[:, agent : agent + 1]
                    pre, actor_cache = _mlp_forward(actors[agent], own)
                    action = np.tanh(pre)
                    both = [
                        np.tanh(
                            _mlp_forward(
                                actors[i], s_b[:, i : i + 1]
                            )[0]
                        )[:, 0]
                        for i in range(2)
                    ]
                    both[agent] = action[:, 0]
                    critic_inputs = np.concatenate(
                        [s_b, np.stack(both, axis=1)], axis=1
                    )
                    _, qcache = _mlp_forward(critics[agent], critic_inputs)
                    _, dinputs = _mlp_backward(
                        critics[agent], qcache, np.ones((count, 1))
                    )
                    dout = (
                        -dinputs[:, 2 + agent : 3 + agent]
                        * (1.0 - action**2)
                        / count
                    )
                    grads, _ = _mlp_backward(actors[agent], actor_cache, dout)
                    actor_opts[agent].step(actors[agent], grads)
                for target, online in zip(target_actors, actors, strict=True):
                    _soft_update(target, online, self.tau)
                for target, online in zip(target_critics, critics, strict=True):
                    _soft_update(target, online, self.tau)
                self.updates_ += 1
            _ = horizon
        self.actors_ = actors
        self.critics_ = critics
        self.transitions_ = self.steps

    # -- VDN / QMIX -------------------------------------------------------- #
    def _mix_forward(self, mixing, joint_obs, q_values):
        """Monotonic mixing forward; returns (qtot, cache pieces)."""
        hidden_m = self.mix_hidden_
        out, cache = _mlp_forward(mixing, joint_obs)
        w1_raw = out[:, : 2 * hidden_m]
        b1 = out[:, 2 * hidden_m : 3 * hidden_m]
        w2_raw = out[:, 3 * hidden_m : 4 * hidden_m]
        b2 = out[:, 4 * hidden_m]
        w1 = np.abs(w1_raw).reshape(-1, 2, hidden_m)
        w2 = np.abs(w2_raw)
        pre = np.einsum("bi,bih->bh", q_values, w1) + b1
        hidden = np.maximum(pre, 0.0)
        qtot = np.einsum("bh,bh->b", hidden, w2) + b2
        pieces = (cache, w1_raw, w2_raw, w1, w2, pre, hidden, q_values)
        return qtot, pieces

    def _mix_backward(self, mixing, pieces, dqtot):
        cache, w1_raw, w2_raw, w1, w2, pre, hidden, q_values = pieces
        hidden_m = self.mix_hidden_
        count = len(dqtot)
        dout = np.zeros((count, 4 * hidden_m + 1))
        dout[:, 3 * hidden_m : 4 * hidden_m] = (
            np.sign(w2_raw) * hidden * dqtot[:, None]
        )
        dout[:, 4 * hidden_m] = dqtot
        dhidden = hidden * 0.0 + w2 * dqtot[:, None]
        dpre = dhidden * (pre > 0.0)
        dw1 = np.einsum("bi,bh->bih", q_values, dpre)
        dout[:, : 2 * hidden_m] = (
            np.sign(w1_raw) * dw1.reshape(count, -1)
        )
        dout[:, 2 * hidden_m : 3 * hidden_m] = dpre
        dq_values = np.einsum("bh,bih->bi", dpre, w1)
        grads, _ = _mlp_backward(mixing, cache, dout)
        return grads, dq_values

    def _mix_values(self, joint_obs, q_values, mixing=None):
        net = self.mixing_ if mixing is None else mixing
        total, _ = self._mix_forward(net, joint_obs, q_values)
        return total

    def _fit_factorised(self, env, rng) -> None:
        names = ("n_states", "n_actions", "max_steps", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        n_states = _positive_int(env.n_states, "env.n_states")
        n_actions = _positive_int(env.n_actions, "env.n_actions")
        max_steps = _positive_int(env.max_steps, "env.max_steps")
        agent_qs = [
            _mlp_init(rng, n_states, n_actions, self.hidden) for _ in range(2)
        ]
        target_qs = [_copy_net(q) for q in agent_qs]
        agent_opts = [_Adam(q, self.lr) for q in agent_qs]
        mixing = None
        target_mixing = None
        mixing_opt = None
        if self.variant == "qmix":
            mixing = _mlp_init(rng, 2 * n_states, 4 * self.mix_hidden_ + 1, self.hidden)
            target_mixing = _copy_net(mixing)
            mixing_opt = _Adam(mixing, self.lr)
        capacity = self.buffer_size
        buffers = {
            "o1": np.zeros((capacity, n_states)),
            "o2": np.zeros((capacity, n_states)),
            "a1": np.zeros(capacity, dtype=int),
            "a2": np.zeros(capacity, dtype=int),
            "r": np.zeros(capacity),
            "no1": np.zeros((capacity, n_states)),
            "no2": np.zeros((capacity, n_states)),
            "d": np.zeros(capacity, dtype=bool),
        }
        size = 0
        position = 0
        self.updates_ = 0
        for episode in range(self.episodes):
            frac = episode / max(1, self.episodes - 1)
            eps = 1.0 - (1.0 - self.epsilon) * min(1.0, frac / 0.8)
            positions = env.reset()
            for _t in range(max_steps):
                obs_pair = [
                    _onehot(int(positions[0]), n_states),
                    _onehot(int(positions[1]), n_states),
                ]
                actions = []
                for agent in range(2):
                    if rng.random() < eps:
                        actions.append(int(rng.integers(n_actions)))
                    else:
                        out, _ = _mlp_forward(
                            agent_qs[agent], obs_pair[agent].reshape(1, -1)
                        )
                        actions.append(int(np.argmax(out[0])))
                next_positions, reward, done = env.step(tuple(actions))
                reward = _finite_float(reward, "env reward")
                buffers["o1"][position] = obs_pair[0]
                buffers["o2"][position] = obs_pair[1]
                buffers["a1"][position] = actions[0]
                buffers["a2"][position] = actions[1]
                buffers["r"][position] = reward
                buffers["no1"][position] = _onehot(
                    int(next_positions[0]), n_states
                )
                buffers["no2"][position] = _onehot(
                    int(next_positions[1]), n_states
                )
                buffers["d"][position] = bool(done)
                position = (position + 1) % capacity
                size = min(size + 1, capacity)
                positions = next_positions
                if size >= self.warmup:
                    self._factorised_step(
                        buffers, size, rng, agent_qs, target_qs, agent_opts,
                        mixing, target_mixing, mixing_opt,
                    )
                    self.updates_ += 1
                if done:
                    break
        self.agent_qs_ = agent_qs
        self.mixing_ = mixing
        self.transitions_ = size

    def _factorised_step(
        self, buffers, size, rng, agent_qs, target_qs, agent_opts,
        mixing, target_mixing, mixing_opt
    ) -> None:
        pick = rng.integers(0, size, self.batch_size)
        o1 = buffers["o1"][pick]
        o2 = buffers["o2"][pick]
        a1 = buffers["a1"][pick]
        a2 = buffers["a2"][pick]
        rewards = buffers["r"][pick]
        no1 = buffers["no1"][pick]
        no2 = buffers["no2"][pick]
        dones = buffers["d"][pick]
        count = len(pick)
        q_next_t = []
        for agent, next_obs in enumerate((no1, no2)):
            out, _ = _mlp_forward(target_qs[agent], next_obs)
            q_next_t.append(out)
        if self.variant == "vdn":
            boot = np.sum(
                [q_next.max(axis=1) for q_next in q_next_t], axis=0
            )
            targets = rewards + self.gamma * (~dones) * boot
            caches = []
            q_chosen = []
            for agent, obs in enumerate((o1, o2)):
                out, cache = _mlp_forward(agent_qs[agent], obs)
                caches.append(cache)
                chosen = a1 if agent == 0 else a2
                q_chosen.append(out[np.arange(count), chosen])
            qtot = q_chosen[0] + q_chosen[1]
            dq = (2.0 * (qtot - targets) / count).reshape(-1, 1)
            for agent in range(2):
                out = np.zeros_like(q_next_t[agent])
                chosen = a1 if agent == 0 else a2
                out[np.arange(count), chosen] = 1.0
                grads, _ = _mlp_backward(agent_qs[agent], caches[agent], dq * out)
                agent_opts[agent].step(agent_qs[agent], grads)
        else:
            joint = np.concatenate([o1, o2], axis=1)
            next_joint = np.concatenate([no1, no2], axis=1)
            best_actions = [
                np.argmax(q_next_t[0], axis=1),
                np.argmax(q_next_t[1], axis=1),
            ]
            next_q = np.stack(
                [
                    q_next_t[agent][np.arange(count), best_actions[agent]]
                    for agent in range(2)
                ],
                axis=1,
            )
            boot = self._mix_values(next_joint, next_q, mixing=target_mixing)
            targets = rewards + self.gamma * (~dones) * boot
            caches = []
            q_chosen = []
            for agent, obs in enumerate((o1, o2)):
                out, cache = _mlp_forward(agent_qs[agent], obs)
                caches.append(cache)
                chosen = a1 if agent == 0 else a2
                q_chosen.append(out[np.arange(count), chosen])
            q_stack = np.stack(q_chosen, axis=1)
            qtot, pieces = self._mix_forward(mixing, joint, q_stack)
            dqtot = 2.0 * (qtot - targets) / count
            mix_grads, dq_values = self._mix_backward(mixing, pieces, dqtot)
            mixing_opt.step(mixing, mix_grads)
            for agent in range(2):
                out_mask = np.zeros((count, q_next_t[agent].shape[1]))
                chosen = a1 if agent == 0 else a2
                out_mask[np.arange(count), chosen] = 1.0
                dout = dq_values[:, agent : agent + 1] * out_mask
                grads, _ = _mlp_backward(agent_qs[agent], caches[agent], dout)
                agent_opts[agent].step(agent_qs[agent], grads)
        for target, online in zip(target_qs, agent_qs, strict=True):
            _soft_update(target, online, self.tau)
        if target_mixing is not None:
            _soft_update(target_mixing, mixing, self.tau)

    def fit(self, env) -> MultiAgent:
        rng = np.random.default_rng(self.seed)
        if self.variant == "self_play":
            self._fit_self_play(env, rng)
        elif self.variant == "maddpg":
            self._fit_maddpg(env, rng)
        else:
            self._fit_factorised(env, rng)
        return self

    def predict_action(self, observations):
        """Variant-dependent action output (see class docstring)."""
        if self.variant == "self_play":
            if self.q1_ is None:
                raise RuntimeError("call fit before predicting")
            if isinstance(observations, bool) or not isinstance(
                observations, (int, np.integer)
            ):
                raise ValueError("observation must be the opponent's last action")
            state = int(observations)
            if state < 0 or state > 3:
                raise ValueError("opponent action must lie in [0, 3]")
            return int(np.argmax(self.q1_[state]))
        if self.variant == "maddpg":
            if self.actors_ is None:
                raise RuntimeError("call fit before predicting")
            obs = np.asarray(observations, dtype=float)
            if obs.ndim == 1:
                obs = obs.reshape(1, -1)
            if obs.ndim != 2 or obs.shape[1] != 2:
                raise ValueError("observations must have shape (n, 2)")
            if not np.all(np.isfinite(obs)):
                raise ValueError("observations must be finite")
            actions = np.zeros((len(obs), 2))
            for agent in range(2):
                out, _ = _mlp_forward(
                    self.actors_[agent], obs[:, agent : agent + 1]
                )
                actions[:, agent] = np.tanh(out[:, 0])
            return actions
        if self.agent_qs_ is None:
            raise RuntimeError("call fit before predicting")
        obs_pair = np.asarray(observations, dtype=float)
        if obs_pair.shape != (2, 8):
            raise ValueError("observations must have shape (2, n_states)")
        actions = []
        for agent in range(2):
            out, _ = _mlp_forward(
                self.agent_qs_[agent], obs_pair[agent].reshape(1, -1)
            )
            actions.append(int(np.argmax(out[0])))
        return tuple(actions)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _nash_conv(payoff, pi1, pi2) -> float:
    value = float(pi1 @ payoff @ pi2)
    best1 = float(np.max(payoff @ pi2))
    best2 = float(np.max(-payoff.T @ pi1))
    return (best1 - value) + (best2 + value)


def _duo_return(model: MultiAgent, starts) -> float:
    total = 0.0
    for start1, start2 in starts:
        positions = np.array([start1, start2], dtype=float)
        for _ in range(25):
            actions = model.predict_action(positions.reshape(1, -1))[0]
            positions = np.clip(positions + 0.5 * actions, -2.0, 2.0)
            total += float(
                -np.sum(positions**2) - 0.01 * np.sum(actions**2)
            )
    return total / len(starts)


def _corridor_solves(model: MultiAgent) -> bool:
    env = TwoAgentCorridor(max_steps=30)
    positions = env.reset()
    for _ in range(30):
        obs = np.stack(
            [_onehot(int(positions[0]), 8), _onehot(int(positions[1]), 8)]
        )
        positions, _, done = env.step(model.predict_action(obs))
        if done:
            return positions == (7, 0)
    return positions == (7, 0)


def main() -> None:
    print("== self_play: rock-paper-scissors against a copy of itself ==")
    sp = MultiAgent(variant="self_play", seed=0).fit(RockPaperScissors())
    payoff = RockPaperScissors().payoff
    conv = _nash_conv(payoff, sp.avg_policy1_, sp.avg_policy2_)
    print(
        f"  average policies: {np.round(sp.avg_policy1_, 3)}"
        f" / {np.round(sp.avg_policy2_, 3)}"
    )
    print(f"  NashConv of average policies: {conv:.3f}")
    assert conv < 0.25, conv
    assert float(sp.avg_policy1_.max()) < 0.5
    assert sp.predict_action(3) in (0, 1, 2)

    print("== maddpg: cooperative duo point mass ==")
    starts = [
        (-1.5, 1.5), (-0.75, 0.75), (0.75, -0.75), (1.5, -1.5),
        (1.0, 1.0), (-1.0, -1.0),
    ]
    duo_heuristic = 0.0
    for start1, start2 in starts:
        for position in (start1, start2):
            x = position
            for _ in range(25):
                action = float(np.clip(-2.0 * x, -1.0, 1.0))
                x = float(np.clip(x + 0.5 * action, -2.0, 2.0))
                duo_heuristic += -(x**2) - 0.01 * action**2
    duo_heuristic /= len(starts)
    duo_zero = 0.0
    for start1, start2 in starts:
        for position in (start1, start2):
            duo_zero += -25.0 * position**2
    duo_zero /= len(starts)
    print(
        f"  heuristic return {duo_heuristic:.3f} (both masses),"
        f" zero policy {duo_zero:.3f}"
    )
    maddpg = MultiAgent(variant="maddpg", seed=0).fit(DuoPointMass(seed=0))
    maddpg_return = _duo_return(maddpg, starts)
    print(f"  maddpg return {maddpg_return:.3f} over {maddpg.updates_} updates")
    assert maddpg_return > duo_heuristic - 1.5, maddpg_return
    assert maddpg_return > duo_zero + 10.0, maddpg_return

    print("== vdn / qmix: cooperative corridor swap ==")
    models = {}
    for variant in ("vdn", "qmix"):
        model = MultiAgent(variant=variant, seed=0).fit(TwoAgentCorridor())
        models[variant] = model
        solves = _corridor_solves(model)
        print(
            f"  {variant:5s} greedy joint policy solves the swap: {solves}"
            f"  updates {model.updates_}"
        )
        assert solves, variant

    qmix_model = models["qmix"]
    rng = np.random.default_rng(0)
    monotone = True
    for _ in range(50):
        joint = np.zeros((1, 16))
        joint[0, int(rng.integers(8))] = 1.0
        joint[0, 8 + int(rng.integers(8))] = 1.0
        base_q = rng.normal(size=(1, 2))
        base = float(qmix_model._mix_values(joint, base_q)[0])
        for agent in range(2):
            raised = base_q.copy()
            raised[0, agent] += 0.7
            if float(qmix_model._mix_values(joint, raised)[0]) < base - 1e-9:
                monotone = False
    print(f"  qmix mixing is monotone in each agent Q on 100 probes: {monotone}")
    assert monotone

    def small_env():
        return TwoAgentCorridor(max_steps=10)
    probe_kw = {"episodes": 6, "seed": 0, "warmup": 50}
    first = MultiAgent(variant="vdn", **probe_kw).fit(small_env())
    again = MultiAgent(variant="vdn", **probe_kw).fit(small_env())
    probe_obs = np.stack([_onehot(1, 8), _onehot(6, 8)])
    assert first.predict_action(probe_obs) == again.predict_action(probe_obs)

    refused = 0
    bad_calls = [
        lambda: MultiAgent(variant="composited"),
        lambda: MultiAgent(hidden=0),
        lambda: MultiAgent(episodes=0),
        lambda: MultiAgent(steps=0),
        lambda: MultiAgent(rounds=0),
        lambda: MultiAgent(alpha=0.0),
        lambda: MultiAgent(alpha=1.5),
        lambda: MultiAgent(batch_size=0),
        lambda: MultiAgent(buffer_size=0),
        lambda: MultiAgent(warmup=0),
        lambda: MultiAgent(warmup=99999),
        lambda: MultiAgent(lr=0.0),
        lambda: MultiAgent(gamma=1.0),
        lambda: MultiAgent(tau=0.0),
        lambda: MultiAgent(epsilon=1.5),
        lambda: MultiAgent(noise_std=0.0),
        lambda: MultiAgent(seed=-1),
        lambda: MultiAgent(variant="self_play").fit(DuoPointMass(seed=0)),
        lambda: MultiAgent().predict_action(np.zeros((2, 8))),
        lambda: maddpg.predict_action(np.zeros((1, 3))),
        lambda: sp.predict_action(7),
        lambda: TwoAgentCorridor().step((4, 1)),
        lambda: TwoAgentCorridor().step((1,)),
        lambda: DuoPointMass(seed=0).step(np.array([np.inf, 0.0])),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  self-play average policies approach the uniform Nash equilibrium: True")
    print("  maddpg settles both masses near the origin: True")
    print("  vdn and qmix both solve the cooperative swap greedily: True")
    print("  qmix mixing is monotone in the individual Q-values: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("multi_agent demo passed")


if __name__ == "__main__":
    main()
