"""Model-based RL — Dyna-Q, learned dynamics, MPC/CEM planning and MOPO.

Chapter:   18-reinforcement-learning
Companion: model_based.md
Tier 2 · 4 variants: dyna, learned_model, mpc, mopo
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("dyna", "learned_model", "mpc", "mopo")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _nonnegative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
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


class PointMass:
    """One-dimensional point mass that must settle at the origin.

    The observation is the position. The action in [-1, 1] moves the mass by
    half the action, clipped to [-2, 2]. The reward is the negative squared
    next position minus a small action cost. Episodes last 25 steps and start
    uniformly in [-1.5, 1.5].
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


class Corridor:
    """A one-dimensional corridor with terminals at both ends.

    States are 0..n-1. State 0 pays -1 and state n-1 pays +1, both terminal.
    Interior steps pay -0.01. Action 0 moves left, action 1 moves right.
    Episodes start uniformly in the interior. The optimal policy always
    moves right.
    """

    def __init__(self, n_states: int = 13, seed: int = 0) -> None:
        self.n_states = _positive_int(n_states, "n_states")
        if self.n_states < 3:
            raise ValueError("n_states must be at least 3")
        self.n_actions = 2
        self.seed = _seed(seed)
        self.rng = np.random.default_rng(self.seed)
        self.state = 0

    def reset(self) -> int:
        self.state = int(self.rng.integers(1, self.n_states - 1))
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError("action must be an integer")
        if action not in (0, 1):
            raise ValueError("action must be 0 (left) or 1 (right)")
        nxt = self.state - 1 if action == 0 else self.state + 1
        if nxt <= 0:
            self.state = 0
            return 0, -1.0, True
        if nxt >= self.n_states - 1:
            self.state = self.n_states - 1
            return self.n_states - 1, 1.0, True
        self.state = nxt
        return nxt, -0.01, False


class ModelBasedRL:
    """Model-based control: tabular Dyna-Q or learned dynamics with planning.

    Parameters
    ----------
    variant : one of VARIANTS
        `dyna` learns a tabular model of a corridor-like environment and
        replays it for extra Q updates. `learned_model` trains an ensemble
        of one-step dynamics models and plans by random shooting with the
        first member. `mpc` plans by cross-entropy method (CEM) refinement
        against the ensemble mean. `mopo` plans by random shooting against
        the ensemble mean minus a penalty on ensemble disagreement.
    gamma : float, default 0.9
        Discount factor in [0, 1), used by Dyna-Q and by the planner scores.
    alpha : float, default 0.2
        Dyna-Q learning rate in [0, 1].
    epsilon : float, default 0.1
        Dyna-Q exploration rate in [0, 1].
    dyna_planning : int, default 20
        Simulated updates per real step in the `dyna` variant (0 allowed).
    corridor_steps : int, default 5000
        Maximum real steps for a Dyna-Q fit.
    data_steps : int, default 2500
        Random-action transitions collected to train the dynamics ensemble.
    ensemble_size : int, default 5
        Number of dynamics models.
    hidden : int, default 32
        Width of each dynamics network's hidden layer.
    train_steps : int, default 1200
        Minibatch gradient steps per ensemble member.
    batch_size : int, default 64
        Minibatch size for dynamics training.
    lr : float, default 0.003
        Adam step size for dynamics training.
    horizon : int, default 6
        Planning horizon in steps.
    candidates : int, default 128
        Action sequences sampled per plan.
    cem_iterations : int, default 3
        CEM refinements per plan in the `mpc` variant.
    cem_elites : int, default 16
        Elites retained per CEM iteration; must not exceed `candidates`.
    penalty : float, default 5.0
        Uncertainty-penalty coefficient of the `mopo` variant.
    seed : int, default 0
        Seed for data collection, training and planning.
    """

    def __init__(
        self,
        variant: str = "learned_model",
        *,
        gamma: float = 0.9,
        alpha: float = 0.2,
        epsilon: float = 0.1,
        dyna_planning: int = 20,
        corridor_steps: int = 5000,
        data_steps: int = 2500,
        ensemble_size: int = 5,
        hidden: int = 32,
        train_steps: int = 1200,
        batch_size: int = 64,
        lr: float = 0.003,
        horizon: int = 6,
        candidates: int = 128,
        cem_iterations: int = 3,
        cem_elites: int = 16,
        penalty: float = 5.0,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.alpha = _unit_interval(alpha, "alpha")
        if self.alpha == 0.0:
            raise ValueError("alpha must be positive")
        self.epsilon = _unit_interval(epsilon, "epsilon")
        self.dyna_planning = _nonnegative_int(dyna_planning, "dyna_planning")
        self.corridor_steps = _positive_int(corridor_steps, "corridor_steps")
        self.data_steps = _positive_int(data_steps, "data_steps")
        self.ensemble_size = _positive_int(ensemble_size, "ensemble_size")
        self.hidden = _positive_int(hidden, "hidden")
        self.train_steps = _positive_int(train_steps, "train_steps")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.lr = _positive_float(lr, "lr")
        self.horizon = _positive_int(horizon, "horizon")
        self.candidates = _positive_int(candidates, "candidates")
        self.cem_iterations = _positive_int(cem_iterations, "cem_iterations")
        self.cem_elites = _positive_int(cem_elites, "cem_elites")
        if self.cem_elites > self.candidates:
            raise ValueError("cem_elites must not exceed candidates")
        self.penalty = _nonnegative_float(penalty, "penalty")
        self.seed = _seed(seed)
        self.models_: list[dict[str, np.ndarray]] | None = None
        self.q_: np.ndarray | None = None
        self.model_: dict[tuple[int, int], tuple[float, int, bool]] = {}
        self.steps_to_optimal_: int | None = None
        self.cumulative_reward_: float = 0.0
        self.data_size_: int = 0
        self._plan_rng: np.random.Generator | None = None

    def fit(self, env) -> ModelBasedRL:
        if self.variant == "dyna":
            return self._fit_dyna(env)
        return self._fit_learned(env)

    def _fit_dyna(self, env) -> ModelBasedRL:
        names = ("n_states", "n_actions", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        n_states = _positive_int(env.n_states, "env.n_states")
        n_actions = _positive_int(env.n_actions, "env.n_actions")
        rng = np.random.default_rng(self.seed)
        q = np.zeros((n_states, n_actions))
        model: dict[tuple[int, int], tuple[float, int, bool]] = {}
        state = int(env.reset())
        cumulative = 0.0
        self.steps_to_optimal_ = None
        for step in range(1, self.corridor_steps + 1):
            if rng.random() < self.epsilon:
                action = int(rng.integers(n_actions))
            else:
                action = int(np.argmax(q[state]))
            next_state, reward, done = env.step(action)
            next_state = int(next_state)
            reward = _finite_float(reward, "env reward")
            done = bool(done)
            cumulative += reward
            model[(state, action)] = (reward, next_state, done)
            boot = 0.0 if done else float(q[next_state].max())
            target = reward + self.gamma * boot
            q[state, action] += self.alpha * (target - q[state, action])
            keys = list(model.keys())
            for _ in range(self.dyna_planning):
                seen_state, seen_action = keys[int(rng.integers(len(keys)))]
                seen_reward, seen_next, seen_done = model[(seen_state, seen_action)]
                seen_boot = 0.0 if seen_done else float(q[seen_next].max())
                q[seen_state, seen_action] += self.alpha * (
                    seen_reward + self.gamma * seen_boot - q[seen_state, seen_action]
                )
            state = int(env.reset()) if done else next_state
            if all(int(np.argmax(q[s])) == 1 for s in range(1, n_states - 1)):
                self.steps_to_optimal_ = step
                break
        self.q_ = q
        self.model_ = model
        self.cumulative_reward_ = cumulative
        return self

    def _fit_learned(self, env) -> ModelBasedRL:
        names = ("obs_dim", "action_dim", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        obs_dim = _positive_int(env.obs_dim, "env.obs_dim")
        action_dim = _positive_int(env.action_dim, "env.action_dim")
        if obs_dim != 1 or action_dim != 1:
            raise ValueError("this implementation needs 1-d observations and actions")
        rng = np.random.default_rng(self.seed)
        inputs = np.zeros((self.data_steps, 2))
        targets = np.zeros((self.data_steps, 2))
        obs = np.asarray(env.reset(), dtype=float).reshape(-1)
        for index in range(self.data_steps):
            action = float(rng.uniform(-1.0, 1.0))
            next_obs, reward, done = env.step(action)
            next_obs = np.asarray(next_obs, dtype=float).reshape(-1)
            reward = _finite_float(reward, "env reward")
            inputs[index] = (obs[0], action)
            targets[index] = (next_obs[0], reward)
            obs = (
                np.asarray(env.reset(), dtype=float).reshape(-1)
                if done
                else next_obs
            )
        self.data_size_ = self.data_steps
        models = []
        for _ in range(self.ensemble_size):
            params = _mlp_init(rng, 2, 2, self.hidden)
            opt = _Adam(params, self.lr)
            boot = rng.integers(0, self.data_steps, self.data_steps)
            sample_x, sample_y = inputs[boot], targets[boot]
            for _ in range(self.train_steps):
                pick = rng.integers(0, self.data_steps, self.batch_size)
                out, cache = _mlp_forward(params, sample_x[pick])
                dout = 2.0 * (out - sample_y[pick]) / self.batch_size
                grads, _ = _mlp_backward(params, cache, dout)
                opt.step(params, grads)
            models.append(params)
        self.models_ = models
        self._plan_rng = np.random.default_rng(self.seed + 12345)
        return self

    def _check_fitted(self) -> None:
        if self.variant == "dyna":
            if self.q_ is None:
                raise RuntimeError("call fit before reading the model")
        elif self.models_ is None:
            raise RuntimeError("call fit before reading the model")

    def model_predict(self, observations, actions):
        """Ensemble mean and standard deviation of (next position, reward)."""
        self._check_fitted()
        if self.variant == "dyna":
            raise ValueError("the dyna variant has no continuous dynamics model")
        obs = np.asarray(observations, dtype=float)
        acts = np.asarray(actions, dtype=float)
        if obs.ndim == 1:
            obs = obs.reshape(-1, 1)
        if acts.ndim == 1:
            acts = acts.reshape(-1, 1)
        if obs.ndim != 2 or obs.shape[1] != 1 or acts.shape != (len(obs), 1):
            raise ValueError("observations and actions must have shapes (n, 1)")
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(acts)):
            raise ValueError("observations and actions must be finite")
        inputs = np.concatenate([obs, acts], axis=1)
        members = self.models_[:1] if self.variant == "learned_model" else self.models_
        preds = np.stack([_mlp_forward(member, inputs)[0] for member in members])
        return preds.mean(axis=0), preds.std(axis=0)

    def plan_scores(self, observation: float, sequences: np.ndarray, penalty: float):
        """Discounted model scores of candidate action sequences from `observation`."""
        self._check_fitted()
        if self.variant == "dyna":
            raise ValueError("the dyna variant does not plan with action sequences")
        obs_value = _finite_float(observation, "observation")
        seqs = np.asarray(sequences, dtype=float)
        if seqs.ndim != 2 or seqs.shape[0] < 1 or seqs.shape[1] < 1:
            raise ValueError("sequences must have shape (candidates, horizon)")
        if not np.all(np.isfinite(seqs)):
            raise ValueError("sequences must be finite")
        beta = _nonnegative_float(penalty, "penalty")
        count, horizon = seqs.shape
        states = np.full((count, 1), obs_value)
        total = np.zeros(count)
        discount = 1.0
        for step in range(horizon):
            mean, std = self.model_predict(states, seqs[:, step : step + 1])
            total += discount * (mean[:, 1] - beta * std[:, 0])
            states = np.clip(mean[:, 0:1], -2.0, 2.0)
            discount *= self.gamma
        return total

    def predict_action(self, observation) -> float:
        """Return the planned first action for a scalar observation."""
        self._check_fitted()
        if self.variant == "dyna":
            state = int(observation)
            if state < 0 or state >= len(self.q_):
                raise ValueError("state out of range for the corridor")
            return float(int(np.argmax(self.q_[state])))
        value = _finite_float(observation, "observation")
        rng = self._plan_rng
        beta = self.penalty if self.variant == "mopo" else 0.0
        if self.variant == "mpc":
            centre = np.zeros(self.horizon)
            spread = np.full(self.horizon, 0.7)
            best_first = 0.0
            for _ in range(self.cem_iterations):
                seqs = np.clip(
                    rng.normal(centre, spread, (self.candidates, self.horizon)),
                    -1.0,
                    1.0,
                )
                scores = self.plan_scores(value, seqs, 0.0)
                elite_idx = np.argsort(scores)[-self.cem_elites :]
                elites = seqs[elite_idx]
                best_first = float(seqs[int(np.argmax(scores)), 0])
                centre = elites.mean(axis=0)
                spread = np.maximum(elites.std(axis=0), 0.05)
            return float(np.clip(best_first, -1.0, 1.0))
        seqs = rng.uniform(-1.0, 1.0, (self.candidates, self.horizon))
        scores = self.plan_scores(value, seqs, beta)
        return float(np.clip(seqs[int(np.argmax(scores)), 0], -1.0, 1.0))


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _rollout(agent: ModelBasedRL, start: float, seed: int = 3) -> float:
    env = PointMass(seed=seed)
    env.x = float(start)
    env.count = 0
    total = 0.0
    for _ in range(25):
        action = agent.predict_action(float(env.x))
        _, reward, _ = env.step(action)
        total += reward
    return total


def main() -> None:
    print("== dyna corridor (13 states, optimal policy always right) ==")
    planned = {}
    for planning in (0, 30):
        agent = ModelBasedRL(variant="dyna", dyna_planning=planning).fit(
            Corridor(n_states=13, seed=0)
        )
        planned[planning] = agent
        policy = [int(np.argmax(agent.q_[s])) for s in range(1, 12)]
        print(
            f"  planning {planning:2d}  steps to optimal {agent.steps_to_optimal_}"
            f"  cumulative reward {agent.cumulative_reward_:+.2f}"
            f"  model entries {len(agent.model_)}"
        )
        assert agent.steps_to_optimal_ is not None
        assert all(action == 1 for action in policy)
    assert planned[30].steps_to_optimal_ <= planned[0].steps_to_optimal_
    assert planned[30].cumulative_reward_ > planned[0].cumulative_reward_

    print("== learned dynamics on the point mass ==")
    common = {
        "gamma": 0.9,
        "data_steps": 2500,
        "ensemble_size": 5,
        "hidden": 32,
        "train_steps": 1200,
        "batch_size": 64,
        "lr": 0.003,
        "seed": 0,
    }
    agents = {}
    for variant in ("learned_model", "mpc", "mopo"):
        agent = ModelBasedRL(variant=variant, **common).fit(PointMass(seed=0))
        agents[variant] = agent
        print(
            f"  {variant:15s} trained {len(agent.models_)} models"
            f" on {agent.data_size_} transitions"
        )

    test_env = PointMass(seed=999)
    test_rng = np.random.default_rng(1)
    test_x, test_a, test_next, test_r = [], [], [], []
    obs = test_env.reset()
    for _ in range(500):
        action = float(test_rng.uniform(-1.0, 1.0))
        nxt, reward, done = test_env.step(action)
        test_x.append(float(obs[0]))
        test_a.append(action)
        test_next.append(float(nxt[0]))
        test_r.append(reward)
        obs = test_env.reset() if done else nxt
    mean_pred, std_pred = agents["mpc"].model_predict(
        np.array(test_x).reshape(-1, 1), np.array(test_a).reshape(-1, 1)
    )
    next_rmse = float(np.sqrt(np.mean((mean_pred[:, 0] - test_next) ** 2)))
    reward_rmse = float(np.sqrt(np.mean((mean_pred[:, 1] - test_r) ** 2)))
    print(f"  held-out RMSE next position {next_rmse:.3f}, reward {reward_rmse:.3f}")
    print(f"  ensemble disagreement mean std {float(std_pred.mean()):.3f}")
    assert next_rmse < 0.08, next_rmse
    assert reward_rmse < 0.25, reward_rmse
    assert float(std_pred[:, 0].mean()) > 0.0

    seqs = np.random.default_rng(7).uniform(-1.0, 1.0, (64, 6))
    plain = agents["mopo"].plan_scores(0.5, seqs, 0.0)
    penalised = agents["mopo"].plan_scores(0.5, seqs, 20.0)
    assert np.all(penalised <= plain + 1e-12)
    assert float(penalised.mean()) < float(plain.mean())
    print("  uncertainty penalty never raises a sequence score: True")

    starts = (-1.5, -0.75, 0.75, 1.5)
    zero_env = PointMass(seed=3)
    zero_total = 0.0
    for start in starts:
        zero_env.x = start
        zero_env.count = 0
        for _ in range(25):
            _, reward, _ = zero_env.step(0.0)
            zero_total += reward
    zero_mean = zero_total / len(starts)
    print(f"== planned rollouts (zero policy mean {zero_mean:.3f}) ==")
    for variant in ("learned_model", "mpc", "mopo"):
        returns = [_rollout(agents[variant], start) for start in starts]
        mean_return = float(np.mean(returns))
        print(
            f"  {variant:15s} returns {[round(r, 2) for r in returns]}"
            f"  mean {mean_return:.3f}"
        )
        assert mean_return > -3.0, (variant, mean_return)
        assert mean_return > zero_mean + 5.0, (variant, mean_return)

    small = {**common, "data_steps": 300, "train_steps": 60, "ensemble_size": 2}
    first = ModelBasedRL(variant="mpc", **small).fit(PointMass(seed=0))
    again = ModelBasedRL(variant="mpc", **small).fit(PointMass(seed=0))
    probe_obs = np.array([[0.5], [-1.0]])
    probe_act = np.array([[0.25], [-0.5]])
    mean_a, _ = first.model_predict(probe_obs, probe_act)
    mean_b, _ = again.model_predict(probe_obs, probe_act)
    assert np.array_equal(mean_a, mean_b)
    other = ModelBasedRL(variant="mpc", **{**small, "seed": 1}).fit(PointMass(seed=0))
    mean_c, _ = other.model_predict(probe_obs, probe_act)
    assert not np.array_equal(mean_c, mean_a)

    refused = 0
    bad_calls = [
        lambda: ModelBasedRL(variant="sac"),
        lambda: ModelBasedRL(horizon=0),
        lambda: ModelBasedRL(candidates=0),
        lambda: ModelBasedRL(cem_elites=200),
        lambda: ModelBasedRL(penalty=-1.0),
        lambda: ModelBasedRL(gamma=1.0),
        lambda: ModelBasedRL(ensemble_size=0),
        lambda: ModelBasedRL(dyna_planning=-1),
        lambda: ModelBasedRL(alpha=0.0),
        lambda: ModelBasedRL(epsilon=1.5),
        lambda: ModelBasedRL(data_steps=0),
        lambda: ModelBasedRL(train_steps=0),
        lambda: ModelBasedRL().fit(object()),
        lambda: ModelBasedRL(variant="dyna").fit(PointMass(seed=0)),
        lambda: ModelBasedRL().predict_action(0.0),
        lambda: ModelBasedRL().model_predict(np.array([[0.0]]), np.array([[0.0]])),
        lambda: planned[30].predict_action(99),
        lambda: planned[30].model_predict(np.array([[0.0]]), np.array([[0.0]])),
        lambda: Corridor(n_states=2),
        lambda: Corridor().step(2),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  dyna planning reaches the optimal corridor policy sooner: True")
    print("  learned model predicts held-out transitions accurately: True")
    print("  uncertainty penalty lowers every sequence score: True")
    print("  all planned controllers beat the zero policy clearly: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("model_based demo passed")


if __name__ == "__main__":
    main()
