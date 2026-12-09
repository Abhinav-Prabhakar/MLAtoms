"""Deep Q-networks — replay, targets, duelling, prioritised, C51, Rainbow-lite.

Chapter:   18-reinforcement-learning
Companion: dqn.md
Tier 1 · 7 variants: dqn, double_dqn, dueling, prioritized, n_step_dqn,
        c51, rainbow_lite
"""

from __future__ import annotations

from collections import deque

import numpy as np

VARIANTS = (
    "dqn",
    "double_dqn",
    "dueling",
    "prioritized",
    "n_step_dqn",
    "c51",
    "rainbow_lite",
)

DOUBLE = ("double_dqn", "rainbow_lite")
DUELLING = ("dueling", "rainbow_lite")
DISTRIBUTIONAL = ("c51", "rainbow_lite")
PRIORITISED = ("prioritized", "rainbow_lite")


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


def _probability(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    lower = 0.0 if not positive else 1e-12
    if not np.isfinite(number) or number < lower or number > 1.0:
        message = (
            f"{name} must lie in (0, 1]"
            if positive
            else f"{name} must lie in [0, 1]"
        )
        raise ValueError(message)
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


class Corridor:
    """A six-state corridor with a pit on the left and a goal on the right.

    States 1 to 4 are non-terminal. Action 0 moves left, action 1 moves right.
    Entering state 0 gives -1; entering state 5 gives +1; any other move costs
    0.01. An episode ends on entering 0 or 5. With `random_start` the episode
    begins uniformly in states 1 to 4; otherwise it begins at state 2.
    """

    def __init__(self, *, random_start: bool = False, seed: int = 0) -> None:
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.n_states = 6
        self.n_actions = 2
        self.start = 2
        self.state = self.start
        self.random_start = bool(random_start)
        self.rng = np.random.default_rng(seed)

    def reset(self) -> int:
        if self.random_start:
            self.state = int(self.rng.integers(1, 5))
        else:
            self.state = self.start
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]:
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        state = self.state
        nxt = state - 1 if action == 0 else state + 1
        if nxt <= 0:
            return 0, -1.0, True
        if nxt >= 5:
            return 5, 1.0, True
        self.state = nxt
        return nxt, -0.01, False


class Replay:
    """A ring buffer with optional proportional prioritisation."""

    def __init__(
        self,
        capacity: int,
        *,
        prioritised: bool,
        alpha: float,
        beta: float,
        rng: np.random.Generator,
    ) -> None:
        self.capacity = capacity
        self.prioritised = prioritised
        self.alpha = alpha
        self.beta = beta
        self.rng = rng
        self.states = np.zeros(capacity, dtype=int)
        self.actions = np.zeros(capacity, dtype=int)
        self.rewards = np.zeros(capacity)
        self.next_states = np.zeros(capacity, dtype=int)
        self.dones = np.zeros(capacity, dtype=bool)
        self.priorities = np.ones(capacity)
        self.size = 0
        self.position = 0
        self.max_priority = 1.0

    def add(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        index = self.position
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.dones[index] = done
        self.priorities[index] = self.max_priority if self.prioritised else 1.0
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch: int
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if self.prioritised:
            probabilities = self.priorities[: self.size] ** self.alpha
            probabilities /= probabilities.sum()
            indices = self.rng.choice(self.size, size=batch, p=probabilities)
            weights = (self.size * probabilities[indices]) ** (-self.beta)
            weights /= weights.max()
        else:
            indices = self.rng.integers(0, self.size, size=batch)
            weights = np.ones(batch)
        batch_data = {
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
        }
        return batch_data, indices, weights

    def update_priorities(self, indices: np.ndarray, errors: np.ndarray) -> None:
        self.priorities[indices] = errors + 1e-6
        self.max_priority = max(self.max_priority, float(errors.max()))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=-1, keepdims=True)


class DQN:
    """A one-hidden-layer Q-network with the standard DQN stabilisers.

    Parameters
    ----------
    variant : one of VARIANTS
        `dqn` is the baseline. `double_dqn` decouples action selection from
        evaluation. `dueling` adds value and advantage streams. `prioritized`
        samples transitions by TD error. `n_step_dqn` uses three-step returns.
        `c51` predicts a distribution over 51 atoms. `rainbow_lite` combines
        double, duelling, prioritised replay, three-step returns and C51.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    lr : float, default 0.005
        Adam step size.
    hidden : int, default 32
        Width of the ReLU layer.
    batch_size : int, default 32
        Transitions per gradient step.
    buffer_size : int, default 2000
        Replay capacity.
    warmup : int, default 200
        Transitions collected before the first update.
    steps : int, default 6000
        Environment steps.
    target_sync : int, default 100
        Steps between target-network copies.
    epsilon : float, default 0.3
        Exploration rate of the fixed behaviour policy.
    n_step : int, default 3
        Return length for `n_step_dqn` and `rainbow_lite`; other variants use
        one-step returns regardless of this value.
    atoms : int, default 51
        Support size for the distributional variants.
    v_min, v_max : float, default -1.2, 1.2
        Support bounds for the distributional variants.
    priority_alpha, priority_beta : float, default 0.6, 0.4
        Prioritisation exponent and importance-sampling exponent.
    seed : int, default 0
        Seed for initialisation, replay and exploration.
    """

    def __init__(
        self,
        variant: str = "dqn",
        *,
        gamma: float = 0.9,
        lr: float = 0.005,
        hidden: int = 32,
        batch_size: int = 32,
        buffer_size: int = 2000,
        warmup: int = 200,
        steps: int = 6000,
        target_sync: int = 100,
        epsilon: float = 0.3,
        n_step: int = 3,
        atoms: int = 51,
        v_min: float = -1.2,
        v_max: float = 1.2,
        priority_alpha: float = 0.6,
        priority_beta: float = 0.4,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(hidden, (int, np.integer)) or isinstance(hidden, bool):
            raise ValueError("hidden must be an integer")
        if hidden < 1:
            raise ValueError("hidden must be positive")
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if not isinstance(atoms, (int, np.integer)) or isinstance(atoms, bool):
            raise ValueError("atoms must be an integer")
        if atoms < 2:
            raise ValueError("atoms must be at least two")
        v_min = float(v_min)
        v_max = float(v_max)
        if not np.isfinite(v_min) or not np.isfinite(v_max) or v_min >= v_max:
            raise ValueError("the support needs finite v_min < v_max")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.lr = _positive_float(lr, "lr")
        self.hidden = int(hidden)
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.buffer_size = _positive_int(buffer_size, "buffer_size")
        self.warmup = _positive_int(warmup, "warmup")
        self.steps = _positive_int(steps, "steps")
        if self.warmup > self.steps:
            raise ValueError("warmup must not exceed steps")
        if self.warmup > self.buffer_size:
            raise ValueError("warmup must not exceed buffer_size")
        self.target_sync = _positive_int(target_sync, "target_sync")
        self.epsilon = _probability(epsilon, "epsilon")
        n_step = _positive_int(n_step, "n_step")
        self.n_step = n_step if variant in ("n_step_dqn", "rainbow_lite") else 1
        self.atoms = int(atoms)
        self.v_min = v_min
        self.v_max = v_max
        self.support = np.linspace(v_min, v_max, self.atoms)
        self.delta = (v_max - v_min) / (self.atoms - 1)
        self.priority_alpha = _probability(priority_alpha, "priority_alpha")
        self.priority_beta = _probability(priority_beta, "priority_beta")
        self.seed = int(seed)
        self.double = variant in DOUBLE
        self.duelling = variant in DUELLING
        self.distributional = variant in DISTRIBUTIONAL
        self.prioritised = variant in PRIORITISED
        self.params_: dict[str, np.ndarray] | None = None
        self.target_: dict[str, np.ndarray] | None = None
        self.replay_: Replay | None = None
        self.n_states_: int | None = None
        self.n_actions_: int | None = None
        self.updates_: int = 0
        self.transitions_: int = 0
        self.episodes_: int = 0
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._t: int = 0
        self._pending: deque = deque()

    def _init_params(self, n_states: int, n_actions: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / n_states), (n_states, self.hidden)),
            "b1": np.zeros(self.hidden),
        }
        scale = 1.0 / np.sqrt(self.hidden)
        if self.duelling:
            if self.distributional:
                params["Wv"] = rng.normal(0.0, scale, (self.hidden, self.atoms))
                params["bv"] = np.zeros(self.atoms)
                params["Wa"] = rng.normal(
                    0.0, scale, (self.hidden, n_actions * self.atoms)
                )
                params["ba"] = np.zeros(n_actions * self.atoms)
            else:
                params["Wv"] = rng.normal(0.0, scale, (self.hidden, 1))
                params["bv"] = np.zeros(1)
                params["Wa"] = rng.normal(0.0, scale, (self.hidden, n_actions))
                params["ba"] = np.zeros(n_actions)
        elif self.distributional:
            params["W2"] = rng.normal(
                0.0, scale, (self.hidden, n_actions * self.atoms)
            )
            params["b2"] = np.zeros(n_actions * self.atoms)
        else:
            params["W2"] = rng.normal(0.0, scale, (self.hidden, n_actions))
            params["b2"] = np.zeros(n_actions)
        return params

    def _forward(
        self, params: dict[str, np.ndarray], states: np.ndarray
    ) -> tuple[np.ndarray, dict]:
        batch = len(states)
        x = np.zeros((batch, self.n_states_))
        x[np.arange(batch), states] = 1.0
        z = x @ params["W1"] + params["b1"]
        h = np.maximum(z, 0.0)
        cache = {"x": x, "z": z, "h": h}
        if self.duelling:
            v = h @ params["Wv"] + params["bv"]
            a = h @ params["Wa"] + params["ba"]
            if self.distributional:
                v = v.reshape(batch, 1, self.atoms)
                a = a.reshape(batch, self.n_actions_, self.atoms)
                logits = v + a - a.mean(axis=1, keepdims=True)
                return _softmax(logits), cache
            a = a.reshape(batch, self.n_actions_)
            return v + a - a.mean(axis=1, keepdims=True), cache
        out = h @ params["W2"] + params["b2"]
        if self.distributional:
            logits = out.reshape(batch, self.n_actions_, self.atoms)
            return _softmax(logits), cache
        return out, cache

    def _backward(
        self, cache: dict, dout: np.ndarray
    ) -> dict[str, np.ndarray]:
        x, z, h = cache["x"], cache["z"], cache["h"]
        batch = len(h)
        grads: dict[str, np.ndarray] = {}
        if self.duelling:
            if self.distributional:
                dv = dout.sum(axis=1)
                da = dout - dout.mean(axis=1, keepdims=True)
                grads["Wv"] = h.T @ dv
                grads["bv"] = dv.sum(axis=0)
                flat = da.reshape(batch, -1)
                grads["Wa"] = h.T @ flat
                grads["ba"] = flat.sum(axis=0)
                dh = dv @ self.params_["Wv"].T + flat @ self.params_["Wa"].T
            else:
                dv = dout.sum(axis=1, keepdims=True)
                da = dout - dout.mean(axis=1, keepdims=True)
                grads["Wv"] = h.T @ dv
                grads["bv"] = dv.sum(axis=0)
                grads["Wa"] = h.T @ da
                grads["ba"] = da.sum(axis=0)
                dh = dv @ self.params_["Wv"].T + da @ self.params_["Wa"].T
        else:
            flat = dout.reshape(batch, -1)
            grads["W2"] = h.T @ flat
            grads["b2"] = flat.sum(axis=0)
            dh = flat @ self.params_["W2"].T
        dz = dh * (z > 0.0)
        grads["W1"] = x.T @ dz
        grads["b1"] = dz.sum(axis=0)
        return grads

    def _adam(self, grads: dict[str, np.ndarray]) -> None:
        self._t += 1
        for key, value in self.params_.items():
            self._m[key] = 0.9 * self._m[key] + 0.1 * grads[key]
            self._v[key] = 0.999 * self._v[key] + 0.001 * grads[key] ** 2
            first = self._m[key] / (1.0 - 0.9**self._t)
            second = self._v[key] / (1.0 - 0.999**self._t)
            value -= self.lr * first / (np.sqrt(second) + 1e-8)

    def _store(
        self, state: int, action: int, reward: float, next_state: int, done: bool
    ) -> None:
        if self.n_step == 1:
            self.replay_.add(state, action, reward, next_state, done)
            return
        self._pending.append((state, action, reward, next_state, done))
        if done:
            while self._pending:
                self._emit(len(self._pending), True)
        elif len(self._pending) == self.n_step:
            self._emit(self.n_step, False)

    def _emit(self, horizon: int, terminal: bool) -> None:
        state, action = self._pending[0][0], self._pending[0][1]
        total = 0.0
        power = 1.0
        for index in range(horizon):
            total += power * self._pending[index][2]
            power *= self.gamma
        next_state = self._pending[horizon - 1][3]
        self.replay_.add(state, action, total, next_state, terminal)
        self._pending.popleft()

    def _project(
        self, rewards: np.ndarray, next_probs: np.ndarray, dones: np.ndarray
    ) -> np.ndarray:
        target = np.zeros_like(next_probs)
        live = ~dones
        if np.any(live):
            atoms = np.clip(
                rewards[live, None] + self.gamma**self.n_step * self.support,
                self.v_min,
                self.v_max,
            )
            lower = np.clip(
                np.floor((atoms - self.v_min) / self.delta).astype(int),
                0,
                self.atoms - 1,
            )
            upper = np.clip(lower + 1, 0, self.atoms - 1)
            fraction = (atoms - self.v_min) / self.delta - lower
            rows = np.where(live)[0][:, None]
            np.add.at(target, (rows, lower), next_probs[live] * (1.0 - fraction))
            np.add.at(target, (rows, upper), next_probs[live] * fraction)
        if np.any(dones):
            position = np.clip(rewards[dones], self.v_min, self.v_max)
            position = (position - self.v_min) / self.delta
            lower = np.clip(np.floor(position).astype(int), 0, self.atoms - 1)
            upper = np.clip(lower + 1, 0, self.atoms - 1)
            fraction = position - lower
            rows = np.where(dones)[0]
            np.add.at(target, (rows, lower), 1.0 - fraction)
            np.add.at(target, (rows, upper), fraction)
        return target

    def _targets(
        self, next_states: np.ndarray, rewards: np.ndarray, dones: np.ndarray
    ) -> np.ndarray:
        next_values, _ = self._forward(self.target_, next_states)
        rows = np.arange(len(next_states))
        if self.double:
            online, _ = self._forward(self.params_, next_states)
            best = (
                (online @ self.support).argmax(axis=1)
                if self.distributional
                else online.argmax(axis=1)
            )
        else:
            best = (
                (next_values @ self.support).argmax(axis=1)
                if self.distributional
                else next_values.argmax(axis=1)
            )
        if self.distributional:
            return self._project(rewards, next_values[rows, best], dones)
        bootstrap = next_values[rows, best]
        return rewards + self.gamma**self.n_step * bootstrap * (~dones)

    def fit(self, env: Corridor) -> DQN:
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
        self.n_states_ = n_states
        self.n_actions_ = n_actions
        rng = np.random.default_rng(self.seed)
        self.replay_ = Replay(
            self.buffer_size,
            prioritised=self.prioritised,
            alpha=self.priority_alpha,
            beta=self.priority_beta,
            rng=rng,
        )
        self.params_ = self._init_params(n_states, n_actions)
        self.target_ = {key: value.copy() for key, value in self.params_.items()}
        self._m = {key: np.zeros_like(value) for key, value in self.params_.items()}
        self._v = {key: np.zeros_like(value) for key, value in self.params_.items()}
        self._t = 0
        self._pending.clear()
        self.updates_ = 0
        self.transitions_ = 0
        self.episodes_ = 0
        state = int(env.reset())
        for step in range(self.steps):
            action = self._behaviour(state, rng)
            next_state, reward, done = env.step(action)
            if not isinstance(next_state, (int, np.integer)):
                raise ValueError("env.step must return an integer next state")
            next_state = int(next_state)
            if not 0 <= next_state < n_states:
                raise ValueError("env.step returned an invalid next state")
            if not np.isfinite(reward):
                raise ValueError("env.step must return a finite reward")
            self._store(state, action, float(reward), next_state, bool(done))
            self.transitions_ += 1
            state = int(env.reset()) if done else next_state
            if done:
                self.episodes_ += 1
            if self.replay_.size >= self.warmup:
                self._update()
            if (step + 1) % self.target_sync == 0:
                self.target_ = {
                    key: value.copy() for key, value in self.params_.items()
                }
        return self

    def _behaviour(self, state: int, rng: np.random.Generator) -> int:
        if rng.random() < self.epsilon:
            return int(rng.integers(0, self.n_actions_))
        values, _ = self._forward(self.params_, np.asarray([state]))
        if self.distributional:
            values = values @ self.support
        return int(values[0].argmax())

    def _update(self) -> None:
        batch, indices, weights = self.replay_.sample(self.batch_size)
        states = batch["states"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_states = batch["next_states"]
        dones = batch["dones"]
        rows = np.arange(len(states))
        target = self._targets(next_states, rewards, dones)
        output, cache = self._forward(self.params_, states)
        if self.distributional:
            chosen = output[rows, actions]
            errors = -np.sum(target * np.log(chosen + 1e-8), axis=1)
            dout = np.zeros_like(output)
            dout[rows, actions] = (
                (chosen - target) * weights[:, None] / len(states)
            )
        else:
            delta = output[rows, actions] - target
            errors = np.abs(delta)
            dout = np.zeros_like(output)
            dout[rows, actions] = np.clip(delta, -1.0, 1.0) * weights / len(states)
        grads = self._backward(cache, dout)
        self._adam(grads)
        if self.prioritised:
            self.replay_.update_priorities(indices, errors)
        self.updates_ += 1

    def _check_states(self, states) -> np.ndarray:
        self._require_fitted()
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

    def q_values(self, states) -> np.ndarray:
        """Return the expected action values for the given states."""
        states = self._check_states(states)
        output, _ = self._forward(self.params_, states)
        return output @ self.support if self.distributional else output

    def probabilities(self, states) -> np.ndarray:
        """Return the atom probabilities for distributional variants."""
        if not self.distributional:
            raise ValueError("probabilities() needs a distributional variant")
        states = self._check_states(states)
        output, _ = self._forward(self.params_, states)
        return output

    def _require_fitted(self) -> None:
        if self.params_ is None:
            raise RuntimeError("call fit before reading values")


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _optimal_values(gamma: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros(6)
    for _ in range(10_000):
        q = np.zeros((6, 2))
        for state in range(1, 5):
            q[state, 0] = -1.0 if state == 1 else -0.01 + gamma * values[state - 1]
            q[state, 1] = 1.0 if state == 4 else -0.01 + gamma * values[state + 1]
        updated = q.max(axis=1)
        if float(np.max(np.abs(updated - values))) < 1e-14:
            return q, updated
        values = updated
    raise RuntimeError("value iteration did not converge")


def main() -> None:
    env = Corridor()
    gamma = 0.9
    exact, values = _optimal_values(gamma)
    common = {
        "gamma": gamma,
        "lr": 0.003,
        "hidden": 32,
        "batch_size": 64,
        "buffer_size": 2000,
        "warmup": 200,
        "steps": 8000,
        "target_sync": 100,
        "epsilon": 0.05,
        "priority_alpha": 0.4,
        "seed": 0,
    }
    print("== corridor ==")
    print(f"  {env.n_states} states, {env.n_actions} actions, gamma {gamma}")
    print("  pit -1 at state 0, goal +1 at state 5, step -0.01")
    print(f"  optimal values 1..4: {np.array2string(values[1:5], precision=4)}")
    print("  episodes start uniformly in states 1..4")

    def fresh() -> Corridor:
        return Corridor(random_start=True, seed=0)

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = DQN(variant=variant, **common).fit(fresh())
        models[variant] = model
        estimate = model.q_values(np.arange(1, 5))
        error = float(np.max(np.abs(estimate - exact[1:5])))
        print(
            f"  {variant:15s} max error {error:.5f}"
            f"  updates {model.updates_}"
            f"  transitions {model.transitions_}"
        )
        assert error < 0.05, (variant, error)
        assert np.all(np.isfinite(estimate))
        assert model.updates_ > 0

    dqn = models["dqn"]
    double = models["double_dqn"]
    dueling = models["dueling"]
    prioritized = models["prioritized"]
    n_step = models["n_step_dqn"]
    c51 = models["c51"]
    rainbow = models["rainbow_lite"]

    assert double.double and not dqn.double
    assert dueling.duelling and not dqn.duelling
    assert prioritized.prioritised and not dqn.prioritised
    assert n_step.n_step == 3 and dqn.n_step == 1
    assert c51.distributional and not dqn.distributional
    assert rainbow.double and rainbow.duelling and rainbow.prioritised
    assert rainbow.distributional and rainbow.n_step == 3

    probs = c51.probabilities(np.arange(1, 5))
    assert probs.shape == (4, 2, 51)
    assert np.allclose(probs.sum(axis=2), 1.0, atol=1e-12)
    assert np.all(probs >= 0.0)
    assert np.allclose(c51.q_values([1, 2, 3, 4]), probs @ c51.support)

    spread = prioritized.replay_.priorities[: prioritized.replay_.size]
    assert float(spread.max()) > float(spread.min()) * 1.1

    assert np.all(np.diff(dueling.q_values([1, 2, 3, 4])[:, 1]) > 0.0)
    assert np.all(np.diff(c51.q_values([1, 2, 3, 4])[:, 1]) > 0.0)

    again = DQN(variant="dqn", **common).fit(fresh())
    assert np.array_equal(again.replay_.states, dqn.replay_.states)
    assert np.array_equal(again.q_values([1, 2, 3, 4]), dqn.q_values([1, 2, 3, 4]))
    different = DQN(variant="dqn", **{**common, "seed": 1}).fit(fresh())
    assert not np.array_equal(different.replay_.states, dqn.replay_.states)

    refused = 0
    bad_calls = [
        lambda: DQN(variant="ddqn"),
        lambda: DQN(gamma=1.0),
        lambda: DQN(lr=0.0),
        lambda: DQN(hidden=0),
        lambda: DQN(batch_size=0),
        lambda: DQN(buffer_size=0),
        lambda: DQN(warmup=0),
        lambda: DQN(warmup=9000),
        lambda: DQN(warmup=3000, buffer_size=2000, steps=6000),
        lambda: DQN(steps=0),
        lambda: DQN(target_sync=0),
        lambda: DQN(epsilon=1.5),
        lambda: DQN(n_step=0),
        lambda: DQN(atoms=1),
        lambda: DQN(v_min=1.0, v_max=-1.0),
        lambda: DQN(priority_alpha=1.5),
        lambda: DQN(priority_beta=1.5),
        lambda: DQN(seed=-1),
        lambda: DQN().fit(object()),
        lambda: DQN().q_values([0]),
        lambda: dqn.probabilities([0]),
        lambda: dqn.q_values([6]),
        lambda: dqn.q_values([0.5]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print(f"  mean optimal value over starts {values[1:5].mean():+.4f}")
    print("  all seven variants within 0.05 of Q*: True")
    print("  C51 probabilities sum to one: True")
    print("  prioritised replay has non-uniform priorities: True")
    print("  duelling and C51 values rise towards the goal: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("dqn demo passed")


if __name__ == "__main__":
    main()
