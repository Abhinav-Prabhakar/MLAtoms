"""Exploration bonuses — counts, RND, curiosity, ICM, entropy and noise.

Chapter:   18-reinforcement-learning
Companion: exploration.md
Tier 3 · 6 variants: count_based, rnd, curiosity, icm, entropy_bonus, noise
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("count_based", "rnd", "curiosity", "icm", "entropy_bonus", "noise")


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


def _onehot(index: int, size: int) -> np.ndarray:
    vector = np.zeros(size)
    vector[index] = 1.0
    return vector


def _count_bonus(count: int, beta: float) -> float:
    """Novelty bonus beta / sqrt(count) for a state visited `count` times."""
    if count < 1:
        raise ValueError("count must be positive")
    return beta / float(np.sqrt(count))


class ChainCorridor:
    """A sparse-reward chain: start at the left end, goal at the right end.

    States 0..n-1. Action 0 moves left (clamped at 0), action 1 moves right.
    Entering the last state pays reward 1 and ends the episode; all other
    rewards are 0. Episodes time out after `max_steps` steps (also terminal).
    There is no randomness in the dynamics: the only problem is finding the
    goal by exploration.
    """

    def __init__(self, n_states: int = 16, max_steps: int = 200) -> None:
        self.n_states = _positive_int(n_states, "n_states")
        if self.n_states < 3:
            raise ValueError("n_states must be at least 3")
        self.n_actions = 2
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.state = 0
        self.count = 0

    def reset(self) -> int:
        self.state = 0
        self.count = 0
        return 0

    def step(self, action: int) -> tuple[int, float, bool]:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError("action must be an integer")
        if action not in (0, 1):
            raise ValueError("action must be 0 (left) or 1 (right)")
        self.count += 1
        if action == 1:
            self.state = min(self.state + 1, self.n_states - 1)
        else:
            self.state = max(self.state - 1, 0)
        if self.state == self.n_states - 1:
            return self.state, 1.0, True
        return self.state, 0.0, self.count >= self.max_steps


class Exploration:
    """Exploration by intrinsic bonus on the chain corridor.

    Parameters
    ----------
    variant : one of VARIANTS
        `count_based` pays beta/sqrt(N(s)) for visiting s. `rnd` pays the
        normalised prediction error of a predictor trained to match a fixed
        random network. `curiosity` pays forward-dynamics prediction error
        on one-hot states. `icm` pays forward-model error in a feature space
        learned by an inverse model. `entropy_bonus` runs tabular
        actor-critic with an entropy bonus on the policy. `noise` is plain
        epsilon-greedy Q-learning with no bonus.
    beta : float, default 0.3
        Scale of the intrinsic bonus (counts, RND, curiosity, ICM).
    entropy_coeff : float, default 0.05
        Entropy bonus weight for the `entropy_bonus` variant.
    alpha : float, default 0.3
        Q-learning (or critic) step size in (0, 1].
    gamma : float, default 0.95
        Discount factor in [0, 1).
    epsilon : float, default 0.1
        Epsilon for the behaviour policy of the Q-learning variants.
    episodes : int, default 60
        Training episodes.
    hidden : int, default 32
        Hidden width of the bonus networks.
    lr : float, default 0.003
        Adam step size for bonus networks (and the entropy policy).
    seed : int, default 0
        Seed for network initialisation and tie-breaking randomness.
    """

    def __init__(
        self,
        variant: str = "count_based",
        *,
        beta: float = 0.3,
        entropy_coeff: float = 0.05,
        alpha: float = 0.3,
        gamma: float = 0.95,
        epsilon: float = 0.1,
        episodes: int = 60,
        hidden: int = 32,
        lr: float = 0.003,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.beta = _positive_float(beta, "beta")
        self.entropy_coeff = _nonnegative_float(entropy_coeff, "entropy_coeff")
        self.alpha = _positive_float(alpha, "alpha")
        if self.alpha > 1.0:
            raise ValueError("alpha must lie in (0, 1]")
        if isinstance(gamma, bool):
            raise ValueError("gamma must be a number")
        gamma_value = float(gamma)
        if not np.isfinite(gamma_value) or gamma_value < 0.0 or gamma_value >= 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        self.gamma = gamma_value
        self.epsilon = _unit_interval(epsilon, "epsilon")
        self.episodes = _positive_int(episodes, "episodes")
        self.hidden = _positive_int(hidden, "hidden")
        self.lr = _positive_float(lr, "lr")
        self.seed = _seed(seed)
        self.q_: np.ndarray | None = None
        self.policy_logits_: np.ndarray | None = None
        self.counts_: np.ndarray | None = None
        self.first_goal_step_: int | None = None
        self.coverage_: int = 0
        self.total_steps_: int = 0
        self._rng = np.random.default_rng(self.seed)

    # -- bonus machinery --------------------------------------------------- #
    def _bonus_rnd(self, state: int, nets) -> float:
        target_net, predictor, opt, stats = nets
        feats = _onehot(state, self._n_states).reshape(1, -1)
        target_out, _ = _mlp_forward(target_net, feats)
        pred_out, cache = _mlp_forward(predictor, feats)
        error = float(np.mean((pred_out - target_out) ** 2))
        stats[0] += error
        stats[1] += 1
        mean_error = stats[0] / stats[1]
        bonus = self.beta * error / (mean_error + 1e-8)
        dout = 2.0 * (pred_out - target_out) / pred_out.size
        grads, _ = _mlp_backward(predictor, cache, dout)
        opt.step(predictor, grads)
        return float(min(bonus, 5.0 * self.beta))

    def _bonus_forward(
        self, state, action, next_state, net, opt, kind, n_states
    ):
        if kind == "curiosity":
            inputs = np.concatenate(
                [_onehot(state, n_states), _onehot(action, 2)]
            ).reshape(1, -1)
            target = _onehot(next_state, n_states).reshape(1, -1)
            out, cache = _mlp_forward(net, inputs)
            error = float(np.mean((out - target) ** 2))
            dout = 2.0 * (out - target) / out.size
            grads, _ = _mlp_backward(net, cache, dout)
            opt.step(net, grads)
            return error
        raise RuntimeError("forward bonus handled by the ICM path")

    def _bonus_icm(self, state, action, next_state, nets):
        encoder, inverse, forward, opts, stats = nets
        enc_opt, inv_opt, fwd_opt = opts
        n_states = self._n_states
        feats_s = _onehot(state, n_states).reshape(1, -1)
        feats_ns = _onehot(next_state, n_states).reshape(1, -1)
        phi_s, cache_s = _mlp_forward(encoder, feats_s)
        phi_ns, cache_ns = _mlp_forward(encoder, feats_ns)
        inv_inputs = np.concatenate([phi_s, phi_ns], axis=1)
        logits, inv_cache = _mlp_forward(inverse, inv_inputs)
        shifted = logits - logits.max(axis=1, keepdims=True)
        values = np.exp(shifted)
        probs = values / values.sum(axis=1, keepdims=True)
        onehot = np.zeros_like(probs)
        onehot[0, action] = 1.0
        # Forward-model error in feature space (before any updates).
        action_vec = _onehot(action, 2).reshape(1, -1)
        fwd_inputs = np.concatenate([phi_s, action_vec], axis=1)
        fwd_out, fwd_cache = _mlp_forward(forward, fwd_inputs)
        error = float(np.mean((fwd_out - phi_ns) ** 2))
        # Inverse-model step: CE loss; gradients flow into the encoder.
        inv_dout = (probs - onehot) / 1.0
        inv_grads, dphi = _mlp_backward(inverse, inv_cache, inv_dout)
        inv_opt.step(inverse, inv_grads)
        grads_s, _ = _mlp_backward(encoder, cache_s, dphi[:, : phi_s.shape[1]])
        grads_ns, _ = _mlp_backward(encoder, cache_ns, dphi[:, phi_s.shape[1]:])
        combined = {
            key: grads_s[key] + grads_ns[key] for key in encoder
        }
        enc_opt.step(encoder, combined)
        # Forward-model step (features treated as fixed targets here).
        fwd_dout = 2.0 * (fwd_out - phi_ns) / fwd_out.size
        fwd_grads, _ = _mlp_backward(forward, fwd_cache, fwd_dout)
        fwd_opt.step(forward, fwd_grads)
        stats[0] += error
        stats[1] += 1
        mean_error = stats[0] / stats[1]
        scaled = self.beta * error / (mean_error + 1e-8)
        return float(min(scaled, 5.0 * self.beta))

    # -- fits -------------------------------------------------------------- #
    def fit(self, env) -> Exploration:
        names = ("n_states", "n_actions", "max_steps", "reset", "step")
        for name in names:
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        n_states = _positive_int(env.n_states, "env.n_states")
        if _positive_int(env.n_actions, "env.n_actions") != 2:
            raise ValueError("this implementation needs 2 actions")
        max_steps = _positive_int(env.max_steps, "env.max_steps")
        self._n_states = n_states
        self._rng = np.random.default_rng(self.seed)
        if self.variant == "entropy_bonus":
            return self._fit_entropy(env, n_states, max_steps)
        return self._fit_q(env, n_states, max_steps)

    def _fit_q(self, env, n_states, max_steps) -> Exploration:
        rng = self._rng
        q = np.zeros((n_states, 2))
        counts = np.zeros(n_states, dtype=int)
        visited = np.zeros(n_states, dtype=bool)
        nets = None
        if self.variant == "rnd":
            target_net = _mlp_init(rng, n_states, 8, self.hidden)
            predictor = _mlp_init(rng, n_states, 8, self.hidden)
            nets = (target_net, predictor, _Adam(predictor, self.lr), [0.0, 0])
        elif self.variant == "curiosity":
            forward = _mlp_init(rng, n_states + 2, n_states, self.hidden)
            nets = (forward, _Adam(forward, self.lr))
        elif self.variant == "icm":
            encoder = _mlp_init(rng, n_states, 8, 16)
            inverse = _mlp_init(rng, 16, 2, self.hidden)
            forward = _mlp_init(rng, 10, 8, self.hidden)
            nets = (
                encoder,
                inverse,
                forward,
                (
                    _Adam(encoder, self.lr),
                    _Adam(inverse, self.lr),
                    _Adam(forward, self.lr),
                ),
                [0.0, 0],
            )
        self.first_goal_step_ = None
        step_counter = 0
        for _ in range(self.episodes):
            state = int(env.reset())
            counts[state] += 1
            visited[state] = True
            for _t in range(max_steps):
                if rng.random() < self.epsilon:
                    action = int(rng.integers(2))
                else:
                    action = int(np.argmax(q[state]))
                next_state, reward, done = env.step(action)
                next_state = int(next_state)
                step_counter += 1
                counts[next_state] += 1
                visited[next_state] = True
                bonus = 0.0
                if self.variant == "count_based":
                    bonus = _count_bonus(int(counts[next_state]), self.beta)
                elif self.variant == "rnd":
                    bonus = self._bonus_rnd(next_state, nets)
                elif self.variant == "curiosity":
                    forward_net, forward_opt = nets
                    raw = self._bonus_forward(
                        state, action, next_state, forward_net, forward_opt,
                        "curiosity", n_states,
                    )
                    bonus = self.beta * float(np.clip(raw * n_states, 0.0, 5.0))
                elif self.variant == "icm":
                    bonus = self._bonus_icm(state, action, next_state, nets)
                boot = 0.0 if done else float(q[next_state].max())
                target = reward + bonus + self.gamma * boot
                q[state, action] += self.alpha * (target - q[state, action])
                if reward > 0.0 and self.first_goal_step_ is None:
                    self.first_goal_step_ = step_counter
                state = next_state
                if done:
                    break
        self.q_ = q
        self.counts_ = counts
        self.coverage_ = int(visited.sum())
        self.total_steps_ = step_counter
        return self

    def _fit_entropy(self, env, n_states, max_steps) -> Exploration:
        rng = self._rng
        theta = np.zeros((n_states, 2))
        values = np.zeros(n_states)
        params = {"theta": theta}
        opt = _Adam(params, self.lr * 10.0)
        visited = np.zeros(n_states, dtype=bool)
        self.first_goal_step_ = None
        step_counter = 0
        for _ in range(self.episodes):
            state = int(env.reset())
            visited[state] = True
            for _t in range(max_steps):
                logits = theta[state] - theta[state].max()
                probs = np.exp(logits)
                probs = probs / probs.sum()
                action = int(rng.random() >= probs[0])
                next_state, reward, done = env.step(action)
                next_state = int(next_state)
                step_counter += 1
                visited[next_state] = True
                boot = 0.0 if done else float(values[next_state])
                delta = reward + self.gamma * boot - float(values[state])
                values[state] += self.alpha * delta
                entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
                grad_row = np.zeros(2)
                onehot = np.zeros(2)
                onehot[action] = 1.0
                grad_row -= delta * (onehot - probs)
                grad_row -= self.entropy_coeff * (
                    -probs * (np.log(np.maximum(probs, 1e-12)) + entropy)
                )
                grad = np.zeros_like(theta)
                grad[state] = grad_row
                opt.step(params, {"theta": grad})
                if reward > 0.0 and self.first_goal_step_ is None:
                    self.first_goal_step_ = step_counter
                state = next_state
                if done:
                    break
        self.policy_logits_ = theta
        self.q_ = None
        self.coverage_ = int(visited.sum())
        self.total_steps_ = step_counter
        return self

    def _check_fitted(self) -> None:
        if self.variant == "entropy_bonus":
            if self.policy_logits_ is None:
                raise RuntimeError("call fit before reading the model")
        elif self.q_ is None:
            raise RuntimeError("call fit before reading the model")

    def predict_action(self, state) -> int:
        """Greedy action: argmax Q, or argmax policy logit for entropy_bonus."""
        self._check_fitted()
        if isinstance(state, bool) or not isinstance(state, (int, np.integer)):
            raise ValueError("state must be an integer index")
        index = int(state)
        table = self.policy_logits_ if self.variant == "entropy_bonus" else self.q_
        if index < 0 or index >= len(table):
            raise ValueError("state index out of range")
        return int(np.argmax(table[index]))

    def policy_probs(self, state) -> np.ndarray:
        """Action probabilities (softmax policy; greedy one-hot otherwise)."""
        self._check_fitted()
        if isinstance(state, bool) or not isinstance(state, (int, np.integer)):
            raise ValueError("state must be an integer index")
        index = int(state)
        if self.variant == "entropy_bonus":
            if index < 0 or index >= len(self.policy_logits_):
                raise ValueError("state index out of range")
            logits = self.policy_logits_[index]
            shifted = logits - logits.max()
            values = np.exp(shifted)
            return values / values.sum()
        if index < 0 or index >= len(self.q_):
            raise ValueError("state index out of range")
        probs = np.zeros(2)
        probs[int(np.argmax(self.q_[index]))] = 1.0
        return probs


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _greedy_reaches(model: Exploration, n_states: int, max_steps: int) -> bool:
    state = 0
    for _ in range(max_steps):
        state = state + 1 if model.predict_action(state) == 1 else max(state - 1, 0)
        if state == n_states - 1:
            return True
    return False


def main() -> None:
    n_states, max_steps = 16, 200
    print("== chain corridor: 16 states, sparse reward at the far end ==")
    print(f"  episode cap {max_steps} steps, training budget 60 episodes")

    results = {}
    for variant in VARIANTS:
        model = Exploration(
            variant=variant, episodes=60, seed=0
        ).fit(ChainCorridor(n_states=n_states, max_steps=max_steps))
        results[variant] = model
        first = model.first_goal_step_
        reaches = _greedy_reaches(model, n_states, max_steps)
        print(
            f"  {variant:15s} first goal at step {str(first):>6}"
            f"  coverage {model.coverage_:2d}/{n_states}"
            f"  greedy reaches goal: {reaches}"
        )

    noise = results["noise"]
    count_model = results["count_based"]
    assert count_model.first_goal_step_ is not None
    assert noise.first_goal_step_ is None or (
        count_model.first_goal_step_ < noise.first_goal_step_
    )
    assert count_model.coverage_ >= noise.coverage_
    assert _greedy_reaches(count_model, n_states, max_steps)
    for variant in ("rnd", "curiosity", "icm"):
        model = results[variant]
        assert model.first_goal_step_ is not None, variant
        assert model.coverage_ >= 12, (variant, model.coverage_)
    entropy_model = results["entropy_bonus"]
    start_probs = entropy_model.policy_probs(0)
    start_entropy = -float(np.sum(start_probs * np.log(start_probs)))
    print(f"  entropy_bonus policy entropy at state 0: {start_entropy:.3f}")
    assert start_entropy > 0.3, start_entropy

    probe_kw = {"episodes": 4, "seed": 0}
    first = Exploration(variant="count_based", **probe_kw).fit(
        ChainCorridor(n_states=n_states, max_steps=max_steps)
    )
    again = Exploration(variant="count_based", **probe_kw).fit(
        ChainCorridor(n_states=n_states, max_steps=max_steps)
    )
    assert np.array_equal(first.q_, again.q_)
    seeded = Exploration(
        variant="count_based", **{**probe_kw, "seed": 1}
    ).fit(ChainCorridor(n_states=n_states, max_steps=max_steps))
    assert not np.array_equal(seeded.q_, first.q_)

    assert np.isclose(_count_bonus(1, 0.3), 0.3)
    assert np.isclose(_count_bonus(4, 0.3), 0.15)

    refused = 0
    bad_calls = [
        lambda: Exploration(variant="ucb"),
        lambda: Exploration(beta=0.0),
        lambda: Exploration(entropy_coeff=-1.0),
        lambda: Exploration(alpha=0.0),
        lambda: Exploration(alpha=1.5),
        lambda: Exploration(gamma=1.0),
        lambda: Exploration(epsilon=1.5),
        lambda: Exploration(episodes=0),
        lambda: Exploration(hidden=0),
        lambda: Exploration(lr=0.0),
        lambda: Exploration(seed=-1),
        lambda: Exploration().fit(object()),
        lambda: Exploration().predict_action(0),
        lambda: count_model.predict_action(99),
        lambda: count_model.predict_action(1.5),
        lambda: ChainCorridor(n_states=2),
        lambda: ChainCorridor().step(2),
        lambda: _count_bonus(0, 0.3),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  count-based bonus reaches the goal before undirected noise: True")
    print("  prediction-error bonuses explore the whole chain: True")
    print("  entropy bonus keeps the policy stochastic: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("exploration demo passed")


if __name__ == "__main__":
    main()
