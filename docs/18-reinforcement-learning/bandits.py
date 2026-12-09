"""Bandits — epsilon-greedy, UCB, Thompson, LinUCB, EXP3 and contextual linear.

Chapter:   18-reinforcement-learning
Companion: bandits.md
Tier 1 · 7 variants: epsilon_greedy, ucb1, ucb_improved, thompson, linucb,
         exp3, contextual
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "epsilon_greedy",
    "ucb1",
    "ucb_improved",
    "thompson",
    "linucb",
    "exp3",
    "contextual",
)
CONTEXTUAL = ("linucb", "contextual")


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


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _ucb_bonus(round_index: int, pulls: int) -> float:
    """The UCB1 exploration bonus sqrt(2 log t / n)."""
    if round_index < 1 or pulls < 1:
        raise ValueError("round_index and pulls must be positive")
    return float(np.sqrt(2.0 * np.log(round_index) / pulls))


def _bernstein_bonus(variance: float, pulls: int, round_index: int) -> float:
    """The empirical Bernstein bonus used by the improved UCB variant."""
    if pulls < 1 or round_index < 2:
        raise ValueError("pulls must be positive and round_index at least two")
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("variance must be finite and non-negative")
    log_t = np.log(round_index)
    return float(
        np.sqrt(2.0 * variance * log_t / pulls) + 3.0 * log_t / pulls
    )


def _beta_update(
    alpha_post: float, beta_post: float, reward: float
) -> tuple[float, float]:
    """Add one fractional Bernoulli observation to a Beta posterior."""
    if not 0.0 <= reward <= 1.0:
        raise ValueError("reward must lie in [0, 1]")
    return alpha_post + reward, beta_post + 1.0 - reward


def _exp3_probabilities(weights: np.ndarray, mixing: float) -> np.ndarray:
    """EXP3 action probabilities: exponential weights mixed with uniform."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) == 0 or np.any(weights <= 0):
        raise ValueError("weights must be a positive one-dimensional array")
    if not 0.0 < mixing <= 1.0:
        raise ValueError("mixing must lie in (0, 1]")
    total = weights.sum()
    if not np.isfinite(total):
        scaled = weights / weights.max()
        total = scaled.sum()
        weights = scaled
    return (1.0 - mixing) * weights / total + mixing / len(weights)


def _sherman_update(inverse: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Return (A^-1 + x x^T)^-1 given A^-1, by the Sherman-Morrison formula."""
    ax = inverse @ vector
    return inverse - np.outer(ax, ax) / (1.0 + vector @ ax)


class BernoulliBandit:
    """A stationary Bernoulli bandit with known arm means for the demo."""

    def __init__(self, means, *, seed: int = 0) -> None:
        seed = _seed(seed)
        array = np.asarray(means, dtype=float)
        if array.ndim != 1 or len(array) == 0:
            raise ValueError("means must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(array)) or np.any(array < 0.0) or np.any(array > 1.0):
            raise ValueError("means must lie in [0, 1]")
        self.means = array
        self.n_arms = int(len(array))
        self.rng = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        if not isinstance(arm, (int, np.integer)) or isinstance(arm, bool):
            raise ValueError("arm must be an integer")
        if not 0 <= int(arm) < self.n_arms:
            raise ValueError("arm is outside the fitted range")
        return float(self.rng.random() < self.means[int(arm)])


class LinearContextBandit:
    """A linear contextual bandit: reward is context . theta_arm plus noise."""

    def __init__(
        self, *, seed: int = 0, n_arms: int = 4, dim: int = 4, noise: float = 0.05
    ) -> None:
        seed = _seed(seed)
        n_arms = _positive_int(n_arms, "n_arms")
        dim = _positive_int(dim, "dim")
        if n_arms < 2:
            raise ValueError("n_arms must be at least two")
        noise = _positive_float(noise, "noise")
        rng = np.random.default_rng(seed)
        thetas = rng.normal(0.0, 1.0, (n_arms, dim))
        thetas /= np.linalg.norm(thetas, axis=1, keepdims=True)
        self.thetas = thetas
        self.n_arms = n_arms
        self.dim = dim
        self.noise = noise
        self.rng = rng

    def context(self) -> np.ndarray:
        vector = self.rng.normal(0.0, 1.0, self.dim)
        return vector / np.linalg.norm(vector)

    def pull(self, arm: int, context: np.ndarray) -> float:
        if not isinstance(arm, (int, np.integer)) or isinstance(arm, bool):
            raise ValueError("arm must be an integer")
        if not 0 <= int(arm) < self.n_arms:
            raise ValueError("arm is outside the fitted range")
        vector = np.asarray(context, dtype=float)
        if vector.shape != (self.dim,) or not np.all(np.isfinite(vector)):
            raise ValueError("context must be a finite vector of length dim")
        return float(vector @ self.thetas[int(arm)] + self.rng.normal(0.0, self.noise))


class Bandits:
    """Seven bandit algorithms on one interface.

    Parameters
    ----------
    variant : one of VARIANTS
        `epsilon_greedy`, `ucb1`, `ucb_improved`, `thompson` and `exp3` use
        `fit` on a plain bandit. `linucb` (disjoint per-arm ridge with an
        optimistic bonus) and `contextual` (one shared ridge over arm-block
        features with epsilon-greedy exploration) use `fit_contextual`.
    epsilon : float, default 0.1
        Random-action probability for `epsilon_greedy` and `contextual`.
    alpha : float, default 1.0
        Bonus scale for `ucb1`, `ucb_improved` and `linucb`.
    ridge : float, default 1.0
        Ridge regularisation for the linear contextual variants.
    mixing : float, default 0.1
        Uniform mixing weight gamma for `exp3`, in (0, 1].
    eta : float, default 0.05
        EXP3 weight learning rate.
    rounds : int, default 2000
        Number of pulls.
    seed : int, default 0
        Seed for the algorithm's own randomness. Give the environment a
        different seed; identical parallel streams correlate rewards with arm
        choices.
    """

    def __init__(
        self,
        variant: str = "ucb1",
        *,
        epsilon: float = 0.1,
        alpha: float = 1.0,
        ridge: float = 1.0,
        mixing: float = 0.1,
        eta: float = 0.05,
        rounds: int = 2000,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.epsilon = _probability(epsilon, "epsilon")
        self.alpha = _positive_float(alpha, "alpha")
        self.ridge = _positive_float(ridge, "ridge")
        self.mixing = _positive_float(mixing, "mixing")
        if self.mixing > 1.0:
            raise ValueError("mixing must lie in (0, 1]")
        self.eta = _positive_float(eta, "eta")
        self.rounds = _positive_int(rounds, "rounds")
        self.seed = _seed(seed)
        self.contextual = variant in CONTEXTUAL
        self.arm_counts_: np.ndarray | None = None
        self.estimates_: np.ndarray | None = None
        self.posterior_: tuple[np.ndarray, np.ndarray] | None = None
        self.weights_: np.ndarray | None = None
        self.thetas_: np.ndarray | None = None
        self.history_arms_: np.ndarray | None = None
        self.history_rewards_: np.ndarray | None = None
        self.contexts_: np.ndarray | None = None

    def fit(self, env: BernoulliBandit) -> Bandits:
        if self.contextual:
            raise ValueError(f"{self.variant} needs fit_contextual")
        if not hasattr(env, "n_arms") or not hasattr(env, "pull"):
            raise ValueError("env must provide n_arms and pull(arm)")
        n_arms = _positive_int(env.n_arms, "env.n_arms")
        if n_arms < 2:
            raise ValueError("the bandit needs at least two arms")
        rng = np.random.default_rng(self.seed)
        counts = np.zeros(n_arms, dtype=int)
        means = np.zeros(n_arms)
        m2 = np.zeros(n_arms)
        post_a = np.ones(n_arms)
        post_b = np.ones(n_arms)
        weights = np.ones(n_arms)
        arms_hist: list[int] = []
        rewards_hist: list[float] = []
        for round_index in range(1, self.rounds + 1):
            chosen_prob = 1.0
            if self.variant == "thompson":
                arm = int(np.argmax(rng.beta(post_a, post_b)))
            elif self.variant == "exp3":
                probs = _exp3_probabilities(weights, self.mixing)
                arm = int(rng.choice(n_arms, p=probs))
                chosen_prob = float(probs[arm])
            elif counts.min() == 0:
                arm = int(np.argmin(counts))
            elif self.variant == "epsilon_greedy":
                if rng.random() < self.epsilon:
                    arm = int(rng.integers(0, n_arms))
                else:
                    arm = int(np.argmax(means))
            elif self.variant == "ucb1":
                bonus = np.array(
                    [_ucb_bonus(round_index, int(c)) for c in counts]
                )
                arm = int(np.argmax(means + self.alpha * bonus))
            else:
                variances = np.where(counts > 1, m2 / np.maximum(counts - 1, 1), 0.0)
                bonus = np.array(
                    [
                        _bernstein_bonus(float(v), int(c), round_index)
                        for v, c in zip(variances, counts, strict=True)
                    ]
                )
                arm = int(np.argmax(means + self.alpha * bonus))
            reward = float(env.pull(arm))
            if not np.isfinite(reward):
                raise ValueError("env.pull must return a finite reward")
            if self.variant == "thompson" and not 0.0 <= reward <= 1.0:
                raise ValueError("thompson needs rewards in [0, 1]")
            if self.variant == "exp3" and not 0.0 <= reward <= 1.0:
                raise ValueError("exp3 needs rewards in [0, 1]")
            arms_hist.append(arm)
            rewards_hist.append(reward)
            counts[arm] += 1
            delta = reward - means[arm]
            means[arm] += delta / counts[arm]
            m2[arm] += delta * (reward - means[arm])
            if self.variant == "thompson":
                post_a[arm], post_b[arm] = _beta_update(
                    post_a[arm], post_b[arm], reward
                )
            if self.variant == "exp3":
                estimate = reward / max(chosen_prob, 1e-12)
                weights[arm] *= np.exp(self.eta * estimate)
                weights /= weights.max()
        self.arm_counts_ = counts
        if self.variant == "thompson":
            self.estimates_ = post_a / (post_a + post_b)
            self.posterior_ = (post_a, post_b)
        else:
            self.estimates_ = means
        self.weights_ = weights if self.variant == "exp3" else None
        self.history_arms_ = np.array(arms_hist, dtype=int)
        self.history_rewards_ = np.array(rewards_hist, dtype=float)
        return self

    def fit_contextual(self, env: LinearContextBandit) -> Bandits:
        if not self.contextual:
            raise ValueError(f"{self.variant} needs fit, not fit_contextual")
        for name in ("n_arms", "dim", "context", "pull"):
            if not hasattr(env, name):
                raise ValueError(f"env must provide {name}")
        n_arms = _positive_int(env.n_arms, "env.n_arms")
        dim = _positive_int(env.dim, "env.dim")
        if n_arms < 2:
            raise ValueError("the bandit needs at least two arms")
        rng = np.random.default_rng(self.seed)
        counts = np.zeros(n_arms, dtype=int)
        arms_hist: list[int] = []
        rewards_hist: list[float] = []
        contexts_hist: list[np.ndarray] = []
        if self.variant == "linucb":
            inverses = [np.eye(dim) / self.ridge for _ in range(n_arms)]
            targets = [np.zeros(dim) for _ in range(n_arms)]
        else:
            joint_dim = n_arms * dim
            inverse = np.eye(joint_dim) / self.ridge
            target = np.zeros(joint_dim)
        for _ in range(self.rounds):
            context = np.asarray(env.context(), dtype=float)
            if context.shape != (dim,) or not np.all(np.isfinite(context)):
                raise ValueError("env.context must return a finite vector")
            if self.variant == "linucb":
                scores = np.empty(n_arms)
                for arm in range(n_arms):
                    theta = inverses[arm] @ targets[arm]
                    bonus = np.sqrt(max(float(context @ inverses[arm] @ context), 0.0))
                    scores[arm] = theta @ context + self.alpha * bonus
                arm = int(np.argmax(scores))
            else:
                theta = inverse @ target
                predicted = np.array(
                    [
                        theta[a * dim : (a + 1) * dim] @ context
                        for a in range(n_arms)
                    ]
                )
                if rng.random() < self.epsilon:
                    arm = int(rng.integers(0, n_arms))
                else:
                    arm = int(np.argmax(predicted))
            reward = float(env.pull(arm, context))
            if not np.isfinite(reward):
                raise ValueError("env.pull must return a finite reward")
            arms_hist.append(arm)
            rewards_hist.append(reward)
            contexts_hist.append(context.copy())
            counts[arm] += 1
            if self.variant == "linucb":
                inverses[arm] = _sherman_update(inverses[arm], context)
                targets[arm] += reward * context
            else:
                features = np.zeros(n_arms * dim)
                features[arm * dim : (arm + 1) * dim] = context
                inverse = _sherman_update(inverse, features)
                target += reward * features
        if self.variant == "linucb":
            self.thetas_ = np.array(
                [inverses[a] @ targets[a] for a in range(n_arms)]
            )
        else:
            theta = inverse @ target
            self.thetas_ = theta.reshape(n_arms, dim)
        self.arm_counts_ = counts
        self.history_arms_ = np.array(arms_hist, dtype=int)
        self.history_rewards_ = np.array(rewards_hist, dtype=float)
        self.contexts_ = np.array(contexts_hist)
        return self


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    means = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    rounds = 2000
    print("== bernoulli bandit ==")
    print(f"  arms {len(means)}, means {means.tolist()}, rounds {rounds}")
    models = {}
    for variant in ("epsilon_greedy", "ucb1", "ucb_improved", "thompson", "exp3"):
        model = Bandits(variant=variant, epsilon=0.1, rounds=rounds, seed=0).fit(
            BernoulliBandit(means, seed=1000)
        )
        models[variant] = model
        pseudo = float(np.sum(means.max() - means[model.history_arms_]))
        best_last = float(np.mean(model.history_arms_[-500:] == 4))
        print(
            f"  {variant:15s} pseudo-regret {pseudo:7.1f}"
            f"  best-arm share (last 500) {best_last:.2f}"
            f"  mean reward {model.history_rewards_.mean():.3f}"
            f"  best estimate arm {int(np.argmax(model.estimates_))}"
        )
        assert pseudo < 250.0, (variant, pseudo)
        assert best_last > 0.6, (variant, best_last)
        assert int(np.argmax(model.estimates_)) == 4
        assert model.arm_counts_.sum() == rounds
        # incremental means must match the batch means of the history
        for arm in range(len(means)):
            taken = model.history_rewards_[model.history_arms_ == arm]
            if len(taken):
                assert np.isclose(
                    model.estimates_[arm] if variant != "thompson" else taken.mean(),
                    taken.mean(),
                )

    assert models["thompson"].posterior_ is not None
    post_a, post_b = models["thompson"].posterior_
    assert np.allclose(post_a + post_b, models["thompson"].arm_counts_ + 2.0)
    assert models["exp3"].weights_ is not None
    assert int(np.argmax(models["exp3"].weights_)) == 4

    print("== contextual bandit ==")
    ctx_rounds = 1500
    ctx_models = {}
    for variant in CONTEXTUAL:
        model = Bandits(
            variant=variant, epsilon=0.1, alpha=1.0, rounds=ctx_rounds, seed=0
        ).fit_contextual(LinearContextBandit(seed=0))
        ctx_models[variant] = model
        env = LinearContextBandit(seed=0)
        values = model.contexts_ @ env.thetas.T
        chosen = values[np.arange(ctx_rounds), model.history_arms_]
        regret = float(np.sum(values.max(axis=1) - chosen))
        random_regret = float(np.sum(values.max(axis=1) - values.mean(axis=1)))
        theta_error = float(
            np.max(np.abs(model.thetas_ - env.thetas))
        )
        print(
            f"  {variant:12s} regret {regret:7.1f}"
            f"  random-policy regret {random_regret:7.1f}"
            f"  theta error {theta_error:.3f}"
            f"  pulls {model.arm_counts_.tolist()}"
        )
        assert regret < 0.5 * random_regret, (variant, regret, random_regret)
        assert theta_error < 0.6, (variant, theta_error)

    assert np.isclose(_ucb_bonus(8, 2), np.sqrt(np.log(8.0)))
    assert np.isclose(
        _bernstein_bonus(0.25, 4, 16),
        np.sqrt(2 * 0.25 * np.log(16.0) / 4) + 3 * np.log(16.0) / 4,
    )
    a_post, b_post = 1.0, 1.0
    for reward in (1.0, 1.0, 0.0, 1.0):
        a_post, b_post = _beta_update(a_post, b_post, reward)
    assert (a_post, b_post) == (4.0, 2.0)
    probs = _exp3_probabilities(np.array([1.0, 2.0, 3.0]), 0.3)
    assert np.isclose(probs.sum(), 1.0)
    assert np.isclose(probs.min(), 0.7 / 6.0 + 0.1)
    assert probs.min() >= 0.3 / 3 - 1e-12
    rng = np.random.default_rng(5)
    base = rng.normal(size=(3, 3))
    matrix = base @ base.T + 3 * np.eye(3)
    inverse = np.linalg.inv(matrix)
    vector = rng.normal(size=3)
    updated = _sherman_update(inverse, vector)
    assert np.allclose(updated, np.linalg.inv(matrix + np.outer(vector, vector)))

    again = Bandits(variant="ucb1", rounds=rounds, seed=0).fit(
        BernoulliBandit(means, seed=1000)
    )
    assert np.array_equal(again.history_arms_, models["ucb1"].history_arms_)
    assert np.array_equal(
        again.history_rewards_, models["ucb1"].history_rewards_
    )
    different = Bandits(variant="thompson", rounds=rounds, seed=1).fit(
        BernoulliBandit(means, seed=1000)
    )
    assert not np.array_equal(
        different.history_arms_, models["thompson"].history_arms_
    )

    refused = 0
    bad_calls = [
        lambda: Bandits(variant="greedy"),
        lambda: Bandits(epsilon=1.5),
        lambda: Bandits(alpha=0.0),
        lambda: Bandits(ridge=0.0),
        lambda: Bandits(mixing=0.0),
        lambda: Bandits(mixing=1.5),
        lambda: Bandits(eta=0.0),
        lambda: Bandits(rounds=0),
        lambda: Bandits(seed=-1),
        lambda: Bandits().fit(object()),
        lambda: Bandits(variant="linucb").fit(BernoulliBandit(means)),
        lambda: Bandits(variant="ucb1").fit_contextual(LinearContextBandit()),
        lambda: Bandits().fit_contextual(object()),
        lambda: BernoulliBandit([]),
        lambda: BernoulliBandit([0.5, 1.5]),
        lambda: BernoulliBandit(means).pull(5),
        lambda: BernoulliBandit(means).pull(0.5),
        lambda: LinearContextBandit(n_arms=1),
        lambda: LinearContextBandit(dim=0),
        lambda: LinearContextBandit().pull(0, np.array([1.0, 2.0])),
        lambda: _ucb_bonus(0, 1),
        lambda: _beta_update(1.0, 1.0, 1.5),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print("  all five plain variants identify the best arm: True")
    print("  pseudo-regret below 250 rounds for every variant: True")
    print("  UCB and Bernstein bonuses match their formulas: True")
    print("  Thompson posterior counts match the pull counts: True")
    print("  EXP3 probabilities mix weights with the uniform floor: True")
    print("  Sherman-Morrison update matches a direct inverse: True")
    print("  contextual regret below half the random-policy regret: True")
    print("  deterministic fit, algorithm seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("bandits demo passed")


if __name__ == "__main__":
    main()
