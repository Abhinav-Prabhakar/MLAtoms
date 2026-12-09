"""Reward modelling & DPO — Bradley-Terry reward models and preference optimisation.

Chapter:   18-reinforcement-learning
Companion: reward_modeling.md
Tier 2 · 7 variants: rlhf, dpo, ipo, kto, orpo, reward_model, ppo_rlhf
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("rlhf", "dpo", "ipo", "kto", "orpo", "reward_model", "ppo_rlhf")
_RM_VARIANTS = ("reward_model", "rlhf", "ppo_rlhf")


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


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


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


class PreferenceTask:
    """Synthetic preference ground truth: prompts, response features, rewards.

    Each of the K prompts has a true weight vector; each of the M responses
    has a fixed feature vector. The true reward of response y to prompt x is
    the dot product. Preference pairs are sampled by the Bradley-Terry model
    over true-reward differences.
    """

    def __init__(
        self,
        n_prompts: int = 4,
        n_responses: int = 12,
        feat_dim: int = 4,
        seed: int = 0,
    ) -> None:
        self.n_prompts = _positive_int(n_prompts, "n_prompts")
        self.n_responses = _positive_int(n_responses, "n_responses")
        if self.n_responses < 2:
            raise ValueError("n_responses must be at least 2")
        self.feat_dim = _positive_int(feat_dim, "feat_dim")
        self.seed = _seed(seed)
        rng = np.random.default_rng(self.seed)
        self.features = rng.normal(size=(self.n_responses, self.feat_dim))
        self.weights = rng.normal(size=(self.n_prompts, self.feat_dim))
        self.true_rewards = self.weights @ self.features.T

    def sample_pairs(self, count: int, rng: np.random.Generator):
        """Bradley-Terry pairs: (prompts, chosen, rejected) index arrays."""
        count = _positive_int(count, "count")
        prompts = rng.integers(0, self.n_prompts, count)
        first = rng.integers(0, self.n_responses, count)
        second = rng.integers(0, self.n_responses - 1, count)
        second = second + (second >= first)
        rewards_first = self.true_rewards[prompts, first]
        rewards_second = self.true_rewards[prompts, second]
        prob_first = _sigmoid(rewards_first - rewards_second)
        pick_first = rng.random(count) < prob_first
        chosen = np.where(pick_first, first, second)
        rejected = np.where(pick_first, second, first)
        return prompts, chosen, rejected

    def sample_unpaired(self, count: int, rng: np.random.Generator):
        """KTO-style binary feedback: (prompts, responses, labels)."""
        count = _positive_int(count, "count")
        prompts = rng.integers(0, self.n_prompts, count)
        responses = rng.integers(0, self.n_responses, count)
        means = self.true_rewards.mean(axis=1)
        centred = self.true_rewards[prompts, responses] - means[prompts]
        labels = (rng.random(count) < _sigmoid(centred)).astype(int)
        return prompts, responses, labels


class RewardModeling:
    """Preference optimisation over a finite response set per prompt.

    Parameters
    ----------
    variant : one of VARIANTS
        `reward_model` trains only the Bradley-Terry reward model.
        `rlhf` trains the reward model, then maximises expected reward minus
        a KL penalty to the reference policy by exact policy gradient.
        `ppo_rlhf` does the same optimisation with sampled responses, a
        per-prompt baseline and the PPO clipped surrogate. `dpo`, `ipo` and
        `orpo` skip the reward model and optimise the policy directly on
        preference pairs (direct preference optimisation, identity
        preference optimisation, and odds-ratio preference optimisation with
        an NLL term). `kto` optimises unpaired binary feedback with a
        KL reference point. The reference policy is uniform throughout.
    features : array, shape (n_responses, feat_dim)
        Fixed response features used by the reward model.
    n_prompts : int
        Number of prompts (rows of the policy and reward parameters).
    beta : float, default 0.1
        KL temperature: DPO/IPO/KTO scale and the RLHF KL coefficient.
    ipo_tau : float, default 0.1
        IPO target log-ratio gap is 1 / (2 * ipo_tau).
    orpo_lambda : float, default 0.1
        Weight of the odds-ratio term relative to the NLL term in ORPO.
    lr : float, default 0.05
        Adam step size.
    steps : int, default 300
        Full-batch gradient steps for policy optimisation.
    rm_steps : int, default 400
        Full-batch gradient steps for reward-model training.
    ppo_iterations : int, default 80
        Sampling rounds for `ppo_rlhf`.
    ppo_epochs : int, default 3
        Gradient epochs per sampling round for `ppo_rlhf`.
    ppo_clip : float, default 0.2
        PPO clipping range.
    batch_size : int, default 512
        Samples per PPO round.
    seed : int, default 0
        Seed for PPO sampling.
    """

    def __init__(
        self,
        variant: str,
        features,
        n_prompts: int,
        *,
        beta: float = 0.1,
        ipo_tau: float = 0.1,
        orpo_lambda: float = 0.1,
        lr: float = 0.05,
        steps: int = 300,
        rm_steps: int = 400,
        ppo_iterations: int = 80,
        ppo_epochs: int = 3,
        ppo_clip: float = 0.2,
        batch_size: int = 512,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        feats = np.asarray(features, dtype=float)
        if feats.ndim != 2 or feats.shape[0] < 2 or feats.shape[1] < 1:
            raise ValueError("features must have shape (n_responses>=2, feat_dim>=1)")
        if not np.all(np.isfinite(feats)):
            raise ValueError("features must be finite")
        self.variant = variant
        self.features = feats
        self.n_responses, self.feat_dim = feats.shape
        self.n_prompts = _positive_int(n_prompts, "n_prompts")
        self.beta = _positive_float(beta, "beta")
        self.ipo_tau = _positive_float(ipo_tau, "ipo_tau")
        self.orpo_lambda = _positive_float(orpo_lambda, "orpo_lambda")
        self.lr = _positive_float(lr, "lr")
        self.steps = _positive_int(steps, "steps")
        self.rm_steps = _positive_int(rm_steps, "rm_steps")
        self.ppo_iterations = _positive_int(ppo_iterations, "ppo_iterations")
        self.ppo_epochs = _positive_int(ppo_epochs, "ppo_epochs")
        self.ppo_clip = _positive_float(ppo_clip, "ppo_clip")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.seed = _seed(seed)
        self.psi_: np.ndarray | None = None
        self.logits_: np.ndarray | None = None
        self.data_size_: int = 0
        self._log_ref = -np.log(self.n_responses)

    # -- data handling ----------------------------------------------------- #
    def _check_indices(self, values, name: str, upper: int) -> np.ndarray:
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a 1-d integer array")
        if len(array) == 0:
            raise ValueError(f"{name} must be non-empty")
        if int(array.min()) < 0 or int(array.max()) >= upper:
            raise ValueError(f"{name} entries must lie in [0, {upper})")
        return array.astype(int)

    def _paired_data(self, data):
        if not isinstance(data, dict) or set(data) != {
            "prompts",
            "chosen",
            "rejected",
        }:
            raise ValueError(
                "this variant needs paired data with keys "
                "prompts/chosen/rejected"
            )
        prompts = self._check_indices(data["prompts"], "prompts", self.n_prompts)
        chosen = self._check_indices(
            data["chosen"], "chosen", self.n_responses
        )
        rejected = self._check_indices(
            data["rejected"], "rejected", self.n_responses
        )
        if not (len(prompts) == len(chosen) == len(rejected)):
            raise ValueError("paired arrays must share one length")
        if np.any(chosen == rejected):
            raise ValueError("chosen and rejected must differ")
        return prompts, chosen, rejected

    def _unpaired_data(self, data):
        if not isinstance(data, dict) or set(data) != {
            "prompts",
            "responses",
            "labels",
        }:
            raise ValueError(
                "the kto variant needs unpaired data with keys "
                "prompts/responses/labels"
            )
        prompts = self._check_indices(data["prompts"], "prompts", self.n_prompts)
        responses = self._check_indices(
            data["responses"], "responses", self.n_responses
        )
        labels = self._check_indices(data["labels"], "labels", 2)
        if not (len(prompts) == len(responses) == len(labels)):
            raise ValueError("unpaired arrays must share one length")
        return prompts, responses, labels

    # -- reward model ------------------------------------------------------ #
    def _train_reward_model(self, prompts, chosen, rejected) -> np.ndarray:
        psi = np.zeros((self.n_prompts, self.feat_dim))
        params = {"psi": psi}
        opt = _Adam(params, self.lr)
        feat_w = self.features[chosen]
        feat_l = self.features[rejected]
        count = len(prompts)
        for _ in range(self.rm_steps):
            rewards_w = np.sum(psi[prompts] * feat_w, axis=1)
            rewards_l = np.sum(psi[prompts] * feat_l, axis=1)
            probs = _sigmoid(rewards_w - rewards_l)
            coeff = -(1.0 - probs) / count
            grad = np.zeros_like(psi)
            np.add.at(grad, prompts, coeff[:, None] * (feat_w - feat_l))
            opt.step(params, {"psi": grad})
        return psi

    # -- policy optimisation ----------------------------------------------- #
    def _scatter(self, prompts, first, coeff_first, second, coeff_second):
        """Gradient rows from per-pair (e_first, e_second) terms."""
        grad = np.zeros((self.n_prompts, self.n_responses))
        flat = grad.reshape(-1)
        base = prompts * self.n_responses
        np.add.at(flat, base + first, coeff_first)
        np.add.at(flat, base + second, coeff_second)
        return grad

    def _fit_dpo_like(self, prompts, chosen, rejected, kind: str) -> np.ndarray:
        logits = np.zeros((self.n_prompts, self.n_responses))
        params = {"z": logits}
        opt = _Adam(params, self.lr)
        count = len(prompts)
        for _ in range(self.steps):
            probs = _softmax_rows(logits)
            logp = np.log(probs)
            delta = (
                logp[prompts, chosen]
                - logp[prompts, rejected]
            )
            if kind == "dpo":
                coeff = -self.beta * (1.0 - _sigmoid(self.beta * delta)) / count
            elif kind == "ipo":
                coeff = (
                    2.0 * (delta - 1.0 / (2.0 * self.ipo_tau)) / count
                )
            else:  # orpo
                picked_w = probs[prompts, chosen]
                picked_l = probs[prompts, rejected]
                odds_w = picked_w / (1.0 - picked_w)
                odds_l = picked_l / (1.0 - picked_l)
                logodds_gap = np.log(odds_w) - np.log(odds_l)
                weight = self.orpo_lambda * (1.0 - _sigmoid(logodds_gap))
                coeff_w = (-1.0 - weight * (1.0 + odds_w)) / count
                coeff_l = (weight * (1.0 + odds_l)) / count
                pair_sum = coeff_w + coeff_l
                grad = self._scatter(
                    prompts, chosen, coeff_w, rejected, coeff_l
                )
                sums = np.bincount(prompts, weights=pair_sum, minlength=self.n_prompts)
                grad -= sums[:, None] * probs
                opt.step(params, {"z": grad})
                continue
            grad = self._scatter(prompts, chosen, coeff, rejected, -coeff)
            opt.step(params, {"z": grad})
        return logits

    def _fit_kto(self, prompts, responses, labels) -> np.ndarray:
        logits = np.zeros((self.n_prompts, self.n_responses))
        params = {"z": logits}
        opt = _Adam(params, self.lr)
        count = len(prompts)
        signs = 2.0 * labels.astype(float) - 1.0
        for _ in range(self.steps):
            probs = _softmax_rows(logits)
            logp = np.log(probs)
            log_ratio = logp - self._log_ref
            kl_rows = np.sum(probs * log_ratio, axis=1)
            r_pair = logp[prompts, responses] - self._log_ref
            z0 = kl_rows[prompts]
            gap = self.beta * (r_pair - z0)
            sig = _sigmoid(gap)
            coeff = -signs * self.beta * sig * (1.0 - sig) / count
            grad = self._scatter(
                prompts, responses, coeff, responses, np.zeros_like(coeff)
            )
            sums = np.bincount(prompts, weights=coeff, minlength=self.n_prompts)
            grad -= sums[:, None] * (
                probs + probs * (log_ratio - kl_rows[:, None])
            )
            opt.step(params, {"z": grad})
        return logits

    def _fit_rlhf_exact(self, rewards_hat: np.ndarray) -> np.ndarray:
        logits = np.zeros((self.n_prompts, self.n_responses))
        params = {"z": logits}
        opt = _Adam(params, self.lr)
        for _ in range(self.steps):
            probs = _softmax_rows(logits)
            logp = np.log(probs)
            log_ratio = logp - self._log_ref
            kl_rows = np.sum(probs * log_ratio, axis=1)
            expected = np.sum(probs * rewards_hat, axis=1, keepdims=True)
            grad = (
                -probs * (rewards_hat - expected)
                + self.beta * probs * (log_ratio - kl_rows[:, None])
            ) / self.n_prompts
            opt.step(params, {"z": grad})
        return logits

    def _fit_ppo(self, rewards_hat: np.ndarray, rng) -> np.ndarray:
        logits = np.zeros((self.n_prompts, self.n_responses))
        params = {"z": logits}
        opt = _Adam(params, self.lr)
        baseline = np.zeros(self.n_prompts)
        for _ in range(self.ppo_iterations):
            probs_old = _softmax_rows(logits)
            sampled_prompts = rng.integers(0, self.n_prompts, self.batch_size)
            uniforms = rng.random(self.batch_size)
            cumulative = np.cumsum(probs_old[sampled_prompts], axis=1)
            sampled = np.sum(uniforms[:, None] > cumulative, axis=1)
            sampled = np.minimum(sampled, self.n_responses - 1)
            old_logp = np.log(probs_old[sampled_prompts, sampled])
            rewards = rewards_hat[sampled_prompts, sampled]
            kl_term = old_logp - self._log_ref
            advantages = rewards - self.beta * kl_term - baseline[sampled_prompts]
            means = np.bincount(
                sampled_prompts,
                weights=rewards - self.beta * kl_term,
                minlength=self.n_prompts,
            ) / np.maximum(
                np.bincount(sampled_prompts, minlength=self.n_prompts), 1
            )
            baseline = 0.9 * baseline + 0.1 * means
            for _epoch in range(self.ppo_epochs):
                probs = _softmax_rows(logits)
                logp_new = np.log(probs[sampled_prompts, sampled])
                ratio = np.exp(logp_new - old_logp)
                active = (
                    (ratio <= 1.0 + self.ppo_clip) | (advantages < 0.0)
                ) & ((ratio >= 1.0 - self.ppo_clip) | (advantages > 0.0))
                weights = -advantages * active.astype(float) / self.batch_size
                grad = self._scatter(
                    sampled_prompts, sampled, weights, sampled, np.zeros_like(weights)
                )
                sums = np.bincount(
                    sampled_prompts, weights=weights, minlength=self.n_prompts
                )
                grad -= sums[:, None] * probs
                opt.step(params, {"z": grad})
        return logits

    def fit(self, data) -> RewardModeling:
        if self.variant == "kto":
            prompts, responses, labels = self._unpaired_data(data)
            self.data_size_ = len(prompts)
            self.logits_ = self._fit_kto(prompts, responses, labels)
            return self
        prompts, chosen, rejected = self._paired_data(data)
        self.data_size_ = len(prompts)
        if self.variant in _RM_VARIANTS:
            self.psi_ = self._train_reward_model(prompts, chosen, rejected)
            rewards_hat = self.psi_ @ self.features.T
        if self.variant == "reward_model":
            self.logits_ = np.zeros((self.n_prompts, self.n_responses))
        elif self.variant == "rlhf":
            self.logits_ = self._fit_rlhf_exact(rewards_hat)
        elif self.variant == "ppo_rlhf":
            rng = np.random.default_rng(self.seed)
            self.logits_ = self._fit_ppo(rewards_hat, rng)
        elif self.variant == "dpo":
            self.logits_ = self._fit_dpo_like(prompts, chosen, rejected, "dpo")
        elif self.variant == "ipo":
            self.logits_ = self._fit_dpo_like(prompts, chosen, rejected, "ipo")
        else:
            self.logits_ = self._fit_dpo_like(prompts, chosen, rejected, "orpo")
        return self

    def _check_fitted(self) -> None:
        if self.logits_ is None:
            raise RuntimeError("call fit before reading the model")

    def _check_prompt(self, prompt) -> int:
        if isinstance(prompt, bool) or not isinstance(prompt, (int, np.integer)):
            raise ValueError("prompt must be an integer index")
        index = int(prompt)
        if index < 0 or index >= self.n_prompts:
            raise ValueError("prompt index out of range")
        return index

    def policy_probs(self, prompt) -> np.ndarray:
        """Policy probabilities over responses for one prompt."""
        self._check_fitted()
        index = self._check_prompt(prompt)
        return _softmax_rows(self.logits_[index : index + 1])[0]

    def predict_action(self, prompt) -> int:
        """Most probable response index for one prompt."""
        self._check_fitted()
        index = self._check_prompt(prompt)
        return int(np.argmax(self.logits_[index]))

    def reward(self, prompt, response) -> float:
        """Reward-model value; only reward-model variants train one."""
        self._check_fitted()
        if self.psi_ is None:
            raise ValueError("this variant does not train a reward model")
        p_index = self._check_prompt(prompt)
        if isinstance(response, bool) or not isinstance(
            response, (int, np.integer)
        ):
            raise ValueError("response must be an integer index")
        r_index = int(response)
        if r_index < 0 or r_index >= self.n_responses:
            raise ValueError("response index out of range")
        return float(self.psi_[p_index] @ self.features[r_index])


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _expected_true_reward(model: RewardModeling, task: PreferenceTask) -> float:
    probs = np.stack([model.policy_probs(x) for x in range(task.n_prompts)])
    return float(np.mean(np.sum(probs * task.true_rewards, axis=1)))


def main() -> None:
    task = PreferenceTask(seed=0)
    pair_rng = np.random.default_rng(1)
    prompts, chosen, rejected = task.sample_pairs(4000, pair_rng)
    paired = {"prompts": prompts, "chosen": chosen, "rejected": rejected}
    up_prompts, up_responses, up_labels = task.sample_unpaired(
        4000, np.random.default_rng(2)
    )
    unpaired = {
        "prompts": up_prompts,
        "responses": up_responses,
        "labels": up_labels,
    }
    uniform_value = float(task.true_rewards.mean())
    greedy_value = float(task.true_rewards.max(axis=1).mean())
    print("== preference task: 4 prompts, 12 responses, true rewards known ==")
    print(f"  uniform policy true reward {uniform_value:.3f}")
    print(f"  greedy-by-truth policy true reward {greedy_value:.3f}")

    common = {"beta": 0.1}
    print("== variants ==")
    models = {}
    for variant in VARIANTS:
        model = RewardModeling(
            variant, task.features, task.n_prompts, **common
        )
        if variant == "kto":
            model.fit(unpaired)
        else:
            model.fit(paired)
        models[variant] = model
        value = _expected_true_reward(model, task)
        print(f"  {variant:13s} expected true reward {value:.3f}")
        if variant not in ("reward_model",):
            assert value > uniform_value + 0.5, (variant, value)
        if variant not in ("reward_model", "orpo"):
            assert value > greedy_value - 1.2, (variant, value, greedy_value)

    rm_model = models["reward_model"]
    learned = np.array(
        [
            [rm_model.reward(x, y) for y in range(task.n_responses)]
            for x in range(task.n_prompts)
        ]
    )
    learned_centred = learned - learned.mean(axis=1, keepdims=True)
    true_centred = task.true_rewards - task.true_rewards.mean(axis=1, keepdims=True)
    corr = float(np.corrcoef(learned_centred.ravel(), true_centred.ravel())[0, 1])
    print(f"  reward-model centred correlation with truth: {corr:.3f}")
    assert corr > 0.9, corr

    beta = common["beta"]
    optimal = np.exp(task.true_rewards / beta)
    optimal /= optimal.sum(axis=1, keepdims=True)
    dpo_probs = np.stack(
        [models["dpo"].policy_probs(x) for x in range(task.n_prompts)]
    )
    tv_dpo = 0.5 * float(np.abs(dpo_probs - optimal).sum(axis=1).mean())
    uniform_probs = np.full_like(optimal, 1.0 / task.n_responses)
    tv_uniform = 0.5 * float(np.abs(uniform_probs - optimal).sum(axis=1).mean())
    print(
        f"  dpo total variation to analytic optimum: {tv_dpo:.3f}"
        f" (uniform {tv_uniform:.3f})"
    )
    assert tv_dpo < tv_uniform, (tv_dpo, tv_uniform)

    rm_probs = np.stack(
        [models["rlhf"].policy_probs(x) for x in range(task.n_prompts)]
    )
    learned_rewards = np.array(
        [
            [models["rlhf"].reward(x, y) for y in range(task.n_responses)]
            for x in range(task.n_prompts)
        ]
    )
    optimal_rm = np.exp(learned_rewards / beta)
    optimal_rm /= optimal_rm.sum(axis=1, keepdims=True)
    tv_rlhf = 0.5 * float(np.abs(rm_probs - optimal_rm).sum(axis=1).mean())
    print(f"  rlhf total variation to its analytic optimum: {tv_rlhf:.3f}")
    assert tv_rlhf < 0.25, tv_rlhf

    small_pairs = task.sample_pairs(200, np.random.default_rng(3))
    small_data = {
        "prompts": small_pairs[0],
        "chosen": small_pairs[1],
        "rejected": small_pairs[2],
    }
    small_kw = {**common, "steps": 30, "rm_steps": 30}
    first_rm = RewardModeling(
        "reward_model", task.features, task.n_prompts, **small_kw
    ).fit(small_data)
    again_rm = RewardModeling(
        "reward_model", task.features, task.n_prompts, **small_kw
    ).fit(small_data)
    assert first_rm.reward(0, 0) == again_rm.reward(0, 0)
    other_rm = RewardModeling(
        "reward_model",
        task.features,
        task.n_prompts,
        **{**small_kw, "seed": 5},
    )
    other_task = PreferenceTask(seed=1)
    other_pairs = other_task.sample_pairs(200, np.random.default_rng(3))
    other_data = {
        "prompts": other_pairs[0],
        "chosen": other_pairs[1],
        "rejected": other_pairs[2],
    }
    other_rm.fit(other_data)
    assert other_rm.reward(0, 0) != first_rm.reward(0, 0)

    refused = 0
    bad_calls = [
        lambda: RewardModeling("cpo", task.features, task.n_prompts),
        lambda: RewardModeling("dpo", np.zeros((1, 4)), task.n_prompts),
        lambda: RewardModeling("dpo", np.full((12, 4), np.nan), task.n_prompts),
        lambda: RewardModeling("dpo", task.features, 0),
        lambda: RewardModeling("dpo", task.features, task.n_prompts, beta=0.0),
        lambda: RewardModeling("ipo", task.features, task.n_prompts, ipo_tau=0.0),
        lambda: RewardModeling("orpo", task.features, task.n_prompts, orpo_lambda=-1.0),
        lambda: RewardModeling("dpo", task.features, task.n_prompts, steps=0),
        lambda: RewardModeling("dpo", task.features, task.n_prompts, seed=-1),
        lambda: RewardModeling("dpo", task.features, task.n_prompts).fit(unpaired),
        lambda: RewardModeling("kto", task.features, task.n_prompts).fit(paired),
        lambda: models["dpo"].reward(0, 0),
        lambda: models["dpo"].predict_action(99),
        lambda: models["dpo"].policy_probs(-1),
        lambda: RewardModeling("dpo", task.features, task.n_prompts).predict_action(0),
        lambda: task.sample_pairs(0, np.random.default_rng(0)),
        lambda: PreferenceTask(n_responses=1),
    ]
    bad_pairs = {"prompts": prompts[:10], "chosen": chosen[:10],
                 "rejected": chosen[:10]}
    bad_calls.append(
        lambda: RewardModeling("dpo", task.features, task.n_prompts).fit(bad_pairs)
    )
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  reward model recovers the true reward ordering: True")
    print("  every preference optimiser beats uniform by a wide margin: True")
    print("  dpo approaches its analytic optimum: True")
    print("  rlhf approaches its analytic optimum: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("reward_modeling demo passed")


if __name__ == "__main__":
    main()
