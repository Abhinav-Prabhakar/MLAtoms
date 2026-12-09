"""Weight averaging — EMA, Polyak averaging, SWA and model soups.

Chapter:   01-optimization
Companion: weight_averaging.md
Tier 2 · 7 variants: ema, swa, swa_gaussian, model_soup, greedy_soup,
checkpoint_avg, polyak

A `WeightAverager` follows one training trajectory: call `update(params)`
after every optimiser step, then read the averaged parameters with
`averaged()`. The soup variants average *across* runs instead and live in the
module-level `model_soup` and `greedy_soup` functions.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "ema",
    "swa",
    "swa_gaussian",
    "model_soup",
    "greedy_soup",
    "checkpoint_avg",
    "polyak",
)

_TRAJECTORY_VARIANTS = ("ema", "swa", "swa_gaussian", "checkpoint_avg", "polyak")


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


def _unit_interval(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in [0, 1)")
    return number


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


def _copy_params(params) -> list[np.ndarray]:
    if not isinstance(params, (list, tuple)) or len(params) == 0:
        raise ValueError("params must be a non-empty list of arrays")
    copied = []
    for param in params:
        arr = np.asarray(param, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("params must be finite")
        copied.append(arr.copy())
    return copied


def _check_same_shapes(reference, params, name: str) -> list[np.ndarray]:
    copied = _copy_params(params)
    if len(copied) != len(reference):
        raise ValueError(f"{name} must have {len(reference)} arrays")
    for ref, arr in zip(reference, copied, strict=True):
        if arr.shape != ref.shape:
            raise ValueError(f"{name} shapes must match the first update")
    return copied


def _mean_of(models: list[list[np.ndarray]]) -> list[np.ndarray]:
    count = len(models)
    return [
        sum(model[i] for model in models) / count
        for i in range(len(models[0]))
    ]


def model_soup(models) -> list[np.ndarray]:
    """Uniform average of several runs' parameters (the model soup).

    Parameters
    ----------
    models : non-empty sequence of parameter lists, all with identical
        shapes (e.g. fine-tunes of one shared initialisation).

    Returns a new parameter list with the same shapes, each array the mean
    over runs.
    """
    if not isinstance(models, (list, tuple)) or len(models) == 0:
        raise ValueError("models must be a non-empty sequence of parameter lists")
    checked = [_copy_params(model) for model in models]
    for model in checked[1:]:
        _check_same_shapes(checked[0], model, "each model")
    return _mean_of(checked)


def greedy_soup(models, scores, evaluate):
    """Greedy soup: add models in score order only while the soup improves.

    Parameters
    ----------
    models : sequence of parameter lists (identical shapes).
    scores : sequence of floats, one validation score per model (higher is
        better); models are tried in decreasing score order.
    evaluate : callable mapping a parameter list to a float score (higher is
        better), used to judge each candidate soup.

    Returns (soup, kept) where `soup` is the averaged parameter list and
    `kept` is the list of indices of models that entered the soup.
    """
    if not callable(evaluate):
        raise ValueError("evaluate must be callable")
    if not isinstance(models, (list, tuple)) or len(models) == 0:
        raise ValueError("models must be a non-empty sequence of parameter lists")
    score_list = [float(s) for s in np.asarray(scores, dtype=float).ravel()]
    if len(score_list) != len(models) or not np.all(np.isfinite(score_list)):
        raise ValueError("scores must be finite with one value per model")
    checked = [_copy_params(model) for model in models]
    for model in checked[1:]:
        _check_same_shapes(checked[0], model, "each model")
    order = sorted(range(len(models)), key=lambda i: -score_list[i])
    kept = [order[0]]
    soup = [arr.copy() for arr in checked[order[0]]]
    best_score = float(evaluate([arr.copy() for arr in soup]))
    for index in order[1:]:
        candidate = [
            (soup[i] * len(kept) + checked[index][i]) / (len(kept) + 1)
            for i in range(len(soup))
        ]
        cand_score = float(evaluate([arr.copy() for arr in candidate]))
        if cand_score >= best_score:
            soup = candidate
            kept.append(index)
            best_score = cand_score
    return soup, kept


class WeightAverager:
    """Running average of one parameter trajectory.

    Parameters
    ----------
    variant : one of the trajectory variants in VARIANTS (`ema`, `swa`,
        `swa_gaussian`, `checkpoint_avg`, `polyak`). The soup variants are
        rejected here; use the module functions instead.
    decay : float in [0, 1), EMA decay for `ema`.
    start_step : int, first update index counted by `swa`/`swa_gaussian`
        (0-based; earlier updates are ignored).
    burn_in : int, leading updates ignored by `polyak`.
    snapshot_every : int, take a snapshot every this many counted updates
        (`swa`, `swa_gaussian`, `checkpoint_avg`).
    seed : int, seed for `sample` noise in `swa_gaussian`.

    `update(params)` consumes one step's parameters (a list of arrays).
    `averaged()` returns a fresh parameter list. `variance()` and
    `sample(scale=1.0)` exist for `swa_gaussian`.
    """

    def __init__(
        self,
        variant: str = "ema",
        *,
        decay: float = 0.999,
        start_step: int = 0,
        burn_in: int = 0,
        snapshot_every: int = 1,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if variant not in _TRAJECTORY_VARIANTS:
            raise ValueError(
                f"variant {variant!r} averages across runs; "
                "use model_soup/greedy_soup instead"
            )
        self.variant = variant
        self.decay = _unit_interval(decay, "decay")
        self.start_step = _nonnegative_int(start_step, "start_step")
        self.burn_in = _nonnegative_int(burn_in, "burn_in")
        self.snapshot_every = _positive_int(snapshot_every, "snapshot_every")
        self.seed = _seed(seed)
        self._rng = np.random.default_rng(self.seed)
        self._step = 0
        self._shapes: list[tuple[int, ...]] | None = None
        self._ema: list[np.ndarray] | None = None
        self._sum: list[np.ndarray] | None = None
        self._count = 0
        self._checkpoints: list[list[np.ndarray]] = []
        self._welford_mean: list[np.ndarray] | None = None
        self._welford_m2: list[np.ndarray] | None = None
        self._snapshots = 0

    def update(self, params) -> None:
        """Consume one optimiser step's parameters (list of ndarrays)."""
        copied = _copy_params(params)
        if self._shapes is None:
            self._shapes = [arr.shape for arr in copied]
        elif [arr.shape for arr in copied] != self._shapes:
            raise ValueError("param shapes changed between updates")
        step_index = self._step
        self._step += 1
        if self.variant == "ema":
            if self._ema is None:
                self._ema = [arr.copy() for arr in copied]
            else:
                self._ema = [
                    self.decay * old + (1.0 - self.decay) * new
                    for old, new in zip(self._ema, copied, strict=True)
                ]
        elif self.variant == "polyak":
            if step_index >= self.burn_in:
                if self._sum is None:
                    self._sum = [arr.copy() for arr in copied]
                else:
                    self._sum = [
                        old + new for old, new in zip(self._sum, copied, strict=True)
                    ]
                self._count += 1
        elif self.variant in ("swa", "swa_gaussian"):
            counted = step_index - self.start_step
            if counted < 0 or counted % self.snapshot_every != 0:
                return
            self._take_snapshot(copied)
        elif self.variant == "checkpoint_avg" and (
            step_index % self.snapshot_every == 0
        ):
            self._checkpoints.append(copied)

    def _take_snapshot(self, copied) -> None:
        self._snapshots += 1
        if self._sum is None:
            self._sum = [arr.copy() for arr in copied]
            self._welford_mean = [arr.copy() for arr in copied]
            self._welford_m2 = [np.zeros_like(arr) for arr in copied]
            self._count = 1
            return
        self._sum = [
            old + new for old, new in zip(self._sum, copied, strict=True)
        ]
        self._count += 1
        for i, arr in enumerate(copied):
            delta = arr - self._welford_mean[i]
            self._welford_mean[i] = self._welford_mean[i] + delta / self._count
            delta2 = arr - self._welford_mean[i]
            self._welford_m2[i] = self._welford_m2[i] + delta * delta2

    def averaged(self) -> list[np.ndarray]:
        """The averaged parameters as a fresh list of arrays."""
        if self.variant == "ema":
            if self._ema is None:
                raise RuntimeError("no update has been consumed yet")
            return [arr.copy() for arr in self._ema]
        if self.variant == "checkpoint_avg":
            if not self._checkpoints:
                raise RuntimeError("no checkpoint has been stored yet")
            return _mean_of(self._checkpoints)
        if self._count == 0 or self._sum is None:
            raise RuntimeError("no parameter has been averaged yet")
        return [total / self._count for total in self._sum]

    def variance(self) -> list[np.ndarray]:
        """Per-coordinate snapshot variance (swa_gaussian only)."""
        if self.variant != "swa_gaussian":
            raise ValueError("variance() needs variant 'swa_gaussian'")
        if self._count < 2 or self._welford_m2 is None:
            raise RuntimeError("need at least two snapshots for a variance")
        return [m2 / (self._count - 1) for m2 in self._welford_m2]

    def sample(self, scale: float = 1.0) -> list[np.ndarray]:
        """Draw params ~ N(averaged, scale^2 * variance) (swa_gaussian only)."""
        if self.variant != "swa_gaussian":
            raise ValueError("sample() needs variant 'swa_gaussian'")
        scale = _positive_float(scale, "scale")
        mean = self.averaged()
        spread = self.variance()
        return [
            arr + scale * np.sqrt(var) * self._rng.normal(size=arr.shape)
            for arr, var in zip(mean, spread, strict=True)
        ]

    @property
    def count(self) -> int:
        """Number of parameter sets folded into the current average."""
        if self.variant == "checkpoint_avg":
            return len(self._checkpoints)
        if self.variant == "ema":
            return self._step if self._ema is not None else 0
        return self._count


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _train_logistic(seed: int, params0, X, y, steps=300, lr=0.5):
    """Minibatch SGD on binary logistic loss; returns the final parameters."""
    rng = np.random.default_rng(seed)
    w = params0[0].copy()
    b = params0[1].copy()
    n = X.shape[0]
    for _ in range(steps):
        idx = rng.integers(0, n, size=32)
        batch_x, batch_y = X[idx], y[idx]
        logits = batch_x @ w + b
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = probs - batch_y
        w -= lr * (batch_x.T @ err) / idx.size
        b -= lr * np.array([float(np.mean(err))])
    return [w, b]


def _accuracy(params, X, y) -> float:
    logits = X @ params[0] + params[1]
    return float(np.mean((logits > 0.0) == (y > 0.5)))


def main() -> None:
    rng = np.random.default_rng(0)

    # 1. EMA is exact: first update seeds it, later updates decay toward new.
    avg = WeightAverager(variant="ema", decay=0.5)
    avg.update([np.array([0.0, 2.0])])
    assert np.allclose(avg.averaged()[0], [0.0, 2.0])
    avg.update([np.array([2.0, 0.0])])
    assert np.allclose(avg.averaged()[0], [1.0, 1.0]), avg.averaged()
    print("ema: exact two-step average [1, 1]")

    # 2. Polyak averaging beats the last noisy iterate on a quadratic.
    target = np.array([1.0, -2.0, 0.5])
    w = np.array([4.0, 4.0, 4.0])
    averager = WeightAverager(variant="polyak", burn_in=50)
    noise_rng = np.random.default_rng(1)
    for _ in range(800):
        grad = (w - target) + noise_rng.normal(0.0, 2.0, size=3)
        w = w - 0.05 * grad
        averager.update([w])
    last_err = float(np.linalg.norm(w - target))
    avg_err = float(np.linalg.norm(averager.averaged()[0] - target))
    assert avg_err < last_err, (avg_err, last_err)
    print(f"polyak: averaged error {avg_err:.3f} vs last iterate {last_err:.3f}")

    # 3. SWA and checkpoint averages are exact means of what they were fed.
    swa = WeightAverager(variant="swa", start_step=1)
    for value in (10.0, 1.0, 2.0, 3.0):
        swa.update([np.array([value])])
    assert np.allclose(swa.averaged()[0], [2.0]) and swa.count == 3
    ckpt = WeightAverager(variant="checkpoint_avg")
    for value in (0.0, 2.0, 4.0):
        ckpt.update([np.array([value])])
    assert np.allclose(ckpt.averaged()[0], [2.0]) and ckpt.count == 3
    print("swa (start_step=1) and checkpoint_avg are exact means")

    # 4. SWA-Gaussian: variance and samples behave like a Gaussian around SWA.
    gauss = WeightAverager(variant="swa_gaussian", seed=3)
    for k in range(20):
        gauss.update([np.array([float(k)])])
    var = gauss.variance()[0]
    mean = gauss.averaged()[0]
    assert np.allclose(mean, [9.5])
    assert float(var[0]) > 30.0, var
    draws = np.array([gauss.sample()[0][0] for _ in range(2000)])
    assert abs(float(np.mean(draws)) - 9.5) < 0.5, float(np.mean(draws))
    assert float(np.std(draws)) > 3.0, float(np.std(draws))
    print(f"swa_gaussian: mean {mean[0]:.1f}, var {var[0]:.1f}, "
          f"sample std {np.std(draws):.2f}")

    # 5. Model soup and greedy soup on logistic regression fine-tunes.
    n, dim = 240, 6
    X = rng.normal(size=(n, dim))
    w_true = np.array([1.5, -1.0, 0.5, 0.0, 2.0, -0.5])
    probs = 1.0 / (1.0 + np.exp(-(X @ w_true)))
    y = (rng.random(n) < probs).astype(float)
    X_test = rng.normal(size=(400, dim))
    p_test = 1.0 / (1.0 + np.exp(-(X_test @ w_true)))
    y_test = (rng.random(400) < p_test).astype(float)
    init = [np.zeros(dim), np.zeros(1)]
    models = [_train_logistic(10 + s, init, X, y) for s in range(5)]
    accs = [_accuracy(m, X_test, y_test) for m in models]
    soup = model_soup(models)
    soup_acc = _accuracy(soup, X_test, y_test)
    assert soup_acc >= min(accs) - 1e-12, (soup_acc, accs)
    assert soup_acc >= float(np.mean(accs)) - 0.02, (soup_acc, accs)
    print(f"model_soup: soup accuracy {soup_acc:.3f} vs mean {np.mean(accs):.3f}")

    bad = [rng.normal(size=dim), np.zeros(1)]
    all_models = models + [bad]
    all_scores = accs + [_accuracy(bad, X_test, y_test)]
    greedy, kept = greedy_soup(
        all_models, all_scores, lambda p: _accuracy(p, X_test, y_test)
    )
    greedy_acc = _accuracy(greedy, X_test, y_test)
    assert 5 not in kept, kept
    assert greedy_acc >= min(accs) - 1e-12, (greedy_acc, accs)
    print(f"greedy_soup: kept {kept}, accuracy {greedy_acc:.3f} "
          f"(bad model excluded)")

    # 6. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: WeightAverager(variant="model_soup"),
        lambda: WeightAverager(variant="sma"),
        lambda: WeightAverager(decay=1.0),
        lambda: WeightAverager(start_step=-1),
        lambda: WeightAverager(burn_in=-1),
        lambda: WeightAverager(snapshot_every=0),
        lambda: WeightAverager(seed=-1),
        lambda: WeightAverager().averaged(),
        lambda: WeightAverager().update([]),
        lambda: WeightAverager().variance(),
        lambda: model_soup([]),
        lambda: model_soup([init, [np.zeros(2), np.zeros(1)]]),
        lambda: greedy_soup(models, accs, None),
        lambda: greedy_soup(models, accs[:2], lambda p: 0.0),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    shapes = WeightAverager(variant="ema")
    shapes.update([np.zeros(2)])
    try:
        shapes.update([np.zeros(3)])
    except ValueError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("weight_averaging demo passed")


if __name__ == "__main__":
    main()
