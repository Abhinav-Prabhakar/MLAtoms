"""TabPFN — prior-fitted in-context posterior predictive averaging.

Chapter:   19-tabular
Companion: tabpfn.md
Tier 2 · 4 variants: tabpfn, tabpfn_v2, in_context, calibration
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("tabpfn", "tabpfn_v2", "in_context", "calibration")


def _pos_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _pos_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _seed_int(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels > 0.5
    n_pos = float(pos.sum())
    n_neg = float(len(labels) - n_pos)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0)
                 / (n_pos * n_neg))


class TabPFN:
    """Posterior predictive averaging over a prior of sampled functions.

    The released TabPFN meta-trains a transformer on synthetic datasets
    drawn from a prior over data-generating processes, so that at test
    time one forward pass amortises the posterior predictive integral.
    This implementation evaluates that same integral directly at toy
    scale: sample `n_prior` functions from a prior over small MLPs (and
    linear maps), weight each by its likelihood on the context set, and
    average predictions with the posterior weights. There are no
    pretrained weights and no meta-training.

    Parameters
    ----------
    variant : one of VARIANTS
        `tabpfn` is binary classification. `tabpfn_v2` is regression
        with a broader prior (random feature subsets per function,
        wider hidden layer). `in_context` is the classification core
        whose primary API is `predict_with_context`. `calibration`
        adds a temperature fitted on a held-out slice of the context.
    n_prior : int, default 1200
        Prior functions sampled per fit.
    hidden : int, default 12
        Hidden width of prior MLPs (16 for `tabpfn_v2` unless set).
    noise_std : float, default 0.5
        Observation noise of the regression likelihood, in units of the
        standardised target.
    seed : int, default 0
        Seeds prior sampling and the calibration split.

    Notes
    -----
    `fit(X, y)` stores the standardised context set. Classification
    variants expose `predict`, `predict_proba` and
    `predict_with_context`; `tabpfn_v2` exposes `predict` (plus
    `predict_with_context` returning means).
    """

    def __init__(
        self,
        variant: str = "tabpfn",
        *,
        n_prior: int = 1200,
        hidden: int | None = None,
        noise_std: float = 0.5,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_prior = _pos_int(n_prior, "n_prior")
        if hidden is None:
            hidden = 16 if variant == "tabpfn_v2" else 12
        self.hidden = _pos_int(hidden, "hidden")
        self.noise_std = _pos_float(noise_std, "noise_std")
        self.seed = _seed_int(seed)
        self.temperature_ = 1.0
        self._fitted = False

    @property
    def is_regression(self) -> bool:
        return self.variant == "tabpfn_v2"

    # -- prior ------------------------------------------------------------- #
    def _sample_prior(self, rng: np.random.Generator, d: int):
        s = self.n_prior
        h = self.hidden
        w1 = rng.normal(0.0, 1.0 / np.sqrt(d), (s, d, h))
        if self.is_regression:
            # Broader v2-style prior: zero whole inputs for some functions.
            keep = (rng.random((s, d)) > 0.25).astype(float)
            empty = keep.sum(axis=1) == 0
            keep[empty] = 1.0
            w1 = w1 * keep[:, :, None]
        pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
        n_pairs = max(1, len(pairs))
        draw = rng.random(s)
        prior = {
            "W1": w1,
            "b1": rng.normal(0.0, 0.5, (s, h)),
            "W2": rng.normal(0.0, 1.0 / np.sqrt(h), (s, h)),
            "b2": rng.normal(0.0, 0.5, s),
            "Wlin": rng.normal(0.0, 1.0 / np.sqrt(d), (s, d)),
            "blin": rng.normal(0.0, 0.5, s),
            "Wquad": rng.normal(0.0, 1.0 / np.sqrt(n_pairs), (s, n_pairs)),
            "pairs": pairs,
            "linear": draw < 0.25,
            "quadratic": (draw >= 0.25) & (draw < 0.45),
        }
        return prior

    @staticmethod
    def _prior_outputs(prior, xs: np.ndarray) -> np.ndarray:
        hidden = np.maximum(np.einsum("nd,sdh->snh", xs, prior["W1"])
                            + prior["b1"][:, None, :], 0.0)
        out = np.einsum("snh,sh->sn", hidden, prior["W2"]) + prior["b2"][:, None]
        linear_out = (xs @ prior["Wlin"].T).T + prior["blin"][:, None]
        rows = prior["linear"]
        out[rows] = linear_out[rows]
        quad_rows = prior["quadratic"]
        if prior["pairs"] and np.any(quad_rows):
            pair_vals = np.column_stack(
                [xs[:, j] * xs[:, k] for j, k in prior["pairs"]])
            quad_out = (pair_vals @ prior["Wquad"].T).T + prior["blin"][:, None]
            out[quad_rows] = (linear_out[quad_rows] + quad_out[quad_rows])
        return out

    def _loglik(self, outputs: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.is_regression:
            resid = (y[None, :] - outputs) / self.noise_std
            return -0.5 * np.sum(resid**2, axis=1)
        return np.sum(y[None, :] * outputs
                      - np.logaddexp(0.0, outputs), axis=1)

    @staticmethod
    def _weights(loglik: np.ndarray) -> np.ndarray:
        shifted = loglik - loglik.max()
        probs = np.exp(shifted)
        return probs / probs.sum()

    # -- checks ------------------------------------------------------------ #
    def _check_context(self, x, y, *, fitting: bool):
        arr = np.asarray(x, dtype=float)
        lab = np.asarray(y, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if lab.ndim != 1 or lab.size != arr.shape[0]:
            raise ValueError("y must be one-dimensional with one entry per row")
        if arr.shape[0] < 5:
            raise ValueError("context needs at least five rows")
        if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(lab)):
            raise ValueError("x and y must be finite")
        if self._fitted and arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have {self.n_features_in_} columns")
        if self.is_regression:
            if fitting and float(lab.std()) <= 1e-12:
                raise ValueError("regression targets must not be constant")
        else:
            if not np.all(np.isin(lab, (0.0, 1.0))):
                raise ValueError("classification targets must be 0 or 1")
            if fitting and (lab.sum() < 2 or lab.sum() > lab.size - 2):
                raise ValueError("context needs both classes at least twice")
        return arr, lab

    def _standardise(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.x_mean_[None, :]) / self.x_scale_[None, :]

    # -- fit --------------------------------------------------------------- #
    def _prepare_context(self, x, y, *, fitting: bool):
        arr, lab = self._check_context(x, y, fitting=fitting)
        if fitting:
            self.n_features_in_ = arr.shape[1]
            self.x_mean_ = arr.mean(axis=0)
            spread = arr.std(axis=0)
            self.x_scale_ = np.where(spread > 1e-12, spread, 1.0)
            self.y_mean_ = float(lab.mean())
            self.y_scale_ = float(lab.std()) if self.is_regression else 1.0
            if self.is_regression and self.y_scale_ <= 1e-12:
                self.y_scale_ = 1.0
        xs = self._standardise(arr)
        ys = (lab - self.y_mean_) / self.y_scale_ if self.is_regression else lab
        return xs, ys

    def fit(self, x, y) -> TabPFN:
        """Store the context set and compute posterior weights over the prior."""
        xs, ys = self._prepare_context(x, y, fitting=True)
        rng = np.random.default_rng(self.seed)
        self.prior_ = self._sample_prior(rng, xs.shape[1])
        outputs = self._prior_outputs(self.prior_, xs)
        self.weights_ = self._weights(self._loglik(outputs, ys))
        self.ess_ = float(1.0 / np.sum(self.weights_**2))
        self.context_outputs_ = outputs
        self.temperature_ = 1.0
        if self.variant == "calibration":
            self._fit_temperature(xs, ys, outputs, rng)
        self._fitted = True
        return self

    def _fit_temperature(self, xs, ys, outputs, rng) -> None:
        n = ys.size
        order = rng.permutation(n)
        cut = max(4, int(0.8 * n))
        sub_idx, held_idx = order[:cut], order[cut:]
        sub_weights = self._weights(
            self._loglik(outputs[:, sub_idx], ys[sub_idx]))
        held_probs = self._posterior_probs(outputs[:, held_idx], sub_weights)
        eps = 1e-9
        held_probs = np.clip(held_probs, eps, 1.0 - eps)
        logits = np.log(held_probs / (1.0 - held_probs))
        best_temp, best_nll = 1.0, np.inf
        for temp in np.exp(np.linspace(-1.5, 1.5, 31)):
            scaled = _sigmoid(logits / temp)
            nll = -float(np.mean(ys[held_idx] * np.log(scaled)
                                 + (1.0 - ys[held_idx]) * np.log(1.0 - scaled)))
            if nll < best_nll:
                best_temp, best_nll = float(temp), nll
        self.temperature_ = best_temp

    @staticmethod
    def _posterior_probs(outputs: np.ndarray, weights: np.ndarray):
        return np.sum(weights[:, None] * _sigmoid(outputs), axis=0)

    def _apply_temperature(self, probs: np.ndarray) -> np.ndarray:
        if self.variant != "calibration" or self.temperature_ == 1.0:
            return probs
        eps = 1e-9
        clipped = np.clip(probs, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        return _sigmoid(logits / self.temperature_)

    # -- predict ----------------------------------------------------------- #
    def _check_new(self, x) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit before predicting")
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have shape (n, {self.n_features_in_})")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must be finite")
        return self._standardise(arr)

    def predict_proba(self, x) -> np.ndarray:
        """Posterior class-1 probabilities, shape (n,). Classification only."""
        if self.is_regression:
            raise ValueError("tabpfn_v2 is a regression variant; use predict")
        xs = self._check_new(x)
        outputs = self._prior_outputs(self.prior_, xs)
        probs = self._posterior_probs(outputs, self.weights_)
        return self._apply_temperature(probs)

    def predict(self, x):
        """Class labels (0/1) or regression means, shape (n,)."""
        xs = self._check_new(x)
        outputs = self._prior_outputs(self.prior_, xs)
        if self.is_regression:
            mean_std = np.sum(self.weights_[:, None] * outputs, axis=0)
            return mean_std * self.y_scale_ + self.y_mean_
        probs = self._apply_temperature(
            self._posterior_probs(outputs, self.weights_))
        return (probs >= 0.5).astype(int)

    def predict_with_context(self, x_new, x_context, y_context):
        """Re-weight the prior on a fresh context set and predict `x_new`.

        Classification returns probabilities of shape (n,); regression
        returns means of shape (n,).
        """
        if not self._fitted:
            raise RuntimeError("call fit before predicting with a new context")
        xs_ctx, ys_ctx = self._prepare_context(
            x_context, y_context, fitting=False)
        xs_new = self._check_new(x_new)
        ctx_outputs = self._prior_outputs(self.prior_, xs_ctx)
        weights = self._weights(self._loglik(ctx_outputs, ys_ctx))
        new_outputs = self._prior_outputs(self.prior_, xs_new)
        if self.is_regression:
            mean_std = np.sum(weights[:, None] * new_outputs, axis=0)
            return mean_std * self.y_scale_ + self.y_mean_
        probs = self._posterior_probs(new_outputs, weights)
        return self._apply_temperature(probs)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _make_class(n: int, rng: np.random.Generator):
    x = rng.normal(size=(n, 4))
    logit = 1.3 * x[:, 0] - 1.0 * x[:, 1] + 0.9 * x[:, 0] * x[:, 2]
    y = (rng.random(n) < _sigmoid(logit)).astype(float)
    return x, y


def _make_reg(n: int, rng: np.random.Generator):
    x = rng.normal(size=(n, 4))
    y = np.sin(x[:, 0]) + 1.2 * x[:, 1] * x[:, 2] - 0.5 * x[:, 3]
    return x, y + rng.normal(0.0, 0.4, size=n)


def main() -> None:
    rng = np.random.default_rng(0)
    x, y = _make_class(900, rng)
    split = 500
    x_tr, y_tr, x_te, y_te = x[:split], y[:split], x[split:], y[split:]
    print("tabpfn. classification: 500 context rows, 400 test rows")
    print("  constant 0.5 predictor AUC 0.500")

    aucs = {}
    models = {}
    for variant in ("tabpfn", "in_context", "calibration"):
        model = TabPFN(variant, n_prior=1200).fit(x_tr, y_tr)
        models[variant] = model
        probs = model.predict_proba(x_te)
        aucs[variant] = _auc(probs, y_te)
        print(f"  {variant:12s} AUC {aucs[variant]:.3f}  ESS {model.ess_:.1f}"
              f"  temperature {model.temperature_:.3f}")
    assert all(v > 0.65 for v in aucs.values()), aucs

    small = TabPFN("tabpfn", n_prior=1200).fit(x_tr[:25], y_tr[:25])
    small_auc = _auc(small.predict_proba(x_te), y_te)
    print(f"  25-row context AUC {small_auc:.3f} (full context "
          f"{aucs['tabpfn']:.3f})")
    assert aucs["tabpfn"] >= small_auc - 0.05

    base = models["tabpfn"]
    flipped = base.predict_with_context(x_te, x_tr, 1.0 - y_tr)
    normal = base.predict_with_context(x_te, x_tr, y_tr)
    shift = float(np.mean(np.abs(flipped - normal)))
    assert shift > 0.05, shift
    assert np.allclose(normal, base.predict_proba(x_te))
    print(f"  relabelling the context moves predictions by {shift:.3f} "
          "on average: True")

    cal = models["calibration"]
    cal_probs = cal.predict_proba(x_te)
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))
    brier_cal = float(np.mean((cal_probs - y_te) ** 2))
    plain = TabPFN("tabpfn", n_prior=1200).fit(x_tr, y_tr)
    brier_plain = float(np.mean((plain.predict_proba(x_te) - y_te) ** 2))
    assert brier_cal <= brier_plain + 0.02
    print(f"  Brier calibration {brier_cal:.3f} vs plain {brier_plain:.3f}")

    xr, yr = _make_reg(700, rng)
    xr_tr, yr_tr, xr_te, yr_te = xr[:400], yr[:400], xr[400:], yr[400:]
    reg = TabPFN("tabpfn_v2", n_prior=1200).fit(xr_tr, yr_tr)
    reg_mse = float(np.mean((reg.predict(xr_te) - yr_te) ** 2))
    mean_mse = float(np.mean((yr_te - yr_tr.mean()) ** 2))
    reg_small = TabPFN("tabpfn_v2", n_prior=1200).fit(xr_tr[:30], yr_tr[:30])
    small_mse = float(np.mean((reg_small.predict(xr_te) - yr_te) ** 2))
    print(f"  tabpfn_v2 regression MSE {reg_mse:.3f} vs mean {mean_mse:.3f};"
          f"  30-row context MSE {small_mse:.3f}")
    assert reg_mse < mean_mse
    assert reg_mse <= small_mse + 0.05

    refused = 0
    bad_calls = [
        lambda: TabPFN("tabpfn_v3"),
        lambda: TabPFN(n_prior=0),
        lambda: TabPFN(hidden=0),
        lambda: TabPFN(noise_std=0.0),
        lambda: TabPFN(seed=-1),
        lambda: TabPFN().fit(x_tr[0], y_tr),
        lambda: TabPFN().fit(x_tr, y_tr[:-1]),
        lambda: TabPFN().fit(np.full_like(x_tr, np.nan), y_tr),
        lambda: TabPFN().fit(x_tr[:4], y_tr[:4]),
        lambda: TabPFN().fit(x_tr, np.full_like(y_tr, 0.5)),
        lambda: TabPFN().fit(x_tr, np.zeros_like(y_tr)),
        lambda: TabPFN().predict_proba(x_te),
        lambda: reg.predict_proba(xr_te),
        lambda: base.predict(x_te[:, :2]),
        lambda: base.predict(np.full_like(x_te, np.inf)),
        lambda: base.predict_with_context(x_te, x_tr[:4], y_tr[:4]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("tabpfn demo passed")


if __name__ == "__main__":
    main()
