"""Propensity scores — IPW, matching, stratification, trimming, balance.

Chapter:   21-causality
Companion: propensity.md
Tier 1 · 5 variants: ipw, matching, stratification, trimming, balance_check
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ipw", "matching", "stratification", "trimming", "balance_check")


def _check_arrays(x, t, y):
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or t_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x must be 2-D, treatment and outcome 1-D")
    if not (len(x_arr) == len(t_arr) == len(y_arr)):
        raise ValueError("x, treatment and outcome must align in length")
    if len(t_arr) < 20:
        raise ValueError("need at least 20 observations")
    for name, arr in (("x", x_arr), ("treatment", t_arr), ("outcome", y_arr)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")
    if not np.all(np.isin(t_arr, (0.0, 1.0))):
        raise ValueError("treatment must contain only 0 and 1")
    if (t_arr == 1.0).sum() < 5 or (t_arr == 0.0).sum() < 5:
        raise ValueError("each arm needs at least 5 units")
    return x_arr, t_arr, y_arr


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def _fit_logistic(design: np.ndarray, target: np.ndarray, steps: int) -> np.ndarray:
    """L2-light logistic regression by full-batch gradient descent."""
    coef = np.zeros(design.shape[1])
    for _ in range(steps):
        grad = design.T @ (_sigmoid(design @ coef) - target) / len(target)
        grad[1:] += 1e-4 * coef[1:]
        coef -= 0.5 * grad
    return coef


def _smd(x: np.ndarray, t: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Standardised mean differences per column under `weights`."""
    w1 = weights * (t == 1.0)
    w0 = weights * (t == 0.0)
    mean1 = (x * w1[:, None]).sum(axis=0) / w1.sum()
    mean0 = (x * w0[:, None]).sum(axis=0) / w0.sum()
    var1 = (w1[:, None] * (x - mean1) ** 2).sum(axis=0) / w1.sum()
    var0 = (w0[:, None] * (x - mean0) ** 2).sum(axis=0) / w0.sum()
    pooled = np.sqrt(0.5 * (var1 + var0))
    return (mean1 - mean0) / np.maximum(pooled, 1e-12)


class Propensity:
    """Propensity-score estimation of the average treatment effect.

    Parameters
    ----------
    variant : one of VARIANTS
        `ipw` is the Hajek (self-normalised) inverse-probability estimator.
        `matching` is 1-nearest-neighbour matching on the logit propensity
        with replacement, in both directions, averaged. `stratification`
        averages within-quintile differences weighted by stratum size.
        `trimming` drops units with propensity outside [trim, 1-trim]
        and then applies IPW. `balance_check` fits the scores, reports
        standardised mean differences before and after weighting, and
        returns the IPW estimate as its headline effect.
    trim : float, default 0.05
        Trimming threshold for the `trimming` variant, in (0, 0.5).
    n_strata : int, default 5
        Number of propensity strata for `stratification`.
    seed : int, default 0
        Accepted for interface consistency; fitting is deterministic
        gradient descent, so the seed changes nothing.

    Notes
    -----
    `fit(x, treatment, outcome)` takes shapes (n, d), (n,), (n,). The
    propensity model is logistic regression on standardised covariates
    with an intercept. Attributes: `effect_`, `propensity_` (n,),
    `coef_`, `smd_before_`, `smd_after_` (d,), `n_trimmed_`, `balance_`.
    """

    def __init__(
        self,
        variant: str = "ipw",
        *,
        trim: float = 0.05,
        n_strata: int = 5,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not np.isfinite(float(trim)) or not 0.0 < float(trim) < 0.5:
            raise ValueError("trim must lie in (0, 0.5)")
        if not isinstance(n_strata, (int, np.integer)) or n_strata < 2:
            raise ValueError("n_strata must be an integer of at least 2")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.trim = float(trim)
        self.n_strata = int(n_strata)
        self.seed = int(seed)
        self.effect_: float | None = None
        self.propensity_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.smd_before_: np.ndarray | None = None
        self.smd_after_: np.ndarray | None = None
        self.n_trimmed_: int = 0
        self._centre: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    def _design(self, x: np.ndarray) -> np.ndarray:
        scaled = (x - self._centre) / self._scale
        return np.column_stack([np.ones(len(x)), scaled])

    def fit(self, x, treatment, outcome) -> Propensity:
        """Fit scores and the variant's effect. Shapes (n, d), (n,), (n,)."""
        x_arr, t, y = _check_arrays(x, treatment, outcome)
        self._centre = x_arr.mean(axis=0)
        scale = x_arr.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)
        design = self._design(x_arr)
        self.coef_ = _fit_logistic(design, t, steps=300)
        score = _sigmoid(design @ self.coef_)
        self.propensity_ = np.clip(score, 1e-6, 1.0 - 1e-6)
        ones = np.ones(len(t))
        self.smd_before_ = _smd(x_arr, t, ones)
        weights = np.where(t == 1.0, 1.0 / self.propensity_,
                           1.0 / (1.0 - self.propensity_))
        self.smd_after_ = _smd(x_arr, t, weights)
        self.n_trimmed_ = 0
        e = self.propensity_
        if self.variant == "matching":
            self.effect_ = self._matching_effect(e, t, y)
        elif self.variant == "stratification":
            self.effect_ = self._stratified_effect(e, t, y)
        elif self.variant == "trimming":
            keep = (e >= self.trim) & (e <= 1.0 - self.trim)
            self.n_trimmed_ = int((~keep).sum())
            if keep.sum() < 20 or len(np.unique(t[keep])) < 2:
                raise ValueError("trimming removed (almost) every unit")
            self.effect_ = float(self._ipw(e[keep], t[keep], y[keep]))
        else:
            self.effect_ = float(self._ipw(e, t, y))
        return self

    @staticmethod
    def _ipw(e: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
        mean1 = np.sum(t * y / e) / np.sum(t / e)
        mean0 = np.sum((1.0 - t) * y / (1.0 - e)) / np.sum((1.0 - t) / (1.0 - e))
        return float(mean1 - mean0)

    def _matching_effect(self, e, t, y) -> float:
        logit = np.log(e / (1.0 - e))
        treated = np.flatnonzero(t == 1.0)
        control = np.flatnonzero(t == 0.0)
        effects = []
        for idx in treated:
            nearest = control[np.argmin(np.abs(logit[control] - logit[idx]))]
            effects.append(y[idx] - y[nearest])
        for idx in control:
            nearest = treated[np.argmin(np.abs(logit[treated] - logit[idx]))]
            effects.append(y[nearest] - y[idx])
        return float(np.mean(effects))

    def _stratified_effect(self, e, t, y) -> float:
        edges = np.quantile(e, np.linspace(0.0, 1.0, self.n_strata + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        strata = np.clip(np.searchsorted(edges, e, side="right") - 1,
                         0, self.n_strata - 1)
        effect = 0.0
        for s in range(self.n_strata):
            mask = strata == s
            if mask.sum() == 0:
                continue
            if len(np.unique(t[mask])) < 2:
                raise ValueError(
                    "a propensity stratum contains one arm only; "
                    "reduce n_strata or check overlap"
                )
            diff = y[mask & (t == 1.0)].mean() - y[mask & (t == 0.0)].mean()
            effect += float(mask.mean()) * float(diff)
        return float(effect)

    def predict_proba(self, x) -> np.ndarray:
        """Propensity for new covariates. (m, d) -> (m,)."""
        if self.coef_ is None:
            raise RuntimeError("call fit before predict_proba")
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] != len(self._centre):
            raise ValueError("x has the wrong number of columns")
        return np.clip(_sigmoid(self._design(arr) @ self.coef_), 1e-6, 1 - 1e-6)

    def balance(self) -> dict[str, np.ndarray]:
        """SMDs before/after weighting; keys `before` and `after`."""
        if self.smd_before_ is None:
            raise RuntimeError("call fit before balance")
        return {"before": self.smd_before_, "after": self.smd_after_}

    @property
    def effect(self) -> float:
        if self.effect_ is None:
            raise RuntimeError("call fit before reading the effect")
        return self.effect_


def main() -> None:
    rng = np.random.default_rng(5)
    n = 6000
    x = rng.normal(size=(n, 3))
    logit = -0.3 + 0.9 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2]
    prob = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.random(n) < prob).astype(float)
    y = 1.0 + 2.0 * t + 1.5 * x[:, 0] - x[:, 1] + 0.5 * x[:, 2]
    y = y + rng.normal(scale=0.8, size=n)
    naive = float(y[t == 1.0].mean() - y[t == 0.0].mean())
    print("== propensity scores: true ATE 2.000 ==")
    print(f"  naive difference in means: {naive:.3f}")
    results = {}
    for variant in VARIANTS:
        model = Propensity(variant=variant).fit(x, t, y)
        results[variant] = model
        extra = ""
        if variant == "trimming":
            extra = f", trimmed {model.n_trimmed_}"
        if variant == "balance_check":
            extra = (f", max |SMD| {np.abs(model.smd_before_).max():.3f} -> "
                     f"{np.abs(model.smd_after_).max():.3f}")
        print(f"  {variant:15s} effect {model.effect_:.3f}{extra}")
    for variant in ("ipw", "matching", "stratification", "trimming",
                    "balance_check"):
        assert abs(results[variant].effect_ - 2.0) < 0.22, variant
    bal = results["balance_check"].balance()
    assert np.abs(bal["after"]).max() < 0.12
    assert np.abs(bal["before"]).max() > 0.3
    probe = results["ipw"].predict_proba(x[:4])
    assert probe.shape == (4,) and np.all((probe > 0) & (probe < 1))
    again = Propensity(variant="ipw").fit(x, t, y)
    assert again.effect_ == results["ipw"].effect_

    refused = 0
    bad_calls = [
        lambda: Propensity(variant="doubly_robust"),
        lambda: Propensity(trim=0.0),
        lambda: Propensity(trim=0.5),
        lambda: Propensity(n_strata=1),
        lambda: Propensity(seed=-1),
        lambda: Propensity().fit(x[:10], t[:10], y[:10]),
        lambda: Propensity().fit(x, t[:10], y),
        lambda: Propensity().fit(x, np.full(n, 2.0), y),
        lambda: Propensity().predict_proba(x),
        lambda: Propensity().balance(),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("propensity demo passed")


if __name__ == "__main__":
    main()
