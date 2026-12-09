"""Selective prediction — knowing when not to answer.

Chapter:   20-evaluation
Companion: selective_prediction.md
Tier 3 · 4 variants: threshold, risk_coverage, conformal_abstain,
learning_to_defer

A classifier forced to label everything will sometimes label at coin-flip
confidence. Selective prediction adds an abstain option and asks where the
trade sits:

    threshold           abstain below a confidence cut tau
    risk_coverage       the whole trade-off curve, and its area (AURC)
    conformal_abstain   abstain unless the conformal set is a singleton
    learning_to_defer   defer to a human/expert when they look more likely
                        to be right than the model

`fit(probs, y, expert_pred=None)` takes class probabilities `probs` of
shape `(n, k)` (or `(n,)` read as P(y=1) for binary problems), labels `y`
of shape `(n,)`, and optionally the expert's labels. `predict(probs)`
returns labels with -1 for abstentions; `accepted_mask(probs)` returns the
boolean companion. For `conformal_abstain` the fit data must be a held-out
calibration set, never training predictions.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "threshold",
    "risk_coverage",
    "conformal_abstain",
    "learning_to_defer",
)


# --------------------------------------------------------------------------- #
# Validation and shared helpers
# --------------------------------------------------------------------------- #
def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _check_probs(probs, binary_1d: bool | None = None):
    arr = np.asarray(probs, dtype=float)
    was_1d = arr.ndim == 1
    if was_1d:
        if arr.size < 1:
            raise ValueError("probs must be non-empty")
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError("1-D probs must lie in [0, 1]")
        arr = np.column_stack([1.0 - arr, arr])
    elif arr.ndim == 2:
        if arr.shape[1] < 2:
            raise ValueError("probs must have at least 2 columns")
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError("probs must lie in [0, 1]")
        row_sums = arr.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise ValueError("each probs row must have positive mass")
        arr = arr / row_sums
    else:
        raise ValueError("probs must be 1-D (binary) or 2-D (n, k)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs must be finite")
    return arr, was_1d


def _check_labels(y, n: int, k: int) -> np.ndarray:
    arr = np.asarray(y)
    if arr.shape != (n,):
        raise ValueError("y must have shape (n,) matching probs")
    if arr.dtype.kind not in "iu":
        arr_float = arr.astype(float)
        if not np.all(np.isfinite(arr_float)) or np.any(
            arr_float != np.round(arr_float)
        ):
            raise ValueError("y must contain integer class labels")
        arr = arr_float.astype(int)
    else:
        arr = arr.astype(int)
    if np.any(arr < 0) or np.any(arr >= k):
        raise ValueError(f"y labels must lie in [0, {k})")
    return arr


def _features(probs: np.ndarray) -> np.ndarray:
    """[1, confidence, entropy/log k, margin] rows for correctness models."""
    conf = probs.max(axis=1)
    k = probs.shape[1]
    entropy = -np.sum(
        probs * np.log(np.maximum(probs, 1e-12)), axis=1
    ) / np.log(k)
    if k == 2:
        margin = np.abs(probs[:, 0] - probs[:, 1])
    else:
        top2 = np.sort(probs, axis=1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
    return np.column_stack(
        [np.ones(probs.shape[0]), conf, entropy, margin]
    )


def _conformal_level(scores: np.ndarray, alpha: float) -> float:
    n = scores.size
    rank = min(max(int(np.ceil((n + 1) * (1.0 - alpha))), 1), n)
    return float(np.sort(scores)[rank - 1])


def risk_coverage_curve(probs, y) -> dict[str, np.ndarray]:
    """Coverage/risk trade-off sorted by descending confidence.

    Returns arrays `coverage`, `risk` and `threshold`, one entry per
    prefix of the confidence-sorted test set: coverage `(i+1)/n`, risk the
    error rate inside that prefix, threshold its smallest confidence.
    """
    P, _ = _check_probs(probs)
    labels = _check_labels(y, P.shape[0], P.shape[1])
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    order = np.argsort(-conf, kind="stable")
    errors = (pred[order] != labels[order]).astype(float)
    cumulative = np.cumsum(errors)
    counts = np.arange(1, P.shape[0] + 1, dtype=float)
    return {
        "coverage": counts / P.shape[0],
        "risk": cumulative / counts,
        "threshold": conf[order],
    }


def aurc(probs, y) -> float:
    """Area under the risk-coverage curve (trapezoid, u from 0 to 1)."""
    curve = risk_coverage_curve(probs, y)
    cov = np.concatenate([[0.0], curve["coverage"]])
    risk = np.concatenate([[0.0], curve["risk"]])
    widths = np.diff(cov)
    heights = 0.5 * (risk[1:] + risk[:-1])
    return float(np.sum(widths * heights))


# --------------------------------------------------------------------------- #
# Selective predictor
# --------------------------------------------------------------------------- #
class SelectivePredictor:
    """Abstention policy over a probabilistic classifier.

    Parameters
    ----------
    variant : one of VARIANTS
    alpha : float, default 0.1
        Miscoverage level for `conformal_abstain`.
    target_coverage : float, default None
        Fraction to accept for `threshold`/`risk_coverage`. Defaults to
        0.8 for `risk_coverage` when its threshold is needed by `predict`.
    target_risk : float, default None
        Largest accepted error rate for `threshold` (mutually exclusive
        with `target_coverage`).
    margin : float, default 0.0
        Extra advantage deferral must show in `learning_to_defer`.
    seed : int, default 0
        Unused today; kept for a uniform constructor shape.
    """

    def __init__(
        self,
        variant: str = "threshold",
        alpha: float = 0.1,
        *,
        target_coverage: float | None = None,
        target_risk: float | None = None,
        margin: float = 0.0,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(alpha, bool):
            raise ValueError("alpha must lie in (0, 0.5)")
        alpha_value = float(alpha)
        if not np.isfinite(alpha_value) or not 0.0 < alpha_value < 0.5:
            raise ValueError("alpha must lie in (0, 0.5)")
        for name, val in (
            ("target_coverage", target_coverage),
            ("target_risk", target_risk),
        ):
            if val is not None:
                v = float(val)
                if not np.isfinite(v) or not 0.0 < v < 1.0:
                    raise ValueError(f"{name} must lie in (0, 1)")
        if target_coverage is not None and target_risk is not None:
            raise ValueError("pass only one of target_coverage/target_risk")
        if variant == "threshold" and target_coverage is None and target_risk is None:
            raise ValueError(
                "threshold needs target_coverage or target_risk"
            )
        if not np.isfinite(margin):
            raise ValueError("margin must be finite")
        self.variant = variant
        self.alpha = alpha_value
        self.target_coverage = target_coverage
        self.target_risk = target_risk
        self.margin = float(margin)
        self.seed = _seed(seed)
        self.threshold_: float | None = None
        self.qhat_: float | None = None

    # -- fits -------------------------------------------------------------- #
    def fit(self, probs, y, expert_pred=None) -> SelectivePredictor:
        """Fit the abstention policy on held-out probs/labels."""
        P, self._was_1d = _check_probs(probs)
        if P.shape[0] < 20:
            raise ValueError("selective prediction needs at least 20 rows")
        labels = _check_labels(y, P.shape[0], P.shape[1])
        self.n_classes_ = P.shape[1]
        self._curve = risk_coverage_curve(P, labels)
        conf = P.max(axis=1)
        pred = P.argmax(axis=1)
        if self.variant in ("threshold", "risk_coverage"):
            self.threshold_ = self._select_threshold(P, labels, conf, pred)
        elif self.variant == "conformal_abstain":
            scores = 1.0 - P[np.arange(P.shape[0]), labels]
            self.qhat_ = _conformal_level(scores, self.alpha)
        else:  # learning_to_defer
            if expert_pred is None:
                raise ValueError(
                    "learning_to_defer needs expert_pred in fit"
                )
            expert = _check_labels(expert_pred, P.shape[0], P.shape[1])
            F = _features(P)
            self._F_mean = F.mean(axis=0)
            self._F_std = F.std(axis=0)
            self._F_std[self._F_std < 1e-12] = 1.0
            Fs = (F - self._F_mean) / self._F_std
            Fs[:, 0] = 1.0
            model_correct = (pred == labels).astype(float)
            expert_correct = (expert == labels).astype(float)
            self.model_coef_ = np.linalg.lstsq(
                Fs, model_correct, rcond=None
            )[0]
            self.expert_coef_ = np.linalg.lstsq(
                Fs, expert_correct, rcond=None
            )[0]
            self.fitted_model_accuracy_ = float(model_correct.mean())
            self.fitted_expert_accuracy_ = float(expert_correct.mean())
        return self

    def _select_threshold(self, P, labels, conf, pred) -> float:
        errors = pred != labels
        if self.variant == "risk_coverage" and self.target_risk is None:
            cov_target = (
                0.8 if self.target_coverage is None else self.target_coverage
            )
            order = np.argsort(-conf, kind="stable")
            rank = int(np.ceil(cov_target * P.shape[0])) - 1
            return float(conf[order[min(rank, P.shape[0] - 1)]])
        if self.target_coverage is not None:
            order = np.argsort(-conf, kind="stable")
            rank = int(np.ceil(self.target_coverage * P.shape[0])) - 1
            return float(conf[order[min(rank, P.shape[0] - 1)]])
        # target_risk: largest prefix whose cumulative risk stays in budget.
        order = np.argsort(-conf, kind="stable")
        cum_err = np.cumsum(errors[order].astype(float))
        counts = np.arange(1, P.shape[0] + 1, dtype=float)
        risks = cum_err / counts
        ok = np.flatnonzero(risks <= self.target_risk)
        if ok.size == 0:
            return float(conf.max()) + 1e-9
        return float(conf[order[ok[-1]]])

    def curve(self) -> dict[str, np.ndarray]:
        """Stored risk-coverage curve from the fit data (copies)."""
        self._check_fitted()
        return {k: v.copy() for k, v in self._curve.items()}

    # -- scores for deferral ----------------------------------------------- #
    def _correctness_scores(self, P: np.ndarray):
        F = _features(P)
        Fs = (F - self._F_mean) / self._F_std
        Fs[:, 0] = 1.0
        model_score = np.clip(Fs @ self.model_coef_, 0.0, 1.0)
        expert_score = np.clip(Fs @ self.expert_coef_, 0.0, 1.0)
        return model_score, expert_score

    def defer_mask(self, probs) -> np.ndarray:
        """Boolean deferral mask (only for `learning_to_defer`)."""
        self._check_fitted()
        if self.variant != "learning_to_defer":
            raise ValueError("defer_mask is only for learning_to_defer")
        P = self._prepare(probs)
        model_score, expert_score = self._correctness_scores(P)
        return expert_score > model_score + self.margin

    # -- prediction -------------------------------------------------------- #
    def _check_fitted(self) -> None:
        fitted = (
            self.threshold_ is not None
            or self.qhat_ is not None
            or hasattr(self, "model_coef_")
        )
        if not fitted:
            raise RuntimeError("call fit before predicting")

    def _prepare(self, probs) -> np.ndarray:
        self._check_fitted()
        P, _ = _check_probs(probs)
        if P.shape[1] != self.n_classes_:
            raise ValueError(
                f"probs must have {self.n_classes_} classes, got {P.shape[1]}"
            )
        return P

    def prediction_sets(self, probs) -> np.ndarray:
        """Full conformal sets (only for `conformal_abstain`)."""
        self._check_fitted()
        if self.variant != "conformal_abstain":
            raise ValueError(
                "prediction_sets is only for conformal_abstain"
            )
        P = self._prepare(probs)
        cut = 1.0 - self.qhat_
        return cut <= P

    def accepted_mask(self, probs, expert_pred=None) -> np.ndarray:
        """True where the policy answers rather than abstaining/defers."""
        P = self._prepare(probs)
        if self.variant in ("threshold", "risk_coverage"):
            return P.max(axis=1) >= self.threshold_
        if self.variant == "conformal_abstain":
            cut = 1.0 - self.qhat_
            sets = cut <= P
            return sets.sum(axis=1) == 1
        # learning_to_defer: accepted means the model answers itself.
        return ~self.defer_mask(probs)

    def predict(self, probs, expert_pred=None) -> np.ndarray:
        """Labels shape `(n,)` with -1 for abstention.

        `learning_to_defer` returns the expert label where it defers and
        an expert label is supplied; otherwise a deferral is an abstention.
        """
        P = self._prepare(probs)
        pred = P.argmax(axis=1)
        mask = self.accepted_mask(probs)
        out = np.where(mask, pred, -1)
        if self.variant == "learning_to_defer" and expert_pred is not None:
            expert = _check_labels(expert_pred, P.shape[0], self.n_classes_)
            defer = ~mask
            out = np.where(defer, expert, pred)
        return out

    def coverage_and_risk(self, probs, y, expert_pred=None):
        """Empirical (coverage, risk) of this policy on labelled data."""
        P = self._prepare(probs)
        labels = _check_labels(y, P.shape[0], self.n_classes_)
        mask = self.accepted_mask(probs)
        coverage = float(np.mean(mask))
        if not np.any(mask):
            return coverage, float("nan")
        chosen = self.predict(probs, expert_pred=expert_pred)
        risk = float(np.mean(chosen[mask] != labels[mask]))
        return coverage, risk


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _gen(rng: np.random.Generator, n: int):
    conf = rng.uniform(0.55, 0.99, size=n)
    y = (rng.random(n) < conf).astype(int)
    probs = np.column_stack([1.0 - conf, conf])
    expert_correct = rng.random(n) < 0.85
    expert_pred = np.where(expert_correct, y, 1 - y)
    return probs, y, expert_pred


def main() -> None:
    probs_tr, y_tr, exp_tr = _gen(np.random.default_rng(0), 1500)
    probs_te, y_te, exp_te = _gen(np.random.default_rng(1), 1500)
    model_acc = float(np.mean(probs_te.argmax(axis=1) == y_te))
    expert_acc = float(np.mean(exp_te == y_te))
    print(f"selective: model accuracy {model_acc:.3f}, expert "
          f"{expert_acc:.3f} on 1500 test rows")

    # --- threshold at a coverage target ---
    sel = SelectivePredictor(
        "threshold", target_coverage=0.7
    ).fit(probs_tr, y_tr)
    cov, risk = sel.coverage_and_risk(probs_te, y_te)
    acc_all = model_acc
    mask = sel.accepted_mask(probs_te)
    acc_acc = float(
        np.mean(probs_te.argmax(axis=1)[mask] == y_te[mask])
    )
    assert abs(cov - 0.7) <= 0.05, cov
    assert acc_acc > acc_all + 0.03, (acc_acc, acc_all)
    print(f"selective: threshold tau {sel.threshold_:.3f} coverage {cov:.3f} "
          f"accepted accuracy {acc_acc:.3f} vs all {acc_all:.3f}")

    # --- threshold at a risk target ---
    sel_r = SelectivePredictor(
        "threshold", target_risk=0.15
    ).fit(probs_tr, y_tr)
    cov_r, risk_r = sel_r.coverage_and_risk(probs_te, y_te)
    assert cov_r > 0.2 and risk_r <= 0.22, (cov_r, risk_r)
    print(f"selective: risk-target tau {sel_r.threshold_:.3f} coverage "
          f"{cov_r:.3f} risk {risk_r:.3f} (target 0.150)")

    # --- risk-coverage curve is increasing in coverage ---
    curve = risk_coverage_curve(probs_te, y_te)
    rc = SelectivePredictor("risk_coverage").fit(probs_tr, y_tr)
    stored = rc.curve()

    def risk_at(target: float) -> float:
        idx = int(np.searchsorted(curve["coverage"], target))
        idx = min(idx, curve["coverage"].size - 1)
        return float(curve["risk"][idx])

    r30, r70, r100 = risk_at(0.3), risk_at(0.7), risk_at(1.0)
    assert r30 < r70 < r100, (r30, r70, r100)
    assert stored["coverage"].shape == curve["coverage"].shape
    area = aurc(probs_te, y_te)
    assert 0.0 < area < r100, area
    print(f"selective: risk at coverage 0.3/0.7/1.0 = {r30:.3f}/{r70:.3f}/"
          f"{r100:.3f}, AURC {area:.3f}")

    # --- conformal abstention: set coverage is nominal by construction ---
    conf_model = SelectivePredictor(
        "conformal_abstain", alpha=0.1
    ).fit(probs_tr, y_tr)
    sets = conf_model.prediction_sets(probs_te)
    set_cov = float(np.mean(sets[np.arange(y_te.size), y_te]))
    mask_c = conf_model.accepted_mask(probs_te)
    acc_c = float(
        np.mean(probs_te.argmax(axis=1)[mask_c] == y_te[mask_c])
    )
    assert 0.86 <= set_cov <= 0.94, set_cov
    assert 0.1 < float(np.mean(mask_c)) < 0.98
    assert acc_c > model_acc + 0.03, (acc_c, model_acc)
    print(f"selective: conformal set coverage {set_cov:.3f} (nominal 0.900), "
          f"singleton rate {float(np.mean(mask_c)):.3f}, accepted "
          f"accuracy {acc_c:.3f}")

    # --- learning to defer to the stronger-on-hard-rows expert ---
    l2d = SelectivePredictor("learning_to_defer").fit(
        probs_tr, y_tr, expert_pred=exp_tr
    )
    combined = l2d.predict(probs_te, expert_pred=exp_te)
    combined_acc = float(np.mean(combined == y_te))
    defer_rate = float(np.mean(l2d.defer_mask(probs_te)))
    assert combined_acc > model_acc + 0.03, (combined_acc, model_acc)
    assert combined_acc >= expert_acc - 0.02, (combined_acc, expert_acc)
    print(f"selective: learning-to-defer combined accuracy "
          f"{combined_acc:.3f} (model {model_acc:.3f}, expert "
          f"{expert_acc:.3f}), defer rate {defer_rate:.3f}")
    # Without expert labels at predict time a deferral is an abstention.
    abstained = l2d.predict(probs_te)
    assert np.all(abstained[l2d.defer_mask(probs_te)] == -1)

    # --- binary 1-D probs and determinism ---
    small = SelectivePredictor("threshold", target_coverage=0.5).fit(
        probs_tr[:, 1], y_tr
    )
    assert small.predict(probs_te[:10, 1]).shape == (10,)
    again = SelectivePredictor(
        "threshold", target_coverage=0.7
    ).fit(probs_tr, y_tr)
    assert again.threshold_ == sel.threshold_
    assert np.array_equal(
        again.predict(probs_te), sel.predict(probs_te)
    )

    refused = 0
    bad_calls = [
        lambda: SelectivePredictor(variant="unknown"),
        lambda: SelectivePredictor(alpha=0.0),
        lambda: SelectivePredictor(
            "threshold", target_coverage=1.5
        ),
        lambda: SelectivePredictor(
            "threshold", target_coverage=0.5, target_risk=0.1
        ),
        lambda: SelectivePredictor("threshold"),
        lambda: SelectivePredictor("threshold", target_coverage=0.7).fit(
            probs_tr[:10], y_tr[:10]
        ),
        lambda: SelectivePredictor("threshold", target_coverage=0.7).fit(
            probs_tr, y_tr[:-1]
        ),
        lambda: SelectivePredictor("threshold", target_coverage=0.7).fit(
            -probs_tr, y_tr
        ),
        lambda: SelectivePredictor("learning_to_defer").fit(probs_tr, y_tr),
        lambda: SelectivePredictor("threshold", target_coverage=0.7).predict(
            probs_te
        ),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"selective: deterministic threshold refit and {refused}/"
          f"{len(bad_calls)} malformed calls refused")
    print("selective_prediction demo passed")


if __name__ == "__main__":
    main()
