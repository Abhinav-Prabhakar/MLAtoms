"""Fairness metrics — group rates, and which equality they measure.

Chapter:   20-evaluation
Companion: fairness.md
Tier 3 · 5 variants: demographic_parity, equalized_odds, equal_opportunity,
calibration_by_group, disparate_impact

Every variant reads the same two tables — selection rates by group, and
error rates by group — and summarises a different column:

    demographic_parity   selection rates equal across groups
    equal_opportunity    true positive rates equal (among the positives)
    equalized_odds       TPRs and FPRs both equal across groups
    disparate_impact     worst/best selection ratio (the four-fifths rule)
    calibration_by_group predicted probabilities mean the same thing in
                         every group (per-group ECE and calibration gap)

`fit(y_true, scores, groups)` takes binary `y_true` of shape `(n,)`, a
`scores` array of shape `(n,)` that is either binary predictions in
{0, 1} or probabilities in [0, 1] (thresholded at `threshold` to form
predictions), and group labels `groups` of shape `(n,)`. `summary()`
returns the full report dict regardless of variant; `variant` picks
which headline number is also exposed as `statistic`.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "demographic_parity",
    "equalized_odds",
    "equal_opportunity",
    "calibration_by_group",
    "disparate_impact",
)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _check_binary(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < 2:
        raise ValueError(f"{name} needs at least 2 values")
    vals = arr.astype(float)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"{name} must be finite")
    if not np.all(np.isin(vals, [0.0, 1.0])):
        raise ValueError(f"{name} must be binary (0/1)")
    return vals.astype(int)


def _ece(scores: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(scores, edges[1:-1]), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    score_sum = np.bincount(idx, weights=scores, minlength=n_bins)
    pos_sum = np.bincount(idx, weights=y.astype(float), minlength=n_bins)
    keep = counts > 0
    gaps = np.abs(pos_sum[keep] / counts[keep] - score_sum[keep] / counts[keep])
    return float(np.sum(counts[keep] / scores.size * gaps))


# --------------------------------------------------------------------------- #
# Fairness report
# --------------------------------------------------------------------------- #
class Fairness:
    """Group fairness metrics for a binary decision rule.

    Parameters
    ----------
    variant : one of VARIANTS
        Headline metric exposed as `summary()["statistic"]`.
    threshold : float, default 0.5
        Cut applied to non-binary scores to form predictions.
    n_bins : int, default 10
        Equal-width bins for per-group calibration error.
    """

    def __init__(
        self,
        variant: str = "demographic_parity",
        threshold: float = 0.5,
        *,
        n_bins: int = 10,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        thresh = float(threshold)
        if not np.isfinite(thresh) or not 0.0 < thresh < 1.0:
            raise ValueError("threshold must lie in (0, 1)")
        if isinstance(n_bins, bool) or int(n_bins) < 2:
            raise ValueError("n_bins must be at least 2")
        self.variant = variant
        self.threshold = thresh
        self.n_bins = int(n_bins)
        self.result_: dict | None = None

    def fit(self, y_true, scores, groups) -> Fairness:
        """Compute every group metric; store the report in `result_`."""
        y = _check_binary(y_true, "y_true")
        groups_arr = np.asarray(groups)
        if groups_arr.ndim != 1 or groups_arr.shape != y.shape:
            raise ValueError("groups must be a 1-D array matching y_true")
        score_arr = np.asarray(scores, dtype=float)
        if score_arr.shape != y.shape:
            raise ValueError("scores must be a 1-D array matching y_true")
        if not np.all(np.isfinite(score_arr)):
            raise ValueError("scores must be finite")
        if np.any(score_arr < 0.0) or np.any(score_arr > 1.0):
            raise ValueError("scores must lie in [0, 1]")
        unique_groups = list(np.unique(groups_arr))
        if len(unique_groups) < 2:
            raise ValueError("fairness metrics need at least 2 groups")
        is_binary_scores = bool(np.all(np.isin(score_arr, [0.0, 1.0])))
        y_pred = score_arr.astype(int) if is_binary_scores else (
            score_arr >= self.threshold
        ).astype(int)

        selection: dict = {}
        tpr: dict = {}
        fpr: dict = {}
        prevalence: dict = {}
        calibration_gap: dict = {}
        ece_by_group: dict = {}
        for g in unique_groups:
            mask = groups_arr == g
            key = g.item() if hasattr(g, "item") else g
            selection[key] = float(np.mean(y_pred[mask]))
            prevalence[key] = float(np.mean(y[mask]))
            pos = mask & (y == 1)
            neg = mask & (y == 0)
            tpr[key] = float(np.mean(y_pred[pos])) if np.any(pos) else float("nan")
            fpr[key] = float(np.mean(y_pred[neg])) if np.any(neg) else float("nan")
            calibration_gap[key] = float(
                np.mean(score_arr[mask]) - np.mean(y[mask])
            )
            ece_by_group[key] = _ece(score_arr[mask], y[mask], self.n_bins)

        if self.variant in ("equalized_odds", "equal_opportunity"):
            for g in unique_groups:
                key = g.item() if hasattr(g, "item") else g
                if np.isnan(tpr[key]):
                    raise ValueError(
                        f"group {key!r} has no positive labels; "
                        "TPR-based metrics are undefined there"
                    )
                if self.variant == "equalized_odds" and np.isnan(fpr[key]):
                    raise ValueError(
                        f"group {key!r} has no negative labels; "
                        "FPR-based metrics are undefined there"
                    )

        sel_values = np.array(list(selection.values()), dtype=float)
        tpr_values = np.array(list(tpr.values()), dtype=float)
        fpr_values = np.array(list(fpr.values()), dtype=float)
        dp_diff = float(sel_values.max() - sel_values.min())
        max_sel = float(sel_values.max())
        ratio = float(sel_values.min() / max_sel) if max_sel > 0 else 1.0
        tpr_diff = float(np.nanmax(tpr_values) - np.nanmin(tpr_values))
        fpr_diff = float(np.nanmax(fpr_values) - np.nanmin(fpr_values))
        ece_values = np.array(list(ece_by_group.values()), dtype=float)
        gap_values = np.array(list(calibration_gap.values()), dtype=float)
        headlines = {
            "demographic_parity": dp_diff,
            "equalized_odds": max(tpr_diff, fpr_diff),
            "equal_opportunity": tpr_diff,
            "calibration_by_group": float(np.max(ece_values)),
            "disparate_impact": ratio,
        }
        self.result_ = {
            "variant": self.variant,
            "statistic": float(headlines[self.variant]),
            "groups": unique_groups,
            "selection_rate": selection,
            "prevalence": prevalence,
            "tpr": tpr,
            "fpr": fpr,
            "demographic_parity_difference": dp_diff,
            "demographic_parity_ratio": ratio,
            "disparate_impact": ratio,
            "reference_group": unique_groups[int(np.argmax(sel_values))],
            "four_fifths_met": bool(ratio >= 0.8),
            "equal_opportunity_difference": tpr_diff,
            "equalized_odds_tpr_difference": tpr_diff,
            "equalized_odds_fpr_difference": fpr_diff,
            "calibration_gap": calibration_gap,
            "ece_by_group": ece_by_group,
            "max_ece": float(np.max(ece_values)),
            "max_abs_calibration_gap": float(np.max(np.abs(gap_values))),
            "n_bins": self.n_bins,
            "threshold": self.threshold,
        }
        return self

    def summary(self) -> dict:
        """The full report dict computed by `fit`."""
        if self.result_ is None:
            raise RuntimeError("call fit before summary")
        return dict(self.result_)


def fairness_report(y_true, scores, groups, threshold: float = 0.5) -> dict:
    """All group metrics at once (the `demographic_parity` headline)."""
    return Fairness("demographic_parity", threshold).fit(
        y_true, scores, groups
    ).summary()


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _block(n_pos: int, n_neg: int, tp: int, fp: int):
    """(y, y_pred) block with `tp` of `n_pos` positives caught, `fp` false alarms."""
    y = np.concatenate(
        [np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)]
    )
    pred = np.concatenate(
        [
            np.ones(tp, dtype=int),
            np.zeros(n_pos - tp, dtype=int),
            np.ones(fp, dtype=int),
            np.zeros(n_neg - fp, dtype=int),
        ]
    )
    return y, pred


def main() -> None:
    # Group A: TPR 0.80, FPR 0.10 -> selection 0.45.
    # Group B: TPR 0.60, FPR 0.20 -> selection 0.40.
    y_a, p_a = _block(100, 100, 80, 10)
    y_b, p_b = _block(100, 100, 60, 20)
    y = np.concatenate([y_a, y_b])
    pred = np.concatenate([p_a, p_b])
    groups = np.array(["A"] * 200 + ["B"] * 200)

    report = fairness_report(y, pred, groups)
    print(f"fairness: selection A {report['selection_rate']['A']:.3f} "
          f"B {report['selection_rate']['B']:.3f} (truth 0.450/0.400)")
    assert report["selection_rate"] == {"A": 0.45, "B": 0.40}
    assert abs(report["tpr"]["A"] - 0.8) < 1e-12
    assert abs(report["tpr"]["B"] - 0.6) < 1e-12
    assert abs(report["fpr"]["A"] - 0.1) < 1e-12
    assert abs(report["fpr"]["B"] - 0.2) < 1e-12

    expected_headlines = {
        "demographic_parity": 0.05,
        "equal_opportunity": 0.20,
        "equalized_odds": 0.20,
        "disparate_impact": 0.40 / 0.45,
    }
    for variant, expected in expected_headlines.items():
        got = Fairness(variant).fit(y, pred, groups).summary()
        assert abs(got["statistic"] - expected) < 1e-12, (variant, got["statistic"])
        print(f"fairness: {variant:22s} headline {got['statistic']:.4f} "
              f"(by construction {expected:.4f})")
    odds = Fairness("equalized_odds").fit(y, pred, groups).summary()
    assert abs(odds["equalized_odds_fpr_difference"] - 0.10) < 1e-12
    assert odds["four_fifths_met"] is True
    assert odds["reference_group"] == "A"
    print(f"fairness: equalized odds FPR gap "
          f"{odds['equalized_odds_fpr_difference']:.3f} (truth 0.100), "
          f"four-fifths met: {odds['four_fifths_met']}")

    # A sharper selection gap flips the four-fifths verdict.
    _y_b2, p_b2 = _block(100, 100, 40, 5)
    y2 = np.concatenate([y_a, _y_b2])
    pred2 = np.concatenate([p_a, p_b2])
    bad = fairness_report(y2, pred2, groups)
    assert abs(bad["disparate_impact"] - 0.225 / 0.45) < 1e-12
    assert bad["four_fifths_met"] is False
    print(f"fairness: disparate impact {bad['disparate_impact']:.3f} when "
          f"B selection drops to 0.225, four-fifths met: "
          f"{bad['four_fifths_met']}")

    # Calibration by group: A is exactly calibrated in every decile bin,
    # B's scores sit 0.2 above its true rates (one bin clipped at 0).
    levels = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    per_level = 100
    scores_list, y_list, group_list = [], [], []
    for group_name, shift in (("A", 0.0), ("B", 0.2)):
        for p in levels:
            true_rate = max(p - shift, 0.0)
            n_pos = int(round(true_rate * per_level))
            scores_list.extend([p] * per_level)
            y_list.extend([1] * n_pos + [0] * (per_level - n_pos))
            group_list.extend([group_name] * per_level)
    scores_cal = np.array(scores_list)
    y_cal = np.array(y_list)
    groups_cal = np.array(group_list)
    cal = Fairness("calibration_by_group").fit(
        y_cal, scores_cal, groups_cal
    ).summary()
    assert cal["ece_by_group"]["A"] < 1e-12, cal["ece_by_group"]
    assert abs(cal["ece_by_group"]["B"] - 0.18) < 1e-9, cal["ece_by_group"]
    assert abs(cal["calibration_gap"]["B"] - 0.18) < 1e-9
    print(f"fairness: calibration ECE A {cal['ece_by_group']['A']:.3f} "
          f"B {cal['ece_by_group']['B']:.3f} (by construction 0.000/0.180)")

    # Probability scores are thresholded for the rate-based metrics.
    prob_report = Fairness("demographic_parity").fit(
        y, pred.astype(float) * 0.4 + 0.3, groups
    ).summary()
    # {"0.3" for pred 0, "0.7" for pred 1} reproduces the binary rates.
    assert prob_report["selection_rate"] == {"A": 0.45, "B": 0.40}

    refused = 0
    bad_calls = [
        lambda: Fairness(variant="unknown"),
        lambda: Fairness(threshold=1.0),
        lambda: Fairness(n_bins=1),
        lambda: Fairness("demographic_parity").fit(y[:-1], pred, groups),
        lambda: Fairness("demographic_parity").fit(
            np.where(y == 1, 2, y), pred, groups
        ),
        lambda: Fairness("demographic_parity").fit(
            y, np.where(pred == 1, 1.5, pred), groups
        ),
        lambda: Fairness("demographic_parity").fit(
            y, pred, np.array(["A"] * 400)
        ),
        lambda: Fairness("equal_opportunity").fit(
            np.zeros(4, dtype=int),
            np.zeros(4, dtype=int),
            np.array(["A", "A", "B", "B"]),
        ),
        lambda: Fairness("demographic_parity").summary(),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"fairness: {refused}/{len(bad_calls)} malformed calls refused")
    print("fairness demo passed")


if __name__ == "__main__":
    main()
