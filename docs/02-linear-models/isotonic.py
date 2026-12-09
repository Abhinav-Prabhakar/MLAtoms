"""Isotonic regression — PAVA, weighted fits and calibration maps.

Chapter:   02-linear-models
Companion: isotonic.md
Tier 2 · 5 variants: pava, isotonic_l2, decreasing, calibration_map,
isotonic_boost
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "pava",
    "isotonic_l2",
    "decreasing",
    "calibration_map",
    "isotonic_boost",
)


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


def _unit_interval(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return number


def _check_weights(weights, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=float).ravel()
    if w.shape != (n,):
        raise ValueError("weights must have shape (n,)")
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("weights must be positive and finite")
    return w


def pava(y, weights=None, decreasing: bool = False) -> np.ndarray:
    """Pool-adjacent-violators fit of a monotone sequence.

    Solves min sum_i w_i (y_i - f_i)^2 subject to f_0 <= ... <= f_{n-1}
    (reversed when `decreasing`). y and the result have shape (n,);
    weights, if given, have shape (n,) and must be positive.
    """
    values = np.asarray(y, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values.ravel()
    if values.ndim != 1 or values.size == 0:
        raise ValueError("y must be a non-empty 1D array")
    if not np.all(np.isfinite(values)):
        raise ValueError("y must be finite")
    if not isinstance(decreasing, bool):
        raise ValueError("decreasing must be a boolean")
    if decreasing:
        return -pava(-values, weights=weights, decreasing=False)
    w = _check_weights(weights, values.size)
    block_value: list[float] = []
    block_weight: list[float] = []
    block_end: list[int] = []
    for i, (yi, wi) in enumerate(zip(values, w, strict=True)):
        block_value.append(float(yi))
        block_weight.append(float(wi))
        block_end.append(i)
        while len(block_value) >= 2 and block_value[-2] > block_value[-1]:
            w_new = block_weight[-2] + block_weight[-1]
            v_new = (
                block_value[-2] * block_weight[-2]
                + block_value[-1] * block_weight[-1]
            ) / w_new
            real_end = block_end[-1]
            block_value = block_value[:-2] + [v_new]
            block_weight = block_weight[:-2] + [w_new]
            block_end = block_end[:-2] + [real_end]
    out = np.empty_like(values)
    start = 0
    for value, end in zip(block_value, block_end, strict=True):
        out[start : end + 1] = value
        start = end + 1
    return out


class Isotonic:
    """Monotone regression of y on a single ordered variable x.

    Parameters
    ----------
    variant : one of VARIANTS
        `pava` is the direct pool-adjacent-violators fit. `isotonic_l2`
        is the same L2 problem with sample weights emphasised (it
        coincides with `pava` when no weights are given). `decreasing`
        fits a non-increasing map. `calibration_map` fits scores in
        [0, 1] to outcomes in [0, 1] and clips predictions to [0, 1].
        `isotonic_boost` is a stagewise approximation: coarse bins are
        updated by shrunken PAVA fits to binned residuals.
    n_bins : int, default 10
        Number of quantile bins for `isotonic_boost`.
    boost_lr : float, default 0.5
        Shrinkage per boosting stage, in (0, 1].
    boost_iter : int, default 100
        Boosting stages for `isotonic_boost`.
    """

    def __init__(
        self,
        variant: str = "pava",
        *,
        n_bins: int = 10,
        boost_lr: float = 0.5,
        boost_iter: int = 100,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.n_bins = _positive_int(n_bins, "n_bins")
        self.boost_lr = _unit_interval(boost_lr, "boost_lr")
        if self.boost_lr <= 0.0:
            raise ValueError("boost_lr must be positive")
        self.boost_iter = _positive_int(boost_iter, "boost_iter")
        self.x_thresholds_: np.ndarray | None = None
        self.y_thresholds_: np.ndarray | None = None
        self.fitted_: np.ndarray | None = None
        self.blocks_: list[tuple[float, float, float]] = []
        self.n_iter_: int = 0

    @staticmethod
    def _check_xy(X, y):
        x = np.asarray(X, dtype=float)
        if x.ndim == 2 and x.shape[1] == 1:
            x = x.ravel()
        if x.ndim != 1:
            raise ValueError("X must have shape (n,) or (n, 1)")
        yy = np.asarray(y, dtype=float)
        if yy.ndim == 2 and yy.shape[1] == 1:
            yy = yy.ravel()
        if yy.ndim != 1 or yy.shape != x.shape:
            raise ValueError("X and y must be matching 1D arrays")
        if x.size < 2:
            raise ValueError("need at least 2 samples")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(yy))):
            raise ValueError("X and y must be finite")
        return x, yy

    def _fit_boost(self, x, y, w) -> None:
        edges = np.quantile(x, np.linspace(0.0, 1.0, self.n_bins + 1))
        edges = np.unique(edges)
        if edges.size < 3:
            raise RuntimeError("too few distinct x values to bin")
        centres = 0.5 * (edges[:-1] + edges[1:])
        bin_id = np.clip(np.searchsorted(edges, x, side="right") - 1,
                         0, len(centres) - 1)
        counts = np.bincount(bin_id, weights=w, minlength=len(centres))
        if np.any(counts <= 0):
            raise RuntimeError("empty bin in isotonic_boost")
        grand = float(np.sum(w * y) / np.sum(w))
        values = np.full(len(centres), grand)
        it = 0
        while it < self.boost_iter:
            it += 1
            resid = y - values[bin_id]
            rsum = np.bincount(
                bin_id, weights=w * resid, minlength=len(centres)
            )
            step = pava(rsum / counts, weights=counts)
            values = pava(values + self.boost_lr * step, weights=counts)
            if float(np.abs(step).max()) * self.boost_lr < 1e-12:
                break
        self.x_thresholds_ = centres
        self.y_thresholds_ = values
        self.n_iter_ = int(it)

    def fit(self, X, y, sample_weight=None) -> Isotonic:
        """Fit; X is (n,) or (n, 1), y is (n,).

        Stores x_thresholds_ and y_thresholds_ (sorted knots with
        fitted values), fitted_ (predictions on the training rows, in
        input order) and blocks_ as (x_start, x_end, value) runs.
        """
        x, yy = self._check_xy(X, y)
        w = _check_weights(sample_weight, x.size)
        if self.variant == "calibration_map":
            if np.any((x < 0) | (x > 1)):
                raise ValueError("calibration scores must lie in [0, 1]")
            if np.any((yy < 0) | (yy > 1)):
                raise ValueError("calibration outcomes must lie in [0, 1]")
        decreasing = self.variant == "decreasing"
        if self.variant == "isotonic_boost":
            self._fit_boost(x, yy, w)
        else:
            order = np.argsort(x, kind="stable")
            xs, ys, ws = x[order], yy[order], w[order]
            ux, inverse = np.unique(xs, return_inverse=True)
            gw = np.bincount(inverse, weights=ws)
            gm = np.bincount(inverse, weights=ws * ys) / gw
            fitted_u = pava(gm, weights=gw, decreasing=decreasing)
            self.x_thresholds_ = ux
            self.y_thresholds_ = fitted_u
            self.n_iter_ = 1
        self.fitted_ = self.predict(x)
        blocks = []
        start = 0
        vals = self.y_thresholds_
        knots = self.x_thresholds_
        assert vals is not None and knots is not None
        for i in range(1, len(vals) + 1):
            if i == len(vals) or vals[i] != vals[start]:
                blocks.append(
                    (float(knots[start]), float(knots[i - 1]),
                     float(vals[start]))
                )
                start = i
        self.blocks_ = blocks
        return self

    def predict(self, X) -> np.ndarray:
        """Predict; X is (n,) or (n, 1), returns (n,).

        Linear interpolation between knots, constant outside the
        training range; calibration maps are clipped to [0, 1].
        """
        if self.x_thresholds_ is None or self.y_thresholds_ is None:
            raise RuntimeError("call fit before predicting")
        x = np.asarray(X, dtype=float)
        if x.ndim == 2 and x.shape[1] == 1:
            x = x.ravel()
        if x.ndim != 1:
            raise ValueError("X must have shape (n,) or (n, 1)")
        if not np.all(np.isfinite(x)):
            raise ValueError("X must be finite")
        out = np.interp(x, self.x_thresholds_, self.y_thresholds_)
        if self.variant == "calibration_map":
            out = np.clip(out, 0.0, 1.0)
        return out


def _brute_force_isotonic(y: np.ndarray) -> tuple[np.ndarray, float]:
    n = len(y)
    best_fit, best_sse = None, np.inf
    for mask in range(1 << (n - 1)):
        cuts = [0] + [i + 1 for i in range(n - 1) if mask >> i & 1] + [n]
        fit = np.empty(n)
        means = [
            float(np.mean(y[cuts[j]:cuts[j + 1]]))
            for j in range(len(cuts) - 1)
        ]
        if any(b < a for a, b in zip(means, means[1:], strict=False)):
            continue
        for j, m in enumerate(means):
            fit[cuts[j]:cuts[j + 1]] = m
        sse = float(np.sum((y - fit) ** 2))
        if sse < best_sse:
            best_sse, best_fit = sse, fit
    assert best_fit is not None
    return best_fit, best_sse


def main() -> None:
    # Hand-checked pooling and an exact brute-force check on small n.
    hand = pava(np.array([3.0, 1.0, 2.0, 4.0]))
    assert np.allclose(hand, [2.0, 2.0, 2.0, 4.0]), hand
    rng = np.random.default_rng(0)
    y_small = rng.normal(size=9)
    got = pava(y_small)
    brute_fit, brute_sse = _brute_force_isotonic(y_small)
    got_sse = float(np.sum((y_small - got) ** 2))
    assert np.all(np.diff(got) >= -1e-12)
    assert abs(got_sse - brute_sse) < 1e-10, (got_sse, brute_sse)
    assert np.allclose(got, brute_fit), (got, brute_fit)
    print(
        f"pava == brute-force optimum on n=9 (SSE {got_sse:.4f}); "
        f"monotone output verified"
    )
    dec = pava(np.array([1.0, 3.0, 2.0]), decreasing=True)
    assert np.allclose(dec, [2.0, 2.0, 2.0]), dec

    # Known monotone function, unsorted inputs.
    rng = np.random.default_rng(1)
    n = 400
    x = rng.uniform(0.0, 1.0, size=n)
    f_true = x**3
    y = f_true + rng.normal(0, 0.05, size=n)
    model = Isotonic("pava").fit(x, y)
    grid = np.linspace(0.0, 1.0, 201)
    pred_grid = model.predict(grid)
    assert np.all(np.diff(pred_grid) >= -1e-12)
    rmse = float(np.sqrt(np.mean((model.fitted_ - f_true) ** 2)))
    print(f"pava recovers x^3 with fitted RMSE {rmse:.4f} (noise 0.05)")
    assert rmse < 0.09, rmse

    # Weighted L2: heavy weight on the first of two violators.
    wmodel = Isotonic("isotonic_l2").fit(
        np.array([0.0, 1.0]), np.array([10.0, 0.0]),
        sample_weight=np.array([1.0, 9.0]),
    )
    assert np.allclose(wmodel.y_thresholds_, [1.0, 1.0]), wmodel
    plain = Isotonic("pava").fit(x, y)
    weighted = Isotonic("isotonic_l2").fit(x, y)
    assert np.array_equal(plain.y_thresholds_, weighted.y_thresholds_)
    print("isotonic_l2 weighted pooling gives pooled value 1.0; "
          "unweighted matches pava")

    # Decreasing fit of a decreasing function.
    y_dec = 1.0 - x**2 + rng.normal(0, 0.05, size=n)
    dmodel = Isotonic("decreasing").fit(x, y_dec)
    assert np.all(np.diff(dmodel.predict(grid)) <= 1e-12)
    rmse_dec = float(
        np.sqrt(np.mean((dmodel.fitted_ - (1.0 - x**2)) ** 2))
    )
    assert rmse_dec < 0.09, rmse_dec
    print(f"decreasing recovers 1-x^2 with fitted RMSE {rmse_dec:.4f}")

    # Calibration: true outcome mean is s^2, scores are raw s.
    rng_c = np.random.default_rng(2)
    nc = 5000
    scores = rng_c.uniform(0.0, 1.0, size=nc)
    outcomes = (rng_c.random(nc) < scores**2).astype(float)
    cal = Isotonic("calibration_map").fit(scores, outcomes)
    raw_rmse = float(np.sqrt(np.mean((grid - grid**2) ** 2)))
    cal_rmse = float(
        np.sqrt(np.mean((cal.predict(grid) - grid**2) ** 2))
    )
    print(
        f"calibration_map RMSE to s^2: {cal_rmse:.4f} "
        f"vs raw scores {raw_rmse:.4f}"
    )
    assert cal_rmse < 0.6 * raw_rmse, (cal_rmse, raw_rmse)
    assert np.all((cal.predict(grid) >= 0.0) & (cal.predict(grid) <= 1.0))

    # Stagewise boosting on coarse bins approaches the direct fit.
    boost1 = Isotonic(
        "isotonic_boost", n_bins=8, boost_lr=0.5, boost_iter=1
    ).fit(x, y)
    boost = Isotonic(
        "isotonic_boost", n_bins=8, boost_lr=0.5, boost_iter=200
    ).fit(x, y)
    rmse_b1 = float(np.sqrt(np.mean((boost1.fitted_ - f_true) ** 2)))
    rmse_b = float(np.sqrt(np.mean((boost.fitted_ - f_true) ** 2)))
    assert np.all(np.diff(boost.predict(grid)) >= -1e-12)
    print(
        f"isotonic_boost RMSE after 1 stage {rmse_b1:.4f}, "
        f"after {boost.n_iter_} stages {rmse_b:.4f}"
    )
    assert rmse_b < rmse_b1 + 0.02 and rmse_b < 0.12, (rmse_b, rmse_b1)

    refused = 0
    fitted = Isotonic("pava").fit(x, y)
    bad_calls = [
        lambda: Isotonic(variant="pooling"),
        lambda: Isotonic(n_bins=0),
        lambda: Isotonic(boost_lr=0.0),
        lambda: Isotonic(boost_lr=1.5),
        lambda: Isotonic(boost_iter=0),
        lambda: pava(np.array([])),
        lambda: pava(np.array([1.0, np.nan])),
        lambda: pava(np.array([1.0, 2.0]), weights=np.array([1.0, 0.0])),
        lambda: pava(np.array([1.0, 2.0]), decreasing=1),
        lambda: Isotonic().fit(np.ones((4, 2)), np.ones(4)),
        lambda: Isotonic().fit(x[:10], y[:9]),
        lambda: Isotonic().fit(x, y, sample_weight=-np.ones(n)),
        lambda: Isotonic().predict(x),
        lambda: fitted.predict(np.ones((3, 2))),
        lambda: Isotonic("calibration_map").fit(
            np.array([0.5, 1.5]), np.array([0.0, 1.0])
        ),
        lambda: Isotonic("calibration_map").fit(
            np.array([0.5, 0.7]), np.array([0.0, 2.0])
        ),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("isotonic demo passed")


if __name__ == "__main__":
    main()
