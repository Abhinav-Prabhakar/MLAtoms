"""xRFM — recursive feature machines with AGOP-guided kernel leaves.

Chapter:   19-tabular
Companion: xrfm.md
Tier 3 · 4 variants: xrfm, agop, feature_learning, kernel_leaves
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("xrfm", "agop", "feature_learning", "kernel_leaves")


def _pos_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _pos_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _unit(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
    return number


def _seed_int(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _sqrtm_psd(metric: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (metric + metric.T))
    clipped = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(clipped)[None, :]) @ vectors.T


def _kernel(a: np.ndarray, b: np.ndarray, metric: np.ndarray,
            gamma: float) -> np.ndarray:
    """RBF kernel under the Mahalanobis metric, shape (len(a), len(b))."""
    root = _sqrtm_psd(metric)
    za = a @ root
    zb = b @ root
    dist = (np.sum(za**2, axis=1)[:, None] + np.sum(zb**2, axis=1)[None, :]
            - 2.0 * za @ zb.T)
    return np.exp(-gamma * np.maximum(dist, 0.0))


def _fit_kernel(xs: np.ndarray, y_centred: np.ndarray, metric: np.ndarray,
                gamma: float, lam: float) -> np.ndarray:
    kern = _kernel(xs, xs, metric, gamma)
    system = kern + (lam * xs.shape[0]) * np.eye(xs.shape[0])
    try:
        return np.linalg.solve(system, y_centred)
    except np.linalg.LinAlgError as error:
        raise ValueError("kernel system is singular; increase lam") from error


def _agop(xs: np.ndarray, coef: np.ndarray, metric: np.ndarray,
          gamma: float) -> np.ndarray:
    """Average gradient outer product of the kernel predictor at `xs`."""
    kern = _kernel(xs, xs, metric, gamma)
    weighted = kern * coef[None, :]          # k_ij * alpha_j
    row_sum = weighted.sum(axis=1)           # sum_j alpha_j k_ij
    moment = weighted @ xs                   # sum_j alpha_j k_ij x_j
    grads = -2.0 * gamma * (metric @ (row_sum[:, None] * xs - moment).T).T
    return (grads.T @ grads) / xs.shape[0]


def _normalise_metric(agop: np.ndarray, rho: float) -> np.ndarray:
    d = agop.shape[0]
    trace = float(np.trace(agop))
    if trace <= 1e-12 or not np.isfinite(trace):
        return np.eye(d)
    scaled = agop * (d / trace)
    metric = (1.0 - rho) * np.eye(d) + rho * scaled
    return 0.5 * (metric + metric.T)


class XRFM:
    """Kernel ridge with AGOP feature learning and optional tree splits.

    Rows are standardised with the training mean and spread. A kernel
    leaf is ridge regression in the metric-induced RBF feature space,
    solving `(K + n*lam*I) alpha = y - mean(y)` for coefficients `alpha`.

    Parameters
    ----------
    variant : one of VARIANTS
        `kernel_leaves` is one plain kernel leaf with the identity
        metric. `agop` makes a single AGOP update and refits. 
        `feature_learning` iterates the AGOP update `n_iter` times
        (a recursive feature machine). `xrfm` first learns a global
        metric, splits the data at the median along its top AGOP
        eigenvector, then fits a feature-learning leaf on each side.
    gamma : float, default 0.1
        Bandwidth of the RBF kernel, exp(-gamma * dist_M).
    lam : float, default 0.01
        Ridge strength, scaled by the leaf size.
    n_iter : int, default 4
        AGOP iterations for `feature_learning` and for `xrfm` leaves.
    rho : float, default 0.7
        Damping mixing the normalised AGOP metric with the identity.
    seed : int, default 0
        The fit is deterministic; kept for API uniformity.

    Notes
    -----
    After `fit`, `metric_` holds the (global) metric for the non-tree
    variants, `agop_` the last raw average gradient outer product, and
    for `xrfm`, `leaves_` holds one dict per side with its own metric,
    coefficients and training rows, plus `split_direction_` and
    `split_threshold_` describing the median split.
    """

    def __init__(
        self,
        variant: str = "xrfm",
        *,
        gamma: float = 0.1,
        lam: float = 0.01,
        n_iter: int = 4,
        rho: float = 0.7,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _pos_float(gamma, "gamma")
        self.lam = _pos_float(lam, "lam")
        self.n_iter = _pos_int(n_iter, "n_iter")
        self.rho = _unit(rho, "rho")
        self.seed = _seed_int(seed)
        self._fitted = False

    # -- checks ------------------------------------------------------------ #
    def _check_xy(self, x, y):
        arr = np.asarray(x, dtype=float)
        lab = np.asarray(y, dtype=float)
        if arr.ndim != 2:
            raise ValueError("x must be two-dimensional")
        if lab.ndim != 1 or lab.size != arr.shape[0]:
            raise ValueError("y must be one-dimensional with one entry per row")
        if arr.shape[0] < 40:
            raise ValueError("need at least 40 rows for kernel leaves")
        if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(lab)):
            raise ValueError("x and y must be finite")
        if np.any(lab == lab[0]) and np.all(lab == lab[0]):
            raise ValueError("y must not be constant")
        return arr, lab

    def _check_x(self, x) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit before predict")
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(f"x must have shape (n, {self.n_features_in_})")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x must be finite")
        return arr

    def _standardise(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.mean_[None, :]) / self.scale_[None, :]

    # -- metric learning --------------------------------------------------- #
    def _learn_metric(self, xs: np.ndarray, y: np.ndarray, steps: int):
        d = xs.shape[1]
        metric = np.eye(d)
        centre = float(y.mean())
        coef = _fit_kernel(xs, y - centre, metric, self.gamma, self.lam)
        agop = _agop(xs, coef, metric, self.gamma)
        for _ in range(steps):
            metric = _normalise_metric(agop, self.rho)
            coef = _fit_kernel(xs, y - centre, metric, self.gamma, self.lam)
            agop = _agop(xs, coef, metric, self.gamma)
        return metric, coef, agop, centre

    # -- fit --------------------------------------------------------------- #
    def fit(self, x, y) -> XRFM:
        """Fit on `x` of shape (n, d) and `y` of shape (n,)."""
        arr, lab = self._check_xy(x, y)
        self.n_features_in_ = arr.shape[1]
        self.mean_ = arr.mean(axis=0)
        spread = arr.std(axis=0)
        self.scale_ = np.where(spread > 1e-12, spread, 1.0)
        xs = self._standardise(arr)
        self._x_train_std = xs
        self.leaves_ = None
        if self.variant == "kernel_leaves":
            self.metric_, self.coef_, self.agop_, self.centre_ = (
                self._learn_metric(xs, lab, 0))
            self.steps_done_ = 0
        elif self.variant == "agop":
            self.metric_, self.coef_, self.agop_, self.centre_ = (
                self._learn_metric(xs, lab, 1))
            self.steps_done_ = 1
        elif self.variant == "feature_learning":
            self.metric_, self.coef_, self.agop_, self.centre_ = (
                self._learn_metric(xs, lab, self.n_iter))
            self.steps_done_ = self.n_iter
        else:
            self._fit_tree(xs, lab)
        self._fitted = True
        return self

    def _fit_tree(self, xs: np.ndarray, lab: np.ndarray) -> None:
        metric, _coef, agop, _centre = self._learn_metric(xs, lab, 2)
        self.metric_ = metric
        self.agop_ = agop
        values, vectors = np.linalg.eigh(0.5 * (agop + agop.T))
        direction = vectors[:, int(np.argmax(values))]
        proj = xs @ direction
        threshold = float(np.median(proj))
        left = proj <= threshold
        if left.sum() < 20 or (~left).sum() < 20:
            raise ValueError("AGOP split is degenerate; use feature_learning")
        self.split_direction_ = direction
        self.split_threshold_ = threshold
        self.steps_done_ = 2
        self.leaves_ = []
        for mask in (left, ~left):
            leaf_metric, leaf_coef, leaf_agop, leaf_centre = self._learn_metric(
                xs[mask], lab[mask], self.n_iter)
            self.leaves_.append({
                "mask": mask,
                "x_train": xs[mask],
                "coef": leaf_coef,
                "metric": leaf_metric,
                "agop": leaf_agop,
                "centre": leaf_centre,
            })
        self.centre_ = float(lab.mean())

    # -- predict ----------------------------------------------------------- #
    def predict(self, x) -> np.ndarray:
        """Predict shape (n,) for `x` of shape (n, d)."""
        arr = self._check_x(x)
        xs = self._standardise(arr)
        if self.leaves_ is None:
            kern = _kernel(xs, self.x_train_, self.metric_, self.gamma)
            return self.centre_ + kern @ self.coef_
        out = np.empty(xs.shape[0])
        proj = xs @ self.split_direction_
        for side, leaf in enumerate(self.leaves_):
            rows = proj <= self.split_threshold_ if side == 0 else (
                proj > self.split_threshold_)
            if np.any(rows):
                kern = _kernel(xs[rows], leaf["x_train"], leaf["metric"],
                               self.gamma)
                out[rows] = leaf["centre"] + kern @ leaf["coef"]
        return out

    # keep the training rows used by the global-leaf variants
    @property
    def x_train_(self) -> np.ndarray:  # noqa: N802 - sklearn-style name
        return self._x_train_std

    @x_train_.setter
    def x_train_(self, value: np.ndarray) -> None:
        self._x_train_std = value


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _ridge_mse(x_tr, y_tr, x_te, y_te) -> float:
    mean = x_tr.mean(axis=0)
    scale = np.where(x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0)
    d_tr = np.hstack([(x_tr - mean) / scale, np.ones((len(x_tr), 1))])
    d_te = np.hstack([(x_te - mean) / scale, np.ones((len(x_te), 1))])
    pen = np.eye(d_tr.shape[1])
    pen[-1, -1] = 0.0
    coef = np.linalg.solve(d_tr.T @ d_tr + pen, d_tr.T @ y_tr)
    return float(np.mean((d_te @ coef - y_te) ** 2))


def main() -> None:
    rng = np.random.default_rng(0)
    n = 800
    x = rng.normal(size=(n, 5))
    y = 1.5 * x[:, 0] * x[:, 1] + x[:, 0] ** 2 - 0.5 * x[:, 1]
    y = y + rng.normal(0.0, 0.3, size=n)
    split = 500
    x_tr, y_tr, x_te, y_te = x[:split], y[:split], x[split:], y[split:]
    mean_mse = float(np.mean((y_te - y_tr.mean()) ** 2))
    ridge_mse = _ridge_mse(x_tr, y_tr, x_te, y_te)
    print("xrfm. n=500 train, 300 test; signal in x0, x1 only, x2..x4 noise")
    print(f"  mean predictor MSE {mean_mse:.3f}   linear ridge MSE {ridge_mse:.3f}")
    models = {}
    for variant in VARIANTS:
        model = XRFM(variant).fit(x_tr, y_tr)
        models[variant] = model
        mse = float(np.mean((model.predict(x_te) - y_te) ** 2))
        print(f"  {variant:18s} MSE {mse:.3f}  steps {model.steps_done_}")

    mses = {name: float(np.mean((m.predict(x_te) - y_te) ** 2))
            for name, m in models.items()}
    assert all(v < mean_mse for v in mses.values())
    assert mses["feature_learning"] < mses["kernel_leaves"], mses
    assert mses["xrfm"] < ridge_mse
    print("  AGOP feature learning beats the identity-metric leaf: True")

    learned = models["feature_learning"]
    diag = np.diag(learned.metric_)
    rel = float(np.mean(diag[:2]))
    noise = float(np.mean(diag[2:]))
    assert rel > noise, (diag,)
    print(f"  learned metric diag: relevant {rel:.3f} vs noise {noise:.3f}")

    tree = models["xrfm"]
    assert tree.leaves_ is not None and len(tree.leaves_) == 2
    assert tree.split_direction_.shape == (5,)
    sizes = [int(leaf["mask"].sum()) for leaf in tree.leaves_]
    print(f"  xrfm split sizes {sizes[0]} / {sizes[1]} at the AGOP median")

    refused = 0
    bad_calls = [
        lambda: XRFM("rfm"),
        lambda: XRFM(gamma=0.0),
        lambda: XRFM(lam=-1.0),
        lambda: XRFM(n_iter=0),
        lambda: XRFM(rho=1.0),
        lambda: XRFM(seed=-1),
        lambda: XRFM().fit(x_tr[0], y_tr),
        lambda: XRFM().fit(x_tr, y_tr[:-1]),
        lambda: XRFM().fit(np.full_like(x_tr, np.nan), y_tr),
        lambda: XRFM().fit(x_tr[:30], y_tr[:30]),
        lambda: XRFM().fit(x_tr, np.full_like(y_tr, 1.0)),
        lambda: XRFM().predict(x_te),
        lambda: tree.predict(x_te[:, :2]),
        lambda: tree.predict(np.full_like(x_te, np.inf)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("xrfm demo passed")


if __name__ == "__main__":
    main()
