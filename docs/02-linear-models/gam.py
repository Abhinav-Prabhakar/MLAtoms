"""Generalised additive models — backfitting, penalised, logistic, tGAM.

Chapter:   02-linear-models
Companion: gam.md
Tier 2 · 6 variants: backfitting, penalized, interactions, by_variable,
logistic_gam, tgam
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "backfitting",
    "penalized",
    "interactions",
    "by_variable",
    "logistic_gam",
    "tgam",
)
_SPECS = ("smooth", "linear", "none")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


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


def _bspline_basis(x, t, degree: int) -> np.ndarray:
    xx = np.clip(np.asarray(x, dtype=float).ravel(), t[0],
                 np.nextafter(t[-1], -np.inf))
    B = ((xx[:, None] >= t[None, :-1])
         & (xx[:, None] < t[None, 1:])).astype(float)
    for p in range(1, degree + 1):
        cols = B.shape[1] - 1
        new = np.zeros((len(xx), cols))
        for i in range(cols):
            d1 = t[i + p] - t[i]
            d2 = t[i + p + 1] - t[i + 1]
            if d1 > 0:
                new[:, i] += (xx - t[i]) / d1 * B[:, i]
            if d2 > 0:
                new[:, i] += (t[i + p + 1] - xx) / d2 * B[:, i + 1]
        B = new
    return B


def _clamped_t(lo, hi, interior, degree):
    full = np.concatenate([[lo], interior, [hi]])
    return np.concatenate(
        [np.full(degree, lo), full, np.full(degree, hi)]
    )


def _diff_penalty(m: int) -> np.ndarray:
    if m < 3:
        return np.eye(m) * 1e-6
    D = np.zeros((m - 2, m))
    for i in range(m - 2):
        D[i, i:i + 3] = [1.0, -2.0, 1.0]
    return D.T @ D


class _Block:
    """One additive component: a centred basis plus its penalty."""

    def __init__(self, name, kind, cols, knots_list, means, penalty):
        self.name = name
        self.kind = kind
        self.cols = cols
        self.knots_list = knots_list
        self.means = means
        self.penalty = penalty


class GAM:
    """Generalised additive model eta = b + sum_j f_j(x_j) (+ pairs).

    Smooth components are centred cubic B-spline bases (columns
    centred on the training data, which fixes the additive constants
    into the intercept) with a second-difference coefficient penalty
    of strength lam. `backfitting` alternates penalised smoothers;
    `penalized` solves the same penalised system jointly.
    `interactions` adds tensor-product B-spline pair terms (quadratic
    marginals), fitted by backfitting. `by_variable` takes a
    per-column spec of "smooth", "linear" or "none" in the
    by_variable argument. `logistic_gam` fits a Bernoulli logit model
    by IRLS, each weighted step solved by backfitting. `tgam` assumes
    t_nu errors and alternates backfitting with the t weights
    (nu + 1) / (nu + (r/s)^2).

    Parameters
    ----------
    variant : one of VARIANTS
    n_knots : int, default 6
        Interior knots per smooth component.
    degree : int, default 3
        B-spline degree for main-effect smooths.
    lam : float, default 1.0
        Second-difference penalty strength.
    by_variable : sequence of str or None
        Per-column spec, required for the by_variable variant and
        forbidden otherwise.
    nu : float, default 4.0
        Student-t degrees of freedom for tgam.
    max_iter : int, default 100
        Backfitting cycles (outer IRLS cycles for logistic/t).
    tol : float, default 1e-8
        Convergence tolerance on the fitted-value change.
    """

    def __init__(
        self,
        variant: str = "backfitting",
        n_knots: int = 6,
        *,
        degree: int = 3,
        lam: float = 1.0,
        by_variable=None,
        nu: float = 4.0,
        max_iter: int = 100,
        tol: float = 1e-8,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.n_knots = _positive_int(n_knots, "n_knots")
        if not isinstance(degree, (int, np.integer)) or \
                isinstance(degree, bool) or not 0 <= int(degree) <= 5:
            raise ValueError("degree must be an integer in [0, 5]")
        self.degree = int(degree)
        self.lam = _nonnegative_float(lam, "lam")
        if variant == "by_variable":
            if by_variable is None:
                raise ValueError(
                    "by_variable variant needs a by_variable spec"
                )
        elif by_variable is not None:
            raise ValueError(
                "by_variable spec is only for the by_variable variant"
            )
        if by_variable is not None:
            spec = tuple(by_variable)
            if any(s not in _SPECS for s in spec):
                raise ValueError(
                    "by_variable entries must be smooth, linear or none"
                )
            self.by_variable = spec
        else:
            self.by_variable = None
        self.nu = _positive_float(nu, "nu")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.tol = _positive_float(tol, "tol")
        self.intercept_: float | None = None
        self.coef_blocks_: list[np.ndarray] | None = None
        self.block_names_: list[str] = []
        self.n_components_: int = 0
        self.scale_: float | None = None
        self.weights_: np.ndarray | None = None
        self.n_iter_: int = 0
        self._blocks: list[_Block] = []
        self._n_features: int = 0

    # -- blocks ------------------------------------------------------------ #
    def _check_xy(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n, d)")
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X and y must be matching (n, d) and (n,)")
        if X.shape[0] < 10:
            raise ValueError("need at least 10 samples")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite")
        return X, y

    def _make_blocks(self, X):
        n, d = X.shape
        blocks: list[_Block] = []
        specs = self.by_variable if self.variant == "by_variable" \
            else tuple("smooth" for _ in range(d))
        if self.by_variable is not None and len(specs) != d:
            raise ValueError("by_variable spec must have one entry per column")
        for j in range(d):
            if specs[j] == "none":
                continue
            xj = X[:, j]
            if np.ptp(xj) <= 0:
                raise ValueError(f"column {j} is constant")
            if specs[j] == "linear":
                basis = xj.reshape(-1, 1)
                blocks.append(_Block(
                    f"x{j}", "linear", (j,), [],
                    basis.mean(axis=0), np.zeros((1, 1)),
                ))
                continue
            lo, hi = float(xj.min()), float(xj.max())
            qs = np.quantile(
                xj, np.linspace(0, 1, self.n_knots + 2)[1:-1]
            )
            interior = np.unique(qs[(qs > lo) & (qs < hi)])
            t = _clamped_t(lo, hi, interior, self.degree)
            basis = _bspline_basis(xj, t, self.degree)
            blocks.append(_Block(
                f"x{j}", "smooth", (j,), [t],
                basis.mean(axis=0),
                _diff_penalty(basis.shape[1]),
            ))
        if self.variant == "interactions":
            for a in range(d):
                for b in range(a + 1, d):
                    blocks.append(self._make_tensor_block(X, a, b))
        if not blocks:
            raise ValueError("no components: every column is 'none'")
        return blocks

    def _make_tensor_block(self, X, a, b):
        mats, ts = [], []
        for j in (a, b):
            xj = X[:, j]
            lo, hi = float(xj.min()), float(xj.max())
            qs = np.quantile(
                xj, np.linspace(0, 1, self.n_knots + 2)[1:-1]
            )
            interior = np.unique(qs[(qs > lo) & (qs < hi)])
            t = _clamped_t(lo, hi, interior, 2)
            ts.append(t)
            mats.append(_bspline_basis(xj, t, 2))
        basis = (mats[0][:, :, None]
                 * mats[1][:, None, :]).reshape(len(X), -1)
        m1, m2 = mats[0].shape[1], mats[1].shape[1]
        penalty = (
            np.kron(_diff_penalty(m1), np.eye(m2))
            + np.kron(np.eye(m1), _diff_penalty(m2))
        )
        return _Block(
            f"x{a}:x{b}", "tensor", (a, b), ts,
            basis.mean(axis=0), penalty,
        )

    def _block_basis(self, block: _Block, X) -> np.ndarray:
        if block.kind == "linear":
            return X[:, [block.cols[0]]] - block.means
        if block.kind == "smooth":
            B = _bspline_basis(X[:, block.cols[0]],
                                block.knots_list[0], self.degree)
            return B - block.means
        mats = [
            _bspline_basis(X[:, j], t, 2)
            for j, t in zip(block.cols, block.knots_list, strict=True)
        ]
        tensor = (mats[0][:, :, None]
                  * mats[1][:, None, :]).reshape(len(X), -1)
        return tensor - block.means

    # -- solvers ----------------------------------------------------------- #
    def _backfit(self, bases, penalties, z, w, intercept, betas, cycles):
        eta = np.full(len(z), intercept)
        for Phi, beta in zip(bases, betas, strict=True):
            eta = eta + Phi @ beta
        it = 0
        while it < cycles:
            it += 1
            old = eta.copy()
            for j, (Phi, P) in enumerate(zip(bases, penalties,
                                             strict=True)):
                partial = z - (eta - Phi @ betas[j])
                XtW = Phi.T * w
                A = XtW @ Phi + self.lam * P \
                    + 1e-8 * np.eye(Phi.shape[1])
                rhs = XtW @ partial
                try:
                    new = np.linalg.solve(A, rhs)
                except np.linalg.LinAlgError:
                    new = np.linalg.pinv(A) @ rhs
                eta = eta + Phi @ (new - betas[j])
                betas[j] = new
            delta = float(np.sum(w * (z - eta)) / np.sum(w))
            intercept = intercept + delta
            eta = eta + delta
            change = np.linalg.norm(eta - old) / (1.0 + np.linalg.norm(old))
            if change < self.tol:
                break
        return intercept, betas, eta, it

    def _joint(self, bases, penalties, z, w):
        Phi = np.hstack(bases) if bases else np.zeros((len(z), 0))
        design = np.column_stack([np.ones(len(z)), Phi])
        pen = np.zeros((design.shape[1], design.shape[1]))
        start = 1
        for P in penalties:
            m = P.shape[0]
            pen[start:start + m, start:start + m] = self.lam * P
            start += m
        XtW = design.T * w
        A = XtW @ design + pen + 1e-8 * np.eye(design.shape[1])
        A[0, 0] -= 1e-8
        coef = np.linalg.solve(A, XtW @ z)
        betas, start = [], 1
        for P in penalties:
            m = P.shape[0]
            betas.append(coef[start:start + m].copy())
            start += m
        return float(coef[0]), betas

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, X, y) -> GAM:
        """Fit; X is (n, d), y is (n,).

        Stores intercept_, coef_blocks_ (one coefficient vector per
        component, in block_names_ order) and constants absorbed by
        the centred bases. For logistic_gam, y must be 0/1 valued.
        """
        X, y = self._check_xy(X, y)
        n, d = X.shape
        self._n_features = d
        self._blocks = self._make_blocks(X)
        self.block_names_ = [b.name for b in self._blocks]
        self.n_components_ = len(self._blocks)
        bases = [self._block_basis(b, X) for b in self._blocks]
        penalties = [b.penalty for b in self._blocks]
        betas = [np.zeros(Phi.shape[1]) for Phi in bases]
        total_iter = 0
        if self.variant == "penalized":
            intercept, betas = self._joint(
                bases, penalties, y, np.ones(n)
            )
            total_iter = 1
        elif self.variant == "logistic_gam":
            if not np.all(np.isin(y, [0.0, 1.0])):
                raise ValueError("logistic_gam needs y in {0, 1}")
            p0 = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
            intercept = float(np.log(p0 / (1 - p0)))
            eta = np.full(n, intercept)
            for outer in range(self.max_iter):
                total_iter = outer + 1
                p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
                w = np.maximum(p * (1 - p), 1e-8)
                z = eta + (y - p) / w
                intercept, betas, eta_new, _c = self._backfit(
                    bases, penalties, z, w, intercept, betas,
                    min(self.max_iter, 25),
                )
                change = np.linalg.norm(eta_new - eta) / (
                    1.0 + np.linalg.norm(eta)
                )
                eta = eta_new
                self.weights_ = w
                if change < self.tol:
                    break
        elif self.variant == "tgam":
            intercept = float(y.mean())
            eta = np.full(n, intercept)
            scale = float(1.4826 * np.median(np.abs(y - np.median(y))))
            scale = max(scale, 1e-6)
            for outer in range(self.max_iter):
                total_iter = outer + 1
                resid = y - eta
                centre = np.median(resid)
                scale = max(
                    float(1.4826 * np.median(np.abs(resid - centre))),
                    1e-6,
                )
                w = (self.nu + 1.0) / (
                    self.nu + (resid / scale) ** 2
                )
                intercept, betas, eta_new, _c = self._backfit(
                    bases, penalties, y, w, intercept, betas,
                    min(self.max_iter, 25),
                )
                change = np.linalg.norm(eta_new - eta) / (
                    1.0 + np.linalg.norm(eta)
                )
                eta = eta_new
                self.weights_ = w
                self.scale_ = scale
                if change < self.tol:
                    break
        else:
            intercept, betas, _eta, total_iter = self._backfit(
                bases, penalties, y, np.ones(n), float(y.mean()),
                betas, self.max_iter,
            )
        self.intercept_ = float(intercept)
        self.coef_blocks_ = betas
        self.n_iter_ = int(total_iter)
        return self

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            if self._n_features == 1:
                X = X.reshape(-1, 1)
            elif X.shape[0] == self._n_features:
                X = X.reshape(1, -1)
            else:
                raise ValueError("X must have shape (n, d)")
        if X.ndim != 2 or X.shape[1] != self._n_features:
            raise ValueError("X must have shape (n, d) with d fitted columns")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        return X

    def _check_fitted(self):
        if self.intercept_ is None or self.coef_blocks_ is None:
            raise RuntimeError("call fit before predicting")

    def predict_components(self, X) -> np.ndarray:
        """Component values f_j(x), shape (n, n_components)."""
        self._check_fitted()
        X = self._check_X(X)
        cols = [
            self._block_basis(block, X) @ beta
            for block, beta in zip(self._blocks, self.coef_blocks_,
                                   strict=True)
        ]
        return np.column_stack(cols) if cols else np.zeros((len(X), 0))

    def decision_function(self, X) -> np.ndarray:
        """Linear predictor eta, shape (n,)."""
        self._check_fitted()
        return self.predict_components(X).sum(axis=1) + float(self.intercept_)

    def predict(self, X) -> np.ndarray:
        """Response prediction: eta, or sigmoid(eta) for logistic_gam."""
        eta = self.decision_function(X)
        if self.variant == "logistic_gam":
            return 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        return eta

    def predict_proba(self, X) -> np.ndarray:
        """Bernoulli probabilities (n, 2); logistic_gam only."""
        self._check_fitted()
        if self.variant != "logistic_gam":
            raise RuntimeError(
                "predict_proba is only for the logistic_gam variant"
            )
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


def _corr(a, b) -> float:
    return float(np.corrcoef(np.asarray(a), np.asarray(b))[0, 1])


def _auc(scores, labels) -> float:
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    npos, nneg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - npos * (npos + 1) / 2)
                 / (npos * nneg))


def main() -> None:
    rng = np.random.default_rng(0)
    n, d = 600, 3
    X = rng.uniform(0.0, 1.0, size=(n, d))
    f1 = np.sin(2 * np.pi * X[:, 0])
    f2 = (X[:, 1] - 0.5) ** 2 - 1.0 / 12.0
    f3 = 1.5 * (X[:, 2] - 0.5)
    y_true_mean = 2.0 + f1 + f2 + f3
    y = y_true_mean + rng.normal(0, 0.2, size=n)
    Xt = rng.uniform(0.0, 1.0, size=(2000, d))
    f1t = np.sin(2 * np.pi * Xt[:, 0])
    f2t = (Xt[:, 1] - 0.5) ** 2 - 1.0 / 12.0
    f3t = 1.5 * (Xt[:, 2] - 0.5)
    mean_t = 2.0 + f1t + f2t + f3t
    true_comps = [f1t, f2t, f3t]

    models = {}
    for variant in ("backfitting", "penalized"):
        model = GAM(variant, n_knots=7, lam=1.0).fit(X, y)
        models[variant] = model
        rmse = float(np.sqrt(np.mean((model.predict(Xt) - mean_t) ** 2)))
        comps = model.predict_components(Xt)
        corrs = [
            _corr(comps[:, j] - comps[:, j].mean(),
                  true_comps[j] - true_comps[j].mean())
            for j in range(3)
        ]
        print(
            f"{variant:12s} test RMSE {rmse:.4f}; component correlations "
            f"{np.round(corrs, 4)}"
        )
        assert rmse < 0.12, (variant, rmse)
        assert min(corrs) > 0.9, (variant, corrs)
    agree = float(np.abs(
        models["backfitting"].predict(Xt)
        - models["penalized"].predict(Xt)
    ).max())
    print(f"backfitting vs penalized max prediction diff: {agree:.4f}")
    assert agree < 0.05, agree

    # by_variable: third column enters linearly, exactly.
    by_lin = GAM(
        "by_variable", n_knots=7, lam=1.0,
        by_variable=("smooth", "smooth", "linear"),
    ).fit(X, y)
    grid = np.linspace(0.0, 1.0, 21)
    Xg = np.column_stack([np.full(21, 0.5), np.full(21, 0.5), grid])
    comp3 = by_lin.predict_components(Xg)[:, 2]
    assert np.allclose(np.diff(comp3, n=2), 0.0, atol=1e-10)
    rmse_by = float(np.sqrt(np.mean((by_lin.predict(Xt) - mean_t) ** 2)))
    print(f"by_variable (linear third) RMSE {rmse_by:.4f}; "
          f"third component exactly linear on a grid")
    assert rmse_by < 0.12, rmse_by
    by_none = GAM(
        "by_variable", n_knots=7, by_variable=("smooth", "none", "none")
    ).fit(X, f1 + rng.normal(0, 0.2, size=n))
    assert by_none.n_components_ == 1, by_none.block_names_

    # Interactions: a pure product term needs the tensor block.
    rng_i = np.random.default_rng(3)
    Xi = rng_i.uniform(0.0, 1.0, size=(800, 2))
    inter = 2.0 * (Xi[:, 0] - 0.5) * (Xi[:, 1] - 0.5)
    yi = 1.0 + np.sin(2 * np.pi * Xi[:, 0]) + inter \
        + rng_i.normal(0, 0.1, size=800)
    Xit = rng_i.uniform(0.0, 1.0, size=(2000, 2))
    mean_it = 1.0 + np.sin(2 * np.pi * Xit[:, 0]) \
        + 2.0 * (Xit[:, 0] - 0.5) * (Xit[:, 1] - 0.5)
    additive = GAM("backfitting", n_knots=6, lam=1.0).fit(Xi, yi)
    rmse_add = float(np.sqrt(np.mean(
        (additive.predict(Xit) - mean_it) ** 2
    )))
    with_inter = GAM(
        "interactions", n_knots=4, lam=1.0
    ).fit(Xi, yi)
    rmse_int = float(np.sqrt(np.mean(
        (with_inter.predict(Xit) - mean_it) ** 2
    )))
    print(
        f"interactions RMSE {rmse_int:.4f} vs additive-only {rmse_add:.4f} "
        f"(components {with_inter.block_names_})"
    )
    assert rmse_int < 0.12, rmse_int
    assert rmse_add > 1.5 * rmse_int, (rmse_add, rmse_int)

    # Logistic GAM recovers a logit-additive probability surface.
    rng_l = np.random.default_rng(4)
    Xl = rng_l.uniform(0.0, 1.0, size=(1500, 2))
    eta_true = -0.5 + 3.0 * (Xl[:, 0] - 0.5) \
        + 2.0 * np.sin(2 * np.pi * Xl[:, 1])
    p_true = 1.0 / (1.0 + np.exp(-eta_true))
    yl = (rng_l.random(1500) < p_true).astype(float)
    Xlt = rng_l.uniform(0.0, 1.0, size=(2000, 2))
    eta_t = -0.5 + 3.0 * (Xlt[:, 0] - 0.5) \
        + 2.0 * np.sin(2 * np.pi * Xlt[:, 1])
    p_t = 1.0 / (1.0 + np.exp(-eta_t))
    ylt = (rng_l.random(2000) < p_t).astype(float)
    logit_model = GAM("logistic_gam", n_knots=6, lam=1.0).fit(Xl, yl)
    proba = logit_model.predict_proba(Xlt)
    auc_v = _auc(proba[:, 1], ylt)
    brier = float(np.mean((proba[:, 1] - ylt) ** 2))
    brier_null = float(np.mean((yl.mean() - ylt) ** 2))
    rmse_p = float(np.sqrt(np.mean((proba[:, 1] - p_t) ** 2)))
    print(
        f"logistic_gam AUC {auc_v:.3f}, Brier {brier:.4f} "
        f"(null {brier_null:.4f}), prob RMSE {rmse_p:.4f}"
    )
    assert auc_v > 0.8, auc_v
    assert brier < brier_null, (brier, brier_null)
    assert rmse_p < 0.15, rmse_p

    # tGAM under heavy-tailed errors beats the Gaussian backfit.
    rng_t = np.random.default_rng(5)
    n_t = 600
    Xt2 = rng_t.uniform(0.0, 1.0, size=(n_t, 2))
    mean_t2 = 1.0 + np.sin(2 * np.pi * Xt2[:, 0]) \
        + (Xt2[:, 1] - 0.5) ** 2
    yt2 = mean_t2 + 0.3 * rng_t.standard_t(3, size=n_t)
    Xte2 = rng_t.uniform(0.0, 1.0, size=(2000, 2))
    mean_te2 = 1.0 + np.sin(2 * np.pi * Xte2[:, 0]) \
        + (Xte2[:, 1] - 0.5) ** 2
    gauss = GAM("backfitting", n_knots=6, lam=1.0).fit(Xt2, yt2)
    tmodel = GAM("tgam", n_knots=6, lam=1.0, nu=4.0).fit(Xt2, yt2)
    rmse_g = float(np.sqrt(np.mean((gauss.predict(Xte2) - mean_te2) ** 2)))
    rmse_tg = float(np.sqrt(np.mean((tmodel.predict(Xte2) - mean_te2) ** 2)))
    print(
        f"tgam RMSE {rmse_tg:.4f} vs Gaussian backfitting {rmse_g:.4f} "
        f"under t3 errors; robust scale {tmodel.scale_:.3f}"
    )
    assert rmse_tg < rmse_g, (rmse_tg, rmse_g)
    assert rmse_tg < 0.2, rmse_tg

    refused = 0
    fitted = GAM("backfitting").fit(X, y)
    bad_calls = [
        lambda: GAM(variant="boosted"),
        lambda: GAM(n_knots=0),
        lambda: GAM(degree=6),
        lambda: GAM(lam=-1.0),
        lambda: GAM(nu=0.0),
        lambda: GAM(max_iter=0),
        lambda: GAM(tol=0.0),
        lambda: GAM("by_variable"),
        lambda: GAM("backfitting", by_variable=("smooth",) * 3),
        lambda: GAM("by_variable", by_variable=("smooth", "cubic")),
        lambda: GAM("by_variable", by_variable=(
            "smooth", "smooth")).fit(X, y),
        lambda: GAM("logistic_gam").fit(X, y),
        lambda: GAM().fit(X, y[:-1]),
        lambda: GAM().predict(X),
        lambda: fitted.predict(np.ones((3, 2))),
        lambda: fitted.predict_proba(X),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("gam demo passed")


if __name__ == "__main__":
    main()
