"""Splines — B-splines, natural, P-splines, smoothing and tensor fits.

Chapter:   02-linear-models
Companion: splines.md
Tier 2 · 7 variants: natural_cubic, b_spline, p_spline, truncated_power,
smoothing_spline, cyclic, tensor_product
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "natural_cubic",
    "b_spline",
    "p_spline",
    "truncated_power",
    "smoothing_spline",
    "cyclic",
    "tensor_product",
)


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


def _check_knots(knots, name: str = "knots") -> np.ndarray:
    t = np.asarray(knots, dtype=float).ravel()
    if t.size < 2 or not np.all(np.isfinite(t)):
        raise ValueError(f"{name} must be a finite array of length >= 2")
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return t


def _check_x(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("x must be a non-empty finite array")
    return arr


def bspline_basis(x, knots, degree: int = 3) -> np.ndarray:
    """B-spline basis by the Cox-de Boor recursion.

    knots is the full knot vector t (with boundary repeats for a
    clamped basis), length L >= degree + 2... (at least 2 for
    degree 0). Returns shape (n, L - degree - 1). x is clipped to
    [t[0], t[-1]] so the right endpoint gets the limiting basis.
    """
    degree = _positive_int(degree, "degree") if degree else 0
    if isinstance(degree, bool):
        raise ValueError("degree must be an integer")
    t = np.asarray(knots, dtype=float).ravel()
    if t.size < degree + 2:
        raise ValueError("knot vector too short for the degree")
    if np.any(np.diff(t) < 0):
        raise ValueError("knots must be non-decreasing")
    xx = np.clip(_check_x(x), t[0], np.nextafter(t[-1], -np.inf))
    B = ((xx[:, None] >= t[None, :-1]) & (xx[:, None] < t[None, 1:]))
    B = B.astype(float)
    for p in range(1, degree + 1):
        cols = B.shape[1] - 1
        new = np.zeros((len(xx), cols))
        for i in range(cols):
            d1 = t[i + p] - t[i]
            d2 = t[i + p + 1] - t[i + 1]
            term1 = 0.0 if d1 == 0 else (xx - t[i]) / d1 * B[:, i]
            term2 = 0.0 if d2 == 0 else (t[i + p + 1] - xx) / d2 * B[:, i + 1]
            new[:, i] = term1 + term2
        B = new
    return B


def _dk(x, knot_j: float, knots: np.ndarray) -> np.ndarray:
    last = knots[-1]
    return (
        np.maximum(x - knot_j, 0.0) ** 3 - np.maximum(x - last, 0.0) ** 3
    ) / (last - knot_j)


def _dk_deriv(x, knot_j: float, knots: np.ndarray) -> np.ndarray:
    last = knots[-1]
    return (
        3.0 * np.maximum(x - knot_j, 0.0) ** 2
        - 3.0 * np.maximum(x - last, 0.0) ** 2
    ) / (last - knot_j)


def natural_cubic_basis(x, knots) -> np.ndarray:
    """Natural cubic spline basis; knots are the full knot sequence.

    For K knots returns (n, K): [1, x, d_1 - d_{K-1}, ...,
    d_{K-2} - d_{K-1}] in 1-based knot indexing. The fitted function
    is linear outside the boundary knots.
    """
    t = _check_knots(knots)
    xx = _check_x(x)
    cols = [np.ones_like(xx), xx]
    for j in range(len(t) - 2):
        cols.append(_dk(xx, t[j], t) - _dk(xx, t[-2], t))
    return np.column_stack(cols)


def _natural_basis_deriv(x, knots) -> np.ndarray:
    t = _check_knots(knots)
    xx = _check_x(x)
    cols = [np.zeros_like(xx), np.ones_like(xx)]
    for j in range(len(t) - 2):
        cols.append(_dk_deriv(xx, t[j], t) - _dk_deriv(xx, t[-2], t))
    return np.column_stack(cols)


def truncated_power_basis(x, knots) -> np.ndarray:
    """Cubic truncated-power basis [1, x, x^2, x^3, (x-t_j)_+^3].

    knots holds the interior knots. Returns (n, 4 + len(knots)).
    """
    xx = _check_x(x)
    t = np.asarray(knots, dtype=float).ravel()
    if t.size and not np.all(np.isfinite(t)):
        raise ValueError("knots must be finite")
    cols = [np.ones_like(xx), xx, xx**2, xx**3]
    for tj in t:
        cols.append(np.maximum(xx - tj, 0.0) ** 3)
    return np.column_stack(cols)


def cyclic_basis(x, knots) -> np.ndarray:
    """Cyclic cubic spline basis from the natural basis null space.

    knots runs from a to b. Columns are the natural cubic basis
    restricted to functions with f(a) = f(b) and f'(a) = f'(b)
    (second derivatives vanish at both ends already); x is wrapped
    into [a, b]. Returns (n, K - 2) for K knots.
    """
    t = _check_knots(knots)
    if len(t) < 4:
        raise ValueError("cyclic basis needs at least 4 knots")
    xx = _check_x(x)
    a, b = float(t[0]), float(t[-1])
    wrapped = a + np.mod(xx - a, b - a)
    vals_a = natural_cubic_basis(np.array([a]), t)[0]
    vals_b = natural_cubic_basis(np.array([b]), t)[0]
    der_a = _natural_basis_deriv(np.array([a]), t)[0]
    der_b = _natural_basis_deriv(np.array([b]), t)[0]
    C = np.vstack([vals_b - vals_a, der_b - der_a])
    _U, _s, Vt = np.linalg.svd(C, full_matrices=True)
    Z = Vt[2:].T
    return natural_cubic_basis(wrapped, t) @ Z


def _second_diff(m: int) -> np.ndarray:
    if m < 3:
        return np.zeros((0, m))
    D = np.zeros((m - 2, m))
    for i in range(m - 2):
        D[i, i:i + 3] = [1.0, -2.0, 1.0]
    return D


class SplineRegressor:
    """Univariate spline regression (tensor product in 2D).

    Parameters
    ----------
    variant : one of VARIANTS
        `natural_cubic` uses the natural basis (linear tails).
        `b_spline` uses clamped B-splines of degree `degree`.
        `p_spline` adds a second-difference penalty lam*||D2 b||^2 on
        the B-spline coefficients. `truncated_power` is the raw
        [1, x, x^2, x^3, (x-t)_+^3] basis. `smoothing_spline` is the
        Reinsch smoothing spline at every unique training x (ignored
        `n_knots`), penalising the integrated squared second
        derivative. `cyclic` imposes periodic value and derivative at
        the boundary knots and wraps inputs. `tensor_product` takes
        X with 2 columns and forms products of marginal B-splines
        with grid second-difference penalties.
    n_knots : int, default 8
        Number of interior knots (quantiles of the training x).
    degree : int, default 3
        B-spline degree for b_spline / p_spline / tensor_product.
    lam : float, default 0.0
        Penalty strength (p_spline, smoothing_spline, tensor_product;
        a ridge on basis coefficients for the other basis variants
        when positive).
    knots : array or None
        Interior univariate knots overriding the quantile default.
    """

    def __init__(
        self,
        variant: str = "natural_cubic",
        n_knots: int = 8,
        *,
        degree: int = 3,
        lam: float = 0.0,
        knots=None,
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
        self.knots = knots
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.knots_: np.ndarray | None = None
        self.values_: np.ndarray | None = None
        self.second_derivatives_: np.ndarray | None = None
        self._beta: np.ndarray | None = None
        self._has_const = False

    # -- design builders --------------------------------------------------- #
    def _interior_knots(self, x):
        if self.knots is not None:
            t = _check_knots(
                np.concatenate([[x.min()], np.asarray(self.knots,
                                                       dtype=float).ravel(),
                                [x.max()]])
            )[1:-1]
            return t
        if self.n_knots == 0:
            return np.array([])
        qs = np.quantile(
            x, np.linspace(0, 1, self.n_knots + 2)[1:-1]
        )
        return np.unique(qs[(qs > x.min()) & (qs < x.max())])

    def _clamped_t(self, lo, hi, interior):
        full = np.concatenate([[lo], interior, [hi]])
        deg = self.degree
        return np.concatenate(
            [np.full(deg, lo), full, np.full(deg, hi)]
        )

    def _univariate_design(self, x):
        """Return (basis, penalty_factor, has_const) for stored knots."""
        full = self.knots_
        assert full is not None
        lo, hi = float(full[0]), float(full[-1])
        interior = full[1:-1]
        if self.variant == "natural_cubic":
            Phi = natural_cubic_basis(np.clip(x, lo, hi), full)[:, 1:]
            R = np.sqrt(self.lam) * np.eye(Phi.shape[1]) \
                if self.lam > 0 else np.zeros((0, Phi.shape[1]))
            return Phi, R, False
        if self.variant == "truncated_power":
            Phi = truncated_power_basis(x, interior)[:, 1:]
            R = np.sqrt(self.lam) * np.eye(Phi.shape[1]) \
                if self.lam > 0 else np.zeros((0, Phi.shape[1]))
            return Phi, R, False
        if self.variant in ("b_spline", "p_spline"):
            t = self._clamped_t(lo, hi, interior)
            Phi = bspline_basis(np.clip(x, lo, hi), t, self.degree)
            if self.variant == "p_spline" and self.lam > 0:
                R = np.sqrt(self.lam) * _second_diff(Phi.shape[1])
            elif self.lam > 0:
                R = np.sqrt(self.lam) * np.eye(Phi.shape[1])
            else:
                R = np.zeros((0, Phi.shape[1]))
            return Phi, R, True
        # cyclic
        Phi = cyclic_basis(x, full)
        R = np.sqrt(self.lam) * np.eye(Phi.shape[1]) \
            if self.lam > 0 else np.zeros((0, Phi.shape[1]))
        return Phi, R, False

    def _tensor_design(self, X):
        mats = []
        for j in range(2):
            lo, hi = self.x_mins_[j], self.x_maxs_[j]
            interior = self._tensor_interior_[j]
            t = self._clamped_t(lo, hi, interior)
            mats.append(bspline_basis(np.clip(X[:, j], lo, hi), t,
                                      self.degree))
        Phi = (mats[0][:, :, None] * mats[1][:, None, :]).reshape(
            len(X), -1
        )
        if self.lam > 0:
            m1, m2 = mats[0].shape[1], mats[1].shape[1]
            D1 = np.sqrt(self.lam) * np.kron(_second_diff(m1),
                                             np.eye(m2))
            D2 = np.sqrt(self.lam) * np.kron(np.eye(m1),
                                             _second_diff(m2))
            R = np.vstack([D1, D2])
        else:
            R = np.zeros((0, Phi.shape[1]))
        return Phi, R, True

    # -- smoothing spline -------------------------------------------------- #
    def _fit_smoothing(self, x, y):
        knots, inverse = np.unique(x, return_inverse=True)
        K = len(knots)
        if K < 4:
            raise ValueError("smoothing_spline needs >= 4 distinct x")
        if K > 600:
            raise ValueError(
                "smoothing_spline uses every unique x (cost O(K^3)); "
                "subsample or bin the inputs first"
            )
        counts = np.bincount(inverse).astype(float)
        ybar = np.bincount(inverse, weights=y) / counts
        h = np.diff(knots)
        T = np.zeros((K, K))
        S = np.zeros((K, K))
        T[0, 0] = 1.0
        T[-1, -1] = 1.0
        for i in range(1, K - 1):
            T[i, i - 1] = h[i - 1]
            T[i, i] = 2.0 * (h[i - 1] + h[i])
            T[i, i + 1] = h[i]
            S[i, i - 1] = 6.0 / h[i - 1]
            S[i, i] = -6.0 * (1.0 / h[i - 1] + 1.0 / h[i])
            S[i, i + 1] = 6.0 / h[i]
        A = np.linalg.solve(T, S)
        Wp = np.zeros((K, K))
        diag = np.empty(K)
        diag[0] = h[0] / 3.0
        diag[-1] = h[-1] / 3.0
        diag[1:-1] = (h[:-1] + h[1:]) / 3.0
        np.fill_diagonal(Wp, diag)
        idx = np.arange(K - 1)
        Wp[idx, idx + 1] = h / 6.0
        Wp[idx + 1, idx] = h / 6.0
        P = A.T @ Wp @ A
        values = np.linalg.solve(
            np.diag(counts) + self.lam * P, counts * ybar
        )
        self.knots_ = knots
        self.values_ = values
        self.second_derivatives_ = A @ values
        self.coef_ = values.copy()
        self.intercept_ = 0.0
        self._beta = values
        return self

    def _predict_smoothing(self, x):
        t = self.knots_
        f = self.values_
        M = self.second_derivatives_
        assert t is not None and f is not None and M is not None
        h = np.diff(t)
        out = np.empty_like(x, dtype=float)
        left = x < t[0]
        right = x >= t[-1]
        mid = ~(left | right)
        slope_l = (f[1] - f[0]) / h[0] - h[0] * (2 * M[0] + M[1]) / 6.0
        slope_r = (f[-1] - f[-2]) / h[-1] \
            + h[-1] * (M[-2] + 2 * M[-1]) / 6.0
        out[left] = f[0] + slope_l * (x[left] - t[0])
        out[right] = f[-1] + slope_r * (x[right] - t[-1])
        if np.any(mid):
            xm = x[mid]
            i = np.clip(np.searchsorted(t, xm, side="right") - 1,
                        0, len(t) - 2)
            hi = h[i]
            Acoef = (t[i + 1] - xm) / hi
            Bcoef = (xm - t[i]) / hi
            out[mid] = (
                Acoef * f[i] + Bcoef * f[i + 1]
                + ((Acoef**3 - Acoef) * M[i]
                   + (Bcoef**3 - Bcoef) * M[i + 1]) * hi**2 / 6.0
            )
        return out

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, X, y) -> SplineRegressor:
        """Fit; X is (n,), (n, 1), or (n, 2) for tensor_product.

        y is (n,). Stores coef_ (basis coefficients; knot values for
        smoothing_spline) and intercept_ (0 when the basis carries
        its own constant, as B-spline bases do).
        """
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError("y must be a 1D array of shape (n,)")
        Xarr = np.asarray(X, dtype=float)
        if Xarr.ndim == 1:
            Xarr = Xarr.reshape(-1, 1)
        if Xarr.ndim != 2 or Xarr.shape[0] != y.shape[0]:
            raise ValueError("X and y must be matching (n, ...) and (n,)")
        if not (np.all(np.isfinite(Xarr)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite")
        if self.variant == "tensor_product":
            if Xarr.shape[1] != 2:
                raise ValueError("tensor_product needs X with 2 columns")
            if self.knots is not None:
                raise ValueError("knots is univariate; omit for tensor")
            self.x_mins_ = Xarr.min(axis=0)
            self.x_maxs_ = Xarr.max(axis=0)
            self._tensor_interior_ = []
            for j in range(2):
                qs = np.quantile(
                    Xarr[:, j],
                    np.linspace(0, 1, self.n_knots + 2)[1:-1],
                )
                qs = np.unique(qs[(qs > self.x_mins_[j])
                                  & (qs < self.x_maxs_[j])])
                self._tensor_interior_.append(qs)
            Phi, R, has_const = self._tensor_design(Xarr)
            self._fit_basis(Phi, R, has_const, y)
            return self
        if Xarr.shape[1] != 1:
            raise ValueError(
                "univariate spline variants need X with 1 column"
            )
        x = Xarr[:, 0]
        self.x_min_, self.x_max_ = float(x.min()), float(x.max())
        if not self.x_max_ > self.x_min_:
            raise ValueError("x must not be constant")
        if self.variant == "smoothing_spline":
            if self.knots is not None:
                raise ValueError("smoothing_spline ignores custom knots")
            return self._fit_smoothing(x, y)
        interior = self._interior_knots(x)
        self.knots_ = np.concatenate(
            [[self.x_min_], interior, [self.x_max_]]
        )
        Phi, R, has_const = self._univariate_design(x)
        self._fit_basis(Phi, R, has_const, y)
        return self

    def _fit_basis(self, Phi, R, has_const, y):
        self._has_const = bool(has_const)
        if has_const:
            design = Phi
            penalty = R
        else:
            design = np.column_stack([np.ones(len(y)), Phi])
            penalty = np.column_stack(
                [np.zeros(R.shape[0]), R]
            ) if R.shape[0] else R
        if penalty.shape[0]:
            A_aug = np.vstack([design, penalty])
            y_aug = np.concatenate([y, np.zeros(penalty.shape[0])])
        else:
            A_aug, y_aug = design, y
        beta, *_ = np.linalg.lstsq(A_aug, y_aug, rcond=None)
        self._beta = beta
        if has_const:
            self.intercept_ = 0.0
            self.coef_ = beta.copy()
        else:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:].copy()

    def predict(self, X) -> np.ndarray:
        """Predict; X matches the fitted shapes. Returns (n,)."""
        if self._beta is None:
            raise RuntimeError("call fit before predicting")
        Xarr = np.asarray(X, dtype=float)
        if self.variant == "smoothing_spline":
            if Xarr.ndim == 2 and Xarr.shape[1] != 1:
                raise ValueError("X must have shape (n,) or (n, 1)")
            x = _check_x(Xarr)
            return self._predict_smoothing(x)
        if self.variant == "tensor_product":
            if Xarr.ndim == 1:
                Xarr = Xarr.reshape(1, -1)
            if Xarr.ndim != 2 or Xarr.shape[1] != 2:
                raise ValueError("tensor_product needs X with 2 columns")
            if not np.all(np.isfinite(Xarr)):
                raise ValueError("X must be finite")
            Phi, _R, _hc = self._tensor_design(Xarr)
            return Phi @ self._beta
        if Xarr.ndim == 2 and Xarr.shape[1] != 1:
            raise ValueError("X must have shape (n,) or (n, 1)")
        if Xarr.ndim > 2:
            raise ValueError("X must have shape (n,) or (n, 1)")
        x = _check_x(Xarr)
        if x.size and self.knots_ is not None:
            pass
        Phi, _R, has_const = self._univariate_design(x)
        if has_const:
            return Phi @ self._beta
        return Phi @ self._beta[1:] + self._beta[0]


def roughness(spline: SplineRegressor) -> float:
    """Integral of squared second derivative for a smoothing spline."""
    assert spline.knots_ is not None
    assert spline.second_derivatives_ is not None
    t = spline.knots_
    M = spline.second_derivatives_
    h = np.diff(t)
    return float(
        np.sum(h / 3.0 * (M[:-1] ** 2 + M[:-1] * M[1:] + M[1:] ** 2))
    )


def main() -> None:
    rng = np.random.default_rng(0)

    # B-spline partition of unity and a hand-checked truncated basis.
    xs = np.linspace(0.0, 1.0, 21)
    t_clamped = np.array([0, 0, 0, 0, 0.5, 1, 1, 1, 1], dtype=float)
    B = bspline_basis(xs, t_clamped, degree=3)
    assert B.shape == (21, 5), B.shape
    assert np.allclose(B.sum(axis=1), 1.0), B.sum(axis=1)
    rows = truncated_power_basis(np.array([2.0]), np.array([1.0]))
    assert np.allclose(rows, [[1, 2, 4, 8, 1]]), rows
    print("bspline_basis rows sum to 1; truncated-power row hand-checked")

    # Cubic reproduction is exact for truncated-power and B-spline
    # spaces (both contain every cubic polynomial).
    xc = rng.uniform(0.0, 2.0, size=80)
    yc = 1.0 + 2.0 * xc - 3.0 * xc**2 + 0.5 * xc**3
    for variant in ("truncated_power", "b_spline"):
        fit = SplineRegressor(variant, n_knots=5).fit(xc, yc)
        err = float(np.abs(fit.predict(xc) - yc).max())
        print(f"{variant:18s} cubic reproduction max error {err:.2e}")
        assert err < 1e-6, (variant, err)

    # Natural cubic tails are exactly linear outside the boundary.
    xn = np.linspace(0.0, 3.0, 120)
    yn = np.sin(xn) + rng.normal(0, 0.05, size=len(xn))
    nat = SplineRegressor("natural_cubic", n_knots=8).fit(xn, yn)
    beyond = np.array([3.0, 3.5, 4.0, 4.5])
    second = np.diff(nat.predict(beyond), n=2)
    print(f"natural cubic second differences beyond boundary: "
          f"{np.round(second, 10)}")
    assert np.allclose(second, 0.0, atol=1e-8), second

    # P-spline penalty reduces coefficient roughness vs unpenalised.
    bs = SplineRegressor("b_spline", n_knots=10).fit(xn, yn)
    ps = SplineRegressor(
        "p_spline", n_knots=10, lam=10.0
    ).fit(xn, yn)
    rough_b = float(np.sum(np.diff(bs.coef_, n=2) ** 2))
    rough_p = float(np.sum(np.diff(ps.coef_, n=2) ** 2))
    test_x = np.linspace(0.0, 3.0, 300)
    rmse_p = float(np.sqrt(np.mean((ps.predict(test_x)
                                     - np.sin(test_x)) ** 2)))
    print(
        f"p_spline roughness {rough_p:.4f} vs b_spline {rough_b:.4f}; "
        f"p_spline test RMSE to sin {rmse_p:.4f}"
    )
    assert rough_p < rough_b, (rough_p, rough_b)
    assert rmse_p < 0.1, rmse_p

    # Smoothing spline: lam=0 interpolates; large lam linearises.
    xs_s = np.linspace(0.0, 3.0, 90)
    ys_s = np.sin(xs_s) + rng.normal(0, 0.2, size=len(xs_s))
    interp = SplineRegressor(
        "smoothing_spline", lam=0.0
    ).fit(xs_s, ys_s)
    ierr = float(np.abs(interp.predict(xs_s) - ys_s).max())
    r0 = roughness(interp)
    print(f"smoothing_spline lam=0 interpolation max error {ierr:.2e}")
    assert ierr < 1e-8, ierr
    smooth = SplineRegressor(
        "smoothing_spline", lam=1.0
    ).fit(xs_s, ys_s)
    r1 = roughness(smooth)
    rmse_s = float(np.sqrt(np.mean((smooth.predict(test_x)
                                     - np.sin(test_x)) ** 2)))
    stiff = SplineRegressor(
        "smoothing_spline", lam=1e7
    ).fit(xs_s, ys_s)
    r_big = roughness(stiff)
    grid_pred = stiff.predict(test_x)
    lin_coef = np.polyfit(test_x, grid_pred, 1)
    lin_resid = float(np.abs(
        grid_pred - np.polyval(lin_coef, test_x)
    ).max())
    print(
        f"smoothing lam=1 roughness {r1:.3f} (lam=0: {r0:.3f}), "
        f"test RMSE {rmse_s:.4f}; lam=1e7 roughness {r_big:.2e}, "
        f"max deviation from linear {lin_resid:.4f}"
    )
    assert r1 < r0 and r_big < 1e-3 * r0, (r1, r0, r_big)
    assert rmse_s < 0.15, rmse_s
    assert lin_resid < 0.05, lin_resid

    # Cyclic spline: periodic function, matching endpoint derivative.
    xcyc = rng.uniform(0.0, 1.0, size=200)
    ycyc = np.sin(2 * np.pi * xcyc) + rng.normal(0, 0.1, size=len(xcyc))
    cyc = SplineRegressor("cyclic", n_knots=8).fit(xcyc, ycyc)
    a_c, b_c = float(cyc.knots_[0]), float(cyc.knots_[-1])
    eps_fd = 1e-4
    val_gap = abs(float(cyc.predict(np.array([a_c]))[0]
                         - cyc.predict(np.array([b_c]))[0]))
    der_left = float(
        (cyc.predict(np.array([a_c + eps_fd]))[0]
         - cyc.predict(np.array([a_c]))[0]) / eps_fd
    )
    der_right = float(
        (cyc.predict(np.array([b_c]))[0]
         - cyc.predict(np.array([b_c - eps_fd]))[0]) / eps_fd
    )
    grid_c = np.linspace(0.0, 1.0, 201)
    rmse_c = float(np.sqrt(np.mean(
        (cyc.predict(grid_c) - np.sin(2 * np.pi * grid_c)) ** 2
    )))
    print(
        f"cyclic endpoint value gap {val_gap:.2e}, derivative gap "
        f"{abs(der_left - der_right):.4f}, test RMSE {rmse_c:.4f}"
    )
    assert val_gap < 1e-8, val_gap
    assert abs(der_left - der_right) < 5e-3, (der_left, der_right)
    assert rmse_c < 0.15, rmse_c
    # Wrapped inputs agree with their in-range representatives.
    u_c = a_c + 0.25 * (b_c - a_c)
    v_c = b_c - 0.25 * (b_c - a_c)
    wrapped_gap = float(np.abs(
        cyc.predict(np.array([u_c + (b_c - a_c), v_c - (b_c - a_c)]))
        - cyc.predict(np.array([u_c, v_c]))
    ).max())
    assert wrapped_gap < 1e-10, wrapped_gap

    # Tensor product recovers an interaction surface.
    rng_t = np.random.default_rng(5)
    Xt = rng_t.uniform(0.0, 1.0, size=(500, 2))
    yt = np.sin(np.pi * Xt[:, 0] * Xt[:, 1]) \
        + rng_t.normal(0, 0.05, size=500)
    Xtest = rng_t.uniform(0.0, 1.0, size=(1000, 2))
    ytest = np.sin(np.pi * Xtest[:, 0] * Xtest[:, 1])
    tensor = SplineRegressor(
        "tensor_product", n_knots=5, degree=2, lam=0.1
    ).fit(Xt, yt)
    rmse_t = float(np.sqrt(np.mean(
        (tensor.predict(Xtest) - ytest) ** 2
    )))
    print(f"tensor_product test RMSE {rmse_t:.4f} (noise sd 0.05)")
    assert rmse_t < 0.12, rmse_t

    refused = 0
    fitted = SplineRegressor("natural_cubic").fit(xn, yn)
    bad_calls = [
        lambda: SplineRegressor(variant="fourier"),
        lambda: SplineRegressor(n_knots=0),
        lambda: SplineRegressor(degree=6),
        lambda: SplineRegressor(degree=1.5),
        lambda: SplineRegressor(lam=-1.0),
        lambda: bspline_basis(xs, np.array([0.0]), degree=3),
        lambda: natural_cubic_basis(xs, np.array([1.0, 0.0])),
        lambda: cyclic_basis(xs, np.array([0.0, 0.5, 1.0])),
        lambda: SplineRegressor("tensor_product").fit(xn, yn),
        lambda: SplineRegressor("natural_cubic").fit(
            Xt, yt
        ),
        lambda: SplineRegressor().fit(xn, yn[:-1]),
        lambda: SplineRegressor().predict(xn),
        lambda: fitted.predict(np.ones((3, 2))),
        lambda: SplineRegressor("smoothing_spline").fit(
            np.full(10, 1.0), np.ones(10)
        ),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("splines demo passed")


if __name__ == "__main__":
    main()
