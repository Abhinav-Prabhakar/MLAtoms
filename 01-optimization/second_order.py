"""Second-order methods — Newton, damped Newton, quasi-Newton, trust regions.

Chapter:   01-optimization
Companion: second_order.md
Tier 2 · 8 variants: newton, damped_newton, gauss_newton,
levenberg_marquardt, bfgs, lbfgs, nonlinear_cg, trust_region

One entry point, `minimise`, drives every variant. The caller supplies the
objective `f`, its gradient `grad`, and whichever of `hess`, `jac` and
`residuals` the variant needs: `newton`/`damped_newton`/`trust_region` want
`hess`, `gauss_newton`/`levenberg_marquardt` want a least-squares residual
function, and `bfgs`/`lbfgs`/`nonlinear_cg` want only `f` and `grad`.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "newton",
    "damped_newton",
    "gauss_newton",
    "levenberg_marquardt",
    "bfgs",
    "lbfgs",
    "nonlinear_cg",
    "trust_region",
)

_HESS_VARIANTS = ("newton", "damped_newton", "trust_region")
_LS_VARIANTS = ("gauss_newton", "levenberg_marquardt")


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


def _check_vector(value, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr.copy()


def _armijo(f, x, fx, grad, direction, alpha0=1.0):
    """Backtracking Armijo search along `direction`; returns (alpha, x_new, f_new)."""
    slope = float(grad @ direction)
    if slope >= 0.0:
        raise RuntimeError("search direction is not a descent direction")
    alpha = float(alpha0)
    for _ in range(60):
        candidate = x + alpha * direction
        value = float(f(candidate))
        if np.isfinite(value) and value <= fx + 1e-4 * alpha * slope:
            return alpha, candidate, value
        alpha *= 0.5
    raise RuntimeError("Armijo backtracking failed to find a decrease")


def _solve(matrix, rhs, hint):
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(hint) from error


def _line_minimise(f, grad, x, direction):
    """Approximate exact line minimisation along `direction` (for CG).

    Brackets a minimum of phi(a) = f(x + a p) by doubling, then refines with
    secant/bisection on phi'(a) = grad(x + a p)^T p until |phi'| is small
    relative to |phi'(0)|.
    """
    def deriv(alpha):
        return float(grad(x + alpha * direction) @ direction)

    d0 = deriv(0.0)
    if d0 >= 0.0:
        raise RuntimeError("search direction is not a descent direction")
    lo, hi = 0.0, 1.0
    for _ in range(60):
        if deriv(hi) >= 0.0:
            break
        lo, hi = hi, 2.0 * hi
    else:
        raise RuntimeError("line minimisation failed to bracket a minimum")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if deriv(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _trust_region_step(grad_vec, hess, radius):
    """Exact trust-region Newton step via the eigendecomposition of `hess`."""
    sym = 0.5 * (hess + hess.T)
    values, vectors = np.linalg.eigh(sym)
    rotated = vectors.T @ grad_vec
    if values.min() > 0.0:
        step = -vectors @ (rotated / values)
        if float(np.linalg.norm(step)) <= radius:
            return step
    lam_lo = max(0.0, -float(values.min())) + 1e-12
    lam_hi = lam_lo + 1.0

    def step_norm(lam):
        return float(np.linalg.norm(rotated / (values + lam)))

    while step_norm(lam_hi) > radius:
        lam_hi = lam_lo + 2.0 * (lam_hi - lam_lo)
        if lam_hi > 1e16:
            raise RuntimeError("trust-region radius cannot be met")
    for _ in range(100):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        if step_norm(lam_mid) > radius:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
    lam = 0.5 * (lam_lo + lam_hi)
    return -vectors @ (rotated / (values + lam))


def minimise(
    f,
    grad,
    x0,
    *,
    variant: str = "newton",
    hess=None,
    jac=None,
    residuals=None,
    max_iter: int = 100,
    tol: float = 1e-9,
    memory: int = 5,
    trust_radius: float = 1.0,
    damping: float = 1e-3,
):
    """Minimise `f` from `x0` with the chosen second-order `variant`.

    Parameters
    ----------
    f : callable mapping a 1-D array (d,) to a float.
    grad : callable mapping (d,) to the gradient (d,).
    x0 : array-like (d,), starting point.
    variant : one of VARIANTS.
    hess : callable (d,) -> (d, d); required by newton, damped_newton and
        trust_region.
    jac : callable (d,) -> (m, d) Jacobian of `residuals`; required by
        gauss_newton and levenberg_marquardt.
    residuals : callable (d,) -> (m,); required by the least-squares variants,
        where f is treated as 0.5 * ||residuals(x)||^2.
    max_iter : int, iteration cap.
    tol : float, stop when ||grad(x)||_inf <= tol * (1 + ||grad(x0)||_inf).
    memory : int, number of correction pairs kept by lbfgs.
    trust_radius : float, initial radius for trust_region.
    damping : float, initial Levenberg damping for damped_newton and
        levenberg_marquardt.

    Returns
    -------
    x : ndarray (d,), the final point.
    info : dict with `f_history` (list of floats, starting at f(x0)),
        `n_iter`, `f` (final value) and, for bfgs/lbfgs, the last secant pair
        `s_pair`/`y_pair` together with the final inverse-Hessian estimate
        `H_inv` (dense for bfgs, the two-loop operator applied to y for lbfgs
        is not materialised, so `H_inv` is None there).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if not callable(f) or not callable(grad):
        raise ValueError("f and grad must be callable")
    x = _check_vector(x0, "x0")
    max_iter = _positive_int(max_iter, "max_iter")
    tol = _nonnegative_float(tol, "tol")
    memory = _positive_int(memory, "memory")
    radius = _positive_float(trust_radius, "trust_radius")
    lam = _positive_float(damping, "damping")
    if variant in _HESS_VARIANTS and not callable(hess):
        raise ValueError(f"variant {variant!r} needs a callable hess")
    if variant in _LS_VARIANTS and (not callable(jac) or not callable(residuals)):
        raise ValueError(f"variant {variant!r} needs callable jac and residuals")
    dim = x.size

    def value(point):
        out = float(f(point))
        if not np.isfinite(out):
            raise RuntimeError("objective returned a non-finite value")
        return out

    def gradient(point):
        out = _check_vector(grad(point), "grad(x)")
        if out.shape != x.shape:
            raise ValueError("grad(x) must have the same shape as x")
        return out

    fx = value(x)
    gx = gradient(x)
    threshold = tol * (1.0 + float(np.max(np.abs(gx))))
    history = [fx]
    info = {"s_pair": None, "y_pair": None, "H_inv": None}
    pairs_s = []
    pairs_y = []
    h_inv = np.eye(dim)
    direction = -gx.copy()
    iterations = 0

    for iterations in range(1, max_iter + 1):
        if float(np.max(np.abs(gx))) <= threshold:
            iterations -= 1
            break
        if variant == "newton":
            mat = np.asarray(hess(x), dtype=float)
            direction = _solve(mat, -gx, "singular Hessian; use damped_newton")
            x = x + direction
            fx = value(x)
        elif variant == "damped_newton":
            mat = np.asarray(hess(x), dtype=float)
            accepted = False
            for _ in range(50):
                direction = _solve(
                    mat + lam * np.eye(dim), -gx, "singular damped Hessian"
                )
                trial = x + direction
                trial_f = float(f(trial))
                if np.isfinite(trial_f) and trial_f < fx:
                    x, fx = trial, trial_f
                    lam = max(lam / 3.0, 1e-12)
                    accepted = True
                    break
                lam *= 10.0
            if not accepted:
                raise RuntimeError("damped Newton could not decrease the objective")
        elif variant in _LS_VARIANTS:
            res = _check_vector(residuals(x), "residuals(x)")
            jac_mat = np.asarray(jac(x), dtype=float)
            if jac_mat.shape != (res.size, dim):
                raise ValueError("jac(x) must have shape (len(residuals(x)), len(x))")
            normal = jac_mat.T @ jac_mat
            rhs = -(jac_mat.T @ res)
            if variant == "gauss_newton":
                direction = _solve(
                    normal + 1e-10 * np.eye(dim), rhs, "singular J^T J"
                )
                _, x, fx = _armijo(f, x, fx, gx, direction)
            else:
                accepted = False
                nu = 2.0
                for _ in range(50):
                    scale = np.maximum(np.diag(normal), 1e-12)
                    direction = _solve(
                        normal + lam * np.diag(scale), rhs, "singular LM system"
                    )
                    trial = x + direction
                    trial_f = float(f(trial))
                    if not np.isfinite(trial_f):
                        lam *= nu
                        nu *= 2.0
                        continue
                    model_change = float(direction @ (normal @ direction))
                    predicted = float(rhs @ direction) - 0.5 * model_change
                    actual = fx - trial_f
                    ratio = actual / predicted if predicted > 0 else -1.0
                    if ratio > 0.0:
                        x, fx = trial, trial_f
                        factor = max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                        lam *= factor
                        accepted = True
                        break
                    lam *= nu
                    nu *= 2.0
                if not accepted:
                    raise RuntimeError("Levenberg-Marquardt could not decrease f")
        elif variant == "bfgs":
            direction = -(h_inv @ gx)
            alpha = _line_minimise(f, grad, x, direction)
            x_new = x + alpha * direction
            f_new = value(x_new)
            g_new = gradient(x_new)
            step_vec = x_new - x
            y_vec = g_new - gx
            sy = float(step_vec @ y_vec)
            if sy > 1e-12 * float(step_vec @ step_vec):
                rho = 1.0 / sy
                left = np.eye(dim) - rho * np.outer(step_vec, y_vec)
                right = np.eye(dim) - rho * np.outer(y_vec, step_vec)
                h_inv = left @ h_inv @ right + rho * np.outer(step_vec, step_vec)
                h_inv = 0.5 * (h_inv + h_inv.T)
                if len(pairs_s) == 0:
                    yy = float(y_vec @ y_vec)
                    if yy > 0.0:
                        h_inv = (sy / yy) * np.eye(dim)
                info["s_pair"] = step_vec.copy()
                info["y_pair"] = y_vec.copy()
                info["H_inv"] = h_inv.copy()
            x, fx, gx = x_new, f_new, g_new
            history.append(fx)
            pairs_s.append(step_vec)
            pairs_y.append(y_vec)
            continue
        elif variant == "lbfgs":
            q_vec = gx.copy()
            alphas = []
            rhos = []
            for s_vec, y_vec in zip(reversed(pairs_s), reversed(pairs_y), strict=True):
                rho = 1.0 / float(y_vec @ s_vec)
                alpha = rho * float(s_vec @ q_vec)
                q_vec = q_vec - alpha * y_vec
                alphas.append(alpha)
                rhos.append(rho)
            if pairs_s:
                s_last, y_last = pairs_s[-1], pairs_y[-1]
                gamma = float(s_last @ y_last) / float(y_last @ y_last)
            else:
                gamma = 1.0
            r_vec = gamma * q_vec
            for (s_vec, y_vec), alpha, rho in zip(
                zip(pairs_s, pairs_y, strict=True),
                reversed(alphas),
                reversed(rhos),
                strict=True,
            ):
                beta = rho * float(y_vec @ r_vec)
                r_vec = r_vec + s_vec * (alpha - beta)
            direction = -r_vec
            alpha = _line_minimise(f, grad, x, direction)
            x_new = x + alpha * direction
            f_new = value(x_new)
            g_new = gradient(x_new)
            step_vec = x_new - x
            y_vec = g_new - gx
            if float(step_vec @ y_vec) > 1e-12 * float(step_vec @ step_vec):
                pairs_s.append(step_vec)
                pairs_y.append(y_vec)
                if len(pairs_s) > memory:
                    pairs_s.pop(0)
                    pairs_y.pop(0)
                info["s_pair"] = step_vec.copy()
                info["y_pair"] = y_vec.copy()
            x, fx, gx = x_new, f_new, g_new
            history.append(fx)
            continue
        elif variant == "nonlinear_cg":
            alpha = _line_minimise(f, grad, x, direction)
            x_new = x + alpha * direction
            g_new = gradient(x_new)
            gg_old = float(gx @ gx)
            beta = 0.0
            if gg_old > 0.0:
                beta = max(0.0, float(g_new @ (g_new - gx)) / gg_old)
            direction = -g_new + beta * direction
            if float(direction @ g_new) >= 0.0:
                direction = -g_new
            x, gx = x_new, g_new
            fx = value(x)
            history.append(fx)
            continue
        elif variant == "trust_region":
            mat = np.asarray(hess(x), dtype=float)
            direction = _trust_region_step(gx, mat, radius)
            trial = x + direction
            trial_f = value(trial)
            quad = float(direction @ mat @ direction)
            predicted = -(float(gx @ direction) + 0.5 * quad)
            ratio = (fx - trial_f) / predicted if predicted > 0 else -1.0
            if ratio > 0.75 and float(np.linalg.norm(direction)) > 0.9 * radius:
                radius *= 2.0
            elif ratio < 0.25:
                radius *= 0.25
            if ratio > 1e-4:
                x, fx = trial, trial_f
            history.append(fx)
            gx = gradient(x)
            continue
        gx = gradient(x)
        history.append(fx)
    info.update({"f_history": history, "n_iter": int(iterations), "f": float(fx)})
    return x, info


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _rosenbrock(point):
    x, y = point
    return float((1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2)


def _rosenbrock_grad(point):
    x, y = point
    return np.array(
        [-2.0 * (1.0 - x) - 400.0 * x * (y - x * x), 200.0 * (y - x * x)]
    )


def _rosenbrock_hess(point):
    x, y = point
    return np.array(
        [[2.0 - 400.0 * y + 1200.0 * x * x, -400.0 * x], [-400.0 * x, 200.0]]
    )


def main() -> None:
    rng = np.random.default_rng(0)
    # Ill-conditioned quadratic: f(x) = 0.5 x^T A x - b^T x, optimum A^-1 b.
    rot, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    A = rot @ np.diag([1.0, 5.0, 25.0, 100.0]) @ rot.T
    b = rng.normal(size=4)
    x_star = np.linalg.solve(A, b)
    f_quad = lambda p: 0.5 * float(p @ A @ p) - float(b @ p)  # noqa: E731
    g_quad = lambda p: A @ p - b  # noqa: E731
    h_quad = lambda p: A.copy()  # noqa: E731
    x0 = np.full(4, 3.0)

    # 1. Newton reaches the exact minimiser of a quadratic in one step.
    x_newton, info = minimise(
        f_quad, g_quad, x0, variant="newton", hess=h_quad, max_iter=5
    )
    err = float(np.linalg.norm(x_newton - x_star))
    assert err < 1e-8, err
    print(f"newton: one-step error {err:.2e} in {info['n_iter']} iterations")

    # 2. Damped Newton and trust region also solve the quadratic, monotonically.
    for variant in ("damped_newton", "trust_region"):
        sol, inf = minimise(
            f_quad, g_quad, x0, variant=variant, hess=h_quad, max_iter=50
        )
        assert float(np.linalg.norm(sol - x_star)) < 1e-6, variant
        hist = np.asarray(inf["f_history"])
        assert np.all(np.diff(hist) <= 1e-12), variant
        print(f"{variant}: error {np.linalg.norm(sol - x_star):.2e}, monotone history")

    # 3. BFGS satisfies the secant condition for its last pair.
    sol, inf = minimise(
        _rosenbrock, _rosenbrock_grad, np.array([-1.2, 1.0]),
        variant="bfgs", max_iter=200,
    )
    assert inf["f"] < 1e-8, inf["f"]
    s_pair, y_pair, h_inv = inf["s_pair"], inf["y_pair"], inf["H_inv"]
    secant_err = float(np.linalg.norm(h_inv @ y_pair - s_pair))
    assert secant_err < 1e-8 * max(1.0, float(np.linalg.norm(s_pair))), secant_err
    print(f"bfgs: Rosenbrock f={inf['f']:.2e}, secant residual {secant_err:.2e}")

    # 4. L-BFGS with a short memory still minimises Rosenbrock.
    sol, inf = minimise(
        _rosenbrock, _rosenbrock_grad, np.array([-1.2, 1.0]),
        variant="lbfgs", max_iter=300, memory=5,
    )
    assert inf["f"] < 1e-6, inf["f"]
    print(f"lbfgs (m=5): Rosenbrock f={inf['f']:.2e} in {inf['n_iter']} iterations")

    # 5. Nonlinear CG (Polak-Ribiere+) converges on the quadratic and Rosenbrock.
    sol, inf = minimise(f_quad, g_quad, x0, variant="nonlinear_cg", max_iter=50)
    assert float(np.linalg.norm(sol - x_star)) < 1e-5
    sol_r, inf_r = minimise(
        _rosenbrock, _rosenbrock_grad, np.array([-1.2, 1.0]),
        variant="nonlinear_cg", max_iter=500,
    )
    assert inf_r["f"] < 1e-4, inf_r["f"]
    print(f"nonlinear_cg: quadratic err {np.linalg.norm(sol - x_star):.2e}, "
          f"Rosenbrock f={inf_r['f']:.2e}")

    # 6. Damped Newton and trust region on Rosenbrock (needs the Hessian).
    for variant in ("damped_newton", "trust_region"):
        sol, inf = minimise(
            _rosenbrock, _rosenbrock_grad, np.array([-1.2, 1.0]),
            variant=variant, hess=_rosenbrock_hess, max_iter=100,
        )
        assert inf["f"] < 1e-6, (variant, inf["f"])
        print(
            f"{variant} on Rosenbrock: f={inf['f']:.2e} in {inf['n_iter']} iterations"
        )

    # 7. Gauss-Newton and Levenberg-Marquardt fit an exponential decay.
    t_grid = np.linspace(0.0, 2.0, 20)
    y_data = 2.0 * np.exp(-1.3 * t_grid)
    y_data = y_data + np.random.default_rng(1).normal(0.0, 0.01, size=t_grid.size)

    def residuals_of(point):
        return point[0] * np.exp(-point[1] * t_grid) - y_data

    def jac_of(point):
        decay = np.exp(-point[1] * t_grid)
        return np.column_stack([decay, -point[0] * t_grid * decay])

    f_ls = lambda p: 0.5 * float(residuals_of(p) @ residuals_of(p))  # noqa: E731
    fits = {}
    for variant in ("gauss_newton", "levenberg_marquardt"):
        sol, inf = minimise(
            f_ls, lambda p: jac_of(p).T @ residuals_of(p), np.array([1.0, 0.5]),
            variant=variant, jac=jac_of, residuals=residuals_of, max_iter=50,
        )
        fits[variant] = inf["f"]
        assert abs(sol[0] - 2.0) < 0.1 and abs(sol[1] - 1.3) < 0.1, (variant, sol)
        print(f"{variant}: a={sol[0]:.3f} b={sol[1]:.3f} f={inf['f']:.2e}")
    assert fits["levenberg_marquardt"] <= fits["gauss_newton"] + 1e-12

    # 8. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: minimise(f_quad, g_quad, x0, variant="newton"),
        lambda: minimise(f_quad, g_quad, x0, variant="gauss_newton"),
        lambda: minimise(f_quad, g_quad, x0, variant="cg"),
        lambda: minimise(f_quad, g_quad, x0, variant="bfgs", max_iter=0),
        lambda: minimise(f_quad, g_quad, x0, variant="trust_region", trust_radius=0.0),
        lambda: minimise(f_quad, g_quad, x0, variant="bfgs", damping=0.0),
        lambda: minimise(f_quad, g_quad, np.array([]), variant="bfgs"),
        lambda: minimise(None, g_quad, x0, variant="bfgs"),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"validation: {refused} malformed calls refused")
    print("second_order demo passed")


if __name__ == "__main__":
    main()
