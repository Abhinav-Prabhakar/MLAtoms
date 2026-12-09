"""Proximal methods — ISTA, FISTA, ADMM and friends for nonsmooth objectives.

Chapter:   01-optimization
Companion: proximal.md
Tier 2 · 8 variants: ista, fista, proximal_gd, projected_gd, admm,
backtracking, split_bregman, proximal_newton

The smooth part throughout is the least-squares term 0.5*||Xw - y||^2 and the
nonsmooth part is lam*||w||_1, handled by its proximal operator (soft
thresholding). `projected_gd` instead constrains w to a Euclidean ball, whose
proximal operator is projection onto the ball.
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "ista",
    "fista",
    "proximal_gd",
    "projected_gd",
    "admm",
    "backtracking",
    "split_bregman",
    "proximal_newton",
)

_LASSO_VARIANTS = (
    "ista",
    "fista",
    "proximal_gd",
    "admm",
    "backtracking",
    "split_bregman",
    "proximal_newton",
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


def _check_matrix(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError("X must be a non-empty 2-D array of shape (n, d)")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be 1-D with len(y) == n")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    return X, y


def soft_threshold(x, kappa: float) -> np.ndarray:
    """Proximal operator of kappa*||.||_1: sign(x) * max(|x| - kappa, 0).

    Parameters
    ----------
    x : array-like, any shape. kappa : float, non-negative threshold.

    Returns ndarray with the shape of `x`.
    """
    kappa = _nonnegative_float(kappa, "kappa")
    arr = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must be finite")
    return np.sign(arr) * np.maximum(np.abs(arr) - kappa, 0.0)


def _project_ball(w: np.ndarray, radius: float) -> np.ndarray:
    norm = float(np.linalg.norm(w))
    if norm <= radius:
        return w.copy()
    return w * (radius / norm)


def _smooth(X, y, w):
    resid = X @ w - y
    return 0.5 * float(resid @ resid), X.T @ resid


def _objective(X, y, w, lam):
    smooth, _ = _smooth(X, y, w)
    return smooth + lam * float(np.sum(np.abs(w)))


def _lipschitz(X):
    gram = X.T @ X
    return float(np.linalg.eigvalsh(gram).max())


def solve_lasso(
    X,
    y,
    lam: float,
    *,
    variant: str = "ista",
    w0=None,
    max_iter: int = 1000,
    tol: float = 1e-10,
    step: float | None = None,
    rho: float = 1.0,
    inner_iter: int = 20,
):
    """Solve min_w 0.5*||Xw - y||^2 + lam*||w||_1 with a proximal `variant`.

    Parameters
    ----------
    X : array-like (n, d) design matrix. y : array-like (n,) targets.
    lam : float, non-negative L1 weight (projected_gd is not used here).
    variant : one of the lasso variants in VARIANTS (not projected_gd).
    w0 : array-like (d,) or None for a zero start.
    max_iter : int, outer iteration cap.
    tol : float, stop when the step ||w_new - w||_inf <= tol*(1 + ||w||_inf).
    step : float or None; proximal_gd step size (default 1/L), backtracking
        initial inverse-Lipschitz guess (default 1/L).
    rho : float, ADMM penalty (split_bregman uses it as its Bregman penalty).
    inner_iter : int, inner ISTA iterations per proximal-Newton outer step.

    Returns (w, info) with w of shape (d,) and info holding `objective`,
    `n_iter`, `objective_history` and, for backtracking, `lipschitz_hat`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant not in _LASSO_VARIANTS:
        raise ValueError(f"variant {variant!r} does not solve the lasso; "
                         "use solve_ball_lsq for projected_gd")
    X, y = _check_matrix(X, y)
    lam = _nonnegative_float(lam, "lam")
    max_iter = _positive_int(max_iter, "max_iter")
    tol = _nonnegative_float(tol, "tol")
    rho = _positive_float(rho, "rho")
    inner_iter = _positive_int(inner_iter, "inner_iter")
    if step is not None:
        step = _positive_float(step, "step")
    dim = X.shape[1]
    if w0 is None:
        w = np.zeros(dim)
    else:
        w = np.asarray(w0, dtype=float)
        if w.shape != (dim,) or not np.all(np.isfinite(w)):
            raise ValueError("w0 must be a finite vector of shape (d,)")
        w = w.copy()
    lip = _lipschitz(X)
    if lip <= 0.0:
        raise RuntimeError("X^T X is zero; the smooth part has no curvature")
    history = [_objective(X, y, w, lam)]
    iters = 0

    if variant in ("admm", "split_bregman"):
        gram = X.T @ X
        factor = np.linalg.cholesky(gram + rho * np.eye(dim))
        z = w.copy()
        # Scaled dual u (ADMM) / Bregman variable b (split Bregman): on this
        # problem the two iterations coincide, u == b throughout.
        dual = np.zeros(dim)
        for iteration in range(1, max_iter + 1):
            iters = iteration
            rhs = X.T @ y + rho * (z - dual)
            x_var = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
            z_new = soft_threshold(x_var + dual, lam / rho)
            dual = dual + x_var - z_new
            change = float(np.max(np.abs(z_new - z)))
            z = z_new
            history.append(_objective(X, y, z, lam))
            if change <= tol * (1.0 + float(np.max(np.abs(z)))):
                break
        info = {"objective": history[-1], "n_iter": int(iters),
                "objective_history": history}
        return z, info

    if variant == "proximal_newton":
        gram = X.T @ X + 1e-8 * np.eye(dim)
        for iteration in range(1, max_iter + 1):
            iters = iteration
            _, grad_w = _smooth(X, y, w)
            centre = w - np.linalg.solve(gram, grad_w)
            inner = w.copy()
            step_i = 1.0 / float(np.linalg.eigvalsh(gram).max())
            for _ in range(inner_iter):
                inner_grad = gram @ (inner - centre)
                inner = soft_threshold(inner - step_i * inner_grad, lam * step_i)
            change = float(np.max(np.abs(inner - w)))
            w = inner
            history.append(_objective(X, y, w, lam))
            if change <= tol * (1.0 + float(np.max(np.abs(w)))):
                break
        info = {"objective": history[-1], "n_iter": int(iters),
                "objective_history": history}
        return w, info

    step_size = (1.0 / lip) if step is None else step
    if variant == "fista":
        z_var = w.copy()
        t_val = 1.0
    lip_hat = lip if step is None else 1.0 / step
    for iteration in range(1, max_iter + 1):
        iters = iteration
        if variant == "backtracking":
            accepted = False
            for _ in range(80):
                base = w
                f_base, grad_base = _smooth(X, y, base)
                cand = soft_threshold(base - grad_base / lip_hat, lam / lip_hat)
                f_cand, _ = _smooth(X, y, cand)
                diff = cand - base
                quad = 0.5 * lip_hat * float(diff @ diff)
                upper = f_base + float(grad_base @ diff) + quad
                if f_cand <= upper + 1e-12:
                    accepted = True
                    break
                lip_hat *= 2.0
            if not accepted:
                raise RuntimeError("backtracking found no valid Lipschitz estimate")
            w_new = cand
        elif variant == "fista":
            _, grad_z = _smooth(X, y, z_var)
            w_new = soft_threshold(z_var - step_size * grad_z, lam * step_size)
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_val * t_val))
            z_var = w_new + ((t_val - 1.0) / t_new) * (w_new - w)
            t_val = t_new
        else:
            _, grad_w = _smooth(X, y, w)
            w_new = soft_threshold(w - step_size * grad_w, lam * step_size)
        change = float(np.max(np.abs(w_new - w)))
        w = w_new
        history.append(_objective(X, y, w, lam))
        if change <= tol * (1.0 + float(np.max(np.abs(w)))):
            break
    info = {"objective": history[-1], "n_iter": int(iters),
            "objective_history": history}
    if variant == "backtracking":
        info["lipschitz_hat"] = float(lip_hat)
    return w, info


def solve_ball_lsq(
    X,
    y,
    radius: float,
    *,
    variant: str = "projected_gd",
    w0=None,
    max_iter: int = 1000,
    tol: float = 1e-10,
    step: float | None = None,
):
    """Solve min_w 0.5*||Xw - y||^2 subject to ||w||_2 <= radius (projected_gd).

    Parameters
    ----------
    X : (n, d), y : (n,), radius : float > 0 ball radius.
    variant : must be "projected_gd".
    w0 : (d,) start (projected into the ball if needed) or None for zeros.
    max_iter, tol, step: as in solve_lasso; `step` defaults to 1/L.

    Returns (w, info); w has shape (d,) and feasible norm <= radius.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant != "projected_gd":
        raise ValueError("solve_ball_lsq implements variant 'projected_gd' only")
    X, y = _check_matrix(X, y)
    radius = _positive_float(radius, "radius")
    max_iter = _positive_int(max_iter, "max_iter")
    tol = _nonnegative_float(tol, "tol")
    if step is not None:
        step = _positive_float(step, "step")
    dim = X.shape[1]
    if w0 is None:
        w = np.zeros(dim)
    else:
        w = np.asarray(w0, dtype=float)
        if w.shape != (dim,) or not np.all(np.isfinite(w)):
            raise ValueError("w0 must be a finite vector of shape (d,)")
        w = _project_ball(w.copy(), radius)
    lip = _lipschitz(X)
    if lip <= 0.0:
        raise RuntimeError("X^T X is zero; the smooth part has no curvature")
    step_size = (1.0 / lip) if step is None else step
    history = []
    iters = 0
    for iteration in range(1, max_iter + 1):
        iters = iteration
        _, grad_w = _smooth(X, y, w)
        w_new = _project_ball(w - step_size * grad_w, radius)
        change = float(np.max(np.abs(w_new - w)))
        w = w_new
        resid = X @ w - y
        history.append(0.5 * float(resid @ resid))
        if change <= tol * (1.0 + float(np.max(np.abs(w)))):
            break
    info = {"objective": history[-1] if history else _smooth(X, y, w)[0],
            "n_iter": int(iters), "objective_history": history}
    return w, info


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n, dim = 60, 12
    X = rng.normal(size=(n, dim))
    w_true = np.zeros(dim)
    w_true[[1, 4, 9]] = [2.0, -1.5, 1.0]
    y = X @ w_true + rng.normal(0.0, 0.05, size=n)
    lam = 0.5

    # Reference optimum from a long FISTA run.
    w_ref, ref = solve_lasso(X, y, lam, variant="fista", max_iter=5000, tol=0.0)
    opt = ref["objective"]
    print(f"lasso reference objective (long FISTA): {opt:.6f}")
    print(f"reference support: {np.flatnonzero(np.abs(w_ref) > 1e-6).tolist()}")

    # 1. Soft thresholding is exact: above the threshold it shrinks, below it kills.
    assert np.allclose(soft_threshold(np.array([2.0, -0.5, 0.3]), 1.0), [1.0, 0.0, 0.0])
    assert np.allclose(soft_threshold(np.array([0.0, -3.0]), 0.0), [0.0, -3.0])
    print("soft_threshold: [2, -0.5, 0.3] with kappa=1 -> [1, 0, 0]")

    # 2. ISTA, FISTA and proximal GD (with the ISTA step) all reach the optimum;
    #    FISTA is ahead of ISTA at matched iteration counts.
    results = {}
    for variant in ("ista", "fista", "proximal_gd"):
        sol, inf = solve_lasso(X, y, lam, variant=variant, max_iter=30, tol=0.0)
        results[variant] = (sol, inf)
    gap_fista = results["fista"][1]["objective"] - opt
    gap_ista = results["ista"][1]["objective"] - opt
    assert gap_fista < gap_ista, (gap_fista, gap_ista)
    print(f"after 30 iterations: ISTA gap {gap_ista:.3e}, FISTA gap {gap_fista:.3e}")
    lip = _lipschitz(X)
    sol_p, _ = solve_lasso(
        X, y, lam, variant="proximal_gd", max_iter=30, tol=0.0, step=1.0 / lip
    )
    sol_i, _ = solve_lasso(X, y, lam, variant="ista", max_iter=30, tol=0.0)
    assert np.allclose(sol_p, sol_i), np.max(np.abs(sol_p - sol_i))
    print("proximal_gd with step 1/L reproduces ISTA exactly")
    for variant in ("ista", "fista"):
        sol, inf = solve_lasso(X, y, lam, variant=variant, max_iter=3000)
        assert inf["objective"] - opt < 1e-8, (variant, inf["objective"] - opt)
        support = set(np.flatnonzero(np.abs(sol) > 1e-8).tolist())
        assert {1, 4, 9} <= support, (variant, support)
        print(f"{variant}: converged objective gap {inf['objective'] - opt:.2e}")

    # 3. Backtracking finds a Lipschitz estimate at least the true one.
    sol, inf = solve_lasso(X, y, lam, variant="backtracking", max_iter=300, step=1.0)
    assert inf["objective"] - opt < 1e-8, inf["objective"] - opt
    assert 0.0 < inf["lipschitz_hat"] <= 2.0 * lip, (inf["lipschitz_hat"], lip)
    print(f"backtracking: L_hat={inf['lipschitz_hat']:.2f} (global L={lip:.2f}), "
          f"gap {inf['objective'] - opt:.2e}")

    # 4. ADMM and split Bregman converge to the same optimum (they are the
    #    same iteration in different bookkeeping on this problem).
    sols = {}
    for variant in ("admm", "split_bregman"):
        sol, inf = solve_lasso(X, y, lam, variant=variant, max_iter=3000, rho=2.0)
        sols[variant] = sol
        assert inf["objective"] - opt < 1e-6, (variant, inf["objective"] - opt)
        print(f"{variant}: objective gap {inf['objective'] - opt:.2e} "
              f"in {inf['n_iter']} iterations")
    assert np.allclose(sols["admm"], sols["split_bregman"], atol=1e-4)

    # 5. Proximal Newton needs far fewer outer iterations than ISTA steps.
    sol_pn, inf_pn = solve_lasso(
        X, y, lam, variant="proximal_newton", max_iter=100, inner_iter=30
    )
    assert inf_pn["objective"] - opt < 1e-8, inf_pn["objective"] - opt
    print(f"proximal_newton: gap {inf_pn['objective'] - opt:.2e} "
          f"in {inf_pn['n_iter']} outer iterations")
    assert inf_pn["n_iter"] < 20

    # 6. Projected gradient on the ball: feasible, boundary-active, optimal.
    w_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    radius = 0.5 * float(np.linalg.norm(w_ls))
    sol_b, inf_b = solve_ball_lsq(X, y, radius, variant="projected_gd", max_iter=3000)
    assert float(np.linalg.norm(sol_b)) <= radius + 1e-9
    assert abs(float(np.linalg.norm(sol_b)) - radius) < 1e-6
    scaled = w_ls * (radius / float(np.linalg.norm(w_ls)))
    f_sol = 0.5 * float(np.sum((X @ sol_b - y) ** 2))
    f_scaled = 0.5 * float(np.sum((X @ scaled - y) ** 2))
    assert f_sol <= f_scaled + 1e-9, (f_sol, f_scaled)
    print(f"projected_gd: ||w||={np.linalg.norm(sol_b):.4f} (radius {radius:.4f}), "
          f"objective {f_sol:.4f} vs scaled-LS {f_scaled:.4f}")

    # 7. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: solve_lasso(X, y, lam, variant="projected_gd"),
        lambda: solve_lasso(X, y, lam, variant="lasso"),
        lambda: solve_lasso(X, y, -1.0),
        lambda: solve_lasso(X, y, lam, max_iter=0),
        lambda: solve_lasso(X, y, lam, rho=0.0),
        lambda: solve_lasso(X, y, lam, step=0.0),
        lambda: solve_lasso(X[:-1], y, lam),
        lambda: solve_lasso(X, y, lam, w0=np.zeros(3)),
        lambda: solve_ball_lsq(X, y, radius, variant="ista"),
        lambda: solve_ball_lsq(X, y, 0.0),
        lambda: solve_ball_lsq(X, y, radius, step=-1.0),
        lambda: soft_threshold(np.array([1.0]), -1.0),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"validation: {refused} malformed calls refused")
    print("proximal demo passed")


if __name__ == "__main__":
    main()
