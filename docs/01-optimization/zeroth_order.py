"""Zeroth-order optimisation — gradients from function values alone.

Chapter:   01-optimization
Companion: zeroth_order.md
Tier 3 · 4 variants: spsa, finite_differences, evolution_strategies, ars

All variants share `minimise(f, x0, variant=...)`. Finite differences spends
2d evaluations per gradient; SPSA spends 2 per step and pays in variance;
evolution strategies and ARS spend a population per step and buy robustness
to noise and rank-deficient curvature.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("spsa", "finite_differences", "evolution_strategies", "ars")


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


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _check_point(x0) -> np.ndarray:
    arr = np.asarray(x0, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("x0 must be a non-empty 1-D vector")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x0 must be finite")
    return arr.copy()


def finite_difference_gradient(f, x, h: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of `f` at `x` (exact on quadratics).

    Parameters
    ----------
    f : callable (d,) -> float. x : (d,). h : float, coordinate step.

    Returns the (d,) vector with entries
    (f(x + h e_i) - f(x - h e_i)) / (2h).
    """
    h = _positive_float(h, "h")
    point = _check_point(x)
    grad = np.empty_like(point)
    for i in range(point.size):
        plus = point.copy()
        minus = point.copy()
        plus[i] += h
        minus[i] -= h
        grad[i] = (float(f(plus)) - float(f(minus))) / (2.0 * h)
    return grad


def spsa_gradient(f, x, c: float, rng: np.random.Generator) -> np.ndarray:
    """One SPSA gradient estimate from 2 evaluations.

    Draws a Rademacher vector Delta (entries +-1) and returns
    ((f(x + c Delta) - f(x - c Delta)) / (2c)) * Delta, using Delta^{-1} =
    Delta elementwise. The estimate is unbiased for the smoothed gradient as
    c -> 0.
    """
    c = _positive_float(c, "c")
    point = _check_point(x)
    delta = rng.choice(np.array([-1.0, 1.0]), size=point.size)
    slope = (float(f(point + c * delta)) - float(f(point - c * delta))) / (2.0 * c)
    return slope * delta


def minimise(
    f,
    x0,
    *,
    variant: str = "finite_differences",
    max_iter: int = 200,
    lr: float = 0.1,
    sigma: float = 0.05,
    h: float = 1e-5,
    c: float = 1e-3,
    population: int = 20,
    top_k: int | None = None,
    seed: int = 0,
    tol: float = 1e-10,
):
    """Minimise `f` from `x0` using function values only.

    Parameters
    ----------
    f : callable (d,) -> float.
    x0 : (d,) starting point.
    variant : one of VARIANTS.
    max_iter : int, outer iterations (gradient steps / generations).
    lr : float, step size (finite_differences also backtracks from it).
    sigma : float, perturbation scale for ES and ARS.
    h : float, finite-difference coordinate step.
    c : float, SPSA perturbation size.
    population : int, ES/ARS directions per generation (antithetic pairs are
        drawn, so `population` counts perturbations, 2*population evals).
    top_k : int or None; ARS keeps this many best directions (default
        population // 4).
    seed : int, RNG seed (deterministic given the seed).
    tol : float, stop when successive iterates move by <= tol.

    Returns (x, info): x of shape (d,); info holds `f_history` (best-so-far
    not tracked — the value at each iterate), `n_iter`, `n_evals`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if not callable(f):
        raise ValueError("f must be callable")
    x = _check_point(x0)
    max_iter = _positive_int(max_iter, "max_iter")
    lr = _positive_float(lr, "lr")
    sigma = _positive_float(sigma, "sigma")
    h = _positive_float(h, "h")
    c = _positive_float(c, "c")
    population = _positive_int(population, "population")
    seed = _seed(seed)
    if isinstance(tol, bool):
        raise ValueError("tol must be a number")
    tol = float(tol)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tol must be non-negative")
    if top_k is None:
        top_k = max(1, population // 4)
    top_k = _positive_int(top_k, "top_k")
    if top_k > population:
        raise ValueError("top_k must not exceed population")

    rng = np.random.default_rng(seed)
    evals = [0]

    def value(point):
        evals[0] += 1
        out = float(f(point))
        if not np.isfinite(out):
            raise RuntimeError("objective returned a non-finite value")
        return out

    fx = value(x)
    history = [fx]
    iterations = 0
    for iteration in range(1, max_iter + 1):
        iterations = iteration
        if variant == "finite_differences":
            grad = finite_difference_gradient(value, x, h=h)
            # Backtracking from lr (the counted wrapper adds 2d evals/grad).
            step = lr
            accepted = False
            for _ in range(60):
                candidate = x - step * grad
                cand_f = value(candidate)
                if cand_f <= fx - 1e-4 * step * float(grad @ grad):
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            move = float(np.linalg.norm(candidate - x))
            x, fx = candidate, cand_f
        elif variant == "spsa":
            gain = lr / (1.0 + 0.05 * (iteration - 1))
            grad = spsa_gradient(value, x, c, rng)
            candidate = x - gain * grad
            move = float(np.linalg.norm(candidate - x))
            x = candidate
            fx = value(x)
        elif variant == "evolution_strategies":
            directions = rng.normal(size=(population, x.size))
            rewards = np.empty(2 * population)
            for j, direction in enumerate(directions):
                rewards[2 * j] = value(x + sigma * direction)
                rewards[2 * j + 1] = value(x - sigma * direction)
            order = np.argsort(np.argsort(rewards))
            utilities = order / (2 * population - 1) - 0.5
            grad_est = np.zeros_like(x)
            for j, direction in enumerate(directions):
                grad_est += utilities[2 * j] * direction
                grad_est -= utilities[2 * j + 1] * direction
            grad_est /= 2 * population * sigma
            candidate = x - lr * grad_est
            move = float(np.linalg.norm(candidate - x))
            x = candidate
            fx = value(x)
        else:  # ars (v1: directions normalised by the reward standard deviation)
            directions = rng.normal(size=(population, x.size))
            pairs = np.empty((population, 2))
            for j, direction in enumerate(directions):
                pairs[j, 0] = value(x + sigma * direction)
                pairs[j, 1] = value(x - sigma * direction)
            spread = float(np.std(pairs))
            if spread <= 0.0:
                break
            diffs = (pairs[:, 0] - pairs[:, 1]) / spread
            best = np.argsort(-np.abs(diffs))[:top_k]
            step_vec = np.mean(
                [diffs[j] * directions[j] for j in best], axis=0
            ) / sigma
            candidate = x - lr * step_vec
            move = float(np.linalg.norm(candidate - x))
            x = candidate
            fx = value(x)
        history.append(fx)
        if move <= tol:
            break
    info = {
        "f_history": history,
        "n_iter": int(iterations),
        "n_evals": int(evals[0]),
        "f": float(fx),
    }
    return x, info


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    A = np.diag([1.0, 10.0, 50.0])
    b = np.array([1.0, -2.0, 3.0])
    x_star = np.linalg.solve(A, b)
    f_quad = lambda p: 0.5 * float(p @ A @ p) - float(b @ p)  # noqa: E731
    g_quad = lambda p: A @ p - b  # noqa: E731
    x0 = np.array([3.0, 3.0, 3.0])
    f0 = f_quad(x0)

    # 1. Central differences are exact on a quadratic.
    fd_grad = finite_difference_gradient(f_quad, x0, h=1e-4)
    assert np.allclose(fd_grad, g_quad(x0), atol=1e-8), fd_grad
    print(f"finite differences: max error {np.max(np.abs(fd_grad - g_quad(x0))):.2e}")

    # 2. SPSA estimates average to the true gradient (unbiasedness).
    rng = np.random.default_rng(7)
    estimates = np.array(
        [spsa_gradient(f_quad, x0, c=0.01, rng=rng) for _ in range(8000)]
    )
    mean_est = estimates.mean(axis=0)
    assert np.allclose(mean_est, g_quad(x0), atol=2.0), (mean_est, g_quad(x0))
    print(f"spsa: mean of 8000 estimates {np.round(mean_est, 2)} "
          f"vs true {g_quad(x0)}")

    # 3. All variants minimise the quadratic.
    settings = {
        "finite_differences": {"lr": 0.02, "max_iter": 300},
        "spsa": {"lr": 0.01, "max_iter": 800, "c": 0.01},
        "evolution_strategies": {"lr": 1.0, "sigma": 0.5, "max_iter": 500,
                                 "population": 20},
        "ars": {"lr": 0.002, "sigma": 0.02, "max_iter": 1200, "population": 20},
    }
    err_tol = {
        "finite_differences": 0.5,
        "spsa": 0.5,
        "evolution_strategies": 0.5,
        "ars": 1.0,
    }
    for variant in VARIANTS:
        sol, inf = minimise(f_quad, x0, variant=variant, **settings[variant])
        err = float(np.linalg.norm(sol - x_star))
        assert inf["f"] < f0 - 100.0, (variant, inf["f"], f0)
        assert err < err_tol[variant], (variant, err)
        print(f"{variant}: f {f0:.1f} -> {inf['f']:.3f}, ||x-x*|| {err:.3f}, "
              f"{inf['n_evals']} evals")

    # 4. Determinism: same seed, same trajectory.
    kw = {"variant": "spsa", "lr": 0.01, "max_iter": 50, "c": 0.01, "seed": 3}
    first, _ = minimise(f_quad, x0, **kw)
    again, _ = minimise(f_quad, x0, **kw)
    assert np.array_equal(first, again)
    print("spsa: identical runs under one seed")

    # 5. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: minimise(f_quad, x0, variant="sgd"),
        lambda: minimise(f_quad, x0, max_iter=0),
        lambda: minimise(f_quad, x0, lr=0.0),
        lambda: minimise(f_quad, x0, sigma=0.0),
        lambda: minimise(f_quad, x0, h=0.0),
        lambda: minimise(f_quad, x0, c=-1.0),
        lambda: minimise(f_quad, x0, population=0),
        lambda: minimise(f_quad, x0, variant="ars", population=4, top_k=5),
        lambda: minimise(f_quad, x0, seed=-1),
        lambda: minimise(None, x0),
        lambda: minimise(f_quad, np.array([])),
        lambda: finite_difference_gradient(f_quad, x0, h=0.0),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"validation: {refused} malformed calls refused")
    print("zeroth_order demo passed")


if __name__ == "__main__":
    main()
