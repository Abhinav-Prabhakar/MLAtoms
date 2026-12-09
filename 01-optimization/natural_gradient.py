"""Natural gradient — preconditioning by the Fisher information metric.

Chapter:   01-optimization
Companion: natural_gradient.md
Tier 3 · 5 variants: ngd, fisher_diag, kfac, ekfac, tnt

The demo problem is binary logistic regression, where the Fisher matrix has
the closed form F = X^T diag(p(1-p)) X / n. `ngd` solves with F exactly;
`fisher_diag` keeps only its diagonal; `kfac` replaces F by the Kronecker
product E[xx^T] (x) E[p(1-p)]; `ekfac` re-estimates the diagonal of that
product in its eigenbasis; `tnt` takes the exact natural step but rescales it
to a trust region measured in KL divergence.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("ngd", "fisher_diag", "kfac", "ekfac", "tnt")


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


def _check_data(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError("X must be a non-empty 2-D array of shape (n, d)")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be 1-D with len(y) == n")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y must contain only 0 and 1")
    return X, y


def _sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def _logloss(X, y, w) -> float:
    z = X @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_logistic(
    X,
    y,
    *,
    variant: str = "ngd",
    w0=None,
    lr: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-10,
    damping: float = 1e-3,
    trust_radius: float = 1.0,
):
    """Fit binary logistic regression with a natural-gradient `variant`.

    Parameters
    ----------
    X : (n, d) design matrix. y : (n,) labels in {0, 1}.
    variant : one of VARIANTS.
    w0 : (d,) start or None for zeros.
    lr : float, step scale on the preconditioned direction (ngd/kfac/ekfac/
        tnt default 1.0; fisher_diag typically needs a smaller value).
    max_iter : int. tol : float, stop when ||grad||_inf <= tol*(1+||grad0||).
    damping : float, added to Fisher eigenvalues/diagonal (>= 0).
    trust_radius : float, KL trust radius for `tnt`: the step is rescaled so
        0.5 * step^T F step <= trust_radius^2 whenever it would exceed it.

    Returns (w, info): w of shape (d,); info has `loss_history` (starting at
    the initial loss), `n_iter`, `loss`, and `first_step` — the first update
    actually taken, so callers can verify F * step = -grad for `ngd`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    X, y = _check_data(X, y)
    lr = _positive_float(lr, "lr")
    max_iter = _positive_int(max_iter, "max_iter")
    tol = _nonnegative_float(tol, "tol")
    damping = _nonnegative_float(damping, "damping")
    trust_radius = _positive_float(trust_radius, "trust_radius")
    n, dim = X.shape
    if w0 is None:
        w = np.zeros(dim)
    else:
        w = np.asarray(w0, dtype=float)
        if w.shape != (dim,) or not np.all(np.isfinite(w)):
            raise ValueError("w0 must be a finite vector of shape (d,)")
        w = w.copy()
    history = [_logloss(X, y, w)]
    grad0_norm = None
    first_step = None
    iters = 0
    for iteration in range(1, max_iter + 1):
        iters = iteration
        probs = _sigmoid(X @ w)
        grad = X.T @ (probs - y) / n
        grad_norm = float(np.max(np.abs(grad)))
        if grad0_norm is None:
            grad0_norm = grad_norm
        if grad_norm <= tol * (1.0 + grad0_norm):
            break
        weights = probs * (1.0 - probs)
        fisher = (X.T * weights) @ X / n
        if variant == "ngd":
            step = np.linalg.solve(fisher + damping * np.eye(dim), grad)
            update = -lr * step
        elif variant == "fisher_diag":
            diag = np.diag(fisher).copy()
            update = -lr * grad / (diag + damping)
        elif variant == "kfac":
            gram = X.T @ X / n
            g_bar = float(np.mean(weights))
            values, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
            rotated = vectors.T @ grad
            update = -lr * (vectors @ (rotated / (g_bar * values + damping)))
        elif variant == "ekfac":
            gram = X.T @ X / n
            values, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
            projected = X @ vectors
            fisher_diag_eig = (
                np.mean(weights[:, None] * projected * projected, axis=0)
            )
            rotated = vectors.T @ grad
            denom = fisher_diag_eig + damping
            update = -lr * (vectors @ (rotated / denom))
        else:  # tnt
            step = np.linalg.solve(fisher + damping * np.eye(dim), grad)
            update = -lr * step
            kl_half = 0.5 * float(update @ fisher @ update)
            limit = trust_radius * trust_radius
            if kl_half > limit:
                update = update * np.sqrt(limit / kl_half)
        if first_step is None:
            first_step = update.copy()
        w = w + update
        history.append(_logloss(X, y, w))
    info = {
        "loss_history": history,
        "n_iter": int(iters),
        "loss": history[-1],
        "first_step": first_step,
    }
    return w, info


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n, dim = 200, 8
    X = rng.normal(size=(n, dim))
    w_true = np.array([1.5, -1.0, 0.5, 0.0, 2.0, -0.5, 0.0, 1.0])
    probs_true = 1.0 / (1.0 + np.exp(-(X @ w_true)))
    y = (rng.random(n) < probs_true).astype(float)

    # Reference optimum from a long exact-natural-gradient run.
    w_ref, ref = fit_logistic(X, y, variant="ngd", max_iter=200, tol=0.0)
    opt_loss = ref["loss"]
    print(f"logistic reference loss (200 NGD steps): {opt_loss:.6f}")

    # 1. The exact NGD step solves F * step = -grad (up to damping).
    _, inf1 = fit_logistic(X, y, variant="ngd", max_iter=1, damping=0.0)
    probs0 = np.full(n, 0.5)
    grad0 = X.T @ (probs0 - y) / n
    fisher0 = (X.T * 0.25) @ X / n
    residual = fisher0 @ inf1["first_step"] + grad0
    assert float(np.max(np.abs(residual))) < 1e-9, residual
    print(f"ngd first step: ||F step + grad||_inf = "
          f"{float(np.max(np.abs(residual))):.2e}")

    # 2. Every variant converges near the optimum; NGD is fastest.
    finals = {}
    for variant in VARIANTS:
        lr = 0.5 if variant == "fisher_diag" else 1.0
        sol, inf = fit_logistic(X, y, variant=variant, lr=lr, max_iter=60)
        finals[variant] = inf["loss"]
        assert inf["loss"] - opt_loss < 5e-4, (variant, inf["loss"] - opt_loss)
        print(f"{variant}: loss {inf['loss']:.6f} "
              f"(gap {inf['loss'] - opt_loss:.2e}) in {inf['n_iter']} iterations")
    assert finals["ngd"] <= finals["fisher_diag"] + 1e-12

    # 3. At matched early iteration counts NGD is ahead of the diagonal method.
    _, inf_ngd5 = fit_logistic(X, y, variant="ngd", max_iter=5, tol=0.0)
    _, inf_diag5 = fit_logistic(
        X, y, variant="fisher_diag", lr=0.5, max_iter=5, tol=0.0
    )
    assert inf_ngd5["loss"] < inf_diag5["loss"], (
        inf_ngd5["loss"], inf_diag5["loss"])
    print(f"5 iterations: ngd loss {inf_ngd5['loss']:.4f} vs "
          f"fisher_diag {inf_diag5['loss']:.4f}")

    # 4. KFAC's Kronecker factors are symmetric PSD.
    gram = X.T @ X / n
    assert np.allclose(gram, gram.T)
    assert np.linalg.eigvalsh(gram).min() >= -1e-12
    print("kfac factors: input covariance symmetric PSD")

    # 5. TNT respects its KL trust radius on the first step.
    radius = 0.3
    _, inf_tnt = fit_logistic(
        X, y, variant="tnt", max_iter=1, tol=0.0, damping=0.0,
        trust_radius=radius,
    )
    step = inf_tnt["first_step"]
    kl_half = 0.5 * float(step @ fisher0 @ step)
    ngd_kl = 0.5 * float(inf1["first_step"] @ fisher0 @ inf1["first_step"])
    assert kl_half <= radius * radius + 1e-12, kl_half
    assert ngd_kl > radius * radius, ngd_kl
    print(f"tnt: 0.5 step^T F step = {kl_half:.4f} <= {radius ** 2:.4f} "
          f"(unconstrained NGD: {ngd_kl:.4f})")

    # 6. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: fit_logistic(X, y, variant="adam"),
        lambda: fit_logistic(X, y, lr=0.0),
        lambda: fit_logistic(X, y, max_iter=0),
        lambda: fit_logistic(X, y, damping=-1.0),
        lambda: fit_logistic(X, y, trust_radius=0.0),
        lambda: fit_logistic(X, y, w0=np.zeros(3)),
        lambda: fit_logistic(X, y[:-1]),
        lambda: fit_logistic(X, y * 2),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"validation: {refused} malformed calls refused")
    print("natural_gradient demo passed")


if __name__ == "__main__":
    main()
