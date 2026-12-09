"""NOTEARS — gradient-based DAG learning with a continuous constraint.

Chapter:   21-causality
Companion: notears.md
Tier 3 · 4 variants: notears, notears_linear, notears_mlp, dag_constraint
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("notears", "notears_linear", "notears_mlp", "dag_constraint")


def _check_x(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("x must be a 2-D array (n_samples, n_variables)")
    if arr.shape[0] < 50 or arr.shape[1] < 2 or arr.shape[1] > 10:
        raise ValueError("need n >= 50 and 2 <= d <= 10 variables")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    if np.any(arr.std(axis=0) == 0.0):
        raise ValueError("every column must have positive variance")
    return arr


def _expm(matrix: np.ndarray) -> np.ndarray:
    """Matrix exponential by scaling-and-squaring with a Taylor series."""
    norm = float(np.max(np.sum(np.abs(matrix), axis=1))) if matrix.size else 0.0
    shifts = 0
    if norm > 0.5:
        shifts = int(np.ceil(np.log2(norm / 0.5)))
    scaled = matrix / (2.0**shifts)
    result = np.eye(len(matrix))
    term = np.eye(len(matrix))
    for k in range(1, 60):
        term = term @ scaled / k
        result = result + term
        if float(np.max(np.abs(term))) < 1e-16:
            break
    for _ in range(shifts):
        result = result @ result
    return result


def dag_constraint_value(weights: np.ndarray) -> float:
    """h(W) = tr(exp(W ⊙ W)) - d; zero iff W is acyclic (diag assumed 0)."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("weights must be a square 2-D matrix")
    return float(np.trace(_expm(w * w)) - len(w))


def _dag_gradient(weights: np.ndarray) -> tuple[float, np.ndarray]:
    squared = weights * weights
    exp_mat = _expm(squared)
    value = float(np.trace(exp_mat) - len(weights))
    grad = 2.0 * weights * exp_mat.T
    np.fill_diagonal(grad, 0.0)
    return value, grad


class _Adam:
    """Adam over a dict of parameter arrays, updated in place."""

    def __init__(self, params: dict[str, np.ndarray], lr: float) -> None:
        self.lr = lr
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.t = 0

    def step(self, params, grads) -> None:
        self.t += 1
        for key, value in params.items():
            grad = grads[key]
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad**2
            first = self.m[key] / (1.0 - 0.9**self.t)
            second = self.v[key] / (1.0 - 0.999**self.t)
            value -= self.lr * first / (np.sqrt(second) + 1e-8)


def _soft_threshold(values: np.ndarray, amount: float) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - amount, 0.0)


class NOTEARS:
    """NOTEARS acyclicity-constrained least squares.

    Parameters
    ----------
    variant : one of VARIANTS
        `notears` is the base linear NOTEARS problem. `notears_linear`
        adds a post-threshold least-squares refit on the selected
        support. `notears_mlp` parameterises each node by a one-hidden-
        layer MLP and applies the constraint to first-layer group norms
        (self-inputs masked). `dag_constraint` runs the linear problem
        and reports the constraint trajectory `h_history_`.
    lam : float, default 0.1
        L1 penalty weight.
    threshold : float, default 0.2
        |W| below this is set to zero after optimisation.
    lr : float, default 0.02
        Adam step size.
    inner_steps : int, default 600
        Adam steps per augmented-Lagrangian outer iteration.
    max_outer : int, default 10
        Augmented-Lagrangian outer iterations.
    hidden : int, default 8
        Hidden width for `notears_mlp`.
    seed : int, default 0
        Seed for MLP initialisation.

    Notes
    -----
    `fit(x)` takes (n, d); the linear path centres columns (coefficients
    are in original units) and the MLP path standardises. See the
    equal-variance caveat in the companion before scaling inputs.
    `coef_` is the (d, d) weighted adjacency with coef_[i, j] the weight
    i -> j (for the MLP, first-layer group norms). `adjacency_` thresholds
    it, `h_value_` evaluates the constraint on the thresholded graph, and
    `dag_constraint(W)` returns (h(W), gradient) for any square W.
    Optimisation uses Adam rather than L-BFGS-B and is scoped to small d.
    """

    VARIANTS = VARIANTS

    def __init__(
        self,
        variant: str = "notears_linear",
        *,
        lam: float = 0.1,
        threshold: float = 0.2,
        lr: float = 0.02,
        inner_steps: int = 600,
        max_outer: int = 10,
        hidden: int = 8,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        for name, value in (("lam", lam), ("threshold", threshold), ("lr", lr)):
            if isinstance(value, bool) or not np.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        if float(lr) == 0.0:
            raise ValueError("lr must be positive")
        for name, value in (("inner_steps", inner_steps),
                            ("max_outer", max_outer), ("hidden", hidden)):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.variant = variant
        self.lam = float(lam)
        self.threshold = float(threshold)
        self.lr = float(lr)
        self.inner_steps = int(inner_steps)
        self.max_outer = int(max_outer)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.coef_: np.ndarray | None = None
        self.adjacency_: np.ndarray | None = None
        self.h_value_: float | None = None
        self.h_history_: list[float] = []

    def dag_constraint(self, weights) -> tuple[float, np.ndarray]:
        """(h(W), grad h(W)) for a square weight matrix."""
        w = np.asarray(weights, dtype=float)
        if w.ndim != 2 or w.shape[0] != w.shape[1]:
            raise ValueError("weights must be a square 2-D matrix")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must contain only finite values")
        return _dag_gradient(w)

    # -- linear NOTEARS ---------------------------------------------------- #
    def _fit_linear(self, z: np.ndarray) -> np.ndarray:
        n, d = z.shape
        params = {"W": np.zeros((d, d))}
        opt = _Adam(params, self.lr)
        alpha, rho = 0.0, 1.0
        self.h_history_ = []
        for _outer in range(self.max_outer):
            for _step in range(self.inner_steps):
                w = params["W"]
                resid = z - z @ w
                grad_loss = -(z.T @ resid) / n
                h_val, grad_h = _dag_gradient(w)
                grad = grad_loss + self.lam * np.sign(w)
                grad += (alpha + rho * h_val) * grad_h
                np.fill_diagonal(grad, 0.0)
                opt.step(params, {"W": grad})
                np.fill_diagonal(params["W"], 0.0)
                params["W"][:] = _soft_threshold(params["W"],
                                                 self.lam * self.lr * 0.1)
                np.fill_diagonal(params["W"], 0.0)
            h_val, _grad = _dag_gradient(params["W"])
            self.h_history_.append(float(h_val))
            alpha += rho * h_val
            rho *= 4.0
            if h_val < 1e-10:
                break
        return params["W"]

    def _refit_linear(self, z: np.ndarray, weights: np.ndarray) -> np.ndarray:
        n, d = z.shape
        support = np.abs(weights) >= self.threshold
        np.fill_diagonal(support, False)
        refit = np.zeros_like(weights)
        for j in range(d):
            parents = np.flatnonzero(support[:, j])
            if len(parents) == 0:
                continue
            design = z[:, parents]
            coef, *_ = np.linalg.lstsq(design, z[:, j], rcond=None)
            refit[parents, j] = coef
        return refit

    # -- MLP NOTEARS ------------------------------------------------------- #
    def _mlp_adjacency(self, theta: np.ndarray) -> np.ndarray:
        return np.sqrt(np.sum(theta**2, axis=2))

    def _fit_mlp(self, z: np.ndarray) -> np.ndarray:
        n, d = z.shape
        rng = np.random.default_rng(self.seed)
        h = self.hidden
        params = {
            "theta": rng.normal(scale=0.3, size=(d, d, h)),
            "second": rng.normal(scale=0.5, size=(d, h)),
            "bias": np.zeros(d),
        }
        for j in range(d):
            params["theta"][j, j, :] = 0.0
        alpha, rho = 0.0, 1.0
        self.h_history_ = []
        for outer in range(self.max_outer):
            # Fresh Adam moments with a decaying step per outer round:
            # persistent moments across penalty changes destabilise the MLP.
            opt = _Adam(params, self.lr * (0.6**outer))
            for _step in range(self.inner_steps):
                theta = params["theta"]
                adjacency = self._mlp_adjacency(theta)
                h_val, grad_h_adj = _dag_gradient(adjacency)
                grads = self._mlp_grads(z, params, adjacency,
                                        grad_h_adj, alpha, rho, h_val)
                opt.step(params, grads)
                for j in range(d):
                    params["theta"][j, j, :] = 0.0
            h_val, _ = _dag_gradient(self._mlp_adjacency(params["theta"]))
            self.h_history_.append(float(h_val))
            alpha += rho * h_val
            rho *= 4.0
            if h_val < 1e-8:
                break
        return self._mlp_adjacency(params["theta"])

    def _mlp_grads(self, z, params, adjacency, grad_h_adj, alpha, rho, h_val):
        theta, second, bias = params["theta"], params["second"], params["bias"]
        n, d = z.shape
        grad_theta = np.zeros_like(theta)
        grad_second = np.zeros_like(second)
        grad_bias = np.zeros_like(bias)
        for j in range(d):
            # theta is (input i, node j, hidden k): slice (i, k).
            hidden_pre = z @ theta[:, j, :]
            hidden = 1.0 / (1.0 + np.exp(-hidden_pre))
            pred = hidden @ second[j] + bias[j]
            dout = (pred - z[:, j]) / (n * d)
            grad_second[j] = hidden.T @ dout
            grad_bias[j] = float(dout.sum())
            dhidden = np.outer(dout, second[j]) * hidden * (1.0 - hidden)
            grad_theta[:, j, :] = z.T @ dhidden
        # Small weight decay on both layers: without it the optimiser
        # shrinks first-layer group norms toward zero and compensates in
        # the second layer, which makes the adjacency unthresholdable.
        grad_theta += 0.005 * theta
        grad_second += 0.05 * second
        # L1 on group norms and the augmented-Lagrangian terms via A.
        scale = np.maximum(adjacency, 1e-12)
        group_grad = theta / scale[:, :, None]
        grad_theta += self.lam * group_grad
        coeff = (alpha + rho * h_val) * grad_h_adj
        grad_theta += coeff[:, :, None] * group_grad
        for j in range(d):
            grad_theta[j, j, :] = 0.0
        return {"theta": grad_theta, "second": grad_second, "bias": grad_bias}

    @staticmethod
    def _make_acyclic(weights: np.ndarray) -> np.ndarray:
        """Drop the weakest edge on a cycle until the graph is a DAG.

        Polish step after thresholding: the augmented Lagrangian drives
        h(W) toward zero but Adam stops at a small positive value, so
        any residual cycle is broken at its weakest edge.
        """
        result = weights.copy()
        d = len(result)
        for _ in range(d * d):
            adjacency = (np.abs(result) > 0).astype(float)
            reach = adjacency.copy()
            power = adjacency.copy()
            for _step in range(d):
                power = power @ adjacency
                reach = reach + power
            cyclic = []
            for i in range(d):
                for j in range(d):
                    if adjacency[i, j] and reach[j, i] > 0:
                        cyclic.append((abs(result[i, j]), i, j))
            if not cyclic:
                break
            cyclic.sort()
            _value, i, j = cyclic[0]
            result[i, j] = 0.0
        return result

    # -- fit --------------------------------------------------------------- #
    def fit(self, x) -> NOTEARS:
        """Learn a weighted DAG. x: (n, d) -> self."""
        arr = _check_x(x)
        centre = arr.mean(axis=0)
        # The linear path centres only: NOTEARS orientation leans on
        # roughly equal error variances in the fitted scale, which
        # column standardisation would destroy. The MLP path
        # standardises for conditioning (nonlinearity orients it instead).
        if self.variant == "notears_mlp":
            scale = np.where(arr.std(axis=0) > 0, arr.std(axis=0), 1.0)
            z = (arr - centre) / scale
        else:
            z = arr - centre
        if self.variant == "notears_mlp":
            weights = self._fit_mlp(z)
        else:
            weights = self._fit_linear(z)
            if self.variant == "notears_linear":
                weights = self._refit_linear(z, weights)
        np.fill_diagonal(weights, 0.0)
        thresholded = np.where(np.abs(weights) >= self.threshold, weights, 0.0)
        np.fill_diagonal(thresholded, 0.0)
        thresholded = self._make_acyclic(thresholded)
        self.coef_ = thresholded
        self.adjacency_ = (np.abs(thresholded) > 0).astype(int)
        self.h_value_ = dag_constraint_value(thresholded)
        if self.variant == "dag_constraint" and not self.h_history_:
            self.h_history_ = [self.h_value_]
        return self

    def skeleton_edges(self) -> set[tuple[int, int]]:
        """Undirected edges (i, j), i < j, with a nonzero weight either way."""
        if self.adjacency_ is None:
            raise RuntimeError("call fit before skeleton_edges")
        d = len(self.adjacency_)
        return {(i, j) for i in range(d) for j in range(i + 1, d)
                if self.adjacency_[i, j] or self.adjacency_[j, i]}


def main() -> None:
    rng = np.random.default_rng(53)
    n = 1500
    # Equal error variances (0.36): the NOTEARS identifiability regime.
    noise = rng.normal(scale=0.6, size=(n, 5))
    x = np.empty((n, 5))
    x[:, 0] = noise[:, 0]
    x[:, 1] = 1.2 * x[:, 0] + noise[:, 1]
    x[:, 2] = 1.2 * x[:, 0] + noise[:, 2]
    x[:, 3] = 1.1 * x[:, 1] + 1.1 * x[:, 2] + noise[:, 3]
    x[:, 4] = 1.2 * x[:, 3] + noise[:, 4]
    true_edges = {(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)}
    print("== NOTEARS linear: true edges 0->1, 0->2, 1->3, 2->3, 3->4 ==")
    print(f"  h(empty) = {dag_constraint_value(np.zeros((5, 5))):.2e}, "
          f"h(2-cycle) = "
          f"{dag_constraint_value(np.array([[0., 1.], [1., 0.]])):.3f}")

    results = {}
    for variant in ("notears", "notears_linear", "dag_constraint"):
        model = NOTEARS(variant=variant).fit(x)
        est = model.skeleton_edges()
        tp = len(est & true_edges)
        results[variant] = model
        print(f"  {variant:16s} edges {sorted(est)} h {model.h_value_:.2e} "
              f"recall {tp}/{len(true_edges)} outer h "
              f"{[round(v, 6) for v in model.h_history_]}")
        assert tp >= 4, variant
        assert model.h_value_ < 1e-6, (variant, model.h_value_)
    assert results["notears_linear"].coef_[0, 1] != 0.0

    print("== NOTEARS MLP: 0->1 (sin), 0->2, 1->2, 2->3 ==")
    rng2 = np.random.default_rng(59)
    m = 1500
    e = rng2.normal(scale=0.3, size=(m, 4))
    xm = np.empty((m, 4))
    xm[:, 0] = rng2.normal(size=m)
    xm[:, 1] = 1.5 * np.sin(xm[:, 0]) + e[:, 1]
    xm[:, 2] = 0.9 * xm[:, 1] + 0.4 * (xm[:, 0] ** 2 - 1.0) + e[:, 2]
    xm[:, 3] = 1.1 * xm[:, 2] + e[:, 3]
    mlp_true = {(0, 1), (0, 2), (1, 2), (2, 3)}
    mlp = NOTEARS(variant="notears_mlp", lr=0.05, inner_steps=600,
                  max_outer=8, lam=0.02, threshold=0.35).fit(xm)
    est_m = mlp.skeleton_edges()
    tp_m = len(est_m & mlp_true)
    print(f"  notears_mlp edges {sorted(est_m)} recall {tp_m}/4 "
          f"h {mlp.h_value_:.2e}")
    assert tp_m >= 3
    assert mlp.h_value_ < 1e-4

    refused = 0
    bad_calls = [
        lambda: NOTEARS(variant="notears_1sgd"),
        lambda: NOTEARS(lam=-1.0),
        lambda: NOTEARS(threshold=-1.0),
        lambda: NOTEARS(lr=0.0),
        lambda: NOTEARS(inner_steps=0),
        lambda: NOTEARS(max_outer=0),
        lambda: NOTEARS(hidden=0),
        lambda: NOTEARS(seed=-1),
        lambda: NOTEARS().fit(x[:10]),
        lambda: NOTEARS().fit(x[:, :1]),
        lambda: NOTEARS().dag_constraint(np.ones((2, 3))),
        lambda: NOTEARS().skeleton_edges(),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("notears demo passed")


if __name__ == "__main__":
    main()
