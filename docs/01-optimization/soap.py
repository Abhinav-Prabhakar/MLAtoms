"""SOAP — Adam inside the Shampoo preconditioner's eigenbasis.

Chapter:   01-optimization
Companion: soap.md
Tier 3 · 4 variants: soap, shampoo, soap_muon, grafted

Shampoo preconditioners are exponential averages L of GG^T and R of G^TG for
each weight matrix G; the update L^{-1/4} G R^{-1/4} whitens both sides.
SOAP freezes the eigenvectors Q_L, Q_R of L and R for stretches of steps and
runs ordinary Adam on the rotated gradient Q_L^T G Q_R, rotating the update
back afterwards.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("soap", "shampoo", "soap_muon", "grafted")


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


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _betas(value) -> tuple[float, float]:
    vals = tuple(float(b) for b in value)
    if len(vals) != 2 or any(not 0.0 <= b < 1.0 for b in vals):
        raise ValueError("betas must be two values in [0, 1)")
    return vals


def _as_matrix(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Flatten a parameter to (shape[0], -1); 1-D params become columns."""
    if arr.ndim == 0:
        raise ValueError("scalar parameters are not supported")
    if arr.ndim == 1:
        return arr.reshape(-1, 1), arr.shape
    return arr.reshape(arr.shape[0], -1), arr.shape


def _inv_root(matrix: np.ndarray, power: float, eps: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    values = np.maximum(values, 0.0)
    floor = max(eps, 1e-6 * float(values.max())) if values.size else eps
    scaled = np.maximum(values, floor) ** (-power)
    return (vectors * scaled) @ vectors.T


class Soap:
    """SOAP / Shampoo optimiser over a list of parameter arrays.

    params : list of float arrays, modified in place. Tensors with ndim > 2
        are flattened to (shape[0], prod(rest)) matrices; 1-D tensors become
        single columns (where SOAP reduces to Adam).
    variant : `soap` (Adam in the Shampoo eigenbasis), `shampoo` (direct
        L^{-1/4} G R^{-1/4} step), `soap_muon` (polar-orthogonalised update in
        the eigenbasis), `grafted` (Shampoo direction rescaled to the raw
        gradient's norm, the grafting fix from the Shampoo paper).
    lr : float. betas : (b1, b2) for Adam moments / preconditioner EMAs.
    eps : float, eigenvalue damping. preconditioner_frequency : int, steps
        between eigenvector recomputations (stale bases are reused between).
    weight_decay : float, decoupled decay.

    After `step`, `left_preconditioners_` / `right_preconditioners_` hold the
    current L and R matrices (in flattened coordinates), and for the soap
    variants `eigenbases_` holds the (Q_L, Q_R) pairs in use.
    """

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 1e-2,
        variant: str = "soap",
        betas: tuple[float, ...] = (0.9, 0.999),
        eps: float = 1e-8,
        preconditioner_frequency: int = 10,
        weight_decay: float = 0.0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not params:
            raise ValueError("params must be a non-empty sequence")
        self.lr = _positive_float(lr, "lr")
        self.eps = _positive_float(eps, "eps")
        self.weight_decay = _nonnegative_float(weight_decay, "weight_decay")
        self.beta1, self.beta2 = _betas(betas)
        self.frequency = _positive_int(
            preconditioner_frequency, "preconditioner_frequency"
        )
        self.params = params
        self.variant = variant
        self.mats = []
        self.shapes = []
        for param in params:
            mat, shape = _as_matrix(np.asarray(param, dtype=float))
            self.mats.append(mat.shape)
            self.shapes.append(shape)
        self.left = [
            np.zeros((shape[0], shape[0])) for shape in self.mats
        ]
        self.right = [
            np.zeros((shape[1], shape[1])) for shape in self.mats
        ]
        self.eigenbases_: list[tuple[np.ndarray, np.ndarray]] | None = None
        self.inv_left_root_ = None
        self.inv_right_root_ = None
        self.m_rot = [np.zeros(shape) for shape in self.mats]
        self.v_rot = [np.zeros(shape) for shape in self.mats]
        self.t = 0

    def _refresh_bases(self) -> None:
        self.eigenbases_ = []
        self.inv_left_root_ = []
        self.inv_right_root_ = []
        for left_mat, right_mat in zip(self.left, self.right, strict=True):
            _, q_left = np.linalg.eigh(0.5 * (left_mat + left_mat.T))
            _, q_right = np.linalg.eigh(0.5 * (right_mat + right_mat.T))
            self.eigenbases_.append((q_left, q_right))
            self.inv_left_root_.append(_inv_root(left_mat, 0.25, self.eps))
            self.inv_right_root_.append(_inv_root(right_mat, 0.25, self.eps))

    def step(self, grads) -> None:
        """One SOAP/Shampoo step from `grads` (list matching `params`)."""
        self.t += 1
        t = self.t
        converted = [np.asarray(g, dtype=float) for g in grads]
        if len(converted) != len(self.params):
            raise ValueError("grads must match params in length")
        for param, grad in zip(self.params, converted, strict=True):
            if grad.shape != param.shape:
                raise ValueError("gradient shapes must match parameter shapes")
            if not np.all(np.isfinite(grad)):
                raise ValueError("gradients must be finite")
        grad_mats = [_as_matrix(grad)[0] for grad in converted]
        for i, g_mat in enumerate(grad_mats):
            left_mat, right_mat = self.left[i], self.right[i]
            left_mat *= self.beta2
            left_mat += (1.0 - self.beta2) * (g_mat @ g_mat.T)
            right_mat *= self.beta2
            right_mat += (1.0 - self.beta2) * (g_mat.T @ g_mat)
        if (t - 1) % self.frequency == 0:
            self._refresh_bases()
        for i, (param, _grad) in enumerate(
            zip(self.params, converted, strict=True)
        ):
            g_mat = grad_mats[i]
            q_left, q_right = self.eigenbases_[i]
            if self.variant == "soap":
                rotated = q_left.T @ g_mat @ q_right
                m, v = self.m_rot[i], self.v_rot[i]
                m *= self.beta1
                m += (1.0 - self.beta1) * rotated
                v *= self.beta2
                v += (1.0 - self.beta2) * rotated * rotated
                m_hat = m / (1.0 - self.beta1**t)
                v_hat = v / (1.0 - self.beta2**t)
                upd_rot = m_hat / (np.sqrt(v_hat) + self.eps)
                update = q_left @ upd_rot @ q_right.T
            elif self.variant == "soap_muon":
                rotated = q_left.T @ g_mat @ q_right
                u_mat, _, vt_mat = np.linalg.svd(rotated, full_matrices=False)
                upd_rot = u_mat @ vt_mat
                scale = np.sqrt(max(1.0, g_mat.shape[0] / g_mat.shape[1]))
                update = scale * (q_left @ upd_rot @ q_right.T)
            elif self.variant == "shampoo":
                inv_l = self.inv_left_root_[i]
                inv_r = self.inv_right_root_[i]
                update = inv_l @ g_mat @ inv_r
            else:  # grafted
                inv_l = self.inv_left_root_[i]
                inv_r = self.inv_right_root_[i]
                direction = inv_l @ g_mat @ inv_r
                d_norm = float(np.linalg.norm(direction))
                g_norm = float(np.linalg.norm(g_mat))
                update = (
                    direction * (g_norm / d_norm) if d_norm > 0.0 else direction
                )
            param -= self.lr * self.weight_decay * param
            param -= (self.lr * update).reshape(param.shape)

    @property
    def left_preconditioners_(self):
        return self.left

    @property
    def right_preconditioners_(self):
        return self.right


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _run_ill_conditioned(variant: str, steps: int = 600, lr: float = 0.05):
    rng = np.random.default_rng(0)
    W_star = rng.normal(size=(4, 3))
    row_scale = np.diag([1.0, 5.0, 20.0, 60.0])
    col_scale = np.diag([1.0, 4.0, 15.0])
    W = np.zeros((4, 3))
    opt = Soap([W], lr=lr, variant=variant)
    for _ in range(steps):
        grad = row_scale @ (W - W_star) @ col_scale
        opt.step([grad])
    return float(np.linalg.norm(W - W_star)), opt


def main() -> None:
    # 1. Preconditioners stay symmetric and eigenbases orthonormal.
    err, opt = _run_ill_conditioned("soap", steps=50)
    for left_mat in opt.left_preconditioners_:
        assert np.allclose(left_mat, left_mat.T), "L must be symmetric"
        assert np.linalg.eigvalsh(left_mat).min() >= -1e-12
    for q_left, q_right in opt.eigenbases_:
        assert np.allclose(q_left.T @ q_left, np.eye(q_left.shape[1]), atol=1e-10)
        assert np.allclose(q_right.T @ q_right, np.eye(q_right.shape[1]), atol=1e-10)
    print("soap: L/R symmetric PSD, eigenbases orthonormal")

    # 2. Grafting makes the shampoo step exactly lr * ||G||_F long.
    W = np.zeros((3, 2))
    grad = np.array([[1.0, -2.0], [0.5, 0.25], [-1.0, 1.5]])
    opt_g = Soap([W], lr=0.1, variant="grafted")
    opt_g.step([grad])
    step_norm = float(np.linalg.norm(W))
    expected = 0.1 * float(np.linalg.norm(grad))
    assert abs(step_norm - expected) < 1e-9, (step_norm, expected)
    print(f"grafted: step norm {step_norm:.4f} = lr*||G||_F {expected:.4f}")

    # 3. Every variant converges on the ill-conditioned quadratic. The raw
    #    Shampoo and grafted steps are far more lr-sensitive than SOAP's
    #    Adam-normalised one (their step is homogeneous of degree 1/2 resp. 1
    #    in G, not scale-free), so they get smaller learning rates.
    demo_lr = {
        "soap": (0.05, 600),
        "shampoo": (0.01, 600),
        "soap_muon": (0.01, 600),
        "grafted": (0.001, 1500),
    }
    for variant in VARIANTS:
        lr, steps = demo_lr[variant]
        err, _ = _run_ill_conditioned(variant, steps=steps, lr=lr)
        assert err < 0.05, (variant, err)
        print(f"{variant}: ||W - W*||_F = {err:.2e} after {steps} steps")

    # 4. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: Soap([np.zeros((2, 2))], lr=0.0),
        lambda: Soap([np.zeros((2, 2))], variant="adam"),
        lambda: Soap([np.zeros((2, 2))], eps=0.0),
        lambda: Soap([np.zeros((2, 2))], betas=(0.9,)),
        lambda: Soap([np.zeros((2, 2))], betas=(0.9, 1.0)),
        lambda: Soap([np.zeros((2, 2))], preconditioner_frequency=0),
        lambda: Soap([np.zeros((2, 2))], weight_decay=-1.0),
        lambda: Soap([], lr=0.1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    probe = Soap([np.zeros((2, 2))], lr=0.1)
    try:
        probe.step([np.zeros(2)])
    except ValueError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("soap demo passed")


if __name__ == "__main__":
    main()
