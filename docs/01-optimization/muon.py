"""Muon — momentum orthogonalised to the nearest semi-orthogonal matrix.

Chapter:   01-optimization
Companion: muon.md
Tier 3 · 4 variants: muon, nesterov_muon, newton_schulz, muon_hybrid

Muon keeps a momentum buffer per weight matrix, maps it to the closest matrix
with all singular values equal to one (its polar factor), and steps along
that. The mapping is done with a short Newton-Schulz iteration instead of an
SVD — five quintic steps are enough in practice.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("muon", "nesterov_muon", "newton_schulz", "muon_hybrid")

# Quintic Newton-Schulz coefficients (Jordan et al.): X <- aX + bX(X^TX) +
# cX(X^TX)^2 converges to the polar factor for matrices scaled to unit
# Frobenius norm, much faster than the classic cubic iteration.
_QUINTIC = (3.4445, -4.7750, 2.0315)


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


def _check_matrix(G, name: str = "G") -> np.ndarray:
    arr = np.asarray(G, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D matrix")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def newton_schulz(G, steps: int = 5) -> np.ndarray:
    """Quintic Newton-Schulz orthogonalisation of a 2-D matrix.

    Parameters
    ----------
    G : array-like (m, n), finite. steps : int, quintic iterations (5 by
        default, as in the Muon reference implementation).

    Returns an (m, n) matrix close to the polar factor of G: its singular
    values are all near 1 (exactly `min(m, n)` of them near 1, the rest 0
    when m != n). The zero matrix maps to itself.
    """
    steps = _positive_int(steps, "steps")
    mat = _check_matrix(G).copy()
    norm = float(np.linalg.norm(mat))
    if norm == 0.0:
        return mat
    mat /= norm + 1e-7
    a, b, c = _QUINTIC
    transposed = mat.shape[0] > mat.shape[1]
    if transposed:
        mat = mat.T
    for _ in range(steps):
        gram = mat @ mat.T
        poly = b * gram + c * (gram @ gram)
        mat = a * mat + poly @ mat
    if transposed:
        mat = mat.T
    return mat


def _cubic_newton_schulz(G, steps: int = 20) -> np.ndarray:
    """Classic cubic iteration X <- 0.5 * X (3I - X^T X) towards the polar factor."""
    mat = _check_matrix(G).copy()
    norm = float(np.linalg.norm(mat))
    if norm == 0.0:
        return mat
    mat /= norm
    transposed = mat.shape[0] > mat.shape[1]
    if transposed:
        mat = mat.T
    for _ in range(steps):
        gram = mat @ mat.T
        mat = 0.5 * (3.0 * np.eye(mat.shape[0]) - gram) @ mat
    if transposed:
        mat = mat.T
    return mat


class Muon:
    """Muon optimiser over a list of parameter arrays.

    params : list of float arrays, modified in place. Matrices (ndim == 2)
        are orthogonalised; other tensors take the variant's fallback.
    variant : `muon` (quintic orthogonalisation, momentum-SGD fallback for
        non-matrices), `nesterov_muon` (lookahead momentum), `newton_schulz`
        (classic cubic orthogonalisation), `muon_hybrid` (quintic Muon for
        matrices, AdamW for everything else).
    lr : float, step scale; matrix steps are additionally scaled by
        sqrt(max(1, rows/cols)).
    momentum : float in [0, 1). nesterov : bool, lookahead combination.
    weight_decay : float, decoupled decay on matrices.
    ns_steps : int, quintic iterations for the newton_schulz *function*;
        the `newton_schulz` variant uses the cubic iteration instead.
    betas, eps : AdamW fallback settings (muon_hybrid only).
    """

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 0.02,
        variant: str = "muon",
        momentum: float = 0.95,
        nesterov: bool = False,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        betas: tuple[float, ...] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not params:
            raise ValueError("params must be a non-empty sequence")
        self.lr = _positive_float(lr, "lr")
        self.weight_decay = _nonnegative_float(weight_decay, "weight_decay")
        self.eps = _positive_float(eps, "eps")
        self.ns_steps = _positive_int(ns_steps, "ns_steps")
        self.beta1, self.beta2 = _betas(betas)
        if isinstance(momentum, bool):
            raise ValueError("momentum must be a number")
        momentum = float(momentum)
        if not np.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        self.params = params
        self.variant = variant
        self.momentum = momentum
        self.nesterov = bool(nesterov) or variant == "nesterov_muon"
        self.buf = [np.zeros_like(p) for p in params]
        self.adam_m = [np.zeros_like(p) for p in params]
        self.adam_v = [np.zeros_like(p) for p in params]
        self.t = 0

    def _adamw_step(self, i, param, grad) -> None:
        t = self.t
        m, v = self.adam_m[i], self.adam_v[i]
        m *= self.beta1
        m += (1.0 - self.beta1) * grad
        v *= self.beta2
        v += (1.0 - self.beta2) * grad * grad
        m_hat = m / (1.0 - self.beta1**t)
        v_hat = v / (1.0 - self.beta2**t)
        param -= self.lr * self.weight_decay * param
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def step(self, grads) -> None:
        """One Muon step from `grads` (list matching `params` shapes)."""
        self.t += 1
        converted = [np.asarray(g, dtype=float) for g in grads]
        if len(converted) != len(self.params):
            raise ValueError("grads must match params in length")
        for param, grad in zip(self.params, converted, strict=True):
            if grad.shape != param.shape:
                raise ValueError("gradient shapes must match parameter shapes")
            if not np.all(np.isfinite(grad)):
                raise ValueError("gradients must be finite")
        for i, (param, grad) in enumerate(zip(self.params, converted, strict=True)):
            if param.ndim != 2:
                if self.variant == "muon_hybrid":
                    self._adamw_step(i, param, grad)
                else:
                    buf = self.buf[i]
                    buf *= self.momentum
                    buf += grad
                    param -= self.lr * buf
                continue
            buf = self.buf[i]
            buf *= self.momentum
            buf += grad
            combined = grad + self.momentum * buf if self.nesterov else buf
            if self.variant == "newton_schulz":
                update = _cubic_newton_schulz(combined, steps=20)
            else:
                update = newton_schulz(combined, steps=self.ns_steps)
            scale = np.sqrt(max(1.0, param.shape[0] / param.shape[1]))
            param -= self.lr * self.weight_decay * param
            param -= self.lr * scale * update


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _logistic_run(variant: str, steps: int = 300, lr: float = 0.05):
    rng = np.random.default_rng(0)
    n, dim, classes = 200, 6, 3
    X = rng.normal(size=(n, dim))
    W_true = rng.normal(size=(dim, classes))
    logits = X @ W_true
    y = np.argmax(logits + rng.normal(0.0, 0.5, size=logits.shape), axis=1)
    Y = np.eye(classes)[y]
    W = np.zeros((dim, classes))
    b = np.zeros(classes)
    opt = Muon([W, b], lr=lr, variant=variant)
    for _ in range(steps):
        scores = X @ W + b
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        err = (probs - Y) / n
        opt.step([X.T @ err, err.sum(axis=0)])
    scores = X @ W + b
    acc = float(np.mean(np.argmax(scores, axis=1) == y))
    return acc, W, b


def main() -> None:
    rng = np.random.default_rng(0)

    # 1. Quintic Newton-Schulz puts every singular value near 1, though five
    #    steps only get the smallest one part-way (0.68 here) — Muon accepts
    #    the approximation.
    G = rng.normal(size=(6, 4))
    ortho = newton_schulz(G, steps=5)
    svals = np.linalg.svd(ortho, compute_uv=False)
    assert np.all(svals > 0.5) and np.all(svals < 1.25), svals
    gram = ortho.T @ ortho
    assert np.allclose(gram, np.eye(4), atol=0.75), gram
    print(f"newton_schulz (5 steps): singular values {np.round(svals, 3)}")

    # 2. The classic cubic iteration reaches the same polar factor, slower.
    cubic = _cubic_newton_schulz(G, steps=25)
    svals_c = np.linalg.svd(cubic, compute_uv=False)
    assert np.all(np.abs(svals_c - 1.0) < 0.05), svals_c
    print(f"cubic iteration: singular values {np.round(svals_c, 3)}")

    # 3. A Muon matrix step has norm lr * sqrt(max(1, m/n)) * sqrt(min(m, n)).
    W = np.full((6, 4), 0.5)
    W0 = W.copy()
    opt = Muon([W], lr=0.1, variant="muon", momentum=0.0)
    opt.step([rng.normal(size=(6, 4))])
    step_norm = float(np.linalg.norm(W - W0))
    expected = 0.1 * np.sqrt(max(1.0, 6 / 4)) * np.sqrt(4)
    assert abs(step_norm - expected) < 0.35 * expected, (step_norm, expected)
    print(f"muon step norm {step_norm:.3f} (idealised {expected:.3f})")

    # 4. Every variant trains multinomial logistic regression.
    for variant in VARIANTS:
        acc, _, _ = _logistic_run(variant)
        assert acc > 0.85, (variant, acc)
        print(f"{variant}: training accuracy {acc:.3f}")

    # 5. muon_hybrid's non-matrix fallback is AdamW: its first step is lr in
    #    magnitude per coordinate, bias-corrected.
    bvec = np.array([1.0, 1.0])
    Wmat = np.zeros((2, 2))
    opt = Muon([Wmat, bvec], lr=0.1, variant="muon_hybrid")
    opt.step([np.ones((2, 2)), np.array([3.0, -0.5])])
    assert np.allclose(np.abs(bvec - 1.0), 0.1, atol=1e-6), bvec
    print("muon_hybrid: bias first step is exactly AdamW's sign step")

    # 6. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: Muon([np.zeros((2, 2))], lr=0.0),
        lambda: Muon([np.zeros((2, 2))], variant="adam"),
        lambda: Muon([np.zeros((2, 2))], momentum=1.0),
        lambda: Muon([np.zeros((2, 2))], momentum=-0.1),
        lambda: Muon([np.zeros((2, 2))], weight_decay=-1.0),
        lambda: Muon([np.zeros((2, 2))], ns_steps=0),
        lambda: Muon([np.zeros((2, 2))], betas=(0.9,)),
        lambda: Muon([], lr=0.1),
        lambda: newton_schulz(np.zeros(3)),
        lambda: newton_schulz(np.ones((2, 2)), steps=0),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    probe = Muon([np.zeros((2, 2))], lr=0.1)
    try:
        probe.step([np.zeros(2)])
    except ValueError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("muon demo passed")


if __name__ == "__main__":
    main()
