"""Lion — sign-based momentum from a single exponential average.

Chapter:   01-optimization
Companion: lion.md
Tier 2 · 4 variants: lion, signum, signsgd_momentum, lion_tiny

Every variant here moves each coordinate by exactly the learning rate in the
sign of some momentum statistic. Lion keeps one buffer; the sign is taken of
an interpolation between the buffer and the current gradient, then the buffer
itself is updated with the gradient.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("lion", "signum", "signsgd_momentum", "lion_tiny")

_LION_BETAS = (0.9, 0.99)
_TINY_BETAS = (0.95, 0.98)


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


class Lion:
    """Sign-of-momentum optimiser over a list of parameter arrays.

    params : list of float arrays, modified in place.
    variant : `lion` (interpolated sign, decoupled decay), `signum`
        (sign of the unnormalised momentum accumulation, Bernstein et al.),
        `signsgd_momentum` (sign of the normalised momentum EMA), or
        `lion_tiny` (Lion with the tighter small-model betas (0.95, 0.98)
        unless `betas` is passed explicitly).
    lr : float, per-coordinate step magnitude.
    betas : (beta1, beta2); beta1 interpolates the sign statistic towards the
        current gradient, beta2 decays the buffer. For signum/signsgd_momentum
        only beta1 (as the momentum decay) is used.
    weight_decay : float, decoupled decay applied by the lion variants as
        p -= lr * (sign(c) + wd * p); signum/signsgd_momentum ignore it.
    """

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 1e-3,
        variant: str = "lion",
        betas: tuple[float, ...] = _LION_BETAS,
        weight_decay: float = 0.0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not params:
            raise ValueError("params must be a non-empty sequence")
        lr = _positive_float(lr, "lr")
        weight_decay = _nonnegative_float(weight_decay, "weight_decay")
        betas = tuple(float(b) for b in betas)
        if len(betas) != 2 or any(not 0.0 <= b < 1.0 for b in betas):
            raise ValueError("betas must be two values in [0, 1)")
        if variant == "lion_tiny" and betas == _LION_BETAS:
            betas = _TINY_BETAS
        self.params = params
        self.lr = lr
        self.variant = variant
        self.beta1, self.beta2 = betas
        self.weight_decay = weight_decay
        self.momentum = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads) -> None:
        """One sign step from `grads` (list matching `params` shapes)."""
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
            buf = self.momentum[i]
            if self.variant in ("lion", "lion_tiny"):
                interp = self.beta1 * buf + (1.0 - self.beta1) * grad
                param -= self.lr * (np.sign(interp) + self.weight_decay * param)
                buf *= self.beta2
                buf += (1.0 - self.beta2) * grad
            elif self.variant == "signum":
                buf *= self.beta1
                buf += grad
                param -= self.lr * np.sign(buf)
            else:  # signsgd_momentum
                buf *= self.beta1
                buf += (1.0 - self.beta1) * grad
                param -= self.lr * np.sign(buf)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _run_quadratic(variant: str, lr: float, steps: int, betas=(0.9, 0.99)):
    A = np.diag([1.0, 10.0])
    b = np.array([1.0, -2.0])
    x_star = np.linalg.solve(A, b)
    x = np.array([3.0, 3.0])
    opt = Lion([x], lr=lr, variant=variant, betas=betas)
    for _ in range(steps):
        opt.step([A @ x - b])
    return float(np.linalg.norm(x - x_star)), x, x_star


def main() -> None:
    # 1. Lion's first step is exactly lr * sign(g) per coordinate (no decay):
    #    the interpolation at zero buffer is (1 - beta1) * g, whose sign is
    #    the sign of g.
    x = np.array([1.0, -1.0])
    opt = Lion([x], lr=0.1, variant="lion")
    opt.step([np.array([3.0, -0.5])])
    assert np.allclose(x, [0.9, -0.9]), x
    print(f"lion first step: x={x} (exactly lr=0.1 against the gradient sign)")

    # 2. Signum accumulates unnormalised momentum; signsgd_momentum keeps the
    #    normalised EMA. With the same decay the buffers differ by the factor
    #    (1 - beta1), so their signs — and hence trajectories — coincide.
    xs = np.array([1.0])
    xg = np.array([1.0])
    o_signum = Lion([xs], lr=0.1, variant="signum", betas=(0.5, 0.99))
    o_ema = Lion([xg], lr=0.1, variant="signsgd_momentum", betas=(0.5, 0.99))
    grads = [np.array([2.0]), np.array([-1.0]), np.array([0.5])]
    for grad in grads:
        o_signum.step([grad])
        o_ema.step([grad])
    assert np.allclose(o_signum.momentum[0], 2.0 * o_ema.momentum[0])
    assert np.allclose(xs, xg)
    print(
        f"signum buffer {o_signum.momentum[0][0]:.3f} = 2x EMA buffer "
        f"{o_ema.momentum[0][0]:.3f}; identical trajectories"
    )

    # 3. Decoupled decay shrinks Lion's parameters even at zero gradient.
    shrunk = np.array([2.0])
    plain = np.array([2.0])
    o_shrunk = Lion([shrunk], lr=0.1, variant="lion", weight_decay=0.5)
    o_plain = Lion([plain], lr=0.1, variant="lion", weight_decay=0.0)
    o_shrunk.step([np.array([0.0])])
    o_plain.step([np.array([0.0])])
    assert np.allclose(plain, [2.0])
    assert np.allclose(shrunk, [1.9]), shrunk
    print(f"lion decay at zero gradient: {plain[0]:.2f} -> {shrunk[0]:.2f}")

    # 4. lion_tiny defaults to tighter betas and so tracks differently.
    x_lion = np.array([1.0])
    x_tiny = np.array([1.0])
    Lion([x_lion], lr=0.1, variant="lion").step([np.array([1.0])])
    tiny = Lion([x_tiny], lr=0.1, variant="lion_tiny")
    assert (tiny.beta1, tiny.beta2) == _TINY_BETAS
    print(f"lion_tiny betas: {(tiny.beta1, tiny.beta2)} vs lion {_LION_BETAS}")

    # 5. Every variant converges to a neighbourhood of the quadratic optimum.
    #    Sign steps do not shrink near the optimum, so the residual scales
    #    with lr; the demo decays lr manually in the last phase via fresh
    #    optimisers is unnecessary — a modest lr already lands close.
    for variant in VARIANTS:
        err, _, _ = _run_quadratic(variant, lr=0.02, steps=1200)
        assert err < 0.15, (variant, err)
        print(f"{variant}: ||x - x*|| = {err:.3f} after 1200 steps at lr=0.02")

    # 6. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: Lion([np.array([1.0])], lr=0.0),
        lambda: Lion([np.array([1.0])], lr=-0.1),
        lambda: Lion([np.array([1.0])], variant="adam"),
        lambda: Lion([np.array([1.0])], betas=(0.9,)),
        lambda: Lion([np.array([1.0])], betas=(0.9, 1.0)),
        lambda: Lion([np.array([1.0])], weight_decay=-1.0),
        lambda: Lion([], lr=0.1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    probe = Lion([np.array([1.0, 2.0])], lr=0.1)
    try:
        probe.step([np.array([1.0])])
    except ValueError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("lion demo passed")


if __name__ == "__main__":
    main()
