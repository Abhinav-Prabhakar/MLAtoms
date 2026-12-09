"""LAMB — layerwise adaptive moments with a trust ratio, for large batches.

Chapter:   01-optimization
Companion: lamb.md
Tier 2 · 3 variants: lamb, lans, lamb_no_bias

LAMB runs Adam inside each tensor, then rescales the whole tensor's update so
its norm is the learning rate times the parameter norm: the trust ratio
||p|| / ||u||. One global learning rate then means the same *relative* step
for a bias vector and a weight matrix alike.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("lamb", "lans", "lamb_no_bias")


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


def _betas(value) -> tuple[float, float]:
    vals = tuple(float(b) for b in value)
    if len(vals) != 2 or any(not 0.0 <= b < 1.0 for b in vals):
        raise ValueError("betas must be two values in [0, 1)")
    return vals


def _norm(arr: np.ndarray) -> float:
    return float(np.sqrt(np.sum(arr * arr)))


class Lamb:
    """LAMB / LANS optimiser over a list of parameter arrays.

    params : list of float arrays, modified in place. Each tensor is one
        "layer" for the trust ratio.
    variant : `lamb` (Adam direction incl. decay, trust ratio on every
        tensor), `lamb_no_bias` (plain Adam step, ratio 1, for tensors with
        ndim < 2 — biases and norms), or `lans` (moments fed the per-tensor
        normalised gradient g/||g||, decay applied outside the trust ratio).
    lr : float. betas : (b1, b2). eps : float. weight_decay : float.
    """

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 1e-2,
        variant: str = "lamb",
        betas: tuple[float, ...] = (0.9, 0.999),
        eps: float = 1e-8,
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
        self.params = params
        self.variant = variant
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.last_trust_ratios_: list[float] | None = None

    def _trust_ratio(self, param: np.ndarray, update: np.ndarray) -> float:
        p_norm = _norm(param)
        u_norm = _norm(update)
        if p_norm == 0.0 or u_norm == 0.0:
            return 1.0
        if self.variant == "lamb_no_bias" and param.ndim < 2:
            return 1.0
        return p_norm / u_norm

    def step(self, grads) -> None:
        """One LAMB/LANS step from `grads` (list matching `params` shapes)."""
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
        ratios = []
        for i, (param, grad) in enumerate(zip(self.params, converted, strict=True)):
            fed = grad
            if self.variant == "lans":
                grad_norm = _norm(grad)
                if grad_norm > 0.0:
                    fed = grad / grad_norm
            m, v = self.m[i], self.v[i]
            m *= self.beta1
            m += (1.0 - self.beta1) * fed
            v *= self.beta2
            v += (1.0 - self.beta2) * fed * fed
            m_hat = m / (1.0 - self.beta1**t)
            v_hat = v / (1.0 - self.beta2**t)
            direction = m_hat / (np.sqrt(v_hat) + self.eps)
            if self.variant == "lans":
                ratio = self._trust_ratio(param, direction)
                param -= self.lr * ratio * direction
                param -= self.lr * self.weight_decay * param
            else:
                if self.weight_decay:
                    direction = direction + self.weight_decay * param
                ratio = self._trust_ratio(param, direction)
                param -= self.lr * ratio * direction
            ratios.append(float(ratio))
        self.last_trust_ratios_ = ratios


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _quadratic_run(variant: str, lr: float, steps: int):
    rng = np.random.default_rng(0)
    W_star = rng.normal(size=(3, 2))
    b_star = np.array([1.0, -1.0])
    W = np.full((3, 2), 2.0)
    b = np.zeros(2)
    opt = Lamb([W, b], lr=lr, variant=variant)
    for _ in range(steps):
        opt.step([W - W_star, b - b_star])
        opt.lr *= 0.998
    err = float(np.linalg.norm(W - W_star) + np.linalg.norm(b - b_star))
    return err, opt


def main() -> None:
    # 1. The trust ratio makes the first LAMB step exactly lr * ||p|| long.
    p = np.array([[1.0, 2.0], [3.0, 4.0]])
    p0 = p.copy()
    opt = Lamb([p], lr=0.1, variant="lamb")
    opt.step([np.array([[0.5, -1.0], [2.0, 0.25]])])
    step_norm = float(np.linalg.norm(p - p0))
    expected = 0.1 * float(np.linalg.norm(p0))
    assert abs(step_norm - expected) < 1e-9, (step_norm, expected)
    print(f"lamb first step norm {step_norm:.4f} = lr*||p|| = {expected:.4f}")

    # 2. lamb_no_bias leaves extreme tensors on the plain Adam step (ratio 1)
    #    while matrices still get the trust ratio.
    W = np.full((2, 2), 0.01)
    b = np.full(2, 5.0)
    W0, b0 = W.copy(), b.copy()
    opt = Lamb([W, b], lr=0.1, variant="lamb_no_bias")
    opt.step([np.ones((2, 2)), np.ones(2)])
    ratios = opt.last_trust_ratios_
    assert ratios[1] == 1.0, ratios
    assert ratios[0] != 1.0, ratios
    # Adam's first step has |u| ~ 1 per coordinate: bias moves by ~lr each.
    assert np.allclose(np.abs(b - b0), 0.1, atol=1e-6), b - b0
    w_step_norm = float(np.linalg.norm(W - W0))
    assert abs(w_step_norm - 0.1 * float(np.linalg.norm(W0))) < 1e-9
    print(f"lamb_no_bias: ratios {ratios}, bias step = lr, matrix step = lr*||W||")

    # 3. LANS feeds moments the normalised gradient, so scaling a tensor's
    #    gradient by 100 changes nothing after the first step.
    pa = np.array([1.0, 1.0])
    pb = np.array([1.0, 1.0])
    opt_a = Lamb([pa], lr=0.1, variant="lans")
    opt_b = Lamb([pb], lr=0.1, variant="lans")
    opt_a.step([np.array([1.0, 2.0])])
    opt_b.step([np.array([100.0, 200.0])])
    assert np.allclose(pa, pb), (pa, pb)
    print("lans: gradient rescaled x100 gives the identical first step")

    # 4. Every variant converges on a two-tensor quadratic.
    for variant in VARIANTS:
        err, _ = _quadratic_run(variant, lr=0.05, steps=800)
        assert err < 0.05, (variant, err)
        print(f"{variant}: combined error {err:.2e} after 800 steps")

    # 5. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: Lamb([np.array([1.0])], lr=0.0),
        lambda: Lamb([np.array([1.0])], variant="adam"),
        lambda: Lamb([np.array([1.0])], eps=0.0),
        lambda: Lamb([np.array([1.0])], betas=(0.9,)),
        lambda: Lamb([np.array([1.0])], betas=(0.9, 1.0)),
        lambda: Lamb([np.array([1.0])], weight_decay=-1.0),
        lambda: Lamb([], lr=0.1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    probe = Lamb([np.array([1.0, 2.0])], lr=0.1)
    try:
        probe.step([np.array([1.0])])
    except ValueError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("lamb demo passed")


if __name__ == "__main__":
    main()
