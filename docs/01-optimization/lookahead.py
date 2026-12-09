"""Lookahead — slow weights that pull a fast optimiser back every k steps.

Chapter:   01-optimization
Companion: lookahead.md
Tier 3 · 3 variants: lookahead_k, lookahead_radam, slow_fast

The fast weights run an ordinary optimiser. Every k steps they are pulled
towards slow weights that only ever move by interpolation,
slow <- slow + alpha * (fast - slow), and the fast weights restart from the
slow ones. The slow trajectory behaves like a low-pass-filtered version of
the fast one, which is what stabilises training at aggressive learning rates.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("lookahead_k", "lookahead_radam", "slow_fast")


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


def _unit_interval(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0 or number > 1.0:
        raise ValueError(f"{name} must lie in (0, 1]")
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


class Lookahead:
    """Lookahead wrapper around an inner optimiser, over parameter arrays.

    params : list of float arrays, modified in place as the *fast* weights.
    variant : `lookahead_k` (interpolate every k steps, inner SGD-momentum),
        `lookahead_radam` (same cadence, inner RAdam), `slow_fast` (slow
        weights updated every step with rate alpha/k, fast weights never
        reset — the continuous version).
    k : int, synchronisation period for lookahead_k/lookahead_radam.
    alpha : float in (0, 1], interpolation rate at synchronisation.
    lr : float, inner learning rate. momentum : float in [0, 1) for the
        SGD inner optimiser. betas, eps : RAdam settings.

    `slow_params()` returns copies of the slow weights. After a
    synchronisation `fast == slow` exactly (lookahead_k/lookahead_radam).
    `sync_count_` counts synchronisations (slow_fast counts its per-step
    slow updates).
    """

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 0.01,
        variant: str = "lookahead_k",
        k: int = 5,
        alpha: float = 0.5,
        momentum: float = 0.9,
        betas: tuple[float, ...] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not params:
            raise ValueError("params must be a non-empty sequence")
        self.lr = _positive_float(lr, "lr")
        self.eps = _positive_float(eps, "eps")
        self.alpha = _unit_interval(alpha, "alpha")
        self.k = _positive_int(k, "k")
        self.beta1, self.beta2 = _betas(betas)
        if isinstance(momentum, bool):
            raise ValueError("momentum must be a number")
        momentum = float(momentum)
        if not np.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        self.momentum = momentum
        self.params = params
        self.variant = variant
        self.slow = [p.copy() for p in params]
        self.buf = [np.zeros_like(p) for p in params]
        self.m_radam = [np.zeros_like(p) for p in params]
        self.v_radam = [np.zeros_like(p) for p in params]
        self.t = 0
        self.sync_count_ = 0

    def _inner_step(self, grads) -> None:
        t = self.t
        for i, (param, grad) in enumerate(zip(self.params, grads, strict=True)):
            if self.variant == "lookahead_radam":
                m, v = self.m_radam[i], self.v_radam[i]
                m *= self.beta1
                m += (1.0 - self.beta1) * grad
                v *= self.beta2
                v += (1.0 - self.beta2) * grad * grad
                rho_inf = 2.0 / (1.0 - self.beta2) - 1.0
                rho_t = rho_inf - 2.0 * t * self.beta2**t / (1.0 - self.beta2**t)
                m_hat = m / (1.0 - self.beta1**t)
                if rho_t > 4.0:
                    rect = np.sqrt(
                        ((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
                        / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t)
                    )
                    param -= self.lr * rect * m_hat / (
                        np.sqrt(v / (1.0 - self.beta2**t)) + self.eps
                    )
                else:
                    param -= self.lr * m_hat
            else:
                buf = self.buf[i]
                buf *= self.momentum
                buf += grad
                param -= self.lr * buf

    def step(self, grads) -> None:
        """One inner step plus the variant's slow-weight bookkeeping."""
        self.t += 1
        converted = [np.asarray(g, dtype=float) for g in grads]
        if len(converted) != len(self.params):
            raise ValueError("grads must match params in length")
        for param, grad in zip(self.params, converted, strict=True):
            if grad.shape != param.shape:
                raise ValueError("gradient shapes must match parameter shapes")
            if not np.all(np.isfinite(grad)):
                raise ValueError("gradients must be finite")
        self._inner_step(converted)
        if self.variant == "slow_fast":
            rate = self.alpha / self.k
            for slow_arr, fast_arr in zip(self.slow, self.params, strict=True):
                slow_arr += rate * (fast_arr - slow_arr)
            self.sync_count_ += 1
        elif self.t % self.k == 0:
            for slow_arr, fast_arr in zip(self.slow, self.params, strict=True):
                slow_arr += self.alpha * (fast_arr - slow_arr)
                fast_arr[...] = slow_arr
            self.sync_count_ += 1

    def slow_params(self) -> list[np.ndarray]:
        """Copies of the slow weights."""
        return [arr.copy() for arr in self.slow]


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _run_quadratic(variant: str, steps: int = 400, lr: float = 0.05, k: int = 5):
    A = np.diag([1.0, 20.0])
    b = np.array([1.0, -2.0])
    x_star = np.linalg.solve(A, b)
    x = np.array([3.0, 3.0])
    opt = Lookahead([x], lr=lr, variant=variant, k=k, alpha=0.5, momentum=0.9)
    fast_errs = []
    for _ in range(steps):
        opt.step([A @ x - b])
        fast_errs.append(float(np.linalg.norm(x - x_star)))
    slow_err = float(np.linalg.norm(opt.slow_params()[0] - x_star))
    return slow_err, fast_errs, opt, x, x_star


def main() -> None:
    A = np.diag([1.0, 20.0])
    b = np.array([1.0, -2.0])
    x_star = np.linalg.solve(A, b)

    # 1. One synchronisation is exact interpolation: slow lands halfway to
    #    fast, and fast restarts exactly at slow.
    x = np.array([0.0])
    opt = Lookahead([x], lr=1.0, variant="lookahead_k", k=1, alpha=0.5,
                    momentum=0.0)
    opt.step([np.array([-4.0])])   # fast: 0 - (-4) = 4; sync -> slow 2, fast 2
    assert np.allclose(opt.slow_params()[0], [2.0])
    assert np.allclose(x, [2.0])
    print("lookahead_k: sync sets slow = fast = midpoint (2.0)")

    # 2. Between synchronisations slow does not move (lookahead_k), while
    #    slow_fast moves it every step.
    x_fast = np.array([1.0])
    x_sf = np.array([1.0])
    opt_k = Lookahead([x_fast], lr=0.1, variant="lookahead_k", k=5, alpha=0.5,
                      momentum=0.0)
    opt_sf = Lookahead([x_sf], lr=0.1, variant="slow_fast", k=5, alpha=0.5,
                       momentum=0.0)
    grad = np.array([1.0])
    for _ in range(4):
        opt_k.step([grad])
        opt_sf.step([grad])
    assert np.allclose(opt_k.slow_params()[0], [1.0])   # untouched until step 5
    assert not np.allclose(opt_sf.slow_params()[0], [1.0])
    assert opt_k.sync_count_ == 0 and opt_sf.sync_count_ == 4
    print("slow_fast moves slow weights every step; lookahead_k waits for k")

    # 3. Every variant converges on the quadratic; the slow weights lead.
    for variant in VARIANTS:
        lr = 0.1 if variant == "lookahead_radam" else 0.05
        slow_err, fast_errs, opt, _, _ = _run_quadratic(variant, lr=lr)
        assert slow_err < 0.05, (variant, slow_err)
        assert np.isfinite(fast_errs[-1])
        print(f"{variant}: slow error {slow_err:.2e} after 400 steps, "
              f"{opt.sync_count_} syncs")

    # 4. Lookahead stabilises *noisy* training: at the same learning rate and
    #    gradient noise, the slow weights sit closer to x* than plain
    #    momentum-SGD's last iterate (the slow trajectory is a low-pass
    #    filtered version of the fast one).
    noise_rng = np.random.default_rng(5)
    x_plain = np.array([3.0, 3.0])
    buf = np.zeros(2)
    for _ in range(600):
        grad = A @ x_plain - b + noise_rng.normal(0.0, 1.0, size=2)
        buf = 0.9 * buf + grad
        x_plain = x_plain - 0.05 * buf
    plain_err = float(np.linalg.norm(x_plain - x_star))
    x_noisy = np.array([3.0, 3.0])
    opt_noisy = Lookahead(
        [x_noisy], lr=0.05, variant="lookahead_k", k=5, alpha=0.5, momentum=0.9
    )
    noise_rng = np.random.default_rng(5)
    for _ in range(600):
        grad = A @ x_noisy - b + noise_rng.normal(0.0, 1.0, size=2)
        opt_noisy.step([grad])
    slow_err = float(np.linalg.norm(opt_noisy.slow_params()[0] - x_star))
    print(f"noisy gradients: plain final error {plain_err:.3f}, "
          f"lookahead slow error {slow_err:.3f}")
    assert slow_err < plain_err

    # 5. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: Lookahead([np.array([1.0])], lr=0.0),
        lambda: Lookahead([np.array([1.0])], variant="adam"),
        lambda: Lookahead([np.array([1.0])], k=0),
        lambda: Lookahead([np.array([1.0])], alpha=0.0),
        lambda: Lookahead([np.array([1.0])], alpha=1.5),
        lambda: Lookahead([np.array([1.0])], momentum=1.0),
        lambda: Lookahead([np.array([1.0])], betas=(0.9,)),
        lambda: Lookahead([np.array([1.0])], eps=0.0),
        lambda: Lookahead([], lr=0.1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    probe = Lookahead([np.array([1.0, 2.0])], lr=0.1)
    try:
        probe.step([np.array([1.0])])
    except ValueError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("lookahead demo passed")


if __name__ == "__main__":
    main()
