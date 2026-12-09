"""SAM — sharpness-aware minimisation: ascend, then descend at the peak.

Chapter:   01-optimization
Companion: sam.md
Tier 3 · 5 variants: sam, asan, friendly_sam, gsam, look_sam

Each SAM step first perturbs the parameters by rho along the normalised
gradient, evaluates the gradient there, restores the parameters, and descends
with the perturbed gradient. `perturb(grads)` and `step(grads)` are the two
halves; the caller evaluates the gradient at the perturbed point in between.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("sam", "asan", "friendly_sam", "gsam", "look_sam")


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


class SAM:
    """Sharpness-aware minimisation over a list of parameter arrays.

    params : list of float arrays, modified in place (temporarily perturbed
        between `perturb` and `step`).
    variant : `sam` (global-norm ascent), `asan`/ASAM (ascent scaled by
        T(w) = |w| elementwise), `friendly_sam` (per-tensor normalised
        ascent, so no single tensor dominates the perturbation),
        `gsam` (descent gradient with its component parallel to the ascent
        direction damped by `gsam_alpha`), `look_sam` (ascent only every
        `period` steps, plain descent otherwise).
    lr : float, descent step size. rho : float, perturbation radius.
    momentum : float in [0, 1), descent momentum (plain SGD base).
    period : int, LookSAM cadence. gsam_alpha : float in [0, 1], fraction of
        the parallel gradient component removed by GSAM (1 = remove all).
    eps : float, guards against zero norms / zero scales.

    Attributes after use: `perturbations_` (the last epsilon list or None),
    `effective_grads_` (the gradients the last `step` descended with), and
    `perturbation_count_`.
    """

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 0.05,
        variant: str = "sam",
        rho: float = 0.05,
        momentum: float = 0.9,
        period: int = 5,
        gsam_alpha: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not params:
            raise ValueError("params must be a non-empty sequence")
        self.lr = _positive_float(lr, "lr")
        self.rho = _positive_float(rho, "rho")
        self.eps = _positive_float(eps, "eps")
        self.period = _positive_int(period, "period")
        gsam_alpha = _nonnegative_float(gsam_alpha, "gsam_alpha")
        if gsam_alpha > 1.0:
            raise ValueError("gsam_alpha must lie in [0, 1]")
        if isinstance(momentum, bool):
            raise ValueError("momentum must be a number")
        momentum = float(momentum)
        if not np.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        self.params = params
        self.variant = variant
        self.momentum = momentum
        self.gsam_alpha = gsam_alpha
        self.buf = [np.zeros_like(p) for p in params]
        self.perturbations_: list[np.ndarray] | None = None
        self.effective_grads_: list[np.ndarray] | None = None
        self.perturbation_count_ = 0
        self._pending = False
        self._calls = 0

    def _validate(self, grads) -> list[np.ndarray]:
        converted = [np.asarray(g, dtype=float) for g in grads]
        if len(converted) != len(self.params):
            raise ValueError("grads must match params in length")
        for param, grad in zip(self.params, converted, strict=True):
            if grad.shape != param.shape:
                raise ValueError("gradient shapes must match parameter shapes")
            if not np.all(np.isfinite(grad)):
                raise ValueError("gradients must be finite")
        return converted

    def perturb(self, grads) -> None:
        """Ascend: add epsilon(rho, grads) to every parameter, in place."""
        if self._pending:
            raise RuntimeError("perturb called twice without an intervening step")
        converted = self._validate(grads)
        self._calls += 1
        if self.variant == "look_sam" and (self._calls - 1) % self.period != 0:
            self.perturbations_ = None
            return
        eps_list: list[np.ndarray] = []
        if self.variant == "asan":
            scaled = [
                (np.abs(p) + self.eps) * g
                for p, g in zip(self.params, converted, strict=True)
            ]
            norm = np.sqrt(sum(float(np.sum(s * s)) for s in scaled))
            denom = norm if norm > self.eps else 1.0
            for p, s in zip(self.params, scaled, strict=True):
                eps_list.append(self.rho * ((np.abs(p) + self.eps) * s) / denom)
        elif self.variant == "friendly_sam":
            for g in converted:
                norm = float(np.linalg.norm(g))
                denom = norm if norm > self.eps else 1.0
                eps_list.append(self.rho * g / denom)
        else:
            norm = np.sqrt(
                sum(float(np.sum(g * g)) for g in converted)
            )
            denom = norm if norm > self.eps else 1.0
            for g in converted:
                eps_list.append(self.rho * g / denom)
        for param, eps_arr in zip(self.params, eps_list, strict=True):
            param += eps_arr
        self.perturbations_ = eps_list
        self._pending = True
        self.perturbation_count_ += 1

    def step(self, grads) -> None:
        """Restore the parameters and descend with gradients at the peak.

        `grads` must be evaluated at the perturbed point when a perturbation
        is pending, and at the current point otherwise (look_sam off-steps).
        """
        converted = self._validate(grads)
        effective = converted
        if self.variant == "gsam" and self._pending and self.perturbations_ is not None:
            eps_flat = np.concatenate([e.ravel() for e in self.perturbations_])
            eps_norm = float(np.linalg.norm(eps_flat))
            if eps_norm > self.eps:
                direction = eps_flat / eps_norm
                grad_flat = np.concatenate([g.ravel() for g in converted])
                parallel = float(grad_flat @ direction)
                adjusted = grad_flat - self.gsam_alpha * parallel * direction
                effective = []
                offset = 0
                for g in converted:
                    size = g.size
                    effective.append(adjusted[offset:offset + size].reshape(g.shape))
                    offset += size
        if self._pending and self.perturbations_ is not None:
            for param, eps_arr in zip(self.params, self.perturbations_, strict=True):
                param -= eps_arr
        self._pending = False
        self.effective_grads_ = [g.copy() for g in effective]
        for i, (param, grad) in enumerate(
            zip(self.params, effective, strict=True)
        ):
            buf = self.buf[i]
            buf *= self.momentum
            buf += grad
            param -= self.lr * buf


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _logistic_run(variant: str, steps: int = 300, lr: float = 0.1, rho: float = 0.1):
    rng = np.random.default_rng(0)
    n, dim = 200, 6
    X = rng.normal(size=(n, dim))
    w_true = np.array([1.5, -1.0, 0.5, 0.0, 2.0, -0.5])
    probs = 1.0 / (1.0 + np.exp(-(X @ w_true)))
    y = (rng.random(n) < probs).astype(float)
    w = np.zeros(dim)
    b = np.zeros(1)
    alpha = 0.5 if variant == "gsam" else 1.0
    opt = SAM(
        [w, b], lr=lr, variant=variant, rho=rho, momentum=0.9, gsam_alpha=alpha
    )

    def grads_at():
        logits = X @ w + b
        p = 1.0 / (1.0 + np.exp(-logits))
        err = (p - y) / n
        return [X.T @ err, np.array([float(err.sum())])]

    for _ in range(steps):
        opt.perturb(grads_at())
        opt.step(grads_at())
    logits = X @ w + b
    acc = float(np.mean((logits > 0) == (y > 0.5)))
    loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
    return acc, loss, opt


def main() -> None:
    # 1. SAM's ascent step has norm exactly rho (global norm version).
    p = np.array([1.0, 2.0])
    opt = SAM([p], lr=0.1, variant="sam", rho=0.05)
    before = p.copy()
    opt.perturb([np.array([3.0, 4.0])])
    eps_norm = float(np.linalg.norm(p - before))
    assert abs(eps_norm - 0.05) < 1e-12, eps_norm
    assert np.allclose(p - before, 0.05 * np.array([3.0, 4.0]) / 5.0)
    print(f"sam: ||epsilon|| = {eps_norm:.4f} = rho, direction = g/||g||")

    # 2. ASAM scales the ascent by |w|: epsilon_i / (|w_i| * g_i) is constant
    #    after the extra |w| factor, i.e. epsilon ∝ |w|^2 * g.
    p2 = np.array([2.0, 0.5])
    opt2 = SAM([p2], lr=0.1, variant="asan", rho=0.1)
    start = p2.copy()
    opt2.perturb([np.array([1.0, 1.0])])
    eps2 = p2 - start
    ratio = eps2 / ((np.abs(start)) ** 2 * 1.0)
    assert np.allclose(ratio, ratio[0]), (eps2, ratio)
    print(f"asan: epsilon {np.round(eps2, 4)} proportional to |w|^2 * g")

    # 3. Friendly SAM normalises per tensor: each tensor moves by rho.
    pa = np.array([1.0, 1.0])
    pb = np.array([[1.0], [2.0]])
    opt3 = SAM([pa, pb], lr=0.1, variant="friendly_sam", rho=0.07)
    a0, b0 = pa.copy(), pb.copy()
    opt3.perturb([np.array([1.0, 0.0]), np.array([[0.0], [3.0]])])
    assert abs(float(np.linalg.norm(pa - a0)) - 0.07) < 1e-12
    assert abs(float(np.linalg.norm(pb - b0)) - 0.07) < 1e-12
    print("friendly_sam: each tensor's perturbation has norm rho")

    # 4. GSAM removes the parallel component of the descent gradient.
    p4 = np.array([1.0, 1.0])
    opt4 = SAM([p4], lr=0.1, variant="gsam", rho=0.1, momentum=0.0)
    opt4.perturb([np.array([1.0, 0.0])])
    opt4.step([np.array([2.0, 3.0])])   # gradient at the perturbed point
    eff = opt4.effective_grads_[0]
    assert abs(float(eff[0])) < 1e-12, eff
    assert np.allclose(eff, [0.0, 3.0]), eff
    print(f"gsam: effective gradient {eff} (parallel component removed)")

    # 5. LookSAM perturbs only every `period`-th call and restores exactly.
    p5 = np.array([1.0, -1.0])
    opt5 = SAM([p5], lr=0.01, variant="look_sam", rho=0.1, period=5)
    restored = []
    for _ in range(20):
        opt5.perturb([np.array([1.0, 1.0])])
        pending = opt5.perturbations_ is not None
        opt5.step([np.array([1.0, 1.0])])
        restored.append(pending)
    assert opt5.perturbation_count_ == 4, opt5.perturbation_count_
    assert restored == [True, False, False, False, False] * 4, restored
    print(f"look_sam: {opt5.perturbation_count_} perturbations in 20 steps "
          f"(period 5)")

    # 6. Every variant trains logistic regression to high accuracy.
    for variant in VARIANTS:
        acc, loss, _ = _logistic_run(variant)
        assert acc > 0.78, (variant, acc)
        assert np.isfinite(loss)
        print(f"{variant}: training accuracy {acc:.3f}, loss {loss:.4f}")

    # 7. Malformed calls are refused.
    refused = 0
    bad_calls = [
        lambda: SAM([np.array([1.0])], lr=0.0),
        lambda: SAM([np.array([1.0])], variant="sgd"),
        lambda: SAM([np.array([1.0])], rho=0.0),
        lambda: SAM([np.array([1.0])], momentum=1.0),
        lambda: SAM([np.array([1.0])], period=0),
        lambda: SAM([np.array([1.0])], gsam_alpha=1.5),
        lambda: SAM([np.array([1.0])], gsam_alpha=-0.1),
        lambda: SAM([], lr=0.1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    double = SAM([np.array([1.0])], lr=0.1)
    double.perturb([np.array([1.0])])
    try:
        double.perturb([np.array([1.0])])
    except RuntimeError:
        refused += 1
    assert refused == len(bad_calls) + 1, refused
    print(f"validation: {refused} malformed calls refused")
    print("sam demo passed")


if __name__ == "__main__":
    main()
