"""Optical flow — Lucas-Kanade, pyramidal LK, Horn-Schunck, Farneback.

Chapter:   22-signals-and-vision
Companion: optical_flow.md
Tier 3 · 4 variants: lucas_kanade, pyramidal_lk, horn_schunck, farneback

Flow convention: `flow[p] = (u, v)` moves a point at pixel `p` in frame 1
to `p + (u, v)` (column, row) in frame 2, so frame 2 sampled at
`p + flow[p]` approximates frame 1 at `p`.

Farneback here is an honest simplification: quadratic polynomial expansion
by least squares over a window and neighbourhood-averaged normal
equations, solved in one shot — no pyramid and no tuned constants from
the original implementation, and no claim to its accuracy at large
displacements.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("lucas_kanade", "pyramidal_lk", "horn_schunck", "farneback")


def _check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return variant


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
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


def _check_pair(first, second):
    one = np.asarray(first, dtype=float)
    two = np.asarray(second, dtype=float)
    if one.ndim != 2 or two.shape != one.shape:
        raise ValueError("frames must be 2-D with equal shape")
    if one.shape[0] < 8 or one.shape[1] < 8:
        raise ValueError("frames must be at least 8x8")
    if not (np.all(np.isfinite(one)) and np.all(np.isfinite(two))):
        raise ValueError("frames must be finite")
    return one, two


def _check_window(value, name: str) -> int:
    window = _positive_int(value, name)
    if window % 2 == 0:
        raise ValueError(f"{name} must be odd")
    return window


def _box_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Centred window sums with edge replication, via integral images."""
    radius = window // 2
    padded = np.pad(values, radius, mode="edge")
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
    integral[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    out = (integral[window:, window:] - integral[:-window, window:]
           - integral[window:, :-window] + integral[:-window, :-window])
    return out


def _box_mean(values: np.ndarray, window: int) -> np.ndarray:
    return _box_sum(values, window) / float(window * window)


def _sample(image: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear sampling at float `(rows, cols)`, clipped to the border."""
    height, width = image.shape
    r = np.clip(rows, 0.0, height - 1.0)
    c = np.clip(cols, 0.0, width - 1.0)
    r0 = np.floor(r).astype(int)
    c0 = np.floor(c).astype(int)
    r1 = np.minimum(r0 + 1, height - 1)
    c1 = np.minimum(c0 + 1, width - 1)
    fr, fc = r - r0, c - c0
    return ((1 - fr) * (1 - fc) * image[r0, c0] + (1 - fr) * fc * image[r0, c1]
            + fr * (1 - fc) * image[r1, c0] + fr * fc * image[r1, c1])


def warp(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """`warped[p] = image[p + flow[p]]` by bilinear sampling."""
    rows, cols = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    return _sample(image, rows + flow[:, :, 1], cols + flow[:, :, 0])


def _downsample(image: np.ndarray) -> np.ndarray:
    """2x2 block mean after cropping to even dimensions."""
    h, w = image.shape[0] // 2 * 2, image.shape[1] // 2 * 2
    blocks = image[:h, :w].reshape(h // 2, 2, w // 2, 2)
    return blocks.mean(axis=(1, 3))


def _upsample_flow(flow: np.ndarray, shape) -> np.ndarray:
    """Bilinearly resize a flow field to `shape`, scaling vectors by the
    per-axis size ratio."""
    rows = (np.arange(shape[0]) + 0.5) * (flow.shape[0] / shape[0]) - 0.5
    cols = (np.arange(shape[1]) + 0.5) * (flow.shape[1] / shape[1]) - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    out = np.stack([_sample(flow[:, :, 0], rr, cc),
                    _sample(flow[:, :, 1], rr, cc)], axis=2)
    out[:, :, 0] *= shape[1] / flow.shape[1]
    out[:, :, 1] *= shape[0] / flow.shape[0]
    return out


def lucas_kanade(first, second, window: int = 7, ridge: float = 1e-3):
    """One-shot Lucas-Kanade flow `(H, W, 2)` from frame 1 to frame 2.

    Gradients are averaged over the two frames; each window solves
    `(A + ridge I) d = -b` for the structure tensor `A` and `b` from
    `Ix*u + Iy*v + It = 0`.
    """
    one, two = _check_pair(first, second)
    window = _check_window(window, "window")
    ridge = _positive_float(ridge, "ridge")
    gy1, gx1 = np.gradient(one)
    gy2, gx2 = np.gradient(two)
    ix, iy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    it = two - one
    sxx = _box_sum(ix * ix, window)
    syy = _box_sum(iy * iy, window)
    sxy = _box_sum(ix * iy, window)
    sxt = _box_sum(ix * it, window)
    syt = _box_sum(iy * it, window)
    a = sxx + ridge
    d = syy + ridge
    det = a * d - sxy**2
    det = np.where(np.abs(det) < 1e-18, 1e-18, det)
    u = (-(d * sxt) + sxy * syt) / det
    v = (sxy * sxt - a * syt) / det
    return np.stack([u, v], axis=2)


def pyramidal_lk(first, second, levels: int = 3, window: int = 7,
                 warp_iterations: int = 2, ridge: float = 1e-3):
    """Coarse-to-fine Lucas-Kanade: estimate at the coarsest level, then
    warp-and-refine residuals at each finer level. Returns `(H, W, 2)`."""
    one, two = _check_pair(first, second)
    levels = _positive_int(levels, "levels")
    warp_iterations = _positive_int(warp_iterations, "warp_iterations")
    pyr1, pyr2 = [one], [two]
    for _ in range(levels - 1):
        if min(pyr1[-1].shape) < 8:
            break
        pyr1.append(_downsample(pyr1[-1]))
        pyr2.append(_downsample(pyr2[-1]))
    flow = lucas_kanade(pyr1[-1], pyr2[-1], window, ridge)
    for level in range(len(pyr1) - 2, -1, -1):
        flow = _upsample_flow(flow, pyr1[level].shape)
        for _ in range(warp_iterations):
            warped = warp(pyr2[level], flow)
            delta = lucas_kanade(pyr1[level], warped, window, ridge)
            flow = flow + delta
    return flow


def horn_schunck(first, second, iterations: int = 300, alpha: float = 0.1):
    """Horn-Schunck global flow `(H, W, 2)` by iterative smoothing.

    Each sweep replaces `(u, v)` by the neighbour average projected onto
    the brightness-constancy constraint, with weight `alpha` (larger is
    smoother). Gradients are averaged over the two frames.
    """
    one, two = _check_pair(first, second)
    iterations = _positive_int(iterations, "iterations")
    alpha = _positive_float(alpha, "alpha")
    gy1, gx1 = np.gradient(one)
    gy2, gx2 = np.gradient(two)
    ix, iy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    it = two - one
    u = np.zeros(one.shape)
    v = np.zeros(one.shape)
    denom = alpha**2 + ix**2 + iy**2
    for _ in range(iterations):
        ubar = 0.25 * (np.roll(u, 1, 0) + np.roll(u, -1, 0)
                       + np.roll(u, 1, 1) + np.roll(u, -1, 1))
        vbar = 0.25 * (np.roll(v, 1, 0) + np.roll(v, -1, 0)
                       + np.roll(v, 1, 1) + np.roll(v, -1, 1))
        residual = ix * ubar + iy * vbar + it
        u = ubar - ix * residual / denom
        v = vbar - iy * residual / denom
    return np.stack([u, v], axis=2)


def _poly_coeffs(image: np.ndarray, window: int) -> np.ndarray:
    """Least-squares quadratic coefficients `(H, W, 6)` per pixel, basis
    `[1, x, y, x^2, xy, y^2]` over the centred window (x = column)."""
    radius = window // 2
    axis = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    basis = np.stack([np.ones_like(xx, dtype=float), xx.astype(float),
                      yy.astype(float), (xx**2).astype(float),
                      (xx * yy).astype(float),
                      (yy**2).astype(float)], axis=0)
    pinv = np.linalg.pinv(basis.reshape(6, -1).T)  # (6, win*win)
    padded = np.pad(image, radius, mode="edge")
    coeffs = np.zeros(image.shape + (6,))
    tap = 0
    for i in range(window):
        for j in range(window):
            patch = padded[i : i + image.shape[0], j : j + image.shape[1]]
            coeffs += patch[:, :, None] * pinv[:, tap][None, None, :]
            tap += 1
    return coeffs


def farneback(first, second, poly_window: int = 7, avg_window: int = 5,
              iterations: int = 1, ridge: float = 1e-6):
    """Simplified Farneback flow `(H, W, 2)` (see module docstring).

    Polynomial coefficients of both frames give, per pixel,
    `A_avg d = -(b2 - b1) / 2` with `A` the quadratic-form matrix; the
    systems are neighbourhood-averaged before solving. One shot is the
    default: displacements beyond the polynomial window need the pyramid
    this toy omits, and per-iteration updates are clipped to 5 px so
    singular patches (near-singular `A_avg`) cannot explode.
    """
    one, two = _check_pair(first, second)
    poly_window = _check_window(poly_window, "poly_window")
    avg_window = _check_window(avg_window, "avg_window")
    iterations = _positive_int(iterations, "iterations")
    ridge = _positive_float(ridge, "ridge")
    flow = np.zeros(one.shape + (2,))
    for _ in range(iterations):
        warped = warp(two, flow)
        c1 = _poly_coeffs(one, poly_window)
        c2 = _poly_coeffs(warped, poly_window)
        a11 = 0.5 * (c1[:, :, 3] + c2[:, :, 3])
        a22 = 0.5 * (c1[:, :, 5] + c2[:, :, 5])
        a12 = 0.25 * (c1[:, :, 4] + c2[:, :, 4])
        dbx = -0.5 * (c2[:, :, 1] - c1[:, :, 1])
        dby = -0.5 * (c2[:, :, 2] - c1[:, :, 2])
        a11 = _box_mean(a11, avg_window) + ridge
        a22 = _box_mean(a22, avg_window) + ridge
        a12 = _box_mean(a12, avg_window)
        dbx = _box_mean(dbx, avg_window)
        dby = _box_mean(dby, avg_window)
        det = a11 * a22 - a12**2
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        du = (a22 * dbx - a12 * dby) / det
        dv = (-a12 * dbx + a11 * dby) / det
        delta = np.stack([du, dv], axis=2)
        norms = np.linalg.norm(delta, axis=2, keepdims=True)
        delta *= np.minimum(1.0, 5.0 / np.maximum(norms, 1e-12))
        flow = flow + delta
    return flow


class OpticalFlow:
    """Optical flow selected by `variant`, frames `(H, W)` pairs.

    `fit_transform(first, second)` returns `(H, W, 2)` flow with
    components `(u, v)` = (column, row) displacement.
    """

    def __init__(
        self,
        variant: str = "lucas_kanade",
        *,
        window: int = 7,
        levels: int = 3,
        iterations: int = 300,
        alpha: float = 0.1,
        poly_window: int = 7,
        avg_window: int = 5,
        warp_iterations: int = 2,
    ) -> None:
        self.variant = _check_variant(variant)
        self.window = _check_window(window, "window")
        self.levels = _positive_int(levels, "levels")
        self.iterations = _positive_int(iterations, "iterations")
        self.alpha = _positive_float(alpha, "alpha")
        self.poly_window = _check_window(poly_window, "poly_window")
        self.avg_window = _check_window(avg_window, "avg_window")
        self.warp_iterations = _positive_int(warp_iterations, "warp_iterations")

    def fit_transform(self, first, second) -> np.ndarray:
        """Estimate dense flow from frame 1 to frame 2."""
        one, two = _check_pair(first, second)
        if self.variant == "lucas_kanade":
            return lucas_kanade(one, two, self.window)
        if self.variant == "pyramidal_lk":
            return pyramidal_lk(one, two, self.levels, self.window,
                                self.warp_iterations)
        if self.variant == "horn_schunck":
            return horn_schunck(one, two, self.iterations, self.alpha)
        return farneback(one, two, self.poly_window, self.avg_window)


def _smooth_random(rng: np.random.Generator, shape, sigma: float) -> np.ndarray:
    img = rng.random(shape)
    radius = max(1, int(np.ceil(3 * sigma)))
    axis = np.arange(-radius, radius + 1)
    kernel = np.exp(-(axis**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(img, ((radius, radius), (radius, radius)), mode="edge")
    horiz = sum(kernel[k] * padded[radius:-radius, k:k + shape[1]]
                for k in range(kernel.size))
    padded = np.pad(horiz, ((radius, radius), (0, 0)), mode="edge")
    return sum(kernel[k] * padded[k:k + shape[0], :]
               for k in range(kernel.size))


def main() -> None:
    rng = np.random.default_rng(0)
    base = _smooth_random(rng, (80, 80), 2.0)
    base = (base - base.min()) / (base.max() - base.min())
    planted = np.array([2.0, -1.0])  # (u, v)
    frame1 = base[10:58, 10:58]
    frame2 = base[11:59, 8:56]
    interior = np.s_[8:-8, 8:-8]
    target = planted[None, None, :]

    def errors(flow: np.ndarray) -> tuple[float, float]:
        diff = flow[interior] - target
        dist = np.linalg.norm(diff, axis=2)
        return float(np.median(dist)), float(np.mean(dist))

    results = {}
    for variant in VARIANTS:
        flow = OpticalFlow(variant=variant).fit_transform(frame1, frame2)
        assert flow.shape == (48, 48, 2), (variant, flow.shape)
        results[variant] = errors(flow)
    med = {name: val[0] for name, val in results.items()}
    mean = {name: val[1] for name, val in results.items()}
    assert med["lucas_kanade"] < 0.60, med
    assert med["pyramidal_lk"] < 0.40, med
    assert med["horn_schunck"] < 0.60, med
    assert med["farneback"] < 0.50, med

    # Zero motion: every variant must stay (nearly) at rest.
    for variant in VARIANTS:
        flow = OpticalFlow(variant=variant).fit_transform(frame1, frame1)
        rest = float(np.median(np.linalg.norm(flow[interior], axis=2)))
        assert rest < 0.05, (variant, rest)

    refused = 0
    bad_calls = [
        lambda: OpticalFlow(variant="tv_l1"),
        lambda: OpticalFlow(window=6),
        lambda: OpticalFlow(window=0),
        lambda: OpticalFlow(levels=0),
        lambda: OpticalFlow(iterations=0),
        lambda: OpticalFlow(alpha=0.0),
        lambda: OpticalFlow(poly_window=4),
        lambda: OpticalFlow().fit_transform(np.ones((16, 16)), np.ones((15, 16))),
        lambda: OpticalFlow().fit_transform(np.full((16, 16), np.nan),
                                             np.ones((16, 16))),
        lambda: lucas_kanade(frame1, frame2, window=8),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print("  planted flow               (2.00, -1.00)")
    for variant in VARIANTS:
        print(f"  {variant:15s} median err {med[variant]:.4f} px"
              f"  mean err {mean[variant]:.4f} px")
    print(f"  malformed calls refused    {refused}/{len(bad_calls)}")
    print("optical_flow demo passed")


if __name__ == "__main__":
    main()
