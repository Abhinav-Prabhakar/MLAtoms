"""Edge detection — Sobel, Prewitt, Scharr, Canny, Laplacian and NMS.

Chapter:   22-signals-and-vision
Companion: edge_detection.md
Tier 2 · 6 variants: sobel, prewitt, scharr, canny, laplacian, nms
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("sobel", "prewitt", "scharr", "canny", "laplacian", "nms")
GRADIENTS = ("sobel", "prewitt", "scharr")

# Raw (unnormalised) derivative kernels, x-direction shown via transpose.
_KERNELS = {
    "sobel": np.array([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]),
    "prewitt": np.array([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]]),
    "scharr": np.array([[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]]),
}
_LAPLACIAN = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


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


def _check_image(image) -> np.ndarray:
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {arr.shape}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError("image must be at least 3x3")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must be finite")
    return arr


def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """True convolution with edge replication."""
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(image, ((ry, ry), (rx, rx)), mode="edge")
    flipped = kernel[::-1, ::-1]
    out = np.zeros_like(image)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out += flipped[i, j] * padded[i : i + image.shape[0],
                                          j : j + image.shape[1]]
    return out


def gradients(image, variant: str = "sobel") -> tuple[np.ndarray, np.ndarray]:
    """Gradient components `(gx, gy)` with the named raw kernel.

    `gx` responds positively to a dark-to-light step left-to-right with
    the correlation convention used here (kernel applied as written,
    flipped by the convolution); signs follow the kernels above.
    """
    if variant not in GRADIENTS:
        raise ValueError(f"variant must be one of {GRADIENTS}, got {variant!r}")
    arr = _check_image(image)
    kx = _KERNELS[variant]
    return _convolve(arr, kx), _convolve(arr, kx.T)


def magnitude_angle(image, variant: str = "sobel"):
    """`(magnitude, angle_degrees)`; angle folded to `[0, 180)`."""
    gx, gy = gradients(image, variant)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    return magnitude, angle


def non_max_suppression(magnitude, angle) -> np.ndarray:
    """Thin a magnitude map along the gradient direction.

    `magnitude` and `angle` are `(H, W,)`; angle is in degrees and is
    quantised to the 4 sectors 0/45/90/135. A pixel survives only if it
    is at least both neighbours along its sector direction. Returns the
    suppressed magnitude, borders zeroed.
    """
    mag = np.asarray(magnitude, dtype=float)
    ang = np.asarray(angle, dtype=float)
    if mag.ndim != 2 or ang.shape != mag.shape:
        raise ValueError("magnitude and angle must be 2-D with equal shape")
    if mag.shape[0] < 3 or mag.shape[1] < 3:
        raise ValueError("magnitude must be at least 3x3")
    if not (np.all(np.isfinite(mag)) and np.all(np.isfinite(ang))):
        raise ValueError("magnitude and angle must be finite")
    sector = (np.floor((ang % 180.0) / 45.0 + 0.5).astype(int)) % 4
    centre = mag[1:-1, 1:-1]
    sec = sector[1:-1, 1:-1]
    neighbours = {
        0: (mag[1:-1, :-2], mag[1:-1, 2:]),
        1: (mag[:-2, 2:], mag[2:, :-2]),
        2: (mag[:-2, 1:-1], mag[2:, 1:-1]),
        3: (mag[:-2, :-2], mag[2:, 2:]),
    }
    keep = np.zeros(centre.shape, dtype=bool)
    for direction, (first, second) in neighbours.items():
        keep |= (sec == direction) & (centre >= first) & (centre >= second)
    out = np.zeros_like(mag)
    out[1:-1, 1:-1] = np.where(keep, centre, 0.0)
    return out


def hysteresis(magnitude, low: float, high: float) -> np.ndarray:
    """Canny hysteresis: pixels at/above `high` are seeds, pixels at/above
    `low` survive only when 8-connected to a seed through such pixels.
    Returns a float 0/1 mask."""
    mag = np.asarray(magnitude, dtype=float)
    if mag.ndim != 2:
        raise ValueError(f"magnitude must be 2-D, got shape {mag.shape}")
    if not np.all(np.isfinite(mag)):
        raise ValueError("magnitude must be finite")
    low = _positive_float(low, "low")
    high = _positive_float(high, "high")
    if high < low:
        raise ValueError("high must be at least low")
    strong = mag >= high
    weak = (mag >= low) & ~strong
    keep = strong.copy()
    stack = [tuple(p) for p in np.argwhere(strong)]
    rows, cols = mag.shape
    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and weak[nr, nc] \
                        and not keep[nr, nc]:
                    keep[nr, nc] = True
                    stack.append((nr, nc))
    return keep.astype(float)


def gaussian_blur(image, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge replication."""
    arr = _check_image(image)
    sigma = _positive_float(sigma, "sigma")
    radius = max(1, int(np.ceil(3.0 * sigma)))
    axis = np.arange(-radius, radius + 1)
    kernel = np.exp(-(axis**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    wide = _convolve(arr, kernel.reshape(1, -1))
    return _convolve(wide, kernel.reshape(-1, 1))


def laplacian(image) -> np.ndarray:
    """Signed 4-neighbour Laplacian response `(H, W,)`."""
    return _convolve(_check_image(image), _LAPLACIAN)


def canny(image, low: float = 0.1, high: float = 0.3,
          sigma: float = 1.0) -> np.ndarray:
    """Full Canny detector: blur, Sobel gradients, NMS, hysteresis.
    Returns a float 0/1 edge map."""
    arr = _check_image(image)
    blurred = gaussian_blur(arr, sigma)
    mag, ang = magnitude_angle(blurred, "sobel")
    thinned = non_max_suppression(mag, ang)
    return hysteresis(thinned, low, high)


class EdgeDetection:
    """Edge operator selected by `variant`, input grayscale `(H, W)`.

    `sobel`/`prewitt`/`scharr` return gradient magnitude; `laplacian`
    returns the signed Laplacian; `nms` returns Sobel magnitude after
    non-maximum suppression; `canny` returns a 0/1 edge map.
    """

    def __init__(
        self,
        variant: str = "sobel",
        *,
        low: float = 0.1,
        high: float = 0.3,
        sigma: float = 1.0,
    ) -> None:
        self.variant = _check_variant(variant)
        self.low = _positive_float(low, "low")
        self.high = _positive_float(high, "high")
        if self.high < self.low:
            raise ValueError("high must be at least low")
        self.sigma = _positive_float(sigma, "sigma")

    def transform(self, image) -> np.ndarray:
        """Apply the selected operator to grayscale `image`."""
        arr = _check_image(image)
        if self.variant in GRADIENTS:
            return magnitude_angle(arr, self.variant)[0]
        if self.variant == "laplacian":
            return laplacian(arr)
        if self.variant == "nms":
            mag, ang = magnitude_angle(arr, "sobel")
            return non_max_suppression(mag, ang)
        return canny(arr, self.low, self.high, self.sigma)


def _connected_components(mask: np.ndarray) -> int:
    """Number of 8-connected components in a boolean 0/1 array (demo)."""
    seen = np.zeros(mask.shape, dtype=bool)
    count = 0
    rows, cols = mask.shape
    for r in range(rows):
        for c in range(cols):
            if mask[r, c] and not seen[r, c]:
                count += 1
                stack = [(r, c)]
                seen[r, c] = True
                while stack:
                    cr, cc = stack.pop()
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < rows and 0 <= nc < cols \
                                    and mask[nr, nc] and not seen[nr, nc]:
                                seen[nr, nc] = True
                                stack.append((nr, nc))
    return count


def main() -> None:
    size = 32
    step = np.zeros((size, size))
    step[:, 16:] = 1.0

    peaks = {}
    for name in GRADIENTS:
        mag = EdgeDetection(variant=name).transform(step)
        col = int(np.argmax(mag[size // 2]))
        peaks[name] = col
        assert col in (15, 16), (name, col)
        assert mag[:, 2].max() == 0.0, name
    lap = EdgeDetection(variant="laplacian").transform(step)
    lap_row = np.abs(lap[size // 2])
    assert int(np.argmax(lap_row)) in (15, 16)
    assert lap_row[15] > 0.5 and lap_row[16] > 0.5
    assert lap[size // 2, 15] * lap[size // 2, 16] < 0.0  # zero crossing

    nms = EdgeDetection(variant="nms").transform(step)
    assert np.count_nonzero(nms[size // 2]) <= 2

    edges = EdgeDetection(variant="canny", low=0.2, high=0.5).transform(step)
    edge_cols = np.where(edges.sum(axis=0) > 0)[0]
    assert len(edge_cols) >= 1 and np.all(np.abs(edge_cols - 15.5) <= 1.5), edge_cols
    components = _connected_components(edges > 0)
    assert components == 1, components

    # Hysteresis invariant: a weak bridge to a strong pixel survives,
    # an isolated weak pixel does not.
    probe = np.zeros((7, 7))
    probe[3, 3] = 10.0
    probe[3, 4] = 2.0
    probe[3, 5] = 2.0
    probe[0, 0] = 2.0
    kept = hysteresis(probe, low=1.0, high=5.0)
    assert kept[3, 5] == 1.0 and kept[0, 0] == 0.0

    # Crafted NMS ridge: centre column wins along angle 0.
    ridge = np.full((5, 5), 3.0)
    ridge[:, 2] = 9.0
    ridge[0, :] = ridge[-1, :] = 0.0
    ridge[:, 0] = ridge[:, -1] = 0.0
    thinned = non_max_suppression(ridge, np.zeros((5, 5)))
    assert thinned[2, 2] == 9.0 and thinned[2, 1] == 0.0

    refused = 0
    bad_calls = [
        lambda: EdgeDetection(variant="roberts"),
        lambda: EdgeDetection(low=0.0),
        lambda: EdgeDetection(low=0.5, high=0.2),
        lambda: EdgeDetection(sigma=0.0),
        lambda: EdgeDetection().transform(np.ones((4,))),
        lambda: EdgeDetection().transform(np.full((8, 8), np.nan)),
        lambda: hysteresis(np.ones((4, 4)), low=2.0, high=1.0),
        lambda: non_max_suppression(np.ones((5, 5)), np.zeros((4, 4))),
        lambda: gradients(np.ones((8, 8)), "canny"),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    sobel_mag = float(np.max(EdgeDetection(variant="sobel").transform(step)))
    print(f"  sobel/prewitt/scharr peak cols {peaks['sobel']} / "
          f"{peaks['prewitt']} / {peaks['scharr']} (edge at 15.5)")
    print(f"  sobel peak magnitude         {sobel_mag:.1f}")
    print("  laplacian zero crossing      between cols 15 and 16")
    print(f"  canny edge cols              {edge_cols.tolist()}")
    print(f"  canny components             {components}")
    print(f"  malformed calls refused      {refused}/{len(bad_calls)}")
    print("edge_detection demo passed")


if __name__ == "__main__":
    main()
