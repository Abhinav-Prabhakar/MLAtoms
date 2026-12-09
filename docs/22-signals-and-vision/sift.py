"""SIFT — DoG keypoints, orientation assignment and 128-d descriptors.

Chapter:   22-signals-and-vision
Companion: sift.md
Tier 3 · 4 variants: dog, keypoint, orientation, descriptor

Faithful core at toy scale: a Gaussian/DoG pyramid, 3x3x3 extrema with
contrast and edge-ratio rejection, gradient-histogram orientations, and
the 4x4x8 descriptor with Lowe's normalise-clamp-renormalise steps.
Simplifications, stated plainly: no subpixel extremum localisation, a
single orientation per keypoint (no secondary peaks), and
nearest-neighbour descriptor sampling instead of trilinear interpolation.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("dog", "keypoint", "orientation", "descriptor")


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
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError("image must be at least 16x16")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must be finite")
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError("image values must lie in [0, 1]")
    return arr


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur, edge replication, radius `ceil(3*sigma)`."""
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError("sigma must be positive")
    radius = max(1, int(np.ceil(3.0 * sigma)))
    axis = np.arange(-radius, radius + 1)
    kernel = np.exp(-(axis**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    padded_x = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    horiz = sum(kernel[k] * padded_x[:, k : k + image.shape[1]]
                for k in range(kernel.size))
    padded_y = np.pad(horiz, ((radius, radius), (0, 0)), mode="edge")
    return sum(kernel[k] * padded_y[k : k + image.shape[0], :]
               for k in range(kernel.size))


def _pyramid(image: np.ndarray, n_octaves: int, scales: int, sigma0: float):
    """Gaussian and DoG pyramids: lists per octave of `(H, W, L)` arrays."""
    ratio = 2.0 ** (1.0 / scales)
    gaussians, dogs = [], []
    current = image
    for _oct in range(n_octaves):
        layers = [gaussian_blur(current, sigma0)]
        for level in range(1, scales + 3):
            sigma_incr = sigma0 * ratio**level * np.sqrt(1.0 - ratio**-2)
            layers.append(gaussian_blur(layers[-1], sigma_incr))
        stacked = np.stack(layers, axis=2)
        gaussians.append(stacked)
        dogs.append(np.diff(stacked, axis=2))
        current = stacked[::2, ::2, scales]
        if min(current.shape[:2]) < 16:
            break
    return gaussians, dogs


def detect_keypoints(dogs, scales: int, sigma0: float,
                     contrast: float, edge_ratio: float = 10.0):
    """3x3x3 DoG extrema. Returns `(locs (K, 5), responses (K,))` with
    locs columns `[row, col, sigma, octave, layer]` in input coordinates."""
    locs, responses = [], []
    ratio_limit = (edge_ratio + 1.0) ** 2 / edge_ratio
    for octave, dog in enumerate(dogs):
        factor = 2.0**octave
        ratio = 2.0 ** (1.0 / scales)
        for layer in range(1, dog.shape[2] - 1):
            centre = dog[1:-1, 1:-1, layer]
            is_max = np.ones(centre.shape, dtype=bool)
            is_min = np.ones(centre.shape, dtype=bool)
            height, width = centre.shape
            for dl in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dl == 0 and dy == 0 and dx == 0:
                            continue
                        window = dog[1 + dy : 1 + dy + height,
                                     1 + dx : 1 + dx + width, layer + dl]
                        is_max &= centre >= window
                        is_min &= centre <= window
            extremum = (is_max | is_min) & (np.abs(centre) > contrast)
            rows, cols = np.where(extremum)
            for r, c in zip(rows, cols, strict=True):
                rr, cc = int(r) + 1, int(c) + 1
                patch = dog[rr - 1 : rr + 2, cc - 1 : cc + 2, layer]
                dxx = patch[1, 0] + patch[1, 2] - 2.0 * patch[1, 1]
                dyy = patch[0, 1] + patch[2, 1] - 2.0 * patch[1, 1]
                dxy = (patch[0, 0] - patch[0, 2] - patch[2, 0]
                       + patch[2, 2]) / 4.0
                det = dxx * dyy - dxy**2
                if det <= 0.0:
                    continue
                if (dxx + dyy) ** 2 / det >= ratio_limit:
                    continue
                sigma = sigma0 * (ratio**layer) * factor
                locs.append([rr * factor, cc * factor, sigma,
                             float(octave), float(layer)])
                responses.append(abs(float(centre[r, c])))
    if not locs:
        return np.zeros((0, 5)), np.zeros(0)
    return np.array(locs), np.array(responses)


def _gradients(layer: np.ndarray):
    gy, gx = np.gradient(layer)
    return np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx)) % 360.0


def assign_orientation(magnitude, angle, row: int, col: int,
                       scale: float) -> float:
    """Dominant gradient orientation (degrees, `[0, 360)`) near a point.

    `magnitude`/`angle` are `(H, W,)` in that layer's coordinates; the
    window radius is `round(4.5 * scale)` and votes are Gaussian-weighted
    (`sigma = 1.5 * scale`) into 36 bins with parabolic peak interpolation.
    """
    mag = np.asarray(magnitude, dtype=float)
    ang = np.asarray(angle, dtype=float)
    if mag.ndim != 2 or ang.shape != mag.shape:
        raise ValueError("magnitude and angle must be 2-D with equal shape")
    row, col = int(row), int(col)
    if not (0 <= row < mag.shape[0] and 0 <= col < mag.shape[1]):
        raise ValueError("keypoint lies outside the image")
    scale = _positive_float(scale, "scale")
    radius = max(1, int(round(4.5 * scale)))
    r0, r1 = max(0, row - radius), min(mag.shape[0], row + radius + 1)
    c0, c1 = max(0, col - radius), min(mag.shape[1], col + radius + 1)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    weights = mag[r0:r1, c0:c1] * np.exp(
        -(((xx - col) ** 2 + (yy - row) ** 2) / (2.0 * (1.5 * scale) ** 2)))
    bins = np.minimum((ang[r0:r1, c0:c1] / 10.0).astype(int), 35)
    hist = np.bincount(bins.ravel(), weights=weights.ravel(), minlength=36)
    for _ in range(2):
        hist = 0.25 * np.roll(hist, 1) + 0.5 * hist + 0.25 * np.roll(hist, -1)
    peak = int(np.argmax(hist))
    left, centre_v, right = hist[peak - 1], hist[peak], hist[(peak + 1) % 36]
    denom = left - 2.0 * centre_v + right
    shift = 0.5 * (left - right) / denom if denom != 0.0 else 0.0
    shift = float(np.clip(shift, -1.0, 1.0))
    return float(((peak + shift) * 10.0 + 5.0) % 360.0)


def descriptor_at(magnitude, angle, row: float, col: float, sigma: float,
                  orientation: float) -> np.ndarray:
    """128-d SIFT descriptor at one keypoint. `row`/`col`/`sigma` are in
    the supplied layer's coordinates; sampling is nearest-neighbour."""
    mag = np.asarray(magnitude, dtype=float)
    ang = np.asarray(angle, dtype=float)
    if mag.ndim != 2 or ang.shape != mag.shape:
        raise ValueError("magnitude and angle must be 2-D with equal shape")
    step = max(1.0, float(sigma))
    theta = np.radians(float(orientation))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    vector = np.zeros(128)
    for dy in range(-8, 8):
        for dx in range(-8, 8):
            # Rotated-frame offsets (dx along gradient axis, dy across).
            off_col = (dx * cos_t - dy * sin_t) * step
            off_row = (dx * sin_t + dy * cos_t) * step
            sample_r = int(round(row + off_row))
            sample_c = int(round(col + off_col))
            if not (0 <= sample_r < mag.shape[0]
                    and 0 <= sample_c < mag.shape[1]):
                continue
            cell_x = min(3, max(0, (dx + 8) // 4))
            cell_y = min(3, max(0, (dy + 8) // 4))
            rel = (float(ang[sample_r, sample_c]) - float(orientation)) % 360.0
            bin_index = min(7, int(rel // 45.0))
            weight = float(mag[sample_r, sample_c]) * np.exp(
                -(dx * dx + dy * dy) / (2.0 * 8.0**2))
            vector[(cell_y * 4 + cell_x) * 8 + bin_index] += weight
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    vector = np.minimum(vector / norm, 0.2)
    return vector / np.linalg.norm(vector)


class SIFT:
    """SIFT pipeline selected by `variant`, input `(H, W)` in `[0, 1]`.

    `dog` returns the list of per-octave DoG stacks `(H_o, W_o, L)`;
    `keypoint` returns locs `(K, 5)`; `orientation` returns `(K, 6)` with
    the angle appended; `descriptor` returns `(K, 128)`. Fitted attributes
    `keypoints_`, `oriented_` and `responses_` hold the shared stages.
    """

    def __init__(
        self,
        variant: str = "descriptor",
        *,
        n_octaves: int = 3,
        scales_per_octave: int = 3,
        sigma: float = 1.6,
        contrast_threshold: float = 0.01,
        edge_ratio: float = 10.0,
    ) -> None:
        self.variant = _check_variant(variant)
        self.n_octaves = _positive_int(n_octaves, "n_octaves")
        self.scales_per_octave = _positive_int(scales_per_octave,
                                               "scales_per_octave")
        if self.scales_per_octave < 2:
            raise ValueError("scales_per_octave must be at least 2")
        self.sigma = _positive_float(sigma, "sigma")
        self.contrast_threshold = _positive_float(contrast_threshold,
                                                  "contrast_threshold")
        self.edge_ratio = _positive_float(edge_ratio, "edge_ratio")
        self.keypoints_: np.ndarray | None = None
        self.oriented_: np.ndarray | None = None
        self.responses_: np.ndarray | None = None

    def _layers(self, image):
        arr = _check_image(image)
        return _pyramid(arr, self.n_octaves, self.scales_per_octave, self.sigma)

    def _detect(self, dogs):
        locs, resp = detect_keypoints(
            dogs, self.scales_per_octave, self.sigma,
            self.contrast_threshold, self.edge_ratio)
        self.keypoints_, self.responses_ = locs, resp
        return locs

    def _orient(self, gaussians, locs):
        angles = np.zeros(locs.shape[0])
        for k, loc in enumerate(locs):
            octave, layer = int(loc[3]), int(loc[4])
            factor = 2.0**octave
            mag, ang = _gradients(gaussians[octave][:, :, layer])
            angles[k] = assign_orientation(
                mag, ang, int(round(loc[0] / factor)),
                int(round(loc[1] / factor)), loc[2] / factor)
        self.oriented_ = (np.column_stack([locs, angles])
                          if locs.size else np.zeros((0, 6)))
        return self.oriented_

    def transform(self, image):
        """Run the selected SIFT stage on grayscale `image`."""
        gaussians, dogs = self._layers(image)
        if self.variant == "dog":
            return dogs
        locs = self._detect(dogs)
        if self.variant == "keypoint":
            return locs
        oriented = self._orient(gaussians, locs)
        if self.variant == "orientation":
            return oriented
        descriptors = np.zeros((oriented.shape[0], 128))
        for k, loc in enumerate(oriented):
            octave, layer = int(loc[3]), int(loc[4])
            factor = 2.0**octave
            mag, ang = _gradients(gaussians[octave][:, :, layer])
            descriptors[k] = descriptor_at(
                mag, ang, loc[0] / factor, loc[1] / factor,
                loc[2] / factor, loc[5])
        return descriptors


def main() -> None:
    rng = np.random.default_rng(0)
    base = gaussian_blur(rng.random((140, 140)), 2.0)
    base = (base - base.min()) / (base.max() - base.min())
    image = base[20:116, 20:116]

    dogs = SIFT(variant="dog").transform(image)
    assert dogs[0].shape == (96, 96, 5), dogs[0].shape
    assert dogs[1].shape == (48, 48, 5)

    sift = SIFT(variant="descriptor")
    descriptors = sift.transform(image)
    oriented = sift.oriented_
    assert oriented is not None and oriented.shape[0] > 0
    assert descriptors.shape == (oriented.shape[0], 128)
    norms = np.linalg.norm(descriptors, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-9), norms
    locs = SIFT(variant="keypoint").transform(image)
    assert np.array_equal(locs, oriented[:, :5])
    oriented_direct = SIFT(variant="orientation").transform(image)
    assert np.array_equal(oriented_direct, oriented)

    # Orientation assignment on a field of constant 30-degree gradients.
    mag = np.ones((31, 31))
    ang = np.full((31, 31), 30.0)
    angle = assign_orientation(mag, ang, 15, 15, 2.0)
    assert abs(angle - 35.0) < 1e-9, angle

    # Translation: the same crop shifted by (dy, dx) = (5, 7) must give
    # matching octave-0 keypoints with (near-)identical descriptors.
    shifted = base[15:111, 13:109]
    second = SIFT(variant="descriptor")
    desc2 = second.transform(shifted)
    ori2 = second.oriented_
    index2 = {(round(float(r[0])), round(float(r[1])), int(r[4])): k
              for k, r in enumerate(ori2) if r[3] == 0}
    distances = []
    for k, loc in enumerate(oriented):
        if loc[3] != 0:
            continue
        key = (int(round(loc[0])) + 5, int(round(loc[1])) + 7, int(loc[4]))
        if key in index2 and 30 < loc[0] < 60 and 30 < loc[1] < 60:
            other = desc2[index2[key]]
            distances.append(float(np.linalg.norm(descriptors[k] - other)))
    assert len(distances) >= 1, "no translated keypoint pair matched"
    max_dist = max(distances)
    assert max_dist < 1e-3, max_dist

    refused = 0
    bad_calls = [
        lambda: SIFT(variant="orb"),
        lambda: SIFT(n_octaves=0),
        lambda: SIFT(scales_per_octave=1),
        lambda: SIFT(sigma=0.0),
        lambda: SIFT(contrast_threshold=0.0),
        lambda: SIFT().transform(np.ones((8, 8))),
        lambda: SIFT().transform(np.full((32, 32), 2.0)),
        lambda: SIFT().transform(np.ones((32, 32, 3))),
        lambda: assign_orientation(np.ones((5, 5)), np.zeros((5, 5)), 9, 0, 1.0),
        lambda: descriptor_at(np.ones((5,)), np.zeros((5,)), 0, 0, 1.0, 0.0),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print(f"  dog stack shapes           {[d.shape for d in dogs]}")
    print(f"  keypoints found            {oriented.shape[0]}")
    print("  descriptor norms (nonzero) 1.000000000")
    print(f"  synthetic orientation      {angle:.1f} deg (field at 30 deg)")
    print(f"  translated pairs matched   {len(distances)}")
    print(f"  max descriptor distance    {max_dist:.2e} (tol 1e-3)")
    print(f"  malformed calls refused    {refused}/{len(bad_calls)}")
    print("sift demo passed")


if __name__ == "__main__":
    main()
