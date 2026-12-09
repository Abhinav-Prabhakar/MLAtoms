"""Image descriptors — HOG, LBP, Gabor, colour histograms and Haralick.

Chapter:   22-signals-and-vision
Companion: image_features.md
Tier 2 · 5 variants: hog, lbp, gabor, color_hist, haralick
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("hog", "lbp", "gabor", "color_hist", "haralick")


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


def _check_gray(image) -> np.ndarray:
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError("image must be at least 3x3")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must be finite")
    return arr


def _check_unit_gray(image) -> np.ndarray:
    arr = _check_gray(image)
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError("grayscale image values must lie in [0, 1]")
    return arr


def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """True convolution with edge replication padding."""
    radius_y, radius_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(image, ((radius_y, radius_y), (radius_x, radius_x)), mode="edge")
    flipped = kernel[::-1, ::-1]
    out = np.zeros_like(image)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out += flipped[i, j] * padded[i : i + image.shape[0],
                                          j : j + image.shape[1]]
    return out


def hog(image, cell_size: int = 8, n_bins: int = 9,
        block_cells: tuple[int, int] = (2, 2)) -> np.ndarray:
    """Histogram of oriented gradients for a `(H, W)` image in `[0, 1]`.

    Cells of `cell_size` pixels vote by gradient magnitude into `n_bins`
    unsigned orientation bins on `[0, 180)`. Each `block_cells` block is
    L2-normalised with an epsilon floor, blocks stride by one cell.
    Dimensions must be divisible by `cell_size`.
    """
    arr = _check_unit_gray(image)
    cell_size = _positive_int(cell_size, "cell_size")
    n_bins = _positive_int(n_bins, "n_bins")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if arr.shape[0] % cell_size or arr.shape[1] % cell_size:
        raise ValueError("image dimensions must be divisible by cell_size")
    gy, gx = np.gradient(arr)
    magnitude = np.hypot(gx, gy)
    angle = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    rows, cols = arr.shape[0] // cell_size, arr.shape[1] // cell_size
    cells = np.zeros((rows, cols, n_bins))
    bin_index = np.minimum((angle / 180.0 * n_bins).astype(int), n_bins - 1)
    for r in range(rows):
        for c in range(cols):
            block_mag = magnitude[r * cell_size:(r + 1) * cell_size,
                                  c * cell_size:(c + 1) * cell_size]
            block_bin = bin_index[r * cell_size:(r + 1) * cell_size,
                                  c * cell_size:(c + 1) * cell_size]
            cells[r, c] = np.bincount(block_bin.ravel(),
                                      weights=block_mag.ravel(),
                                      minlength=n_bins)
    bh, bw = block_cells
    if bh < 1 or bw < 1 or bh > rows or bw > cols:
        raise ValueError("block_cells must fit inside the cell grid")
    features = []
    for r in range(rows - bh + 1):
        for c in range(cols - bw + 1):
            vec = cells[r : r + bh, c : c + bw].ravel()
            features.append(vec / np.sqrt(float(np.sum(vec**2)) + 1e-12))
    return np.concatenate(features) if features else np.zeros(0)


def lbp(image) -> np.ndarray:
    """Uniform local binary patterns. Returns a normalised `(10,)` histogram:
    bins 0..8 count uniform codes by popcount, bin 9 the rest."""
    arr = _check_gray(image)
    centre = arr[1:-1, 1:-1]
    neighbours = [
        arr[:-2, :-2], arr[:-2, 1:-1], arr[:-2, 2:],
        arr[1:-1, 2:], arr[2:, 2:], arr[2:, 1:-1],
        arr[2:, :-2], arr[1:-1, :-2],
    ]
    codes = np.zeros(centre.shape, dtype=int)
    bits = []
    for pos, neighbour in enumerate(neighbours):
        bit = (neighbour >= centre).astype(int)
        bits.append(bit)
        codes += bit * (1 << pos)
    bits_arr = np.stack(bits, axis=0)
    transitions = np.sum(bits_arr != np.roll(bits_arr, 1, axis=0), axis=0)
    popcount = np.sum(bits_arr, axis=0)
    bins = np.where(transitions <= 2, popcount, 9)
    hist = np.bincount(bins.ravel(), minlength=10).astype(float)
    return hist / hist.sum()


def gabor_kernel(size: int, frequency: float, theta: float,
                 sigma: float | None = None, gamma: float = 0.5) -> np.ndarray:
    """Complex Gabor kernel `(size, size,)`; `frequency` is in cycles/pixel
    along the rotated x' axis, `theta` its orientation in radians."""
    size = _positive_int(size, "size")
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be odd and at least 3")
    if not np.isfinite(float(frequency)) or float(frequency) <= 0.0:
        raise ValueError("frequency must be positive")
    if not np.isfinite(float(theta)):
        raise ValueError("theta must be finite")
    sigma = size / 6.0 if sigma is None else float(sigma)
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError("sigma must be positive")
    axis = np.arange(size) - size // 2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    xp = xx * np.cos(theta) + yy * np.sin(theta)
    yp = -xx * np.sin(theta) + yy * np.cos(theta)
    envelope = np.exp(-(xp**2 + (gamma * yp) ** 2) / (2.0 * sigma**2))
    carrier = np.exp(2j * np.pi * float(frequency) * xp)
    return envelope * carrier


def gabor_features(image, frequencies=(0.08, 0.16, 0.24),
                   orientations=(0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
                   size: int = 15) -> np.ndarray:
    """Mean Gabor magnitude per filter for `(H, W)` in `[0, 1]`.

    Returns `(len(frequencies) * len(orientations),)`, frequency-major.
    """
    arr = _check_unit_gray(image)
    freqs = np.asarray(frequencies, dtype=float)
    angs = np.asarray(orientations, dtype=float)
    if freqs.ndim != 1 or freqs.size == 0 or np.any(freqs <= 0):
        raise ValueError("frequencies must be a positive non-empty sequence")
    if angs.ndim != 1 or angs.size == 0 or not np.all(np.isfinite(angs)):
        raise ValueError("orientations must be finite and non-empty")
    out = []
    for freq in freqs:
        for theta in angs:
            kernel = gabor_kernel(size, float(freq), float(theta))
            real = _convolve(arr, kernel.real)
            imag = _convolve(arr, kernel.imag)
            out.append(float(np.mean(np.hypot(real, imag))))
    return np.array(out)


def color_hist(image, n_bins: int = 8) -> np.ndarray:
    """Per-channel colour histogram for `(H, W, 3)` in `[0, 1]`.

    Returns `(3 * n_bins,)`: each channel's normalised marginal histogram,
    concatenated in R, G, B order."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("image must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must be finite")
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError("image values must lie in [0, 1]")
    n_bins = _positive_int(n_bins, "n_bins")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    parts = []
    for channel in range(3):
        idx = np.minimum((arr[:, :, channel] * n_bins).astype(int), n_bins - 1)
        hist = np.bincount(idx.ravel(), minlength=n_bins).astype(float)
        parts.append(hist / hist.sum())
    return np.concatenate(parts)


def _glcm(image: np.ndarray, levels: int) -> np.ndarray:
    """Averaged symmetric GLCM `(levels, levels,)` at distance 1."""
    quantised = np.minimum((image * levels).astype(int), levels - 1)
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]
    total = np.zeros((levels, levels))
    height, width = quantised.shape
    for dy, dx in offsets:
        r0, r1 = max(0, -dy), min(height, height - dy)
        c0, c1 = max(0, -dx), min(width, width - dx)
        first = quantised[r0:r1, c0:c1]
        second = quantised[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
        pairs = first.size
        if pairs == 0:
            continue
        counts = np.bincount(
            (first * levels + second).ravel(), minlength=levels * levels
        ).reshape(levels, levels).astype(float)
        total += (counts + counts.T) / (2.0 * pairs)
    return total / len(offsets)


def haralick(image, levels: int = 16) -> np.ndarray:
    """Six Haralick features of the averaged GLCM: contrast, correlation,
    energy, homogeneity, entropy, dissimilarity. Returns `(6,)`."""
    arr = _check_unit_gray(image)
    levels = _positive_int(levels, "levels")
    if levels < 2:
        raise ValueError("levels must be at least 2")
    glcm = _glcm(arr, levels)
    idx = np.arange(levels)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    contrast = float(np.sum(((ii - jj) ** 2) * glcm))
    dissimilarity = float(np.sum(np.abs(ii - jj) * glcm))
    energy = float(np.sqrt(np.sum(glcm**2)))
    homogeneity = float(np.sum(glcm / (1.0 + (ii - jj) ** 2)))
    nonzero = glcm[glcm > 0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    marginal_i = glcm.sum(axis=1)
    marginal_j = glcm.sum(axis=0)
    mu_i = float(np.sum(idx * marginal_i))
    mu_j = float(np.sum(idx * marginal_j))
    var_i = float(np.sum(((idx - mu_i) ** 2) * marginal_i))
    var_j = float(np.sum(((idx - mu_j) ** 2) * marginal_j))
    cov = float(np.sum((ii - mu_i) * (jj - mu_j) * glcm))
    denom = np.sqrt(var_i * var_j)
    correlation = cov / denom if denom > 0 else 0.0
    return np.array([contrast, correlation, energy, homogeneity,
                     entropy, dissimilarity])


class ImageFeatures:
    """Image descriptor selected by `variant`.

    `hog`/`lbp`/`gabor`/`haralick` take grayscale `(H, W)` in `[0, 1]`;
    `color_hist` takes `(H, W, 3)` in `[0, 1]`. Outputs: HOG a flat
    vector, LBP `(10,)`, Gabor `(n_freq * n_ang,)`, colour hist
    `(3 * n_bins,)`, Haralick `(6,)`.
    """

    def __init__(
        self,
        variant: str = "hog",
        *,
        cell_size: int = 8,
        n_bins: int = 9,
        block_cells: tuple[int, int] = (2, 2),
        gabor_size: int = 15,
        color_bins: int = 8,
        glcm_levels: int = 16,
    ) -> None:
        self.variant = _check_variant(variant)
        self.cell_size = _positive_int(cell_size, "cell_size")
        self.n_bins = _positive_int(n_bins, "n_bins")
        if len(block_cells) != 2:
            raise ValueError("block_cells must hold two integers")
        self.block_cells = (
            _positive_int(block_cells[0], "block_cells[0]"),
            _positive_int(block_cells[1], "block_cells[1]"),
        )
        self.gabor_size = _positive_int(gabor_size, "gabor_size")
        self.color_bins = _positive_int(color_bins, "color_bins")
        self.glcm_levels = _positive_int(glcm_levels, "glcm_levels")

    def transform(self, image) -> np.ndarray:
        """Compute the selected descriptor for one image."""
        if self.variant == "hog":
            return hog(image, self.cell_size, self.n_bins, self.block_cells)
        if self.variant == "lbp":
            return lbp(image)
        if self.variant == "gabor":
            return gabor_features(image, size=self.gabor_size)
        if self.variant == "color_hist":
            return color_hist(image, self.color_bins)
        return haralick(image, self.glcm_levels)


def main() -> None:
    size = 32
    yy, xx = np.mgrid[0:size, 0:size]
    vertical = (xx >= 16).astype(float)
    horizontal = (yy >= 16).astype(float)
    stripes_x = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx / 8.0)
    stripes_y = 0.5 + 0.5 * np.sin(2.0 * np.pi * yy / 8.0)

    hog_v = ImageFeatures(variant="hog").transform(vertical)
    hog_h = ImageFeatures(variant="hog").transform(horizontal)
    assert hog_v.ndim == 1 and hog_v.size > 0
    # Reshape the middle block (2x2 cells x 9 bins) and read its peak bin.
    nblocks = 3
    peak_v = int(np.argmax(hog_v.reshape(nblocks, nblocks, -1)[1, 1]
                           .reshape(4, 9).sum(axis=0)))
    peak_h = int(np.argmax(hog_h.reshape(nblocks, nblocks, -1)[1, 1]
                           .reshape(4, 9).sum(axis=0)))
    assert peak_v in (0, 8), peak_v
    assert peak_h == 4, peak_h

    lbp_const = ImageFeatures(variant="lbp").transform(np.full((16, 16), 0.5))
    assert abs(float(lbp_const.sum()) - 1.0) < 1e-12
    assert lbp_const[8] == 1.0, lbp_const
    lbp_rand = ImageFeatures(variant="lbp").transform(
        np.random.default_rng(1).random((16, 16)))
    assert abs(float(lbp_rand.sum()) - 1.0) < 1e-12

    gab = ImageFeatures(variant="gabor").transform(stripes_x)
    gab_y = ImageFeatures(variant="gabor").transform(stripes_y)
    assert gab.shape == (12,)
    ang_x = int(np.argmax(gab.reshape(3, 4), axis=1).mean())
    ang_y = int(np.argmax(gab_y.reshape(3, 4), axis=1).mean())
    assert ang_x == 0, gab.reshape(3, 4)
    assert ang_y == 2, gab_y.reshape(3, 4)

    colour = np.zeros((16, 16, 3))
    colour[:, :, 0] = 0.9
    colour[:, :, 1] = 0.1
    hist = ImageFeatures(variant="color_hist").transform(colour)
    assert hist.shape == (24,)
    assert hist[7] == 1.0 and hist[8 + 0] == 1.0, hist
    assert abs(float(hist[:8].sum()) - 1.0) < 1e-12

    checker = ((xx + yy) % 2).astype(float)
    smooth = xx[:, :].astype(float) / (size - 1)
    har_check = ImageFeatures(variant="haralick").transform(checker)
    har_smooth = ImageFeatures(variant="haralick").transform(smooth)
    har_const = ImageFeatures(variant="haralick").transform(np.full((16, 16), 0.5))
    assert har_check.shape == (6,)
    assert har_check[0] > har_smooth[0], (har_check, har_smooth)
    assert abs(float(har_const[2]) - 1.0) < 1e-9
    assert abs(float(har_const[4])) < 1e-9

    refused = 0
    bad_calls = [
        lambda: ImageFeatures(variant="hist"),
        lambda: ImageFeatures(cell_size=0),
        lambda: ImageFeatures(block_cells=(0, 2)),
        lambda: ImageFeatures().transform(np.ones((10,))),
        lambda: ImageFeatures(variant="hog").transform(np.full((30, 32), 0.5)),
        lambda: ImageFeatures(variant="color_hist").transform(np.ones((8, 8))),
        lambda: ImageFeatures(variant="color_hist").transform(
            np.full((8, 8, 3), 2.0)),
        lambda: ImageFeatures().transform(np.full((16, 16), np.nan)),
        lambda: gabor_kernel(14, 0.1, 0.0),
        lambda: haralick(np.ones((8, 8)), levels=1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused

    print(f"  hog peak bins vertical/horiz {peak_v} / {peak_h} (expect 0|8 / 4)")
    print(f"  lbp constant mass at bin 8   {lbp_const[8]:.1f}")
    print(f"  gabor best angle x/y stripes {ang_x} / {ang_y} (expect 0 / 2)")
    print(f"  colour hist red bin mass     {hist[7]:.1f}")
    print(f"  haralick contrast check/smooth {har_check[0]:.3f} / {har_smooth[0]:.3f}")
    print(f"  malformed calls refused      {refused}/{len(bad_calls)}")
    print("image_features demo passed")


if __name__ == "__main__":
    main()
