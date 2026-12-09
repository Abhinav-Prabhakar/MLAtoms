"""Self-organising map — a grid that learns the shape of the data.

Chapter:   07-clustering
Companion: som.md
Tier 2 · 5 variants: kohonen, batch_som, growing_som, gsom, u_matrix

A Kohonen self-organising map places prototype vectors on a small grid.
Each input chooses a best-matching unit (BMU), and the BMU together with
its grid neighbours move toward the input, neighbourhood weighted by a
shrinking Gaussian over grid distance. Nearby inputs win nearby units,
so the trained grid is a topology-preserving sketch of the data.
`batch_som` updates all units from all inputs at once (a weighted mean).
`growing_som` starts from a 1x1 grid and inserts rows/columns at the
highest-error unit until the requested shape is reached (a simplified
growing-grid scheme). `gsom` instead accumulates a quantisation error
per unit during online training and inserts a row or column whenever
the worst unit's accumulated error exceeds `growth_threshold` — the
final shape emerges from the data and the threshold, with `grid_shape`
only a cap (a teaching form of Alahakoon et al.'s GSOM). `u_matrix`
trains a batch SOM and reports, per unit, the mean distance to its
grid neighbours: high ridges separate clusters on the map.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("kohonen", "batch_som", "growing_som", "gsom", "u_matrix")

EPS = 1e-12


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _check_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n_samples, n_features)")
    if X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("X needs at least 2 rows and 1 feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _check_shape(shape) -> tuple[int, int]:
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError("grid_shape must be a (rows, cols) tuple")
    return (
        _positive_int(shape[0], "grid rows"),
        _positive_int(shape[1], "grid cols"),
    )


class SOM:
    """Kohonen self-organising map on a rectangular grid.

    Parameters
    ----------
    variant : one of VARIANTS
        `kohonen` is the online algorithm. `batch_som` is the batch
        algorithm. `growing_som` grows a 1x1 grid to `grid_shape`.
        `gsom` grows by accumulated unit error against
        `growth_threshold`; `u_matrix` trains `batch_som` and computes
        the U-matrix.
    grid_shape : (rows, cols), default (3, 3)
        Target grid shape (final shape for `growing_som`; only a cap
        for `gsom`, whose final shape the threshold decides).
    sigma : float or None, default None
        Initial neighbourhood radius in grid units; `None` uses half
        the larger grid dimension.
    learning_rate : float, default 0.5
        Online step size in (0, 1]; unused by the batch variants.
    n_iter : int, default 100
        Epochs (online: passes over the data in random order).
    seed : int, default 0
        Seed for weight initialisation and sample order.
    growth_threshold : float or None, default None
        `gsom` only: insert a row/column once a unit's accumulated
        quantisation error over one epoch exceeds this. `None` uses a
        scale-aware heuristic, 5% of the total distance from the
        points to their centroid.
    error_decay : float, default 0.9
        `gsom` only: factor by which accumulated unit errors are
        faded after each epoch / insertion, in (0, 1].

    Attributes
    ----------
    weights_ : (rows, cols, d) float
        Prototype vector per grid unit.
    grid_shape_ : (rows, cols)
        Final grid shape.
    bmu_ : (n,) int
        Best-matching unit (flat index) per training point.
    labels_ : (n,) int
        Same as `bmu_` (the SOM's hard clustering).
    quantisation_error_ : float
        Mean distance from points to their BMU.
    u_matrix_ : (rows, cols) float or None
        U-matrix for `u_matrix`, else None.
    n_growth_steps_ : int
        Row/column insertions for `growing_som` and `gsom`.
    local_errors_ : (rows, cols) float or None
        Per-unit total quantisation error on the training data for
        `gsom`, else None.
    growth_threshold_ : float or None
        Resolved `gsom` threshold, else None.
    """

    def __init__(
        self,
        variant: str = "kohonen",
        *,
        grid_shape: tuple[int, int] = (3, 3),
        sigma: float | None = None,
        learning_rate: float = 0.5,
        n_iter: int = 100,
        seed: int = 0,
        growth_threshold: float | None = None,
        error_decay: float = 0.9,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.grid_shape = _check_shape(grid_shape)
        self.sigma = None if sigma is None else _positive_float(sigma, "sigma")
        self.learning_rate = _positive_float(learning_rate, "learning_rate")
        if self.learning_rate > 1.0:
            raise ValueError("learning_rate must lie in (0, 1]")
        self.n_iter = _positive_int(n_iter, "n_iter")
        self.seed = _seed(seed)
        self.growth_threshold = (
            None
            if growth_threshold is None
            else _positive_float(growth_threshold, "growth_threshold")
        )
        self.error_decay = _positive_float(error_decay, "error_decay")
        if self.error_decay > 1.0:
            raise ValueError("error_decay must lie in (0, 1]")
        self.weights_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.u_matrix_: np.ndarray | None = None
        self.local_errors_: np.ndarray | None = None
        self.growth_threshold_: float | None = None

    # ------------------------------------------------------------------ #
    # Grid helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _coords(rows: int, cols: int) -> np.ndarray:
        grid = np.empty((rows * cols, 2))
        idx = 0
        for r in range(rows):
            for c in range(cols):
                grid[idx] = (r, c)
                idx += 1
        return grid

    @staticmethod
    def _bfind_bmu(X: np.ndarray, flat: np.ndarray) -> np.ndarray:
        d2 = ((X[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(d2, axis=1)

    def _decay(self, step: int, total: int, start: float, end: float) -> float:
        if total <= 1:
            return end
        frac = step / max(total - 1, 1)
        return float(start * (end / start) ** frac)

    def _sigma0(self, rows: int, cols: int) -> float:
        if self.sigma is not None:
            return self.sigma
        return max(max(rows, cols) / 2.0, 0.5)

    # ------------------------------------------------------------------ #
    # Training variants
    # ------------------------------------------------------------------ #
    def _train_online(self, X, weights, rows, cols, rng, epochs):
        flat = weights.reshape(-1, X.shape[1])
        coords = self._coords(rows, cols)
        sigma0 = self._sigma0(rows, cols)
        total_steps = max(epochs * X.shape[0], 1)
        step = 0
        for _epoch in range(epochs):
            for i in rng.permutation(X.shape[0]):
                sigma = self._decay(step, total_steps, sigma0, 0.5)
                alpha = self._decay(step, total_steps, self.learning_rate, 0.05)
                bmu = int(np.argmin(((flat - X[i]) ** 2).sum(axis=1)))
                d2_grid = ((coords - coords[bmu]) ** 2).sum(axis=1)
                h = np.exp(-d2_grid / (2.0 * sigma ** 2))
                flat += (alpha * h)[:, None] * (X[i] - flat)
                step += 1
        return flat.reshape(rows, cols, X.shape[1])

    def _train_batch(self, X, weights, rows, cols, epochs):
        flat = weights.reshape(-1, X.shape[1]).copy()
        coords = self._coords(rows, cols)
        sigma0 = self._sigma0(rows, cols)
        grid_d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
        for epoch in range(epochs):
            sigma = self._decay(epoch, epochs, sigma0, 0.5)
            bmu = self._bfind_bmu(X, flat)
            kernel = np.exp(-grid_d2[bmu] / (2.0 * sigma ** 2))
            totals = kernel.sum(axis=0)
            updated = (kernel.T @ X) / np.maximum(totals, EPS)[:, None]
            empty = totals <= EPS
            updated[empty] = flat[empty]
            flat = updated
        return flat.reshape(rows, cols, X.shape[1])

    def _grow_once(self, weights, rows, cols, X, rng):
        """Insert a row or column at the highest-error unit."""
        flat = weights.reshape(-1, X.shape[1])
        bmu = self._bfind_bmu(X, flat)
        errors = np.zeros(rows * cols)
        dists = np.linalg.norm(X - flat[bmu], axis=1)
        np.add.at(errors, bmu, dists)
        worst = int(np.argmax(errors))
        wr, wc = divmod(worst, cols)
        target_r, target_c = self.grid_shape
        grow_row = rows < target_r and (
            cols >= target_c or rows * target_c <= target_r * cols
        )
        if grow_row:
            new = np.empty((rows + 1, cols, X.shape[1]))
            new[:wr + 1] = weights[: wr + 1]
            new[wr + 2:] = weights[wr + 1:]
            below = weights[min(wr + 1, rows - 1)]
            new[wr + 1] = 0.5 * (weights[wr] + below)
            new[wr + 1] += rng.normal(0.0, 0.01, new[wr + 1].shape)
            return new, rows + 1, cols
        new = np.empty((rows, cols + 1, X.shape[1]))
        new[:, : wc + 1] = weights[:, : wc + 1]
        new[:, wc + 2:] = weights[:, wc + 1:]
        right = weights[:, min(wc + 1, cols - 1)]
        new[:, wc + 1] = 0.5 * (weights[:, wc] + right)
        new[:, wc + 1] += rng.normal(0.0, 0.01, new[:, wc + 1].shape)
        return new, rows, cols + 1

    def _train_growing(self, X, rng):
        d = X.shape[1]
        rows, cols = 1, 1
        weights = X[rng.choice(X.shape[0])].reshape(1, 1, d).copy()
        weights = self._train_batch(X, weights, 1, 1, epochs=5)
        steps = 0
        target_r, target_c = self.grid_shape
        while (rows, cols) != (target_r, target_c):
            weights, rows, cols = self._grow_once(weights, rows, cols, X, rng)
            steps += 1
            if steps > 4 * (target_r + target_c + 2):
                raise RuntimeError("growing SOM failed to reach the target shape")
            weights = self._train_batch(X, weights, rows, cols, epochs=10)
        weights = self._train_batch(X, weights, rows, cols, epochs=self.n_iter)
        self.n_growth_steps_ = steps
        return weights, rows, cols

    def _gsom_insert(self, weights, errors, rows, cols, X, rng):
        """Insert a line next to the highest-error unit.

        Errors are faded first; the inserted line and its two flanking
        units then share the flanks' mean error, so the same spot does
        not immediately regrow. Direction follows the highest-error
        neighbour of the worst unit (a full row/column keeps the grid
        rectangular — the simplification vs GSOM's boundary growth).
        """
        target_r, target_c = self.grid_shape
        errors = errors * self.error_decay
        wr, wc = divmod(int(np.argmax(errors)), cols)
        neighbours = [
            (nr, nc)
            for nr, nc in ((wr - 1, wc), (wr + 1, wc), (wr, wc - 1), (wr, wc + 1))
            if 0 <= nr < rows and 0 <= nc < cols
        ]
        grow_row = None
        nr = nc = None
        if neighbours:
            nr, nc = max(neighbours, key=lambda p: errors[p])
            grow_row = nr != wr
        else:
            grow_row = rows < target_r and (
                cols >= target_c or rows * target_c <= target_r * cols
            )
        if grow_row and rows >= target_r:
            grow_row = False
        elif not grow_row and cols >= target_c:
            grow_row = True
        scale = float(np.std(X)) or 1.0
        if grow_row:
            r0 = min(wr, nr) if nr is not None and nr != wr else wr
            rb = min(r0 + 1, rows - 1)
            new_w = np.empty((rows + 1, cols, X.shape[1]))
            new_w[: r0 + 1] = weights[: r0 + 1]
            new_w[r0 + 2:] = weights[r0 + 1:]
            new_w[r0 + 1] = 0.5 * (weights[r0] + weights[rb])
            new_w[r0 + 1] += rng.normal(0.0, 0.01 * scale, new_w[r0 + 1].shape)
            new_e = np.empty((rows + 1, cols))
            new_e[: r0 + 1] = errors[: r0 + 1]
            new_e[r0 + 2:] = errors[r0 + 1:]
            new_e[r0 + 1] = 0.5 * (errors[r0] + errors[rb])
            shared = new_e[r0 + 1].copy()
            new_e[r0] = shared
            if rb != r0:
                new_e[r0 + 2] = shared
            return new_w, new_e, rows + 1, cols
        c0 = min(wc, nc) if nc is not None and nc != wc else wc
        cb = min(c0 + 1, cols - 1)
        new_w = np.empty((rows, cols + 1, X.shape[1]))
        new_w[:, : c0 + 1] = weights[:, : c0 + 1]
        new_w[:, c0 + 2:] = weights[:, c0 + 1:]
        new_w[:, c0 + 1] = 0.5 * (weights[:, c0] + weights[:, cb])
        new_w[:, c0 + 1] += rng.normal(0.0, 0.01 * scale, new_w[:, c0 + 1].shape)
        new_e = np.empty((rows, cols + 1))
        new_e[:, : c0 + 1] = errors[:, : c0 + 1]
        new_e[:, c0 + 2:] = errors[:, c0 + 1:]
        new_e[:, c0 + 1] = 0.5 * (errors[:, c0] + errors[:, cb])
        shared = new_e[:, c0 + 1].copy()
        new_e[:, c0] = shared
        if cb != c0:
            new_e[:, c0 + 2] = shared
        return new_w, new_e, rows, cols + 1

    def _train_gsom(self, X, rng):
        """Online training with error-accumulation-driven growth."""
        d = X.shape[1]
        n = X.shape[0]
        target_r, target_c = self.grid_shape
        weights = X[rng.choice(n)].reshape(1, 1, d).copy()
        weights = self._train_batch(X, weights, 1, 1, epochs=5)
        if self.growth_threshold is None:
            centroid = X.mean(axis=0)
            spread = float(np.linalg.norm(X - centroid, axis=1).mean())
            threshold = 0.05 * n * spread
        else:
            threshold = float(self.growth_threshold)
        self.growth_threshold_ = threshold
        errors = np.zeros((1, 1))
        rows = cols = 1
        steps = 0
        for epoch in range(self.n_iter):
            flat = weights.reshape(-1, d)
            coords = self._coords(rows, cols)
            sigma0 = self._sigma0(rows, cols)
            sigma = self._decay(epoch, self.n_iter, sigma0, 0.5)
            alpha = self._decay(epoch, self.n_iter, self.learning_rate, 0.05)
            for i in rng.permutation(n):
                dists = np.linalg.norm(flat - X[i], axis=1)
                bmu = int(np.argmin(dists))
                br, bc = divmod(bmu, cols)
                errors[br, bc] += dists[bmu]
                d2_grid = ((coords - coords[bmu]) ** 2).sum(axis=1)
                h = np.exp(-d2_grid / (2.0 * sigma ** 2))
                flat += (alpha * h)[:, None] * (X[i] - flat)
            weights = flat.reshape(rows, cols, d)
            if float(errors.max()) <= threshold:
                break
            if rows >= target_r and cols >= target_c:
                break
            weights, errors, rows, cols = self._gsom_insert(
                weights, errors, rows, cols, X, rng
            )
            steps += 1
        weights = self._train_batch(X, weights, rows, cols, epochs=5)
        self.n_growth_steps_ = steps
        return weights, rows, cols

    # ------------------------------------------------------------------ #
    # U-matrix
    # ------------------------------------------------------------------ #
    @staticmethod
    def compute_u_matrix(weights: np.ndarray) -> np.ndarray:
        """Mean neighbour distance per unit. weights: (rows, cols, d)."""
        rows, cols, _d = weights.shape
        out = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                dists = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        dists.append(
                            float(np.linalg.norm(weights[r, c] - weights[nr, nc]))
                        )
                out[r, c] = float(np.mean(dists)) if dists else 0.0
        return out

    # ------------------------------------------------------------------ #
    # Fit / predict
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> SOM:
        """X: (n, d) -> weights_ (rows, cols, d), labels_ (n,)."""
        X = _check_X(X)
        self._X = X
        rng = np.random.default_rng(self.seed)
        rows, cols = self.grid_shape
        d = X.shape[1]
        self.n_growth_steps_ = 0
        self.local_errors_ = None
        self.growth_threshold_ = None
        if self.variant == "growing_som":
            weights, rows, cols = self._train_growing(X, rng)
        elif self.variant == "gsom":
            weights, rows, cols = self._train_gsom(X, rng)
        else:
            init_idx = rng.choice(X.shape[0], size=rows * cols, replace=True)
            weights = X[init_idx].reshape(rows, cols, d).copy()
            if self.variant == "kohonen":
                weights = self._train_online(X, weights, rows, cols, rng, self.n_iter)
            else:
                weights = self._train_batch(X, weights, rows, cols, self.n_iter)
        self.weights_ = weights
        self.grid_shape_ = (rows, cols)
        flat = weights.reshape(-1, d)
        bmu = self._bfind_bmu(X, flat)
        self.bmu_ = bmu
        self.labels_ = bmu.astype(int)
        self.quantisation_error_ = float(
            np.linalg.norm(X - flat[bmu], axis=1).mean()
        )
        if self.variant == "u_matrix":
            self.u_matrix_ = self.compute_u_matrix(weights)
        else:
            self.u_matrix_ = None
        if self.variant == "gsom":
            local = np.zeros(rows * cols)
            dists = np.linalg.norm(X - flat[bmu], axis=1)
            np.add.at(local, bmu, dists)
            self.local_errors_ = local.reshape(rows, cols)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m,) BMU flat indices."""
        if self.weights_ is None:
            raise RuntimeError("call fit before predict")
        X = _check_X(X)
        flat = self.weights_.reshape(-1, self.weights_.shape[2])
        if X.shape[1] != flat.shape[1]:
            raise ValueError("X must have the same features as the fit data")
        return self._bfind_bmu(X, flat).astype(int)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _adjusted_rand(labels: np.ndarray, truth: np.ndarray) -> float:
    _, lab = np.unique(labels, return_inverse=True)
    _, tru = np.unique(truth, return_inverse=True)
    n = lab.size
    table = np.zeros((lab.max() + 1, tru.max() + 1), dtype=float)
    np.add.at(table, (lab, tru), 1.0)

    def comb2(v):
        return v * (v - 1.0) / 2.0

    sum_comb = float(comb2(table).sum())
    row_comb = float(comb2(table.sum(axis=1)).sum())
    col_comb = float(comb2(table.sum(axis=0)).sum())
    total = comb2(float(n))
    expected = row_comb * col_comb / total if total > 0 else 0.0
    maximum = 0.5 * (row_comb + col_comb)
    return 1.0 if maximum == expected else (sum_comb - expected) / (
        maximum - expected
    )


def main() -> None:
    rng = np.random.default_rng(0)
    centres = np.array([[-4.0, 0.0], [0.0, 0.0], [4.0, 0.0]])
    truth = np.repeat(np.arange(3), 100)
    X = centres[truth] + rng.normal(0.0, 0.5, size=(300, 2))

    koh = SOM("kohonen", grid_shape=(1, 3), n_iter=30, seed=1).fit(X)
    score = _adjusted_rand(koh.labels_, truth)
    print(
        f"som: kohonen ARI {score:.3f} quantisation "
        f"{koh.quantisation_error_:.3f} shape {koh.grid_shape_}"
    )
    assert koh.grid_shape_ == (1, 3)
    assert score > 0.90, score
    assert koh.quantisation_error_ < X.std(), koh.quantisation_error_

    batch = SOM("batch_som", grid_shape=(1, 3), n_iter=30, seed=1).fit(X)
    score_b = _adjusted_rand(batch.labels_, truth)
    print(
        f"som: batch_som ARI {score_b:.3f} quantisation "
        f"{batch.quantisation_error_:.3f}"
    )
    assert score_b > 0.90, score_b
    assert batch.quantisation_error_ < 1.0, batch.quantisation_error_

    grown = SOM("growing_som", grid_shape=(1, 3), n_iter=20, seed=1).fit(X)
    score_g = _adjusted_rand(grown.labels_, truth)
    print(
        f"som: growing_som ARI {score_g:.3f} shape {grown.grid_shape_} "
        f"growth steps {grown.n_growth_steps_}"
    )
    assert grown.grid_shape_ == (1, 3), grown.grid_shape_
    assert grown.n_growth_steps_ == 2, grown.n_growth_steps_
    assert score_g > 0.90, score_g

    # GSOM: the threshold, not a target shape, decides when to grow
    gsom = SOM(
        "gsom", grid_shape=(1, 3), n_iter=30, growth_threshold=75.0, seed=1
    ).fit(X)
    score_s = _adjusted_rand(gsom.labels_, truth)
    print(
        f"som: gsom ARI {score_s:.3f} shape {gsom.grid_shape_} "
        f"growth steps {gsom.n_growth_steps_}"
    )
    assert gsom.grid_shape_ == (1, 3), gsom.grid_shape_
    assert gsom.n_growth_steps_ == 2, gsom.n_growth_steps_
    assert score_s > 0.90, score_s
    assert gsom.local_errors_.shape == (1, 3), gsom.local_errors_.shape
    assert np.all(np.isfinite(gsom.local_errors_))
    assert np.all(gsom.local_errors_ >= 0)
    still = SOM(
        "gsom", grid_shape=(1, 3), n_iter=5, growth_threshold=1e9, seed=1
    ).fit(X)
    assert still.grid_shape_ == (1, 1), still.grid_shape_
    assert still.n_growth_steps_ == 0, still.n_growth_steps_

    # U-matrix on a 2-D map of the same three blobs
    um = SOM("u_matrix", grid_shape=(3, 3), n_iter=50, seed=1).fit(X)
    assert um.u_matrix_.shape == (3, 3), um.u_matrix_.shape
    assert np.all(np.isfinite(um.u_matrix_)) and np.all(um.u_matrix_ >= 0)
    print(
        f"som: u_matrix shape {um.u_matrix_.shape} "
        f"range [{um.u_matrix_.min():.2f}, {um.u_matrix_.max():.2f}] "
        f"quantisation {um.quantisation_error_:.3f}"
    )
    # a random-weight teleported grid has far larger neighbour distances
    direct = SOM.compute_u_matrix(um.weights_)
    assert np.allclose(direct, um.u_matrix_)
    assert um.weights_.shape == (3, 3, 2)

    for model in (koh, batch, grown, gsom, um):
        assert model.predict(X[:4]).shape == (4,)
        assert np.array_equal(model.predict(X), model.labels_)
    again = SOM("batch_som", grid_shape=(1, 3), n_iter=30, seed=1).fit(X)
    assert np.allclose(again.weights_, batch.weights_)

    refused = 0
    bad_calls = [
        lambda: SOM("som"),
        lambda: SOM(grid_shape=(3,)),
        lambda: SOM(grid_shape=(0, 3)),
        lambda: SOM(grid_shape=(2.5, 3)),
        lambda: SOM(sigma=0.0),
        lambda: SOM(learning_rate=0.0),
        lambda: SOM(learning_rate=1.5),
        lambda: SOM(n_iter=0),
        lambda: SOM(seed=-1),
        lambda: SOM(growth_threshold=0.0),
        lambda: SOM(error_decay=0.0),
        lambda: SOM(error_decay=1.5),
        lambda: SOM().fit(np.ones(5)),
        lambda: SOM().fit(np.array([[np.inf, 0.0], [0.0, 1.0]])),
        lambda: SOM().predict(X),
        lambda: koh.predict(np.ones((2, 5))),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print("som demo passed")


if __name__ == "__main__":
    main()
