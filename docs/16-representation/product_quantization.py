"""Product quantisation — codebooks, ADC and IVF search.

Chapter:   16-representation
Companion: product_quantization.md
Tier 3 · 5 variants: pq, opq, ivf_pq, adc, symmetric
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("pq", "opq", "ivf_pq", "adc", "symmetric")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _non_negative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _check_matrix(vectors, name: str = "vectors") -> np.ndarray:
    try:
        array = np.asarray(vectors, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a rectangular array of numbers") from error
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} needs at least one row and one column")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _sqdist(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between the rows of two matrices."""
    difference = left[:, None, :] - right[None, :, :]
    return np.einsum("ijk,ijk->ij", difference, difference)


def _kmeans(data: np.ndarray, k: int, iterations: int, seed) -> np.ndarray:
    """Lloyd's algorithm with k-means++ seeding; empty clusters keep centres."""
    n = len(data)
    if k > n:
        raise ValueError("the number of centroids cannot exceed the rows")
    rng = np.random.default_rng(seed)
    centers = np.empty((k, data.shape[1]))
    centers[0] = data[int(rng.integers(n))]
    closest = np.sum((data - centers[0]) ** 2, axis=1)
    for index in range(1, k):
        total = closest.sum()
        weights = closest / total if total > 0 else np.full(n, 1.0 / n)
        centers[index] = data[int(rng.choice(n, p=weights))]
        distance = np.sum((data - centers[index]) ** 2, axis=1)
        closest = np.minimum(closest, distance)
    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(iterations):
        assignment = _sqdist(data, centers).argmin(axis=1)
        if np.array_equal(assignment, labels):
            break
        labels = assignment
        for index in range(k):
            members = data[labels == index]
            if len(members):
                centers[index] = members.mean(axis=0)
    return centers


class ProductQuantizer:
    """Split a vector into subspaces and encode each with a small codebook.

    `pq` is the explicit reconstruct-and-compare baseline, `adc` the same
    distances through lookup tables, `symmetric` encodes the query too, `opq`
    learns a rotation before splitting, and `ivf_pq` adds a coarse quantiser
    with an inverted file over residual codes.
    """

    def __init__(self, variant: str = "pq", *, subspaces: int = 4,
                 codebook_size: int = 16, iterations: int = 10,
                 seed: int = 0, nlist: int = 8, nprobe: int = 2,
                 opq_iterations: int = 3):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.subspaces = _positive_int(subspaces, "subspaces")
        self.codebook_size = _positive_int(codebook_size, "codebook_size")
        if self.codebook_size < 2:
            raise ValueError("codebook_size must be at least two")
        self.iterations = _positive_int(iterations, "iterations")
        self.seed = _non_negative_int(seed, "seed")
        self.nlist = _positive_int(nlist, "nlist")
        self.nprobe = _positive_int(nprobe, "nprobe")
        self.opq_iterations = _positive_int(opq_iterations, "opq_iterations")
        if self.nprobe > self.nlist:
            raise ValueError("nprobe cannot exceed nlist")
        self.codebooks_ = None
        self.coarse_ = None
        self.rotation_ = None
        self.centroid_distances_ = None
        self.dimension_ = None
        self.subdimension_ = None

    def _fit_codebooks(self, vectors: np.ndarray, stage: int) -> np.ndarray:
        m = self.subspaces
        d = self.subdimension_
        codebooks = np.empty((m, self.codebook_size, d))
        for sub in range(m):
            part = vectors[:, sub * d:(sub + 1) * d]
            codebooks[sub] = _kmeans(
                part, self.codebook_size, self.iterations,
                [self.seed, stage, sub])
        return codebooks

    def _fit_rotation(self, vectors: np.ndarray) -> np.ndarray:
        dimensions = vectors.shape[1]
        rng = np.random.default_rng([self.seed, 101])
        rotation = np.linalg.qr(rng.standard_normal(
            (dimensions, dimensions)))[0]
        for iteration in range(self.opq_iterations):
            rotated = vectors @ rotation
            codebooks = self._fit_codebooks(rotated, iteration)
            codes = self._encode_with(codebooks, rotated)
            approximation = self._decode_with(codebooks, codes)
            left, _, right = np.linalg.svd(vectors.T @ approximation,
                                           full_matrices=False)
            rotation = left @ right
        return rotation

    def _encode_with(self, codebooks: np.ndarray,
                     vectors: np.ndarray) -> np.ndarray:
        m = self.subspaces
        d = self.subdimension_
        codes = np.empty((len(vectors), m), dtype=np.int64)
        for sub in range(m):
            part = vectors[:, sub * d:(sub + 1) * d]
            codes[:, sub] = _sqdist(part, codebooks[sub]).argmin(axis=1)
        return codes

    def _decode_with(self, codebooks: np.ndarray,
                     codes: np.ndarray) -> np.ndarray:
        m = self.subspaces
        d = self.subdimension_
        output = np.empty((len(codes), m * d))
        for sub in range(m):
            output[:, sub * d:(sub + 1) * d] = codebooks[sub][codes[:, sub]]
        return output

    def _rotated(self, vectors: np.ndarray) -> np.ndarray:
        if self.variant == "opq":
            return vectors @ self.rotation_
        return vectors

    def _require_fitted(self) -> None:
        if self.codebooks_ is None:
            raise RuntimeError("fit must be called before encoding")

    def fit(self, vectors) -> ProductQuantizer:
        array = _check_matrix(vectors)
        n, dimensions = array.shape
        if dimensions % self.subspaces:
            raise ValueError("dimensions must be divisible by subspaces")
        if self.codebook_size > n:
            raise ValueError("codebooks need enough rows")
        if self.variant == "ivf_pq" and self.nlist > n:
            raise ValueError("coarse lists need enough rows")
        self.dimension_ = dimensions
        self.subdimension_ = dimensions // self.subspaces
        if self.variant == "opq":
            self.rotation_ = self._fit_rotation(array)
            rotated = array @ self.rotation_
            self.codebooks_ = self._fit_codebooks(rotated, 99)
        elif self.variant == "ivf_pq":
            self.coarse_ = _kmeans(array, self.nlist, self.iterations,
                                   [self.seed, 7])
            assignment = _sqdist(array, self.coarse_).argmin(axis=1)
            residuals = array - self.coarse_[assignment]
            self.codebooks_ = self._fit_codebooks(residuals, 0)
        else:
            self.codebooks_ = self._fit_codebooks(array, 0)
        if self.variant == "symmetric":
            self.centroid_distances_ = np.stack([
                _sqdist(self.codebooks_[sub], self.codebooks_[sub])
                for sub in range(self.subspaces)
            ])
        return self

    def _check_queries(self, queries) -> np.ndarray:
        array = _check_matrix(queries, "queries")
        if array.shape[1] != self.dimension_:
            raise ValueError("queries must match the fitted dimension")
        return array

    def _check_codes(self, codes) -> np.ndarray:
        array = np.asarray(codes)
        width = self.subspaces + (self.variant == "ivf_pq")
        if array.ndim != 2 or array.shape[1] != width or len(array) < 1:
            raise ValueError("codes have the wrong shape")
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError("codes must be integers")
        if array.min() < 0:
            raise ValueError("codes must be non-negative")
        split = 1 if self.variant == "ivf_pq" else 0
        if split and array[:, 0].max() >= self.nlist:
            raise ValueError("coarse codes are out of range")
        if array[:, split:].max() >= self.codebook_size:
            raise ValueError("subspace codes are out of range")
        return array.astype(np.int64)

    def encode(self, vectors) -> np.ndarray:
        self._require_fitted()
        array = _check_matrix(vectors)
        if array.shape[1] != self.dimension_:
            raise ValueError("vectors must match the fitted dimension")
        if self.variant == "ivf_pq":
            assignment = _sqdist(array, self.coarse_).argmin(axis=1)
            residuals = array - self.coarse_[assignment]
            codes = self._encode_with(self.codebooks_, residuals)
            return np.column_stack([assignment, codes])
        return self._encode_with(self.codebooks_, self._rotated(array))

    def decode(self, codes) -> np.ndarray:
        self._require_fitted()
        array = self._check_codes(codes)
        if self.variant == "ivf_pq":
            coarse = self.coarse_[array[:, 0]]
            residual = self._decode_with(self.codebooks_, array[:, 1:])
            return coarse + residual
        output = self._decode_with(self.codebooks_, array)
        if self.variant == "opq":
            return output @ self.rotation_.T
        return output

    def reconstruct(self, vectors) -> np.ndarray:
        return self.decode(self.encode(vectors))

    def _adc_tables(self, queries: np.ndarray) -> np.ndarray:
        m = self.subspaces
        d = self.subdimension_
        tables = np.empty((len(queries), m, self.codebook_size))
        for sub in range(m):
            part = queries[:, sub * d:(sub + 1) * d]
            tables[:, sub] = _sqdist(part, self.codebooks_[sub])
        return tables

    def _ivf_distances(self, queries: np.ndarray,
                       codes: np.ndarray) -> np.ndarray:
        n = len(codes)
        tables = np.empty((len(queries), self.nlist, self.subspaces,
                           self.codebook_size))
        for list_id in range(self.nlist):
            residual = queries - self.coarse_[list_id]
            tables[:, list_id] = self._adc_tables(residual)
        distances = np.zeros((len(queries), n))
        assignment = codes[:, 0]
        for list_id in range(self.nlist):
            members = np.where(assignment == list_id)[0]
            if not len(members):
                continue
            for sub in range(self.subspaces):
                distances[:, members] += tables[:, list_id, sub, :][
                    :, codes[members, 1 + sub]]
        return distances

    def distance(self, queries, codes) -> np.ndarray:
        """Return squared Euclidean estimates for every query-code pair."""
        self._require_fitted()
        queries = self._check_queries(queries)
        codes = self._check_codes(codes)
        if self.variant == "pq":
            return _sqdist(queries, self.decode(codes))
        if self.variant == "ivf_pq":
            return self._ivf_distances(queries, codes)
        if self.variant == "symmetric":
            query_codes = self.encode(queries)
            distances = np.zeros((len(queries), len(codes)))
            for sub in range(self.subspaces):
                table = self.centroid_distances_[sub][query_codes[:, sub]]
                distances += table[:, codes[:, sub]]
            return distances
        tables = self._adc_tables(self._rotated(queries))
        distances = np.zeros((len(queries), len(codes)))
        for sub in range(self.subspaces):
            distances += tables[:, sub, :][:, codes[:, sub]]
        return distances

    def _ivf_search(self, queries: np.ndarray, codes: np.ndarray,
                    k: int) -> tuple[np.ndarray, np.ndarray]:
        coarse_distances = _sqdist(queries, self.coarse_)
        probe_order = np.argsort(coarse_distances, axis=1, kind="stable")
        indices = np.empty((len(queries), k), dtype=np.int64)
        distances = np.empty((len(queries), k))
        for row in range(len(queries)):
            found = 0
            parts_distance = []
            parts_index = []
            for position in range(self.nlist):
                list_id = int(probe_order[row, position])
                members = np.where(codes[:, 0] == list_id)[0]
                if len(members):
                    residual = queries[row] - self.coarse_[list_id]
                    table = self._adc_tables(residual[None, :])[0]
                    estimate = np.zeros(len(members))
                    for sub in range(self.subspaces):
                        estimate += table[sub][codes[members, 1 + sub]]
                    parts_distance.append(estimate)
                    parts_index.append(members)
                    found += len(members)
                if position + 1 >= self.nprobe and found >= k:
                    break
            estimate = np.concatenate(parts_distance)
            candidate = np.concatenate(parts_index)
            order = np.argsort(estimate, kind="stable")[:k]
            indices[row] = candidate[order]
            distances[row] = estimate[order]
        return indices, distances

    def search(self, queries, codes, *, k: int = 1):
        """Return `(indices, distances)` for the `k` nearest codes."""
        self._require_fitted()
        queries = self._check_queries(queries)
        codes = self._check_codes(codes)
        k = _positive_int(k, "k")
        if k > len(codes):
            raise ValueError("k is larger than the number of codes")
        if self.variant == "ivf_pq":
            return self._ivf_search(queries, codes, k)
        distances = self.distance(queries, codes)
        order = np.argsort(distances, axis=1, kind="stable")[:, :k]
        return order, np.take_along_axis(distances, order, axis=1)


def _corpus(seed: int = 0, count: int = 240, dimensions: int = 16,
            factors: int = 4, queries: int = 60):
    rng = np.random.default_rng(seed)
    scales = 4.0 * (0.8 ** np.arange(factors))
    latent = rng.standard_normal((count + queries, factors)) * scales
    mixing = rng.standard_normal((factors, dimensions)) / np.sqrt(factors)
    vectors = latent @ mixing
    vectors += 0.03 * rng.standard_normal(vectors.shape)
    return vectors[:count], vectors[count:]


def _exact_neighbours(queries: np.ndarray, database: np.ndarray,
                      k: int) -> np.ndarray:
    distances = _sqdist(queries, database)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]


def _recall(found: np.ndarray, truth: np.ndarray) -> float:
    hits = [len(set(found[row]) & set(truth[row])) for row in range(len(found))]
    return float(np.mean(hits) / truth.shape[1])


def _rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((left - right) ** 2, axis=1))))


def _settings() -> dict:
    return {"subspaces": 4, "codebook_size": 32, "iterations": 10,
            "seed": 0}


def _refusals(database, queries, codes, ivf_codes) -> tuple[int, int]:
    def encode_before_fit():
        ProductQuantizer("pq").encode(database)

    def wrong_dimension():
        ProductQuantizer("pq", **_settings()).fit(database).encode(queries[:, :8])

    def indivisible():
        ProductQuantizer("pq", subspaces=3, codebook_size=8).fit(database)

    def too_many_codes():
        ProductQuantizer("pq", codebook_size=500).fit(database)

    def too_many_lists():
        ProductQuantizer("ivf_pq", nlist=500).fit(database)

    model = ProductQuantizer("pq", **_settings()).fit(database)
    ivf = ProductQuantizer("ivf_pq", **_settings()).fit(database)
    bad_calls = [
        lambda: ProductQuantizer("nope"),
        lambda: ProductQuantizer("pq", subspaces=0),
        lambda: ProductQuantizer("pq", codebook_size=0),
        lambda: ProductQuantizer("pq", codebook_size=1),
        lambda: ProductQuantizer("pq", iterations=0),
        lambda: ProductQuantizer("pq", seed=-1),
        lambda: ProductQuantizer("pq", nlist=0),
        lambda: ProductQuantizer("pq", nprobe=0),
        lambda: ProductQuantizer("pq", nprobe=9, nlist=8),
        lambda: ProductQuantizer("opq", opq_iterations=0),
        encode_before_fit,
        wrong_dimension,
        indivisible,
        too_many_codes,
        too_many_lists,
        lambda: model.encode([[1.0, 2.0]]),
        lambda: model.encode([[np.nan] * database.shape[1]]),
        lambda: model.decode(codes[:, :2]),
        lambda: model.decode(-codes),
        lambda: model.decode(codes.astype(float)),
        lambda: model.decode(codes + 1000),
        lambda: ivf.decode(ivf_codes[:, :2]),
        lambda: ivf.decode(ivf_codes + 1000),
        lambda: model.search(queries, codes, k=0),
        lambda: model.search(queries, codes, k=len(codes) + 1),
        lambda: model.search(queries[:, :4], codes),
        lambda: model.distance(queries, codes[:, :2]),
        lambda: ivf.search(queries, codes),
    ]
    refused = 0
    for call in bad_calls:
        try:
            call()
        except (ValueError, TypeError, RuntimeError):
            refused += 1
    return refused, len(bad_calls)


def demo() -> None:
    database, queries = _corpus()
    dimensions = database.shape[1]
    settings = _settings()
    exact = _exact_neighbours(queries, database, 10)
    data_rms = float(np.sqrt(np.mean(np.sum(database ** 2, axis=1))))

    print("== corpus ==")
    print(f"  {len(database)} database vectors, {len(queries)} queries")
    print(f"  {dimensions} dimensions in 4 subspaces of "
          f"{dimensions // settings['subspaces']}, 32 centroids")
    print(f"  data RMS {data_rms:.3f}; exact top-10 neighbours known")

    print("== pq ==")
    pq = ProductQuantizer("pq", **settings).fit(database)
    pq_codes = pq.encode(database)
    pq_rmse = _rmse(database, pq.decode(pq_codes))
    pq_index, _ = pq.search(queries, pq_codes, k=10)
    pq_recall = _recall(pq_index, exact)
    bits = pq.subspaces * int(np.log2(pq.codebook_size))
    ratio = dimensions * 32 / bits
    print(f"  reconstruction RMSE {pq_rmse:.3f}")
    print(f"  {bits} bits per vector, {ratio:.1f}:1 against float32")
    print(f"  recall@10 {pq_recall:.3f}")

    print("== adc ==")
    adc = ProductQuantizer("adc", **settings).fit(database)
    adc_codes = adc.encode(database)
    adc_index, _ = adc.search(queries, adc_codes, k=10)
    adc_exact = adc.distance(queries, adc_codes)
    reconstruction_distance = _sqdist(queries, adc.decode(adc_codes))
    gap = float(np.mean(np.abs(adc_exact - reconstruction_distance)))
    adc_recall = _recall(adc_index, exact)
    same_codes = np.array_equal(adc_codes, pq_codes)
    same_books = np.array_equal(adc.codebooks_, pq.codebooks_)
    same_index = np.array_equal(adc_index, pq_index)
    print(f"  codes equal to pq: {same_codes}  "
          f"codebooks equal: {same_books}  search equal: {same_index}")
    print(f"  table distance vs reconstruction: mean gap {gap:.2e}")
    print(f"  recall@10 {adc_recall:.3f}")
    assert same_codes and same_books and same_index
    assert gap < 1e-8
    assert adc_recall == pq_recall

    print("== symmetric ==")
    symmetric = ProductQuantizer("symmetric", **settings).fit(database)
    symmetric_codes = symmetric.encode(database)
    symmetric_index, _ = symmetric.search(queries, symmetric_codes, k=10)
    symmetric_distance = symmetric.distance(queries, symmetric_codes)
    symmetric_gap = float(np.mean(np.abs(symmetric_distance - adc_exact)))
    symmetric_recall = _recall(symmetric_index, exact)
    print(f"  codes equal to pq: {np.array_equal(symmetric_codes, pq_codes)}")
    print(f"  distance shift from ADC: {symmetric_gap:.3f}")
    print(f"  recall@10 {symmetric_recall:.3f} (ADC {adc_recall:.3f})")
    assert np.array_equal(symmetric_codes, pq_codes)
    assert symmetric_gap > 0.01
    assert symmetric_recall >= adc_recall - 0.20

    print("== opq ==")
    opq = ProductQuantizer("opq", **settings).fit(database)
    opq_codes = opq.encode(database)
    opq_rmse = _rmse(database, opq.decode(opq_codes))
    opq_index, _ = opq.search(queries, opq_codes, k=10)
    opq_recall = _recall(opq_index, exact)
    identity = opq.rotation_.T @ opq.rotation_
    rotation_error = float(np.max(np.abs(identity - np.eye(dimensions))))
    before = _sqdist(database[:8], database[:8])
    rotated = _sqdist(database[:8] @ opq.rotation_,
                      database[:8] @ opq.rotation_)
    print(f"  reconstruction RMSE {opq_rmse:.3f}  (pq {pq_rmse:.3f})")
    print(f"  recall@10 {opq_recall:.3f}  (pq {pq_recall:.3f})")
    print(f"  orthogonality error {rotation_error:.1e}, "
          f"rotation distance gap {np.max(np.abs(before - rotated)):.1e}")
    assert opq_rmse < pq_rmse
    assert rotation_error < 1e-10
    assert np.allclose(before, rotated, atol=1e-8)

    print("== ivf_pq ==")
    ivf = ProductQuantizer("ivf_pq", nlist=8, nprobe=1, **settings).fit(database)
    ivf_codes = ivf.encode(database)
    ivf_index, _ = ivf.search(queries, ivf_codes, k=10)
    ivf_recall = _recall(ivf_index, exact)
    coarse = _sqdist(queries, ivf.coarse_)
    nearest_list = coarse.argmin(axis=1)
    scanned = np.array([
        np.mean(ivf_codes[:, 0] == nearest_list[row])
        for row in range(len(queries))
    ])
    ivf.nprobe = ivf.nlist
    full_index, full_distance = ivf.search(queries, ivf_codes, k=10)
    full_recall = _recall(full_index, exact)
    dense = ivf.distance(queries, ivf_codes)
    dense_order = np.argsort(dense, axis=1, kind="stable")[:, :10]
    print(f"  nprobe 1: scans {scanned.mean():.3f} of the database, "
          f"recall@10 {ivf_recall:.3f}")
    print(f"  nprobe 8: scans 1.000, recall@10 {full_recall:.3f}")
    print(f"  full probe equals dense distance: "
          f"{np.array_equal(full_index, dense_order)}")
    assert scanned.mean() < 0.35
    assert ivf_recall < full_recall
    assert np.array_equal(full_index, dense_order)
    assert np.allclose(full_distance,
                       np.take_along_axis(dense, dense_order, axis=1))

    print("== invariants ==")
    rebuilt = pq.decode(pq_codes)
    second = ProductQuantizer("pq", **settings).fit(database)
    other = ProductQuantizer(**{**settings, "seed": 1}).fit(database)
    print(f"  reconstruct equals decode: "
          f"{np.array_equal(pq.reconstruct(database), rebuilt)}")
    print(f"  same seed identical: "
          f"{np.array_equal(pq.codebooks_, second.codebooks_)}  "
          f"different seed differs: "
          f"{not np.array_equal(pq.codebooks_, other.codebooks_)}")
    print(f"  code range {int(pq_codes.min())}..{int(pq_codes.max())}, "
          f"dtype {pq_codes.dtype}")
    assert np.array_equal(pq.reconstruct(database), rebuilt)
    assert np.array_equal(pq.codebooks_, second.codebooks_)
    assert not np.array_equal(pq.codebooks_, other.codebooks_)
    assert pq_codes.min() >= 0 and pq_codes.max() < pq.codebook_size

    print("== refusals ==")
    refused, total = _refusals(database, queries, pq_codes, ivf_codes)
    print(f"  {refused} of {total} malformed calls refused")
    assert refused == total

    print("\nproduct quantization demo passed")


if __name__ == "__main__":
    demo()
