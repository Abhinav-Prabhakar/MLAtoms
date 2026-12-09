"""Random streams — PCG64, Philox, Sobol, Halton, LHS and variance reduction.

Chapter:   00-primitives
Companion: random.md
Tier 3 · 8 variants: pcg64, philox, sobol, halton, latin_hypercube,
antithetic, control_variates, common_random_numbers

`sample_uniform(variant, n, dim, seed)` dispatches the five sequence
generators (all return (n, dim) uniforms in [0, 1)). The last three variants
are Monte Carlo estimators over uniforms, not generators. Sobol direction
numbers are tabulated for dim <= 6 (see `sobol`).
"""

from __future__ import annotations

import os as _os
import sys as _sys

# random.py in this chapter shadows the stdlib `random` module when the
# chapter directory is sys.path[0] (script runs), which breaks numpy's
# lazy `np.random` import. Drop this directory before importing numpy.
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path = [_p for _p in _sys.path
             if _os.path.abspath(_p or _os.getcwd()) != _here]

import numpy as np  # noqa: E402

VARIANTS = (
    "pcg64", "philox", "sobol", "halton", "latin_hypercube",
    "antithetic", "control_variates", "common_random_numbers",
)
SEQUENCE_VARIANTS = VARIANTS[:5]

_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1
_MASK32 = (1 << 32) - 1


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _seed_value(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _splitmix64(state: int) -> tuple[int, int]:
    """One splitmix64 step: returns (output, new state). Used only to expand
    a small integer seed into generator state/key material."""
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    mixed = state
    mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (mixed ^ (mixed >> 31)) & _MASK64, state


# --------------------------------------------------------------------------- #
# PCG64: 128-bit LCG with XSL-RR output (the NumPy default core)
# --------------------------------------------------------------------------- #
_PCG_MULTIPLIER = 0x2360ED051FC65DA44385DF649FCCF645


class PCG64:
    """PCG XSL RR 128/64. Seeding is simplified (splitmix expansion of the
    seed into state and odd increment); the transition and output function
    are the published PCG64 core. Python-int arithmetic: a scalar stream,
    fine for demo sizes, not a bulk sampler (use Philox for volume).
    """

    def __init__(self, seed: int = 0, stream: int = 0) -> None:
        cleaned_seed = _seed_value(seed)
        cleaned_stream = _seed_value(stream)
        state = cleaned_seed & _MASK64
        words = []
        for _ in range(4):
            word, state = _splitmix64(
                state ^ (cleaned_stream * 0x2545F4914F6CDD1D & _MASK64))
            words.append(word)
        self.state_ = (words[0] << 64) | words[1]
        self.inc_ = (((words[2] << 64) | words[3]) << 1 | 1) & _MASK128
        self.next_uint64()
        self.state_ = (self.state_ + cleaned_seed) & _MASK128
        self.next_uint64()

    def next_uint64(self) -> int:
        old = self.state_
        self.state_ = (old * _PCG_MULTIPLIER + self.inc_) & _MASK128
        xorshifted = ((old >> 64) ^ old) & _MASK64
        rot = old >> 122
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 63))) & _MASK64

    def random(self, n: int) -> np.ndarray:
        """n doubles in [0, 1) from the top 53 bits, as NumPy does."""
        count = _positive_int(n, "n")
        out = np.empty(count)
        scale = 1.0 / 9007199254740992.0  # 2^-53
        for i in range(count):
            out[i] = (self.next_uint64() >> 11) * scale
        return out


def pcg64_uniforms(n: int, seed: int = 0, stream: int = 0) -> np.ndarray:
    return PCG64(seed=seed, stream=stream).random(n)


# --------------------------------------------------------------------------- #
# Philox 4x32/10: counter-based, fully vectorised over blocks
# --------------------------------------------------------------------------- #
_PHILOX_M0 = 0xD2511F53
_PHILOX_M2 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85


def _philox_round(v0, v1, v2, v3, k0, k1):
    prod0 = np.uint64(_PHILOX_M0) * v0
    prod1 = np.uint64(_PHILOX_M2) * v2
    hi0, lo0 = prod0 >> np.uint64(32), prod0 & np.uint64(_MASK32)
    hi1, lo1 = prod1 >> np.uint64(32), prod1 & np.uint64(_MASK32)
    return hi1 ^ v1 ^ k0, lo1, hi0 ^ v3 ^ k1, lo0


def philox_words(seed: int, count: int) -> np.ndarray:
    """First `count` uint32 outputs of Philox4x32-10 under a splitmix key."""
    cleaned = _seed_value(seed)
    total = _positive_int(count, "count")
    key_a, state = _splitmix64(cleaned)
    key_b, _ = _splitmix64(state)
    k0 = np.uint64(key_a & _MASK32)
    k1 = np.uint64(key_b & _MASK32)
    blocks = (total + 3) // 4
    v0 = np.arange(blocks, dtype=np.uint64)
    v1 = np.zeros(blocks, dtype=np.uint64)
    v2 = np.zeros(blocks, dtype=np.uint64)
    v3 = np.zeros(blocks, dtype=np.uint64)
    for _ in range(10):
        v0, v1, v2, v3 = _philox_round(v0, v1, v2, v3, k0, k1)
        k0 = (k0 + np.uint64(_PHILOX_W0)) & np.uint64(_MASK32)
        k1 = (k1 + np.uint64(_PHILOX_W1)) & np.uint64(_MASK32)
    words = np.stack([v0, v1, v2, v3], axis=1).ravel()
    return words[:total].astype(np.uint32)


def philox_uniforms(n: int, seed: int = 0) -> np.ndarray:
    count = _positive_int(n, "n")
    return philox_words(seed, count).astype(float) / 4294967296.0


# --------------------------------------------------------------------------- #
# Sobol: Gray-code XOR sums of direction numbers (dim <= 6 tabulated)
# --------------------------------------------------------------------------- #
# dim -> (coefficients a1..a_{s-1} of the primitive polynomial, initial m).
# Dimensions 2-5 are the Bratley-Fox values; dimension 6 uses x^6+x^3+1 with
# initial values validated on (t, m, 2) bounds to 2^11 points (see random.md).
_SOBOL_SPECS = {
    2: ((1,), (1, 3)),
    3: ((0, 1), (1, 3, 5)),
    4: ((1, 0, 0), (1, 3, 7, 9)),
    5: ((0, 0, 1, 0), (1, 3, 5, 13, 27)),
    6: ((0, 0, 1, 0, 0), (1, 1, 3, 3, 21, 33)),
}


def _sobol_direction_ints(dim: int) -> np.ndarray:
    if dim == 1:
        return np.array([1 << (32 - j) for j in range(1, 33)], dtype=np.uint64)
    coeffs, initial = _SOBOL_SPECS[dim]
    degree = len(initial)
    m = list(initial)
    while len(m) < 32:
        k = len(m) + 1
        value = 0
        for i in range(1, degree):
            if coeffs[i - 1]:
                value ^= m[k - 1 - i] << i
        value ^= (m[k - 1 - degree] << degree) ^ m[k - 1 - degree]
        m.append(value)
    return np.array(
        [m[j] << (32 - (j + 1)) for j in range(32)], dtype=np.uint64)


def _gray_xor_points(direction_ints: np.ndarray, n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.int64)
    gray = idx ^ (idx >> 1)
    bits = ((gray[:, None] >> np.arange(32)) & 1).astype(bool)
    selected = np.where(bits, direction_ints[None, :], np.uint64(0))
    summed = np.bitwise_xor.reduce(selected, axis=1)
    return summed.astype(float) / 4294967296.0


def sobol(n: int, dim: int, seed: int | None = None) -> np.ndarray:
    """Sobol points in [0, 1)^dim, shape (n, dim), including the origin.

    The first 2^m points stratify every coordinate into 2^m equal bins, and
    low-dimensional projections are (t, m, 2)-nets with small t. `seed` given
    applies a per-coordinate digital shift (XOR), which preserves the net
    property while randomising the alignment. Dimension is capped at 6: the
    direction-number table is the limitation, not the generator.
    """
    count = _positive_int(n, "n")
    width = _positive_int(dim, "dim")
    if width > 6:
        raise ValueError(
            "sobol direction numbers are tabulated for dim <= 6 here; "
            "extend _SOBOL_SPECS from the Joe-Kuo tables for more")
    rng = None
    shifts = None
    if seed is not None:
        rng = np.random.default_rng(_seed_value(seed))
        shifts = rng.integers(0, 1 << 32, size=width, dtype=np.uint64)
    out = np.empty((count, width))
    for j in range(width):
        ints = _sobol_direction_ints(j + 1)
        values = _gray_xor_points(ints, count)
        if shifts is not None:
            raw = (values * 4294967296.0).astype(np.uint64) ^ shifts[j]
            values = raw.astype(float) / 4294967296.0
        out[:, j] = values
    return out


# --------------------------------------------------------------------------- #
# Halton and Latin hypercube
# --------------------------------------------------------------------------- #
def _first_primes(count: int) -> list[int]:
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def _radical_inverse(indices: np.ndarray, base: int) -> np.ndarray:
    result = np.zeros(indices.shape, dtype=float)
    factor = 1.0 / base
    remaining = indices.copy()
    while np.any(remaining > 0):
        result += factor * (remaining % base)
        remaining //= base
        factor /= base
    return result


def halton(n: int, dim: int, seed: int | None = None) -> np.ndarray:
    """Halton sequence, shape (n, dim): radical inverse in the first `dim`
    primes, indices 1..n (the origin is excluded, unlike `sobol`). `seed`
    applies a Cranley-Patterson shift per coordinate (mod 1)."""
    count = _positive_int(n, "n")
    width = _positive_int(dim, "dim")
    indices = np.arange(1, count + 1)
    cols = [
        _radical_inverse(indices, base) for base in _first_primes(width)]
    points = np.stack(cols, axis=1)
    if seed is not None:
        rng = np.random.default_rng(_seed_value(seed))
        points = (points + rng.random(width)) % 1.0
    return points


def latin_hypercube(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Latin hypercube sample, shape (n, dim): in each coordinate the n
    strata [k/n, (k+1)/n) each contain exactly one point."""
    count = _positive_int(n, "n")
    width = _positive_int(dim, "dim")
    rng = np.random.default_rng(_seed_value(seed))
    perms = np.argsort(rng.random((width, count)), axis=1).T
    return (perms + rng.random((count, width))) / count


# --------------------------------------------------------------------------- #
# Variance-reduced estimators over uniforms
# --------------------------------------------------------------------------- #
def antithetic_estimate(f, n_pairs: int, seed: int = 0) -> float:
    """Mean of f(U) and f(1-U) over `n_pairs` uniforms. f must map an array
    of uniforms to values of the same shape. Unbiased; variance falls when
    f(U) and f(1-U) covary negatively (monotone f)."""
    pairs = _positive_int(n_pairs, "n_pairs")
    rng = np.random.default_rng(_seed_value(seed))
    u = rng.random(pairs)
    return float(0.5 * (np.mean(f(u)) + np.mean(f(1.0 - u))))


def control_variate_estimate(f, g, expected_g, n: int, seed: int = 0,
                             beta=None) -> tuple[float, float]:
    """Estimate E[f(U)] with control g(U), known mean `expected_g`.

    Returns (estimate, beta_used). beta defaults to the plug-in
    Cov(f, g)/Var(g) on the same draws (slightly biased at O(1/n); pass an
    analytic or pilot beta to remove it). Exact when f is affine in g.
    """
    count = _positive_int(n, "n")
    target = _finite_number(expected_g, "expected_g")
    rng = np.random.default_rng(_seed_value(seed))
    u = rng.random(count)
    fvals = np.asarray(f(u), dtype=float)
    gvals = np.asarray(g(u), dtype=float)
    if fvals.shape != u.shape or gvals.shape != u.shape:
        raise ValueError("f and g must return arrays shaped like the uniforms")
    if beta is None:
        var_g = float(np.var(gvals, ddof=1))  # match np.cov's ddof=1
        if var_g <= 0.0:
            raise ValueError("control g has zero sample variance")
        slope = float(np.cov(fvals, gvals)[0, 1] / var_g)
    else:
        slope = _finite_number(beta, "beta")
    estimate = float(np.mean(fvals) - slope * (np.mean(gvals) - target))
    return estimate, slope


def common_random_difference(f, g, n: int, seed: int = 0) -> float:
    """Estimate E[f(U)] - E[g(U)] reusing the same uniforms for both."""
    count = _positive_int(n, "n")
    rng = np.random.default_rng(_seed_value(seed))
    u = rng.random(count)
    fvals = np.asarray(f(u), dtype=float)
    gvals = np.asarray(g(u), dtype=float)
    if fvals.shape != u.shape or gvals.shape != u.shape:
        raise ValueError("f and g must return arrays shaped like the uniforms")
    return float(np.mean(fvals - gvals))


def sample_uniform(variant: str, n: int, dim: int = 1,
                   seed: int = 0) -> np.ndarray:
    """Dispatch a sequence generator. Estimator variants are not samplers."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "pcg64":
        return pcg64_uniforms(n * dim, seed=seed).reshape(n, dim)
    if variant == "philox":
        return philox_uniforms(n * dim, seed=seed).reshape(n, dim)
    if variant == "sobol":
        return sobol(n, dim, seed=None if seed == 0 else seed)
    if variant == "halton":
        return halton(n, dim, seed=None if seed == 0 else seed)
    if variant == "latin_hypercube":
        return latin_hypercube(n, dim, seed=seed)
    raise ValueError(
        f"{variant} is an estimator, not a generator; call it directly")


def main() -> None:
    # 1. PCG64: reproducible, seed-sensitive, no repeats, right moments.
    gen_a = PCG64(seed=42)
    stream_a = np.array([gen_a.next_uint64() for _ in range(4096)])
    gen_b = PCG64(seed=42)
    stream_b = np.array([gen_b.next_uint64() for _ in range(4096)])
    assert np.array_equal(stream_a, stream_b)
    gen_c = PCG64(seed=43)
    stream_c = np.array([gen_c.next_uint64() for _ in range(4096)])
    assert not np.array_equal(stream_a, stream_c)
    assert len(np.unique(stream_a)) == 4096
    draws = PCG64(seed=7).random(20000)
    print(f"pcg64: 4096 distinct words, mean {draws.mean():.4f}, "
          f"var {draws.var():.4f} (theory 0.5, 0.0833)")

    # 2. Philox: reproducible, key-sensitive, serially uncorrelated.
    words_a = philox_words(5, 20000)
    assert np.array_equal(words_a, philox_words(5, 20000))
    assert not np.array_equal(words_a, philox_words(6, 20000))
    assert len(np.unique(words_a[:4096])) == 4096
    uni = words_a.astype(float) / 4294967296.0
    lag1 = float(np.corrcoef(uni[:-1], uni[1:])[0, 1])
    print(f"philox: distinct words, mean {uni.mean():.4f}, lag-1 corr {lag1:+.4f}")

    # 3. Sobol: exact stratification and the (1, m, 2)-net projection.
    points = sobol(256, 4)
    for j in range(4):
        bins = np.minimum((points[:, j] * 256).astype(int), 255)
        assert len(np.unique(bins)) == 256, j
    for mm in (4, 8):
        block = points[: 1 << mm]
        for u in range(mm):
            v = mm - 1 - u
            ix = np.minimum((block[:, 0] * (1 << u)).astype(int), (1 << u) - 1)
            iy = np.minimum((block[:, 1] * (1 << v)).astype(int), (1 << v) - 1)
            counts = np.zeros((1 << u, 1 << v), dtype=int)
            np.add.at(counts, (ix, iy), 1)
            assert np.all(counts == 2), (mm, u)
    six = sobol(1024, 6)
    exact6 = (np.e - 1.0) ** 6
    err6 = abs(float(np.exp(six.sum(axis=1)).mean()) - exact6)
    print(f"sobol: strata exact, (1,m,2)-net holds, 6D exp err {err6:.3e}")

    # 4. Halton: base-2 coordinate is van der Corput; vdC(1..255) is exactly
    # the Sobol dim-1 grid {k/256} minus the origin.
    hal = halton(255, 3)
    sobol1 = np.sort(sobol(256, 1)[:, 0])
    hal_sorted = np.sort(hal[:, 0])
    assert np.allclose(hal_sorted, sobol1[1:])
    print(f"halton: dim-1 set matches Sobol minus origin, means "
          f"{np.round(hal.mean(axis=0), 3).tolist()}")

    # 5. LHS: one point per stratum in every coordinate, seed reproducible.
    lhs = latin_hypercube(128, 3, seed=1)
    for j in range(3):
        strata = np.minimum((lhs[:, j] * 128).astype(int), 127)
        assert len(np.unique(strata)) == 128, j
    assert np.array_equal(lhs, latin_hypercube(128, 3, seed=1))
    print("latin_hypercube: strata exact in all coordinates")

    # 6. Antithetic: exact for linear f, ~8x variance cut for u^2.
    linear = antithetic_estimate(lambda u: u, 257, seed=3)
    assert abs(linear - 0.5) < 1e-12, linear
    reps = 400
    anti = np.array([
        antithetic_estimate(lambda u: u * u, 64, seed=s) for s in range(reps)])
    crude = np.empty(reps)
    for s in range(reps):
        rng = np.random.default_rng(s)
        crude[s] = float(np.mean(rng.random(128) ** 2))
    ratio = float(np.var(anti) / np.var(crude))
    assert ratio < 0.3, ratio
    print(f"antithetic: linear exact (err {abs(linear - 0.5):.1e}), "
          f"u^2 variance ratio {ratio:.3f} (theory 0.125)")

    # 7. Control variates: beta near theory, exact when f is affine in g.
    estimate, beta = control_variate_estimate(
        np.exp, lambda u: u, 0.5, 20000, seed=0)
    beta_theory = 12.0 * (1.0 - (np.e - 1.0) / 2.0)
    assert abs(beta - beta_theory) < 0.05, (beta, beta_theory)
    assert abs(estimate - (np.e - 1.0)) < 0.01, estimate
    exact_est, exact_beta = control_variate_estimate(
        lambda u: 3.0 * u + 2.0, lambda u: u, 0.5, 999, seed=1)
    assert abs(exact_est - 3.5) < 1e-9, exact_est
    var_reps = np.array([
        control_variate_estimate(np.exp, lambda u: u, 0.5, 200, seed=s)[0]
        for s in range(200)])
    plain_reps = np.array([
        float(np.mean(np.exp(np.random.default_rng(s).random(200))))
        for s in range(200)])
    vratio = float(np.var(var_reps) / np.var(plain_reps))
    assert vratio < 0.1, vratio
    print(f"control_variates: beta {beta:.3f} (theory {beta_theory:.3f}), "
          f"estimate {estimate:.4f}, variance ratio {vratio:.3f}")

    # 8. Common random numbers: exact zero for f == g, variance cut otherwise.
    zero = common_random_difference(lambda u: u * u, lambda u: u * u, 500, seed=2)
    assert zero == 0.0, zero
    diff = common_random_difference(
        lambda u: u * u, lambda u: (u - 0.3) ** 2, 20000, seed=0)
    assert abs(diff - 0.21) < 0.01, diff
    crn_reps = np.array([
        common_random_difference(lambda u: u * u, lambda u: (u - 0.3) ** 2,
                                 100, seed=s) for s in range(300)])
    ind_reps = np.empty(300)
    for s in range(300):
        rng = np.random.default_rng(10000 + s)
        ind_reps[s] = float(np.mean(rng.random(100) ** 2)
                            - np.mean((rng.random(100) - 0.3) ** 2))
    crn_ratio = float(np.var(crn_reps) / np.var(ind_reps))
    assert crn_ratio < 0.6, crn_ratio
    print(f"common_random_numbers: diff {diff:.4f} (exact 0.21), "
          f"variance ratio {crn_ratio:.3f}")

    # 9. Dispatcher and integration superiority at fixed n.
    block = sample_uniform("sobol", 1024, dim=3, seed=0)
    assert block.shape == (1024, 3)
    mc_rng = np.random.default_rng(1)
    mc_pts = mc_rng.random((1024, 3))
    exact3 = (np.e - 1.0) ** 3
    err_sobol = abs(float(np.exp(sobol(1024, 3).sum(axis=1)).mean()) - exact3)
    err_mc = abs(float(np.exp(mc_pts.sum(axis=1)).mean()) - exact3)
    assert err_sobol < err_mc, (err_sobol, err_mc)
    print(f"sample_uniform: sobol err {err_sobol:.2e} vs crude MC {err_mc:.2e} "
          f"at n=1024, dim=3")

    refused = 0
    bad_calls = [
        lambda: sample_uniform("mersenne", 10),
        lambda: sample_uniform("antithetic", 10),
        lambda: PCG64(seed=-1),
        lambda: PCG64(seed=0).random(0),
        lambda: philox_words(-1, 10),
        lambda: philox_words(0, 0),
        lambda: sobol(0, 2),
        lambda: sobol(10, 7),
        lambda: sobol(10, 0),
        lambda: halton(0, 2),
        lambda: halton(10, 0),
        lambda: latin_hypercube(0, 2),
        lambda: latin_hypercube(10, 2, seed=-1),
        lambda: antithetic_estimate(lambda u: u, 0),
        lambda: control_variate_estimate(np.exp, lambda u: np.ones_like(u),
                                         0.5, 100),
        lambda: control_variate_estimate(np.exp, lambda u: u, np.inf, 100),
        lambda: common_random_difference(lambda u: u, lambda u: u, 0),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("random demo passed")


if __name__ == "__main__":
    main()
