# Random streams — counters, nets and variance reduction

`random.py` · Primitives · Tier 3 · 8 variants

Measured in the demo (seeded, deterministic): PCG64 gives 4096 distinct
words in 4096 draws with mean $0.4997$ and variance $0.0831$ at
$n = 20000$ (theory $0.5$, $1/12$); Philox gives mean $0.5002$ and lag-1
correlation $-0.0001$; Sobol's first $2^m$ points stratify every coordinate
exactly and the $(1, m, 2)$-net projection holds at $m = 4$ and $m = 8$,
with 6D $\exp$ integration error $9.7 \times 10^{-2}$ at $n = 1024$;
antithetic estimation is exact for linear $f$ and cuts the variance of the
$u^2$ estimator to a ratio of $0.137$ (theory $0.125$); the control-variate
slope is $1.690$ against a theory value of $1.690$, with variance ratio
$0.014$; common random numbers estimate $0.21$ as $0.2116$ with variance
ratio $0.262$ against independent streams; 17 of 17 malformed calls are
refused.

## Intuition

Two different jobs share this file. The first five variants *generate*
uniforms: PCG64 and Philox are pseudorandom engines (fast, equidistributed
in the small, and reproducible from a seed), while Sobol, Halton and Latin
hypercube are space-filling designs that cover $[0, 1)^d$ evenly by
construction rather than by chance. The last three variants *estimate*
expectations more cheaply than crude Monte Carlo by exploiting structure:
antithetic pairs cancel, a correlated control variate with a known mean
absorbs variance, and common random numbers make two estimators share the
same noise so the noise cancels in their difference.

## Variants

| Variant | Kind | Returns |
|:--|:--|:--|
| `pcg64` | pseudorandom engine | uniforms in $[0, 1)$ |
| `philox` | counter-based engine | uniforms in $[0, 1)$ |
| `sobol` | low-discrepancy net, dim <= 6 | points in $[0, 1)^d$ |
| `halton` | low-discrepancy sequence | points in $[0, 1)^d$ |
| `latin_hypercube` | stratified design | points in $[0, 1)^d$ |
| `antithetic` | estimator | scalar mean estimate |
| `control_variates` | estimator | (estimate, slope used) |
| `common_random_numbers` | estimator | scalar difference estimate |

## Derivation

PCG64 is a 128-bit linear congruential generator with the XSL-RR output
permutation — xor-shift the high half onto the low half, then rotate by the
top six bits:

$$
\mathrm{state}_{t+1} = (a\,\mathrm{state}_t + c) \bmod 2^{128}.\qquad (1)$$

Sobol points are xor sums of direction numbers selected by the bits of the
Gray code of the index, with $v_j$ the $j$-th direction number of a
coordinate:

$$
x_n = \frac{1}{2^{32}} \bigoplus_{j \in J(n)} v_j.\qquad (2)$$

Beyond the tabulated initial values, direction numbers follow the
recurrence of their primitive polynomial, where $a_i$ are its coefficients
and $s$ its degree:

$$
m_k = \left(2^s m_{k-s} \oplus m_{k-s}\right)
\oplus \bigoplus_{i:\ a_i = 1} \left(2^i m_{k-i}\right).\qquad (3)$$

Halton coordinates are radical-inverse functions: read the index in base
$b$ and reflect the digit string about the radix point,

$$
\phi_b(n) = \sum_{j \ge 1} d_j\, b^{-j},\qquad
n = \sum_{j \ge 1} d_j\, b^{j-1}.\qquad (4)$$

A Latin hypercube permutes the $n$ strata independently per coordinate, so
exactly one point lands in each marginal stratum:

$$
u_{\pi(i)} \in \left[\frac{i}{n}, \frac{i + 1}{n}\right),\qquad (5)$$

for a permutation $\pi$. Antithetic estimation averages $f(U)$ with
$f(1 - U)$ over $N$ pairs; the pair average has variance governed by the
covariance term, which is negative for monotone $f$:

$$
\mathrm{Var}(\hat{\mu}_a) =
\frac{\mathrm{Var}(f(U)) +
\mathrm{Cov}(f(U), f(1 - U))}{2N}.\qquad (6)$$

The optimal control-variate coefficient minimises the corrected variance
and is the regression slope of $f$ on $g$:

$$
\hat{\mu}_{\mathrm{cv}} = \bar{f} - \beta^{\star}(\bar{g} - \mu_g),\quad
\beta^{\star} =
\frac{\mathrm{Cov}(f(U), g(U))}{\mathrm{Var}(g(U))}.\qquad (7)$$

Common random numbers difference two integrands on the same draws, so the
variance of the difference picks up a negative covariance term exactly when
$f$ and $g$ move together:

$$
\mathrm{Var}(f(U) - g(U)) = \mathrm{Var}(f(U)) + \mathrm{Var}(g(U))
- 2\,\mathrm{Cov}(f(U), g(U)).\qquad (8)$$

## Code walkthrough

The PCG64 output permutation is five lines of integer arithmetic: advance
the state, xor the halves, rotate by the top bits:

```python
    def next_uint64(self) -> int:
        old = self.state_
        self.state_ = (old * _PCG_MULTIPLIER + self.inc_) & _MASK128
        xorshifted = ((old >> 64) ^ old) & _MASK64
        rot = old >> 122
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 63))) & _MASK64
```

One Philox round multiplies two lanes by the odd constants, splits the
products into halves, and xors across lanes — ten rounds make Philox4x32-10:

```python
def _philox_round(v0, v1, v2, v3, k0, k1):
    prod0 = np.uint64(_PHILOX_M0) * v0
    prod1 = np.uint64(_PHILOX_M2) * v2
    hi0, lo0 = prod0 >> np.uint64(32), prod0 & np.uint64(_MASK32)
    hi1, lo1 = prod1 >> np.uint64(32), prod1 & np.uint64(_MASK32)
    return hi1 ^ v1 ^ k0, lo1, hi0 ^ v3 ^ k1, lo0
```

Sobol evaluation is equation (2) vectorised: Gray-code bits select direction
numbers, and a xor reduction sums the selected set:

```python
def _gray_xor_points(direction_ints: np.ndarray, n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.int64)
    gray = idx ^ (idx >> 1)
    bits = ((gray[:, None] >> np.arange(32)) & 1).astype(bool)
    selected = np.where(bits, direction_ints[None, :], np.uint64(0))
    summed = np.bitwise_xor.reduce(selected, axis=1)
    return summed.astype(float) / 4294967296.0
```

The control-variate estimator plugs in the sample slope from (7) — with
`ddof=1` on both factors, so the affine case $f = 3g + 2$ is recovered
exactly rather than to $O(1/n)$:

```python
    if beta is None:
        var_g = float(np.var(gvals, ddof=1))  # match np.cov's ddof=1
        if var_g <= 0.0:
            raise ValueError("control g has zero sample variance")
        slope = float(np.cov(fvals, gvals)[0, 1] / var_g)
    else:
        slope = _finite_number(beta, "beta")
    estimate = float(np.mean(fvals) - slope * (np.mean(gvals) - target))
    return estimate, slope
```

## Complexity

| Variant | Time | Memory |
|:--|:--|:--|
| `pcg64` | $O(n)$, scalar Python loop | $O(n)$ |
| `philox` | $O(n)$, ten vectorised rounds | $O(n)$ |
| `sobol` | $O(n \cdot d \cdot 32)$ bit selection | $O(n \cdot 32)$ bool per dim |
| `halton` | $O(n \cdot d \cdot \log_b n)$ | $O(n \cdot d)$ |
| `latin_hypercube` | $O(n \cdot d \log n)$ argsort | $O(n \cdot d)$ |
| estimators | $O(n)$ function evaluations | $O(n)$ |

## Failure modes

1. **PCG64 seeding is simplified.** State and increment are expanded from
   the seed via splitmix64, not the published PCG seeding procedure, so
   streams differ bitwise from NumPy's PCG64 for the same seed. The
   transition (1) and XSL-RR output are the published core. The scalar
   Python-int loop is also slow; Philox is the bulk sampler here.
2. **Philox keys are likewise splitmix-expanded.** The two 32-bit round
   keys come from splitmix64 outputs, and the counter starts at block zero,
   so streams are internally reproducible but not compatible with
   Random123 seeding conventions.
3. **Sobol is capped at dim 6.** Dimensions 2 to 5 use the Bratley-Fox
   direction numbers and dimension 1 the canonical $v_k = 2^{-k}$;
   dimension 6 uses the primitive polynomial $x^6 + x^3 + 1$ with initial
   values $(1, 1, 3, 3, 21, 33)$, validated on $(t, m, 2)$-net bounds to
   $2^{11}$ points against dimensions 1 to 5 during development. Higher
   dimensions are refused rather than extrapolated — extend `_SOBOL_SPECS`
   from the Joe-Kuo tables to lift the cap. Note also that Sobol includes
   the origin as its first point, unlike Halton.
4. **Halton correlates in high dimensions.** Large prime bases produce
   visible hyperplane structure for the first points; the demo asserts only
   the base-2 van der Corput identity against Sobol dimension 1.
5. **LHS strata are marginal only.** Equation (5) constrains each
   coordinate separately; the joint fill is still random. Scrambled-net or
   orthogonal-array LHS variants are not implemented.
6. **Antithetic helps only under negative covariance.** For a symmetric
   integrand with $f(1-u) = f(u)$ the pair average equals a single draw, so
   half the evaluations are wasted. Equation (6) is the diagnostic.
7. **Plug-in control slopes are slightly biased** at $O(1/n)$ because the
   slope and the means share draws; pass an analytic or pilot `beta` to
   remove it. A wrong `expected_g` biases the estimate linearly in the
   slope, and a constant control is refused.
8. **Common random numbers need positive covariance.** By equation (8),
   negatively correlated integrands get *worse* under coupling. The
   technique compares systems; it does not estimate either one alone.
9. **Dispatcher seeding convention.** `sample_uniform` with `seed=0` gives
   the unshifted Sobol and Halton sequences; any nonzero seed applies a
   digital shift (Sobol) or Cranley-Patterson shift (Halton). The
   pseudorandom engines always consume the seed as given.

## Applications

Reproducible simulation and A/B evaluation harnesses built on PCG64 and
Philox streams, the latter parallelising trivially because the output is a
function of counter and key. Quasi-Monte Carlo integration and
variance-reduced optimisation via Sobol and Halton points. Stratified
experimental design via Latin hypercube. Policy evaluation comparisons and
finite-difference gradient estimates via antithetic pairs, control
variates and common random numbers.

## References

- O'Neill (2014), *PCG: A Family of Simple Random Number Generators for
  Superior Stream Computing Performance*. PCG64, equation (1).
- Salmon, Moraes, Dror and Shaw (2011), *Parallel Random Numbers: As Easy
  as 1, 2, 3*. Philox and counter-based generation.
- Sobol (1967), *On the Distribution of Points in a Cube and the
  Approximate Evaluation of Integrals*. Sobol sequences.
- Bratley and Fox (1988), *Algorithm 659: Implementing Sobol's Quasi-Random
  Sequence Generator*. Direction numbers for dimensions 2 to 5.
- Halton (1964), *On the Efficiency of Certain Quasi-Random Sequences of
  Points in Evaluating Multi-Dimensional Integrals*. Halton sequences,
  equation (4).
- McKay, Beckman and Conover (1979), *A Comparison of Three Methods for
  Selecting Values of Input Variables in the Analysis of Output from a
  Computer Code*. Latin hypercube sampling, equation (5).
- Kahn and Marshall (1953), *Methods of Reducing Sample Error in Monte
  Carlo Computations*. Antithetic and control variates, equations (6)
  and (7).
- Hammersley and Handscomb (1964), *Monte Carlo Methods*. Common random
  numbers and variance reduction in textbook form.
