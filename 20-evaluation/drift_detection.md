# Drift detection

`drift_detection.py` · Evaluation · Tier 2 · 7 variants

## Intuition

A mean shift of $+1$ planted at step 200 of a 400-point stream is caught
at step `210` by Page-Hinkley, `213` by DDM (on the error stream),
`247` by EDDM and `256` by ADWIN — delays of 10 to 56 samples — while
both ADWIN and Page-Hinkley stay silent on a stationary 400-point
stream. Batch comparisons are blunter but unambiguous: shifting the
current batch by $+0.8$ moves the KS statistic from `0.043` to `0.363`,
PSI from `0.025` to `0.644`, and MMD from `0.0003` ($p = 0.380$) to
`0.0610` ($p = 0.005$).

Every detector here is a bet on what "the same distribution" looks
like over time. ADWIN bets on means inside an adaptive window; DDM and
EDDM bet on the error process of a fixed classifier (they monitor
mistakes, not features); Page-Hinkley accumulates evidence for a mean
change and fires when the accumulation exceeds a height; KS, PSI and
MMD bet nothing about time at all — they compare two batches and report
how far apart they are. The streaming four can react within tens of
samples but must pay for that speed in false alarms; the batch three
are exact two-sample statements that only make sense once a batch is
in hand. Choosing among them is choosing which assumption you can
afford to have violated.

## Variants

| Variant | Input | Statistic | Alarm rule |
|:--|:--|:--|:--|
| `adwin` | stream values | max split mean gap vs bound | gap $>$ bound |
| `ddm` | error stream 0/1 | $p_i + s_i$ vs running min | $\ge$ min $+\,3s_{min}$ |
| `eddm` | error stream 0/1 | mean gap between errors | drops below $0.95 \times$ max |
| `page_hinkley` | stream values | cumulative sum $-$ its minimum | $>$ threshold |
| `ks` | two batches | sup ECDF gap $D$ | $D > D_{crit}(\alpha)$ |
| `psi` | two batches | binned log-ratio sum | $>$ 0.25 |
| `mmd` | two batches | kernel mean-embedding gap | permutation $p < \alpha$ |

Streaming variants (`adwin`, `ddm`, `eddm`, `page_hinkley`) consume one
scalar per `update`; batch variants (`ks`, `psi`, `mmd`) compare the
`fit` reference against `detect(current)`, and inside `run` they buffer
`batch_size` points before comparing, so a single API drives both.

## Derivation

### ADWIN

Keep a window $W$ and, for every split $W = W_0 \cup W_1$, compare the
sub-window means against a bound built from their sampling variances. The
classic ADWIN bound is Hoeffding's for $[0, 1]$-bounded values; this
implementation uses the variance-aware (empirical Bernstein) form so
unbounded streams do not need a range rescaling:

$$
\hat\varepsilon = \sqrt{(v_0/n_0 + v_1/n_1)\,L} + \frac{R\,L}{6m},
\qquad
L = \log\frac{4\lvert W\rvert}{\delta},
\qquad (1)$$

$$
\text{alarm if } \lvert \bar{x}_0 - \bar{x}_1\rvert > \hat\varepsilon
\text{ for some split; drop } W_0 \text{ and keep } W_1.
\qquad (2)$$

Here $v_j, n_j$ are the sub-window variance and size, $R$ the window
range, and $m = n_0 n_1 / (n_0 + n_1)$ the harmonic size in (1). The
$\log \lvert W\rvert$ factor in $L$ pays (roughly) for searching over
splits; shrinking $\delta$ widens the bound and trades delay for calm.

### DDM

DDM watches a classifier's error rate. After $i$ samples with error
rate $p_i$, the standard error is $s_i = \sqrt{p_i(1-p_i)/i}$, and the
minima $(p_{min}, s_{min})$ of $p_i + s_i$ over the run so far anchor
the baseline. Warning fires at $p_{min} + 2s_{min}$ (not implemented as
an event here) and drift at

$$
p_i + s_i \ge p_{min} + 3s_{min}.
\qquad (3)$$

The "3" is doing the multiple-testing work for a test repeated every
sample: it is a $3\sigma$ excursion of a running estimate whose
variance shrinks as $1/i$.

### EDDM

EDDM watches the distances $d$ between successive errors. Drift makes
errors arrive sooner, so $d$ shrinks; with level
$\ell = \bar{d} + 2\,\mathrm{sd}(d)$ and $\ell_{max}$ its running
maximum, drift fires when

$$
\frac{\ell}{\ell_{max}} < 0.95,
\qquad (4)$$

once at least `min_samples` errors have been seen. It needs no error-rate
window tuning and reacts to changes DDM misses when the error rate
itself is stable but its timing is not.

### Page-Hinkley

Accumulate the deviation from the running mean, minus a slack
$\delta_{PH}$ that gives the statistic a slight negative drift under
no change:

$$
g_t = \sum_{s=1}^{t} (x_s - \bar{x}_s - \delta_{PH}), \qquad
\text{alarm if } g_t - \min_{s \le t} g_s > \lambda.
\qquad (5)$$

$g_t - \min g_s$ is the largest upward excursion of the cumulative sum;
under a mean increase it grows roughly linearly at the shift size, so
the delay is about $\lambda / \text{shift}$ (10 samples at
$\lambda = 12$, shift $1$, in the demo).

### KS, PSI and MMD (batch)

The two-sample KS statistic is the largest ECDF gap,

$$
D_{n,m} = \sup_x \lvert \hat{F}_n(x) - \hat{G}_m(x)\rvert, \qquad
\text{alarm if } D_{n,m} >
\sqrt{-\tfrac{1}{2}\log(\alpha/2)}\,
\sqrt{\frac{n+m}{nm}},
\qquad (6)$$

with the asymptotic Kolmogorov p-value reported alongside.

PSI bins the current batch by reference deciles and sums the log-ratio
discrepancy per bin ($a$ = current proportion, $e$ = reference):

$$
\mathrm{PSI} = \sum_{b} (a_b - e_b)\,\log\frac{a_b}{e_b},
\qquad (7)$$

with the conventional (heuristic, see failure mode 3) alarm at
$\mathrm{PSI} > 0.25$.

MMD compares kernel mean embeddings $\mu_P = \mathbb{E}_P[k(x, \cdot)]$
in a reproducing kernel Hilbert space:

$$
\mathrm{MMD}^2 = \mathbb{E}\,k(x,x') + \mathbb{E}\,k(y,y')
- 2\,\mathbb{E}\,k(x,y), \qquad
p = \frac{1 + \#\{\mathrm{MMD}^2_{perm} \ge \mathrm{MMD}^2_{obs}\}}{B + 1},
\qquad (8)$$

with an RBF kernel at the median-heuristic bandwidth and the unbiased
($i \ne j$) within-sample means in the estimator. The permutation
$p$-value in (8) is the alarm rule — no asymptotic threshold is trusted.

## Code walkthrough

ADWIN's bound is (1), evaluated at every split with running prefix sums:

```python
            var_diff = var0 / n0 + var1 / n1
            m = n0 * n1 / (n0 + n1)
            # Empirical-Bernstein-style bound (variance-aware): the classic
            # ADWIN Hoeffding bound assumes values in [0, 1]; scaling it by
            # the window range makes it far too wide on unbounded streams.
            eps = math.sqrt(var_diff * log_term) + (
                value_range * log_term / (6.0 * m)
            )
```

`var_diff` is the variance of $\bar{x}_0 - \bar{x}_1$; the square-root
term is its Bernstein width and the linear term is the range penalty
that keeps the bound valid for heavy-tailed windows. The split with the
largest excess over `eps` wins, and only the right sub-window survives —
that truncation is what resets the detector after an alarm instead of
re-firing on the same change.

DDM is a running-minimum comparison:

```python
        if p + s < self._ddm_p_min + self._ddm_s_min:
            self._ddm_p_min, self._ddm_s_min = p, s
        if p + s >= self._ddm_p_min + 3.0 * self._ddm_s_min:
```

The minima are updated *before* the test against them, with the strict
inequality: the sample that sets a new minimum can never alarm against
itself, which is the subtle line most textbook pseudocode gets wrong in
the other order. After firing, all DDM state resets, so post-change
points form a fresh baseline rather than chasing the old minimum.

EDDM's level test is (4) verbatim, gated on error count:

```python
        if (
            self._eddm_max_level > 0.0
            and level < 0.95 * self._eddm_max_level
        ):
```

The guard on `_eddm_max_level > 0` matters before the first level is
recorded: without it, `level < 0` is false anyway, but the ratio test
against a zero maximum would be a division artefact waiting to happen.
Its distances list is all-history (mean over every gap since reset),
which is why its demo delay (`247`) exceeds DDM's (`213`).

Page-Hinkley is (5) in four lines:

```python
        self._ph_n += 1
        self._ph_sum += value
        mean = self._ph_sum / self._ph_n
        self._ph += value - mean - self.ph_delta
        self._ph_min = min(self._ph_min, self._ph)
```

Subtracting the *running* mean (not a fixed reference mean) is what
makes the statistic self-calibrating on a stationary stream: the
$\delta_{PH}$ slack then only has to beat sampling noise, not level
error. The alarm compares against the running minimum, so a long quiet
spell that drifts the sum down raises the effective bar — the
conservative direction.

KS computes both ECDFs on the pooled support:

```python
    values = np.unique(np.concatenate([ref, cur]))
    cdf_ref = np.searchsorted(np.sort(ref), values, side="right") / ref.size
    cdf_cur = np.searchsorted(np.sort(cur), values, side="right") / cur.size
    stat = float(np.max(np.abs(cdf_ref - cdf_cur)))
```

`side="right"` counts values $\le x$, matching the ECDF definition in
(6) at jump points; using `side="left"` would miss tied jumps and
understate $D$ exactly where discrete data pile up.

MMD precomputes one pooled kernel and permutes only the labels:

```python
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        perm_stat = _mmd2(K, perm[: ref.shape[0]], perm[ref.shape[0]:])
        if perm_stat >= stat:
            hits += 1
```

Recomputing kernels per permutation would cost $B$ squared-distance
matrices; here $B = 199$ permutations cost only index gathers into the
shared $K$, and the $+1$ in (8) keeps $p$ off zero.

Batch variants inside `run` are a buffer, nothing more:

```python
        self._buffer.append(value)
        if len(self._buffer) >= self.batch_size:
            current = np.array(self._buffer)
            self._buffer = []
            return bool(self.detect(current)["drift"])
```

The buffer clears whether or not the batch alarms, so `run` tests
disjoint windows (demo KS buffered alarm at index `149`, i.e. the
window starting at 100 that contains the shifted points) rather than
a sliding comparison that would re-test the same change repeatedly.

## Complexity

Let $n$ be stream length or batch sizes, $w$ the ADWIN window, $B$
permutations.

| Variant | Per update / call | Memory |
|:--|:--|:--|
| `adwin` | $O(w)$ per point (all splits, prefix sums) | $O(w)$ |
| `ddm`, `page_hinkley` | $O(1)$ | $O(1)$ |
| `eddm` | $O(1)$ amortised (level recomputed per error) | $O(\text{\#errors})$ |
| `ks`, `psi` | $O((n+m)\log(n+m))$ per call | $O(n+m)$ |
| `mmd` | $O((n+m)^2)$ kernel $+\,B$ gathers | $O((n+m)^2)$ |

EDDM as implemented recomputes the mean and standard deviation of all
distances on each error, so its per-error cost grows with the error
count; the running versions in the literature keep $O(1)$ sufficient
statistics instead.

## Failure modes

1. **False alarms are the price of speed.** ADWIN with the classic
   Hoeffding bound on unbounded normal data false-alarmed in 15 of 20
   stationary streams in development; the variance-aware bound in (1)
   plus the $\log \lvert W\rvert$ factor is what keeps the demo's
   stationary stream silent. Any streaming detector run long enough
   will eventually alarm on noise — budget the alarm rate, don't
   pretend it is zero.
2. **Delay vs. window size.** ADWIN cannot fire before $2 \times$
   `min_samples` points and its post-change window must outgrow the
   bound in (1); a `min_samples` of 25 and a shift of 0.2σ would take
   hundreds of points. Page-Hinkley's delay is $\approx \lambda /
   \text{shift}$ by construction.
3. **PSI thresholds are folklore.** The 0.1/0.25 cutoffs in (7) come
   from credit-scoring practice, not from a sampling distribution:
   PSI has no $p$-value here, and its scale depends on the binning.
   Treat `psi` as a severity gauge, `ks`/`mmd` as tests.
4. **DDM/EDDM monitor errors, not features.** If the production
   classifier is retrained, DDM's baseline ($p_{min}$) belongs to the
   old model; if labels lag or arrive only for a biased subset, the
   error stream is censored and both detectors are blind. Feature
   drift without error drift (a still-accurate region shifting) is
   invisible to them and visible to KS/MMD on features.
5. **Gradual drift dilutes every statistic.** A slow ramp moves the
   ADWIN window mean, DDM's $p_{min}$, and Page-Hinkley's running mean
   along with the data; all four streaming variants detect abrupt
   changes far sooner than ramps. Batch tests against a fixed reference
   are the gradual-drift tool.
6. **MMD bandwidth and dimension.** The median heuristic in 2-D here is
   benign; in high dimensions pairwise distances concentrate, the
   kernel goes nearly constant, and MMD loses power exactly when drift
   is hardest to see. The permutation $p$-value stays valid — it just
   stops rejecting.
7. **Multiple detectors, multiple chances.** Running all seven in
   production and alarming on any multiplies the false-alarm rate the
   same way peeking does in `ab_testing.py`; pick a primary detector
   and treat the rest as diagnostics.

## Applications

- **Production monitoring.** Page-Hinkley or ADWIN on score/error
  streams; KS/PSI/MMD scheduled over hourly feature batches.
- **Retraining triggers.** DDM/EDDM on a deployed classifier's live
  error stream (where labels exist) decide *when* to refit.
- **Data pipeline checks.** MMD between today's ingest and the training
  reference catches silent schema/feature corruption multivariately.
- **Experiment guardrails.** KS on metric distributions per arm flags
  instrumentation breakage separately from the treatment effect.

## References

- Bifet and Gavaldà, *Learning from Time-Changing Data with Adaptive
  Windowing*, 2007, SIAM International Conference on Data Mining —
  ADWIN, equation (1)'s ancestor.
- Gamma, Medas, Castillo and Rodrigues, *Learning with Drift Detection*,
  2004, Brazilian Symposium on Artificial Intelligence — DDM and (3).
- Baena-García, del Campo-Ávila, Ramos-Jiménez, Liu and Ventura,
  *Early Drift Detection Method*, 2006, Intelligent Data Engineering
  and Automated Learning — EDDM and (4).
- Page, *Continuous Inspection Schemes*, 1954, Biometrika — the
  cumulative-sum idea behind (5).
- Massey, *The Kolmogorov-Smirnov Test for Goodness of Fit*, 1951,
  Journal of the American Statistical Association — (6) and its
  asymptotic critical values.
- Gretton, Borgwardt, Rasch, Schölkopf and Smola, *A Kernel
  Two-Sample Test*, 2012, Journal of Machine Learning Research —
  MMD, equation (8).
- Žliobaitė, *Learning under Concept Drift: an Overview*, 2010 —
  the survey taxonomy (error-based vs. distribution-based detectors)
  this file follows.
