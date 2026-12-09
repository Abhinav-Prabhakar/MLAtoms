# Hypothesis tests

`hypothesis_tests.py` · Evaluation · Tier 2 · 6 variants

## Intuition

Every $p$-value in the demo is checked against brute force or a
textbook table before it is believed. McNemar with discordant counts
$b = 2$, $c = 8$ gives $p = 0.1094$, identical to enumerating all
$2^{10}$ sign patterns. Wilcoxon on eight paired differences gives
$p = 0.0391$, identical to enumerating all sign flips of the ranks.
The permutation test gives $p = 0.03854$ over all 12870 relabellings
of a $8$-versus-$8$ split, again matching brute force exactly. The
machinery checks itself too: $t = 2.306$ on 8 degrees of freedom
returns $p \approx 0.050$, and $\chi^2 = 3.841$ (df 1) and $5.991$
(df 2) return $p \approx 0.050$. Multiplicity is the expensive
lesson: across 2000 null families of 10 tests, Holm keeps the
family-wise error rate at `0.040` while uncorrected testing sits at
`0.402`.

The unifying idea is that a $p$-value is a probability over a
reference distribution implied by the null: signs are fair coins,
labels are exchangeable, ranks are uniform. Where that distribution is
finite (discordant pairs, sign flips, relabellings) it is enumerated
exactly; where it is continuous ($t$, $\chi^2$) it is evaluated from
the regularised incomplete beta and gamma functions by continued
fractions, with no SciPy dependency. Holm then controls the price of
asking several questions at once.

## Variants

| Variant | Null reference | Statistic | $p$-value source |
|:--|:--|:--|:--|
| `mcnemar` | fair discordant coin | $(b-c)^2/(b+c)$ | exact binomial |
| `wilcoxon` | fair sign flips | $W^{+}$ | exact $\le 20$, else normal |
| `permutation` | exchangeable labels | mean difference | exact or Monte Carlo |
| `t_test` | normal means | $t$ (Welch/paired) | incomplete beta |
| `friedman` | uniform in-block ranks | $Q$ | $\chi^2_{k-1}$ tail |
| `holm_bonferroni` | family of nulls | ordered $p$-values | step-down thresholds |

`mcnemar` is the paired-classifier test: only rows where exactly one
model errs carry information. `wilcoxon` is the paired test that
assumes symmetry rather than normality. `permutation` tests any
statistic you can recompute under relabelling, here the mean
difference. `t_test` is the parametric default (Welch by default,
paired on request). `friedman` extends ranks to several treatments
measured on the same blocks. `holm_bonferroni` is not a test of data
but a correction over a family of already-computed $p$-values.

## Derivation

### McNemar

Condition on the $b + c$ discordant pairs (exactly one classifier
wrong). Under the null each discordant pair is equally likely to
favour either classifier, so with $k = \min(b, c)$,

$$
p = 2\sum_{i=0}^{k} \binom{b+c}{i}\left(\tfrac{1}{2}\right)^{b+c},
\qquad
\text{statistic} = \frac{(b - c)^2}{b + c}.
\qquad (1)$$

Rows both models get right or wrong contribute nothing, which is why
the demo's prediction-level and count-level calls agree exactly.

### Wilcoxon signed-rank

Rank the absolute differences (average ranks for ties), let $W^{+}$
be the rank sum of positive differences, $n$ the non-zero count.
Exactly, the null distribution is the distribution of
$\sum_i \varepsilon_i r_i$ over fair signs $\varepsilon_i$; for
$n > 20$ the tie-corrected normal approximation uses

$$
\mu_W = \frac{n(n+1)}{4}, \qquad
\sigma_W^2 = \frac{n(n+1)(2n+1)}{24} -
\sum_{g}\frac{t_g^3 - t_g}{48},
\qquad (2)$$

with a continuity correction toward $\mu_W$. The demo switches at
$n = 20$: enumeration for small samples, approximation beyond.

### Permutation

Pool both samples, recompute the statistic under every relabelling
(or sign flip, paired), and take the tail fraction

$$
p = \frac{\#\{\lvert T^{(\pi)}\rvert \ge \lvert T^{obs}\rvert\}}
{\#\{\pi\}}, \qquad (3)$$

exactly when the count $\binom{n+m}{n}$ (or $2^n$) is at most 20000,
otherwise Monte Carlo with the $(+1)$ correction
$p = (\text{hits} + 1)/(B + 1)$ so $p$ is never reported as zero.

### $t$ and $\chi^2$ tails without SciPy

The two-sided $t$ tail on $\nu$ degrees of freedom is a regularised
incomplete beta,

$$
P = I_{x}\!\left(\tfrac{\nu}{2}, \tfrac{1}{2}\right), \qquad
x = \frac{\nu}{\nu + t^2}, \qquad (4)$$

and the $\chi^2_\nu$ survival function is the regularised upper
incomplete gamma $Q(\nu/2, x/2)$. Both are evaluated by continued
fraction (beta) and series/continued fraction (gamma); the demo's
table-value asserts pin them to $p \approx 0.05$ at the standard
critical values.

### Friedman

Rank within each of $n$ blocks over $k$ treatments, sum ranks per
treatment $R_j$, and form

$$
Q = \frac{12}{nk(k+1)}\sum_{j=1}^{k} R_j^2 - 3n(k+1)
\ \xrightarrow{d}\ \chi^2_{k-1} \quad\text{under } H_0.
\qquad (5)$$

In the demo, planted effects $0, 0.5, 1.0$ over 30 blocks give
$Q = 26.60$, $p = 1.67\times 10^{-6}$, while null blocks give $p = 0.648$.

### Holm step-down

Order the family $p_{(1)} \le \cdots \le p_{(m)}$. Reject
$H_{(1)}, \ldots, H_{(j)}$ and stop at the first failure, where
rejection $j$ requires

$$
p_{(j)} \le \frac{\alpha}{m - j + 1}, \qquad
\tilde{p}_{(j)} = \max_{\ell \le j}\bigl((m - \ell + 1)\,
p_{(\ell)}\bigr)\ \text{clipped to } [0, 1].
\qquad (6)$$

The adjusted values $\tilde{p}$ are monotone by construction (running
maximum), and Holm controls the family-wise error rate at $\alpha$
under arbitrary dependence between tests — the demo's `0.040` versus
`0.402` uncorrected.

## Code walkthrough

The exact Wilcoxon distribution is built by doubling the support per
rank — all $2^n$ sign assignments without an explicit loop over
patterns:

```python
            dist = np.array([0.0])
            for r in ranks:
                dist = np.concatenate([dist, dist + r])
            p_ge = float(np.mean(dist >= w_plus - 1e-12))
            p_le = float(np.mean(dist <= w_plus + 1e-12))
```

Each concatenation adds either $0$ or $r_i$ for the next rank, so
`dist` ends with every subset sum of the ranks once. The two-sided
$p$ doubles the smaller tail, capped at 1.

The $t$ tail is (4) in two lines over the beta continued fraction:

```python
def _t_two_sided_p(t_stat: float, df: float) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t_stat * t_stat)
    return float(_betainc_reg(x, df / 2.0, 0.5))
```

Welch degrees of freedom use the Satterthwaite formula from the two
arm variances, and `_t_ppf` inverts this tail by bisection for
confidence intervals.

Exact permutation enumerates combinations and masks:

```python
            for idx in itertools.combinations(range(pooled.size), a.size):
                mask = np.zeros(pooled.size, dtype=bool)
                mask[list(idx)] = True
                perm_stat = float(pooled[~mask].mean() - pooled[mask].mean())
                if abs(perm_stat) >= abs(stat) - 1e-15:
                    hits += 1
```

The $10^{-15}$ tolerance absorbs floating-point reassociation so the
observed split itself always counts as a hit (demo $p = 0.03854$
includes the observed labelling).

Holm is a sort, a running maximum, and a stop-at-first-failure scan:

```python
        for i, pv in enumerate(sorted_p):
            running = max(running, (m - i) * pv)
            adjusted_sorted[i] = min(running, 1.0)
```

With 0-based $i$, $(m - i)$ is the multiplier in (6); the running
maximum enforces monotonicity of adjusted $p$-values, and the
rejection scan breaks at the first $p_{(j)} > \alpha/(m-j+1)$.

McNemar reduces prediction arrays to discordant counts, then applies
(1):

```python
        wrong_a = a != y
        wrong_b = b_pred != y
        b_count = int(np.sum(wrong_a & ~wrong_b))
        c_count = int(np.sum(~wrong_a & wrong_b))
        return self.run_mcnemar_counts(b_count, c_count)
```

Concordant rows (both right, both wrong) are discarded by the masks,
which is the conditioning step in (1).

## Complexity

Let $n$ be paired size, $n+m$ pooled size, $B$ permutations, blocks
$\times$ treatments for Friedman.

| Variant | Cost | Notes |
|:--|:--|:--|
| `mcnemar` | $O(b + c)$ | exact binomial in log space |
| `wilcoxon` | $O(2^n)$ exact, $O(n\log n)$ approx. | switch at $n = 20$ |
| `permutation` | $O(\binom{n+m}{n})$ exact, $O(B(n+m))$ MC | switch at 20000 |
| `t_test` | $O(n + m)$ | continued fractions $O(1)$ |
| `friedman` | $O(nk\log k)$ | in-block ranks |
| `holm_bonferroni` | $O(m \log m)$ | one sort |

## Failure modes

1. **Exchangeability is the permutation assumption.** Relabelling
   tests are invalid under clustered or time-ordered data where rows
   are not exchangeable; the exact enumeration in (3) then counts
   splits the null never generates. Block or cluster the relabelling
   to match the design.
2. **Wilcoxon tests symmetry, not just location.** With skewed
   paired differences the signed-rank null (symmetric around zero) is
   false even when the median difference is zero; the normal
   approximation in (2) also degrades with many ties or small $n$,
   which is why the exact path exists for $n \le 20$.
3. **McNemar discards most of the data.** Only discordant rows in (1)
   count; two classifiers that agree everywhere return $p = 1$
   regardless of accuracy level. It compares classifiers, it does not
   certify either one.
4. **$t$-tests assume (approximate) normality of the mean.** Welch's
   $t$ is robust at moderate $n$ but the exact beta tail in (4)
   describes the statistic only under normal errors; heavy tails at
   small $n$ understate the true Type-I rate. Permutation on the same
   data avoids the assumption.
5. **Friedman is an omnibus test.** A significant $Q$ in (5) says
   treatments differ somewhere; it does not say which pair does.
   Follow with pairwise Wilcoxon tests under Holm (6), not with
   uncorrected looks at the rank sums.
6. **Holm controls FWER, at a power cost.** The step-down in (6) is
   more powerful than Bonferroni but still conservative when tests
   are strongly correlated, and it answers a family-wise question:
   if the false discovery rate is the target, Holm is the wrong
   correction. It also cannot rescue $p$-values that were themselves
   computed after peeking at the same data.
7. **Monte Carlo $p$-values have simulation error.** Beyond the
   exact-enumeration switch, (3) is estimated from $B$ draws; near
   $\alpha$ the Monte Carlo standard error $\sqrt{p(1-p)/B}$ can
   flip a rejection. The seeded RNG makes runs reproducible, not
   exact.

## Applications

- **Classifier comparison.** McNemar on shared test rows; Wilcoxon or
  paired permutation across folds or seeds when scores are continuous.
- **Small-sample model checks.** Exact permutation and Wilcoxon
  paths avoid asymptotic faith at the sample sizes demos and pilots
  actually have.
- **Multi-arm studies.** Friedman across blocked treatments, then
  Holm-corrected pairwise follow-ups.
- **Metric suites.** Holm over a family of offline metrics before
  any of them is quoted as a win.

## References

- McNemar, *Note on the Sampling Error of the Difference Between
  Correlated Proportions or Percentages*, 1947, Psychometrika —
  equation (1).
- Wilcoxon, *Individual Comparisons by Ranking Methods*, 1945,
  Biometrics Bulletin — the signed-rank test behind (2).
- Fisher, *The Design of Experiments*, 1935, Oliver and Boyd — the
  relabelling idea in (3).
- Welch, *The Generalization of ‘Student’s’ Problem when Several
  Different Populations have Different Variances*, 1947, Biometrika —
  the two-sample $t$ in (4).
- Friedman, *The Use of Ranks to Avoid Charts and Outlier Assumptions
  in Determining the Significance of Differences in Treatments*, 1937,
  Journal of the American Statistical Association — equation (5).
- Holm, *A Simple Sequentially Rejective Multiple Test Procedure*,
  1979, Scandinavian Journal of Statistics — equation (6).
