# Fairness metrics

`fairness.py` · Evaluation · Tier 3 · 5 variants

## Intuition

The demo builds two groups row by row, so every headline is known by
construction before the code runs. Group A catches 80 of 100 positives
with 10 false alarms (selection `0.450`); group B catches 60 with 20
false alarms (selection `0.400`). The readings follow exactly:
demographic parity difference `0.0500`, equal opportunity difference
`0.2000`, equalized odds headline `0.2000` (driven by the TPR gap,
with a separate FPR gap of `0.100`), and disparate impact `0.8889` —
above the four-fifths line, so `four_fifths_met` is true. Sharpening
group B to selection `0.225` drops disparate impact to `0.500` and
flips the verdict. Calibration tells a different story on a second
constructed set: group A is exactly calibrated (ECE `0.000`) while
group B's scores sit 0.2 above their true rates (ECE `0.180`, mean
gap `0.180`).

All five variants read the same per-group tables — selection rates,
true and false positive rates, prevalence, and calibration — and
differ only in which equality they demand. The demo's two groups
already show why the choice matters: selection rates nearly match
(`0.450` versus `0.400`) while error rates differ by twenty points,
so a parity-passing system can still be unequal conditional on the
truth.

## Variants

| Variant | Equality demanded | Headline statistic |
|:--|:--|:--|
| `demographic_parity` | selection rates equal | max − min selection rate |
| `equal_opportunity` | TPRs equal | max − min TPR |
| `equalized_odds` | TPRs and FPRs equal | max(TPR gap, FPR gap) |
| `calibration_by_group` | scores mean the same per group | worst-group ECE |
| `disparate_impact` | selection ratio near 1 | min / max selection rate |

`demographic_parity` ignores labels entirely: it asks whether the
decision rate itself differs. `equal_opportunity` conditions on the
positive class only. `equalized_odds` conditions on both classes, so
it is the strictest of the rate-based three. `disparate_impact` is
the legal four-fifths ratio of `demographic_parity` expressed as a
ratio rather than a difference. `calibration_by_group` is the odd one
out: it inspects the scores, not the thresholded decisions, and asks
whether a score of 0.7 means a 70% event rate in every group. One
`fit` computes all of them; `variant` only chooses which number is
also exposed as the headline `statistic`.

## Derivation

### Group rates

For group $g$ with prevalence $\pi_g = \mathbb{P}(y = 1 \mid g)$,
selection rate, true and false positive rates are

$$
\mathrm{sel}_g = \mathbb{P}(\hat{y} = 1 \mid g), \quad
\mathrm{TPR}_g = \mathbb{P}(\hat{y} = 1 \mid y = 1, g), \quad
\mathrm{FPR}_g = \mathbb{P}(\hat{y} = 1 \mid y = 0, g),
\qquad (1)$$

with $\mathrm{sel}_g = \pi_g\,\mathrm{TPR}_g +
(1 - \pi_g)\,\mathrm{FPR}_g$ identically. That identity is the source
of most fairness tension: equal TPRs and FPRs force selection rates
to differ whenever prevalences differ.

### Parity differences and the four-fifths ratio

$$
\Delta_{DP} = \max_g \mathrm{sel}_g - \min_g \mathrm{sel}_g, \qquad
\mathrm{DI} = \frac{\min_g \mathrm{sel}_g}{\max_g \mathrm{sel}_g},
\qquad \mathrm{DI} \ge 0.8\ \text{(four-fifths rule)}.
\qquad (2)$$

$\Delta_{DP}$ is labelled `demographic_parity`; the ratio is
`disparate_impact`. Note the asymmetry when no group is ever
selected: the ratio is defined as 1.0 (equal emptiness) rather than
$0/0$.

### Equal opportunity and equalized odds

$$
\Delta_{TPR} = \max_g \mathrm{TPR}_g - \min_g \mathrm{TPR}_g, \qquad
\Delta_{EO} = \max\bigl(\Delta_{TPR}, \Delta_{FPR}\bigr).
\qquad (3)$$

`equal_opportunity` headlines $\Delta_{TPR}$; `equalized_odds`
headlines the worse of the two gaps in (3). Both are undefined for a
group with no positive (resp. negative) labels when the variant needs
them, and `fit` refuses rather than returning `nan` silently.

### Calibration by group

Per-group expected calibration error over $B$ equal-width bins is

$$
\mathrm{ECE}_g = \sum_{b=1}^{B} \frac{n_{g,b}}{n_g}\,
\bigl\lvert \bar{y}_{g,b} - \bar{s}_{g,b}\bigr\rvert, \qquad
\text{headline} = \max_g \mathrm{ECE}_g,
\qquad (4)$$

alongside the signed mean gap
$\bar{s}_g - \bar{y}_g$ per group. In the demo, group B's scores are
shifted up by 0.2 with one level clipped at zero, giving ECE
`0.180` — exactly the mean gap, because every occupied bin is off in
the same direction.

## Code walkthrough

Per-group rates are one mask loop over the sorted unique groups:

```python
        for g in unique_groups:
            mask = groups_arr == g
            key = g.item() if hasattr(g, "item") else g
            selection[key] = float(np.mean(y_pred[mask]))
            prevalence[key] = float(np.mean(y[mask]))
            pos = mask & (y == 1)
            neg = mask & (y == 0)
```

`pos`/`neg` are the conditioning sets in (1); a group with none of a
class gets `nan` for that rate, which the TPR-based variants then
refuse on (next snippet) instead of propagating quietly.

The refusal guard for undefined TPR/FPR groups:

```python
                if np.isnan(tpr[key]):
                    raise ValueError(
                        f"group {key!r} has no positive labels; "
                        "TPR-based metrics are undefined there"
                    )
```

`equalized_odds` repeats the same check for `fpr` under the
corresponding message. Demographic-parity variants skip the guard
because (2) never conditions on $y$.

Headlines are differences and ratios over the table in (2) and (3):

```python
        max_sel = float(sel_values.max())
        ratio = float(sel_values.min() / max_sel) if max_sel > 0 else 1.0
        tpr_diff = float(np.nanmax(tpr_values) - np.nanmin(tpr_values))
        fpr_diff = float(np.nanmax(fpr_values) - np.nanmin(fpr_values))
```

`nanmax`/`nanmin` keep the non-TPR variants computable when a group
lacks positives; the ratio falls back to 1.0 when nothing is ever
selected, as (2) states.

ECE is a binned weighted gap, (4) verbatim:

```python
def _ece(scores: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(scores, edges[1:-1]), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    score_sum = np.bincount(idx, weights=scores, minlength=n_bins)
    pos_sum = np.bincount(idx, weights=y.astype(float), minlength=n_bins)
    keep = counts > 0
    gaps = np.abs(pos_sum[keep] / counts[keep] - score_sum[keep] / counts[keep])
    return float(np.sum(counts[keep] / scores.size * gaps))
```

Empty bins are dropped (`keep`) rather than contributing a $0/0$;
weighting by $n_{g,b}/n_g$ is what makes the demo's shifted group
read exactly `0.180`.

Probability scores become decisions at the configured threshold, but
binary `{0, 1}` scores bypass it:

```python
        is_binary_scores = bool(np.all(np.isin(score_arr, [0.0, 1.0])))
        y_pred = score_arr.astype(int) if is_binary_scores else (
            score_arr >= self.threshold
        ).astype(int)
```

This asymmetry matters: outsourced binary decisions are reported as
given, while probability outputs are re-thresholded — the demo checks
that `{0.3, 0.7}` scores reproduce the binary rates at the default
$0.5$ cut.

## Complexity

Let $n$ rows and $G$ groups. `fit` is $O(nG + n)$: one mask pass per
group for rates, plus $O(n)$ for ECE binning via `bincount`. Memory
is $O(G)$ for the report tables beyond the inputs. There is no
optimisation and no randomisation, so reports are exact functions of
the input tables.

## Failure modes

1. **The criteria conflict.** By the identity under (1), equalized
   odds and demographic parity cannot both hold when prevalences
   differ and prediction is imperfect; calibration by group conflicts
   with equalized odds except in degenerate cases. A report that
   passes one variant is not evidence it passes another — the demo's
   groups pass four-fifths while failing a 0.05 TPR-gap tolerance by
   a factor of four.
2. **Small groups, noisy rates.** A TPR difference from 12 positives
   has a standard error around 0.14; the headline differences in (3)
   are point estimates with no intervals attached. Treat gaps near
   tolerance with group counts in hand, not from the headline alone.
3. **Undefined rates in single-class groups.** A group with no
   positives has no TPR; `equal_opportunity`/`equalized_odds` refuse
   (by design), but parity variants still report gaps over `nanmax`
   reductions. Audit group label counts before quoting any headline.
4. **Threshold dependence.** Rate-based variants (1)–(3) move with
   `threshold`; only `calibration_by_group` is threshold-free. A
   threshold tuned on the pooled data can manufacture or erase a
   parity gap, and the report does not search over thresholds.
5. **ECE binning choices.** Equal-width bins in (4) can hide
   miscalibration inside a wide bin or exaggerate it in sparse tails;
   `n_bins` is a modelling choice, not a detail. The signed mean gap
   is reported alongside ECE because ECE alone loses direction.
6. **Binary and group-label simplifications.** Only binary outcomes
   and flat group labels are supported — no multiclass, no thresholds
   per group, no intersectional groups beyond what the caller encodes
   in `groups`. Encoding intersectionality by hand works, but group
   sizes shrink and failure mode 2 bites harder.
7. **Four-fifths is a screen, not a proof.** DI $\ge 0.8$ in (2) is a
   regulatory rule of thumb on selection rates; it says nothing
   about conditional error rates, and a system can pass it while
   $\Delta_{TPR}$ is large, exactly as in the demo (`0.8889` with a
   `0.2000` TPR gap).

## Applications

- **Pre-launch fairness audit.** One `fit` produces the full table;
  the variant headline matches whichever criterion the governing
  policy names.
- **Adverse-impact screening.** `disparate_impact` with the
  four-fifths verdict for hiring/credit-style selection rates.
- **Error-rate monitoring.** Per-group TPR/FPR gaps tracked over time
  as the `equalized_odds` components, not just the headline max.
- **Score calibration sign-off.** Per-group ECE and mean gaps before
  probabilities are shown to users or downstream thresholds differ
  by policy.

## References

- Dwork, Hardt, Pitassi, Reingold and Zemel, *Fairness Through
  Awareness*, 2012, ITCS — group fairness definitions behind (1).
- Hardt, Price and Srebro, *Equality of Opportunity in Supervised
  Learning*, 2016, NeurIPS — equal opportunity and equalized odds,
  equations (2)–(3).
- U.S. Equal Employment Opportunity Commission, *Uniform Guidelines
  on Employee Selection Procedures*, 1978 — the four-fifths rule in
  (2).
- Chouldechova, *Fair Prediction with Disparate Impact: A Study of
  Bias in Recidivism Prediction Instruments*, 2018, FAT* — why
  calibration and error-rate parity conflict.
- Kleinberg, Mullainathan and Raghavan, *Inherent Trade-Offs in the
  Fair Determination of Risk Scores*, 2017, ITCS — the impossibility
  behind failure mode 1.
- Guo, Pleiss, Sun and Weinberger, *On Calibration of Modern Neural
  Networks*, 2017, ICML — ECE as in (4).
