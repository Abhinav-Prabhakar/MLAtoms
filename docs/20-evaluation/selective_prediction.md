# Selective prediction

`selective_prediction.py` · Evaluation · Tier 3 · 4 variants

## Intuition

On the demo's perfectly calibrated synthetic classifier (confidence
drawn uniform on $[0.55, 0.99]$, correctness a coin at that
confidence), the model is right `0.784` of the time and a fixed
$0.85$-accurate expert `0.837`. Abstaining below $\tau = 0.690$
keeps `0.687` coverage and lifts accepted accuracy to `0.834` — a
gain bought purely by refusing the least confident rows. The
risk–coverage curve prices every other refusal point: risk is `0.082`
at coverage `0.3`, `0.169` at `0.7` and `0.216` at full coverage, with
area `0.127`. Conformal abstention covers its sets at `0.893` against
a nominal `0.900` and answers on the `0.663` singleton rate.
Learning to defer beats both parents: routing each row to whichever
side looks more likely correct gives combined accuracy `0.860` at a
deferral rate of `0.585`.

A forced-choice classifier must spend its errors somewhere; selective
prediction moves the spending decision into the open. The four
variants differ in what justifies a refusal: a confidence cut, the
whole trade-off curve, a conformal coverage guarantee, or a modelled
comparison against a human expert who might do better on exactly the
rows the model finds hard.

## Variants

| Variant | Refusal trigger | Guarantee | Needs expert labels |
|:--|:--|:--|:--|
| `threshold` | confidence $< \tau$ | coverage or risk target | no |
| `risk_coverage` | confidence $< \tau$ | the full curve, AURC | no |
| `conformal_abstain` | set size $\ne 1$ | marginal set coverage | no |
| `learning_to_defer` | expert likelier correct | none (modelled) | yes, at fit |

`threshold` is the operating-point tool: fix a coverage or a risk
budget on held-out data and read off the cut. `risk_coverage` is for
choosing that cut later — it stores the curve and its area (AURC) so
comparisons between models use the whole trade-off, not one point.
`conformal_abstain` replaces the ad-hoc cut with a finite-sample
coverage statement: answer only when the conformal set is a singleton.
`learning_to_defer` is the only variant that can beat the expert, not
just the model, because it routes per row instead of committing to
one side.

## Derivation

### Confidence threshold and coverage

Let $c(x) = \max_k \hat{p}_k(x)$ be the top-class probability and
$\tau$ a cut. Coverage and selective risk are

$$
\phi(\tau) = \mathbb{P}\bigl(c(x) \ge \tau\bigr), \qquad
R(\tau) = \mathbb{P}\bigl(\hat{y} \ne y \mid c(x) \ge \tau\bigr).
\qquad (1)$$

Choosing $\tau$ as an empirical quantile of held-out confidences
targets $\phi$ directly; choosing the largest accepted prefix whose
cumulative error rate stays within budget targets $R$ instead. The
demo's risk-target fit promises `0.150` and lands at `0.162` on fresh
data — the gap is sampling noise in the prefix, not bias.

### Risk–coverage curve and AURC

Sort held-out rows by descending confidence and, after the first $i$,

$$
\text{coverage}_i = \frac{i}{n}, \qquad
\text{risk}_i = \frac{1}{i}\sum_{j \le i}
\mathbf{1}\bigl[\hat{y}_{(j)} \ne y_{(j)}\bigr], \qquad
\mathrm{AURC} = \int_{0}^{1} \text{risk}(u)\,du.
\qquad (2)$$

AURC with the trapezoid rule is a single number that rewards models
whose confidence ranking separates easy from hard rows, independent
of the operating point anyone later picks (demo: `0.127`).

### Conformal abstention

Score calibration rows by $s_i = 1 - \hat{p}_{y_i}(x_i)$ and take the
corrected level $\hat{q}$ at $1 - \alpha$. The prediction set
$\{k : \hat{p}_k(x) \ge 1 - \hat{q}\}$ covers with probability at
least $1 - \alpha$ marginally, and the policy answers exactly when

$$
\lvert C(x)\rvert = 1, \qquad \text{abstain otherwise (empty or not).}
\qquad (3)$$

Empty sets (no class clears the cut) abstain too: a model that
confidently spreads mass nowhere is not a model with an answer. The
demo's set coverage `0.893` at $\alpha = 0.1$ is the marginal
guarantee (3) operating as advertised.

### Learning to defer

Fit two correctness models on held-out rows — features
$[1, c(x), \text{entropy}/\log k, \text{margin}]$ predicting whether
the model, respectively the expert, is right — and defer when

$$
\hat{P}(\text{expert correct} \mid x) >
\hat{P}(\text{model correct} \mid x) + \text{margin}.
\qquad (4)$$

Both sides are plain least-squares fits to 0/1 correctness targets,
clipped to $[0, 1]$ at prediction. Unlike a confidence cut, (4) can
defer on a confident-but-systematically-wrong region (expert
correctness high despite model confidence) and answer on an
unconfident region the expert also misses.

## Code walkthrough

The curve is a confidence sort plus a cumulative error count:

```python
    order = np.argsort(-conf, kind="stable")
    errors = (pred[order] != labels[order]).astype(float)
    cumulative = np.cumsum(errors)
    counts = np.arange(1, P.shape[0] + 1, dtype=float)
```

`stable` sorting gives a deterministic tie order, so the curve (2) is
reproducible for repeated confidences; AURC then trapezoids
`risk` against `coverage` with a prepended origin.

Risk-target selection takes the largest prefix inside budget:

```python
        # target_risk: largest prefix whose cumulative risk stays in budget.
        order = np.argsort(-conf, kind="stable")
        cum_err = np.cumsum(errors[order].astype(float))
        counts = np.arange(1, P.shape[0] + 1, dtype=float)
        risks = cum_err / counts
        ok = np.flatnonzero(risks <= self.target_risk)
```

`ok[-1]` is the last prefix still within budget, and its confidence
becomes $\tau$; if even the first row busts the budget, $\tau$ is set
above every confidence and the policy abstains everywhere rather than
silently relaxing the target.

Conformal abstention calibrates the score $1 - \hat{p}_y$ and answers
only on singletons:

```python
        elif self.variant == "conformal_abstain":
            scores = 1.0 - P[np.arange(P.shape[0]), labels]
            self.qhat_ = _conformal_level(scores, self.alpha)
```

`_conformal_level` applies the $\lceil (n+1)(1-\alpha)\rceil$
correction; at prediction the accepted mask is
`sets.sum(axis=1) == 1` with `sets = P >= 1 - qhat_`, which is (3) —
including abstention on empty sets, since $0 \ne 1$.

Deferral compares two correctness regressions:

```python
        model_score = np.clip(Fs @ self.model_coef_, 0.0, 1.0)
        expert_score = np.clip(Fs @ self.expert_coef_, 0.0, 1.0)
        return model_score, expert_score
```

Features are standardised with fit-set statistics (intercept column
restored to 1), and the comparison in (4) is
`expert_score > model_score + self.margin`. Passing expert labels to
`predict` substitutes them on deferred rows (combined accuracy
`0.860`); without them a deferral is reported as an abstention (`-1`).

## Complexity

Let $n$ fit rows, $m$ predict rows, $k$ classes, $d = 4$ deferral
features.

| Variant | Fit | Predict | Memory |
|:--|:--|:--|:--|
| `threshold`, `risk_coverage` | $O(nk + n\log n)$ | $O(mk)$ | $O(n)$ curve |
| `conformal_abstain` | $O(nk + n\log n)$ | $O(mk)$ | $O(n)$ scores sorted |
| `learning_to_defer` | $O(nk + nd^2)$ | $O(mk + md)$ | $O(d)$ coefficients |

All costs are dominated by reading the probability matrix; the
policies themselves are sorts and one least-squares solve.

## Failure modes

1. **Miscalibrated confidence breaks `threshold`.** The cut $\tau$ is
   a quantile of held-out confidences, so coverage targets survive
   miscalibration, but risk targets do not: if confidence stops
   ranking correctness on new data, the accepted prefix at budget
   `0.150` can carry risk well above it (the demo's honest `0.162`
   is the benign, sampling-noise version).
2. **Confidence need not rank correctness.** AURC in (2) only rewards
   ranking quality. An overconfident model that ranks badly puts its
   errors in the accepted set first, and every variant here inherits
   that ranking; recalibration (temperature scaling) is upstream of
   this atom, not inside it.
3. **Conformal fit data must be held out.** Fitting $\hat{q}$ on
   training predictions understates $s_i = 1 - \hat{p}_{y_i}$ and the
   sets in (3) undercover silently. The marginal guarantee also says
   nothing per class or per subgroup — singleton rate and coverage
   trade off differently across groups.
4. **Small calibration sets quantise $\hat{q}$.** Below a few hundred
   rows the corrected level jumps between order statistics, so
   singleton rates move in coarse steps as $\alpha$ changes.
5. **Deferral models learn the fit-set expert.** The correctness
   regressions in (4) encode how this expert behaved on held-out
   rows; a different expert, or one whose skill drifts, invalidates
   the routing. Least squares on 0/1 targets can also extrapolate
   outside $[0, 1]$ — hence the clipping — and its scores are rankings,
   not calibrated probabilities.
6. **Abstention is not free.** Coverage `0.687` at $\tau = 0.690$
   means 31% of traffic needs a fallback path. A policy tuned for
   accuracy alone can defer so much that the human queue becomes the
   bottleneck; the risk–coverage curve (2) is the tool for pricing
   that, which is why it is stored even in `threshold` fits' sibling
   variant.

## Applications

- **Human-in-the-loop triage.** `learning_to_defer` routes rows to
  reviewers where the expert is modelled to win, and measures the
  routing on held-out data before deployment.
- **Risk-budgeted serving.** `threshold` with a `target_risk` when a
  downstream process priced errors and the coverage is whatever it
  is.
- **Model comparison.** AURC (2) as the ranking-quality metric when
  models will each run at their own operating point.
- **Guaranteed-coverage filtering.** `conformal_abstain` when a
  regulator or SLA needs a stated coverage level with an abstention
  escape hatch.

## References

- Chow, *On Optimum Recognition Error and Reject Tradeoff*, 1970,
  IEEE Transactions on Information Theory — the original
  error–reject trade-off behind (1).
- Geifman and El-Yaniv, *Selective Classification for Deep Neural
  Networks*, 2017, NeurIPS — confidence-thresholded rejection and
  the risk–coverage view in (2).
- Vovk, Gammerman and Shafer, *Algorithmic Learning in a Random
  World*, 2005, Springer — the conformal sets behind (3).
- Madras, Pitassi and Zemel, *Predict Responsibly: Improving Fairness
  and Accuracy by Learning to Defer*, 2018, NeurIPS — learning to
  defer, equation (4)'s setting.
- Mozannar and Sontag, *Consistent Estimators for Learning to Defer
  to an Expert*, 2020, ICML — the consistency conditions a deferral
  rule (4) should meet.
