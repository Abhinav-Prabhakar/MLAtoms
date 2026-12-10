# TabPFN — posterior predictive averaging over a prior of functions

With only 25 context rows, posterior averaging over 1,200 sampled
prior functions reaches AUC 0.759, within 0.008 of the 500-row context
(AUC 0.767, against a 0.500 constant baseline); regression under
`tabpfn_v2` reaches MSE 1.310 against a mean-predictor 2.406, and a
30-row context already gives 1.647. Relabelling the context moves
predictions by 0.332 on average: the context, not any fitted
parameter, determines the answer, which is the in-context claim made
directly. Temperature calibration (fitted temperature 1.492) leaves
Brier score essentially unchanged (0.205 versus 0.201 plain) — an
honest null result recorded below.

## Intuition

TabPFN treats prediction as Bayesian inference over functions. A
prior over data-generating processes is fixed in advance; given a
small labelled context set, each candidate function is weighted by
how likely it makes the context, and predictions are the
likelihood-weighted average. The released model amortises this
integral into a transformer forward pass by meta-training on
synthetic datasets. This implementation evaluates the same integral
explicitly at toy scale — sampling prior functions and weighting them
— with no meta-training and no pretrained weights. Learning is
replaced by conditioning: nothing is trained, everything is
re-weighted per context.

## Variants

| Variant | Task | What changes |
|:--|:--|:--|
| `tabpfn` | binary classification | 1,200 prior MLPs (25% linear, 20% quadratic) |
| `tabpfn_v2` | regression | broader prior: random input subsets, wider hidden layer (16) |
| `in_context` | binary classification | identical core; primary API is `predict_with_context` |
| `calibration` | binary classification | temperature fitted on a held-out slice of the context |

`in_context` and `tabpfn` share code and seeds, hence identical AUC;
the distinction is API emphasis, not mechanism, and the demo prints
both to make that explicit.

## Derivation

### Prior over functions

Each of $S$ sampled functions $f_s$ is a small MLP (or, with
probability 0.25, a linear map; with probability 0.20, a linear map
plus pairwise-product terms):

$$
f_s(x)=\mathrm{relu}(x^{\top}W_{1s}+b_{1s})^{\top}W_{2s}+b_{2s},
\qquad (1)$$

with Gaussian weights scaled by $1/\sqrt{d}$ and $1/\sqrt{h}$. Inputs
and targets are standardised using context statistics.

### Posterior weights and prediction

For context $(x_i,y_i)_{i=1}^{n}$ the log-likelihood of function $s$
under the Bernoulli model (regression: Gaussian with
$\sigma=\texttt{noise\_std}$) gives weights

$$
w_s=\frac{\exp(\ell_s)}{\sum_{r}\exp(\ell_r)},\qquad
p(y\mid x,\mathrm{ctx})=\sum_s w_s\,\sigma(f_s(x)),
\qquad (2)$$

with $\sigma$ the sigmoid and $\ell_s=\max_r\ell_r$ subtracted for
numerical stability. The regression prediction replaces
$\sigma(f_s(x))$ by $f_s(x)$ rescaled to the original target units.
Effective sample size $\mathrm{ESS}=1/\sum_s w_s^2$ is reported
(2.0 here: the posterior concentrates on very few prior functions).

### Temperature calibration

The `calibration` variant refits weights on 80% of the context,
then chooses $T\in\exp([-1.5,1.5])$ minimising held-out log-loss of
$\sigma(\mathrm{logit}(p)/T)$; the fitted $T$ is applied at predict
time (none of the other variants apply it).

## Code walkthrough

### Prior outputs for all functions at once

```python
        hidden = np.maximum(np.einsum("nd,sdh->snh", xs, prior["W1"])
                            + prior["b1"][:, None, :], 0.0)
        out = np.einsum("snh,sh->sn", hidden, prior["W2"]) + prior["b2"][:, None]
```

Equation (1) evaluated for all $S$ functions simultaneously; the
`sdh` einsum is the whole prior in one tensor operation.

### Posterior weights

```python
    @staticmethod
    def _weights(loglik: np.ndarray) -> np.ndarray:
        shifted = loglik - loglik.max()
        probs = np.exp(shifted)
        return probs / probs.sum()
```

Equation (2) including the max-subtraction stabilisation.

### Posterior predictive probabilities

```python
    @staticmethod
    def _posterior_probs(outputs: np.ndarray, weights: np.ndarray):
        return np.sum(weights[:, None] * _sigmoid(outputs), axis=0)
```

The weighted average in (2); regression uses the same weights with
raw outputs instead of sigmoid outputs.

## Complexity

With $S$ prior functions, width $h$, dimension $d$, context size
$n_c$ and query size $n_q$: fitting costs $O(Sn_cd h)$ time and
$O(Sdh)$ memory to store the prior; each prediction costs
$O(Sn_qdh)$. At $S=1{,}200$, $d=4$, $h\le16$ this is milliseconds.
There is no training loop, so cost scales linearly in $S$ where the
released model scales with context length inside attention instead.

## Failure modes

1. **No meta-training, no pretrained weights.** This is the PFN
   integral evaluated by Monte Carlo, not the released transformer.
   The prior here (random MLPs, linear and quadratic maps) is far
   poorer than TabPFN's meta-learned synthetic-data prior, so
   accuracy should not be read as the method's ceiling.
2. **Posterior collapse.** ESS is 2.0 of 1,200: likelihoods over
   hundreds of context rows separate so sharply that effectively one
   function survives. The average is then a single function, and
   $S$ mostly buys insurance against a bad draw.
3. **Calibration did not help here.** Brier 0.205 calibrated versus
   0.201 plain, with $T=1.492>1$ softening already-cautious
   probabilities. Temperature fitting on 20% of 500 rows is noisy;
   expect gains only when the posterior is systematically
   overconfident, which Monte Carlo averaging tends to prevent.
4. **Toy-scale prior families only.** No categorical embeddings,
   missing-value handling, or multi-class likelihood; continuous
   Gaussian context features only. The released model handles all
   three.
5. **Prior misspecification dominates.** If the true function is
   unlike every sampled $f_s$, weights concentrate on the least-bad
   function, not the right one. Wider, more diverse priors help
   linearly in $S$ and cannot fix a wrong family.

## Applications

In-context posterior averaging suits the small-data regime TabPFN
was built for: clinical cohorts, few-shot scoring, and cold-start
recommendation, where a labelled context of tens to hundreds of rows
must produce predictions immediately, with uncertainty, and without
a training pipeline. It is the wrong tool when data are plentiful
enough to train a dedicated model, or when the prior family cannot
express the mechanism (structured, temporal or categorical-heavy
data without adaptation).

## References

- Hollmann, D., Grabinski, T. and Eggensperger, K. (2023),
  *TabPFN: a transformer that solves small tabular classification
  problems in a second*. ICLR. The prior-fitted in-context
  principle, equation (2).
- Hollmann, D., Müller, S., Purucker, L. and Hutter, F. (2025),
  *Accurate predictions on small data with a tabular foundation
  model*. Nature 637:319–326. TabPFN-v2, the regression variant.
- Müller, S., Hollmann, D., Arango, S. P., Grabinski, T. and
  Hutter, F. (2022), *Transformers can do Bayesian inference*.
  ICLR. Prior-data fitted networks behind the integral in (1).
