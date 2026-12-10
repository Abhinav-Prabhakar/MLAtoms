# Feature engineering — encodings and interactions for tabular rows

A ridge on raw features (categorical codes passed through as numbers)
reaches MSE 1.815 on data whose signal is
$1.5x_0 + 0.9x_0x_1 + \mathrm{effect}(c) + \mathrm{step}(x_2)$ plus a
missingness bonus. Replacing the encodings alone, with the same ridge,
moves test MSE (mean predictor 4.271) to:

| Variant | Output width | Ridge MSE |
|:--|--:|--:|
| `target_encoding` | 4 | 1.422 |
| `count_encoding` | 4 | 1.833 |
| `hashing` | 11 | 1.407 |
| `interactions` | 7 | 1.204 |
| `missing_indicator` | 8 | 1.600 |
| `binning` | 4 | 2.096 |

`interactions` wins because the $x_0x_1$ term is handed to the ridge
explicitly; `target_encoding` and `hashing` win because the category
effects here ($-1.0, 1.2, -0.4, 0.9$) are not monotone in the code, so
the raw-number ridge cannot represent them. `binning` still beats the
mean predictor by half, but discarding within-bin order costs more
than the step shape gains. All encoders are fitted on the 800 training
rows only.

## Intuition

Most tabular wins are representation wins. A linear model can only use
a categorical column if each level arrives as its own number; a
nonlinear effect of a numeric column can only be used if the column is
cut into pieces or multiplied by its partners; and a missing value is
information, not an absence of it, when the act of going missing
correlates with the target. The six encodings here are the standard
ways to make those three facts visible to a downstream model, and they
differ mainly in what they assume: stationarity of level effects
(target), informativeness of frequency (count), bounded memory
(hashing), low-order structure (interactions), informative missingness
(indicators), and piecewise-constant shape (binning).

## Variants

| Variant | What changes | When it is the right tool |
|:--|:--|:--|
| `target_encoding` | category replaced by smoothed mean target | few levels, stable level effects, regression |
| `count_encoding` | category replaced by training count | frequency itself is the signal |
| `hashing` | category expanded to a hashed one-hot block | many levels, bounded width matters |
| `interactions` | all numeric pairwise products appended | linear downstream model, product terms plausible |
| `missing_indicator` | median-filled columns plus NaN flags | missingness is informative |
| `binning` | numeric columns replaced by quantile-bin indices | step-shaped effects, linear downstream model |

Two warnings apply to every row. First, the encoder must be fitted on
training rows only; a target encoding fitted on test rows leaks the
answer. Second, `target_encoding` fitted on the same rows a downstream
model then trains on leaks within the training set — smoothing (below)
mitigates but does not remove this; out-of-fold encodings are the
standard repair and are not implemented here.

## Derivation

### Smoothed target encoding

For level $c$ with count $n_c$ and mean target $\bar{y}_c$, the
encoding shrinks toward the global mean $\bar{y}$ with a pseudo-count
$m$ (`smoothing`):

$$
\hat{t}_c=\frac{n_c\bar{y}_c+m\bar{y}}{n_c+m},
\qquad (1)$$

so a level seen once contributes mostly the global mean, and a level
seen a thousand times contributes its own mean. Unseen levels map to
$\bar{y}$ exactly.

### Count encoding and hashing

Count encoding replaces the level by $n_c$ itself (0 for unseen
levels). Hashing instead maps the level deterministically into a
fixed-width block,

$$
h(c)=\left((2654435761\,c+40503)\bmod 2^{32}\right)\bmod H,
\qquad (2)$$

with $H$ the `hash_dim`, and sets that one coordinate to 1. Collisions
(two levels sharing a coordinate) are the price of bounded width.

### Interactions and binning

`interactions` appends $x_jx_k$ for every numeric pair $j<k$, giving
width $d+\binom{d_{\mathrm{num}}}{2}$. `binning` replaces $x_j$ by its
quantile-bin index under edges fitted on training rows, a
piecewise-constant basis with $n_{\mathrm{bins}}$ pieces.

## Code walkthrough

### Smoothed target table

```python
                    smoothed = (count * mean + self.smoothing * self.global_mean_)
                    smoothed /= count + self.smoothing
                    table[int(level)] = float(smoothed)
```

Equation (1) computed level by level at fit time; the non-obvious
choice is that unseen levels never enter the table, so `transform`
falls back to `global_mean_` by dictionary default.

### Hashing block

```python
                block = np.zeros((n, self.hash_dim))
                for row in range(n):
                    block[row, _hash_index(imputed[row, j], self.hash_dim)] = 1.0
                blocks.append(block)
```

One hot per category, exactly (2); block rows therefore always sum
to 1, which the demo asserts.

### Binning transform

```python
        if self.variant == "binning":
            for j in num_cols:
                edges = self.bin_edges_[j]
                out[:, j] = np.searchsorted(edges, imputed[:, j]).astype(float)
```

Quantile edges come from `fit`, so test rows outside the training
range land in the end bins rather than extrapolating.

## Complexity

With $n$ rows, $d$ columns, $d_c$ categorical columns of width $H$,
and $B$ bins: fitting is $O(nd)$ for medians and target tables plus
$O(nd\log n)$ for quantile edges under `binning`. Transform is $O(nd)$
except `hashing` at $O(nd_cH)$ memory for the blocks and
`interactions` at $O(n\binom{d_{\mathrm{num}}}{2})$ output size. The
encoders store $O(d)$ medians, one table per categorical column, and
$O(dB)$ bin edges.

## Failure modes

1. **Target leakage.** Equation (1) is fitted on the training rows.
   Training a downstream model on encodings of its own targets
   inflates training fit and can badly distort test performance for
   rare levels; the smoothing pseudo-count $m=10$ here only softens
   this. This toy implementation has no out-of-fold encoding: that
   simplification is the honest gap to production practice.
2. **Count encoding is noise when frequencies are uniform.** Here it
   scores 1.833 against the raw ridge's 1.815 — the counts carry no
   signal, so the column is wasted width. It only earns its place
   when frequency itself predicts the target.
3. **Hash collisions merge levels.** With $H=8$ buckets and 4 levels
   collisions are possible in principle; at production scale (thousands
   of levels), merged levels share one coefficient and bias each
   other. Widen $H$ or check the collision rate.
4. **Binning throws away order and extrapolates flat.** Quantile bins
   represent a step effect well (the demo's $x_2$ step) but a linear
   effect poorly, and out-of-range test values saturate in the end
   bins. MSE 2.096 here versus 1.407 for hashing shows the cost.
5. **Indicators cannot distinguish causes.** A missingness flag helps
   when missingness is informative (1.600 here) and merely adds width
   when values are missing completely at random; it also says nothing
   about how to fill the value, only that it was missing.

## Applications

Target encoding is the default first move for low-cardinality
categoricals in gradient-boosted and linear stacks, with out-of-fold
fitting in production. Hashing is the streaming/high-cardinality
escape hatch (the hashing trick). Interaction features are cheap
insurance for linear models and usually redundant for trees, which
find products themselves. Indicators belong wherever a pipeline
already median-imputes. Binning suits monotone-constrained and
scorecard-style models that consume bin indices directly.

## References

- Micci-Barreca, D. (2001), *A preprocessing scheme for
  high-cardinality categorical attributes in classification tasks*.
  SIGKDD. Smoothed target encoding, equation (1).
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A. and Attenberg,
  J. (2009), *Feature hashing for large scale multitask learning*.
  ICML. The hashing trick, equation (2).
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. and
  Gulin, A. (2018), *CatBoost: unbiased boosting with categorical
  features*. NeurIPS. Ordered target statistics that avoid the
  leakage in failure mode 1.
