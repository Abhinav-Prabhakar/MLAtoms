# Rule lists — if-then models you can read out loud

On the demo problem $y = 1$ iff ($x_0$ and $x_1$) or $x_2 = 2$, with $x_3$
pure noise, the covering variants recover the rule exactly: `ripper`,
`decision_list` and `cn2` all reach test accuracy 1.000 with 3, 3 and 3
rules respectively (RIPPER in 2 rules plus its default), and `apriori`
reaches 1.000 with 6 rules. OneR, restricted to majority votes on a single
feature, reaches 0.833 test accuracy and correctly refuses the noise column,
picking $x_2$. The learned decision list reads
"*if $x_2 == 2$ then 1; if $x_1 == 0$ then 0; if $x_0 == 1$ then 1;
otherwise 0*" — a complete description of the classifier in four lines.
Figures are from the seeded demo in `rule_lists.py`.

## Intuition

A rule list is a decision list: try the rules in order, take the first whose
conjunction of literals ($x_j == v$) the row satisfies, else fall back to a
default class. Everything about the model is then inspectable — each rule's
precision on the rows it covers, its support, and exactly which rows fell
through to the default. The five variants differ in how rules are proposed:
one feature at a time (OneR), greedy precision covering (decision list),
beam search over conjunctions (CN2), grow-and-prune against held-out data
(RIPPER), or frequent-itemset mining (Apriori). All five share the
first-match prediction semantics.

## Variants

| Variant | Rule discovery | Pick it when |
|:--|:--|:--|
| `oner` | One feature; majority class per value | A one-line baseline, or screening which feature carries signal |
| `ripper` | FOIL-gain grow on two thirds, Laplace-metric prune on the held-out third, per class | You want short, validated rules and can afford the split |
| `decision_list` | Greedily append the highest-precision literal with enough support | The simplest covering list (Rivest 1987) |
| `cn2` | Beam search over conjunctions by weighted entropy reduction | Conjunctions matter more than single literals |
| `apriori` | Frequent itemsets (size $\le$ `max_conditions`), confidence-sorted | You already think in market-basket items, or want association-rule provenance |

Features must be discrete: a feature with more than `max_categories = 32`
distinct values is refused at fit time rather than learned as one literal
per unique float.

## Derivation

A rule is a conjunction $r = \ell_1 \wedge \dots \wedge \ell_k$ with label
$c$. Its precision and support on the rows it covers are the only two
numbers that matter for ordering:

$$
\mathrm{precision}(r, c) = \frac{|\{i : r(x_i) \wedge y_i = c\}|}{|\{i : r(x_i)\}|}, \qquad (1)$$
$$
\mathrm{support}(r) = |\{i : r(x_i)\}|. \qquad (2)$$

The decision-list variant repeatedly takes the literal maximising
precision (ties broken by fewer covered errors, then larger support),
appending it as a rule and deleting covered rows, until no literal clears
`min_confidence` precision or `min_support` support. CN2 instead scores a
conjunction by support-weighted entropy reduction,

$$
\mathrm{score}(r) = \mathrm{support}(r) \left[ H(\text{parent}) - H(\text{covered}) \right], \qquad (3)$$

keeping a beam of the best `beam_width` partial conjunctions per depth.
RIPPER grows a rule per class by FOIL gain — with $p_0, n_0$ the positive
and negative counts before adding a literal and $p_1, n_1$ after,

$$
\mathrm{FOIL} = p_1 \left[ \log_2 \frac{p_1}{p_1 + n_1} - \log_2 \frac{p_0}{p_0 + n_0} \right], \qquad (4)$$

then prunes literals greedily on a held-out third of the rows by the Laplace
estimate $(hits + 1) / (hits + misses + 2)$, which shrinks precision toward
$\tfrac{1}{2}$ on thin evidence. Apriori mines itemsets meeting
`min_support`, scores each as a class rule by (1) read as confidence, keeps
those at or above `min_confidence`, and emits them in confidence (then
support) order with covered rows removed — first-match makes the ordering
part of the model.

The default class is the majority of rows no rule covers (RIPPER's
convention), falling back to the global majority when rules cover
everything. This matters: RIPPER's two class-1 rules leave a pure class-0
remainder, and a global-majority default would have labelled it 1.

## Code walkthrough

OneR is the whole atom in miniature: per value, majority label; per feature,
the error count; keep the best feature.

```python
            for value in np.unique(X[:, j]):
                mask = X[:, j] == value
                label = _majority(y[mask])
                rules.append((((j, value),), label))
                errors += int((y[mask] != label).sum())
```

The decision list's selection key is (1) with its tie-breaks folded into one
tuple, compared against `min_confidence` before anything is appended:

```python
                label = _majority(y[mask])
                precision = float(np.mean(y[mask] == label))
                covered_err = support * (1.0 - precision)
                key = (precision, -covered_err, support)
```

CN2's score is (3); note the label comes from the covered rows' majority,
but the ranking is by weighted entropy reduction, which is what makes
conjunctions comparable to single literals:

```python
            label_code = int(np.argmax(counts))
            gain = parent - _entropy(counts)
            scored.append((support * gain, conditions,
                           self.classes_[label_code]))
```

RIPPER's grow step is (4) in one line, and only called with a literal that
keeps at least `min_support` rows:

```python
        return float(p1 * (np.log2(after) - np.log2(before)))
```

## Complexity

Let $L$ be the total number of literals ($\sum_j |\text{values}_j|$), $n$
rows, $R \le$ `max_rules` rules emitted. OneR is $O(d \cdot n)$. The decision
list re-scans all literals per rule: $O(R \cdot L \cdot n)$. CN2's beam
search costs $O(\text{depth} \cdot \text{beam} \cdot L \cdot n)$ per rule, the
dominant term when `max_conditions` grows. RIPPER costs
$O(\text{classes} \cdot R \cdot L \cdot n)$ for its grow scans plus prune
passes. Apriori enumerates candidate itemsets level-wise, $O(L^{\le k} n)$
worst case for itemset size $k$ — exponential in `max_conditions`, which is
why the default caps it at 3. Memory is $O(n)$ masks plus the rule list.

## Failure modes

1. **Continuous features are refused, loudly.** A feature with more than
   `max_categories` distinct values raises `ValueError` at fit time.
   Diagnostic: fitting raw floats errors out — discretise into bins first.
   The check exists because one-literal-per-float "rules" would otherwise
   memorise the training set while looking interpretable.
2. **Order is semantics.** Reordering the decision list changes predictions
   on rows covered by more than one rule. Diagnostic: rules that each look
   pure in isolation but a bad test score — an early broad rule is
   shadowing narrow correct ones. Read the list top-down and check each
   rule's precision on its *uncovered remainder*, not on all rows.
3. **RIPPER's prune set can starve a rare class.** A class with few rows
   splits into tiny grow/prune sets, and the Laplace metric then prefers
   vacuously short rules. Diagnostic: a class whose rules have precision 1
   on a handful of rows and never fire on test data. Lower the class's
   `min_support` or accept the decision-list variant for rare classes.
4. **Apriori itemsets explode.** Level-wise candidate generation is
   exponential in itemset size; raising `max_conditions` past 3 on many
   literals makes fit time explode before any rule is scored. Diagnostic:
   fit hanging with no output. Keep `max_conditions` at 3 and raise
   `min_support` instead.

## Applications

Rule lists are the right tool when a human must be able to audit, edit or
justify the classifier — clinical eligibility, policy rules, fraud triage —
and when features are natively categorical (diagnosis codes, basket items).
They are a trap on continuous data (binning throws away the geometry a tree
would use), on interaction-heavy truth beyond `max_conditions` literals per
rule, and anywhere a smooth score is needed rather than a hard first match.

## References

- Rivest, R. L. (1987), *Learning Decision Lists*. Machine Learning 2,
  229–246. The decision-list model.
- Clark, P. and Niblett, T. (1989), *The CN2 Induction Algorithm*.
  Machine Learning 3, 261–283. Beam search over conjunctions.
- Cohen, W. W. (1995), *Fast Effective Rule Induction*. ICML. RIPPER:
  FOIL-gain growing with held-out pruning.
- Holte, R. C. (1993), *Very Simple Classification Rules Perform Well on
  Most Commonly Used Datasets*. Machine Learning 11, 63–90. OneR.
- Agrawal, R. and Srikant, R. (1994), *Fast Algorithms for Mining Association
  Rules*. VLDB. Apriori frequent-itemset mining.
