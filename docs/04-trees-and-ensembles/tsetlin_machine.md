# Tsetlin machine — clauses learned by teams of automata

On the demo’s XOR problem (two signal propositions, two noise
propositions, $n = 240$) the plain `classifier` reaches test accuracy 1.000
over 120 epochs with 32 clauses, and its learned positive clauses include
exactly the XOR conjunctions — clauses matching `x0 & ~x1` and `~x0 & x1`
appear among the sample output. `weighted` reaches 0.938 with clause weights
spanning $[2, 16]$; `drop_clause` 0.885 while actually dropping a measured
0.201 of clause-slots during training (target 0.2); `coalesced` 0.810 with
half the automaton teams. The `regressor`, learning 12 target thresholds,
reaches test $R^2$ 0.773. Figures are from the seeded demo in
`tsetlin_machine.py`.

## Intuition

A Tsetlin machine writes a classifier as a vote among conjunctions
(“clauses”) of binary literals. Each clause is chosen not by search but by a
team of two-action automata — one automaton per literal — each holding a
state in $\{1, \dots, 2N\}$: the upper half means “include this literal”,
the lower half means “exclude it”. Learning is local and selfish: when the
machine errs, automata in clauses that fired get rewarded or penalised
toward flipping the clause output, so useful conjunctions crystallise out of
random starts. Half the clauses vote for class 1, half against, and the
signed sum decides. Because everything is propositional, the learned model
reads as a list of readable conjunctions with an exact vote — no weights to
threshold away at the end.

## Variants

| Variant | What changes | Pick it when |
|:--|:--|:--|
| `classifier` | Plain Granmo machine, unit weights | The default; interpretability is the point |
| `weighted` | Integer weight in $[1, \texttt{max\_weight}]$ per clause, learned alongside | Some clauses deserve several votes |
| `drop_clause` | Each clause deactivated per training sample with probability `drop_prob`; full set at prediction | Small data where clauses co-adapt; dropout for clauses |
| `coalesced` | One automaton team per clause pair with a signed weight (single-output reduction) | Half the automata for similar accuracy |
| `regressor` | One binary machine per target threshold; prediction counts thresholds reached | Continuous targets over binary features |

Input must be binary in $\{0, 1\}$ for every variant; continuous features
are refused until thresholded into propositions. The weighted variant's
feedback threshold is $\sum_j w_j / 2$ dynamically; the others use
`threshold` (default $C/2$ for $C$ clauses) as Granmo’s feedback gate, while
prediction compares the signed sum to 0 unless `threshold` was set
explicitly — sparse clause sums rarely reach $C/2$, and the demo's plain
machine is the evidence (perfect separation at 0, 0.455 accuracy at $C/2$).

## Derivation

Let clauses $c_1, \dots, c_C \in \{0, 1\}$ be conjunction outputs on input
$x$, polarities $p_j \in \{+1, -1\}$ (first half $+1$), and weights $w_j$
(unity unless `weighted`/`coalesced`). The score and prediction are

$$
v(x) = \sum_{j=1}^{C} p_j w_j c_j(x), \qquad (1)$$
$$
\hat{y} = 1 \iff v(x) \ge \tau, \qquad (2)$$

with $\tau = 0$ by default. Learning is Granmo's Type I/II feedback, gated
stochastically by the margin to the threshold $T$: on a positive example
feedback fires with probability $\mathrm{clip}((T - v) / (2T), 0, 1)$, and
symmetrically on a negative example, so confident correct predictions
receive almost no feedback. Type I feedback (positive clauses on a positive
example, negative on a negative) rewards firing clauses: included literals
move one state toward deeper inclusion, excluded literals move one state
toward exclusion, each with probability $(s - 1)/s$ where $s$ is the
specificity; a non-firing clause under Type I rarely drops an included
literal (probability $1/s$). Type II feedback is the mirror: on a firing
clause that should not fire, include one currently false literal —
probability $(s - 1)/s$ — which falsifies the clause, and rarely drop an
included literal (probability $1/s$). For $y = 1$, positive clauses receive
Type I and negative clauses Type II, and conversely for $y = 0$.

`weighted` adds a stochastic-search weight update: a firing clause whose
vote was correct gains $+1$ (capped at `max_weight`), one whose vote was
wrong loses $-1$ (floored at 1), each with probability $1/s$. `coalesced`
shares one automaton team per clause with a signed weight $w_j \in
[-\texttt{max\_weight}, \texttt{max\_weight}]$; the state update follows the
weight's sign as if it were the polarity, and the weight update walks
correct votes away from zero and wrong votes toward and through it, so a
shared clause can flip which class it votes for. `drop_clause` zeroes each
clause's contribution per sample with probability $q$ during training and
rescales the gated score by $1/(1 - q)$ (inverted dropout), so the feedback
gate sees the same expected score as full-set prediction. The `regressor`
trains one binary machine per threshold $t_k$ on the unary encoding
$\mathbf{1}[y \ge t_k]$ and predicts

$$
\hat{y} = \text{bin centre of } \sum_{k} \mathbf{1}[v_k(x) \ge 0], \qquad (3)$$

with bins from `linspace` over the target range (top count maps to the
maximum observed target).

## Code walkthrough

Clause evaluation is one line: an included literal must be true, every
excluded literal is ignored — states $(C, 2d)$ broadcast against literals
$x$ and $\lnot x$.

```python
    def _clause_outputs(self, states, lit):
        """Conjunction outputs for states (..., C, L) given literals lit."""
        included = states > self.n_states
        return (~included | lit).all(axis=-1)
```

Type I feedback is the reward table of the derivation, vectorised: firing
clauses move included literals up and excluded literals down with
probability $(s-1)/s$; silent clauses rarely drop an included literal.

```python
        move = np.where(
            true_clause & (rand < reward),
            np.where(included, 1, -1), 0)
        move = np.where(
            false_clause & (rand < 1.0 / self.s) & included, -1, move)
```

Type II is the falsification move — include a false literal so the clause
stops firing, rarely drop an included one:

```python
        move = np.where(
            true_clause & (~included) & false_lit & (rand < reward), 1, 0)
        move = np.where(
            true_clause & included & (rand < 1.0 / self.s), -1, move)
```

`drop_clause` differs from the plain machine by exactly the inverted-dropout
rescaling of the gated score, so training and prediction see the same
expected numbers:

```python
                if self.variant == "drop_clause":
                    # Inverted dropout: rescale so the gate sees the same
                    # expected score as the full clause set used to predict.
                    score_f /= max(1.0 - self.drop_prob, 1e-9)
```

## Complexity

Let $C$ clauses, $d$ features ($2d$ automata per clause), $E$ epochs, $n$
rows, $K$ thresholds for the regressor. One sample costs $O(C d)$ to
evaluate all clauses and $O(C d)$ for the vectorised feedback update, so a
fit is $O(E n C d)$, or $O(E n K C d)$ for `regressor`. Prediction is
$O(C d)$ per row. Memory is the automaton state array, $O(C d)$ integers —
at $C = 1024, d = 1000$ that is about a million states per byte-width, the
budget that limits clause counts on wide inputs.

## Failure modes

1. **Continuous inputs are refused.** Anything outside $\{0, 1\}$ raises at
   fit and predict time. Diagnostic: `ValueError: X must be binary`.
   Threshold features into propositions first; the binning choice is then
   part of the model and deserves the same care as a tree's splits.
2. **Feedback threshold vs prediction threshold confusion.** Granmo's $T$
   gates learning; it is not the prediction cut. Using $C/2$ at prediction
   collapses the demo machine to 0.455 accuracy despite perfect separation
   at 0, because sparse clause sums live in single digits. Diagnostic: good
   training scores, chance-level predictions — check `threshold` was left
   at its default.
3. **Specificity $s$ too small or too large.** $s$ near 2 makes feedback
   coins fair and automata wander; very large $s$ makes Type I almost
   always reward and inclusion probabilities saturate. Diagnostic: clauses
   either never stabilise or freeze as noise conjunctions. The demo's
   $s = 4$ is the usual starting point.
4. **`coalesced` weight-sign oscillation.** A shared clause whose weight
   keeps crossing zero never settles a polarity, and its automaton team
   receives contradictory Type I/II feedback. Diagnostic: `coalesced`
   trailing by 15+ points (0.81 vs 1.00 here) with many weights at
   $\pm 1$. The reduction is a budget trade, not a free win; widen
   `max_weight` or keep separate polarities.
5. **Regressor bins are uniform in target value.** Rare target regions get
   the same thresholds as dense ones, so rare-value accuracy is poor.
   Diagnostic: residuals concentrated at the target extremes. Encode with
   quantile bins if the target is skewed (the code uses `linspace`; note
   this before trusting tail predictions).

## Applications

Tsetlin machines are the right tool when inputs are natively propositional
(text tokens, flags, binarised records), when the deployed artefact must be
auditable Boolean logic, and when hardware-cheap integer automata matter
more than gradient machinery. They are a trap on raw continuous features
(bin first), on problems needing smooth extrapolation, and when clause
counts must grow into the thousands on wide inputs — the $O(Cd)$ state
array is the wall.

## References

- Granmo, O.-C. (2018), *The Tsetlin Machine*. arXiv:1804.01508.
  Type I/II feedback and the threshold gate.
- Glimsdal, S. and Granmo, O.-C. (2021), clause coalescing for the Tsetlin
  Machine. arXiv:2108.07594. Signed-weight clause sharing behind
  `coalesced`.
- Abeyrathna, R. M., Granmo, O.-C. and Rupapara, T. (2020), *The Tsetlin
  Machine for Regression*. Philosophical Transactions of the Royal Society
  A 378:20190363. Unary-threshold regression behind `regressor`.
