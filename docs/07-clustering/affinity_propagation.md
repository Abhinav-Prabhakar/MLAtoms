# Affinity propagation

`affinity_propagation.py` · Clustering · Tier 2 · 3 variants

## Intuition

On 240 points in three blobs, the heavily damped variant finds exactly
three exemplars and scores ARI 1.000 in 49 iterations; the default
damping finds four exemplars (ARI 0.873) and the sparse variant
(n_neighbors=40, 17% of similarities finite) also finds four (0.879).
Affinity propagation (Frey & Dueck) treats every point as a potential
exemplar and lets points vote through two message types; points whose
self-evidence is positive become exemplars, and the cluster count is
whatever the preferences support.

## Variants

| Variant | What changes | When it wins |
|:--|:--|:--|
| `ap` | damping 0.5 (or explicit `damping`) | the reference behaviour |
| `damped` | damping 0.9 unless overridden | oscillation-prone data |
| `sparse_ap` | top-$L$ similarities per point | large $n$, $O(n^2)$ too big |

`sparse_ap` is honest about its cost: at $L=20$ on demo-scale data it
scored ARI about 0.31 with twelve exemplars, and only $L=40$ restored
parity with the dense run. Sparsity here is a real approximation, not
a free lunch.

## Derivation

Similarities are $s(i,k) = -\|x_i-x_k\|^2$ off the diagonal, with a
shared *preference* $s(k,k)$ (median off-diagonal similarity by
default, −22.55 in the demo) controlling how many exemplars emerge.
Responsibility says how well $k$ suits $i$ against the best rival:

$$
r(i,k) = s(i,k) - \max_{k' \ne k}\bigl[a(i,k') + s(i,k')\bigr] \qquad (1)$$

Availability says how much other points support $k$ as an exemplar:

$$
a(i,k) = \min\left\{0,\; r(k,k) + \sum_{i' \ne i,k} \max\{0, r(i',k)\}\right\},
\quad a(k,k) = \sum_{i' \ne k} \max\{0, r(i',k)\} \qquad (2)$$

Point $k$ is an exemplar when its self-evidence is positive:

$$
a(k,k) + r(k,k) > 0 \qquad (3)$$

and every point joins $\arg\max_k [a(i,k) + r(i,k)]$ over exemplars.
These are max-product messages on a pairwise factor graph; damping,
$\tilde r \leftarrow \lambda r + (1-\lambda)\hat r$, is what stops the
well-known oscillation between competing exemplars.

## Code walkthrough

The preference defaults to the median off-diagonal similarity:

```python
        if preference is None:
            off = S[~np.eye(n, dtype=bool)]
            pref = float(np.median(off))
        else:
            pref = float(preference)
        np.fill_diagonal(S, pref)
```

Move the preference up and more points become exemplars; this single
scalar *is* the cluster-count knob, which is why the demo prints it.

Responsibility uses only the top two candidates per row — the
non-obvious saving that makes the update vectorised:

```python
        cand = A + S
        # top two candidates per row (allowed entries only; S is -inf out)
        order = np.argsort(-cand, axis=1)
        top1_idx = order[:, 0]
        top1 = cand[np.arange(n), top1_idx]
        top2 = cand[np.arange(n), order[:, 1]] if n > 1 else np.full(n, -np.inf)
        competitor = np.where(
            np.arange(n)[None, :] == top1_idx[:, None],
            top2[:, None],
            top1[:, None],
        )
        R_new = S - competitor
```

For column $k$ the rival maximum is the row's best candidate unless
that best *is* $k$, in which case it is the second best. Spurious
−inf entries (sparse mask) sort last and never win, which is what
keeps `sparse_ap` consistent without special cases.

Sparse masking keeps the $L$ largest off-diagonal similarities:

```python
        score = S.copy()
        np.fill_diagonal(score, -np.inf)
        order = np.argsort(-score, axis=1)
        top = order[:, :L]
        rows = np.repeat(np.arange(n), L)
        allowed[rows, top.ravel()] = True
        return allowed
```

Disallowed entries stay at $-\infty$ in $S$, $R$ and $A$ for the whole
run; the demo asserts `similarities_` finite fraction $\le 41/240$.

## Complexity

Dense AP is $O(Tn^2)$ time and $O(n^2)$ memory per iteration $T$
(one similarity, responsibility and availability matrix each). The
sparse variant keeps the matrices (for API simplicity) but zeroes
most messages; a production sparse implementation would store only
the $\approx nL$ allowed edges. Convergence is declared after `tol`
iterations with an unchanged exemplar set (15 by default; the demo's
default run converged in 35).

## Failure modes

1. **Preference sensitivity.** The median-preference default is a
   heuristic: on demo-scale data, raising the preference from the
   median to −5 or −10 fragments blobs into nine-plus exemplars
   (ARI falls to about 0.34–0.40). Sweep the preference and read the
   exemplar count, do not trust the default blindly.
2. **Oscillation at low damping.** At $\lambda = 0.5$ the demo settles
   on a four-exemplar solution; at 0.9 it finds the clean three.
   Non-convergence (`converged_ == False`) after `max_iter` is the
   diagnostic — raise damping before raising iterations.
3. **Quadratic memory.** $n = 5000$ already means three $5000^2$
   doubles (600 MB). `sparse_ap` as written masks the values but
   still allocates the dense matrices; treat it as a correctness
   reference, not a scaling solution.

## Applications

- **Exemplar-based summarisation.** Points are grouped around actual
  data points (prototypes you can display, play back or label).
- **Unknown cluster count, moderate $n$.** When $k$ is unknown and
  $n$ is in the hundreds-to-thousands, AP trades a preference sweep
  for choosing $k$ up front.
- **Pre-clustering for expensive methods.** AP exemplars are a
  principled subsample: same-basin points collapse onto their
  exemplar.

## References

- Frey & Dueck, *Clustering by Passing Messages Between Data Points*,
  2007, Science — the original affinity propagation paper.
- Givoni & Frey, *The Power of Exemplar-Markers*, 2004, NIPS
  workshop — early extensions and the damping discussion.
- Dueck & Frey, *Non-Metric Preference Relations in Clustering*,
  2007, arXiv — the preference as the cluster-count control.
