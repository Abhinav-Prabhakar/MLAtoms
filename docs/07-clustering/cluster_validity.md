# Cluster validity

`cluster_validity.py` · Clustering · Tier 2 · 6 variants

## Intuition

On the demo's three blobs, the true labelling scores silhouette 0.793
against −0.031 for a shuffled labelling, Davies–Bouldin 0.284 against
18.650 (lower is better), Calinski–Harabasz 1545.5 against 0.7 (higher
is better), and Dunn 0.525 against 0.001. The gap statistic selects
$k=3$ from $k \in \{1,\dots,5\}$ by the 1-SE rule. Internal indices
score a partition from the data alone; the Rand index needs a second
(reference) labelling and is the only external variant here.

## Variants

| Variant | What changes | Direction |
|:--|:--|:--|
| `silhouette` | own-cluster vs nearest rival distance | higher is better |
| `davies_bouldin` | worst-case cluster overlap | lower is better |
| `calinski_harabasz` | between/within scatter trace ratio | higher is better |
| `gap` | log $W_k$ vs uniform reference data | 1-SE rule picks $k$ |
| `dunn` | min separation over max diameter | higher is better |
| `rand_index` | pair agreement vs a reference labelling | higher is better |

Every function here is stateless (`silhouette_score(X, labels)` and
friends); `ClusterValidity` is a thin dispatcher so the variant string
works uniformly across the chapter.

## Derivation

For point $i$ in cluster $C$, let $a(i)$ be its mean distance to the
other members of $C$ and $b(i)$ its minimum mean distance to any other
cluster. The silhouette is

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1] \qquad (1)$$

Davies–Bouldin averages, per cluster, the worst overlap ratio of
scatters to centre separation:

$$
\mathrm{DB} = \frac{1}{K}\sum_{i=1}^{K} \max_{j \ne i}
\frac{S_i + S_j}{M_{ij}} \qquad (2)$$

where $S_i$ is the mean distance to centre $i$ and $M_{ij}$ the centre
separation. Calinski–Harabasz is an $F$-style trace ratio,

$$
\mathrm{CH} = \frac{\mathrm{tr}(B)/(K-1)}{\mathrm{tr}(W)/(n-K)} \qquad (3)$$

with $B$ the between-cluster scatter and $W$ the within-cluster
scatter. Dunn's index is the worst separation over the worst diameter:

$$
\mathrm{Dunn} = \frac{\min_{a \ne b} \delta(C_a, C_b)}{\max_c \Delta(C_c)} \qquad (4)$$

The gap statistic compares $\log W_k$ (within-cluster sum of squares at
$k$) with its expectation under uniform reference data in the bounding
box:

$$
\mathrm{Gap}(k) = \frac{1}{B}\sum_{b=1}^{B} \log W_{kb}^{*} - \log W_k \qquad (5)$$

and picks the smallest $k$ with
$\mathrm{Gap}(k) \ge \mathrm{Gap}(k{+}1) - \mathrm{sd}(k{+}1)$ (the
1-SE rule). The Rand index counts agreeing pairs — together in both
labellings or separate in both — over all pairs; the adjusted form
corrects for chance agreement under the hypergeometric model, which
is why the helper at the bottom of this file is an adjusted Rand.

## Code walkthrough

Silhouette is (1) with a singleton guard:

```python
        own = inverse == inverse[i]
        own[i] = False
        if not own.any():
            out[i] = 0.0
            continue
        a = float(D[i, own].mean())
```

A singleton cluster has no $a(i)$; the convention here is $s(i)=0$
rather than dropping the point, which keeps shapes honest.

The gap statistic draws reference data uniformly from the bounding
box and calls the supplied clustering function on both worlds:

```python
    for pos, k in enumerate(ks):
        w_data = _within_ss(X, np.asarray(cluster_fn(X, k)))
        ref_logs = []
        for _ in range(n_refs):
            ref = rng.uniform(lo, hi, size=X.shape)
            w_ref = _within_ss(ref, np.asarray(cluster_fn(ref, k)))
            ref_logs.append(np.log(max(w_ref, EPS)))
```

Running the *same* `cluster_fn` on reference and real data is the
whole statistic (5): any bias in the clustering routine cancels in
the difference of logs. The demo supplies a small multi-restart Lloyd
routine defined in the file; a single-restart Lloyd lands in bad local
optima often enough to move the selected $k$, which the demo's
restarted version avoids.

The adjusted Rand helper works from the contingency table:

```python
    sum_comb = float(comb2(table).sum())
    row_comb = float(comb2(table.sum(axis=1)).sum())
    col_comb = float(comb2(table.sum(axis=0)).sum())
    total = comb2(float(n))
    expected = row_comb * col_comb / total if total > 0 else 0.0
    maximum = 0.5 * (row_comb + col_comb)
    if maximum == expected:
        return 1.0
    return float((sum_comb - expected) / (maximum - expected))
```

`comb2(v) = v(v-1)/2` counts same-cluster pairs; subtracting the
chance expectation is the one line that separates ARI from the raw
Rand index.

## Complexity

Silhouette and Dunn are $O(n^2)$ for the distance matrix (Dunn adds
$O(n^2)$ diameter scans). Davies–Bouldin and Calinski–Harabasz are
$O(nKd)$ after one pass, dominated by the final centre distances. The
gap statistic multiplies all of its clustering cost by
$(B{+}1) \times |\mathrm{ks}|$ fits — with $B=5$ references and five
candidate $k$ values the demo runs 30 small Lloyd fits.

## Failure modes

1. **Indices reward their own geometry.** Silhouette, CH and DB all
   favour compact spherical clusters; on rings or chains they prefer
   wrong labellings confidently. Dunn is dominated by single pairs —
   one stray point collapses it — which is why its demo contrast
   (0.525 vs 0.001) flatters it more than a noisy dataset would.
2. **Gap depends on the reference.** Uniform-in-a-box reference data
   is a modelling choice: rotated or correlated clusters are charged
   for volume they do not occupy. The 1-SE rule also biases toward
   smaller $k$; the demo's gap curve (−0.127, 0.231, 1.784, 1.476,
   1.437) selects 3, but a flat curve should be reported, not hidden.
3. **Davies–Bouldin blows up on coincident centres.** Two clusters
   with (nearly) equal centroids make $M_{ij} \approx 0$; the
   implementation raises rather than returning `inf`, because a
   silently infinite score reads as a bug downstream.
4. **Rand index inflates with $k$.** The unadjusted index drifts up
   as partitions multiply clusters; use `adjusted_rand_index` for
   comparisons across different cluster counts.

## Applications

- **Choosing $k$.** The gap statistic is the variant here that
  answers "how many clusters" rather than "how good is this one".
- **Comparing clusterings on the same data.** Silhouette/DB/CH give a
  cheap ranking of candidate algorithms before any ground truth
  exists.
- **Scoring against labels.** `adjusted_rand_index` is the demo
  scorer used across this chapter; the file is its home.

## References

- Rousseeuw, *Silhouettes: A Graphical Aid to the Interpretation and
  Validation of Cluster Analysis*, 1987, J. Comput. Appl. Math. —
  the silhouette coefficient.
- Davies & Bouldin, *A Cluster Separation Measure*, 1979, IEEE TPAMI
  — the DB index.
- Calinski & Harabasz, *A Dendrite Method for Cluster Analysis*,
  1974, Communications in Statistics — the variance-ratio criterion.
- Tibshirani, Walther & Hastie, *Estimating the Number of Clusters
  in a Data Set via the Gap Statistic*, 2001, JRSS-B — the gap
  statistic and the 1-SE rule.
- Rand, *Objective Criteria for the Evaluation of Clustering
  Techniques*, 1971, JASA — the Rand index; Hubert & Arabie (1985)
  give the adjustment used here.
- Dunn, *Well-Separated Clusters and Valid T-Separation of a
  Distribution*, 1974, J. Cybernetics — Dunn's index.
