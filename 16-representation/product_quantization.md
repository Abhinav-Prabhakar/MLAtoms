# Product quantisation — codebooks, ADC and inverted files

Product quantisation turns a vector into a short sequence of integers. The
vector is split into subspaces, each subspace gets a small codebook trained by
k-means, and every vector is stored as the index of its nearest centroid in
each codebook. A 16-dimensional float32 vector is 512 bits; four subspaces
with 32 centroids each give 20 bits, a 25.6:1 reduction. The reconstruction
error is a knob that trades memory for recall.

This atom implements five variants. `pq` is the explicit
reconstruct-and-compare baseline. `adc` computes the same distances through
lookup tables, one table per subspace. `symmetric` also encodes the query and
uses a table of centroid-to-centroid distances. `opq` learns an orthogonal
rotation before splitting so that the subspaces carry more balanced variance.
`ivf_pq` adds a coarse quantiser and stores PQ codes for residuals inside
inverted lists.

The demo uses 240 synthetic vectors in 16 dimensions, built from four latent
factors with decaying scale, and 60 held-out queries. Four subspaces of four
dimensions with 32 centroids per subspace give 20-bit codes. Reconstruction
RMSE is 3.63 against a root-mean-square vector norm of 11.96, and recall@10 is
0.748. ADC reproduces the reconstructed distances with mean absolute gap
2.1e-14 and returns exactly the same neighbours. Encoding the query as well
shifts squared distances by 46.0 on average and drops recall to 0.625. OPQ
lowers RMSE to 2.54 and raises recall to 0.810. IVF-PQ with eight coarse lists
probes 14.6% of the database at one list and reaches recall 0.628; probing all
eight lists reaches 0.847. All 28 malformed calls are refused.

## Intuition

A codebook is a shared vocabulary of typical blocks. If a vector has 16
coordinates, split it into four blocks of four. For each block, learn 32
prototypes from the training set. To encode a new vector, replace each block
by the index of its nearest prototype. The vector becomes four integers, each
in the range 0 to 31, and the decoder concatenates the chosen prototypes. This
is vector quantisation applied independently to pieces of the vector, hence
product quantisation: the product of the four codebooks is a codebook of
\(32^4=1{,}048{,}576\) centroids, but it is never enumerated.

The reason to split is cost. A single codebook with 32 centroids in 16
dimensions would be very coarse: 32 prototypes cannot cover 16 dimensions
well. A codebook with a million centroids would fit better but cost a million
distance computations per vector. Four codebooks of 32 give a million
effective centroids from 128 stored centroids and four codes per vector. The
catch is the independence assumption: each block is encoded without seeing the
others, so the effective codebook is a product set, not an arbitrary one.
Correlated blocks waste code capacity. OPQ addresses that by rotating the
vector first.

Distances have two flavours. In asymmetric distance computation the query
stays exact and only the database vectors are encoded. For each subspace,
compute the distance from the query block to all 32 centroids once, then sum
four table entries per database code. In symmetric distance computation the
query is encoded too, so both sides are centroids and a precomputed
centroid-to-centroid table is enough. Symmetric is cheaper per comparison and
slightly less accurate, because the query has already lost information before
the comparison starts.

The inverted file adds a second level. A coarse quantiser with a few hundred
centroids partitions the database; each vector is assigned to one list, and
PQ encodes the residual from the coarse centroid. A query visits only the
`nprobe` nearest lists. The coarse centroid removes the global part of the
vector, so the residual is easier to quantise, and the list structure turns a
full scan into a scan of a fraction of the data. Recall depends on both the PQ
code and the number of lists probed; those are separate budgets.

Reconstruction error and retrieval recall are not the same thing. A codebook
that minimises squared reconstruction error may still reorder near neighbours,
especially when the data is anisotropic. The demo reports both because a low
RMSE helps but is not sufficient. It also reports the fraction of the
database actually scanned, because that is the cost that IVF is buying.

## Variants

| variant | query | score | strength | weakness |
|:--|:--|:--|:--|:--|
| `pq` | raw | squared L2 reconstruction | simple, exact baseline | decodes every code |
| `adc` | raw | squared table L2 | fast per comparison | one table per query |
| `symmetric` | encoded | squared L2 | cheapest per comparison | extra query error |
| `opq` | raw | squared table L2 after rotation | better subspaces | rotation training |
| `ivf_pq` | raw | squared residual table L2 | scans a fraction | list imbalance |

- **`pq`** — train one codebook per subspace, encode, and reconstruct each
  database vector before computing squared Euclidean distance to the raw
  query. This is the most literal form of the method and the reference that
  the ADC path must reproduce. It costs a full decode and a dense distance
  for every comparison, so it is a teaching baseline rather than a production
  search path.

- **`adc`** — keep the raw query, precompute \(M\) tables of \(K\) squared
  distances each, and sum one entry per subspace for every database code. The
  distances are identical to `pq` up to floating-point rounding, as the demo
  checks, but the query work is \(M K d\) instead of a decode of every
  database vector. This is the default way to score PQ codes.

- **`symmetric`** — encode the query with the same codebooks and compare
  codeword to codeword. The centroid-to-centroid tables are built once at fit
  time, so each comparison is \(M\) lookups and no query-to-centroid work.
  The price is query quantisation error: two different queries that fall into
  the same cell become indistinguishable.

- **`opq`** — learn an orthogonal rotation \(R\), then run ordinary PQ on
  \(xR\). The rotation is trained by alternating between fitting the PQ
  codebooks on the rotated data and solving a Procrustes problem for the
  rotation that best matches the reconstruction. Distances are unchanged by
  an orthogonal transform, so search stays in the rotated space and decoding
  applies \(R^\top\).

- **`ivf_pq`** — train a coarse k-means quantiser, assign every vector to its
  nearest coarse centroid, and fit PQ on the residuals. The stored code
  carries the list id and the residual code. A query ranks the coarse
  centroids, probes `nprobe` lists, and runs ADC on the query residual
  \(q-g_\ell\) for each probed list.

All variants share `fit`, `encode`, `decode`, `reconstruct`, `distance` and
`search`. The codes are integers; `encode` returns an `(n, M)` matrix, or an
`(n, M+1)` matrix for `ivf_pq` with the coarse list in column zero.

## Derivation

### The quantisation objective

Write \(x\in R^D\), split it into \(M\) contiguous blocks
\(x_1,\dots,x_M\) of dimension \(d=D/M\), and let codebook \(m\) contain
centroids \(c_{m,1},\dots,c_{m,K}\in R^d\). The encoder chooses

$$
c_m(x)=\mathrm{arg\,min}_{j}\lVert x_m-c_{m,j}\rVert^2,
\qquad (1)$$

and the reconstruction is \(\hat x=(c_1(x),\dots,c_M(x))\). The training
objective is mean squared reconstruction error:

$$
L(C)=\frac{1}{n}\sum_{i=1}^{n}\lVert x_i-\hat x_i\rVert^2
=\frac{1}{n}\sum_{i=1}^{n}\sum_{m=1}^{M}
\min_{j}\lVert x_{i,m}-c_{m,j}\rVert^2.
\qquad (2)$$

The inner minimum over \(j\) is independent in each block, and the sum over
blocks separates. Therefore the problem is exactly \(M\) independent k-means
problems:

$$
\min_{C_1,\dots,C_M}L(C)
=\sum_{m=1}^{M}\min_{C_m}\frac{1}{n}\sum_{i=1}^{n}
\min_{j}\lVert x_{i,m}-c_{m,j}\rVert^2.
\qquad (3)$$

Each k-means problem is solved by Lloyd's algorithm. Assign every training
block to its nearest centroid, then move each centroid to the mean of its
members:

$$
c_{m,j}=\frac{1}{\lvert S_{m,j}\rvert}\sum_{i\in S_{m,j}}x_{i,m}.
\qquad (4)$$

The two steps never increase the objective, and the algorithm stops at a local
optimum. The implementation uses k-means++ seeding: the first centroid is a
random row, and each subsequent centroid is sampled with probability
proportional to its squared distance from the nearest chosen centroid. That
spreads the initial centres and makes the result less dependent on a single
random row. Empty clusters keep their previous centroid rather than moving to
an arbitrary point.

### Code rate and compression

With \(K\) a power of two, one code needs \(\log_2 K\) bits and a vector needs
\(M\log_2 K\) bits. Against single-precision storage,

$$
\text{bits}=M\log_2 K,
\qquad
\text{ratio}=\frac{32D}{M\log_2 K}.
\qquad (5)$$

The demo has \(D=16\), \(M=4\), \(K=32\), so a code is 20 bits and the ratio
is 25.6. The effective codebook has \(K^M=32^4=1{,}048{,}576\) entries, but
only \(M K=128\) centroids are stored. This exponential product is the reason
PQ is useful: the code length grows linearly in \(M\), while the effective
number of cells grows exponentially.

### Asymmetric distance computation

Let \(q\) be a raw query and let \(z=(z_1,\dots,z_M)\) be the code of a
database vector \(\hat x\). Squared Euclidean distance decomposes by block:

$$
\lVert q-\hat x\rVert^2
=\sum_{m=1}^{M}\lVert q_m-c_{m,z_m}\rVert^2.
\qquad (6)$$

For each subspace, precompute

$$
T_m[j]=\lVert q_m-c_{m,j}\rVert^2,
\qquad
\text{cost}=O(MKd+nM),
\qquad (7)$$

where the first term builds the \(M\) tables and the second sums \(M\)
entries for each of \(n\) codes. The table does not depend on the database, so
one query pays it once. This is ADC: the query is asymmetric in the sense
that it is not quantised, while the database side is.

### Symmetric distance computation

If the query is encoded to \(\bar z=(\bar z_1,\dots,\bar z_M)\), the score
becomes

$$
\lVert\hat q-\hat x\rVert^2
=\sum_{m=1}^{M}\lVert c_{m,\bar z_m}-c_{m,z_m}\rVert^2.
\qquad (8)$$

The centroid-to-centroid table \(S_m[j,l]=\lVert c_{m,j}-c_{m,l}\rVert^2\)
is built once from the codebooks, at cost \(O(MK^2d)\). A query then costs
\(O(M)\) lookups. The error relative to ADC is controlled by the query
quantisation error. The reverse triangle inequality gives

$$
\left\lvert\lVert q-\hat x\rVert-\lVert\hat q-\hat x\rVert\right\rvert
\le\lVert q-\hat q\rVert,
\qquad (9)$$

so a query far from its codeword can change the ranking. The demo's mean
absolute shift of 46.0 is in squared distance, where the typical squared norm
is around 143; the shift is large enough to cost about twelve points of
recall@10.

### Optimised product quantisation

OPQ looks for an orthogonal \(R\) that makes the product codebooks fit
better:

$$
\min_{R\in O(D)}\sum_{i=1}^{n}
\lVert x_iR-\hat y_i(R)\rVert^2,
\qquad y_i=x_iR,
\qquad (10)$$

where \(\hat y_i(R)\) is the PQ reconstruction of the rotated vector. The
problem is solved by alternating two steps. With \(R\) fixed, train ordinary
PQ on the rotated data and encode it. With the codes fixed, let \(\hat Y\) be
the matrix of reconstructions and solve

$$
\min_{R^\top R=I}\lVert XR-\hat Y\rVert_F^2.
\qquad (11)$$

Write the cross-covariance as \(A=X^\top\hat Y=U\Sigma V^\top\). The
objective is \(\lVert X\rVert_F^2+\lVert\hat Y\rVert_F^2-2\,\mathrm{tr}(R^\top A)\),
and the trace is maximised by \(R=UV^\top\). That is the orthogonal Procrustes
solution. The implementation starts from a random orthogonal matrix and runs
three such alternations, then refits the codebooks on the final rotation.

Because \(R\) is orthogonal, \(\lVert xR-yR\rVert=\lVert x-y\rVert\). Search
can therefore stay in the rotated space; only `decode` has to multiply by
\(R^\top\) to return to the original coordinates. The demo checks both the
orthogonality of \(R\) and the invariance of pairwise distances.

### Inverted files and residuals

IVF-PQ adds a coarse quantiser with \(L\) centroids \(g_1,\dots,g_L\). Each
database vector is assigned to \(a(x)=\mathrm{arg\,min}_\ell\lVert x-g_\ell\rVert^2\)
and stored as the residual \(r(x)=x-g_{a(x)}\). PQ now encodes residuals, so
the reconstruction is \(g_{a(x)}+\hat r(x)\). For a query \(q\) and a probed
list \(\ell\),

$$
\lVert q-(g_\ell+\hat r)\rVert^2
=\lVert(q-g_\ell)-\hat r\rVert^2.
\qquad (12)$$

The right-hand side is exactly ADC applied to the residual query
\(q-g_\ell\), with the same codebooks. The list id is part of the stored code,
which is why `encode` returns \(M+1\) integers for this variant.

If the coarse lists are balanced and a query probes \(p\) of \(L\) lists, the
fraction of the database scanned is approximately

$$
\frac{1}{n}\sum_{\ell\in P(q)}\lvert S_\ell\rvert\approx\frac{p}{L},
\qquad (13)$$

where \(S_\ell\) is the set of codes in list \(\ell\) and \(P(q)\) is the set
of probed lists. The demo's eight lists and one probe scan 14.6% on average, a
little above \(1/8=12.5\%\) because the lists are not perfectly balanced.
Probing all eight lists scans everything and reproduces the dense IVF ranking
exactly.

### Measuring retrieval

For a query \(q\) with exact top-\(k\) set \(T_k(q)\), the recall of a
returned set \(S_k(q)\) is

$$
\mathrm{recall}_k(q)=\frac{1}{k}\sum_{i=1}^{k}
\mathbf{1}[y_i\in S_k(q)],
\qquad y_i\in T_k(q).
\qquad (14)$$

The demo averages this over 60 queries. A recall of 0.748 means that, on
average, 7.48 of the ten true neighbours are found. Recall is not the same as
reconstruction error: an encoding can have low RMSE and still swap the order
of close neighbours, and a higher-rate code can have worse recall on a
particular query distribution. Both numbers belong in a report.

## Code walkthrough

The file contains a k-means helper and one class with five branches. All
variants share the codebook layout `(M, K, d)`, the integer code interface and
the `distance`/`search` pair. The branch is selected once in `__init__` and
then only changes how training, query preparation and scoring work.

### k-means seeding

`_kmeans` starts with k-means++ rather than uniform random rows.

```python
    centers[0] = data[int(rng.integers(n))]
    closest = np.sum((data - centers[0]) ** 2, axis=1)
    for index in range(1, k):
        total = closest.sum()
        weights = closest / total if total > 0 else np.full(n, 1.0 / n)
        centers[index] = data[int(rng.choice(n, p=weights))]
        distance = np.sum((data - centers[index]) ** 2, axis=1)
        closest = np.minimum(closest, distance)
```

`closest` is the squared distance from each row to the nearest centre chosen
so far. Sampling proportionally to it favours rows that are far from the
current centres, which spreads the initial codebook over the data. The
fallback to a uniform distribution handles duplicate rows, where every
remaining distance can be zero. The generator is seeded from
`[self.seed, stage, sub]`, so each subspace and each OPQ iteration gets an
independent but reproducible stream.

### Lloyd updates

The assignment and update loop is deliberately small.

```python
    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(iterations):
        assignment = _sqdist(data, centers).argmin(axis=1)
        if np.array_equal(assignment, labels):
            break
        labels = assignment
        for index in range(k):
            members = data[labels == index]
            if len(members):
                centers[index] = members.mean(axis=0)
```

The loop stops when the assignment stops changing. That is stronger than a
threshold on the objective and avoids a tolerance to tune. Empty clusters keep
their old centre. That is deterministic, but it can leave a wasted centroid; a
production implementation usually reseeds an empty cluster at the farthest
point instead.

### One codebook per subspace

`_fit_codebooks` is the bridge between the vector layout and k-means.

```python
        codebooks = np.empty((m, self.codebook_size, d))
        for sub in range(m):
            part = vectors[:, sub * d:(sub + 1) * d]
            codebooks[sub] = _kmeans(
                part, self.codebook_size, self.iterations,
                [self.seed, stage, sub])
        return codebooks
```

The slice is contiguous, which matches the derivation and makes the code easy
to inspect. A different split, such as interleaved coordinates, would be a
different quantiser; the class deliberately fixes the simple one. `stage`
separates the seeds used during OPQ alternations from the final fit, so each
iteration and the final fit get independent codebook streams.

### Encoding and the IVF split

`encode` has one branch for the residual variant.

```python
        if self.variant == "ivf_pq":
            assignment = _sqdist(array, self.coarse_).argmin(axis=1)
            residuals = array - self.coarse_[assignment]
            codes = self._encode_with(self.codebooks_, residuals)
            return np.column_stack([assignment, codes])
        return self._encode_with(self.codebooks_, self._rotated(array))
```

For IVF, the coarse assignment is computed first, the residual is encoded,
and the two are stacked into one integer row. For OPQ, `_rotated` applies the
learned rotation before the ordinary subspace encoding. The other variants
pass the vector through unchanged. The code width is therefore `M` everywhere
except `ivf_pq`, where it is `M+1`; `_check_codes` enforces that difference.

### ADC tables

`_adc_tables` is the hot loop of asymmetric search.

```python
        tables = np.empty((len(queries), m, self.codebook_size))
        for sub in range(m):
            part = queries[:, sub * d:(sub + 1) * d]
            tables[:, sub] = _sqdist(part, self.codebooks_[sub])
        return tables
```

The result has one row per query, one plane per subspace and one column per
centroid. A distance is then a sum of \(M\) indexed entries. The function does
not allocate a database-sized matrix itself; the current `search` still calls
`distance`, so it does allocate one. A production path can avoid that matrix
by keeping a running top-\(k\) while it streams the lookups.

### Four scoring paths

`distance` is where the variants diverge.

```python
        if self.variant == "pq":
            return _sqdist(queries, self.decode(codes))
        if self.variant == "ivf_pq":
            return self._ivf_distances(queries, codes)
        if self.variant == "symmetric":
            query_codes = self.encode(queries)
            distances = np.zeros((len(queries), len(codes)))
            for sub in range(self.subspaces):
                table = self.centroid_distances_[sub][query_codes[:, sub]]
                distances += table[:, codes[:, sub]]
            return distances
```

The `pq` branch is intentionally literal: decode the codes, then compute
squared distances to the raw queries. The `ivf_pq` branch uses the residual
table described in equation (12). The `symmetric` branch encodes the query and
indexes a precomputed centroid-to-centroid table. The remaining `adc` and
`opq` paths fall through to the asymmetric table code, with `opq` rotating the
queries first. Keeping `pq` separate is what makes the equivalence assertion
meaningful: the table path is checked against an independent reconstruction.

### Learning the rotation

OPQ is a small alternating loop around the codebook fitter.

```python
        rotation = np.linalg.qr(rng.standard_normal(
            (dimensions, dimensions)))[0]
        for iteration in range(self.opq_iterations):
            rotated = vectors @ rotation
            codebooks = self._fit_codebooks(rotated, iteration)
            codes = self._encode_with(codebooks, rotated)
            approximation = self._decode_with(codebooks, codes)
            left, _, right = np.linalg.svd(vectors.T @ approximation,
                                           full_matrices=False)
            rotation = left @ right
        return rotation
```

The initial rotation is a QR factorisation of a Gaussian matrix, which gives a
uniformly random orthogonal matrix. Each iteration fits PQ, reconstructs the
rotated data, and replaces the rotation with the Procrustes solution. The
final codebooks are refitted after the loop, because the last rotation has
changed the space.

### Probing the inverted file

`_ivf_search` ranks the coarse lists and accumulates candidates until it has
enough.

```python
                if len(members):
                    residual = queries[row] - self.coarse_[list_id]
                    table = self._adc_tables(residual[None, :])[0]
                    estimate = np.zeros(len(members))
                    for sub in range(self.subspaces):
                        estimate += table[sub][codes[members, 1 + sub]]
                    parts_distance.append(estimate)
                    parts_index.append(members)
                    found += len(members)
                if position + 1 >= self.nprobe and found >= k:
                    break
```

The loop always probes at least `nprobe` lists, then continues until it has at
least `k` candidates. This avoids returning fewer than `k` neighbours when the
first list is small. Every candidate is scored with the residual query for its
own list, so the table depends on the list, not just on the query. The sort is
stable, which makes ties reproducible.

### The claims in one place

The ADC claim is an exact equivalence.

```python
    assert same_codes and same_books and same_index
    assert gap < 1e-8
    assert adc_recall == pq_recall
```

`same_codes` checks that the two fits produce identical codes, `same_books`
checks the codebooks, and `same_index` checks the neighbours. `gap` compares
the table distance with the distance to the decoded vectors; the observed value
is 2.1e-14. Identical indices then follow, but the explicit comparison catches
a branch that computes the right numbers in a different order.

The OPQ claim is a reconstruction and rotation check.

```python
    assert opq_rmse < pq_rmse
    assert rotation_error < 1e-10
    assert np.allclose(before, rotated, atol=1e-8)
```

RMSE falls from 3.63 to 2.54 on this corpus. The orthogonality error is 8.9e-16
and the pairwise distance gap after rotation is 5.7e-13. The exact values are
not the point; the assertions say that the learned matrix is orthogonal and
that it does not change the geometry.

The IVF claim separates pruning from approximation.

```python
    assert scanned.mean() < 0.35
    assert ivf_recall < full_recall
    assert np.array_equal(full_index, dense_order)
```

At one probe the scan fraction is 0.146 and recall is 0.628; at eight probes
the scan fraction is 1.0 and recall is 0.847. The last assertion checks that
probing everything reproduces the dense IVF ordering, so the loss at one probe
comes from the lists that were skipped, not from a bug in the residual
scoring.

## Complexity

Let \(n\) be the number of database vectors, \(n_q\) the number of queries,
\(D\) the dimension, \(M\) the number of subspaces, \(d=D/M\), \(K\) the
codebook size, and \(T\) the number of Lloyd iterations. Fitting costs
\(O(M n K d T)=O(n K D T)\) time and \(O(MKd)=O(KD)\) memory for the
codebooks. Encoding a database costs \(O(nKD)\) time: each subspace tests
\(n\) blocks against \(K\) centroids of dimension \(d\).

An ADC query builds tables in \(O(KD)\) time and then scores \(n\) codes in
\(O(nM)\) time. The full distance matrix is \(O(n_q n)\) memory, and the
current `search` builds it; a production path can keep only a running
top-\(k\). Symmetric search builds its centroid table once at
\(O(MK^2d)=O(K^2D)\) and scores a query in \(O(M)\) after encoding it. The
encoding of the query costs \(O(KD)\), so the total is still linear in the
codebook size.

OPQ multiplies the fitting cost by the number of alternations and adds an SVD
of a \(D\times D\) matrix per iteration, \(O(D^3)\). The demo uses three
alternations; the codebook fit dominates for small \(D\), while the SVD can
dominate for large \(D\). IVF adds a coarse k-means fit of \(O(nLD T)\) and a
per-query coarse ranking of \(O(LD)\). A search that probes \(p\) lists and
collects \(n_p\) candidates costs \(O(LD+pKD+n_pM)\), against \(O(KD+nM)\) for
a full ADC scan. The saving is the factor \(n_p/n\).

The demo's operation counts are: 240 database vectors, 60 queries, 16
dimensions, four subspaces of four, 32 centroids, eight coarse lists, one and
eight probes, 28 malformed calls. Those are the numbers to reproduce;
wall-clock time is machine-dependent.

## Failure modes

1. **Correlated subspaces.** PQ encodes each block independently. If two
   blocks carry the same latent factor, the product codebook cannot exploit
   the redundancy, and code capacity is wasted. OPQ rotates the space to
   balance variance, but it is not a substitute for a codebook large enough
   for the intrinsic dimension.

2. **Too few bits.** Twenty bits for a 16-dimensional vector is aggressive.
   Recall@10 is 0.748 before any pruning, and the misses are not random: they
   concentrate among near-ties and codebook boundaries. Increase \(K\),
   increase \(M\), or rerank a shortlist with exact vectors when precision
   matters.

3. **Symmetric scoring without checking the query error.** Encoding the query
   adds a second layer of quantisation. The demo's squared-distance shift is
   46.0 on a typical scale of 143, and recall drops from 0.748 to 0.625. Use
   ADC unless the query-side saving is worth that loss.

4. **Training and serving distributions differ.** Codebooks are fitted on the
   training sample. A new domain, a new embedding model, or a drifted query
   distribution can put most vectors near a few centroids and leave most of
   the codebook unused. Monitor code histograms and refit on a representative
   sample.

5. **IVF list imbalance.** A coarse quantiser trained on skewed data produces
   lists of very different sizes. Probing one list can then scan much more or
   much less than \(1/L\) of the database, and recall depends on which list the
   query falls into. Report the scanned fraction, not just `nprobe`.

6. **`nprobe` too small.** The pruning and quantisation errors multiply. A
   query whose true neighbour sits in list eleven is unreachable when only one
   list is probed, no matter how good the PQ code is. Tune `nprobe` against a
   recall target on held-out queries.

7. **Non-Euclidean objectives.** PQ minimises squared Euclidean reconstruction
   error. Cosine similarity and inner product need normalisation or a
   different quantiser; applying PQ to unnormalised vectors silently changes
   the ranking objective. For maximum inner product, a transform or a
   dedicated quantiser is usually better.

8. **Reconstruction error used as the only metric.** A codebook can lower RMSE
   while hurting recall, especially when the data is anisotropic and the
   ranking cares about small angular differences. Evaluate the retrieval
   metric you actually serve.

9. **Codebook size larger than the sample.** \(K\) cannot exceed the number of
   training rows in a subspace, and a codebook fitted on too few rows
   memorises them. The class rejects \(K>n\); a production system should also
   check that each subspace has enough effective samples.

10. **Integer width in a production format.** The implementation uses
    `int64` codes, which is convenient but larger than necessary. A real index
    packs \(\log_2 K\) bits per code; with \(K\le256\) one byte per subspace is
    enough, and with \(K=32\) five bits are enough. Packing changes the memory
    bound but not the algorithm.

## Applications

- **Billion-scale image search.** PQ and IVF-PQ are the standard memory-saving
  layers in Faiss-style indexes; SIFT and deep descriptors are compressed to
  tens of bytes and reranked with a shortlist.
- **Embedding retrieval.** Vector databases use PQ or its variants to keep
  indexes in RAM while scanning billions of embeddings, then rerank the
  candidates with full-precision vectors.
- **Recommender candidate generation.** User and item embeddings can be
  quantised, and IVF lists provide a cheap shortlist before a heavier ranker.
- **On-device search.** A phone or browser can hold a quantised index that
  would not fit as float32, at the cost of an approximate top-\(k\).
- **Deduplication and clustering.** PQ codes give a compact representation
  for blocking or sharding before an exact pairwise check.
- **Hybrid retrieval.** Combine a coarse quantiser, PQ codes and a reranker:
  the first two control memory and latency, the last restores precision.
- **Where it is a trap.** Small corpora, high-precision ranking, strongly
  correlated subspaces and non-Euclidean metrics. Also remember that IVF
  recall depends on both list recall and code recall; improving one does not
  fix the other.

## References

- Jégou, Douze and Schmid (2011), *Product Quantization for Nearest Neighbor
  Search*. The original PQ formulation and the ADC/SDC distinction.
- Ge, He, Sun, Zhang and He (2013), *Optimized Product Quantization*. The
  rotation learning and Procrustes alternation used by `opq`.
- Babenko and Lempitsky (2014), *Additive Quantization for Extreme Vector
  Compression*. A related family that relaxes the subspace independence
  assumption.
- Sivic and Zisserman (2003), *Video Google: A Text Retrieval Approach to
  Object Matching in Videos*. The inverted-file idea that IVF-PQ builds on.
- Jégou, Tavenard, Douze and Amsaleg (2011), *Searching in One Billion
  Vectors: Re-rank with Source Coding*. Early large-scale PQ retrieval.
- Johnson, Douze and Jégou (2019), *Billion-scale Similarity Search with
  GPUs*. The Faiss implementation and its IVF-PQ engineering.
- Guo, Sun, Lindgren, Geng, Simcha, Chern and Kumar (2020), *Accelerating
  Large-Scale Inference with Anisotropic Vector Quantization*. The ScaNN
  view of quantization error and inner-product retrieval.
- Leskovec, Rajaraman and Ullman (2014), *Mining of Massive Datasets*,
  chapter 3. The locality-sensitive hashing background that IVF indexes
  complement.
