# SimHash — random hyperplanes and Hamming fingerprints

SimHash turns a vector into a short binary fingerprint. Each bit is the sign
of a dot product with a random hyperplane. Two vectors that point in similar
directions produce signatures that differ in few bits, and the fraction of
differing bits estimates the angle between them. The same construction applies
to a weighted set of features: give every feature its own random direction,
add the directions with the feature weights, and take the signs.

This atom implements three variants. `random_hyperplane` projects dense
vectors with a Gaussian hyperplane matrix. `simhash` builds the same projection
lazily from weighted feature dictionaries, so a vocabulary matrix is never
materialised. `hamming` keeps the projection but reports Hamming agreement
rather than a cosine estimate, which is the score a retrieval index naturally
computes.

The demo uses 120 clustered vectors in 16 dimensions and 60 weighted documents
over six topics. A 256-bit dense signature estimates pairwise cosines with
mean absolute error 0.071 and preserves top-1 retrieval perfectly. A 128-bit
document signature has error 0.081 and also retrieves perfectly, though the
clusters are deliberately well separated. A pair separated by 60 degrees has
bit disagreement 0.328 against the theoretical 1/3, and the cosine estimate is
0.514. Hamming agreement scores within-topic pairs 0.789 and cross-topic pairs
0.492, while exact cosine scores 0.775 and -0.024: the two scores rank
similarly but live on different scales.

## Intuition

Draw a random line through the origin. Two vectors land on the same side of
the line or on opposite sides. If they are close together, most lines put them
on the same side; if they are nearly opposite, most lines separate them. The
probability of separation is the angle between them divided by pi. That is the
entire geometry of random hyperplane hashing.

One line gives one bit: same side or not. Repeat with k independent lines and
count the bits that disagree. The disagreement fraction is a binomial estimate
of the angle, and the angle gives the cosine. A fingerprint is just the vector
of side choices. Comparing two fingerprints costs k bit comparisons, and the
original vectors are no longer needed.

The method is a locality-sensitive hash because it preserves similarity: close
vectors agree in most bits, distant vectors agree in about half. The per-bit
agreement probability, not a hash table, is the object of interest. A Hamming
index can still be used to avoid scanning everything, but even a linear scan
over short fingerprints is often cheaper than comparing the original vectors.

For text, the vector is a weighted bag of features. A document is a sum of
feature directions, one direction per word or shingle, weighted by term
frequency or TF-IDF. A random hyperplane in that sparse space is a random sign
for every possible feature. Generating a fresh Gaussian vector per feature on
demand gives the same geometry without building a vocabulary-by-bits matrix.
The classic 64-bit web fingerprint is this construction with hashed features
and integer weights.

Hamming retrieval is the consumer of the fingerprint. Given a query
signature, compute the Hamming distance to every stored signature and return
the smallest. This is exhaustive, but each comparison is a handful of machine
words. For a million 64-bit fingerprints, a full scan is 8 megabytes of reads,
which is fast enough for many deduplication jobs and a useful baseline before
a more elaborate index.

The catch is that Hamming agreement is not cosine similarity. A pair at 90
degrees differs in half its bits, so its Hamming agreement is 0.5, not 0. The
score is a linear function of angle, while cosine is a nonlinear function of
angle. Ranking by Hamming distance is the same as ranking by estimated angle,
and therefore by cosine on the interval from 0 to pi, but thresholds do not
transfer. The demo makes the gap visible: cross-topic pairs average 0.492
Hamming agreement and -0.024 cosine.

## Variants

| variant | input | score | strength | weakness |
|:--|:--|:--|:--|:--|
| `simhash` | weighted features | cosine | no vocabulary matrix | weights matter |
| `random_hyperplane` | dense vectors | cosine | exact geometry | d-by-k memory |
| `hamming` | dense vectors | 1 - h/k | direct retrieval | not cosine |

- **`simhash`** — a weighted feature dictionary per document. Each feature gets
  a lazy Gaussian direction, the directions are added with the weights, and
  the signs form the fingerprint. This is the text near-duplicate variant. It
  never materialises a vocabulary matrix, but it does cache one direction per
  feature, and its quality depends entirely on the feature weights.

- **`random_hyperplane`** — a dense matrix of Gaussian hyperplanes. This is the
  cleanest form of the estimator and the one the theory describes. It is the
  right choice for embeddings, image descriptors and any vector where cosine
  is the intended similarity. Memory is the input dimension times the number
  of bits, plus the signatures.

- **`hamming`** — the same projection as `random_hyperplane`, but `similarity`
  returns \\(1-h/k\\). That is the native score of a Hamming index and the
  quantity a bit-counting implementation can compute without trigonometry. It
  is monotone with the cosine estimate but not equal to it, so use it for
  ranking and calibrate thresholds on data.

All three expose `hamming`, `nearest` and `similarity`. The variants differ in
how signatures are built and in which score `similarity` reports, not in the
underlying bit representation.

## Derivation

### Random hyperplanes

Let \\(u,v\in R^d\\) be non-zero vectors and let

$$
\cos\theta=\frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}
\qquad (1)$$

define the angle \\(\theta\in[0,\pi]\\) between them. Draw a random hyperplane
through the origin with normal \\(r\sim N(0,I_d)\\). The sign of \\(r^\top u\\)
says which side of the hyperplane \\(u\\) lies on. The two vectors are separated
exactly when the hyperplane normal falls between the two directions in the
plane they span. Because \\(r\\) is rotationally symmetric, that direction is
uniform, and the arc between \\(u\\) and \\(v\\) has angular length \\(\theta\\).
Hence

$$
\mathrm{P}\left[\mathrm{sign}(r^\top u)\ne\mathrm{sign}(r^\top v)\right]
=\frac{\theta}{\pi}.
\qquad (2)$$

The argument is unchanged by the lengths of \\(u\\) and \\(v\\): only their
directions matter. That is why the code normalises dense rows before
projecting. It is also why SimHash estimates cosine, not Euclidean distance.

### From bits to angle

Use \\(k\\) independent hyperplanes and let \\(b_i(x)\\) be the sign of the
\\(i\\)-th projection. The Hamming distance and the angle estimate are

$$
h=\sum_{i=1}^{k}\mathbf{1}[b_i(u)\ne b_i(v)],
\qquad
\hat{\theta}=\frac{\pi h}{k}.
\qquad (3)$$

Each indicator is Bernoulli with probability \\(p=\theta/\pi\\), so
\\(h\sim\mathrm{Binomial}(k,p)\\) and \\(\hat{\theta}\\) is unbiased for
\\(\theta\\). The cosine estimate is

$$
\hat{c}=\cos\hat{\theta}
=\cos\left(\frac{\pi h}{k}\right).
\qquad (4)$$

This is the formula behind every cosine number in the demo. It is also the
formula to distrust when \\(k\\) is small: the cosine is a nonlinear function
of the angle, so a symmetric error in \\(h\\) becomes an asymmetric error in
\\(\hat{c}\\), and the estimate is biased near the endpoints even though
\\(\hat{\theta}\\) is not.

### Error

The delta method gives the variance of the cosine estimate. With
\\(p=\theta/\pi\\),

$$
\mathrm{Var}(\hat{c})\approx
\frac{\pi^2}{k}\sin^2\theta\,p(1-p),
\qquad p=\frac{\theta}{\pi}.
\qquad (5)$$

The factor \\(\sin^2\theta\\) vanishes at \\(\theta=0\\) and \\(\theta=\pi\\):
identical and opposite vectors are easy. The hardest case is orthogonality,
where \\(p=1/2\\) and the standard deviation is \\(\pi/(2\sqrt{k})\\). At
\\(k=64\\) that is 0.196; at \\(k=256\\) it is 0.098; at \\(k=1024\\) it is
0.049. The demo's dense error of 0.071 at 256 bits is consistent with this
worst-case scale.

A distribution-free bound comes from Hoeffding:

$$
\mathrm{P}\left(\left\lvert\frac{h}{k}-p\right\rvert\ge\epsilon\right)
\le 2e^{-2k\epsilon^2}.
\qquad (6)$$

For a 95% guarantee that \\(h/k\\) is within 0.05 of \\(p\\), \\(k\\) around 740
is enough. Because the angle is pi times this fraction, 0.05 on \\(h/k\\) is
0.157 radians; a 0.05-radian angle bound needs about 7,300 bits, and a
0.1-radian bound about 1,820. These are the same constants as MinHash, because
both estimators average independent Bernoulli variables. The difference is
what the variable means: a Jaccard match in one case, a hyperplane separation
in the other.

### SimHash for weighted documents

A document is a sparse weighted vector over features. Write \\(w_{x,f}\\) for
the weight of feature \\(f\\) in document \\(x\\), and \\(e_f\\) for its basis
vector. Then

$$
v(x)=\sum_{f}w_{x,f} e_f,
\qquad
\cos(v(x),v(y))=
\frac{\sum_f w_{x,f}w_{y,f}}
{\lVert v(x)\rVert\,\lVert v(y)\rVert}.
\qquad (7)$$

A random hyperplane in this space assigns an independent Gaussian coordinate
\\(g_{jf}\\) to every feature \\(f\\) and bit \\(j\\). The \\(j\\)-th bit is

$$
b_j(x)=\mathbf{1}\left[\sum_{f\in x}w_f g_{jf}\ge0\right],
\qquad g_{jf}\sim N(0,1),
\qquad (8)$$

and the signature is

$$
S(x)=(b_1(x),\dots,b_k(x))\in\{0,1\}^k.
\qquad (9)$$

This is exactly the dense construction applied to the sparse vector \\(v(x)\\),
but the hyperplane matrix is generated lazily, one feature at a time. The
vocabulary never has to be enumerated, and a feature that never appears costs
nothing. The price is a cache of one \\(k\\)-vector per feature seen so far.

The code breaks a tie at zero by setting the bit to one. With continuous
Gaussian weights the probability of an exact zero is zero, so the convention
only matters for reproducibility when weights cancel numerically. It is
documented rather than hidden because a different convention would flip bits
on crafted inputs.

### Hamming retrieval

For a query signature, `nearest` computes the Hamming distance to every stored
signature and sorts. The natural score is

$$
s_H(x,y)=1-\frac{h(S(x),S(y))}{k},
\qquad
\mathrm{E}[s_H]=1-\frac{\theta}{\pi}.
\qquad (10)$$

The expectation is linear in the angle, while cosine is not. At
\\(\theta=\pi/2\\), the expected Hamming agreement is 0.5 and the expected
cosine is 0. At \\(\theta=\pi\\), the agreement is 0 and the cosine is -1.
Ranking is preserved because both scores decrease with \\(\theta\\), but a
threshold of 0.8 on agreement corresponds to an angle of 0.2 pi and a cosine
of about 0.81, not to a cosine of 0.8.

If a Hamming radius \\(t\\) is used as a candidate rule, the number of
candidates follows a binomial tail:

$$
\mathrm{P}[h\le t]=
\sum_{i=0}^{t}\binom{k}{i}p^i(1-p)^{k-i}.
\qquad (11)$$

For example, at \\(k=64\\) and \\(p=1/2\\), a radius of 39 bits captures about
97% of orthogonal pairs, because the binomial is concentrated around 32 with
standard deviation 4. A radius of 24 bits captures only 3%. The radius has to
be read against \\(k\\) and \\(p\\), not against an absolute bit count.

The orthogonal case is worth stating separately because it is the fixed point
of the score:

$$
\theta=\frac{\pi}{2}\ \Longrightarrow\ p=\frac{1}{2},
\qquad
\mathrm{E}[h]=\frac{k}{2},
\qquad
\mathrm{E}[\hat{c}]=0.
\qquad (12)$$

The last equality follows from the symmetry of the binomial distribution
around \\(k/2\\): replacing \\(h\\) by \\(k-h\\) negates the cosine estimate,
and both outcomes have the same probability.

### Storage and cost

A signature stores one bit per hyperplane. A dense input stores 32 bits per
coordinate in single precision, so the compression ratio is

$$
\text{signature bits}=k,
\qquad
\text{dense bits}=32d,
\qquad
\text{ratio}=\frac{32d}{k}.
\qquad (13)$$

For a 768-dimensional embedding and 256 bits, the ratio is 96: a 3-kilobyte
float vector becomes 32 bytes. For a 16-dimensional vector and 256 bits, the
signature is larger than the input. Compression is not the point there;
cheap comparison is.

Retrieval is exhaustive in this implementation. A query costs

$$
O(nk)\ \text{bit comparisons},
\qquad
O(n^2k)\ \text{for all pairs},
\qquad (14)$$

and the sort adds \\(O(n\log n)\\). That is linear in the corpus size, not
sublinear, but the constant is tiny. A million 64-bit signatures fit in 8
megabytes, and a scan touches each word once. Multi-index hashing and
permutation indexes are the usual next step when linear scanning is too slow.

## Code walkthrough

The file has one class with two signature paths and a small retrieval layer.
The dense path samples a hyperplane matrix; the sparse path samples one
Gaussian direction per feature and caches it. Both end in the same bit array,
so `hamming`, `similarity` and `nearest` are shared.

### Lazy feature directions

`_feature_weights` is the sparse analogue of a hyperplane matrix row.

```python
    def _feature_weights(self, feature: str) -> np.ndarray:
        cached = self._feature_cache.get(feature)
        if cached is None:
            rng = np.random.default_rng([self.seed, _stable_hash(feature)])
            cached = rng.standard_normal(self.bits)
            self._feature_cache[feature] = cached
        return cached
```

Seeding a fresh generator with `[self.seed, _stable_hash(feature)]` makes the
direction depend on the feature name and the model seed, not on the order in
which documents are processed. The cache is what keeps the cost proportional
to the number of distinct features rather than the number of tokens. A feature
seen in a thousand documents is generated once.

`signature_documents` accumulates the weighted directions and takes the signs.

```python
        rows = _check_weighted_documents(documents)
        votes = np.zeros((len(rows), self.bits))
        for index, document in enumerate(rows):
            for feature, weight in document.items():
                votes[index] += weight * self._feature_weights(feature)
        return (votes >= 0).astype(np.uint8)
```

`votes` is the batch of projections, one row per document and one column per
hyperplane. A positive vote means the document lies on the positive side of
that hyperplane. `>= 0` is the documented tie-break; `> 0` would be equally
valid but would make the all-zero vote a zero bit instead of a one bit.

### Dense projection

`_project` samples the hyperplane matrix on first use and checks that later
calls use the same dimension.

```python
    def _project(self, vectors) -> np.ndarray:
        array = _check_vectors(vectors)
        if self._hyperplanes is None:
            self._hyperplanes = self._rng.standard_normal(
                (array.shape[1], self.bits))
        elif self._hyperplanes.shape[0] != array.shape[1]:
            raise ValueError("vectors must keep the same dimension")
        return (array @ self._hyperplanes >= 0).astype(np.uint8)
```

`_check_vectors` normalises each row, so the dot products are cosines up to
the sign. Sampling the matrix lazily means a model that is only used for
sparse documents never allocates it. The dimension check turns a silent
broadcast error into an exception; without it, a second call with a different
dimension would fail deep inside the matrix multiplication.

### Cosine and Hamming scores

`similarity` is short because the two scores share the distance.

```python
    def similarity(self, left, right) -> float:
        """Cosine estimate, or agreement for the `hamming` variant."""
        distance = self.hamming(left, right)
        if self.variant == "hamming":
            return 1.0 - distance / self.bits
        angle = np.pi * distance / self.bits
        return float(np.clip(np.cos(angle), -1.0, 1.0))
```

The clip guards against a floating-point cosine a hair outside \\([-1,1]\\)
when the distance is zero or equal to `bits`. The `hamming` branch is not an
approximation of the other branch; it is a different score, and the variant
name is the only thing that selects it. That is deliberate: the same
signatures can be scored either way, and the caller should be explicit about
which scale a threshold belongs to.

### Retrieval

`nearest` is a full scan with an optional self-exclusion.

```python
        distances = np.count_nonzero(rows != query, axis=1)
        if exclude is not None:
            if not isinstance(exclude, (int, np.integer)) or isinstance(
                    exclude, bool):
                raise ValueError("exclude must be an integer index")
            if not 0 <= exclude < len(rows):
                raise ValueError("exclude is out of range")
            distances[exclude] = self.bits + 1
        order = np.argsort(distances, kind="stable")[:k]
        return order
```

`count_nonzero(rows != query, axis=1)` is the Hamming distance: the query is
broadcast across the signature matrix, the XOR is expressed as inequality, and
the count reduces each row. The excluded index is pushed beyond the maximum
possible distance, so it cannot be returned while `k` stays within range. A
stable sort makes ties deterministic; without it, two equidistant neighbours
could swap order between runs.

### The two corpora

The dense corpus makes the angular geometry visible; the document corpus makes
the feature path visible.

```python
    centers = rng.standard_normal((clusters, dimensions))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    vectors, labels = [], []
    for cluster in range(clusters):
        for _ in range(per_cluster):
            noise = rng.standard_normal(dimensions) / np.sqrt(dimensions)
            vectors.append(centers[cluster] + 0.55 * noise)
            labels.append(cluster)
```

Each cluster is a random unit direction plus 0.55 units of isotropic noise
spread over the dimensions. The resulting within-cluster cosine is around
0.78 and the cross-cluster cosine is around zero, which is separated enough
that both exact and approximate retrieval should be perfect. That is
intentional: the demo is testing whether the fingerprint preserves an easy
ordering, not whether it solves a hard retrieval benchmark.

```python
        row = {word: 1.0 for word in bases[label]}
        for word in rng.choice(words, size=noise, replace=False):
            row[word] = row.get(word, 0.0) + 0.5
```

A topic contributes twenty features at weight one; five random features
contribute weight 0.5. A noise feature that happens to be a base feature
receives both weights. The exact cosine is computed from the same
dictionary, so the comparison isolates the fingerprint, not a difference in
feature construction.

### The claim in one place

The first assertion pins the collision probability to the geometry.

```python
    assert abs(disagreement - 1 / 3) < 0.05
    assert abs(estimate - 0.5) < 0.08
```

A 60-degree pair should disagree on one third of 512 bits. The observed
fraction is 0.328, and the cosine estimate is 0.514. This is the smallest test
that would fail if the hyperplane sampling, the sign convention, or the angle
formula were wrong.

The dense claim combines error and retrieval.

```python
    assert dense_error < 0.09
    assert dense_accuracy >= 0.95
```

The mean absolute cosine error is 0.071 and top-1 retrieval is perfect. The
error bound is loose on purpose: a different seed moves it by a few
thousandths, and the point is the order of magnitude, not a fixed number.

The document claim checks the feature path against exact cosine.

```python
    assert document_error < 0.10
    assert document_accuracy >= 0.90
    assert abs(known_estimate - 0.5) < 0.10
```

The known pair has one shared feature out of two on each side, so its exact
cosine is 0.5. The 512-bit estimate is 0.498. The corpus error is 0.081 at 128
bits, slightly worse than the dense case because most document pairs are close
to orthogonal, where the cosine estimate is noisiest.

The Hamming claim is about ranking, not calibration.

```python
    assert binary_accuracy >= 0.90
    assert nearest_accuracy == binary_accuracy
    assert within_hamming > across_hamming + 0.2
```

`nearest` and the vectorised score matrix must agree, because they are two
implementations of the same ranking. The within-versus-across gap shows that
the fingerprint preserves the cluster structure. The absolute numbers, 0.789
and 0.492, are not cosine numbers; they are the Hamming scale described by
equation (10).

The invariant block checks the symmetries that a correct implementation must
have.

```python
    assert np.array_equal(signatures[0], signatures[1])
    assert abs(orthogonal_estimate) < 0.10
    assert complement_distance == dense.bits
    assert dense.similarity(dense_signature[0], complement) == -1.0
```

Positive scaling must not change a direction, orthogonal vectors must estimate
a cosine near zero, and a bitwise complement must be at distance `bits` and
score -1. These are cheap tests that catch normalisation bugs, sign errors and
off-by-one mistakes in the distance.

## Complexity

Let \\(n\\) be the number of vectors, \\(d\\) the input dimension, \\(k\\) the
number of bits, and \\(F\\) the number of distinct features. A dense signature
costs \\(O(nkd)\\) time and \\(O(dk+nk)\\) memory: the hyperplane matrix and the
signatures. A sparse document signature costs \\(O(k\cdot\mathrm{nnz})\\) time
for the weighted sums plus \\(O(Fk)\\) memory for the feature cache, where
\\(\mathrm{nnz}\\) is the total number of feature occurrences. It never forms
a \\(V\times k\\) matrix for a vocabulary of size \\(V\\), which is the reason
to use the lazy path when the vocabulary is large and sparse.

A Hamming comparison is \\(O(k)\\) bit operations, or \\(O(k/64)\\) machine
words in a compiled implementation. All-pairs comparison is \\(O(n^2k)\\).
`nearest` is \\(O(nk)\\) per query plus the sort, so a full retrieval pass is
\\(O(n^2k)\\), the same order as all-pairs but with a much smaller constant
than dense cosine. The demo's 120 vectors at 256 bits involve 14,280
directed comparisons; the 60-document corpus has 1,770 unordered pairs.

The demo's operation counts are: 120 vectors, 16 dimensions, 6 clusters, 256
bits for the dense and Hamming paths; 60 documents, 6 topics, 128 bits for the
sparse path; 512 bits for the known-angle and known-pair checks; 23 malformed
calls. Those are the numbers to reproduce; wall-clock time depends on the
machine.

## Failure modes

1. **Hamming agreement read as cosine.** Orthogonal pairs score 0.5, not 0,
   and the scale is linear in angle rather than cosine. A threshold of 0.8 on
   agreement means an angle of 0.2 pi and a cosine near 0.81, not a cosine of
   0.8. Calibrate thresholds on the score you actually compute.

2. **Too few bits.** The worst-case standard deviation of the cosine estimate
   is \\(\pi/(2\sqrt{k})\\): 0.196 at 64 bits, 0.098 at 256 and 0.049 at 1024.
   A 64-bit fingerprint is excellent for near-duplicate detection and poor for
   fine-grained ranking. Choose \\(k\\) from the angular gap you need to
   resolve.

3. **Feature weights do the real work.** SimHash hashes the vector it is given;
   it does not decide which words matter. Raw counts let frequent words
   dominate, and a bag of stopwords produces fingerprints that are similar for
   the wrong reason. Use TF-IDF, sublinear term frequency or a trained
   weighting before blaming the hash.

4. **Empty documents and zero vectors.** A zero vector has no direction, so
   every hyperplane sign is a tie. The code rejects zero rows and empty
   feature dictionaries rather than returning an arbitrary fingerprint. Filter
   them or define an explicit policy before sketching.

5. **Feature-hash collisions in the classic implementation.** A 64-bit feature
   hash maps the vocabulary into a finite bit space, so two unrelated features
   can share a direction. The lazy Gaussian path in this file avoids that
   collision by caching one direction per feature, at the cost of memory that
   grows with the vocabulary. Both are valid; know which trade you are making.

6. **Non-cosine metrics.** SimHash estimates the angle between vectors. If the
   task is Euclidean nearest neighbours, maximum inner product with unnormalised
   vectors, or Jaccard over sets, a different sketch is appropriate. Normalising
   the rows changes the objective silently.

7. **High-dimensional dense inputs.** The hyperplane matrix is \\(d\times k\\)
   floats. At \\(d=4096\\) and \\(k=1024\\) that is 32 megabytes in double
   precision, before signatures. For very high dimensions, use a sparse
   feature path, a smaller \\(k\\), or a different projection family.

8. **Exhaustive retrieval.** `nearest` scans every signature. It is fast for
   thousands to millions of short fingerprints, but it is still linear. For
   billions of items, use multi-index hashing, a Hamming-space index, or a
   graph index; those change the recall and latency trade-off.

9. **Adversarial seeds.** The hyperplanes are random but not secret. An
   adversary who knows the seed can craft vectors with chosen signatures or
   force collisions. In security-sensitive deduplication, key the generator
   with a private seed and rotate it.

10. **Easy-cluster evaluation.** The demo's clusters are well separated, so
    top-1 retrieval is perfect and says little about a hard benchmark. On real
    embeddings, measure recall at k, mean average precision, or the rank
    correlation between exact and estimated similarities.

## Applications

- **Near-duplicate text detection.** Weighted shingles or words, a 64-bit or
  128-bit fingerprint, and a Hamming threshold. This is the web-crawl use case
  that made SimHash famous.
- **Semantic search over embeddings.** Project dense sentence or image
  embeddings to 256 or 512 bits and scan; the fingerprints are small enough to
  keep in memory and fast enough to compare in bulk.
- **Deduplication in data pipelines.** Sketches of rows, documents or product
  descriptions can be clustered by Hamming distance before an exact check.
- **Recommendation candidate generation.** A user or item vector can be
  fingerprinted, and near neighbours retrieved by Hamming distance before a
  heavier ranker.
- **Binary descriptor search.** ORB, BRIEF and similar descriptors are already
  bit strings; Hamming distance is the native metric, and SimHash supplies the
  projection when the descriptor is not binary.
- **Clustering and sharding.** Fingerprints can be used as bucket keys or as a
  cheap first pass for k-means over angles.
- **Where it is a trap.** Fine-grained ranking with 64 bits, non-cosine
  metrics, and data where the feature weights are arbitrary. Also remember
  that a Hamming threshold is not a cosine threshold; the scales differ by a
  factor that depends on the angle.

## References

- Charikar (2002), *Similarity Estimation Techniques from Rounding
  Algorithms*. The random-hyperplane sketch and the angle-collision argument.
- Broder (1997), *On the Resemblance and Containment of Documents*. The
  shingling and fingerprinting tradition that SimHash grew out of.
- Manku, Jain and Das Sarma (2007), *Detecting Near-Duplicates for Web
  Crawling*. The 64-bit SimHash fingerprint and its production use at scale.
- Indyk and Motwani (1998), *Approximate Nearest Neighbors: Towards Removing
  the Curse of Dimensionality*. Locality-sensitive hashing as a framework.
- Ravichandran, Pantel and Hovy (2005), *Randomized Algorithms and NLP: Using
  Locality Sensitive Hash Functions for High Speed Noun Clustering*. An early
  NLP application of random hyperplane hashing.
- Andoni and Indyk (2006), *Near-Optimal Hashing Algorithms for Approximate
  Nearest Neighbor in High Dimensions*. The theory of sublinear retrieval in
  Hamming space.
- Norouzi, Punjani and Fleet (2012), *Fast Search in Hamming Space with
  Multi-Index Hashing*. The practical index for exact Hamming search beyond a
  linear scan.
- Leskovec, Rajaraman and Ullman (2014), *Mining of Massive Datasets*,
  chapter 3. The textbook treatment of shingling, MinHash and locality-sensitive
  hashing.
