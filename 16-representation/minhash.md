# MinHash — Jaccard similarity from a handful of minima

MinHash answers a narrow question very well: how similar are two sets? It
replaces each set with a short signature such that the fraction of matching
coordinates is an unbiased estimate of the Jaccard similarity. The signature
is small, mergeable, and computable in one pass. That combination is why
MinHash still sits inside deduplication pipelines, search indexes and genome
sketchers.

This atom implements four variants. `minhash` is the classic sketch with
independent hash functions. `lsh_banding` keeps that sketch and adds banded
locality-sensitive hashing, which turns signature equality into candidate
pairs. `one_permutation` replaces the independent hashes with bins of a single
hash. `b_bit` stores only the low bits of each minimum and corrects the
resulting collision bias.

The demo builds 80 documents from eight topics, 32 shared words per topic and
eight random extra words per document. A 64-hash sketch estimates all 3,160
pairwise Jaccards with mean absolute error 0.023. Twelve bands of five rows
retrieve 87.5% of the 360 pairs above Jaccard 0.5 while proposing only 315
candidate pairs out of 3,160. A densified one-permutation sketch matches that
accuracy, while leaving empty bins as a shared sentinel inflates the mean
estimate by 0.268. Four-bit sketches overestimate similarity by 0.052 on
average; the chance correction reduces that bias to 0.0004.

## Intuition

A document is a set of shingles or tokens. Exact Jaccard similarity is one
intersection and one union: cheap for a pair, expensive for all pairs, and it
requires both documents to be present. A search index with a million documents
has half a trillion pairs. Even at a microsecond per pair, that is days of
work, and the documents have to be stored somewhere.

MinHash compresses each document before the comparison. Pick a random order of
the whole vocabulary. The first word of the document in that order is a random
element of the document. If two documents share most of their words, the first
word of their union is likely to be a shared word, in which case both
documents report the same first word. If the documents are disjoint, their
first words are different. The probability that the two first words agree is
exactly the Jaccard similarity.

One random order gives one bit of information: agree or disagree. Repeat with
k independent orders and count agreements. The count divided by k is a
binomial estimate of the similarity. With 64 orders the standard error is at
most 0.0625, and it is smaller when the true similarity is near zero or one.
The signature is the vector of first words, one per order. Two documents are
compared by counting equal coordinates, which costs k integer comparisons and
never touches the original text.

The sketch also makes storage cheap. A signature is k integers, and the
integers can be truncated. Four bits per coordinate still carry useful signal
once the collision rate is corrected. A million 64-coordinate sketches at four
bits each occupy 32 megabytes, small enough to keep in memory.

Banded LSH uses the sketch as a set of short fingerprints. Split the k
coordinates into b bands of r coordinates. If two documents agree on all r
coordinates of any band, they become a candidate pair. A pair with similarity
s agrees on one band with probability s^r, so it is missed only if every band
disagrees, which happens with probability (1-s^r)^b. Choosing b and r moves
the threshold. The candidate set is a high-recall filter: it contains most
true near-duplicates and a controllable number of false candidates, and only
the candidates need exact or sketch-based scoring.

One-permutation hashing attacks the cost of k independent permutations. Apply
one permutation, split its range into k bins, and record the minimum in each
bin. Each non-empty bin is a MinHash sample. The catch is that most bins are
empty when documents are short: with 40 tokens and 64 bins, about 34 bins are
empty. Leaving them as a sentinel makes every pair of empty bins look like a
match, which destroys the estimate. Densification fills each empty bin with a
minimum from a second hash. The result is close to the independent sketch at
roughly half the hashing work.

The b-bit variant is the same idea applied to the output. Keep the low b bits
of every minimum. Equal minima still match, but unequal minima now collide
with probability 2^-b. The raw match rate is therefore J + (1-J)2^-b rather
than J. Subtracting the chance rate and rescaling recovers an estimate of J.
The correction costs nothing and turns a biased four-bit sketch into a usable
one.

## Variants

| variant | sketch | cost | strength | weakness |
|:--|:--|:--|:--|:--|
| `minhash` | k minima | k hashes/token | unbiased | k passes |
| `lsh_banding` | banded minima | bucket table | avoids pairs | tuning |
| `one_permutation` | binned minima | densify bins | fewer hashes | empty bins |
| `b_bit` | low b bits | correction | tiny | more variance |

- **`minhash`** — the reference implementation. Each token is hashed with k
  independent linear functions, and the minimum per function is kept. The
  estimator is unbiased and its error is governed by k. Use it when documents
  are large enough that k is much smaller than the token count, or when you
  need a sketch that can be merged: the coordinatewise minimum of two
  signatures is the signature of the union.

- **`lsh_banding`** — the same signature, read in bands. A band is a bucket
  key; documents that share a key become candidates. This is the variant that
  makes MinHash useful at corpus scale, because it avoids the quadratic pair
  enumeration. The price is two parameters and a threshold that must be
  chosen for the similarity range you care about.

- **`one_permutation`** — one hash, k bins, one minimum per bin. It removes
  a large part of the k-fold hashing cost. Empty bins have to be handled
  explicitly: the demo shows that a shared sentinel inflates the mean estimate
  from 0.120 to 0.388, while densification brings the error back to 0.019. Use
  it when hashing is the bottleneck and documents are not much longer than k.

- **`b_bit`** — truncate each minimum to b bits and correct the match rate.
  Four bits give a 16-fold reduction in signature size and, after correction,
  a mean absolute error of 0.033 on this corpus, against 0.023 for the full
  sketch. The variance grows as b shrinks, and the correction clips at zero
  for pairs with very low similarity. Use it when memory, not accuracy, is the
  binding constraint.

All four variants estimate the same quantity and can be compared by the same
match-counting interface. The differences are how the minima are produced and
how the matches are turned back into a similarity.

## Derivation

### Jaccard similarity and the minimum

Let \\(A\\) and \\(B\\) be non-empty subsets of a finite universe \\(U\\). The
Jaccard similarity is

$$
J(A,B)=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}.
\qquad (1)$$

It is the probability that a uniformly random element of \\(A\cup B\\) also
belongs to \\(A\cap B\\). That reading is the whole of MinHash.

Let \\(h\\) be a uniformly random permutation of \\(U\\), represented as a
hash function with no collisions. Write \\(\min h(A)\\) for the element of
\\(A\\) with the smallest hash. The key identity is

$$
\mathrm{P}\left[\min h(A)=\min h(B)\right]=J(A,B).
\qquad (2)$$

To see it, let \\(z\\) be the element of \\(A\cup B\\) with the smallest hash.
Because \\(h\\) is uniform, \\(z\\) is uniform over \\(A\cup B\\). If
\\(z\in A\cap B\\), then both minima are \\(z\\). If \\(z\in A\setminus B\\),
then \\(\min h(A)=z\\) but \\(\min h(B)>z\\), so the minima differ; the case
\\(z\in B\setminus A\\) is symmetric. The probability of agreement is
therefore the probability that \\(z\\) is shared, which is equation (1).

### The sketch estimator

Draw \\(k\\) independent permutations \\(h_1,\dots,h_k\\) and define the
signature of \\(A\\) as \\(m(A)=(m_1(A),\dots,m_k(A))\\), where
\\(m_i(A)=\min h_i(A)\\). The estimator is the fraction of matching
coordinates:

$$
\hat{J}=\frac{1}{k}\sum_{i=1}^{k}\mathbf{1}[m_i(A)=m_i(B)],
\qquad
\mathrm{Var}(\hat{J})=\frac{J(1-J)}{k}.
\qquad (3)$$

Each indicator is Bernoulli(\\(J\\)) by equation (2), and the permutations are
independent. The variance is largest at \\(J=1/2\\), where the standard error
is \\(1/(2\sqrt{k})\\): 0.0625 for \\(k=64\\) and 0.031 for \\(k=256\\). A
sketch of 64 coordinates is enough to separate near-duplicates from unrelated
documents, but not enough to rank documents whose similarities differ by a few
hundredths.

The estimator is also mergeable. If \\(m(A)\\) and \\(m(B)\\) are sketches of
two sets, the coordinatewise minimum is a sketch of \\(A\cup B\\). That makes
MinHash a streaming summary: a shard can sketch its documents, and the reducer
can combine sketches without seeing the originals.

### A hash family

A random permutation of a large universe is expensive to represent. The code
uses the standard modular linear family. Map each token to an integer \\(x\\)
with a stable byte hash, then draw

$$
h_{a,b}(x)=(ax+b)\bmod p,
\qquad a\in\{1,\dots,p-1\},\quad b\in\{0,\dots,p-1\},
\qquad (4)$$

where \\(p=2^{32}-5\\) is prime. For fixed \\(a\neq0\\), the map is a
permutation of \\(\{0,\dots,p-1\}\). A random \\(a,b\\) therefore gives a
random-looking order, and the identity of the minimum is close to uniform over
the set. The family is not exactly min-wise independent, but the approximation
is more than good enough for similarity estimation, and it is what most
implementations use.

The token hash must be stable across processes and machines. Python's built-in
`hash` is salted per process, so it is unusable for a persisted sketch. The
code uses FNV-1a over the UTF-8 bytes and then reduces modulo \\(p\\). The
reduction is not free of collisions, but a collision changes a minimum only
when it involves the smallest element, and the probability is negligible for
real vocabularies.

### One permutation and densification

One permutation hashing applies a single hash \\(h_1\\), assigns each token to
bin \\(h_1(x)\bmod k\\), and keeps the smallest within-bin rank:

$$
m_j(A)=\min_{x\in A:\ h_1(x)\bmod k=j}\lfloor h_1(x)/k\rfloor.
\qquad (5)$$

For a bin that contains elements of both sets, the minimum is the first
element of \\(A\cup B\\) in that bin, so it agrees with probability equal to
the share of shared elements in the bin. Averaged over the random assignment,
each bin that is non-empty in both sets is an unbiased Bernoulli(\\(J\\))
sample. A bin that is empty in one or both sets carries no such sample.

The naive fix is to leave empty bins at a sentinel value, say \\(p\\). Then
every pair of empty bins matches, whatever the documents contain. With 40
tokens and 64 bins, more than half the bins are empty, so the sentinel
dominates the estimate. The demo measures the effect: the mean estimate rises
from the true 0.120 to 0.388. Densification replaces the sentinel with a
minimum from a second hash:

$$
m_j(A)=
\begin{cases}
\text{as in (5)}, & A_j\neq\emptyset,\\
\min_{x\in A}h^{(j)}_2(x), & A_j=\emptyset.
\end{cases}
\qquad (6)$$

Empty-empty bins now compare two independent samples of the two sets and
match with probability near \\(J\\). Bins that are empty for one set and
non-empty for the other compare a second-hash minimum with a first-hash rank,
which almost never matches; that is the residual bias of the scheme. On this
corpus the densified estimate has mean bias \\(-0.003\\) and mean absolute
error 0.019, slightly better than the independent sketch at the same
\\(k\\).

The number of empty bins is predictable. If the \\(T\\) tokens of a document
land independently in \\(k\\) bins, the expected count is

$$
\mathrm{E}[N_{\mathrm{empty}}]=k\left(1-\frac{1}{k}\right)^{T}
\approx k e^{-T/k}.
\qquad (7)$$

For \\(T=40\\) and \\(k=64\\) this is about 34 empty bins, which is why the
sentinel is so damaging and why densification has real work to do. If \\(T\\)
is much larger than \\(k\\), few bins are empty and the saving from one
permutation is small; one-permutation hashing is most attractive for short
sets or large \\(k\\).

### Banded locality-sensitive hashing

Split the \\(k\\) coordinates into \\(b\\) bands of \\(r\\) coordinates, so
\\(k=br\\). A band is a bucket key. Two documents collide in one band if all
\\(r\\) coordinates agree, which happens with probability \\(s^r\\) for a pair
with similarity \\(s\\). They become candidates if at least one of the \\(b\\)
bands collides, so

$$
\mathrm{P}[\text{candidate}\mid J=s]=1-(1-s^r)^b.
\qquad (8)$$

The bands are disjoint slices of the same signature and therefore not fully
independent, but the formula is accurate enough to choose parameters. The
curve is an S-shape: near zero for small \\(s\\), near one for large \\(s\\),
with a transition around the threshold where the probability is one half.
Solving \\(1-(1-s^r)^b=1/2\\) gives

$$
s^*=\left(1-\left(\frac{1}{2}\right)^{1/b}\right)^{1/r}.
\qquad (9)$$

The demo uses \\(b=12\\) and \\(r=5\\), so \\(s^*=0.562\\). A pair at the mean
positive similarity of 0.667 collides with probability 0.867, close to the
observed recall of 0.875. The candidate fraction among all pairs averages the
same curve over the corpus similarity distribution:

$$
\frac{C}{n(n-1)/2}\approx
\mathrm{E}\left[1-(1-J^r)^b\right].
\qquad (10)$$

Here 315 of 3,160 pairs become candidates, so 90% of the exact comparisons are
avoided. The price is that the filter is not a classifier: a candidate is not
a near-duplicate, only a pair worth scoring.

### b-bit sketches

Store only the low \\(b\\) bits of each minimum. Equal minima still match, and
unequal minima collide with probability \\(2^{-b}\\) if their low bits are
uniform and independent. The probability that a coordinate matches is
therefore

$$
\mathrm{P}[m_i(A)=m_i(B)]=J+(1-J)2^{-b}.
\qquad (11)$$

Let \\(\hat{p}\\) be the observed match rate. Inverting equation (11) gives the
b-bit estimator

$$
\hat{J}_b=\frac{\hat{p}-2^{-b}}{1-2^{-b}}.
\qquad (12)$$

The correction is exact in expectation and clips to \\([0,1]\\) in code
because sampling noise can push \\(\hat{p}\\) below the chance rate. In
practice it does not recover the precision lost by truncation: four bits are
noisier than sixteen. The demo's four-bit sketch has raw bias \\(+0.052\\) and
corrected bias \\(+0.0004\\), with mean absolute error rising from 0.023 to
0.033. Eight bits are nearly indistinguishable from the full sketch on this
corpus.

### Choosing k

The binomial model gives a practical sample-size rule. Hoeffding's inequality
for a sum of independent bounded indicators says

$$
\mathrm{P}\left(\lvert\hat{J}-J\rvert\ge\epsilon\right)
\le 2\exp(-2k\epsilon^2).
\qquad (13)$$

For a 95% guarantee of an error below 0.05, \\(k\\) around 740 is enough;
for an error below 0.1, \\(k\\) around 185. The constants are pessimistic, and
most retrieval systems use 64 to 256 hashes because they care about ranking
near-duplicates, not about absolute error on every pair.

Storage is the other half of the choice. A full sketch uses 64 bits per
coordinate, so \\(64k\\) bits in total, or \\(bk\\) bits after truncation,
against roughly \\(T\log_2 V\\) bits for a sparse document of \\(T\\) tokens
over a vocabulary of size \\(V\\):

$$
\text{sketch bits}=kb,
\qquad
\text{token-id bits}\approx T\log_2 V.
\qquad (14)$$

For the demo's 40-token documents, a 64-coordinate 64-bit sketch is 512
bytes, larger than the 160 bytes of 32-bit token ids. The four-bit sketch is
32 bytes and is genuinely smaller. MinHash is not automatically a compression
scheme; it is a comparison scheme that becomes a compression scheme when the
documents are long or the coordinates are truncated.

## Code walkthrough

The file has one class and a small demo harness. The class separates signature
construction from similarity estimation, which is what lets the same
`similarity` method serve four different signature formats.

### Stable token hashing

Every sketch depends on a hash that does not change between runs.

```python
def _stable_hash(token: str) -> int:
    """FNV-1a over the UTF-8 bytes; independent of Python's salted `hash`."""
    value = 14_695_981_039_346_656_037
    for byte in token.encode("utf-8"):
        value ^= byte
        value = (value * 1_099_511_628_211) & MASK64
    return value % PRIME
```

The offset basis and multiplier are the 64-bit FNV-1a constants. The mask
keeps the running value at 64 bits, and the final reduction maps into the field
used by the linear hash family. Python's `hash` would be shorter, but it is
salted per process, so a sketch written to disk today would not match a sketch
computed tomorrow.

### Independent minima

`_minhash` is the vectorised core of the classic variant.

```python
    def _minhash(self, hashes: np.ndarray) -> np.ndarray:
        values = (self._a[:, None] * hashes[None, :]
                  + self._b[:, None]) % np.uint64(PRIME)
        return values.min(axis=1)
```

`hashes` has one entry per token, `self._a` and `self._b` have one entry per
hash function, and the broadcast produces a \\(k\times T\\) matrix. The
minimum over axis 1 is the signature. Every operand is below
\\(p<2^{32}\\), so the product and the addition together stay below
\\(2^{64}\\) and the `uint64` arithmetic does not wrap; one modulo is enough.

`signature` dispatches between this path and the one-permutation path, then
applies the b-bit mask at the end.

```python
        for index, document in enumerate(rows):
            hashes = self._hashes(document)
            if self.variant == "one_permutation":
                signatures[index] = self._one_permutation(hashes)
            else:
                signatures[index] = self._minhash(hashes)
        if self.variant == "b_bit":
            signatures &= np.uint64((1 << self.bits) - 1)
```

The mask is applied after the minima, not before. Truncating first would
change which token is the minimum in each coordinate, which is a different
(and worse) estimator. The b-bit theory assumes the full minima are computed
and only the stored representation is truncated.

### One permutation and densification

The one-permutation path uses one hash for binning and rank, then a second
family only for the bins that came out empty.

```python
    def _one_permutation(self, hashes: np.ndarray) -> np.ndarray:
        first = (np.uint64(self._a1) * hashes
                 + np.uint64(self._b1)) % np.uint64(PRIME)
        bins = (first % np.uint64(self.num_hashes)).astype(np.intp)
        values = first // np.uint64(self.num_hashes)
        signature = np.full(self.num_hashes, PRIME, dtype=np.uint64)
        np.minimum.at(signature, bins, values)
        empty = np.flatnonzero(signature == PRIME)
        if self.densify and len(empty):
            second = (self._a2[empty, None] * hashes[None, :]
                      + self._b2[empty, None]) % np.uint64(PRIME)
            signature[empty] = second.min(axis=1)
        return signature
```

`bins` selects the bin and `values` is the within-bin rank; taking the
minimum of the ranks is equivalent to taking the minimum of the original hash
within each bin. `np.minimum.at` is an unbuffered scatter-min, which is the
right primitive because several tokens can land in the same bin. The sentinel
`PRIME` is a value no real hash can take, so the empty mask is exact.

Densification is deliberately conditional. Filling every bin would waste work,
and filling only the empty ones keeps the cost proportional to the number of
collisions in the bin assignment. The second hash is indexed by the empty bin,
so each empty bin gets its own random order; a single shared second hash would
make empty bins correlate with each other.

### Correcting b-bit estimates

The correction is one line of algebra wrapped in validation.

```python
        matches = float(np.mean(left == right))
        if self.variant == "b_bit":
            chance = 2.0 ** (-self.bits)
            return float(np.clip((matches - chance) / (1.0 - chance), 0.0, 1.0))
        return matches
```

`matches` is \\(\hat{p}\\) in equation (11). Subtracting `chance` removes the
collisions between unequal minima, and dividing by `1 - chance` rescales the
remaining mass back to the unit interval. The clip is not cosmetic: with four
bits and a true similarity near zero, a finite sample can produce
\\(\hat{p}<2^{-b}\\), and an unclipped estimate would be negative.

### Banded candidate generation

`candidates` is a separate method because LSH changes the cost model, not the
sketch.

```python
        signatures = self.signature(documents)
        pairs = set()
        for band in range(self.bands):
            start = band * self.rows
            block = signatures[:, start:start + self.rows].tolist()
            buckets: dict[tuple, list[int]] = {}
            for index, key in enumerate(map(tuple, block)):
                bucket = buckets.setdefault(key, [])
                for other in bucket:
                    pairs.add((other, index))
                bucket.append(index)
        return sorted(pairs)
```

Each band gets a fresh bucket table. The inner loop adds a pair the first time
the current document meets an earlier document in a bucket; `set` removes
duplicates from pairs that collide in several bands. Converting the NumPy rows
to Python tuples is necessary because arrays are not hashable. The output is
sorted so the demo and any caller see a deterministic order.

### The corpus and the claims

The demo's corpus makes the similarity structure explicit: each document is a
topic base plus noise.

```python
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(vocabulary)]
    bases = [set(rng.choice(words, size=base, replace=False).tolist())
             for _ in range(clusters)]
    documents, labels = [], []
    for index in range(count):
        label = index % clusters
        extra = set(rng.choice(words, size=noise, replace=False).tolist())
        documents.append(bases[label] | extra)
        labels.append(label)
```

Two documents from the same topic share the 32-word base and usually differ
in their eight noise words; two documents from different topics share only
accidental noise. That produces a bimodal similarity distribution: within
topic around 0.67, across topics around 0.03. It is a clean test bed for a
sketch whose job is to preserve the order of similarities, not to model text.

The first claim is that the classic sketch is accurate at a modest size.

```python
    assert error.mean() < 0.04
    assert error.max() < 0.20
    assert self_similarity == 1.0
```

The mean error is 0.023 and the worst pair is off by 0.164. A worst case of
that size is expected: with 3,160 pairs and a per-pair standard error of up to
0.0625, a handful of errors above 0.15 are ordinary. The self-similarity check
catches an off-by-one in the minimum or a signature that depends on token
order.

The known-pair check pins the estimator to an exact value rather than a
corpus average.

```python
    known_left = {"a", "b", "c", "d"}
    known_right = {"a", "b", "e", "f"}
    known = MinHash("minhash", num_hashes=512, seed=3)
    known_signature = known.signature([known_left, known_right])
    known_estimate = known.similarity(known_signature[0], known_signature[1])
```

The exact Jaccard is \\(2/6=1/3\\). With 512 hashes the estimate is 0.371,
within the four-standard-error band used by the assertion. This is the
smallest test that would fail if the hash family, the minimum, or the match
count were wrong.

The LSH claim is about recall and selectivity together.

```python
    assert recall > 0.75
    assert false_positives < 0.01
    assert 0.55 < threshold < 0.57
```

Recall alone is trivial to maximise by returning every pair; the
false-positive rate alone is trivial to minimise by returning nothing. The
demo fixes the ground-truth threshold at 0.5, chooses bands for a theoretical
threshold of 0.562, and checks that the observed candidate set is both
selective and complete enough. The small gap between 0.867 predicted and 0.875
observed is sampling noise in the band collisions.

The one-permutation claim is a contrast between two ways of handling empty
bins.

```python
    assert one_error < 0.05
    assert abs(one_bias) < 0.02
    assert raw_bias > 0.20
    assert one_error < abs(raw_bias)
```

The densified sketch is accurate; the sentinel sketch is not. The comparison
is the point. If you implement one-permutation hashing and forget the empty
bins, the sketch looks fine on identical documents and wildly overestimates
similarity on everything else.

The b-bit claim is that the correction removes the first-order bias.

```python
        assert corrected_error <= raw_error + 0.002
        assert abs(corrected_bias) < abs(raw_bias) + 0.005
```

The tolerance on the error is there because a correction can add variance even
when it removes bias; on this corpus it also lowers the error at four and
eight bits. The bias assertion is the important one: raw four-bit matches are
biased upward by 0.052, and the corrected estimate is off by 0.0004.

## Complexity

Let \\(n\\) be the number of documents, \\(T\\) the average number of tokens,
\\(k\\) the signature length, \\(b\\) the number of bands and \\(r\\) the rows
per band. Building a classic signature costs \\(O(nkT)\\) time: for each
document, each of the \\(k\\) hashes touches every token. Memory is \\(O(nk)\\)
for the signatures, or \\(O(nkb)\\) bits when each coordinate is truncated to
\\(b\\) bits.

One-permutation hashing costs \\(O(n(T+ET))\\) where \\(E\\) is the number of
empty bins, because the first hash touches every token once and densification
touches every token once per empty bin. From equation (7), the expected count
is about \\(ke^{-T/k}\\), so the cost is between \\(O(nT)\\) for long documents
and \\(O(nkT)\\) for very short ones. It is never asymptotically worse than the
classic sketch and is usually a constant-factor improvement.

Comparing two signatures costs \\(O(k)\\) and all pairs cost \\(O(n^2k)\\).
Exact Jaccard on all pairs costs \\(O(n^2T)\\), so the sketch is a win only
when \\(k<T\\). On the demo's 40-token documents with \\(k=64\\), the sketch is
actually larger than the token set; the win comes from LSH, which evaluates
only \\(C\\) candidate pairs instead of all \\(n(n-1)/2\\). Candidate generation
costs \\(O(nb)\\) bucket insertions plus \\(O(C)\\) pair insertions, and scoring
the candidates costs \\(O(Ck)\\). With \\(C=315\\) and 3,160 pairs, the LSH path
does roughly a tenth of the comparisons.

The demo's operation counts are: 80 documents, 3,160 pairs, 64 hashes for the
main sketch, 512 hashes for the known-pair check, 60 hashes in 12 bands for
LSH, 64 bins for one-permutation, and 16 malformed calls. Those are the
numbers to reproduce; wall-clock time depends on the machine and on how NumPy
is linked.

## Failure modes

1. **Empty documents.** Jaccard is undefined for an empty set, and MinHash has
   no minimum to take. The code rejects empty documents rather than returning
   a sentinel similarity. If your pipeline can produce empty documents,
   filter them or define an explicit policy before sketching.

2. **Sentinel empty bins in one-permutation hashing.** Leaving empty bins at a
   shared value makes every pair of empty bins match. The demo's mean estimate
   rises from 0.120 to 0.388, an error larger than most similarities being
   measured. The diagnostic is to inspect the fraction of empty bins; if it is
   non-trivial, densify or skip one-sided bins.

3. **A sketch larger than the document.** With 64 coordinates of 64 bits each,
   the sketch is 512 bytes. A short document of 40 token ids is 160 bytes.
   MinHash is then a comparison accelerator, not a compression scheme. Use
   b-bit sketches, reduce \\(k\\), or store the original ids for short
   documents.

4. **Too few hashes.** The standard error at \\(J=0.5\\) is
   \\(1/(2\sqrt{k})\\). At \\(k=16\\) that is 0.125, which cannot separate a
   0.60 pair from a 0.85 pair reliably. Choose \\(k\\) from the similarity gap
   you need to resolve, not from a default.

5. **A mismatched LSH threshold.** The band parameters set the similarity at
   which a pair is likely to become a candidate, not the similarity you
   eventually report. A threshold above the near-duplicate range loses recall;
   below it, the candidate set approaches all pairs. Plot equation (8) for
   the candidate parameters before deploying them.

6. **Bucket skew.** A very common band key, such as a band of all zeros from a
   low-entropy token set, puts many documents in one bucket and produces a
   quadratic candidate set. The usual remedies are to remove stopwords, weight
   tokens by inverse document frequency, or use a band keyed by a stronger
   hash. A candidate explosion is a data problem, not a bug in the sketch.

7. **Too few bits.** The chance correction removes the first-order bias, but
   low-bit collisions add noise, and the correction divides by \\(1-2^{-b}\\),
   which amplifies it. At four bits the estimate is usable on this corpus; at
   two bits the chance rate is a quarter and the correction is dominated by
   sampling noise. Compare the b-bit sketch with a full sketch on held-out
   pairs before reducing \\(b\\).

8. **Unstable or adversarial hashing.** A per-process hash breaks persistence.
   A hash with known collisions lets an adversary force minima to agree.
   Use a stable hash and, in adversarial settings, a keyed hash whose seed is
   not public.

9. **Jaccard is not always the right similarity.** It ignores term frequency,
   token order and weights. Two documents that repeat a word ten times have
   the same set similarity as documents that mention it once. For weighted
   sets use weighted MinHash or a cosine-style sketch; for ordered sequences
   use shingles that encode order.

## Applications

- **Near-duplicate detection.** Shingle documents, sketch them, and cluster
  or deduplicate by estimated Jaccard. This is the original Broder use case
  and still the standard first pass on web crawls, news wires and log corpora.
- **Plagiarism and copy detection.** A sentence or paragraph is a set of
  word n-grams; a shared sketch is evidence of shared text. LSH makes the
  search sublinear in the corpus size.
- **Search and candidate generation.** MinHash-LSH is a cheap recall layer
  before a cross-encoder or an exact scorer. Spark's `MinHashLSH` and
  `datasketch` expose exactly this pattern.
- **Genome sketching.** MinHash of k-mer sets estimates Jaccard between
  genomes without alignment; Mash and similar tools use this to cluster
  sequencing reads and detect species.
- **Recommendation and set overlap.** Users as sets of items, queries as sets
  of clicked documents, and tags as sets of words all admit the same sketch.
  The mergeability of MinHash is useful when user histories arrive in shards.
- **Streaming deduplication.** A sketch can be updated with new tokens by
  taking coordinatewise minima, so a stream processor can maintain one
  signature per document without buffering the document.
- **Where it is a trap.** Sets of a few dozen tokens are cheaper to compare
  exactly than to sketch at 64 hashes. Weighted, ordered or numeric vectors
  need a different similarity. And a MinHash estimate is not a distance
  metric: it is a noisy similarity with a known variance, so downstream
  thresholds need slack.

## References

- Broder (1997), *On the Resemblance and Containment of Documents*. The
  original MinHash sketch and the shingling pipeline for near-duplicate
  detection.
- Broder, Charikar, Frieze and Mitzenmacher (2000), *Min-Wise Independent
  Permutations*. The probabilistic foundation and the hash-family
  approximation.
- Indyk and Motwani (1998), *Approximate Nearest Neighbors: Towards Removing
  the Curse of Dimensionality*. Locality-sensitive hashing as a general
  framework.
- Li, Owen and Zhang (2012), *One Permutation Hashing*. Binning one
  permutation and the empty-bin problem.
- Shrivastava and Li (2014), *Densifying One Permutation Hashing via Rotation
  for Fast Near Neighbor Search*. The densification trick and its analysis.
- Li and König (2010), *b-Bit Minwise Hashing*. Truncated signatures and the
  chance-correction estimator.
- Leskovec, Rajaraman and Ullman (2014), *Mining of Massive Datasets*,
  chapter 3. The standard textbook treatment of shingling, MinHash and
  banded LSH.
- Ondov, Treangen, Melsted, Mallonee, Bergman, Koren and Phillippy (2016),
  *Mash: Fast Genome and Metagenome Distance Estimation Using MinHash*.
  MinHash at genome scale.
