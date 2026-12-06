# Byte-pair encoding — learning the vocabulary itself

Every language model starts with a tokenizer, and the tokenizer decides what
counts as a word. A character-level model has a tiny vocabulary and very long
sequences; a word-level model has a long vocabulary and no way to represent a
word it has not seen. Subword tokenizers sit between the two: they learn a
vocabulary of frequent character strings, so common words become one token and
rare words fall back to pieces.

This atom implements six tokenizers behind one `Tokenizer` class. BPE merges the
most frequent adjacent pair. WordPiece merges the pair with the best likelihood
ratio. Unigram starts from a large candidate set and prunes it. SentencePiece
folds spaces into a meta symbol. Byte-level BPE starts from the 256 byte values
and never emits an unknown token. The `merges` variant runs BPE until no pair
repeats, exposing the merge table itself.

The demo learns most variants on a six-word corpus and the byte-level model on
a short Unicode string. It checks the first merge and the vocabulary size,
verifies round trips, compares the unigram segmentation with the character
baseline, exercises Unicode through the byte-level model, and refuses 18
malformed calls. It is deterministic: words are sorted and ties are broken by
the lexicographically smallest pair, so no random seed is needed.

## Intuition

Tokenization is compression with a fixed decoder. The encoder maps text to a
sequence of vocabulary ids; the decoder maps the ids back to text. A good
vocabulary makes frequent strings cheap and keeps every string representable.
The tension is that a larger vocabulary shortens sequences but costs embedding
parameters and makes each token rarer during training.

```text
   text:      l o w e r
              | | | | |
   start:    [l][o][w][e][r][</w>]      one symbol per character
                 \  /
   merge 1:   [lo][w][e][r][</w>]       "lo" is frequent
                    \   /
   merge 2:   [lo][we][r][</w>]         "we" is frequent
                       \  /
   merge 3:   [lowe][r][</w>]           "lowe" is frequent
   ...
   final:     [lower</w>]               one token for a common word
```

The merge table is the model. Training discovers an ordered list of pairs; at
inference the same list is replayed on new text, left to right, in the order it
was learned. A pair that was merged early can no longer be split by a later
merge, which is why the order matters and why the table is stored, not just the
final vocabulary.

The variants differ in where the candidates come from and how they are ranked.
BPE is bottom-up and frequency-driven. WordPiece is also bottom-up but divides
by the frequency of the parts, which favours merges that make rare symbols
co-occur. Unigram is top-down: it starts with every substring, scores a
probabilistic model, and deletes tokens that the model can live without.
SentencePiece is a pre-tokenisation convention as much as an algorithm: it
makes whitespace an ordinary symbol so that detokenisation is exact. Byte-level
BPE removes the last source of unknowns by starting from bytes rather than
characters.

## Variants

- **`bpe`** — classic byte-pair encoding. Start with characters plus an
  end-of-word marker, merge the most frequent adjacent pair, and stop at
  `vocab_size`. Encoding replays every merge in order.
- **`wordpiece`** — the BERT tokenizer. The merge score is the pair count
  divided by the product of the two symbol counts, and encoding uses greedy
  longest-match against the final vocabulary.
- **`unigram`** — the SentencePiece unigram model. Seed every substring up to
  `max_piece` symbols, estimate unigram probabilities, prune the token whose
  removal costs the least likelihood, and encode with Viterbi.
- **`sentencepiece`** — BPE over a string in which every space has been replaced
  by `▁`. The meta symbol is an ordinary character during training, so tokens
  can include word boundaries and decoding restores the spaces exactly.
- **`byte_level`** — BPE over the UTF-8 bytes of the text. The base vocabulary is
  all 256 byte values, so every string is representable and `<unk>` is never
  needed; non-ASCII characters cost several bytes each.
- **`merges`** — BPE with no vocabulary target. It stops when no adjacent pair
  occurs more than once, which yields the smallest vocabulary that the merge
  process can reach on the training corpus and exposes the merge table.

All six share the same `fit`, `encode`, `decode` and `tokenize` interface. The
word-level variants split on whitespace and mark the end of each word with
`</w>`; `sentencepiece` and `byte_level` work on the raw string.

## Derivation

### Setup

Let the training corpus be a sequence of whitespace words with frequencies
\(f(w)\), and let \(s(w)\) be the symbol sequence for word \(w\). For the
word-level variants,

$$
s(w) = (w_1, w_2, \ldots, w_L, \mathrm{END}),
\qquad (1)$$

where each \(w_i\) is one character and \(\mathrm{END}\) is the atomic marker
`</w>`. The marker keeps word boundaries in the vocabulary: the token
`low</w>` is a complete word, while `low` is a prefix that can continue into
`lower`.

The count of an adjacent pair \((a,b)\) is the number of times it occurs,
weighted by word frequency:

$$
c(a,b)
= \sum_{w} f(w) \sum_{i=1}^{\lvert s(w)\rvert - 1}
\mathbf{1}\left[(s(w)_i, s(w)_{i+1}) = (a,b)\right].
\qquad (2)$$

For the demo corpus, the most frequent initial pair is `w+e` with count four:
it occurs in `lower`, `lowest`, `newer` and `newest`. The pairs `l+o`, `o+w`,
`n+e` and `e+w` each occur three times.

### BPE

BPE greedily selects the pair with the largest count:

$$
(a,b)^{\star} = \mathrm{arg\,max}_{(a,b)} c(a,b),
\qquad (3)$$

with ties broken by the lexicographically smallest pair so the result is
reproducible. Every occurrence of that pair in every word is replaced by the
new symbol \(ab\), and the merged token is added to the vocabulary. After
\(M\) merges,

$$
\lvert V \rvert = \lvert V_0 \rvert + M,
\qquad (4)$$

where \(V_0\) contains every character, the end marker, and `<unk>`. The demo
starts with ten symbols and reaches twenty after ten merges.

The first merge is `w+e`, so `we` becomes a token. The second merge is `l+o`,
then `n+e`, and so on. Note that the merge list is not the same as sorting all
substrings by frequency: after `w+e` becomes one symbol, the counts of pairs
involving `we` change, and later decisions see the updated segmentation. This
is the greedy, order-dependent part of BPE.

Encoding applies the learned merges in order:

$$
\mathrm{encode}(x)
= \mathrm{merge}_{M}\circ\cdots\circ\mathrm{merge}_{1}(s(x)).
\qquad (5)$$

A merge can only join symbols that are adjacent at that point, which is why
replaying the table on new text is well defined. It also means encoding cost
grows with the number of merges, not just with the text length.

### WordPiece

WordPiece uses the same merge loop with a different score:

$$
\mathrm{score}(a,b)
= \frac{c(a,b)}{c(a)\,c(b)},
\qquad (6)$$

where \(c(a)\) and \(c(b)\) are the weighted symbol counts. Dividing by the
parts' frequencies stops a merge from winning merely because both symbols are
common. A pair of rare symbols that always occur together receives a high
score, which is exactly the evidence that they form a unit.

On the demo corpus, `s+t` scores

$$
\frac{2}{2\cdot 2} = 0.5,
\qquad (7)$$

while `w+e` scores \(4/(6\cdot 5)=0.133\). WordPiece therefore merges `st`
first, even though BPE merges `we` first. That single comparison is the
cleanest demonstration of the difference between the two criteria.

WordPiece encoding is not a replay of the merge table. It uses greedy
longest-match: at each position, take the longest vocabulary token that matches
the remaining symbols. The result is a segmentation that is locally optimal,
not necessarily globally optimal; the unigram variant below fixes that with
Viterbi.

### Unigram

The unigram model treats a segmentation \(t_1,\dots,t_K\) of a word as
independent tokens:

$$
P(t_1,\dots,t_K) = \prod_{k=1}^{K} p(t_k),
\qquad
\log P = \sum_{k=1}^{K}\log p(t_k).
\qquad (8)$$

Training starts with a large candidate vocabulary: every contiguous substring
of every word, up to `max_piece` symbols, including the end marker. Each
candidate's count is its weighted occurrence count, and its probability is the
count divided by the total.

The best segmentation of a symbol sequence is found by dynamic programming.
Let \(V[i]\) be the best log probability of the prefix of length \(i\). Then

$$
V[i] = \max_{t\,:\,t \text{ matches ending at } i}
\left(V[i-\lvert t\rvert] + \log p(t)\right),
\qquad (9)$$

with \(V[0]=0\). The demo's `lowest` is segmented as `low` + `est</w>`, with
total log probability \(-5.8655\). The character-by-character segmentation
scores \(-17.6875\), so the learned pieces are doing real work.

Pruning removes tokens one at a time. For a vocabulary \(V\) and corpus
likelihood \(\mathcal{L}(V)\), the cost of deleting token \(t\) is

$$
\Delta(t) = \mathcal{L}(V) - \mathcal{L}(V \setminus \{t\}),
\qquad (10)$$

and the token with the smallest \(\Delta(t)\) is deleted. Single symbols are
protected, because a vocabulary that cannot spell an unseen word has no
fallback. The demo prunes to fifteen real tokens plus `<unk>`, for sixteen ids.

This is a simplified unigram trainer: probabilities are re-estimated from the
fixed substring counts after each deletion rather than by expectation
maximisation over all segmentations. The pruning criterion is the same; the
numbers are less smooth than a production SentencePiece model.

### SentencePiece

SentencePiece removes the pre-tokenisation step. It replaces every space with
the meta symbol `▁` before training, so whitespace is part of the token
sequence:

$$
\mathrm{encode}(x) = \mathrm{BPE}(x.\mathrm{replace}(\text{" "}, \text{"▁"})).
\qquad (11)$$

Decoding reverses the substitution. Because `▁` is an ordinary character, a
token can contain one or more word boundaries, and repeated spaces are
preserved. The demo encodes `"low  lower"` and recovers both spaces exactly.
The vocabulary reaches eighteen tokens, including `<unk>` and `▁`.

The real SentencePiece library adds normalisation (Unicode NFKC, whitespace
collapsing) and a dummy prefix. Those are configuration choices, not part of
the BPE arithmetic; this atom keeps the raw string so the round trip is
auditable.

### Byte-level BPE

Byte-level BPE starts from the 256 possible byte values:

$$
V_0 = \{0,1,\ldots,255\},
\qquad (12)$$

so every UTF-8 string is representable. A non-ASCII character is two, three or
four bytes, and the merge process can learn to combine those bytes into a
single token. The demo fits on `"banana banana café ☕"` and reaches 261 tokens
after five merges. It then encodes `"naïve café ☕"` to sixteen ids, none of
which is `<unk>`, and decodes them back exactly.

The cost is sequence length. A typical Chinese character is three bytes, so a
byte-level tokenizer needs roughly three times as many initial symbols as a
character-level one for the same text; merges recover some of that, but not
all. The benefit is that the vocabulary never has a hole: there is no character
outside the model, only bytes that may be less familiar.

### Compression

The practical quantity is tokens per word or characters per token. If a corpus
has \(W\) words and encodes to \(T\) tokens, then

$$
C = \frac{T}{W}
\qquad (13)$$

is the average number of tokens per word. Lower is cheaper for the model's
context window and for attention, but a very low \(C\) usually means a large
vocabulary and many rare tokens. The demo's BPE model encodes `low` as one
piece and `lowest` as two, while `lower` and `lowest` share the prefix token
`lowe`; frequent words are cheap and related words share material.

The merge table also gives an upper bound on encoding cost: at most \(M\)
passes over the symbol sequence, each pass linear in its length. A production
implementation replaces the replay with a priority queue over adjacent pairs
and a rank per merge, which brings encoding close to linear in the number of
output tokens.

## Code walkthrough

### Pair counts and merging

`_pair_counts` is equation (2) in code. `_merge` performs one left-to-right
replacement, and `_symbol_counts` supplies the denominators for WordPiece:

```python
def _pair_counts(sequences) -> dict:
    """Count adjacent symbol pairs, weighted by sequence frequency."""
    counts = {}
    for symbols, frequency in sequences:
        for left, right in zip(symbols, symbols[1:], strict=False):
            pair = (left, right)
            counts[pair] = counts.get(pair, 0) + frequency
    return counts


def _symbol_counts(sequences) -> dict:
    """Count individual symbols, weighted by sequence frequency."""
    counts = {}
    for symbols, frequency in sequences:
        for symbol in symbols:
            counts[symbol] = counts.get(symbol, 0) + frequency
    return counts


def _merge(symbols, pair):
    """Replace every non-overlapping occurrence of `pair` left to right."""
    out = []
    i = 0
    while i < len(symbols):
        if (i + 1 < len(symbols) and symbols[i] == pair[0]
                and symbols[i + 1] == pair[1]):
            out.append(pair[0] + pair[1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out
```

The `strict=False` argument is explicit because the two iterators have
different lengths by construction; the shorter one ends the zip. `_merge`
advances by two on a match, so overlapping occurrences such as `aaa` with pair
`aa` produce `aa` + `a`, not `a` + `aa`. That is the standard left-to-right
rule and it keeps the merge order deterministic.

### Installing the vocabulary

`_store` puts `<unk>` first for word-level models and sorts everything else.
Sorting is not cosmetic: it fixes the id of every token, which makes the demo's
ids and the merge table comparable across runs:

```python
    def _store(self, vocab, merges) -> None:
        """Install a vocabulary and merge table in a deterministic order."""
        special = [] if self.variant == "byte_level" else [UNK]
        self.merges_ = merges
        self.vocabulary_ = special + sorted(vocab - set(special))
        self.token_to_id_ = {
            token: i for i, token in enumerate(self.vocabulary_)}
        self.vocab_size_ = len(self.vocabulary_)
        self.unk_id_ = self.token_to_id_.get(UNK)
```

A byte-level model has no `<unk>` at all, so `unk_id_` is `None`. Every other
variant reserves id zero for it. The vocabulary size is derived from the list,
not passed in, so the reported size always matches the ids that `decode`
accepts.

### The merge loop

`_fit_merges` serves BPE, WordPiece and the `merges` variant. The criterion is
a parameter; the rest of the loop is shared:

```python
    def _fit_merges(self, text: str, criterion: str) -> None:
        """Shared BPE and WordPiece merge loop."""
        frequencies = {}
        for word in text.split():
            frequencies[word] = frequencies.get(word, 0) + 1
        sequences = []
        single = set()
        for word in sorted(frequencies):
            symbols = list(word) + [END]
            single.update(symbols)
            sequences.append((symbols, frequencies[word]))
        vocab = set(single) | {UNK}
        merges = []
        limit = float("inf") if self.variant == "merges" else self.vocab_size
        while len(vocab) < limit:
            pairs = _pair_counts(sequences)
            if not pairs:
                break
            if criterion == "count":
                best = min(pairs, key=lambda pair: (-pairs[pair], pair))
            else:
                symbol_counts = _symbol_counts(sequences)
                best = min(
                    pairs,
                    key=lambda pair: (
                        -pairs[pair]
                        / (symbol_counts[pair[0]] * symbol_counts[pair[1]]),
                        pair,
                    ),
                )
            if self.variant == "merges" and pairs[best] < 2:
                break
            merged = best[0] + best[1]
            sequences = [
                (_merge(symbols, best), frequency)
                for symbols, frequency in sequences
            ]
            merges.append((best[0], best[1], merged))
            vocab.add(merged)
        self._store(vocab, merges)
```

The `min` with a negated count is a max with a deterministic tie-break: among
equal counts, the smallest pair tuple wins. The `merges` variant uses an
infinite limit and stops when the best count drops below two, which is why it
produces a smaller vocabulary than the fixed-target BPE run.

Recomputing `_pair_counts` from scratch after every merge is the simple
implementation. A production trainer maintains incremental counts and a heap;
the arithmetic is the same, but the complexity drops from quadratic to
near-linear.

### Unigram seeding and pruning

`_fit_unigram` seeds all substrings, protects the single symbols, and deletes
the least valuable token until the target is reached:

```python
    def _fit_unigram(self, text: str) -> None:
        """Seed substrings, prune by likelihood loss, keep single symbols."""
        frequencies = {}
        for word in text.split():
            frequencies[word] = frequencies.get(word, 0) + 1
        sequences = []
        single = set()
        counts = {}
        for word in sorted(frequencies):
            symbols = list(word) + [END]
            single.update(symbols)
            sequences.append((symbols, frequencies[word]))
            for i in range(len(symbols)):
                for j in range(i + 1, min(len(symbols), i + self.max_piece) + 1):
                    token = "".join(symbols[i:j])
                    counts[token] = counts.get(token, 0) + frequencies[word]
        protected = single | {UNK}
        self.unk_log_prob_ = float(np.log(1e-9))
        while len(counts) >= self.vocab_size:
            log_probs = _log_probs(counts)
            base, _ = self._corpus_score(sequences, log_probs)
            best_token = None
            best_loss = np.inf
            for token in sorted(counts):
                if token in protected:
                    continue
                trial = {k: v for k, v in counts.items() if k != token}
                score, _ = self._corpus_score(sequences, _log_probs(trial))
                loss = base - score
                if loss < best_loss - 1e-12:
                    best_loss = loss
                    best_token = token
            if best_token is None:
                break
            del counts[best_token]
        self.log_probabilities_ = _log_probs(counts)
        self._store(set(counts) | {UNK}, [])
```

The loop condition is `>=`, not `>`, because the `<unk>` token is added after
pruning. Fifteen real tokens plus `<unk>` gives the requested sixteen.

`_log_probs(trial)` renormalises over the smaller support. That makes the loss
comparison slightly optimistic for deletions of high-probability tokens; a
full unigram trainer recomputes expected counts with EM instead. The greedy
deletion order is still the standard pruning idea.

The `1e-9` unknown probability is a floor for characters outside the training
corpus. It is small enough to be negligible in a segmentation score and large
enough to avoid a logarithm of zero when an unseen character is encoded.

### Viterbi segmentation

`_best_segmentation` is equation (9). It fills a table of best scores and a
back-pointer for each prefix:

```python
def _best_segmentation(symbols, log_probs: dict, max_piece: int,
                       unk_log_prob: float):
    """Viterbi segmentation of a symbol sequence under a unigram model."""
    n = len(symbols)
    best = np.full(n + 1, -np.inf)
    back = [None] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if not np.isfinite(best[i]):
            continue
        matched = False
        for j in range(i + 1, min(n, i + max_piece) + 1):
            token = "".join(symbols[i:j])
            if token in log_probs:
                matched = True
                score = best[i] + log_probs[token]
                if score > best[j]:
                    best[j] = score
                    back[j] = (i, token)
        if not matched:
            score = best[i] + unk_log_prob
            if score > best[i + 1]:
                best[i + 1] = score
                back[i + 1] = (i, UNK)
    tokens = []
    position = n
    while position > 0:
        start, token = back[position]
        tokens.append(token)
        position = start
    return float(best[n]), tokens[::-1]
```

The unknown fallback is only taken when no vocabulary token starts at the
current position. A known character is never replaced by `<unk>` even if the
unknown token happens to have a higher probability, because the vocabulary
contains every single character and the fallback exists for out-of-corpus
text.

### SentencePiece and byte-level loops

Both variants use the same merge arithmetic on a different symbol stream:

```python
    def _fit_sentencepiece(self, text: str) -> None:
        """BPE over characters with spaces folded into the `▁` symbol."""
        symbols = list(text.replace(" ", SPACE))
        vocab = set(symbols) | {UNK}
        sequences = [(symbols, 1)]
        merges = []
        while len(vocab) < self.vocab_size:
            pairs = _pair_counts(sequences)
            if not pairs:
                break
            best = min(pairs, key=lambda pair: (-pairs[pair], pair))
            if pairs[best] < 2:
                break
            merged = best[0] + best[1]
            sequences = [(_merge(symbols, best), frequency)
                         for symbols, frequency in sequences]
            merges.append((best[0], best[1], merged))
            vocab.add(merged)
        self._store(vocab, merges)

    def _fit_byte_level(self, text: str) -> None:
        """BPE over all 256 byte values; there is no unknown token."""
        data = text.encode("utf-8")
        symbols = [bytes([value]).decode("latin-1") for value in data]
        vocab = {bytes([value]).decode("latin-1") for value in range(256)}
        sequences = [(symbols, 1)]
        merges = []
        while len(vocab) < self.vocab_size:
            pairs = _pair_counts(sequences)
            if not pairs:
                break
            best = min(pairs, key=lambda pair: (-pairs[pair], pair))
            if pairs[best] < 2:
                break
            merged = best[0] + best[1]
            sequences = [(_merge(symbols, best), frequency)
                         for symbols, frequency in sequences]
            merges.append((best[0], best[1], merged))
            vocab.add(merged)
        self._store(vocab, merges)
```

The byte-level variant uses Latin-1 as a lossless one-character-per-byte
representation. Decoding converts the joined string back to bytes and then to
UTF-8, so the intermediate symbols are an implementation detail. The vocabulary
starts at 256 entries and grows with merges; the demo reaches 261.

Both loops stop early when the best pair count falls below two, so the reported
vocabulary can be smaller than `vocab_size`. That is a feature, not a failure:
merging a pair that occurs once adds a token that will never be selected again.

### Encoding

BPE encoding replays the merge table; WordPiece encoding takes the longest
match at each position:

```python
    def _encode_word(self, word: str) -> list:
        symbols = list(word) + [END]
        for left, right, _ in self.merges_:
            symbols = _merge(symbols, (left, right))
        return [self.token_to_id_.get(symbol, self.unk_id_)
                for symbol in symbols]

    def _encode_wordpiece(self, word: str) -> list:
        symbols = list(word) + [END]
        ids = []
        i = 0
        while i < len(symbols):
            match = None
            for j in range(len(symbols), i, -1):
                token = "".join(symbols[i:j])
                if token in self.token_to_id_:
                    match = (j, self.token_to_id_[token])
                    break
            if match is None:
                ids.append(self.unk_id_)
                i += 1
            else:
                i, token_id = match
                ids.append(token_id)
        return ids
```

The BPE loop is \(O(M L)\) per word because every merge scans the whole word.
The WordPiece loop is \(O(L^2)\) in the worst case because it tries every
remaining length at every position; with a maximum piece length it becomes
\(O(L P)\). Both are fine for a demo and both are replaced by trie- or
rank-based encoders in production.

The end marker is part of the symbol list in both cases, so a token such as
`lower</w>` can match as a unit. Decoding replaces the marker with a space,
which is why the word-level round trip is exact for single-spaced text.

### Decoding

`decode` validates ids, joins the token strings, and applies the variant's
inverse transform:

```python
    def decode(self, ids) -> str:
        """Reconstruct text from token ids."""
        if self.vocabulary_ is None:
            raise ValueError("call fit before decode")
        if not isinstance(ids, (list, tuple)):
            raise ValueError("ids must be a list of integers")
        tokens = []
        for token_id in ids:
            if not isinstance(token_id, (int, np.integer)) or isinstance(
                    token_id, bool):
                raise ValueError("ids must be integers")
            if token_id < 0 or token_id >= self.vocab_size_:
                raise ValueError(f"token id must lie in [0, {self.vocab_size_})")
            tokens.append(self.vocabulary_[token_id])
        joined = "".join(tokens)
        if self.variant == "byte_level":
            try:
                return joined.encode("latin-1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError) as error:
                raise ValueError("ids do not form valid UTF-8") from error
        if self.variant == "sentencepiece":
            return joined.replace(SPACE, " ")
        return joined.replace(END, " ").rstrip(" ")
```

Rejecting `bool` matters because `True` is an integer in Python. The range
check catches an id from a different tokenizer, which would otherwise silently
return the wrong token or raise an `IndexError` from deep inside the list. The
byte-level decode catches invalid UTF-8 and turns it into a `ValueError`, so a
caller cannot accidentally propagate a partial string.

### What the demo checks

The BPE block pins the first merge and the vocabulary target. It then round
trips the corpus:

```text
== BPE merges ==
  first merge w+e -> we
  10 merges; vocab 20
```

The WordPiece block shows that a different criterion produces a different
first merge. On this corpus, `s+t` wins because both symbols are rare:

```text
== WordPiece likelihood ==
  first merge s+t -> st
```

The unigram block prints the chosen segmentation and both scores. The gap
between the learned segmentation and the character baseline is the evidence
that pruning kept useful pieces:

```text
== unigram Viterbi ==
  segmentation low est</w>
  viterbi -5.8655 vs characters -17.6875
```

The SentencePiece block checks the exact round trip of a string with a double
space, which a word-level tokenizer would collapse:

```text
== SentencePiece spaces ==
  18 tokens; double space preserved
```

The byte-level block encodes text that was not in the training corpus and still
produces no unknown ids:

```text
== byte-level fallback ==
  vocab 261; 16 ids; no unknown
```

The `merges` block stops on its own and verifies that no adjacent pair remains
repeated in the final segmentation:

```text
== merge-until-idempotent ==
  9 merges; vocab 19
```

The determinism block refits and compares both the vocabulary and the merge
order:

```text
== determinism ==
  refit reproduces vocabulary and merge order
```

The refusals cover an unknown variant, bad vocabulary sizes, a byte-level
vocabulary below 256, a bad `max_piece`, blank text, non-string text,
inspection before `fit`, a non-string encode input, a string passed to
`decode`, non-integer ids, boolean ids, and out-of-range ids:

```text
== refusals ==
  18 of 18 malformed calls refused
```

and the script ends with `bpe demo passed`.

## Complexity

Let \(T\) be the number of symbols in the training corpus, \(M\) the number of
merges, \(V\) the final vocabulary size, \(L\) the length of a word in symbols,
and \(P\) the maximum piece length.

| Variant | Training | Encoding a word | Memory |
|:--|:--|:--|:--|
| `bpe` | \(O(MT)\) | \(O(ML)\) | \(O(V + T)\) |
| `wordpiece` | \(O(M(T+V))\) | \(O(L^2)\) | \(O(V + T)\) |
| `unigram` | \(O(V^2 T P)\) | \(O(LP)\) | \(O(V + T)\) |
| `sentencepiece` | \(O(MT)\) | \(O(ML)\) | \(O(V + T)\) |
| `byte_level` | \(O(MT)\) | \(O(ML)\) | \(O(V + T)\) |
| `merges` | \(O(MT)\) | \(O(ML)\) | \(O(V + T)\) |

The BPE loops rescan the corpus after every merge, which is the \(O(MT)\) term.
WordPiece adds the symbol counts, hence the extra \(V\). Unigram's seed is
linear in the corpus times \(P\), but pruning is expensive: each deletion tries
every candidate and runs Viterbi over the corpus, giving the quadratic-in-\(V\)
term. The demo is small enough that this is invisible; a production unigram
trainer uses suffix arrays, expected counts and a much cheaper pruning step.

Encoding cost is listed per word. BPE replays every merge, so it is \(O(ML)\).
WordPiece's greedy longest match scans every remaining length at each position,
so it is \(O(L^2)\); a bounded piece length would make it \(O(LP)\). Unigram's
Viterbi is \(O(LP)\). A byte-level model has larger \(L\) for the same
text because each non-ASCII character is several bytes, but its merges reduce
the output sequence.

Memory is dominated by the vocabulary and the tokenised corpus. The
implementation stores the corpus as Python lists of symbols, which is much
larger than a packed integer array. That is acceptable for the demo and wrong
for a corpus of billions of tokens; the atom is about the algorithms, not the
storage format.

The `merges` variant has no fixed \(V\), but its loop still stops after at most
\(T\) merges because every merge reduces the symbol count by at least one.
In practice it stops much earlier, when no pair repeats.

## Failure modes

**A vocabulary that is too small leaves characters or `<unk>`.** If
`vocab_size` is close to the number of distinct characters, the model cannot
learn multi-character pieces and behaves like a character model. If an unseen
character appears at inference, the word-level variants emit `<unk>` and
decoding loses it. The diagnostic is the fraction of `<unk>` ids on a held-out
corpus; if it is non-zero, the vocabulary is too small or the training corpus
is not representative. Byte-level models trade this failure for longer
sequences.

**BPE merges across word boundaries only when asked.** The word-level variants
append `</w>`, so `low` and `lower` are separate words and cannot share a token
that crosses the boundary. SentencePiece deliberately removes that barrier and
learns tokens such as `▁lowe`; byte-level BPE also sees the space byte as an
ordinary symbol. Mixing conventions between training and inference changes the
tokenisation silently, so the tokenizer object must be the one that was fitted.

**Greedy merging is order-dependent and local.** BPE does not optimize a global
objective; it takes the best pair at each step. A merge that looks good early
can block a better merge later, and two corpora that differ slightly can
produce very different vocabularies. The diagnostic is to compare two runs with
different vocabulary sizes on the same downstream task; if the ranking flips,
the tokenizer is part of the variance.

**WordPiece's ratio favours rare pairs.** The denominator \(c(a)c(b)\) can make
a pair of rare symbols look important even when it occurs only twice. On a
small corpus this produces unstable merges: a pair that co-occurs once can win
and create a token that is never selected again. The diagnostic is the
distribution of merge counts; if many merges have count one or two, the corpus
is too small for the vocabulary target.

**Unigram pruning is not EM.** This implementation keeps fixed substring
counts and renormalises after each deletion. A full unigram trainer recomputes
expected token counts under the current segmentation, which changes which
tokens look valuable. The simplified version is still a valid tokenizer, but
its vocabulary is less smooth and its likelihood is not the same as a trained
SentencePiece unigram model.

**SentencePiece normalisation is a choice.** Replacing spaces with `▁` and
nothing else preserves the input exactly, including double spaces. Production
SentencePiece also applies Unicode normalisation and whitespace collapsing by
default. Those steps change the text before tokenisation, so a round trip is
only guaranteed for the normalised form. If exact reconstruction matters,
record the normalisation pipeline alongside the model.

**Byte-level models pay in sequence length.** A byte-level vocabulary has no
unknowns, but a three-byte character becomes three initial symbols. For
Chinese, Japanese or emoji-heavy text, the sequence can be several times longer
than a character-level tokenizer's. The diagnostic is tokens per character by
script; if one script dominates the context window, a script-aware vocabulary
or a larger merge budget is the fix.

**Token ids are not portable.** A tokenizer's ids depend on its vocabulary
order. Loading a checkpoint with a different tokenizer, or reordering the
vocabulary, produces fluent-looking but wrong text. The diagnostic is to
compare the tokenizer's hash or vocabulary file with the one used at training
time. This is a deployment failure, not a modelling one.

**Decoding is lossy for word-level variants.** Joining tokens and replacing
`</w>` with a single space collapses multiple spaces, tabs and newlines. If the
downstream task needs the original whitespace, use SentencePiece or byte-level
BPE, or store the whitespace separately. The demo tests the double-space case
only for SentencePiece, because that is the variant that promises it.

**A tokenizer can hide Unicode problems.** Two visually identical strings can
have different code points: `é` as one precomposed character or as `e` plus a
combining accent. A character-level vocabulary treats them as different
symbols; a byte-level vocabulary treats them as different byte sequences;
normalisation makes them equal. The diagnostic is to normalise before
comparing, and to test the tokenizer on the actual scripts of the deployment.

**Compression is not quality.** A tokenizer that maps every training sentence
to one token has perfect compression and no generalisation. Tokens per word is
a cost metric, not an accuracy metric. The diagnostic is the downstream task
and the fraction of rare tokens; a vocabulary that is too aggressive produces
many singleton tokens and a model that cannot share statistical strength.

## Applications

**Large language models.** GPT-2 and its successors use byte-level BPE; BERT
uses WordPiece; T5 and many multilingual models use SentencePiece; ALBERT uses a
unigram tokenizer. The choice affects context length, multilingual balance and
the handling of code and numbers, which is why tokenizer changes are treated as
model changes rather than preprocessing details.

**Machine translation.** The BPE paper introduced subword units to handle rare
words and morphologically rich languages in neural translation. A shared
subword vocabulary lets the encoder and decoder represent a word that never
appeared in the training set as a sequence of known pieces.

**Multilingual models.** A byte-level or SentencePiece vocabulary can cover
many scripts without an unknown token. The trade-off is allocation: a
vocabulary budget spent on Latin pieces is not available for Devanagari or
Arabic. Tokenizer audits therefore report tokens per character by language, not
just the global average.

**Code and mathematics.** Code has identifiers, punctuation and indentation
that behave nothing like natural-language words. BPE trained on code learns
pieces such as `def`, `self.` and `);`, and byte-level models handle arbitrary
Unicode identifiers. The failure mode is a vocabulary that spends too many
tokens on whitespace or on a single popular library name.

**Domain adaptation.** A tokenizer trained on Wikipedia is a poor fit for
genomics, legal contracts or log files. Training a domain tokenizer on a sample
of the target corpus reduces sequence length and rare-token rate, but it
invalidates the pretrained embedding table unless the model is retrained or the
vocabularies are aligned.

**Compression and storage.** A subword vocabulary is a dictionary compressor:
frequent strings become short ids, and the merge table is the codebook. The
same idea appears in byte-pair encoders for general-purpose compression, where
the goal is bits per byte rather than tokens per word.

**Interpretability and auditing.** Token boundaries reveal what the model can
see. A prompt injection that splits a banned phrase across tokens may bypass a
filter; a number split into pieces may be harder to compare. Tokenizer audits
are part of red-teaming, and the merge table is the artefact to inspect.

**Where it is a trap.** A tokenizer is not a linguistic analyser: it knows
nothing about morphology, syntax or meaning. It can merge a prefix into a
token that crosses a morpheme boundary, split a named entity into meaningless
pieces, or allocate most of its budget to English. Treat it as a compression
scheme with a fixed codebook, and evaluate it on the languages and domains that
matter.

## References

1. Gage, P. *A New Algorithm for Data Compression.* The C Users Journal,
   12(2):23–38, 1994. The original byte-pair encoding algorithm.
2. Sennrich, R., Haddow, B., and Birch, A. *Neural Machine Translation of Rare
   Words with Subword Units.* ACL, 2016. BPE for open-vocabulary translation.
3. Schuster, M. and Nakajima, K. *Japanese and Korean Voice Search.* ICASSP,
   2012. The WordPiece algorithm and its likelihood-ratio merge score.
4. Kudo, T. *Subword Regularization: Improving Neural Network Translation
   Models with Multiple Subword Candidates.* ACL, 2018. Unigram language
   modelling and subword regularisation.
5. Kudo, T. and Richardson, J. *SentencePiece: A Simple and Language Independent
   Subword Tokenizer and Detokenizer for Neural Text Processing.* EMNLP
   Demo, 2018. Whitespace as a meta symbol and the end-to-end tokenizer.
6. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I.
   *Language Models are Unsupervised Multitask Learners.* OpenAI technical
   report, 2019. Byte-level BPE for GPT-2.
7. Bostrom, K. and Durrett, G. *Byte Pair Encoding is Suboptimal for Language
   Model Pretraining.* EMNLP, 2020. The case for character-level and unigram
   alternatives.
8. Provilkov, I., Emelianenko, D., and Voita, E. *BPE-Dropout: Simple and
   Effective Subword Regularization.* ACL, 2020. Stochastic merges at training
   time.
9. Rust, P., Pfeiffer, J., Vulić, I., Ruder, S., and Gurevych, I. *How Good is
   Your Tokenizer? On the Monolingual Performance of Multilingual Language
   Models.* ACL, 2021. Tokenizer quality across languages.
