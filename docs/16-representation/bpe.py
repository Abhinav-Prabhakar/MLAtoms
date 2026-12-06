"""bpe — learn a vocabulary of frequent pieces.

Chapter:   16-representation
Companion: bpe.md
Tier 1 · 6 variants: bpe, wordpiece, unigram, sentencepiece, byte_level,
merges
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("bpe", "wordpiece", "unigram", "sentencepiece", "byte_level",
            "merges")

UNK = "<unk>"
END = "</w>"
SPACE = "▁"


def _check_text(text: str, *, require_word: bool = False) -> str:
    """Validate raw text for fitting or encoding."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if require_word and not text.split():
        raise ValueError("text must contain at least one token")
    return text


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


def _log_probs(counts: dict) -> dict:
    """Turn token counts into log probabilities."""
    total = float(sum(counts.values()))
    return {token: float(np.log(count / total)) for token, count in counts.items()}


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


class Tokenizer:
    """Learn a subword vocabulary and segment text with it.

    `fit` takes raw text. The word-level variants split on whitespace and
    mark each word end with `</w>`; `sentencepiece` uses `▁` for spaces;
    `byte_level` works on UTF-8 bytes. `encode` returns token ids,
    `decode` reconstructs text, and `tokenize` returns the pieces.

    - `bpe`: merge the most frequent adjacent pair until `vocab_size`.
    - `wordpiece`: merge the pair with the largest count divided by the
      product of its symbol counts, then encode by longest match.
    - `unigram`: seed every substring up to `max_piece`, prune the
      vocabulary by likelihood loss, and encode with Viterbi.
    - `sentencepiece`: BPE over text where spaces become `▁`.
    - `byte_level`: BPE over the 256 byte values, so nothing is unknown.
    - `merges`: BPE that stops when no pair repeats, exposing the merge
      table rather than filling a fixed vocabulary.

    Training is deterministic: words are sorted, ties are broken by the
    lexicographically smallest pair, and no random numbers are used.
    """

    def __init__(self, *, variant: str = "bpe", vocab_size: int = 48,
                 max_piece: int = 6) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(vocab_size, (int, np.integer)) or isinstance(
                vocab_size, bool):
            raise ValueError("vocab_size must be an integer")
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if variant == "byte_level" and vocab_size < 256:
            raise ValueError("byte_level needs vocab_size >= 256")
        if not isinstance(max_piece, (int, np.integer)) or isinstance(
                max_piece, bool):
            raise ValueError("max_piece must be an integer >= 1")
        if max_piece < 1:
            raise ValueError("max_piece must be an integer >= 1")

        self.variant = variant
        self.vocab_size = int(vocab_size)
        self.max_piece = int(max_piece)

        self.vocabulary_ = None
        self.token_to_id_ = None
        self.vocab_size_ = None
        self.unk_id_ = None
        self.merges_ = None
        self.log_probabilities_ = None
        self.unk_log_prob_ = None

    # -- fitting ------------------------------------------------------------ #
    def _store(self, vocab, merges) -> None:
        """Install a vocabulary and merge table in a deterministic order."""
        special = [] if self.variant == "byte_level" else [UNK]
        self.merges_ = merges
        self.vocabulary_ = special + sorted(vocab - set(special))
        self.token_to_id_ = {
            token: i for i, token in enumerate(self.vocabulary_)}
        self.vocab_size_ = len(self.vocabulary_)
        self.unk_id_ = self.token_to_id_.get(UNK)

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

    def _corpus_score(self, sequences, log_probs):
        """Total unigram log likelihood and token counts of a corpus."""
        total = 0.0
        tokens = []
        for symbols, frequency in sequences:
            score, pieces = _best_segmentation(
                symbols, log_probs, self.max_piece, self.unk_log_prob_)
            total += frequency * score
            tokens.extend(pieces * frequency)
        return total, tokens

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

    def fit(self, text: str) -> Tokenizer:
        """Learn the vocabulary from raw text."""
        text = _check_text(text, require_word=True)
        self.merges_ = []
        self.log_probabilities_ = None
        self.unk_log_prob_ = None
        if self.variant in ("bpe", "merges"):
            self._fit_merges(text, "count")
        elif self.variant == "wordpiece":
            self._fit_merges(text, "likelihood")
        elif self.variant == "unigram":
            self._fit_unigram(text)
        elif self.variant == "sentencepiece":
            self._fit_sentencepiece(text)
        else:
            self._fit_byte_level(text)
        return self

    # -- encoding ----------------------------------------------------------- #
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

    def _encode_unigram(self, word: str) -> list:
        symbols = list(word) + [END]
        _, tokens = _best_segmentation(
            symbols, self.log_probabilities_, self.max_piece,
            self.unk_log_prob_)
        return [self.token_to_id_.get(token, self.unk_id_) for token in tokens]

    def encode(self, text: str) -> list:
        """Token ids for `text`; unknown characters map to `<unk>`."""
        if self.vocabulary_ is None:
            raise ValueError("call fit before encode")
        text = _check_text(text)
        if self.variant == "byte_level":
            symbols = [bytes([value]).decode("latin-1")
                       for value in text.encode("utf-8")]
            for left, right, _ in self.merges_:
                symbols = _merge(symbols, (left, right))
            return [self.token_to_id_[symbol] for symbol in symbols]
        if self.variant == "sentencepiece":
            symbols = list(text.replace(" ", SPACE))
            for left, right, _ in self.merges_:
                symbols = _merge(symbols, (left, right))
            return [self.token_to_id_.get(symbol, self.unk_id_)
                    for symbol in symbols]
        ids = []
        for word in text.split():
            if self.variant == "wordpiece":
                ids.extend(self._encode_wordpiece(word))
            elif self.variant == "unigram":
                ids.extend(self._encode_unigram(word))
            else:
                ids.extend(self._encode_word(word))
        return ids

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

    def tokenize(self, text: str) -> list:
        """Token strings for `text`."""
        if self.vocabulary_ is None:
            raise ValueError("call fit before tokenize")
        return [self.vocabulary_[token_id] for token_id in self.encode(text)]


def demo() -> None:
    corpus = "low lower lowest new newer newest"

    print("== BPE merges ==")
    bpe = Tokenizer(variant="bpe", vocab_size=20).fit(corpus)
    print(f"  first merge {bpe.merges_[0][0]}+{bpe.merges_[0][1]}"
          f" -> {bpe.merges_[0][2]}")
    print(f"  {len(bpe.merges_)} merges; vocab {bpe.vocab_size_}")
    assert bpe.merges_[0] == ("w", "e", "we")
    assert bpe.vocab_size_ == 20
    assert bpe.decode(bpe.encode(corpus)) == corpus

    print("\n== WordPiece likelihood ==")
    wordpiece = Tokenizer(variant="wordpiece", vocab_size=20).fit(corpus)
    print(f"  first merge {wordpiece.merges_[0][0]}+"
          f"{wordpiece.merges_[0][1]} -> {wordpiece.merges_[0][2]}")
    assert wordpiece.merges_[0][:2] == ("s", "t")
    assert wordpiece.vocab_size_ == 20
    assert wordpiece.decode(wordpiece.encode(corpus)) == corpus
    pieces = wordpiece.tokenize("lowest")
    assert "".join(pieces) == "lowest" + END

    print("\n== unigram Viterbi ==")
    unigram = Tokenizer(variant="unigram", vocab_size=16,
                        max_piece=4).fit(corpus)
    pieces = unigram.tokenize("lowest")
    score = sum(unigram.log_probabilities_[piece] for piece in pieces)
    chars = list("lowest") + [END]
    char_score = sum(unigram.log_probabilities_[symbol] for symbol in chars)
    print(f"  segmentation {' '.join(pieces)}")
    print(f"  viterbi {score:.4f} vs characters {char_score:.4f}")
    assert score >= char_score - 1e-12
    assert unigram.vocab_size_ == 16
    assert abs(sum(np.exp(value) for value in
                   unigram.log_probabilities_.values()) - 1.0) < 1e-12
    assert unigram.decode(unigram.encode(corpus)) == corpus

    print("\n== SentencePiece spaces ==")
    sentencepiece = Tokenizer(variant="sentencepiece",
                              vocab_size=24).fit(corpus)
    text = "low  lower"
    rebuilt = sentencepiece.decode(sentencepiece.encode(text))
    print(f"  {sentencepiece.vocab_size_} tokens; double space preserved")
    assert rebuilt == text
    assert SPACE in "".join(sentencepiece.tokenize(text))
    assert sentencepiece.decode(sentencepiece.encode(corpus)) == corpus

    print("\n== byte-level fallback ==")
    byte_level = Tokenizer(variant="byte_level",
                           vocab_size=264).fit("banana banana café ☕")
    text = "naïve café ☕"
    rebuilt = byte_level.decode(byte_level.encode(text))
    ids = byte_level.encode(text)
    print(f"  vocab {byte_level.vocab_size_}; {len(ids)} ids; no unknown")
    assert rebuilt == text
    assert byte_level.vocab_size_ <= 264
    assert all(token_id != byte_level.unk_id_ for token_id in ids)
    assert byte_level.decode(byte_level.encode("café ☕")) == "café ☕"

    print("\n== merge-until-idempotent ==")
    merges = Tokenizer(variant="merges", vocab_size=1000).fit(corpus)
    print(f"  {len(merges.merges_)} merges; vocab {merges.vocab_size_}")
    assert merges.vocab_size_ < 1000
    assert merges.decode(merges.encode(corpus)) == corpus
    final = [merges.tokenize(word) for word in corpus.split()]
    pairs = []
    for pieces in final:
        pairs.extend(zip(pieces, pieces[1:], strict=False))
    assert len(pairs) == len(set(pairs))

    print("\n== determinism ==")
    again = Tokenizer(variant="bpe", vocab_size=20).fit(corpus)
    assert again.vocabulary_ == bpe.vocabulary_
    assert again.merges_ == bpe.merges_
    print("  refit reproduces vocabulary and merge order")

    print("\n== refusals ==")
    bad = [
        lambda: Tokenizer(variant="nope"),
        lambda: Tokenizer(vocab_size=1),
        lambda: Tokenizer(vocab_size=1.5),
        lambda: Tokenizer(vocab_size=True),
        lambda: Tokenizer(variant="byte_level", vocab_size=255),
        lambda: Tokenizer(max_piece=0),
        lambda: Tokenizer(max_piece=2.5),
        lambda: Tokenizer().fit("   "),
        lambda: Tokenizer().fit(["low"]),
        lambda: Tokenizer().encode("low"),
        lambda: Tokenizer().decode([0]),
        lambda: Tokenizer().tokenize("low"),
        lambda: Tokenizer().fit("low").encode(7),
        lambda: Tokenizer().fit("low").decode("low"),
        lambda: Tokenizer().fit("low").decode([1.5]),
        lambda: Tokenizer().fit("low").decode([True]),
        lambda: Tokenizer().fit("low").decode([999]),
        lambda: Tokenizer().fit("low").decode([-1]),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\nbpe demo passed")


if __name__ == "__main__":
    demo()
