"""Masked modelling — BERT MLM, RoBERTa, ELECTRA, MAE and denoising AEs.

Chapter:   16-representation
Companion: masked_modeling.md
Tier 2 · 5 variants: bert_mlm, roberta, electra, mae, denoising_ae
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("bert_mlm", "roberta", "electra", "mae", "denoising_ae")


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a one-dimensional array."""
    shifted = logits - logits.max()
    exponent = np.exp(shifted)
    return exponent / exponent.sum()


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Logistic function written through tanh to avoid overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * logits))


def _check_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def _check_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _sequence_corpus(count: int = 32, length: int = 16, vocab: int = 16,
                     seed: int = 7) -> list[list[int]]:
    """Cyclic shifts of the alphabet, so every token is fixed by its context.

    A sequence is a shift and a direction: token i is ``shift + direction*i``
    modulo the vocabulary size. Two neighbours therefore determine the token
    between them, which makes the masked prediction task learnable from a
    handful of examples.
    """
    rng = np.random.default_rng(seed)
    sequences = []
    for _ in range(count):
        shift = int(rng.integers(vocab))
        direction = 1 if rng.random() < 0.5 else -1
        sequences.append([(shift + direction * i) % vocab for i in range(length)])
    return sequences


def _context_indices(length: int, window: int) -> list[list[int]]:
    """Neighbour indices for every position, excluding the position itself."""
    return [
        [j for j in range(max(0, i - window), min(length, i + window + 1))
         if j != i]
        for i in range(length)
    ]


def _corrupt(sequence, positions, mask_id: int, vocab: int, rng):
    """Apply the BERT 80/10/10 corruption at ``positions``.

    Returns the corrupted copy and one label per position: ``"mask"``,
    ``"random"`` or ``"keep"``. The 80/10/10 split is what stops the model
    from learning that the mask token is the only thing worth predicting.
    """
    corrupted = np.array(sequence, dtype=np.int64)
    kinds = []
    for position in positions:
        draw = rng.random()
        if draw < 0.8:
            corrupted[position] = mask_id
            kinds.append("mask")
        elif draw < 0.9:
            replacement = int(rng.integers(vocab - 1))
            if replacement >= sequence[position]:
                replacement += 1
            corrupted[position] = replacement
            kinds.append("random")
        else:
            kinds.append("keep")
    return corrupted, kinds


def _masked_grads(encoder, sequence, positions, corrupted, W2, b2):
    """Masked cross-entropy and gradients for the encoder and its softmax head.

    This is the one objective shared by the MLM and the ELECTRA generator; the
    only difference between them is width and how long they are trained.
    """
    c, hidden = encoder.encode(corrupted)
    logits = hidden[positions] @ W2 + b2
    target = np.array([sequence[p] for p in positions])
    probabilities = np.stack([_softmax(row) for row in logits])
    picked = probabilities[np.arange(len(positions)), target]
    loss = float(-np.mean(np.log(picked + 1e-12)))

    dlogits = probabilities.copy()
    dlogits[np.arange(len(positions)), target] -= 1.0
    dlogits /= len(positions)
    dc = np.zeros_like(c)
    dc[positions] = dlogits @ W2.T
    grads = encoder.backward(dc, corrupted, c, hidden)
    grads["W2"] = hidden[positions].T @ dlogits
    grads["b2"] = dlogits.sum(axis=0)
    return loss, grads


class _ContextEncoder:
    """A windowed bag-of-context encoder shared by the language models.

    For position i the context vector is the token embedding at i, the mean
    embedding of the tokens within ``window`` steps, and a position embedding,
    mixed by a tanh layer. This stands in for a Transformer: the masking
    objective, not attention, is the subject of this atom.
    """

    def __init__(self, vocab: int, length: int, dim: int, window: int, rng):
        self.vocab = vocab
        self.length = length
        self.window = window
        self.context = _context_indices(length, window)
        self.E = rng.normal(0.0, 0.1, (vocab + 1, dim))
        self.P = rng.normal(0.0, 0.1, (length, dim))
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(dim), (dim, dim))
        self.b1 = np.zeros(dim)

    def encode(self, tokens: np.ndarray):
        """Return the context vectors ``c`` and hidden states ``H``.

        ``tokens`` has shape ``(length,)`` and may contain the mask id.
        """
        c = np.empty((self.length, self.E.shape[1]))
        for i, neighbours in enumerate(self.context):
            c[i] = self.E[tokens[i]]
            if neighbours:
                c[i] += self.E[tokens[neighbours]].mean(axis=0)
            c[i] += self.P[i]
        hidden = np.tanh(c @ self.W1 + self.b1)
        return c, hidden

    def backward(self, dc: np.ndarray, tokens: np.ndarray, c: np.ndarray,
                 hidden: np.ndarray) -> dict[str, np.ndarray]:
        """Backpropagate ``dc`` through the encoder; return parameter grads."""
        dpre = dc * (1.0 - hidden * hidden)
        dW1 = c.T @ dpre
        db1 = dpre.sum(axis=0)
        dc_in = dpre @ self.W1.T
        dE = np.zeros_like(self.E)
        dP = np.zeros_like(self.P)
        for i, neighbours in enumerate(self.context):
            dP[i] += dc_in[i]
            dE[tokens[i]] += dc_in[i]
            if neighbours:
                share = dc_in[i] / len(neighbours)
                for j in neighbours:
                    dE[tokens[j]] += share
        return {"E": dE, "P": dP, "W1": dW1, "b1": db1}

    def apply(self, grads: dict[str, np.ndarray], learning_rate: float) -> None:
        for name, grad in grads.items():
            setattr(self, name, getattr(self, name) - learning_rate * grad)


class MaskedLanguageModel(_ContextEncoder):
    """BERT-style masked language modelling with static or dynamic masks.

    ``variant="bert_mlm"`` fixes the mask positions once per sequence, exactly
    as BERT's original preprocessing does. ``variant="roberta"`` resamples both
    the positions and the 80/10/10 choices every epoch.

    Sequences are lists of ``length`` integer ids in ``[0, vocab)``. The mask
    id is ``vocab``; it is never a valid input token.
    """

    _variants = ("bert_mlm", "roberta")

    def __init__(self, *, variant: str = "bert_mlm", vocab: int = 16,
                 length: int = 16, dim: int = 16, window: int = 2,
                 learning_rate: float = 0.1, mask_ratio: float = 0.15,
                 seed: int = 0):
        if variant not in self._variants:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.dynamic = variant == "roberta"
        vocab = _check_int(vocab, "vocab", 2)
        length = _check_int(length, "length", 3)
        dim = _check_int(dim, "dim", 1)
        window = _check_int(window, "window", 1)
        if window >= length:
            raise ValueError("window must be smaller than length")
        self.learning_rate = _check_float(learning_rate, "learning_rate")
        mask_ratio = _check_float(mask_ratio, "mask_ratio")
        if mask_ratio >= 1.0:
            raise ValueError("mask_ratio must be smaller than 1")
        seed = _check_int(seed, "seed", 0)

        self.mask_id = vocab
        self.k = max(1, int(round(mask_ratio * length)))
        if self.k >= length:
            raise ValueError("mask_ratio leaves no visible tokens")

        rng = np.random.default_rng(seed)
        super().__init__(vocab, length, dim, window, rng)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(dim), (dim, vocab))
        self.b2 = np.zeros(vocab)
        self.rng = rng
        self.loss_: list[float] = []
        self.static_view: list[tuple] = []
        self.updates_ = 0

    def _check_sequence(self, sequence) -> None:
        if not isinstance(sequence, (list, tuple)):
            raise ValueError("each sequence must be a list of token ids")
        if len(sequence) != self.length:
            raise ValueError(f"sequences must have length {self.length}")
        for token in sequence:
            if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
                raise ValueError("token ids must be integers")
            if not 0 <= token < self.vocab:
                raise ValueError(f"token ids must lie in [0, {self.vocab})")

    def _check_sequences(self, sequences) -> None:
        if not isinstance(sequences, (list, tuple)) or not sequences:
            raise ValueError("sequences must be a non-empty list")
        for sequence in sequences:
            self._check_sequence(sequence)

    def make_view(self, sequence, rng=None):
        """Return ``(positions, corrupted, kinds)`` for one sequence."""
        self._check_sequence(sequence)
        if rng is None:
            rng = self.rng
        positions = np.sort(rng.choice(self.length, size=self.k, replace=False))
        corrupted, kinds = _corrupt(sequence, positions, self.mask_id,
                                    self.vocab, rng)
        return positions, corrupted, kinds

    def gradients(self, sequence, positions, corrupted):
        """Return the masked cross-entropy and every parameter gradient."""
        return _masked_grads(self, sequence, positions, corrupted, self.W2,
                             self.b2)

    def step(self, sequence, positions, corrupted) -> float:
        loss, grads = self.gradients(sequence, positions, corrupted)
        self.apply(grads, self.learning_rate)
        self.updates_ += 1
        return loss

    def fit(self, sequences, epochs: int = 300):
        """Train on ``sequences`` for ``epochs`` passes."""
        self._check_sequences(sequences)
        epochs = _check_int(epochs, "epochs", 1)
        self.loss_ = []
        if self.dynamic:
            for _ in range(epochs):
                total = 0.0
                for sequence in sequences:
                    positions, corrupted, _ = self.make_view(sequence)
                    total += self.step(sequence, positions, corrupted)
                self.loss_.append(total / len(sequences))
        else:
            self.static_view = [self.make_view(sequence)
                                for sequence in sequences]
            for _ in range(epochs):
                total = 0.0
                for sequence, view in zip(sequences, self.static_view,
                                          strict=True):
                    positions, corrupted, _ = view
                    total += self.step(sequence, positions, corrupted)
                self.loss_.append(total / len(sequences))
        return self

    def accuracy(self, sequences, views) -> float:
        """Fraction of masked tokens recovered, given explicit views."""
        self._check_sequences(sequences)
        if len(sequences) != len(views):
            raise ValueError("sequences and views must have equal length")
        correct = 0
        total = 0
        for sequence, (positions, corrupted, _) in zip(sequences, views,
                                                       strict=True):
            _, hidden = self.encode(corrupted)
            logits = hidden[positions] @ self.W2 + self.b2
            predicted = np.argmax(logits, axis=1)
            target = np.array([sequence[p] for p in positions])
            correct += int(np.sum(predicted == target))
            total += len(positions)
        return correct / total


class _Generator(_ContextEncoder):
    """Small MLM used only to propose replacements for ELECTRA."""

    def __init__(self, vocab: int, length: int, dim: int, window: int,
                 learning_rate: float, mask_ratio: float, rng):
        super().__init__(vocab, length, dim, window, rng)
        self.learning_rate = learning_rate
        self.mask_id = vocab
        self.k = max(1, int(round(mask_ratio * length)))
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(dim), (dim, vocab))
        self.b2 = np.zeros(vocab)

    def distributions(self, sequence, positions, rng):
        """Corrupt the input and return the generator's distribution."""
        corrupted, _ = _corrupt(sequence, positions, self.mask_id,
                                self.vocab, rng)
        _, hidden = self.encode(corrupted)
        logits = hidden[positions] @ self.W2 + self.b2
        return corrupted, np.stack([_softmax(row) for row in logits])

    def step(self, sequence, positions, rng) -> float:
        corrupted, _ = _corrupt(sequence, positions, self.mask_id,
                                self.vocab, rng)
        loss, grads = _masked_grads(self, sequence, positions, corrupted,
                                    self.W2, self.b2)
        self.apply(grads, self.learning_rate)
        return loss


class _Discriminator(_ContextEncoder):
    """Per-token binary classifier: original (0) or replaced (1)."""

    def __init__(self, vocab: int, length: int, dim: int, window: int,
                 learning_rate: float, pos_weight: float, rng):
        super().__init__(vocab, length, dim, window, rng)
        self.learning_rate = learning_rate
        self.pos_weight = pos_weight
        self.w = rng.normal(0.0, 1.0 / np.sqrt(dim), dim)
        self.b = np.zeros(())

    def gradients(self, tokens: np.ndarray, labels: np.ndarray):
        c, hidden = self.encode(tokens)
        logits = hidden @ self.w + self.b
        probabilities = _sigmoid(logits)
        weights = 1.0 + (self.pos_weight - 1.0) * labels
        bce = -(labels * np.log(probabilities + 1e-12)
                + (1.0 - labels) * np.log(1.0 - probabilities + 1e-12))
        loss = float(np.sum(weights * bce) / weights.sum())

        dlogits = (probabilities - labels) * weights / weights.sum()
        dw = hidden.T @ dlogits
        db = dlogits.sum()
        dc = np.outer(dlogits, self.w)
        grads = self.backward(dc, tokens, c, hidden)
        grads["w"] = dw
        grads["b"] = np.array(db)
        return loss, grads

    def step(self, tokens: np.ndarray, labels: np.ndarray) -> float:
        loss, grads = self.gradients(tokens, labels)
        self.apply(grads, self.learning_rate)
        return loss


class Electra:
    """Replaced-token detection with a frozen MLM generator.

    The generator is trained for ``gen_epochs`` and then frozen. Keeping it
    deliberately weaker than the discriminator is the paper's design: a
    generator that is too good makes its samples indistinguishable from real
    tokens, and the discriminator has nothing left to learn.
    """

    def __init__(self, *, variant: str = "electra", vocab: int = 16,
                 length: int = 16, gen_dim: int = 8, disc_dim: int = 16,
                 window: int = 2, learning_rate: float = 0.1,
                 gen_epochs: int = 20, disc_epochs: int = 400,
                 mask_ratio: float = 0.15, pos_weight: float = 5.0,
                 seed: int = 0):
        if variant != "electra":
            raise ValueError(f"unknown variant {variant!r}")
        vocab = _check_int(vocab, "vocab", 2)
        length = _check_int(length, "length", 3)
        gen_dim = _check_int(gen_dim, "gen_dim", 1)
        disc_dim = _check_int(disc_dim, "disc_dim", 1)
        window = _check_int(window, "window", 1)
        if window >= length:
            raise ValueError("window must be smaller than length")
        learning_rate = _check_float(learning_rate, "learning_rate")
        gen_epochs = _check_int(gen_epochs, "gen_epochs", 1)
        disc_epochs = _check_int(disc_epochs, "disc_epochs", 1)
        mask_ratio = _check_float(mask_ratio, "mask_ratio")
        if mask_ratio >= 1.0:
            raise ValueError("mask_ratio must be smaller than 1")
        pos_weight = _check_float(pos_weight, "pos_weight")
        seed = _check_int(seed, "seed", 0)

        self.vocab = vocab
        self.length = length
        self.gen_epochs = gen_epochs
        self.disc_epochs = disc_epochs
        rng = np.random.default_rng(seed)
        self.generator = _Generator(vocab, length, gen_dim, window,
                                    learning_rate, mask_ratio, rng)
        self.discriminator = _Discriminator(vocab, length, disc_dim, window,
                                            learning_rate, pos_weight, rng)
        self.rng = rng
        self.gen_loss_: list[float] = []
        self.disc_loss_: list[float] = []
        self.positions_ = 0
        self.replaced_ = 0

    def _check_sequences(self, sequences) -> None:
        if not isinstance(sequences, (list, tuple)) or not sequences:
            raise ValueError("sequences must be a non-empty list")
        for sequence in sequences:
            if not isinstance(sequence, (list, tuple)):
                raise ValueError("each sequence must be a list of token ids")
            if len(sequence) != self.length:
                raise ValueError(f"sequences must have length {self.length}")
            for token in sequence:
                if isinstance(token, bool) or not isinstance(
                        token, (int, np.integer)):
                    raise ValueError("token ids must be integers")
                if not 0 <= token < self.vocab:
                    raise ValueError(
                        f"token ids must lie in [0, {self.vocab})")

    def _positions(self, rng):
        return np.sort(rng.choice(self.length, size=self.generator.k,
                                  replace=False))

    def _detect_view(self, sequence, rng):
        positions = self._positions(rng)
        corrupted, distributions = self.generator.distributions(
            sequence, positions, rng)
        replaced = corrupted.copy()
        labels = np.zeros(self.length)
        for row, position in enumerate(positions):
            token = int(rng.choice(self.vocab, p=distributions[row]))
            replaced[position] = token
            labels[position] = float(token != sequence[position])
        return replaced, labels

    def fit(self, sequences):
        """Train the generator, freeze it, then train the discriminator."""
        self._check_sequences(sequences)
        for _ in range(self.gen_epochs):
            total = 0.0
            for sequence in sequences:
                total += self.generator.step(sequence, self._positions(self.rng),
                                             self.rng)
            self.gen_loss_.append(total / len(sequences))

        for _ in range(self.disc_epochs):
            total = 0.0
            for index in self.rng.permutation(len(sequences)):
                replaced, labels = self._detect_view(sequences[index],
                                                     self.rng)
                total += self.discriminator.step(replaced, labels)
                self.positions_ += self.length
                self.replaced_ += int(labels.sum())
            self.disc_loss_.append(total / len(sequences))
        return self

    def balanced_accuracy(self, sequences, seed: int = 123):
        """Recall on replaced tokens, specificity on originals, and their mean."""
        self._check_sequences(sequences)
        rng = np.random.default_rng(seed)
        tp = fp = tn = fn = 0
        for sequence in sequences:
            replaced, labels = self._detect_view(sequence, rng)
            _, hidden = self.discriminator.encode(replaced)
            scores = hidden @ self.discriminator.w + self.discriminator.b
            predicted = (scores > 0).astype(float)
            tp += int(np.sum((predicted == 1) & (labels == 1)))
            fp += int(np.sum((predicted == 1) & (labels == 0)))
            tn += int(np.sum((predicted == 0) & (labels == 0)))
            fn += int(np.sum((predicted == 0) & (labels == 1)))
        recall = tp / (tp + fn)
        specificity = tn / (tn + fp)
        return recall, specificity, 0.5 * (recall + specificity)


def _patch_images(count: int = 112, patches: int = 16, patch_dim: int = 4,
                  seed: int = 0) -> np.ndarray:
    """Synthetic patches from a shared two-dimensional latent.

    Every patch is ``base[p] + A @ z`` with the same ``A`` for all positions,
    so the masked patches can be predicted once ``z`` is inferred from the
    visible ones. A per-position base makes the mean baseline strong.
    """
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(count, 2))
    mixing = rng.normal(scale=1.0 / np.sqrt(2.0), size=(patch_dim, 2))
    base = rng.normal(scale=0.2, size=(patches, patch_dim))
    images = base[None] + (latent @ mixing.T)[:, None, :]
    images += rng.normal(scale=0.02, size=images.shape)
    return images


class MaskedAutoencoder:
    """MAE-style masked reconstruction and DAE-style denoising.

    ``variant="mae"`` hides a fraction of the patches and reconstructs only
    those; the encoder never sees the hidden patches. ``variant="denoising_ae"``
    sees every patch through Gaussian noise and reconstructs the clean image.

    Images have shape ``(n, patches, patch_dim)``; a single image is
    ``(patches, patch_dim)``.
    """

    _variants = ("mae", "denoising_ae")

    def __init__(self, *, variant: str = "mae", patches: int = 16,
                 patch_dim: int = 4, dim: int = 16, decoder_dim: int = 32,
                 pos_dim: int = 8, learning_rate: float = 0.1,
                 epochs: int = 120, mask_ratio: float = 0.75,
                 noise: float = 0.4, seed: int = 0):
        if variant not in self._variants:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.patches = _check_int(patches, "patches", 2)
        self.patch_dim = _check_int(patch_dim, "patch_dim", 1)
        self.dim = _check_int(dim, "dim", 1)
        self.decoder_dim = _check_int(decoder_dim, "decoder_dim", 1)
        self.pos_dim = _check_int(pos_dim, "pos_dim", 1)
        self.learning_rate = _check_float(learning_rate, "learning_rate")
        self.epochs = _check_int(epochs, "epochs", 1)
        mask_ratio = _check_float(mask_ratio, "mask_ratio")
        if mask_ratio >= 1.0:
            raise ValueError("mask_ratio must be smaller than 1")
        self.noise = _check_float(noise, "noise")
        seed = _check_int(seed, "seed", 0)

        self.k = max(1, int(round((1.0 - mask_ratio) * self.patches)))
        if self.k >= self.patches:
            raise ValueError("mask_ratio leaves nothing to reconstruct")

        rng = np.random.default_rng(seed)
        self.rng = rng
        self.We = rng.normal(0.0, 0.3, (self.patch_dim, self.dim))
        self.be = np.zeros(self.dim)
        self.P = rng.normal(0.0, 0.1, (self.patches, self.pos_dim))
        self.W1 = rng.normal(0.0, 0.3, (self.dim + self.pos_dim,
                                        self.decoder_dim))
        self.b1 = np.zeros(self.decoder_dim)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(self.decoder_dim),
                             (self.decoder_dim, self.patch_dim))
        self.b2 = np.zeros(self.patch_dim)
        self.loss_: list[float] = []
        self.updates_ = 0

    def _check_images(self, images) -> np.ndarray:
        images = np.asarray(images, dtype=float)
        if images.ndim != 3:
            raise ValueError("images must have shape (n, patches, patch_dim)")
        if images.shape[1:] != (self.patches, self.patch_dim):
            raise ValueError(
                f"images must have shape (n, {self.patches}, {self.patch_dim})")
        if not np.isfinite(images).all():
            raise ValueError("images must be finite")
        return images

    def encode(self, image: np.ndarray, visible: np.ndarray):
        """Encode the visible patches and decode every position.

        Returns the encoder hidden states, the pooled latent, the decoder
        input, the decoder hidden states and the reconstruction. The latent is
        the mean of the visible patches' hidden states, so the encoder is
        permutation-invariant over which patches are visible.
        """
        hidden = np.tanh(image[visible] @ self.We + self.be)
        latent = hidden.mean(axis=0)
        decoder_in = np.concatenate(
            [np.tile(latent, (self.patches, 1)), self.P], axis=1)
        decoder_hidden = np.tanh(decoder_in @ self.W1 + self.b1)
        reconstruction = decoder_hidden @ self.W2 + self.b2
        return hidden, latent, decoder_in, decoder_hidden, reconstruction

    def gradients(self, image: np.ndarray, visible: np.ndarray,
                  target: np.ndarray):
        """Return the reconstruction MSE and every parameter gradient."""
        hidden, latent, decoder_in, decoder_hidden, reconstruction = (
            self.encode(image, visible))
        difference = reconstruction[target] - image[target]
        loss = float(np.mean(difference ** 2))

        d_reconstruction = np.zeros_like(reconstruction)
        d_reconstruction[target] = 2.0 * difference / difference.size
        dW2 = decoder_hidden.T @ d_reconstruction
        db2 = d_reconstruction.sum(axis=0)
        d_decoder = ((d_reconstruction @ self.W2.T)
                     * (1.0 - decoder_hidden * decoder_hidden))
        dW1 = decoder_in.T @ d_decoder
        db1 = d_decoder.sum(axis=0)
        d_decoder_in = d_decoder @ self.W1.T
        d_latent = d_decoder_in[:, :self.dim].sum(axis=0)
        dP = d_decoder_in[:, self.dim:]

        d_hidden = np.tile(d_latent / len(visible), (len(visible), 1))
        d_pre = d_hidden * (1.0 - hidden * hidden)
        dWe = image[visible].T @ d_pre
        dbe = d_pre.sum(axis=0)
        return loss, {"We": dWe, "be": dbe, "P": dP, "W1": dW1,
                      "b1": db1, "W2": dW2, "b2": db2}

    def step(self, image: np.ndarray, visible: np.ndarray,
             target: np.ndarray) -> float:
        loss, grads = self.gradients(image, visible, target)
        for name, grad in grads.items():
            setattr(self, name, getattr(self, name) - self.learning_rate * grad)
        self.updates_ += 1
        return loss

    def fit(self, images):
        """Train on a batch of shape ``(n, patches, patch_dim)``."""
        images = self._check_images(images)
        self.loss_ = []
        for _ in range(self.epochs):
            total = 0.0
            for image in images:
                if self.variant == "mae":
                    visible = np.sort(self.rng.choice(
                        self.patches, size=self.k, replace=False))
                    target = np.setdiff1d(np.arange(self.patches), visible)
                    total += self.step(image, visible, target)
                else:
                    noisy = image + self.rng.normal(
                        0.0, self.noise, image.shape)
                    total += self.step(noisy, np.arange(self.patches),
                                       np.arange(self.patches))
            self.loss_.append(total / len(images))
        return self

    def reconstruct(self, images, visible=None):
        """Reconstruct one image or a batch, returning the same rank."""
        if visible is None:
            visible = np.arange(self.patches)
        images = np.asarray(images, dtype=float)
        single = images.ndim == 2
        if single:
            images = images[None]
        if images.ndim != 3:
            raise ValueError("images must have shape (n, patches, patch_dim)")
        if images.shape[1:] != (self.patches, self.patch_dim):
            raise ValueError(
                f"images must have shape (n, {self.patches}, {self.patch_dim})")
        output = np.stack([self.encode(image, visible)[4] for image in images])
        return output[0] if single else output

    def masked_error(self, images, visible) -> float:
        """MSE on the patches that ``visible`` hides, averaged over the batch."""
        images = self._check_images(images)
        target = np.setdiff1d(np.arange(self.patches), visible)
        reconstruction = self.reconstruct(images, visible)
        return float(np.mean(
            (reconstruction[:, target] - images[:, target]) ** 2))


def _numeric_gradient(model, name: str, index, loss_fn, eps: float = 1e-6):
    parameter = getattr(model, name)
    original = parameter[index]
    parameter[index] = original + eps
    up = loss_fn()
    parameter[index] = original - eps
    down = loss_fn()
    parameter[index] = original
    return (up - down) / (2.0 * eps)


def _check_gradients(model, pairs, loss_fn) -> float:
    _, grads = loss_fn()
    worst = 0.0
    for name, index in pairs:
        numeric = _numeric_gradient(model, name, index,
                                    lambda: loss_fn()[0])
        analytic = grads[name][index]
        error = abs(numeric - analytic) / max(1.0, abs(numeric))
        worst = max(worst, float(error))
    return worst


def demo() -> None:
    print("== masked language modelling ==")
    train = _sequence_corpus(32, seed=7)
    test = _sequence_corpus(12, seed=99)
    static = MaskedLanguageModel(variant="bert_mlm", seed=0).fit(
        train, epochs=300)
    dynamic = MaskedLanguageModel(variant="roberta", seed=0).fit(
        train, epochs=300)
    for name, model in (("bert_mlm", static), ("roberta", dynamic)):
        print(f"  {name:9s} loss {model.loss_[0]:.4f} -> {model.loss_[-1]:.4f}")
        assert len(model.loss_) == 300
        assert model.loss_[-1] < 0.2 * model.loss_[0]
        assert model.updates_ == 300 * len(train)

    rng = np.random.default_rng(2)
    test_views = [static.make_view(sequence, rng) for sequence in test]
    static_train = static.accuracy(train, static.static_view)
    static_test = static.accuracy(test, test_views)
    rng = np.random.default_rng(3)
    fresh_train = [dynamic.make_view(sequence, rng) for sequence in train]
    rng = np.random.default_rng(4)
    dynamic_test_views = [dynamic.make_view(sequence, rng)
                          for sequence in test]
    dynamic_train = dynamic.accuracy(train, fresh_train)
    dynamic_test = dynamic.accuracy(test, dynamic_test_views)
    print(f"  bert_mlm  train {static_train:.3f}  test {static_test:.3f}")
    print(f"  roberta   train {dynamic_train:.3f}  test {dynamic_test:.3f}")
    assert static_train == 1.0
    assert static_test < 0.7
    assert dynamic_train > 0.85 and dynamic_test > 0.85

    print("\n== 80/10/10 policy ==")
    counts = {"mask": 0, "random": 0, "keep": 0}
    probe = np.random.default_rng(9)
    first = dynamic.make_view(train[0], probe)
    second = dynamic.make_view(train[0], probe)
    assert not np.array_equal(first[0], second[0])
    rng = np.random.default_rng(5)
    for _ in range(2000):
        positions, corrupted, kinds = dynamic.make_view(train[0], rng)
        assert len(positions) == dynamic.k
        assert len(set(positions.tolist())) == dynamic.k
        for position, kind in zip(positions, kinds, strict=True):
            if kind == "mask":
                assert corrupted[position] == dynamic.mask_id
            if kind == "random":
                assert corrupted[position] != train[0][position]
            if kind == "keep":
                assert corrupted[position] == train[0][position]
        for kind in kinds:
            counts[kind] += 1
    total = sum(counts.values())
    fractions = {kind: count / total for kind, count in counts.items()}
    print("  " + "  ".join(f"{kind} {value:.3f}"
                           for kind, value in fractions.items()))
    assert 0.77 < fractions["mask"] < 0.83
    assert 0.07 < fractions["random"] < 0.13
    assert 0.07 < fractions["keep"] < 0.13

    print("\n== MLM gradient check ==")
    small = MaskedLanguageModel(vocab=6, length=5, dim=4, window=1, seed=0)
    sequence = [0, 2, 4, 1, 3]
    positions, corrupted, _ = small.make_view(
        sequence, np.random.default_rng(6))
    worst = _check_gradients(
        small,
        [("W2", (0, 1)), ("E", (2, 3)), ("P", (1, 0)),
         ("W1", (1, 1)), ("b1", (0,)), ("b2", (0,))],
        lambda: small.gradients(sequence, positions, corrupted))
    print(f"  worst relative error {worst:.1e} over 6 entries")
    assert worst < 1e-6

    print("\n== ELECTRA ==")
    electra = Electra(seed=0).fit(train)
    print(f"  generator loss {electra.gen_loss_[0]:.4f} -> "
          f"{electra.gen_loss_[-1]:.4f}")
    print(f"  discriminator loss {electra.disc_loss_[0]:.4f} -> "
          f"{electra.disc_loss_[-1]:.4f}")
    print(f"  replaced rate {electra.replaced_ / electra.positions_:.3f}")
    assert electra.gen_loss_[-1] < 0.65 * electra.gen_loss_[0]
    assert electra.disc_loss_[-1] < 0.7 * electra.disc_loss_[0]
    assert 0.0 < electra.replaced_ / electra.positions_ < 0.5
    recall, specificity, balanced = electra.balanced_accuracy(test)
    print(f"  recall {recall:.3f}  specificity {specificity:.3f}  "
          f"balanced {balanced:.3f}")
    assert balanced > 0.85
    assert balanced > 0.5

    print("\n== ELECTRA discriminator gradient check ==")
    probe = Electra(gen_epochs=1, disc_epochs=1, gen_dim=3, disc_dim=4,
                    window=1, seed=0)
    probe_sequence = list(range(16))
    tokens, labels = probe._detect_view(
        probe_sequence, np.random.default_rng(8))
    worst = _check_gradients(
        probe.discriminator,
        [("w", (0,)), ("b", ()), ("E", (3, 1))],
        lambda: probe.discriminator.gradients(tokens, labels))
    print(f"  worst relative error {worst:.1e} over 3 entries")
    assert worst < 1e-6

    print("\n== masked autoencoders ==")
    images = _patch_images(112, seed=0)
    train_images, test_images = images[:64], images[64:]
    visible = np.array([0, 4, 8, 12])
    masked = np.setdiff1d(np.arange(16), visible)
    mean_patch = train_images.mean(axis=0)
    baseline = float(np.mean(
        (mean_patch[masked] - test_images[:, masked]) ** 2))
    mae = MaskedAutoencoder(variant="mae", seed=0).fit(train_images)
    mae_error = mae.masked_error(test_images, visible)
    print(f"  mean baseline {baseline:.5f}")
    print(f"  mae loss {mae.loss_[0]:.4f} -> {mae.loss_[-1]:.4f}  "
          f"masked error {mae_error:.5f}")
    assert mae.loss_[-1] < 0.2 * mae.loss_[0]
    assert mae_error < 0.1 * baseline

    dae = MaskedAutoencoder(variant="denoising_ae", seed=0).fit(train_images)
    rng = np.random.default_rng(5)
    noisy = test_images + rng.normal(scale=0.5, size=test_images.shape)
    reconstructed = dae.reconstruct(noisy)
    dae_error = float(np.mean((reconstructed - test_images) ** 2))
    noisy_error = float(np.mean((noisy - test_images) ** 2))
    print(f"  dae loss {dae.loss_[0]:.4f} -> {dae.loss_[-1]:.4f}")
    print(f"  dae reconstruction {dae_error:.5f}  "
          f"noisy input {noisy_error:.5f}")
    assert dae_error < 0.25 * noisy_error
    assert dae_error < 0.1 * baseline

    print("\n== MAE gradient check ==")
    small_ae = MaskedAutoencoder(patches=6, patch_dim=3, dim=4,
                                 decoder_dim=5, pos_dim=2, seed=0)
    image = np.random.default_rng(7).normal(size=(6, 3))
    small_visible = np.array([0, 2, 5])
    small_target = np.setdiff1d(np.arange(6), small_visible)
    worst = _check_gradients(
        small_ae,
        [("We", (0, 1)), ("be", (0,)), ("P", (2, 1)),
         ("W1", (2, 3)), ("b1", (0,)), ("W2", (1, 0)), ("b2", (0,))],
        lambda: small_ae.gradients(image, small_visible, small_target))
    print(f"  worst relative error {worst:.1e} over 7 entries")
    assert worst < 1e-6

    print("\n== determinism ==")
    again = MaskedLanguageModel(variant="bert_mlm", seed=0).fit(
        train, epochs=300)
    assert np.array_equal(again.W2, static.W2)
    assert again.loss_ == static.loss_
    other = MaskedLanguageModel(variant="bert_mlm", seed=1).fit(
        train, epochs=300)
    assert not np.array_equal(other.W2, static.W2)
    again_mae = MaskedAutoencoder(variant="mae", seed=0).fit(train_images)
    assert np.array_equal(again_mae.W2, mae.W2)
    assert again_mae.loss_ == mae.loss_
    print("  same seed is identical; a different seed is not")

    print("\n== refusals ==")
    bad = [
        lambda: MaskedLanguageModel(variant="mlm"),
        lambda: MaskedLanguageModel(vocab=1),
        lambda: MaskedLanguageModel(length=2),
        lambda: MaskedLanguageModel(dim=0),
        lambda: MaskedLanguageModel(window=0),
        lambda: MaskedLanguageModel(window=16),
        lambda: MaskedLanguageModel(learning_rate=0.0),
        lambda: MaskedLanguageModel(mask_ratio=1.0),
        lambda: MaskedLanguageModel(seed=-1),
        lambda: MaskedLanguageModel(length=3, mask_ratio=1.0),
        lambda: MaskedLanguageModel().fit([]),
        lambda: MaskedLanguageModel().fit("abc"),
        lambda: MaskedLanguageModel().fit([[0, 1]]),
        lambda: MaskedLanguageModel().fit([[0, 1, 2] * 6]),
        lambda: MaskedLanguageModel().fit([["a"] * 16]),
        lambda: MaskedLanguageModel().fit([[99] * 16]),
        lambda: MaskedLanguageModel().fit(train, epochs=0),
        lambda: MaskedLanguageModel().accuracy(train, []),
        lambda: Electra(variant="electra_mlm"),
        lambda: Electra(vocab=1),
        lambda: Electra(length=2),
        lambda: Electra(window=16),
        lambda: Electra(gen_epochs=0),
        lambda: Electra(disc_epochs=0),
        lambda: Electra(pos_weight=0.0),
        lambda: Electra().fit([]),
        lambda: Electra().fit([[0] * 15]),
        lambda: MaskedAutoencoder(variant="dae"),
        lambda: MaskedAutoencoder(patches=1),
        lambda: MaskedAutoencoder(patch_dim=0),
        lambda: MaskedAutoencoder(dim=0),
        lambda: MaskedAutoencoder(decoder_dim=0),
        lambda: MaskedAutoencoder(pos_dim=0),
        lambda: MaskedAutoencoder(mask_ratio=1.0),
        lambda: MaskedAutoencoder(noise=0.0),
        lambda: MaskedAutoencoder().fit(np.zeros((2, 16, 3))),
        lambda: MaskedAutoencoder().fit(np.zeros((2, 15, 4))),
        lambda: MaskedAutoencoder().fit(np.zeros((2, 16, 4, 1))),
        lambda: MaskedAutoencoder().fit(np.full((2, 16, 4), np.nan)),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\nmasked_modeling demo passed")


if __name__ == "__main__":
    demo()
