"""Contrastive predictive coding — predict future latents with InfoNCE.

Chapter:   16-representation
Companion: cpc.md
Tier 3 · 4 variants: cpc, vqvae_cpc, infonce_cpc, autoregressive_cpc
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("cpc", "vqvae_cpc", "infonce_cpc", "autoregressive_cpc")


def _check_sequence_batch(X, name: str = "X") -> np.ndarray:
    """Validate a finite three-dimensional array of sequences."""
    try:
        array = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric array") from error
    if array.ndim != 3:
        raise ValueError(f"{name} must have shape (batch, length, dim)")
    if array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _check_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def _check_float(value, name: str, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Log-softmax over the last axis, shifted for stability."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _normalize(z: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero."""
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    return np.divide(z, norm, out=np.zeros_like(z), where=norm > 0.0)


def _unnormalize(z: np.ndarray, u: np.ndarray,
                 grad_u: np.ndarray) -> np.ndarray:
    """Backpropagate through row-wise L2 normalisation."""
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    tangent = grad_u - u * np.sum(grad_u * u, axis=-1, keepdims=True)
    return np.divide(tangent, norm, out=np.zeros_like(z), where=norm > 0.0)


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between the rows of ``A`` and ``B``."""
    return (np.sum(A * A, axis=1)[:, None]
            + np.sum(B * B, axis=1)[None, :]
            - 2.0 * A @ B.T)


def _batch_infonce(pred: np.ndarray, target: np.ndarray):
    """InfoNCE with the matching row as the positive and rows as negatives.

    ``pred`` and ``target`` both have shape ``(batch, positions, dim)``.
    Returns the mean loss and gradients with respect to both arguments.
    """
    batch, positions, _ = pred.shape
    logits = np.einsum("bnh,cnh->bnc", pred, target)
    log_probs = _log_softmax(logits)
    rows = np.arange(batch)
    columns = np.arange(positions)
    loss = -np.mean(
        log_probs[rows[:, None], columns[None, :], rows[:, None]])
    dlogits = np.exp(log_probs)
    dlogits[rows[:, None], columns[None, :], rows[:, None]] -= 1.0
    dlogits /= batch * positions
    dpred = np.einsum("bnc,cnh->bnh", dlogits, target)
    dtarget = np.einsum("bnc,bnh->cnh", dlogits, pred)
    return float(loss), dpred, dtarget


def _global_infonce(pred: np.ndarray, z: np.ndarray, start: int,
                    log_temperature: np.ndarray):
    """Normalised InfoNCE over every frame in the batch."""
    batch, positions, dim = pred.shape
    length = z.shape[1]
    temperature = np.exp(log_temperature)
    flat = z.reshape(-1, dim)
    pred_hat = _normalize(pred.reshape(-1, dim)).reshape(
        batch, positions, dim)
    flat_hat = _normalize(flat)
    logits = np.einsum("bnh,mh->bnm", pred_hat, flat_hat) / temperature
    log_probs = _log_softmax(logits)
    b_index = np.arange(batch)[:, None]
    n_index = np.arange(positions)[None, :]
    target_index = b_index * length + start + n_index
    loss = -np.mean(log_probs[b_index, n_index, target_index])
    dlogits = np.exp(log_probs)
    dlogits[b_index, n_index, target_index] -= 1.0
    dlogits /= batch * positions
    dpred_hat = np.einsum("bnm,mh->bnh", dlogits, flat_hat) / temperature
    dflat_hat = np.einsum("bnm,bnh->mh", dlogits, pred_hat) / temperature
    dlog_temperature = np.sum(dlogits * (-logits))
    dpred = _unnormalize(pred, pred_hat, dpred_hat)
    dflat = _unnormalize(flat, flat_hat, dflat_hat).reshape(z.shape)
    return float(loss), dpred, dflat, float(dlog_temperature)


class CPC:
    """Contrastive predictive coding over a batch of sequences.

    ``X`` has shape ``(batch, length, dim)``. The encoder is a per-frame
    linear map; the context is a causal convolution with a learnable
    per-dimension kernel. For each context position ``t`` and offset ``k``
    the model predicts the latent at ``t + k``. Training minimises InfoNCE
    against the other sequences in the batch.

    - ``cpc``: per-step linear heads and an unnormalised dot-product
      critic. The reference objective from the paper.
    - ``vqvae_cpc``: the target latents are quantised by an EMA codebook
      and the encoder receives a straight-through gradient, which adds a
      discrete target vocabulary.
    - ``infonce_cpc``: normalised predictions and targets with a learned
      temperature, and negatives drawn from every frame in the batch.
    - ``autoregressive_cpc``: one shared recurrent predictor feeds each
      prediction into the next, instead of independent per-step heads.
    """

    _variants = VARIANTS

    def __init__(self, *, variant: str = "cpc", latent: int = 8,
                 context: int = 3, steps: int = 4, codebook_size: int = 32,
                 temperature: float = 0.1, commitment: float = 0.25,
                 decay: float = 0.9, epochs: int = 400,
                 learning_rate: float = 0.1, clip: float = 5.0,
                 seed: int = 0) -> None:
        if variant not in self._variants:
            raise ValueError(f"unknown variant {variant!r}")
        latent = _check_int(latent, "latent", 1)
        context = _check_int(context, "context", 1)
        steps = _check_int(steps, "steps", 1)
        codebook_size = _check_int(codebook_size, "codebook_size", 2)
        temperature = _check_float(temperature, "temperature")
        commitment = _check_float(commitment, "commitment", positive=False)
        decay = _check_float(decay, "decay", positive=False)
        if decay >= 1.0:
            raise ValueError("decay must be smaller than one")
        epochs = _check_int(epochs, "epochs", 1)
        learning_rate = _check_float(learning_rate, "learning_rate")
        clip = _check_float(clip, "clip")
        seed = _check_int(seed, "seed", 0)

        self.variant = variant
        self.latent = latent
        self.context_size = context
        self.steps = steps
        self.codebook_size = codebook_size
        self.temperature = temperature
        self.commitment = commitment
        self.decay = decay
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.clip = clip
        self.seed = seed

        self.params_: dict[str, np.ndarray] = {}
        self.codebook_: np.ndarray | None = None
        self.loss_: list[float] = []
        self.n_features_: int | None = None

    # -- setup -------------------------------------------------------------- #
    def _validate_length(self, length: int) -> None:
        if self.context_size > length:
            raise ValueError("context cannot exceed the sequence length")
        if self.steps >= length:
            raise ValueError("steps must be smaller than the sequence length")
        if self.context_size - 1 + self.steps >= length:
            raise ValueError("context and steps leave no prediction position")

    def initialize(self, X) -> CPC:
        """Create parameters and, for ``vqvae_cpc``, a random codebook."""
        X = _check_sequence_batch(X)
        length = X.shape[1]
        self._validate_length(length)
        self.n_features_ = X.shape[2]
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / np.sqrt(X.shape[2])
        params = {
            "W_e": rng.normal(0.0, scale, (X.shape[2], self.latent)),
            "b_e": np.zeros(self.latent),
            "raw_context": np.zeros((self.context_size, self.latent)),
        }
        params["raw_context"][-1] = 1.0
        if self.variant == "autoregressive_cpc":
            params["R"] = rng.normal(
                0.0, 1.0 / np.sqrt(self.latent), (self.latent, self.latent))
            params["S"] = rng.normal(
                0.0, 1.0 / np.sqrt(self.latent), (self.latent, self.latent))
            params["b"] = np.zeros(self.latent)
        else:
            params["W"] = rng.normal(
                0.0, 1.0 / np.sqrt(self.latent),
                (self.steps, self.latent, self.latent))
            params["b"] = np.zeros((self.steps, self.latent))
        if self.variant == "infonce_cpc":
            params["log_temperature"] = np.array(np.log(self.temperature))
        self.params_ = params
        if self.variant == "vqvae_cpc":
            if self.codebook_size > X.shape[0] * X.shape[1]:
                raise ValueError(
                    "codebook_size cannot exceed the number of frames")
            initial = (X.reshape(-1, X.shape[2]) @ params["W_e"]
                       + params["b_e"])
            chosen = rng.choice(len(initial), size=self.codebook_size,
                                replace=False)
            self.codebook_ = initial[chosen].copy()
        return self

    def _require_fitted(self) -> None:
        if not self.params_:
            raise ValueError("call fit or initialize before using the model")

    # -- forward ------------------------------------------------------------ #
    def _encode_with(self, X: np.ndarray,
                     params: dict[str, np.ndarray]):
        pre = X @ params["W_e"] + params["b_e"]
        return pre, pre

    def _context_with(self, z: np.ndarray, params: dict[str, np.ndarray]):
        weights = params["raw_context"]
        batch, length, dim = z.shape
        padded = np.concatenate(
            [np.zeros((batch, self.context_size - 1, dim)), z], axis=1)
        context = np.zeros_like(z)
        for lag in range(self.context_size):
            context += weights[lag][None, None, :] * padded[:, lag:lag + length]
        return context, weights, padded

    def _heads_with(self, context: np.ndarray,
                    params: dict[str, np.ndarray]) -> np.ndarray:
        return (np.einsum("bth,kho->btko", context, params["W"])
                + params["b"][None, None, :, :])

    def _recurrent_with(self, context: np.ndarray,
                        params: dict[str, np.ndarray]):
        batch, length, dim = context.shape
        predictions = np.empty((batch, length, self.steps, dim))
        states = [context]
        state = context
        for step in range(self.steps):
            pre = state @ params["R"] + context @ params["S"] + params["b"]
            state = np.tanh(pre)
            states.append(state)
            predictions[:, :, step] = state
        return predictions, states

    def _predict_with(self, context: np.ndarray,
                      params: dict[str, np.ndarray]):
        if self.variant == "autoregressive_cpc":
            predictions, states = self._recurrent_with(context, params)
            return predictions, states
        return self._heads_with(context, params), None

    def _quantize(self, z: np.ndarray):
        if self.codebook_ is None:
            raise ValueError("the codebook is not initialised")
        codes = _sqdist(z.reshape(-1, z.shape[-1]),
                        self.codebook_).argmin(axis=1)
        codes = codes.reshape(z.shape[:2])
        return codes, self.codebook_[codes]

    # -- loss and gradients ------------------------------------------------- #
    def _loss_and_grads(self, X: np.ndarray,
                        params: dict[str, np.ndarray]):
        z, _ = self._encode_with(X, params)
        context, weights, padded = self._context_with(z, params)
        predictions, states = self._predict_with(context, params)
        batch, length, _ = z.shape
        first = self.context_size - 1
        positions = length - self.steps - first
        if positions <= 0:
            raise ValueError("context and steps leave no prediction position")

        dz = np.zeros_like(z)
        dpredictions = np.zeros_like(predictions)
        loss = 0.0
        params_grad_temperature = 0.0
        if self.variant == "vqvae_cpc":
            _, targets = self._quantize(z)
        else:
            targets = z

        for step in range(self.steps):
            start = first + step + 1
            pred = predictions[:, first:first + positions, step]
            target = targets[:, start:start + positions]
            if self.variant == "infonce_cpc":
                (value, dpred, dtarget,
                 dlog_temperature) = _global_infonce(
                    pred, z, start, params["log_temperature"])
                loss += value / self.steps
                dpredictions[:, first:first + positions, step] = (
                    dpred / self.steps)
                dz += dtarget / self.steps
                params_grad_temperature += dlog_temperature / self.steps
            else:
                value, dpred, dtarget = _batch_infonce(pred, target)
                loss += value / self.steps
                dpredictions[:, first:first + positions, step] = (
                    dpred / self.steps)
                dz[:, start:start + positions] += dtarget / self.steps

        grads: dict[str, np.ndarray] = {}
        if self.variant == "autoregressive_cpc":
            (dcontext, grads["R"], grads["S"],
             grads["b"]) = self._recurrent_backward(
                context, dpredictions, params, states)
        else:
            grads["W"] = np.einsum(
                "bth,btko->kho", context, dpredictions)
            grads["b"] = dpredictions.sum(axis=(0, 1))
            dcontext = np.einsum(
                "btko,kho->bth", dpredictions, params["W"])

        dpadded = np.zeros_like(padded)
        draw = np.zeros_like(weights)
        for lag in range(self.context_size):
            dpadded[:, lag:lag + length] += (
                weights[lag][None, None, :] * dcontext)
            draw[lag] = np.sum(
                dcontext * padded[:, lag:lag + length], axis=(0, 1))
        dz += dpadded[:, self.context_size - 1:]
        grads["raw_context"] = draw
        if self.variant == "infonce_cpc":
            grads["log_temperature"] = np.array(params_grad_temperature)

        if self.variant == "vqvae_cpc":
            commitment = self.commitment * np.mean((z - targets) ** 2)
            loss += commitment
            dz += (2.0 * self.commitment * (z - targets)
                   / z.size)
        dpre = dz
        grads["W_e"] = (X.reshape(-1, X.shape[2]).T
                        @ dpre.reshape(-1, dpre.shape[2]))
        grads["b_e"] = dpre.sum(axis=(0, 1))
        return float(loss), grads

    def _recurrent_backward(self, context, dpredictions, params, states):
        dim = self.latent
        dR = np.zeros((dim, dim))
        dS = np.zeros((dim, dim))
        db = np.zeros(dim)
        dcontext = np.zeros_like(context)
        dstate = np.zeros_like(context)
        for step in reversed(range(self.steps)):
            total = dpredictions[:, :, step] + dstate
            dpre = total * (1.0 - states[step + 1] ** 2)
            dR += np.einsum("bth,bto->ho", states[step], dpre)
            dS += np.einsum("bth,bto->ho", context, dpre)
            db += dpre.sum(axis=(0, 1))
            dstate = dpre @ params["R"].T
            dcontext += dpre @ params["S"].T
        dcontext += dstate
        return dcontext, dR, dS, db

    # -- public interface --------------------------------------------------- #
    def fit(self, X, *, epochs: int | None = None) -> CPC:
        """Train with full-batch gradient descent."""
        X = _check_sequence_batch(X)
        self._validate_length(X.shape[1])
        if not self.params_:
            self.initialize(X)
        elif X.shape[2] != self.n_features_:
            raise ValueError("X must match the fitted feature dimension")
        epochs = self.epochs if epochs is None else _check_int(
            epochs, "epochs", 0)
        for _ in range(epochs):
            loss, grads = self._loss_and_grads(X, self.params_)
            norm = np.sqrt(sum(np.sum(grad * grad)
                               for grad in grads.values()))
            scale = min(1.0, self.clip / max(norm, 1e-12))
            for name, grad in grads.items():
                self.params_[name] -= self.learning_rate * scale * grad
            if self.variant == "vqvae_cpc":
                self._update_codebook(X)
            self.loss_.append(loss)
        return self

    def _update_codebook(self, X: np.ndarray) -> None:
        z = self.encode(X)
        codes, _ = self._quantize(z)
        flat = z.reshape(-1, z.shape[-1])
        codes = codes.reshape(-1)
        for index in range(self.codebook_size):
            members = flat[codes == index]
            if len(members):
                self.codebook_[index] = (
                    self.decay * self.codebook_[index]
                    + (1.0 - self.decay) * members.mean(axis=0))

    def encode(self, X) -> np.ndarray:
        """Return latents of shape ``(batch, length, latent)``."""
        X = _check_sequence_batch(X)
        self._require_fitted()
        if X.shape[2] != self.n_features_:
            raise ValueError("X must match the fitted feature dimension")
        z, _ = self._encode_with(X, self.params_)
        return z

    def context(self, X) -> np.ndarray:
        """Return context vectors of shape ``(batch, length, latent)``."""
        z = self.encode(X)
        context, _, _ = self._context_with(z, self.params_)
        return context

    def predict(self, X) -> np.ndarray:
        """Return predictions of shape ``(batch, positions, steps, latent)``."""
        X = _check_sequence_batch(X)
        self._require_fitted()
        if X.shape[2] != self.n_features_:
            raise ValueError("X must match the fitted feature dimension")
        z, _ = self._encode_with(X, self.params_)
        context, _, _ = self._context_with(z, self.params_)
        predictions, _ = self._predict_with(context, self.params_)
        first = self.context_size - 1
        positions = X.shape[1] - self.steps - first
        return predictions[:, first:first + positions]

    def loss(self, X) -> float:
        """Return the current objective on ``X`` without updating anything."""
        X = _check_sequence_batch(X)
        self._require_fitted()
        value, _ = self._loss_and_grads(X, self.params_)
        return value

    def codes(self, X) -> np.ndarray:
        """Return integer codes of shape ``(batch, length)`` for ``vqvae_cpc``."""
        if self.variant != "vqvae_cpc":
            raise ValueError("codes are only defined for vqvae_cpc")
        z = self.encode(X)
        codes, _ = self._quantize(z)
        return codes

    def accuracy(self, X, *, top: int = 1) -> np.ndarray:
        """Top-``top`` accuracy for each step, using the variant's pool."""
        X = _check_sequence_batch(X)
        self._require_fitted()
        if X.shape[2] != self.n_features_:
            raise ValueError("X must match the fitted feature dimension")
        top = _check_int(top, "top", 1)
        z = self.encode(X)
        context = self.context(X)
        predictions, _ = self._predict_with(context, self.params_)
        first = self.context_size - 1
        positions = X.shape[1] - self.steps - first
        batch = len(X)
        if self.variant == "infonce_cpc":
            if top > batch * X.shape[1]:
                raise ValueError("top exceeds the number of candidates")
        elif top > batch:
            raise ValueError("top exceeds the batch size")
        result = np.zeros(self.steps)
        rows = np.arange(batch)[:, None]
        columns = np.arange(positions)[None, :]
        for step in range(self.steps):
            start = first + step + 1
            pred = predictions[:, first:first + positions, step]
            if self.variant == "infonce_cpc":
                logits = self._global_logits(pred, z)
                target = rows * X.shape[1] + start + columns
                order = np.argsort(-logits, axis=2)[:, :, :top]
            else:
                target_latents = z[:, start:start + positions]
                logits = np.einsum("bnh,cnh->bcn", pred, target_latents)
                target = np.broadcast_to(rows, (batch, positions))
                order = np.argsort(-logits, axis=1)
                order = np.transpose(order, (0, 2, 1))[:, :, :top]
            hit = np.any(order == target[:, :, None], axis=2)
            result[step] = np.mean(hit)
        return result

    def _global_logits(self, pred: np.ndarray, z: np.ndarray) -> np.ndarray:
        temperature = np.exp(self.params_["log_temperature"])
        flat = _normalize(z.reshape(-1, z.shape[-1]))
        pred_hat = _normalize(pred)
        return np.einsum("bnh,mh->bnm", pred_hat, flat) / temperature


def _oscillator_corpus(count: int = 32, length: int = 16, dim: int = 8,
                       offset: float = 0.0, frequencies=(0.45,),
                       noise: float = 0.05, seed: int = 5):
    """Noisy observations of a harmonic oscillator with a known phase.

    Each sequence is ``[cos(w t + phase), sin(w t + phase)]`` mixed into
    ``dim`` coordinates by a fixed random matrix. The phases are spaced
    around the circle, so every sequence has a distinct future at every
    time. ``offset`` shifts the grid by a fraction of a cell, which makes a
    held-out set that is not a copy of the training phases.
    """
    rng = np.random.default_rng(seed)
    mixer_rng = np.random.default_rng(17)
    mixer = mixer_rng.normal(0.0, 1.0, (2, dim))
    mixer /= np.linalg.norm(mixer, axis=0, keepdims=True)
    X = np.empty((count, length, dim))
    states = np.empty((count, length, 2))
    for index in range(count):
        frequency = frequencies[(index + seed) % len(frequencies)]
        phase = 2.0 * np.pi * (index + offset) / count
        phase += rng.uniform(-0.01, 0.01)
        for position in range(length):
            angle = frequency * position + phase
            state = np.array([np.cos(angle), np.sin(angle)])
            states[index, position] = state
            X[index, position] = (state @ mixer
                                  + rng.normal(0.0, noise, dim))
    order = rng.permutation(count)
    return X[order], states[order]


def _gradient_error(model: CPC, X: np.ndarray) -> float:
    """Largest relative error between analytic and central-difference grads."""
    _, grads = model._loss_and_grads(X, model.params_)
    worst = 0.0
    for name, grad in grads.items():
        flat = grad.reshape(-1)
        values = model.params_[name].reshape(-1)
        for index in range(min(3, flat.size)):
            original = values[index]
            eps = 1e-6
            values[index] = original + eps
            plus = model.loss(X)
            values[index] = original - eps
            minus = model.loss(X)
            values[index] = original
            numeric = (plus - minus) / (2.0 * eps)
            scale = max(1.0, abs(numeric), abs(flat[index]))
            worst = max(worst, abs(numeric - flat[index]) / scale)
    return worst


def _context_free_accuracy(model: CPC, X: np.ndarray) -> float:
    """Accuracy when the current latent is scored against future latents."""
    z = model.encode(X)
    first = model.context_size - 1
    positions = X.shape[1] - model.steps - first
    batch = len(X)
    hits = []
    for step in range(model.steps):
        start = first + step + 1
        logits = np.einsum(
            "bnh,cnh->bcn", z[:, first:first + positions],
            z[:, start:start + positions])
        order = logits.argmax(axis=1)
        hits.append(np.mean(order == np.arange(batch)[:, None]))
    return float(np.mean(hits))


def _refusals() -> int:
    X = np.zeros((4, 8, 3))
    bad = [
        lambda: CPC(variant="nope"),
        lambda: CPC(latent=0),
        lambda: CPC(context=0),
        lambda: CPC(steps=0),
        lambda: CPC(codebook_size=1),
        lambda: CPC(temperature=0.0),
        lambda: CPC(commitment=-1.0),
        lambda: CPC(decay=1.0),
        lambda: CPC(epochs=0),
        lambda: CPC(learning_rate=0.0),
        lambda: CPC(clip=0.0),
        lambda: CPC(seed=-1),
        lambda: CPC().fit(np.zeros((4, 8))),
        lambda: CPC().fit(np.zeros((0, 8, 3))),
        lambda: CPC().fit(np.full((4, 8, 3), np.nan)),
        lambda: CPC(context=8).fit(X),
        lambda: CPC(steps=8).fit(X),
        lambda: CPC(context=4, steps=5).fit(X),
        lambda: CPC().predict(X),
        lambda: CPC().fit(X, epochs=-1),
        lambda: CPC().initialize(X).encode(X[:, :, :2]),
        lambda: CPC().fit(X).codes(X),
        lambda: CPC().fit(X).accuracy(X, top=0),
        lambda: CPC().fit(X).accuracy(X, top=5),
        lambda: CPC(variant="vqvae_cpc", codebook_size=64).fit(
            np.zeros((2, 8, 3))),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except ValueError:
            refused += 1
    return refused


def main() -> None:
    train_X, _ = _oscillator_corpus(count=16, length=16, dim=8, seed=5)
    test_X, _ = _oscillator_corpus(
        count=16, length=16, dim=8, offset=0.5, seed=11)
    print("== corpus ==")
    print(f"  {len(train_X)} training sequences, {len(test_X)} test sequences")
    print(f"  length {train_X.shape[1]}, dim {train_X.shape[2]}, "
          f"RMS {np.sqrt(np.mean(train_X ** 2)):.3f}")
    print("  one frequency, 16 phases, noise 0.05")

    settings = dict(latent=8, context=3, steps=4, epochs=800,
                    learning_rate=0.2, seed=0)
    models = {}
    for variant in VARIANTS:
        model = CPC(variant=variant, **settings).fit(train_X)
        models[variant] = model
        accuracy = model.accuracy(test_X)
        untrained = CPC(variant=variant, **settings).initialize(
            train_X).accuracy(test_X)
        print(f"== {variant} ==")
        print(f"  loss {model.loss_[0]:.3f} -> {model.loss_[-1]:.3f}")
        steps_text = "  ".join(
            f"k={step + 1} {accuracy[step]:.3f}"
            for step in range(model.steps))
        print(f"  accuracy {steps_text}  mean {accuracy.mean():.3f}")
        print(f"  untrained mean {untrained.mean():.3f}")
        assert np.all(accuracy > untrained)
        assert model.loss_[0] > model.loss_[-1]
        threshold = 0.05 if variant == "infonce_cpc" else 0.5
        assert accuracy.mean() > threshold

    cpc_model = models["cpc"]
    context_free = _context_free_accuracy(cpc_model, test_X)
    print("== context baseline ==")
    print(f"  current latent only: {context_free:.3f}")
    assert context_free < cpc_model.accuracy(test_X).mean()

    infonce_model = models["infonce_cpc"]
    top5 = infonce_model.accuracy(test_X, top=5)
    print("== infonce pool ==")
    print(f"  candidates per query {len(test_X) * test_X.shape[1]}")
    print(f"  top-1 {infonce_model.accuracy(test_X).mean():.3f}  "
          f"top-5 {top5.mean():.3f}")
    assert top5.mean() > infonce_model.accuracy(test_X).mean()

    vq_model = models["vqvae_cpc"]
    codes = vq_model.codes(train_X)
    counts = np.bincount(codes.reshape(-1), minlength=vq_model.codebook_size)
    used = int(np.count_nonzero(counts))
    probabilities = counts / counts.sum()
    support = probabilities > 0.0
    perplexity = float(np.exp(
        -np.sum(probabilities[support] * np.log(probabilities[support]))))
    _, quantised = vq_model._quantize(vq_model.encode(train_X))
    quantisation_rmse = float(np.sqrt(
        np.mean((vq_model.encode(train_X) - quantised) ** 2)))
    print("== vq codebook ==")
    print(f"  codes used {used} of {vq_model.codebook_size}, "
          f"perplexity {perplexity:.2f}")
    print(f"  quantisation RMSE {quantisation_rmse:.3f}")
    assert codes.dtype.kind == "i"
    assert codes.min() >= 0 and codes.max() < vq_model.codebook_size
    assert used >= 8 and perplexity > 2.0

    print("== gradients ==")
    tiny = np.random.default_rng(3).normal(size=(4, 8, 4))
    errors = {}
    for variant in ("cpc", "infonce_cpc", "autoregressive_cpc"):
        model = CPC(variant=variant, latent=3, context=2, steps=2,
                    codebook_size=8, epochs=1, seed=3).initialize(tiny)
        errors[variant] = _gradient_error(model, tiny)
        print(f"  {variant}: {errors[variant]:.2e}")
        assert errors[variant] < 1e-5

    print("== invariants ==")
    assert cpc_model.encode(train_X).shape == (16, 16, 8)
    assert cpc_model.context(train_X).shape == (16, 16, 8)
    assert cpc_model.predict(train_X).shape == (16, 10, 4, 8)
    first = CPC(variant="cpc", latent=8, context=3, steps=4, epochs=20,
                seed=1).fit(train_X)
    second = CPC(variant="cpc", latent=8, context=3, steps=4, epochs=20,
                 seed=1).fit(train_X)
    third = CPC(variant="cpc", latent=8, context=3, steps=4, epochs=20,
                seed=2).fit(train_X)
    same = all(np.array_equal(first.params_[name], second.params_[name])
               for name in first.params_)
    different = any(not np.array_equal(first.params_[name],
                                       third.params_[name])
                    for name in first.params_)
    print(f"  encode {cpc_model.encode(train_X).shape}, "
          f"predict {cpc_model.predict(train_X).shape}")
    print(f"  same seed identical: {same}  different seed differs: {different}")
    assert same and different
    assert np.isfinite(cpc_model.loss(train_X))

    print("== refusals ==")
    refused = _refusals()
    print(f"  {refused} of 25 malformed calls refused")
    assert refused == 25

    print("\ncontrastive predictive coding demo passed")


if __name__ == "__main__":
    main()
