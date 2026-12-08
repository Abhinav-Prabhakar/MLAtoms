"""Sequential recommenders — SASRec, GRU4Rec, BERT4Rec and Caser.

Chapter:   17-recommender
Companion: sequential.md
Tier 2 · 4 variants: sasrec, gru4rec, bert4rec, caser
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("sasrec", "gru4rec", "bert4rec", "caser")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _non_negative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _non_negative_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _probability(value, name: str) -> float:
    number = _non_negative_float(value, name)
    if number >= 1.0:
        raise ValueError(f"{name} must lie in [0, 1)")
    return number


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def _layer_norm_forward(x, gamma, beta, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    variance = x.var(axis=-1, keepdims=True)
    std = np.sqrt(variance + eps)
    xhat = (x - mean) / std
    return xhat * gamma + beta, xhat, std


def _layer_norm_backward(dy, xhat, std, gamma):
    axes = tuple(range(dy.ndim - 1))
    dgamma = (dy * xhat).sum(axis=axes)
    dbeta = dy.sum(axis=axes)
    dxhat = dy * gamma
    dx = (dxhat - dxhat.mean(axis=-1, keepdims=True)
          - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)) / std
    return dx, dgamma, dbeta


def _cross_entropy(logits, targets):
    probabilities = _softmax(logits)
    rows = np.arange(len(targets))
    loss = float(-np.mean(np.log(probabilities[rows, targets] + 1e-12)))
    gradient = probabilities
    gradient[rows, targets] -= 1.0
    gradient /= len(targets)
    return loss, gradient


def _check_sequences(sequences) -> np.ndarray:
    try:
        array = np.asarray(sequences)
    except (TypeError, ValueError) as error:
        raise ValueError("sequences must be a rectangular array") from error
    if array.ndim != 2:
        raise ValueError("sequences must be two-dimensional")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("at least two sequences of length two are needed")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("sequences must contain integer item ids")
    if not np.all(np.isfinite(array)):
        raise ValueError("sequences must be finite")
    if not np.all(array == np.floor(array)):
        raise ValueError("sequences must contain integer item ids")
    array = array.astype(int)
    if np.any(array < 0):
        raise ValueError("item ids must be non-negative")
    if len(np.unique(array)) < 2:
        raise ValueError("sequences must contain at least two distinct items")
    return array


def _check_prefix(sequence, n_items: int) -> np.ndarray:
    array = np.asarray(sequence)
    if array.ndim != 1:
        raise ValueError("sequence must be one-dimensional")
    if len(array) < 1:
        raise ValueError("sequence must contain at least one item")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("sequence must contain integer item ids")
    if not np.all(np.isfinite(array)):
        raise ValueError("sequence must be finite")
    if not np.all(array == np.floor(array)):
        raise ValueError("sequence must contain integer item ids")
    array = array.astype(int)
    if np.any(array < 0) or np.any(array >= n_items):
        raise ValueError("item id is outside the fitted vocabulary")
    return array


class _Adam:
    """Minimal Adam optimiser for a dictionary of arrays."""

    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate
        self.first: dict[str, np.ndarray] = {}
        self.second: dict[str, np.ndarray] = {}
        self.steps = 0

    def update(self, parameters, gradients) -> None:
        self.steps += 1
        for name, gradient in gradients.items():
            if name not in self.first:
                self.first[name] = np.zeros_like(gradient)
                self.second[name] = np.zeros_like(gradient)
            self.first[name] = 0.9 * self.first[name] + 0.1 * gradient
            self.second[name] = (0.999 * self.second[name]
                                 + 0.001 * gradient ** 2)
            first = self.first[name] / (1.0 - 0.9 ** self.steps)
            second = self.second[name] / (1.0 - 0.999 ** self.steps)
            parameters[name] -= (self.learning_rate * first
                                 / (np.sqrt(second) + 1e-8))


class SequentialRecommender:
    """Next-item prediction from a sequence of item ids.

    Parameters
    ----------
    variant : {"sasrec", "gru4rec", "bert4rec", "caser"}
        `sasrec` uses a causal transformer block, `gru4rec` a GRU,
        `bert4rec` a bidirectional transformer with a mask query, and
        `caser` horizontal and vertical convolutional filters.
    factors : int, default 16
        Item embedding size and width of the transformer block.
    hidden : int, default 32
        Width of the feed-forward and convolutional classifiers.
    epochs : int, default 120
        Number of full-batch passes.
    learning_rate : float, default 0.01
        Adam step size.
    regularization : float, default 0.0001
        L2 penalty added to every gradient.
    mask_probability : float, default 0.15
        Probability of masking a prefix item for `bert4rec`.
    seed : int, default 0
        Seed for initialisation and BERT masking.
    """

    def __init__(self, variant: str = "sasrec", *, factors: int = 16,
                 hidden: int = 32, epochs: int = 120,
                 learning_rate: float = 0.01,
                 regularization: float = 0.0001,
                 mask_probability: float = 0.15, seed: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.factors = _positive_int(factors, "factors")
        self.hidden = _positive_int(hidden, "hidden")
        self.epochs = _positive_int(epochs, "epochs")
        self.learning_rate = _positive_float(
            learning_rate, "learning_rate")
        self.regularization = _non_negative_float(
            regularization, "regularization")
        self.mask_probability = _probability(
            mask_probability, "mask_probability")
        self.seed = _non_negative_int(seed, "seed")
        self.fitted_ = False
        self.n_items_: int | None = None
        self.length_: int | None = None
        self.loss_: list[float] = []

    def fit(self, sequences) -> SequentialRecommender:
        """Fit the next-item model on full item sequences."""
        array = _check_sequences(sequences)
        self.n_items_ = int(array.max()) + 1
        self.length_ = array.shape[1] - 1
        if self.variant == "caser" and self.length_ < 3:
            raise ValueError("caser needs at least three prefix items")
        self._initialise()
        self.loss_ = []
        inputs = array[:, :-1]
        targets = array[:, -1]
        optimiser = _Adam(self.learning_rate)
        rng = np.random.default_rng(self.seed + 1)
        for _ in range(self.epochs):
            loss, gradients = self._loss_and_gradients(
                inputs, targets, rng)
            self._regularise(gradients)
            optimiser.update(self._parameters(), gradients)
            self.loss_.append(loss)
        self.fitted_ = True
        return self

    def _initialise(self) -> None:
        rng = np.random.default_rng(self.seed)
        factors = self.factors
        hidden = self.hidden
        self.embedding_ = rng.normal(0.0, 0.1, (self.n_items_, factors))
        if self.variant != "caser":
            self.output_W_ = rng.normal(
                0.0, 1.0 / np.sqrt(factors), (factors, self.n_items_))
            self.output_b_ = np.zeros(self.n_items_)
        if self.variant in ("sasrec", "bert4rec"):
            positions = self.length_ + (self.variant == "bert4rec")
            self.position_ = rng.normal(0.0, 0.02, (positions, factors))
            scale = 1.0 / np.sqrt(factors)
            self.attn_Wq_ = rng.normal(0.0, scale, (factors, factors))
            self.attn_bq_ = np.zeros(factors)
            self.attn_Wk_ = rng.normal(0.0, scale, (factors, factors))
            self.attn_bk_ = np.zeros(factors)
            self.attn_Wv_ = rng.normal(0.0, scale, (factors, factors))
            self.attn_bv_ = np.zeros(factors)
            self.attn_Wo_ = rng.normal(0.0, scale, (factors, factors))
            self.attn_bo_ = np.zeros(factors)
            scale = 1.0 / np.sqrt(factors)
            self.ffn_W1_ = rng.normal(0.0, scale, (factors, hidden))
            self.ffn_b1_ = np.zeros(hidden)
            self.ffn_W2_ = rng.normal(0.0, 1.0 / np.sqrt(hidden),
                                      (hidden, factors))
            self.ffn_b2_ = np.zeros(factors)
            self.norm1_gamma_ = np.ones(factors)
            self.norm1_beta_ = np.zeros(factors)
            self.norm2_gamma_ = np.ones(factors)
            self.norm2_beta_ = np.zeros(factors)
            if self.variant == "bert4rec":
                self.mask_ = rng.normal(0.0, 0.02, factors)
        elif self.variant == "gru4rec":
            scale = 1.0 / np.sqrt(factors)
            for gate in ("z", "r", "n"):
                setattr(self, f"gru_W{gate}_",
                        rng.normal(0.0, scale, (factors, factors)))
                setattr(self, f"gru_U{gate}_",
                        rng.normal(0.0, scale, (factors, factors)))
                setattr(self, f"gru_b{gate}_", np.zeros(factors))
        else:
            filters = 6
            for kernel in (1, 2, 3):
                setattr(self, f"conv_W{kernel}_",
                        rng.normal(0.0, 1.0 / np.sqrt(kernel * factors),
                                   (filters, kernel * factors)))
                setattr(self, f"conv_b{kernel}_", np.zeros(filters))
            self.vert_W_ = rng.normal(
                0.0, 1.0 / np.sqrt(self.length_), (4, self.length_))
            self.vert_b_ = np.zeros(4)
            features = 3 * filters + 4
            self.mlp_W1_ = rng.normal(
                0.0, 1.0 / np.sqrt(features), (features, hidden))
            self.mlp_b1_ = np.zeros(hidden)
            self.mlp_W2_ = rng.normal(
                0.0, 1.0 / np.sqrt(hidden), (hidden, self.n_items_))
            self.mlp_b2_ = np.zeros(self.n_items_)

    def _parameters(self) -> dict[str, np.ndarray]:
        names = ["embedding"]
        if self.variant != "caser":
            names += ["output_W", "output_b"]
        if self.variant in ("sasrec", "bert4rec"):
            names += ["position", "attn_Wq", "attn_bq", "attn_Wk",
                      "attn_bk", "attn_Wv", "attn_bv", "attn_Wo",
                      "attn_bo", "ffn_W1", "ffn_b1", "ffn_W2",
                      "ffn_b2", "norm1_gamma", "norm1_beta",
                      "norm2_gamma", "norm2_beta"]
            if self.variant == "bert4rec":
                names.append("mask")
        elif self.variant == "gru4rec":
            for gate in ("z", "r", "n"):
                names += [f"gru_W{gate}", f"gru_U{gate}", f"gru_b{gate}"]
        else:
            for kernel in (1, 2, 3):
                names += [f"conv_W{kernel}", f"conv_b{kernel}"]
            names += ["vert_W", "vert_b", "mlp_W1", "mlp_b1",
                      "mlp_W2", "mlp_b2"]
        return {name: getattr(self, f"{name}_") for name in names}

    def _regularise(self, gradients) -> None:
        if self.regularization == 0.0:
            return
        for name, parameter in self._parameters().items():
            gradients[name] += self.regularization * parameter

    def _loss_and_gradients(self, inputs, targets, rng):
        if self.variant == "sasrec":
            return self._sasrec_step(inputs, targets)
        if self.variant == "gru4rec":
            return self._gru_step(inputs, targets)
        if self.variant == "bert4rec":
            return self._bert_step(inputs, targets, rng)
        return self._caser_step(inputs, targets)

    def _transformer_forward(self, x, causal: bool):
        length = x.shape[1]
        Q = x @ self.attn_Wq_ + self.attn_bq_
        K = x @ self.attn_Wk_ + self.attn_bk_
        V = x @ self.attn_Wv_ + self.attn_bv_
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(self.factors)
        if causal:
            mask = np.triu(np.ones((length, length), dtype=bool), 1)
            scores = np.where(mask, -1e9, scores)
        attention = _softmax(scores)
        hidden = attention @ V
        projected = hidden @ self.attn_Wo_ + self.attn_bo_
        x1, xhat1, std1 = _layer_norm_forward(
            x + projected, self.norm1_gamma_, self.norm1_beta_)
        pre = x1 @ self.ffn_W1_ + self.ffn_b1_
        activated = np.maximum(pre, 0.0)
        feed = activated @ self.ffn_W2_ + self.ffn_b2_
        x2, xhat2, std2 = _layer_norm_forward(
            x1 + feed, self.norm2_gamma_, self.norm2_beta_)
        cache = (x, Q, K, V, attention, hidden, x1, xhat1, std1,
                 pre, activated, xhat2, std2)
        return x2, cache

    def _transformer_backward(self, dx2, cache):
        (x, Q, K, V, attention, hidden, x1, xhat1, std1,
         pre, activated, xhat2, std2) = cache
        dnorm2, dgamma2, dbeta2 = _layer_norm_backward(
            dx2, xhat2, std2, self.norm2_gamma_)
        dx1 = dnorm2.copy()
        dfeed = dnorm2
        dffn_W2 = np.einsum("blh,bld->hd", activated, dfeed)
        dffn_b2 = dfeed.sum(axis=(0, 1))
        dactivated = dfeed @ self.ffn_W2_.T
        dpre = dactivated * (pre > 0.0)
        dffn_W1 = np.einsum("bld,blh->dh", x1, dpre)
        dffn_b1 = dpre.sum(axis=(0, 1))
        dx1 += dpre @ self.ffn_W1_.T
        dnorm1, dgamma1, dbeta1 = _layer_norm_backward(
            dx1, xhat1, std1, self.norm1_gamma_)
        dx = dnorm1.copy()
        dprojected = dnorm1
        dattn_Wo = np.einsum("bld,ble->de", hidden, dprojected)
        dattn_bo = dprojected.sum(axis=(0, 1))
        dhidden = dprojected @ self.attn_Wo_.T
        dattention = dhidden @ V.transpose(0, 2, 1)
        dV = attention.transpose(0, 2, 1) @ dhidden
        dscores = attention * (
            dattention - (dattention * attention).sum(
                axis=-1, keepdims=True))
        scale = 1.0 / np.sqrt(self.factors)
        dQ = (dscores @ K) * scale
        dK = (dscores.transpose(0, 2, 1) @ Q) * scale
        dattn_Wq = np.einsum("bld,ble->de", x, dQ)
        dattn_bq = dQ.sum(axis=(0, 1))
        dattn_Wk = np.einsum("bld,ble->de", x, dK)
        dattn_bk = dK.sum(axis=(0, 1))
        dattn_Wv = np.einsum("bld,ble->de", x, dV)
        dattn_bv = dV.sum(axis=(0, 1))
        dx += (dQ @ self.attn_Wq_.T + dK @ self.attn_Wk_.T
               + dV @ self.attn_Wv_.T)
        gradients = {
            "attn_Wq": dattn_Wq, "attn_bq": dattn_bq,
            "attn_Wk": dattn_Wk, "attn_bk": dattn_bk,
            "attn_Wv": dattn_Wv, "attn_bv": dattn_bv,
            "attn_Wo": dattn_Wo, "attn_bo": dattn_bo,
            "ffn_W1": dffn_W1, "ffn_b1": dffn_b1,
            "ffn_W2": dffn_W2, "ffn_b2": dffn_b2,
            "norm1_gamma": dgamma1, "norm1_beta": dbeta1,
            "norm2_gamma": dgamma2, "norm2_beta": dbeta2,
        }
        return dx, gradients

    def _sasrec_step(self, inputs, targets):
        x = self.embedding_[inputs] + self.position_[:self.length_]
        x2, cache = self._transformer_forward(x, causal=True)
        last = x2[:, -1]
        logits = last @ self.output_W_ + self.output_b_
        loss, dlogits = _cross_entropy(logits, targets)
        dlast = dlogits @ self.output_W_.T
        dx2 = np.zeros_like(x2)
        dx2[:, -1] = dlast
        dx, gradients = self._transformer_backward(dx2, cache)
        dembedding = np.zeros_like(self.embedding_)
        np.add.at(dembedding, inputs, dx)
        dposition = np.zeros_like(self.position_)
        dposition[:self.length_] = dx.sum(axis=0)
        gradients["embedding"] = dembedding
        gradients["position"] = dposition
        gradients["output_W"] = last.T @ dlogits
        gradients["output_b"] = dlogits.sum(axis=0)
        return loss, gradients

    def _bert_step(self, inputs, targets, rng):
        batch, prefix = inputs.shape
        length = prefix + 1
        augmented = np.concatenate(
            [inputs, np.zeros((batch, 1), dtype=int)], axis=1)
        mask = np.zeros((batch, length), dtype=bool)
        mask[:, -1] = True
        if self.mask_probability > 0.0:
            mask[:, :prefix] |= (
                rng.random((batch, prefix)) < self.mask_probability)
        x = self.embedding_[augmented] + self.position_[:length]
        x[mask] = self.mask_
        x2, cache = self._transformer_forward(x, causal=False)
        full_targets = np.concatenate([inputs, targets[:, None]], axis=1)
        logits = x2[mask] @ self.output_W_ + self.output_b_
        loss, dlogits = _cross_entropy(logits, full_targets[mask])
        dx2 = np.zeros_like(x2)
        dx2[mask] = dlogits @ self.output_W_.T
        dx, gradients = self._transformer_backward(dx2, cache)
        dmask = dx[mask].sum(axis=0)
        dx[mask] = 0.0
        dembedding = np.zeros_like(self.embedding_)
        np.add.at(dembedding, augmented, dx)
        dposition = np.zeros_like(self.position_)
        dposition[:length] = dx.sum(axis=0)
        gradients["embedding"] = dembedding
        gradients["position"] = dposition
        gradients["mask"] = dmask
        gradients["output_W"] = x2[mask].T @ dlogits
        gradients["output_b"] = dlogits.sum(axis=0)
        return loss, gradients

    def _gru_step(self, inputs, targets):
        x = self.embedding_[inputs]
        batch, length, _ = x.shape
        hidden = np.zeros((batch, self.factors))
        caches = []
        for step in range(length):
            current = x[:, step]
            update = _sigmoid(current @ self.gru_Wz_
                              + hidden @ self.gru_Uz_ + self.gru_bz_)
            reset = _sigmoid(current @ self.gru_Wr_
                             + hidden @ self.gru_Ur_ + self.gru_br_)
            candidate = np.tanh(
                current @ self.gru_Wn_
                + (reset * hidden) @ self.gru_Un_ + self.gru_bn_)
            new = (1.0 - update) * candidate + update * hidden
            caches.append((current, hidden, update, reset, candidate))
            hidden = new
        logits = hidden @ self.output_W_ + self.output_b_
        loss, dlogits = _cross_entropy(logits, targets)
        gradients = {name: np.zeros_like(parameter)
                     for name, parameter in self._parameters().items()}
        gradients["output_W"] = hidden.T @ dlogits
        gradients["output_b"] = dlogits.sum(axis=0)
        dh = dlogits @ self.output_W_.T
        dembedding = np.zeros_like(self.embedding_)
        for step in range(length - 1, -1, -1):
            current, previous, update, reset, candidate = caches[step]
            dupdate = dh * (previous - candidate)
            dcandidate = dh * (1.0 - update)
            dprevious = dh * update
            dtanh = dcandidate * (1.0 - candidate ** 2)
            gradients["gru_Wn"] += current.T @ dtanh
            gradients["gru_Un"] += (reset * previous).T @ dtanh
            gradients["gru_bn"] += dtanh.sum(axis=0)
            dreset_hidden = dtanh @ self.gru_Un_.T
            dreset = dreset_hidden * previous
            dprevious += dreset_hidden * reset
            dsigmoid_r = dreset * reset * (1.0 - reset)
            gradients["gru_Wr"] += current.T @ dsigmoid_r
            gradients["gru_Ur"] += previous.T @ dsigmoid_r
            gradients["gru_br"] += dsigmoid_r.sum(axis=0)
            dprevious += dsigmoid_r @ self.gru_Ur_.T
            dsigmoid_z = dupdate * update * (1.0 - update)
            gradients["gru_Wz"] += current.T @ dsigmoid_z
            gradients["gru_Uz"] += previous.T @ dsigmoid_z
            gradients["gru_bz"] += dsigmoid_z.sum(axis=0)
            dprevious += dsigmoid_z @ self.gru_Uz_.T
            dcurrent = (dsigmoid_z @ self.gru_Wz_.T
                        + dsigmoid_r @ self.gru_Wr_.T
                        + dtanh @ self.gru_Wn_.T)
            np.add.at(dembedding, inputs[:, step], dcurrent)
            dh = dprevious
        gradients["embedding"] = dembedding
        return loss, gradients

    def _caser_step(self, inputs, targets):
        x = self.embedding_[inputs]
        batch, length, factors = x.shape
        filters = self.conv_W1_.shape[0]
        pooled = []
        caches = []
        for kernel in (1, 2, 3):
            weight = getattr(self, f"conv_W{kernel}_")
            bias = getattr(self, f"conv_b{kernel}_")
            steps = length - kernel + 1
            windows = np.stack([
                x[:, start:start + kernel].reshape(batch, kernel * factors)
                for start in range(steps)], axis=1)
            activated = np.maximum(windows @ weight.T + bias, 0.0)
            index = activated.argmax(axis=1)
            pooled.append(np.take_along_axis(
                activated, index[:, None, :], axis=1)[:, 0, :])
            caches.append((windows, activated, index, kernel))
        vertical = np.einsum("bld,fl->bfd", x, self.vert_W_)
        vertical = vertical + self.vert_b_[None, :, None]
        vertical = np.maximum(vertical, 0.0)
        vindex = vertical.argmax(axis=2)
        pooled_v = np.take_along_axis(
            vertical, vindex[:, :, None], axis=2)[:, :, 0]
        features = np.concatenate(pooled + [pooled_v], axis=1)
        pre = features @ self.mlp_W1_ + self.mlp_b1_
        hidden = np.maximum(pre, 0.0)
        logits = hidden @ self.mlp_W2_ + self.mlp_b2_
        loss, dlogits = _cross_entropy(logits, targets)
        gradients = {name: np.zeros_like(parameter)
                     for name, parameter in self._parameters().items()}
        gradients["mlp_W2"] = hidden.T @ dlogits
        gradients["mlp_b2"] = dlogits.sum(axis=0)
        dpre = (dlogits @ self.mlp_W2_.T) * (pre > 0.0)
        gradients["mlp_W1"] = features.T @ dpre
        gradients["mlp_b1"] = dpre.sum(axis=0)
        dfeatures = dpre @ self.mlp_W1_.T
        dx = np.zeros_like(x)
        for position, (windows, activated, index, kernel) in enumerate(
                caches):
            dpool = dfeatures[:, position * filters:
                              (position + 1) * filters]
            dactivated = np.zeros_like(activated)
            np.put_along_axis(
                dactivated, index[:, None, :], dpool[:, None, :], axis=1)
            dactivated[activated <= 0.0] = 0.0
            weight = getattr(self, f"conv_W{kernel}_")
            gradients[f"conv_W{kernel}"] = np.einsum(
                "btf,btd->fd", dactivated, windows)
            gradients[f"conv_b{kernel}"] = dactivated.sum(axis=(0, 1))
            dwindows = dactivated @ weight
            for start in range(windows.shape[1]):
                dx[:, start:start + kernel] += dwindows[:, start].reshape(
                    batch, kernel, factors)
        dpool_v = dfeatures[:, 3 * filters:]
        dvertical = np.zeros_like(vertical)
        np.put_along_axis(
            dvertical, vindex[:, :, None], dpool_v[:, :, None], axis=2)
        dvertical[vertical <= 0.0] = 0.0
        gradients["vert_W"] = np.einsum("bfd,bld->fl", dvertical, x)
        gradients["vert_b"] = dvertical.sum(axis=(0, 2))
        dx += np.einsum("bfd,fl->bld", dvertical, self.vert_W_)
        dembedding = np.zeros_like(self.embedding_)
        np.add.at(dembedding, inputs, dx)
        gradients["embedding"] = dembedding
        return loss, gradients

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise ValueError("fit must be called before scoring")

    def scores(self, sequence) -> np.ndarray:
        """Return a score for every item as the next item."""
        self._require_fitted()
        prefix = _check_prefix(sequence, self.n_items_)
        if len(prefix) != self.length_:
            raise ValueError("sequence must have the fitted prefix length")
        if self.variant == "sasrec":
            x = self.embedding_[prefix][None] + self.position_[:self.length_]
            x2, _ = self._transformer_forward(x, causal=True)
            return (x2[0, -1] @ self.output_W_ + self.output_b_)
        if self.variant == "gru4rec":
            x = self.embedding_[prefix][None]
            hidden = np.zeros((1, self.factors))
            for step in range(len(prefix)):
                current = x[:, step]
                update = _sigmoid(current @ self.gru_Wz_
                                  + hidden @ self.gru_Uz_ + self.gru_bz_)
                reset = _sigmoid(current @ self.gru_Wr_
                                 + hidden @ self.gru_Ur_ + self.gru_br_)
                candidate = np.tanh(
                    current @ self.gru_Wn_
                    + (reset * hidden) @ self.gru_Un_ + self.gru_bn_)
                hidden = ((1.0 - update) * candidate
                          + update * hidden)
            return (hidden[0] @ self.output_W_ + self.output_b_)
        if self.variant == "bert4rec":
            augmented = np.concatenate(
                [prefix, np.zeros(1, dtype=int)])
            x = self.embedding_[augmented][None]
            x = x + self.position_[:self.length_ + 1]
            x[0, -1] = self.mask_
            x2, _ = self._transformer_forward(x, causal=False)
            return (x2[0, -1] @ self.output_W_ + self.output_b_)
        x = self.embedding_[prefix][None]
        batch, length, factors = x.shape
        pooled = []
        for kernel in (1, 2, 3):
            weight = getattr(self, f"conv_W{kernel}_")
            bias = getattr(self, f"conv_b{kernel}_")
            steps = length - kernel + 1
            windows = np.stack([
                x[:, start:start + kernel].reshape(batch, kernel * factors)
                for start in range(steps)], axis=1)
            activated = np.maximum(windows @ weight.T + bias, 0.0)
            pooled.append(activated.max(axis=1))
        vertical = np.einsum("bld,fl->bfd", x, self.vert_W_)
        vertical = vertical + self.vert_b_[None, :, None]
        vertical = np.maximum(vertical, 0.0).max(axis=2)
        features = np.concatenate(pooled + [vertical], axis=1)
        hidden = np.maximum(
            features @ self.mlp_W1_ + self.mlp_b1_, 0.0)
        return (hidden @ self.mlp_W2_ + self.mlp_b2_)[0]

    def predict_next(self, sequence) -> int:
        """Return the highest-scoring next item."""
        return int(np.argmax(self.scores(sequence)))

    def recommend(self, sequence, k: int = 10,
                  exclude_seen: bool = True) -> np.ndarray:
        """Return up to `k` next items, best first; ties by item id."""
        k = _positive_int(k, "k")
        scores = self.scores(sequence)
        if exclude_seen:
            seen = np.unique(np.asarray(sequence, dtype=int))
            seen = seen[(seen >= 0) & (seen < self.n_items_)]
            scores = scores.copy()
            scores[seen] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        order = np.lexsort((eligible, -scores[eligible]))
        return eligible[order[:k]]

    def accuracy(self, sequences) -> float:
        """Return next-item accuracy on the last item of each sequence."""
        array = _check_sequences(sequences)
        correct = 0
        for row in array:
            correct += int(self.predict_next(row[:-1]) == row[-1])
        return correct / len(array)


def _demo_data():
    """Cycles with a per-sequence step of one, two or three items."""
    rng = np.random.default_rng(7)
    items, length, count = 12, 8, 300
    sequences = np.empty((count, length), dtype=int)
    for row in range(count):
        step = int(rng.choice((1, 2, 3)))
        start = int(rng.integers(items))
        sequences[row] = (start + step * np.arange(length)) % items
    order = rng.permutation(count)
    return sequences[order[:240]], sequences[order[240:]]


def _shuffled(sequences, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = sequences.copy()
    for row in result:
        row[:-1] = rng.permutation(row[:-1])
    return result


def _refusals() -> int:
    data = np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5],
                     [2, 3, 4, 5, 0]])
    model = SequentialRecommender(
        factors=4, hidden=6, epochs=1, seed=0).fit(data)
    short = np.array([[0, 1, 2], [1, 2, 3]])
    calls = [
        lambda: SequentialRecommender("nope"),
        lambda: SequentialRecommender(factors=0),
        lambda: SequentialRecommender(factors=2.5),
        lambda: SequentialRecommender(hidden=0),
        lambda: SequentialRecommender(epochs=0),
        lambda: SequentialRecommender(learning_rate=0.0),
        lambda: SequentialRecommender(learning_rate="x"),
        lambda: SequentialRecommender(regularization=-1.0),
        lambda: SequentialRecommender(mask_probability=-0.1),
        lambda: SequentialRecommender(mask_probability=1.0),
        lambda: SequentialRecommender(seed=-1),
        lambda: SequentialRecommender().fit(np.zeros(3)),
        lambda: SequentialRecommender().fit(np.zeros((1, 3))),
        lambda: SequentialRecommender().fit(np.zeros((2, 1))),
        lambda: SequentialRecommender().fit(
            np.array([[0.0, 1.5], [1.0, 2.0]])),
        lambda: SequentialRecommender().fit(
            np.array([[0.0, np.nan], [1.0, 2.0]])),
        lambda: SequentialRecommender().fit(
            np.array([[0, -1], [1, 2]])),
        lambda: SequentialRecommender().fit(np.zeros((2, 3), dtype=int)),
        lambda: SequentialRecommender().fit(np.zeros((2, 2, 2))),
        lambda: SequentialRecommender("caser", factors=4, hidden=6,
                                      epochs=1).fit(short),
        lambda: SequentialRecommender(factors=4).scores([0, 1, 2, 3]),
        lambda: model.scores([0, 1, 2]),
        lambda: model.scores([]),
        lambda: model.scores([0, 1, 2, 3.5]),
        lambda: model.scores([0, 1, 2, 99]),
        lambda: model.scores([0, 1, 2, -1]),
        lambda: model.predict_next([0, 1, 2]),
        lambda: model.recommend([0, 1, 2, 3], k=0),
        lambda: model.recommend([0, 1, 2, 3], k=1.5),
        lambda: model.accuracy(np.array([[0, 1, 2, 3], [1, 2, 3, 4]])),
    ]
    refused = 0
    for call in calls:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    return refused


def main() -> None:
    train, test = _demo_data()
    shuffled = _shuffled(test)
    counts = np.bincount(train[:, -1])
    print("== data ==")
    print(f"  {len(train)} train, {len(test)} test, "
          f"{train.shape[1] - 1} positions")
    print(f"  majority baseline {counts.max() / len(train):.3f}")

    settings = dict(factors=16, hidden=32, epochs=200,
                    learning_rate=0.01, regularization=0.0001,
                    mask_probability=0.15, seed=0)
    models = {}
    for variant in VARIANTS:
        model = SequentialRecommender(variant, **settings).fit(train)
        models[variant] = model
        parameters = sum(
            array.size for array in model._parameters().values())
        print(f"== {variant} ==")
        print(f"  loss {model.loss_[0]:.3f} -> {model.loss_[-1]:.4f}")
        print(f"  train {model.accuracy(train):.3f}, "
              f"test {model.accuracy(test):.3f}, "
              f"shuffled {model.accuracy(shuffled):.3f}")
        print(f"  parameters {parameters:,}")
        assert model.loss_[-1] < model.loss_[0]
        assert model.accuracy(test) == 1.0
        assert model.predict_next(test[0, :-1]) == test[0, -1]

    for variant in ("sasrec", "gru4rec", "caser"):
        assert models[variant].accuracy(shuffled) < 0.5
    assert models["bert4rec"].accuracy(shuffled) > 0.5

    prefix = test[0, :-1]
    for model in models.values():
        recommendation = model.recommend(prefix, 3)
        assert len(recommendation) == 3
        assert not np.intersect1d(recommendation, prefix).size

    first = SequentialRecommender("sasrec", **settings).fit(train)
    second = SequentialRecommender("sasrec", **settings).fit(train)
    other = SequentialRecommender(
        "sasrec", **dict(settings, seed=1)).fit(train)
    print("== checks ==")
    print(f"  deterministic: "
          f"{np.array_equal(first.scores(prefix), second.scores(prefix))}")
    print(f"  seed changes scores: "
          f"{not np.allclose(first.scores(prefix), other.scores(prefix))}")
    assert np.array_equal(first.scores(prefix), second.scores(prefix))
    assert not np.allclose(first.scores(prefix), other.scores(prefix))

    refused = _refusals()
    print(f"  {refused} of 30 malformed calls refused")
    assert refused == 30

    print()
    print("sequential demo passed")


if __name__ == "__main__":
    main()
