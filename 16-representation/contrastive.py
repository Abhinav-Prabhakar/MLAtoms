"""contrastive — learn by pulling positives together and pushing negatives apart.

Chapter:   16-representation
Companion: contrastive.md
Tier 1 · 8 variants: infonce, nt_xent, simclr, moco, byol, simsiam,
triplet, supcon
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("infonce", "nt_xent", "simclr", "moco", "byol", "simsiam",
            "triplet", "supcon")


def _check_matrix(X, name: str = "X") -> np.ndarray:
    """Validate a finite two-dimensional numeric matrix."""
    try:
        array = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric matrix") from error
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _normalize(z: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero."""
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, norm, out=np.zeros_like(z), where=norm > 0.0)


def _unnormalize(z: np.ndarray, u: np.ndarray, grad_u: np.ndarray) -> np.ndarray:
    """Backpropagate through row-wise L2 normalisation."""
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    tangent = grad_u - u * np.sum(grad_u * u, axis=1, keepdims=True)
    return np.divide(tangent, norm, out=np.zeros_like(z), where=norm > 0.0)


def _cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """Mean cross-entropy over rows and its gradient with respect to logits."""
    rows = np.arange(len(targets))
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.mean(np.log(probs[rows, targets] + 1e-12))
    grad = probs.copy()
    grad[rows, targets] -= 1.0
    grad /= len(targets)
    return float(loss), grad


class Contrastive:
    """Train a linear encoder with one contrastive objective.

    `X` is an `(n, d)` matrix. `fit` learns `W` of shape `(d, dim)` and,
    for the variants that need one, a predictor or projection head `P`
    of shape `(dim, dim)`. `transform` returns `X @ W_`; the demo
    normalises those rows when it measures similarity.

    - `infonce`: two augmented views, in-batch negatives, symmetric
      cross-entropy on the diagonal.
    - `nt_xent`: the 2N-view normalised temperature-scaled loss used by
      SimCLR, on encoder outputs.
    - `simclr`: NT-Xent on a linear projection head `Z @ P`.
    - `moco`: a momentum key encoder and a queue of past keys; only the
      query encoder receives gradients.
    - `byol`: an online encoder plus predictor predicts a momentum target
      encoder; the target is stop-gradient.
    - `simsiam`: two views share an encoder and a predictor, each view is
      the stop-gradient target of the other.
    - `triplet`: labelled anchors, positives and negatives with a margin.
    - `supcon`: supervised contrastive loss with all same-label positives.

    All objectives use full-batch gradient descent, a seeded generator,
    and Gaussian augmentation. The demo checks every gradient against a
    finite difference before training.
    """

    def __init__(self, *, variant: str = "infonce", dim: int = 4,
                 temperature: float = 0.2, margin: float = 0.5,
                 momentum: float = 0.9, queue_size: int = 8,
                 epochs: int = 120, learning_rate: float = 0.05,
                 noise: float = 0.15, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if not isinstance(dim, (int, np.integer)) or isinstance(dim, bool):
            raise ValueError("dim must be an integer >= 1")
        if dim < 1:
            raise ValueError("dim must be an integer >= 1")
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be positive and finite")
        if not np.isfinite(margin) or margin < 0.0:
            raise ValueError("margin must be non-negative and finite")
        if not np.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        if not isinstance(queue_size, (int, np.integer)) or isinstance(
                queue_size, bool):
            raise ValueError("queue_size must be an integer >= 1")
        if queue_size < 1:
            raise ValueError("queue_size must be an integer >= 1")
        if not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool):
            raise ValueError("epochs must be an integer >= 1")
        if epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if not np.isfinite(noise) or noise < 0.0:
            raise ValueError("noise must be non-negative and finite")
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be an integer >= 0")
        if seed < 0:
            raise ValueError("seed must be an integer >= 0")

        self.variant = variant
        self.dim = int(dim)
        self.temperature = float(temperature)
        self.margin = float(margin)
        self.momentum = float(momentum)
        self.queue_size = int(queue_size)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.noise = float(noise)
        self.seed = int(seed)

        self.W_ = None
        self.P_ = None
        self.target_ = None
        self.queue_ = None
        self.loss_ = None
        self.n_features_ = None

    # -- gradients ---------------------------------------------------------- #
    def _infonce_grads(self, X1, X2, W):
        """InfoNCE with the diagonal as positive and in-batch negatives."""
        z1 = X1 @ W
        z2 = X2 @ W
        q = _normalize(z1)
        k = _normalize(z2)
        logits = q @ k.T / self.temperature
        loss, dlogits = _cross_entropy(logits, np.arange(len(q)))
        dq = dlogits @ k / self.temperature
        dk = dlogits.T @ q / self.temperature
        grad_W = (X1.T @ _unnormalize(z1, q, dq)
                  + X2.T @ _unnormalize(z2, k, dk))
        return loss, grad_W

    def _nt_xent_grads(self, X1, X2, W, P=None):
        """Full 2N-view NT-Xent, optionally through a projection head."""
        base1 = X1 @ W
        base2 = X2 @ W
        if P is None:
            z1, z2 = base1, base2
        else:
            z1, z2 = base1 @ P, base2 @ P
        u1, u2 = _normalize(z1), _normalize(z2)
        u = np.vstack([u1, u2])
        m = len(u)
        logits = u @ u.T / self.temperature
        np.fill_diagonal(logits, -np.inf)
        targets = (np.arange(m) + len(u1)) % m
        loss, dlogits = _cross_entropy(logits, targets)
        du = (dlogits + dlogits.T) @ u / self.temperature
        gz1 = _unnormalize(z1, u1, du[:len(u1)])
        gz2 = _unnormalize(z2, u2, du[len(u1):])
        if P is None:
            return loss, X1.T @ gz1 + X2.T @ gz2
        grad_P = base1.T @ gz1 + base2.T @ gz2
        grad_W = X1.T @ (gz1 @ P.T) + X2.T @ (gz2 @ P.T)
        return loss, grad_W, grad_P

    def _moco_grads(self, X1, X2, W, Wk, queue):
        """InfoNCE against current keys and a queue; keys stop gradients."""
        z1 = X1 @ W
        z2 = X2 @ Wk
        q = _normalize(z1)
        k = _normalize(z2)
        keys = np.vstack([k, queue]) if len(queue) else k
        logits = q @ keys.T / self.temperature
        loss, dlogits = _cross_entropy(logits, np.arange(len(q)))
        dq = dlogits @ keys / self.temperature
        grad_W = X1.T @ _unnormalize(z1, q, dq)
        return loss, grad_W, k

    def _byol_grads(self, X1, X2, W, Wt, P):
        """Symmetric online predictor against a momentum target."""
        z1 = X1 @ W
        z2 = X2 @ W
        t1 = X1 @ Wt
        t2 = X2 @ Wt
        u1, u2 = _normalize(z1), _normalize(z2)
        v1, v2 = _normalize(t1), _normalize(t2)
        a1, a2 = u1 @ P, u2 @ P
        p1, p2 = _normalize(a1), _normalize(a2)
        loss = 0.5 * (np.mean((p1 - v2) ** 2)
                      + np.mean((p2 - v1) ** 2))
        dp1 = (p1 - v2) / p1.size
        da1 = _unnormalize(a1, p1, dp1)
        grad_P = u1.T @ da1
        du1 = da1 @ P.T
        dp2 = (p2 - v1) / p2.size
        da2 = _unnormalize(a2, p2, dp2)
        grad_P += u2.T @ da2
        du2 = da2 @ P.T
        grad_W = (X1.T @ _unnormalize(z1, u1, du1)
                  + X2.T @ _unnormalize(z2, u2, du2))
        return float(loss), grad_W, grad_P

    def _simsiam_grads(self, X1, X2, W, P, Wt=None):
        """Symmetric negative cosine; targets use `Wt`, stop-gradient."""
        target = W if Wt is None else Wt
        z1 = X1 @ W
        z2 = X2 @ W
        t1 = X1 @ target
        t2 = X2 @ target
        u1, u2 = _normalize(z1), _normalize(z2)
        v1, v2 = _normalize(t1), _normalize(t2)
        a1, a2 = u1 @ P, u2 @ P
        p1, p2 = _normalize(a1), _normalize(a2)
        loss = -0.5 * (np.mean(np.sum(p1 * v2, axis=1))
                       + np.mean(np.sum(p2 * v1, axis=1)))
        dp1 = -0.5 * v2 / len(u1)
        da1 = _unnormalize(a1, p1, dp1)
        grad_P = u1.T @ da1
        du1 = da1 @ P.T
        dp2 = -0.5 * v1 / len(u2)
        da2 = _unnormalize(a2, p2, dp2)
        grad_P += u2.T @ da2
        du2 = da2 @ P.T
        grad_W = (X1.T @ _unnormalize(z1, u1, du1)
                  + X2.T @ _unnormalize(z2, u2, du2))
        return float(loss), grad_W, grad_P

    def _triplet_grads(self, X, y, W, triplets):
        """Margin triplet loss on squared distances between unit vectors."""
        z = X @ W
        u = _normalize(z)
        grad_u = np.zeros_like(u)
        loss = 0.0
        for anchor, positive, negative in triplets:
            d_ap = float(np.sum((u[anchor] - u[positive]) ** 2))
            d_an = float(np.sum((u[anchor] - u[negative]) ** 2))
            value = d_ap - d_an + self.margin
            loss += max(0.0, value) / len(triplets)
            if value > 0.0:
                grad_u[anchor] += (2.0 * (u[anchor] - u[positive])
                                  - 2.0 * (u[anchor] - u[negative]))
                grad_u[positive] += -2.0 * (u[anchor] - u[positive])
                grad_u[negative] += 2.0 * (u[anchor] - u[negative])
        grad_u /= len(triplets)
        grad_W = X.T @ _unnormalize(z, u, grad_u)
        return float(loss), grad_W

    def _supcon_grads(self, X, y, W):
        """Supervised contrastive loss with all same-label positives."""
        z = X @ W
        u = _normalize(z)
        n = len(u)
        logits = u @ u.T / self.temperature
        np.fill_diagonal(logits, -np.inf)
        loss = 0.0
        dlogits = np.zeros_like(logits)
        count = 0
        for i in range(n):
            positives = np.where((y == y[i]) & (np.arange(n) != i))[0]
            if len(positives) == 0:
                continue
            row = logits[i]
            shift = row.max()
            exp = np.exp(row - shift)
            probs = exp / exp.sum()
            loss -= np.mean(row[positives] - shift - np.log(exp.sum()))
            dlogits[i] = probs
            dlogits[i, positives] -= 1.0 / len(positives)
            count += 1
        if count == 0:
            raise ValueError("supcon needs at least one positive pair")
        loss /= count
        dlogits /= count
        du = (dlogits + dlogits.T) @ u / self.temperature
        grad_W = X.T @ _unnormalize(z, u, du)
        return float(loss), grad_W

    def _grads(self, X1, X2, y, W, P, Wk, queue, triplets=None):
        """Loss and parameter gradients for the selected variant."""
        if self.variant == "infonce":
            loss, grad_W = self._infonce_grads(X1, X2, W)
            return loss, {"W": grad_W}, None
        if self.variant == "nt_xent":
            loss, grad_W = self._nt_xent_grads(X1, X2, W)
            return loss, {"W": grad_W}, None
        if self.variant == "simclr":
            loss, grad_W, grad_P = self._nt_xent_grads(X1, X2, W, P)
            return loss, {"W": grad_W, "P": grad_P}, None
        if self.variant == "moco":
            loss, grad_W, keys = self._moco_grads(X1, X2, W, Wk, queue)
            return loss, {"W": grad_W}, keys
        if self.variant == "byol":
            loss, grad_W, grad_P = self._byol_grads(X1, X2, W, Wk, P)
            return loss, {"W": grad_W, "P": grad_P}, None
        if self.variant == "simsiam":
            loss, grad_W, grad_P = self._simsiam_grads(X1, X2, W, P)
            return loss, {"W": grad_W, "P": grad_P}, None
        if self.variant == "triplet":
            loss, grad_W = self._triplet_grads(X1, y, W, triplets)
            return loss, {"W": grad_W}, None
        loss, grad_W = self._supcon_grads(X1, y, W)
        return loss, {"W": grad_W}, None

    def _sample_triplets(self, y, rng):
        """One positive and one negative for every anchor."""
        indices = np.arange(len(y))
        triplets = []
        for anchor in range(len(y)):
            positives = indices[(y == y[anchor]) & (indices != anchor)]
            negatives = indices[y != y[anchor]]
            if len(positives) and len(negatives):
                triplets.append((
                    anchor,
                    int(rng.choice(positives)),
                    int(rng.choice(negatives)),
                ))
        return triplets

    # -- fitting ------------------------------------------------------------ #
    def fit(self, X, labels=None) -> Contrastive:
        """Learn the encoder on `X`; supervised variants need labels."""
        X = _check_matrix(X)
        if X.shape[0] < 4:
            raise ValueError("fit needs at least four samples")
        y = None
        if self.variant in ("triplet", "supcon"):
            if labels is None:
                raise ValueError(f"{self.variant} needs labels")
            y = np.asarray(labels)
            if y.ndim != 1 or len(y) != len(X):
                raise ValueError("labels must be a vector of length n")
            if np.issubdtype(y.dtype, np.number) and not np.isfinite(y).all():
                raise ValueError("labels must be finite")
            unique, counts = np.unique(y, return_counts=True)
            if len(unique) < 2:
                raise ValueError("labels must contain at least two classes")
            if counts.min() < 2:
                raise ValueError("every class needs at least two samples")
        elif labels is not None:
            y = np.asarray(labels)
            if y.ndim != 1 or len(y) != len(X):
                raise ValueError("labels must be a vector of length n")

        rng = np.random.default_rng(self.seed)
        W = rng.normal(0.0, 0.5, (X.shape[1], self.dim))
        P = np.eye(self.dim) + rng.normal(0.0, 0.1, (self.dim, self.dim))
        Wk = W.copy()
        queue = np.zeros((0, self.dim))
        self.loss_ = []
        for _ in range(self.epochs):
            X1 = X + rng.normal(0.0, self.noise, X.shape)
            X2 = X + rng.normal(0.0, self.noise, X.shape)
            triplets = self._sample_triplets(y, rng) if self.variant == (
                "triplet") else None
            loss, grads, keys = self._grads(
                X1, X2, y, W, P, Wk, queue, triplets)
            W -= self.learning_rate * grads["W"]
            if "P" in grads:
                P -= self.learning_rate * grads["P"]
            if self.variant in ("moco", "byol"):
                Wk = self.momentum * Wk + (1.0 - self.momentum) * W
            if self.variant == "moco":
                queue = np.vstack([keys, queue])[:self.queue_size]
            self.loss_.append(loss)
        self.W_ = W
        self.P_ = P if self.variant in ("simclr", "byol", "simsiam") else None
        self.target_ = Wk if self.variant in ("moco", "byol") else None
        self.queue_ = queue if self.variant == "moco" else None
        self.n_features_ = X.shape[1]
        return self

    def transform(self, X) -> np.ndarray:
        """Encoder output `X @ W_`, shape `(n, dim)`."""
        if self.W_ is None:
            raise ValueError("call fit before transform")
        X = _check_matrix(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"X must have {self.n_features_} columns")
        return X @ self.W_


def _clusters(seed: int = 0):
    """Three well-separated Gaussian clusters with labels."""
    rng = np.random.default_rng(seed)
    centers = np.array([[2.0, 0.0], [-1.0, 1.7], [-1.0, -1.7]])
    rows = []
    labels = []
    for label, center in enumerate(centers):
        rows.append(center + rng.normal(0.0, 0.12, (6, 2)))
        labels.extend([label] * 6)
    return np.vstack(rows), np.array(labels)


def _alignment(model: Contrastive, X, y):
    """Mean within-class and between-class cosine similarity."""
    embeddings = _normalize(model.transform(X))
    similarities = embeddings @ embeddings.T
    same = (y[:, None] == y[None, :]) & ~np.eye(len(y), dtype=bool)
    different = y[:, None] != y[None, :]
    return float(similarities[same].mean()), float(
        similarities[different].mean())


def _finite_difference(objective, array: np.ndarray) -> np.ndarray:
    """Central-difference gradient of a scalar objective over `array`."""
    gradient = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        old = array[index]
        array[index] = old + 1e-6
        plus = objective()
        array[index] = old - 1e-6
        minus = objective()
        array[index] = old
        gradient[index] = (plus - minus) / 2e-6
    return gradient


def _gradient_errors(variant: str, X, y, triplets):
    """Worst absolute error for W and P on one fixed mini-batch."""
    rng = np.random.default_rng(0)
    W = rng.normal(0.0, 0.5, (X.shape[1], 3))
    P = np.eye(3) + rng.normal(0.0, 0.1, (3, 3))
    Wk = W + 0.05
    queue = rng.normal(0.0, 0.1, (2, 3))
    model = Contrastive(variant=variant, dim=3)
    frozen = W.copy()

    def loss_and_grads():
        if variant == "simsiam":
            loss, grad_W, grad_P = model._simsiam_grads(
                X, X, W, P, frozen)
            return loss, {"W": grad_W, "P": grad_P}
        return model._grads(X, X, y, W, P, Wk, queue, triplets)

    def objective():
        return loss_and_grads()[0]

    analytic = loss_and_grads()[1]
    error_W = float(np.max(np.abs(_finite_difference(objective, W) - analytic["W"])))
    error_P = 0.0
    if "P" in analytic:
        error_P = float(
            np.max(np.abs(_finite_difference(objective, P) - analytic["P"])))
    return error_W, error_P


def demo() -> None:
    print("== loss closed forms ==")
    zero = np.zeros((4, 3))
    loss, _ = _cross_entropy(zero @ zero.T, np.arange(4))
    print(f"  uniform InfoNCE loss {loss:.6f} (log 4 = {np.log(4):.6f})")
    assert abs(loss - np.log(4)) < 1e-9

    model = Contrastive(variant="nt_xent", dim=3)
    X_tiny = np.zeros((2, 2))
    loss, _ = model._nt_xent_grads(X_tiny, X_tiny, np.zeros((2, 3)))
    print(f"  uniform NT-Xent loss {loss:.6f} (log 3 = {np.log(3):.6f})")
    assert abs(loss - np.log(3)) < 1e-9

    Xg = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0],
                   [0.1, 0.9], [-1.0, 0.0], [-0.9, -0.1]])
    yg = np.array([0, 0, 1, 1, 2, 2])
    triplets = [(0, 1, 2), (2, 3, 4), (4, 5, 0)]
    identity = np.eye(2)
    loss, _ = Contrastive(variant="triplet", margin=2.5)._triplet_grads(
        Xg, yg, identity, triplets)
    print(f"  triplet loss on unit circle {loss:.4f}")
    assert loss > 0.0

    print("\n== gradient checks ==")
    for variant in VARIANTS:
        error_W, error_P = _gradient_errors(variant, Xg, yg, triplets)
        print(f"  {variant:8s} W {error_W:.1e}  P {error_P:.1e}")
        assert error_W < 1e-6
        assert error_P < 1e-6

    print("\n== training ==")
    X, y = _clusters()
    models = {}
    for variant in VARIANTS:
        learner = Contrastive(variant=variant, dim=4, epochs=120,
                              learning_rate=0.05, noise=0.15,
                              seed=0, margin=1.5).fit(X, y)
        models[variant] = learner
        first, last = learner.loss_[0], learner.loss_[-1]
        within, across = _alignment(learner, X, y)
        if variant == "moco":
            first_excess = first - np.log(len(X))
            last_excess = last - np.log(
                len(X) + min(len(X), learner.queue_size))
            assert last_excess < first_excess
        else:
            assert last < first
        if variant in ("byol", "simsiam"):
            assert within >= across
        else:
            assert within > across
        print(f"  {variant:8s} {first:.4f} -> {last:.4f}  "
              f"within {within:.3f}  across {across:.3f}")
        if variant == "moco":
            print(f"           excess {first_excess:+.4f} -> "
                  f"{last_excess:+.4f} over log K")

    print("\n== mechanisms ==")
    moco = models["moco"]
    assert moco.queue_.shape == (moco.queue_size, moco.dim)
    assert not np.allclose(moco.W_, moco.target_)
    print(f"  MoCo queue {moco.queue_.shape}, key encoder lags online")
    byol = models["byol"]
    assert not np.allclose(byol.W_, byol.target_)
    print("  BYOL target encoder lags online")
    simsiam = models["simsiam"]
    assert simsiam.target_ is None
    assert simsiam.P_ is not None
    print("  SimSiam shares one encoder and stops the target gradient")
    simclr = models["simclr"]
    assert simclr.P_ is not None
    print("  SimCLR keeps a projection head")

    print("\n== refusals ==")
    bad = [
        lambda: Contrastive(variant="nope"),
        lambda: Contrastive(dim=0),
        lambda: Contrastive(dim=2.5),
        lambda: Contrastive(temperature=0.0),
        lambda: Contrastive(margin=-1.0),
        lambda: Contrastive(momentum=1.0),
        lambda: Contrastive(queue_size=0),
        lambda: Contrastive(epochs=0),
        lambda: Contrastive(learning_rate=0.0),
        lambda: Contrastive(noise=-0.1),
        lambda: Contrastive(seed=-1),
        lambda: Contrastive().fit([]),
        lambda: Contrastive().fit([[1.0, 2.0]]),
        lambda: Contrastive().fit([["a", "b"]]),
        lambda: Contrastive().fit([[1.0, np.nan]]),
        lambda: Contrastive(variant="triplet").fit(X),
        lambda: Contrastive(variant="supcon").fit(X, y[:5]),
        lambda: Contrastive(variant="supcon").fit(
            X, np.array([0, 0, 1, 1, 2, 2] + [np.nan] * 12)),
        lambda: Contrastive(variant="triplet").fit(X, np.zeros(len(X))),
        lambda: Contrastive(variant="supcon").fit(X, np.arange(len(X))),
        lambda: Contrastive().transform(X),
        lambda: Contrastive().fit(X).transform([[1.0, 2.0, 3.0]]),
        lambda: Contrastive().fit(X).transform([["a", "b"]]),
    ]
    refused = 0
    for call in bad:
        try:
            call()
        except (ValueError, TypeError):
            refused += 1
    assert refused == len(bad)
    print(f"  {refused} of {len(bad)} malformed calls refused")

    print("\ncontrastive demo passed")


if __name__ == "__main__":
    demo()
