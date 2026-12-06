# Contrastive learning — agreement is the label

Labels are expensive. Contrastive learning manufactures supervision from the
data itself: take one example, apply two random transformations, and call the
results a positive pair. In the simplest form, every other example is a
negative. The encoder is trained so the positive pair lands close and the
negatives land far away. No class names are needed; the only label is "these
two views came from the same thing".

This atom implements eight objectives behind one `Contrastive` class. InfoNCE
is the N-way classification loss that started the modern wave. NT-Xent is the
symmetric \(2N\)-view version used by SimCLR. `simclr` adds a projection head.
MoCo replaces a large batch with a queue and a momentum key encoder. BYOL and
SimSiam remove negatives altogether and use a predictor plus a stop-gradient.
The triplet loss works from labelled anchors, positives and negatives. SupCon
uses every same-label example as a positive.

The demo checks the uniform closed forms, every analytic gradient against a
finite difference, the loss trajectory of all eight variants, the geometry of
the learned embeddings, the MoCo queue and the momentum targets, and 23
malformed calls. It is deterministic: the only randomness is a seeded
`numpy` generator.

## Intuition

A cat photographed from the left and from the right is still a cat. A crop of
its ear and a crop of its tail are the same cat. Contrastive learning turns
that observation into an objective: the two views should have similar
embeddings, and embeddings of different photographs should be dissimilar. The
augmentation pipeline defines which changes are irrelevant; the encoder learns
to quotient them out.

The loss is a quiz. A query embedding \(u_i\) is compared with a lineup of
keys. One key is its partner; the rest are negatives. The model must assign
the largest score to the partner. With a batch of \(N\) pairs, the lineup has
\(N\) entries, so the quiz is an \(N\)-way classification problem whose labels
are known by construction. The temperature \(\tau\) sets how sharply the
model must commit to the winner: a small \(\tau\) makes the softmax peaky and
focuses learning on the hardest negatives, while a large \(\tau\) spreads
attention over the whole lineup.

```text
x --aug--> x1 --f--> z1 --g--> u1
                    \
                     \  positive pair
                     /
x --aug--> x2 --f--> z2 --g--> u2

other rows of the batch -----------> negatives
```

Two details make the recipe work at scale. First, SimCLR applies the loss to a
projection \(g\), not directly to the encoder output \(f(x)\). The projection
can absorb augmentation-specific information — colour, blur, exact framing —
while the encoder output stays a more general representation. This is the
projection-head trick from SimCLR. Second, the number of negatives is a
resource. A larger batch gives a harder quiz, but batch size is limited by
memory. MoCo decouples the two by storing past keys in a queue; BYOL and
SimSiam avoid negatives entirely and must prevent collapse by other means.

The no-negative methods are the most surprising. If the loss only pulls two
views together, the encoder can map everything to one point and make the loss
zero. BYOL and SimSiam avoid that degenerate solution with an asymmetric
predictor and a stop-gradient: one branch is trained to predict the other, but
the target branch does not receive gradients. The predictor and the
stop-gradient break the symmetry that would let both branches collapse
together. The mechanism is not fully explained by theory, but it is robust
enough to be a standard baseline.

Labels change the positive set. In supervised contrastive learning, every
example with the same class is a positive, so the quiz has many correct
answers and the model learns class-level clusters rather than instance-level
ones. The triplet loss is the sparse version of the same idea: it names one
positive and one negative per anchor and enforces a margin between them.

## Variants

- **`infonce`** — two augmented views per example, the diagonal of the
  \(N\times N\) score matrix as the positive, and all off-diagonal entries as
  negatives. The loss is an \(N\)-way cross-entropy; both views contribute
  gradient. This is the cleanest objective to read and the one that maps
  directly to equation (2).
- **`nt_xent`** — stack the two views into a \(2N\times 2N\) matrix, remove the
  diagonal, and treat the paired view as the positive. Every view is a query,
  so the loss has \(2N\) terms and each row sees \(2N-1\) finite logits. This
  is the loss SimCLR uses.
- **`simclr`** — NT-Xent on a linear projection head \(h = (xW)P\), with the
  loss computed on the normalised projection. The encoder output \(xW\) is
  what `transform` returns. The paper's head is an MLP with a ReLU; the linear
  head here keeps the gradient check exact and still demonstrates the role of
  the head.
- **`moco`** — a query encoder and a momentum key encoder. Keys from the
  current batch and a queue of past keys form the lineup; only the query
  encoder receives gradients. The queue lets the number of negatives exceed
  the batch size, and the momentum encoder keeps the keys consistent enough to
  be useful.
- **`byol`** — an online encoder with a predictor, and a momentum target
  encoder with no predictor. The online branch predicts the target branch's
  normalised output, in both directions. There are no negatives; the
  stop-gradient and the predictor are what keep the two branches from
  collapsing together.
- **`simsiam`** — one shared encoder and one predictor. Each view's predictor
  output is matched to the other view's stop-gradient embedding with a
  negative cosine loss. No momentum encoder and no negatives; the
  stop-gradient supplies the asymmetry that the momentum target provides in
  BYOL.
- **`triplet`** — labelled anchors, one positive and one negative per anchor.
  The loss is zero once the negative is farther than the positive by the
  margin, so only active triplets contribute. This is the metric-learning
  objective behind FaceNet and many retrieval systems.
- **`supcon`** — every other same-label example is a positive for each anchor;
  every other example contributes to the denominator of the softmax, and the
  same-label ones appear there too. The per-anchor loss averages over its
  positives, then the anchors are averaged. With one positive per anchor it
  reduces to InfoNCE.

A rough decision guide:

- large batch, no labels, simple pipeline: `infonce`, `nt_xent` or `simclr`;
- small batch or a memory limit: `moco` with a queue;
- no negatives at all: `byol` or `simsiam`;
- labels available: `supcon`, or `triplet` for explicit metric constraints;
- you want to study the effect of a projection head: `simclr`.

## Derivation

### Notation and the linear encoder

Let \(x\in R^d\) be an input row, \(W\in R^{d\times k}\) the encoder, and
\(f(x)=xW\) the embedding before normalisation. Write

$$
u = \frac{f(x)}{\lVert f(x)\rVert}
\qquad (1)$$

for the unit vector used in the loss. Real systems use a deep network for
\(f\); a linear map keeps every gradient in this atom checkable by hand, and
the chain rule through a deep network is the same once the last layer's
gradient is known. The code stores the \(n\) embeddings as rows of a matrix,
so \(Z = XW\) and \(U\) is the row-normalised version of \(Z\).

### InfoNCE

Take a batch of \(N\) pairs \((x_i,x_i^{+})\). Let \(u_i=f(x_i)\) and
\(v_i=f(x_i^{+})\), both normalised. The score of query \(i\) against key
\(j\) is \(s_{ij}=u_i^\top v_j/\tau\), and the loss is the negative log
likelihood of the positive key:

$$
L_{\mathrm{InfoNCE}}
= -\frac{1}{N}\sum_{i=1}^{N}
\log \frac{\exp(u_i^\top v_i/\tau)}
{\sum_{j=1}^{N}\exp(u_i^\top v_j/\tau)}.
\qquad (2)$$

The denominator is a softmax over the batch. The positive is included in the
sum, so the loss for a row goes to zero only as the positive score dominates
every other score. If all scores are equal, every row has probability \(1/N\)
on its positive and the loss is \(\log N\). The demo checks this: four
identical zero embeddings give \(1.386294=\log 4\).

Let \(p_{ij}\) be the softmax probability of key \(j\) for query \(i\). The
gradient with respect to the logits is the usual cross-entropy gradient:

$$
\frac{\partial L}{\partial s_{ij}}
= \frac{1}{N}\left(p_{ij} - \mathbf{1}[i=j]\right).
\qquad (3)$$

The positive logit is pushed up by \(1-p_{ii}\), and every negative logit is
pushed down by its probability. The probabilities sum to one, so the total
push on a row is zero: the loss only changes the relative scores.

The embeddings are normalised, so the gradient must pass through the
normalisation. For \(u=z/\lVert z\rVert\) and \(g=\partial L/\partial u\),

$$
\frac{\partial L}{\partial z}
= \frac{1}{\lVert z\rVert}
\left(g - u\,(u^\top g)\right).
\qquad (4)$$

The term \(u(u^\top g)\) removes the radial component of the gradient; only
changes in direction matter. The code calls this `_unnormalize`. A zero row
has no direction, so both normalisation and its backward pass return zero
rather than dividing by zero.

For InfoNCE the same \(W\) produces both the queries and the keys, so the
gradient has two paths. With \(d_{ij}=\partial L/\partial s_{ij}\),

$$
\frac{\partial L}{\partial u_i}
= \frac{1}{\tau}\sum_{j=1}^{N} d_{ij}\,v_j,
\qquad
\frac{\partial L}{\partial v_j}
= \frac{1}{\tau}\sum_{i=1}^{N} d_{ij}\,u_i.
\qquad (5)$$

The code computes both and adds their contributions to \(W\). Dropping the
second path would update \(W\) only through the query side: the loss would
still be valid, but it would be a stop-gradient on the keys and the two views
would receive different treatment.

### NT-Xent and the projection head

NT-Xent stacks the two views of each example into a single set
\(u_1,\ldots,u_{2N}\), where \(u_{N+i}\) is the second view of example \(i\).
The positive of view \(i\) is its partner \(p(i)\), and every other view is a
negative:

$$
L_{\mathrm{NTXent}}
= -\frac{1}{2N}\sum_{i=1}^{2N}
\log \frac{\exp(u_i^\top u_{p(i)}/\tau)}
{\sum_{k\ne i}\exp(u_i^\top u_k/\tau)}.
\qquad (6)$$

Each row has \(2N-1\) finite logits after the diagonal is removed, so the
uniform loss is \(\log(2N-1)\). The demo uses two examples, hence four views
and \(\log 3=1.098612\). The \(2N\) terms make the loss symmetric by
construction: every view is a query once and a key \(2N-1\) times. The
`infonce` variant computes \(N\) rows but backpropagates through both sides;
the two objectives share the same ingredients, but NT-Xent adds the
cross-view negatives and uses every view as a query. The \(2N\)-view form is
the one that matches SimCLR's implementation.

For the projection head, let \(h=(xW)P\) and \(u=h/\lVert h\rVert\). With
\(g_h=\partial L/\partial h\),

$$
\frac{\partial L}{\partial P} = (XW)^\top g_h,
\qquad
\frac{\partial L}{\partial (XW)} = g_h P^\top.
\qquad (7)$$

The head receives a gradient from every view, and the encoder receives the
head's gradient projected back through \(P^\top\). The paper's head is a
two-layer MLP with a ReLU; here \(P\) is a single linear map. A linear head
cannot remove a nonlinear augmentation factor, but it still learns a rotation
and scale that the loss prefers, and it keeps the finite-difference check
exact.

The gradient through the \(2N\times 2N\) logits also needs care because the
matrix is symmetric. If \(s_{ij}=u_i^\top u_j/\tau\) and
\(d_{ij}=\partial L/\partial s_{ij}\), then

$$
\frac{\partial L}{\partial u_i}
= \frac{1}{\tau}\sum_{j\ne i}(d_{ij}+d_{ji})\,u_j.
\qquad (8)$$

The code forms `dlogits + dlogits.T` before multiplying by \(U\). The
diagonal is set to \(-\infty\) so the softmax never assigns probability to a
view matching itself.

### MoCo: momentum and a queue

MoCo keeps two encoders. The query encoder \(f_q\) is trained by the loss; the
key encoder \(f_k\) is a slow copy:

$$
\theta_k \leftarrow m\,\theta_k + (1-m)\,\theta_q,
\qquad (9)$$

where \(m\in[0,1)\) is the momentum. With \(m=0.9\), the key encoder has an
effective memory of about \(1/(1-m)=10\) updates: it follows the query
encoder but not its step-to-step noise. The keys are therefore more stable
than the queries, which is what makes a queue of past keys usable.

The lineup contains the \(N\) current keys and \(K\) queue keys. With queue
keys \(r_1,\ldots,r_K\),

$$
L_{\mathrm{MoCo}}
= -\frac{1}{N}\sum_{i=1}^{N}
\log \frac{\exp(q_i^\top k_i/\tau)}
{\sum_{j=1}^{N}\exp(q_i^\top k_j/\tau)
+ \sum_{j=1}^{K}\exp(q_i^\top r_j/\tau)}.
\qquad (10)$$

Only \(q_i\) receives gradients. The keys \(k_j\) come from the momentum
encoder and the queue entries are constants, so the key side is a
stop-gradient. The queue is updated after the loss with the current keys and
truncated to \(K\) entries. This is why MoCo can use a large number of
negatives with a small batch: the queue is a memory of past keys, not a
larger batch.

There is a bias in the queue: older keys come from an older encoder, so they
are not distributed exactly like current keys. The momentum encoder reduces
the mismatch, and the queue length trades fresh negatives against stale ones.
In the demo the batch is the whole dataset, so the queue contains recent keys
of the same examples rather than new ones. The raw loss rises when the queue
fills because the number of classes grows from \(N\) to \(N+K\); the demo
therefore subtracts the matching uniform baseline, \(\log N\) before the queue
fills and \(\log(N+K)\) afterwards, so the reported excess is comparable
across the two regimes.

### BYOL and SimSiam: bootstrap without negatives

BYOL uses an online encoder \(f\), a predictor \(g\), and a target encoder
\(\bar f\) updated by momentum. For two views \(x_1,x_2\),

$$
L_{\mathrm{BYOL}}
= \frac{1}{2}\left(
\left\lVert \bar p_1 - \bar v_2 \right\rVert^2
+ \left\lVert \bar p_2 - \bar v_1 \right\rVert^2
\right),
\qquad (11)$$

where \(p_i=g(f(x_i))\), \(v_i=\bar f(x_i)\), and a bar denotes
normalisation. The target side \(v_i\) is stop-gradient: no derivative flows
into \(\bar f\) through the loss, only through the momentum update. The
predictor is applied only to the online branch. The predictor and the
stop-gradient break the symmetry that would otherwise let both branches move
together towards a constant; they do not make collapse impossible, but they
make it much less likely in practice.

SimSiam removes the momentum encoder and uses the same encoder for both
branches, with a predictor on each side and a stop-gradient on the target:

$$
L_{\mathrm{SimSiam}}
= -\frac{1}{2}\left(
\frac{p_1^\top u_2}{\lVert p_1\rVert\,\lVert u_2\rVert}
+ \frac{p_2^\top u_1}{\lVert p_2\rVert\,\lVert u_1\rVert}
\right),
\qquad (12)$$

where \(p_i=g(f(x_i))\) and \(u_i=f(x_i)\). The negative cosine is bounded
below by \(-1\); the demo starts near \(-0.98\) and improves only slightly
because the synthetic clusters are already easy. The important check is that
the gradient through the target branch is absent. The code makes that
explicit with a `Wt` argument used only by the finite-difference check: the
check freezes the target copy while perturbing the online weights, which is
exactly the stop-gradient semantics.

Why do these methods not collapse? A complete answer is still an open
question. The safe engineering statement is that the predictor, the
stop-gradient and (for BYOL) the momentum target are all necessary in
practice; removing any one of them makes collapse much more likely. The demo
monitors the within-class and between-class cosine similarities, not just the
loss, because a collapsed encoder can have a small loss and a useless
representation.

### Triplet loss

A triplet is \((a,p,n)\): an anchor, a positive of the same class, and a
negative of a different class. With unit embeddings and squared Euclidean
distances,

$$
L_{\mathrm{triplet}}
= \frac{1}{T}\sum_{t=1}^{T}
\max\left(0,\,
\lVert u_{a_t}-u_{p_t}\rVert^2
- \lVert u_{a_t}-u_{n_t}\rVert^2
+ \mu
\right),
\qquad (13)$$

where \(\mu\) is the margin. The bracket is active when the negative is not
at least \(\mu\) farther than the positive. For an active triplet,

$$
\frac{\partial \ell}{\partial u_a}
= 2(u_a-u_p) - 2(u_a-u_n),
\quad
\frac{\partial \ell}{\partial u_p} = -2(u_a-u_p),
\quad
\frac{\partial \ell}{\partial u_n} = 2(u_a-u_n).
\qquad (14)$$

Inactive triplets contribute nothing. The code accumulates these gradients
over the sampled triplets, divides by the number of triplets, and then
backpropagates through normalisation with equation (4). Squared distance on
the unit sphere is \(2-2\cos\), a monotone function of cosine, so ranking by
squared distance and ranking by cosine give the same order. The margin is on
the squared scale; a margin of \(\mu\) corresponds to a cosine gap of
\(\mu/2\).

### Supervised contrastive loss

SupCon uses the label to define a positive set \(P(i)=\{j\ne i: y_j=y_i\}\).
For each anchor with at least one positive,

$$
L_{\mathrm{SupCon}}
= -\frac{1}{N}\sum_{i=1}^{N}
\frac{1}{\lvert P(i)\rvert}
\sum_{p\in P(i)}
\log \frac{\exp(u_i^\top u_p/\tau)}
{\sum_{k\ne i}\exp(u_i^\top u_k/\tau)}.
\qquad (15)$$

The denominator still contains every other example, including same-label
ones. The inner average is important: an anchor with ten positives should not
dominate an anchor with one. The code skips anchors with no positives and
divides by the number of anchors that contributed, which is the same
normalisation when every class has at least two members.

With \(d_{ij}=\partial L/\partial s_{ij}\) and \(p_{ij}\) the softmax over
\(k\ne i\),

$$
d_{ij}
= \frac{1}{N}\left(
p_{ij} - \frac{1}{\lvert P(i)\rvert}\mathbf{1}[j\in P(i)]
\right).
\qquad (16)$$

This is the cross-entropy gradient with the one-hot target replaced by the
uniform distribution over the positive set. The code builds it row by row,
then symmetrises with `dlogits + dlogits.T` exactly as in NT-Xent. Setting
\(\lvert P(i)\rvert=1\) recovers InfoNCE; letting the positive set grow to the
whole class turns the instance-level quiz into a class-level one.

## Code walkthrough

### Normalisation and cross-entropy

The normalisation helpers implement equation (1) and equation (4), and
`_cross_entropy` implements equation (3):

```python
def _normalize(z: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero."""
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, norm, out=np.zeros_like(z), where=norm > 0.0)


def _unnormalize(z: np.ndarray, u: np.ndarray, grad_u: np.ndarray) -> np.ndarray:
    """Backpropagate through row-wise L2 normalisation."""
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    tangent = grad_u - u * np.sum(grad_u * u, axis=1, keepdims=True)
    return np.divide(tangent, norm, out=np.zeros_like(z), where=norm > 0.0)
```

`where=norm > 0.0` is not cosmetic: an all-zero row has no direction, and
dividing by its norm would produce `nan`. Returning zero is the correct
subgradient for that degenerate case and keeps the rest of the batch usable.
The tangent projection `grad_u - u * (grad_u * u).sum(axis=1)` is equation
(4); the division by the norm is the first factor.

```python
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
```

The row maximum is subtracted before exponentiation. Softmax is invariant to
a constant shift per row, so this changes nothing mathematically but prevents
overflow when a logit is large. The `1e-12` inside the logarithm only guards
against a probability that underflows to zero; it makes the reported uniform
loss a few \(10^{-12}\) below \(\log N\), which is why the demo's tolerance is
\(10^{-9}\), not \(10^{-12}\). The gradient is equation (3): copy the
probabilities, subtract one at the target, divide by the number of rows.

### InfoNCE

```python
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
```

The score matrix is `q @ k.T`, so row \(i\) compares query \(i\) with every
key. `np.arange(len(q))` makes the diagonal the target: key \(i\) is the
positive for query \(i\). The two gradient lines are equation (5). Note that
`dk` uses `dlogits.T`: the same loss term is a positive when key \(j\) is
paired with query \(j\), and a negative in every other row, and the transpose
collects all those contributions. The final `grad_W` has one term for each
view, because both views are produced by the same \(W\).

### NT-Xent and the projection head

```python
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
```

The stack `np.vstack([u1, u2])` is the \(2N\)-view set; `targets` adds \(N\)
modulo \(2N\), so view \(i\) in the first half points at view \(i+N\) in the
second half, and vice versa. `np.fill_diagonal(logits, -np.inf)` removes the
self-score before the softmax. The gradient `du` is equation (8); the
`dlogits + dlogits.T` is the symmetry correction, and the split at `len(u1)`
separates the two halves before the normalisation backward pass. When `P` is
present, `grad_P` is equation (7) and `grad_W` applies the head's transpose
before the encoder's transpose.

The two branches of the `if P is None` return different tuples: two values
without a head and three with one. `_grads` unpacks accordingly. Keeping the
no-head path separate avoids a dummy identity matrix and makes the `nt_xent`
variant's parameter count explicit.

### MoCo

```python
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
```

The query uses `W`; the keys use `Wk`, the momentum copy. `keys` is the
current batch's keys followed by the queue, so the positive for query \(i\)
is still at column \(i\). Only `dq` is computed: there is no `dk` term because
the key side is stop-gradient. The function returns `k` so `fit` can push the
current keys into the queue after the update. The queue is never allowed to
grow past `queue_size`; `np.vstack([keys, queue])[:self.queue_size]` keeps the
most recent entries.

The momentum update happens in `fit`, after the query weights have moved:

```python
            if self.variant in ("moco", "byol"):
                Wk = self.momentum * Wk + (1.0 - self.momentum) * W
```

This is equation (9). Updating `Wk` after `W` means the target used in the
next step is a convex combination of the previous target and the new online
weights. Updating it before the loss would use a target that already contains
the current step's information, which weakens the asymmetry.

### BYOL and SimSiam

```python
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
```

Both directions are present: the first term predicts `v2` from `u1`, the
second predicts `v1` from `u2`. The targets `v1` and `v2` come from `Wt` and
never appear in `grad_W`, which is the stop-gradient. The factor `0.5`
cancels the `2` from differentiating a square, so `dp1` has no `2` in the
numerator. `p1.size` is \(Nk\), the number of scalar entries in the batch, so
the mean is differentiated correctly. The two `_unnormalize` calls around
`a1`/`a2` handle the predictor's normalisation; the two around `z1`/`z2`
handle the encoder's.

```python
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
```

When `Wt` is `None`, the target is `W` itself, which is what training uses.
The finite-difference check passes a frozen copy instead, so perturbing `W`
does not move the target; without that, the numerical gradient would include
the target's dependence on the perturbation and would not match the
stop-gradient gradient. This is the only place where the check needs a
variant-specific hook, and it is a useful reminder that "stop-gradient" is a
statement about which arguments are differentiated, not a separate loss.

### Triplet loss

```python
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
```

The `if value > 0.0` is the hinge: an easy triplet contributes neither loss
nor gradient. The three `grad_u` lines are equation (14), with the anchor
receiving both the positive and the negative terms. Dividing by
`len(triplets)` after the loop matches the \(1/T\) in equation (13). The
final `_unnormalize` turns the gradient with respect to the unit vectors into
a gradient with respect to the unnormalised embeddings.

The anchor gradient has an intuitive reading: it points away from the
positive and towards the negative, while the positive is pulled towards the
anchor and the negative is pushed away. If the negative is already far enough
away, all three updates vanish. This is why triplet training stalls on easy
data and why hard-negative mining is part of every practical triplet system.

### SupCon

```python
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
```

Each row is a separate softmax over the other examples. The positive set is
computed from the labels, and an anchor with no positive is skipped. The loss
uses `row[positives] - shift - log(exp.sum())`, which is the log-softmax of
the positives, averaged over the set. The gradient row starts as the softmax
probabilities and subtracts \(1/\lvert P(i)\rvert\) at each positive, which is
equation (16). After the loop, both the loss and the gradient are divided by
`count`, the number of contributing anchors. The symmetrisation
`dlogits + dlogits.T` is the same one used by NT-Xent.

The explicit loop is slower than a vectorised mask, but it keeps the
per-anchor normalisation visible. A vectorised version would build a
same-label mask, multiply by the softmax, and divide by the row's positive
count; the arithmetic is identical.

### The training loop

```python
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
```

The order matters. The augmented views are drawn first, so the two views are
independent noise around the same example. The loss and gradients use the
current `W`, `Wk` and queue. The online weights move, then the momentum
target follows, then the queue absorbs the current keys. The queue update is
after the loss, so the positive keys used in the loss are not also in the
queue. `P` is updated only when the variant's gradient dictionary contains
it; the variants without a head never apply a meaningless update to it.

Every variant is full-batch gradient descent. That makes the demo's arithmetic
easy to follow, but it also means the batch size cannot be varied
independently of the dataset. The MoCo queue is the one place where the
number of negatives is larger than the batch; the demo explains the resulting
change in loss scale rather than hiding it.

### What the demo checks

The closed-form block pins the uniform losses and the triplet value on a
hand-built unit circle:

```text
== loss closed forms ==
  uniform InfoNCE loss 1.386294 (log 4 = 1.386294)
  uniform NT-Xent loss 1.098612 (log 3 = 1.098612)
  triplet loss on unit circle 0.3415
```

The gradient block perturbs every entry of \(W\) and, where present, \(P\),
with a central difference of step \(10^{-6}\):

```text
== gradient checks ==
  infonce  W 2.7e-10  P 0.0e+00
  nt_xent  W 1.8e-10  P 0.0e+00
  simclr   W 3.6e-10  P 4.9e-10
  moco     W 1.9e-10  P 0.0e+00
  byol     W 7.0e-12  P 4.8e-12
  simsiam  W 5.3e-11  P 1.0e-10
  triplet  W 0.0e+00  P 0.0e+00
  supcon   W 4.6e-11  P 0.0e+00
```

The errors are all below \(10^{-9}\), well inside the \(10^{-6}\) assertion.
The training block learns on three Gaussian clusters with six points each:

```text
== training ==
  infonce  1.8635 -> 1.8139  within 0.997  across -0.473
  nt_xent  2.4651 -> 2.4262  within 0.997  across -0.476
  simclr   2.4545 -> 2.4241  within 0.997  across -0.470
  moco     1.8635 -> 2.1479  within 0.996  across -0.457
           excess -1.0268 -> -1.1102 over log K
  byol     0.0091 -> 0.0076  within 0.997  across -0.419
  simsiam  -0.9818 -> -0.9881  within 0.997  across -0.475
  triplet  0.1898 -> 0.0000  within 0.997  across -0.482
  supcon   1.6973 -> 1.6120  within 0.997  across -0.493
```

"Within" is the mean cosine similarity of pairs from the same cluster;
"across" is the mean over pairs from different clusters. A useful encoder
makes the first number close to one and the second close to minus one. The
demo asserts both directions for every variant. The MoCo excess subtracts the
uniform baseline: \(\log N\) on the first epoch, \(\log(N+K)\) once the queue
is full. It falls even though the raw loss rises.

The mechanism block confirms the state that distinguishes the variants:

```text
== mechanisms ==
  MoCo queue (8, 4), key encoder lags online
  BYOL target encoder lags online
  SimSiam shares one encoder and stops the target gradient
  SimCLR keeps a projection head
```

Finally, 23 malformed calls are refused: unknown variants, non-positive
dimensions, temperatures, queue sizes, epoch counts and learning rates,
negative margins and noise, negative seeds, momentum outside \([0,1)\),
empty or non-finite matrices, too few samples, missing or non-finite labels,
singleton classes, and transforms before fitting. The refusal count is part
of the contract: an invalid input should fail at the boundary, not produce a
silently wrong embedding.

## Complexity

Let \(n\) be the number of examples, \(d\) the input dimension, \(k\) the
embedding dimension, \(E\) the number of epochs, \(K\) the queue size and
\(T\) the number of triplets. The encoder costs \(O(ndk)\) per forward pass;
the backward pass is the same order.

- `infonce`: an \(n\times n\) score matrix, \(O(n^2k)\) time and \(O(n^2)\)
  memory per step, plus \(O(ndk)\) for the encoder.
- `nt_xent`: a \(2n\times 2n\) matrix, \(O(n^2k)\) time and \(O(n^2)\)
  memory; the constant is four times the InfoNCE matrix at the same \(n\).
- `simclr`: the same \(2n\times 2n\) loss plus an \(O(nk^2)\) projection and
  its backward pass.
- `moco`: an \(n\times(n+K)\) matrix, \(O(n(n+K)k)\) time and
  \(O(n(n+K))\) memory, plus \(O(Kk)\) for the queue and the momentum
  encoder's forward pass.
- `byol`: two predictor passes of size \(n\times k\), \(O(nk^2)\), plus the
  encoder and target encoder; no score matrix.
- `simsiam`: the same predictor cost, with one encoder and no momentum copy.
- `triplet`: \(T\) distance evaluations, \(O(Tk)\), plus the encoder; the
  demo samples one triplet per anchor, so \(T=n\).
- `supcon`: an \(n\times n\) matrix and a per-anchor softmax,
  \(O(n^2k)\) time and \(O(n^2)\) memory.

The training demo uses \(n=18\), \(d=2\), \(k=4\) and \(E=120\). InfoNCE forms
324 logits per epoch, NT-Xent and SimCLR form 1296, MoCo forms 324 before the
queue fills and 468 afterwards, and SupCon forms 324. The gradient check runs
at \(k=3\): it perturbs the \(dk=6\) entries of \(W\) for each variant and the
\(k^2=9\) entries of \(P\) for the three head variants, with two loss
evaluations per entry. That is a few hundred full-batch evaluations, which is
why the check is done once before training rather than every epoch. The
training loop itself is 120 steps per variant, 960 steps in total.

The dominant cost in real systems is the score matrix. Doubling the batch
quadruples the \(n\times n\) memory, which is why large-batch contrastive
training is a memory problem before it is a compute problem. MoCo's queue
trades memory \(O(Kk)\) for negatives without the \(2n\times 2n\) term, and it
lets \(K\) grow independently of the batch; BYOL and SimSiam avoid the matrix
entirely but pay for a predictor and, in BYOL's case, a second encoder.

## Failure modes

**Collapse.** The encoder maps every input to the same direction. The loss can
be near its minimum while the representation carries no information. This is
the defining failure of no-negative methods, but it can happen to any
objective if the positives dominate. The diagnostic is the embedding
covariance: if it has one dominant eigenvalue, or if all its eigenvalues are
near zero, the encoder has collapsed. The demo's within/across similarity
check would catch a complete collapse; a partial collapse needs a rank or
variance audit.

**False negatives.** Two photographs of the same class but different
instances are pushed apart because the objective treats them as negatives.
This is not a bug in the implementation; it is a mismatch between the
instance-level label and the downstream class label. SupCon fixes it when
labels exist. Without labels, expect the representation to preserve
instance-specific detail and use a linear probe or kNN to measure what
survives.

**Augmentation leakage.** If the augmentation is too weak, the two views are
nearly identical and the encoder can solve the quiz with a shortcut such as a
colour histogram. If it is too strong, the positive pair may no longer share
the label — a heavy crop can remove the object entirely. The augmentation
pipeline is part of the model, and it needs the same validation as the
encoder.

**Temperature.** A small \(\tau\) makes the softmax peaky. The gradient on
the hardest negatives grows, which can improve discrimination but also makes
training sensitive to label noise and outliers. A large \(\tau\) flattens the
distribution and weakens the signal. The usual range is \(0.05\) to \(0.5\);
the demo uses \(0.2\). Temperature is not a free hyperparameter: it changes
the effective number of negatives that contribute.

**Batch size and queue staleness.** In-batch negatives are limited by the
batch. A queue increases their number but introduces keys from older
encoders. If the encoder changes quickly, the stale keys are not representative
and the query/key distributions drift. Momentum \(m\) controls the drift; a
value too close to one makes the keys unresponsive, a value too close to zero
makes the queue noisy. In the full-batch demo the queue is index-aligned with
the current examples, so the raw loss rises when the queue fills; the excess
over the matching \(\log\) baseline is the comparable quantity.

**Stop-gradient mistakes.** If the target branch of BYOL or SimSiam receives
gradients, the predictor is trained to match a moving copy of itself and the
asymmetry disappears. The finite-difference check in the demo is sensitive to
this: for SimSiam it freezes the target copy while perturbing the online
weights. A framework implementation that forgets to detach the target, or a
hand-written one that differentiates through the target array, will often
look fine for a few epochs and then collapse.

**Easy triplets and margin choice.** A triplet whose negative is already
outside the margin contributes zero gradient. On a clean, well-separated
dataset the loss can reach zero before the representation is useful. Hard
negative mining, a larger margin, or a different sampling scheme restores the
signal. The margin is on squared distances here; a squared-distance margin of
\(\mu\) is a cosine margin of \(\mu/2\), not \(\mu\).

**Class imbalance in SupCon.** Each anchor contributes equally, but a class
with many examples contributes many anchors and many positive pairs. The
per-anchor average over positives prevents a large positive set from
dominating a single anchor, but it does not rebalance the classes. For skewed
labels, monitor per-class recall rather than the average loss.

**Numerical degeneracies.** A zero embedding row has no direction; the code
returns zero for its normalisation and its backward pass rather than `nan`.
A logit of \(-\infty\) on the diagonal is handled by subtracting the row
maximum, but a row with no finite entries would produce `nan`. The code's
batch-size checks and the diagonal structure keep that case out of reach.
The `1e-12` in the logarithm is a guard, not a modelling choice.

## Applications

**Vision.** SimCLR, MoCo, BYOL and SimSiam are standard self-supervised
pretraining methods for images. The learned encoder is fine-tuned or linearly
probed on detection, segmentation and classification. SupCon is a strong
supervised alternative when labels are available; it often beats plain
cross-entropy on transfer and on long-tailed data.

**Sentence embeddings.** SimCSE uses dropout as the augmentation: two forward
passes of the same sentence with different dropout masks form the positive
pair. The later `sentence_embeddings` atom builds on that idea with pooling
and whitening. Contrastive sentence models are the backbone of modern
semantic search and retrieval-augmented generation.

**Speech and audio.** wav2vec 2.0 and this chapter's `cpc` atom use
contrastive prediction over time: the representation at one step should
predict future latents and distinguish them from distractors. The same queue
and temperature machinery appears, with a sequence instead of a batch as the
source of negatives.

**Multimodal learning.** CLIP treats an image and its caption as a positive
pair and every other image-caption pair in the batch as a negative. The loss
is a symmetric version of equation (2), with one encoder per modality. The
resulting embedding space supports zero-shot classification and retrieval.

**Retrieval and metric learning.** Triplet loss and its variants power face
recognition, person re-identification, product search and code search. The
key engineering choices are the sampling strategy and the margin; the
embedding dimension is usually small enough that an approximate nearest
neighbour index can serve queries.

**Recommenders and graphs.** Contrastive objectives regularise user and item
embeddings by contrasting a node with augmented views of itself (edge
dropout, feature masking). The negatives can be other nodes or other views.
The same collapse and false-negative issues apply, and the graph structure
adds a new source of leakage: two views that share an edge are not
independent.

## References

1. van den Oord, A., Li, Y., and Vinyals, O. *Representation Learning with
   Contrastive Predictive Coding.* arXiv:1807.03748, 2018. Introduces InfoNCE
   and the queue-free predictive view of contrastive learning.
2. Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. *A Simple Framework
   for Contrastive Learning of Visual Representations.* ICML, 2020. SimCLR:
   NT-Xent, the projection head and the large-batch recipe.
3. He, K., Fan, H., Wu, Y., Xie, S., and Girshick, R. *Momentum Contrast for
   Unsupervised Visual Representation Learning.* CVPR, 2020. MoCo's momentum
   encoder and queue.
4. Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P. H., Buchatskaya,
   E., Doersch, C., Avila Pires, B., Guo, Z. D., Gheshlaghi Azar, M., Piot, B.,
   Kavukcuoglu, K., Munos, R., and Valko, M. *Bootstrap Your Own Latent: A New
   Approach to Self-Supervised Learning.* NeurIPS, 2020. BYOL.
5. Chen, X. and He, K. *Exploring Simple Siamese Representation Learning.*
   CVPR, 2021. SimSiam and the stop-gradient ablation.
6. Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P.,
   Maschinot, A., Liu, C., and Krishnan, D. *Supervised Contrastive Learning.*
   NeurIPS, 2020. SupCon.
7. Schroff, F., Kalenichenko, D., and Philbin, J. *FaceNet: A Unified
   Embedding for Face Recognition and Clustering.* CVPR, 2015. The triplet
   loss at scale.
8. Wang, T. and Isola, P. *Understanding Contrastive Representation Learning
   through Alignment and Uniformity on the Hypersphere.* ICML, 2020. The
   alignment/uniformity decomposition that explains why both terms matter.
9. Arora, S., Khandeparkar, H., Khodak, M., Plevrakis, O., and Saunshi, N.
   *A Theoretical Analysis of Contrastive Unsupervised Representation
   Learning.* ICML, 2019. A latent-class model for when contrastive learning
   recovers useful features.
10. Robinson, J., Ching, S., Sra, S., and Jegelka, S. *Contrastive Learning
    with Hard Negative Samples.* ICLR, 2021. Why the hardest negatives are not
    always the best ones, and how to reweight them.
11. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S.,
    Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., and Sutskever,
    I. *Learning Transferable Visual Models From Natural Language
    Supervision.* ICML, 2021. CLIP and the image-text instantiation of
    InfoNCE.
12. Gao, T., Yao, X., and Chen, D. *SimCSE: Simple Contrastive Learning of
    Sentence Embeddings.* EMNLP, 2021. Dropout as augmentation for sentence
    embeddings.
