# Sequential recommenders — order is the signal

A sequential recommender predicts the next item from the order of the items
before it. Two users with the same set of interactions are different if one
bought the lens first and the other bought the body first. The signal is in
the transition, not only in the co-occurrence.

This atom implements four encoders behind one interface: SASRec's causal
transformer, GRU4Rec's gated recurrence, BERT4Rec's bidirectional transformer
with a mask query, and Caser's horizontal and vertical convolutions. All four
share the item embedding and, except Caser, the softmax head; they differ only
in the encoder. Training is full-batch Adam with hand-written backpropagation
for every path. The demo uses 240 training and 60 test sequences of eight items
from cycles of step one, two or three modulo 12. All four reach 1.000 next-item
accuracy against a 0.113 majority baseline. Shuffling the seven-item prefix
while holding the target fixed drops SASRec, GRU4Rec and Caser to 0.250, 0.267
and 0.233; BERT4Rec keeps 0.683 because the set of prefix items plus the
position slots narrows the answer enough for many rows. All 30 malformed calls
are refused, and the same seed reproduces the same scores.

## Intuition

A matrix factorisation model reads the user's history as a bag. It knows that
the user likes science fiction, not that the last three items were the first
three of a series. A sequential model adds a second assumption: the next item
is a function of the ordered prefix. That function can be a Markov chain, a
recurrent state, a convolutional detector of local patterns, or an attention
layer that chooses which earlier items matter.

The four encoders are four answers to the same question: how do you compress a
prefix into a vector that scores the next item? A GRU compresses it
left-to-right into a fixed-size state and forgets through its gates. A causal
transformer keeps every position and lets the last position attend to all
earlier ones, so the representation is built at query time rather than carried
forward. A bidirectional transformer can use both sides of a masked position
during training, which is a different objective: reconstruct the masked item
rather than predict only the future. A convolutional model detects local
n-grams at several widths and pools them, which is a strong prior for short
sessions.

The shared output layer is what makes the comparison fair. Every encoder emits
a vector in the same $d$-dimensional space, and the logits are the dot
product with the item embeddings plus a bias. The encoders differ in how they
build that vector, not in how they score. A full softmax over the catalogue
turns the logits into a probability for each item, and cross-entropy pulls the
target logit above the rest.

The demo's data makes the order do real work. Each sequence is an arithmetic
progression modulo 12 with a step of one, two or three. The next item is
determined by the step and the last item, and the step is visible in the
differences. A causal model must learn to read those differences; a bag model
cannot. Shuffling the prefix removes the differences while keeping the set, so
the causal models fall towards chance and BERT4Rec, which sees the set through
bidirectional attention, retains more. That gap is the point of the atom.

## Variants

| variant | encoder | context | query | training signal |
|:--|:--|:--|:--|:--|
| `sasrec` | causal self-attention | left | last position | next item |
| `gru4rec` | GRU | left | final hidden | next item |
| `bert4rec` | bidirectional self-attention | both | appended mask | masked items |
| `caser` | horizontal and vertical CNN | local | pooled features | next item |

- **`sasrec`** — the default for medium-length sequences. Every position is
  projected to a query, key and value; the last position attends only to
  positions at or before it. The causal mask is what preserves the arrow of
  time. Attention is parallel over positions, so training is faster than a
  recurrence on long sequences, but the cost is quadratic in the prefix
  length. The implementation uses one block, post-layer normalisation and a
  ReLU feed-forward network; the paper stacks blocks and adds dropout.

- **`gru4rec`** — the cheapest encoder here and the natural choice for
  streaming or very long sessions. The state is updated one item at a time,
  so inference is $O(Ld^2)$ with no attention matrix, and the state can be
  carried across requests. A GRU is also easier to train than a vanilla RNN
  because the update gate gives the gradient a short path through time. The
  price is that the whole prefix is squeezed into one fixed-size vector, and
  the recurrence cannot be parallelised over time. The paper trains with a
  pairwise ranking loss and session-parallel mini-batches; this implementation
  uses a full softmax and full-batch Adam.

- **`bert4rec`** — the bidirectional option. During training, a random subset
  of prefix items is replaced by a learned mask vector, and the model predicts
  the original items from both sides. The final target position is always
  masked, so the same model can be used for next-item prediction. The
  advantage is that the representation of a position can use later items; the
  disadvantage is that the training objective is no longer purely causal, and
  the loss is an average over masked items rather than a next-item loss. It is
  the right tool when you want a bidirectional encoder and can afford the
  masking machinery; it is a poor choice if you need a strictly online model
  that never sees the future.

- **`caser`** — horizontal convolutions of width one, two and three detect
  unigrams, bigrams and trigrams; a vertical convolution mixes the same
  embedding dimension across positions. Max pooling over time keeps the
  strongest activation of each filter, so the representation is a set of local
  pattern detectors. It is parallel, cheap on short sessions and strong when
  the signal is in recent n-grams. It is weaker when the relevant context is
  long or when the position of a pattern matters beyond the kernel width. The
  implementation uses six filters per width, four vertical filters and one
  MLP; the paper uses more layers and a user embedding.

All variants expose `fit(sequences)`, `scores(sequence)`,
`predict_next(sequence)`, `recommend(sequence, k=10, exclude_seen=True)` and
`accuracy(sequences)`. `sequences` is a rectangular integer array of shape
`(n, L + 1)`; the first `L` columns are the prefix and the last column is the
target. `factors` is the embedding size, `hidden` the feed-forward or MLP
width, `epochs` the number of full-batch passes, `learning_rate` the Adam step,
`regularization` the L2 weight, `mask_probability` the BERT masking rate, and
`seed` the initialisation and masking seed. `scores` requires exactly `L`
prefix items because the position table is fixed; `recommend` masks every item
already in the prefix by default.

## Derivation

### The shared objective

Let the vocabulary be $V=\{1,\dots,|V|\}$, the embedding matrix
$E\in R^{|V|\times d}$, the output matrix $W_o\in R^{d\times |V|}$ and the
output bias $b_o\in R^{|V|}$. For a prefix $s_1,\dots,s_L$ and target
$y=s_{L+1}$, an encoder produces one vector $z\in R^d$. The logits and the
negative log-likelihood are

$$
\ell=zW_o+b_o,\qquad
\mathcal{L}=-\log\frac{\exp(\ell_y)}{\sum_{j=1}^{|V|}\exp(\ell_j)}.
\qquad (1)$$

For a batch of $N$ sequences the loss is the mean of (1). The gradient with
respect to a logit is the softmax probability minus the indicator of the
target, divided by $N$. Every encoder below differs only in how it computes
$z$.

### SASRec

The input at position $t$ is the sum of an item embedding and a position
embedding, $X_t=E[s_t]+P_t$, and $X\in R^{L\times d}$. The block projects
$X$ to queries, keys and values:

$$
Q=XW_Q+b_Q,\qquad K=XW_K+b_K,\qquad V=XW_V+b_V.
\qquad (2)$$

The attention matrix uses a causal mask $M$, with $M_{ij}=0$ for
$j\le i$ and $M_{ij}=-\infty$ for $j>i$:

$$
A=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt d}+M\right),\qquad
Z=\mathrm{LN}\left(X+AVW_O+b_O\right).
\qquad (3)$$

The feed-forward part is a position-wise ReLU network with a second residual
and normalisation:

$$
F=\mathrm{LN}\left(Z+\mathrm{relu}(ZW_1+b_1)W_2+b_2\right).
\qquad (4)$$

Only the last position is used for next-item prediction:

$$
\ell=F_LW_o+b_o,\qquad
p(y=j\mid s_{1:L})=\frac{\exp(\ell_j)}{\sum_{k}\exp(\ell_k)}.
\qquad (5)$$

The mask is what makes the block causal: position $t$ can use
$s_1,\dots,s_t$ but not $s_{t+1},\dots,s_L$. In this implementation only
the last position is scored, so the target itself is never in the input; the
mask still matters because it keeps every position a function of its own past,
which is the SASRec contract and the property you need if you later score all
positions. Without it, the block becomes a bidirectional encoder over the
prefix, which is BERT4Rec's choice, not SASRec's. The gradient of (1) enters
$F$ only at the last row, but the backward pass through $A$ spreads it
to every earlier position that the last position attends to. The
implementation applies the mask by replacing masked scores with $-10^9$, not
$-\infty$: after the softmax the exponential underflows to zero, and a finite
value avoids a NaN if a row were ever fully masked.

### GRU4Rec

The GRU reads the prefix left to right. With $h_0=0$, the update gate,
reset gate and candidate state are

$$
z_t=\sigma(W_zE[s_t]+U_zh_{t-1}+b_z),\qquad
r_t=\sigma(W_rE[s_t]+U_rh_{t-1}+b_r),
\qquad (6)$$

$$
\tilde h_t=\tanh\left(W_nE[s_t]+U_n(r_t\odot h_{t-1})+b_n\right),\qquad
h_t=(1-z_t)\odot\tilde h_t+z_t\odot h_{t-1}.
\qquad (7)$$

The update gate interpolates between the old state and the new candidate; the
reset gate decides how much of the old state the candidate may read. The last
state scores the next item:

$$
\ell=h_LW_o+b_o.
\qquad (8)$$

Backpropagation through time differentiates (7) from $t=L$ down to $1$. The
gradient at each step is the sum of the path through the output, the path
through the next state, and the paths through the two gates. The implementation
stores the gate values and the candidate at every step, then walks the sequence
backwards; without that cache, the backward pass would recompute the forward
pass.

### BERT4Rec

BERT4Rec replaces a subset $M$ of positions with a learned mask vector
$m\in R^d$:

$$
\tilde X_t=\begin{cases}
m, & t\in M,\\
E[s_t]+P_t, & t\notin M.
\end{cases}
\qquad (9)$$

Attention is bidirectional, so (3) is used without the causal mask. The loss is
the cross-entropy of the original item at every masked position:

$$
\mathcal{L}_{\mathrm{BERT}}=\frac{1}{|M|}\sum_{t\in M}
-\log\frac{\exp(\ell_{t,s_t})}{\sum_{j}\exp(\ell_{t,j})},\qquad
\ell_t=F_tW_o+b_o.
\qquad (10)$$

In training the final position $L+1$ is always in $M$, and each prefix
position is added independently with probability `mask_probability`. The
target item $s_{L+1}$ is never placed in the input; only the query mask is.
At serving, the model appends the mask token to the prefix and reads the output
at that position. The random prefix masks are auxiliary supervision: they force
the encoder to use both sides and prevent it from treating the final query as
an ordinary next-token slot.

### Caser

Caser treats the embedded prefix as a one-dimensional image with $d$ channels.
A horizontal filter of width $k$ slides over the time axis and pools over
time:

$$
o^{(k)}_f=\max_{1\le t\le L-k+1}
\mathrm{relu}\left(W^{(k)}_f\cdot\mathrm{vec}(X_{t:t+k-1})+b^{(k)}_f\right),
\qquad k\in\{1,2,3\}.
\qquad (11)$$

A vertical filter weights the whole time axis separately for each embedding
dimension, then pools the strongest dimension into one feature per filter.

$$
a_{f,j}=\sum_{l=1}^{L}V_{f,l}X_{l,j}+b_f,\qquad
u_f=\max_{1\le j\le d}\mathrm{relu}(a_{f,j}).
\qquad (12)$$

The pooled horizontal and vertical features are concatenated and passed through
one ReLU layer:

$$
c=[o^{(1)},o^{(2)},o^{(3)},u],\qquad
h=\mathrm{relu}(cW_1+b_1),\qquad
\ell=hW_2+b_2.
\qquad (13)$$

Caser does not share the output head $W_o$ with the other variants. Its
classifier is the second MLP layer, which is wider than the shared head; the
total parameter count is still lower because the convolutional encoder is much
smaller than the transformer.

### Backpropagation

The output-layer gradient is the same for all variants:

$$
\frac{\partial\mathcal{L}}{\partial\ell_{n,j}}
=\frac{1}{N}\left(p_{n,j}-\mathbf{1}[j=y_n]\right).
\qquad (14)$$

The transformer and the GRU use layer normalisation, whose backward pass is

$$
dX=\frac{1}{\sigma}\left(d\hat X-\mathrm{mean}(d\hat X)
-\hat X\odot\mathrm{mean}(d\hat X\odot\hat X)\right),
\qquad (15)$$

where $\hat X=(X-\mu)/\sigma$, the means are over the last axis,
$d\hat X=dY\odot\gamma$, and the scale and shift parameters receive
$d\gamma=\sum dY\odot\hat X$ and $d\beta=\sum dY$. The attention
backward pass applies the softmax Jacobian

$$
dS_{ij}=A_{ij}\left(dA_{ij}-\sum_{k}A_{ik}dA_{ik}\right),
\qquad (16)$$

with the sum over the key axis, then propagates through the scaled dot
products to $Q$, $K$ and $V$. The convolutional backward pass routes each
pooled gradient to the arg-max position, masks the ReLU, and accumulates the
overlapping windows back into the embedding gradient.

Adam keeps a first and a second moment for every parameter:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\qquad (17)$$

$$
\theta_t=\theta_{t-1}-\eta\,
\frac{m_t/(1-\beta_1^t)}
{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
\qquad (18)$$

The bias correction matters in the first few steps, when both moments start at
zero and would otherwise make the step too small. The implementation uses
$\beta_1=0.9$, $\beta_2=0.999$ and $\epsilon=10^{-8}$, and adds the L2
penalty to the gradient before the Adam update.

## Code walkthrough

The file has one public class, `SequentialRecommender`, plus small validation
helpers and an Adam optimiser. `fit` validates the matrix, builds the prefixes
and targets, initialises the variant-specific parameters and runs the
full-batch loop. The four training paths share the embedding, the softmax
cross-entropy and the optimiser.

### The training loop

`fit` slices the last column as the target and keeps the rest as the prefix.

```python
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
```

`n_items_` is the largest id plus one, so the embedding table is dense only if
the caller's ids are dense from zero. `length_` is the fixed prefix length, and
the Caser guard catches the case where a width-three filter cannot fit. The
random generator is seeded with `seed + 1` because the initialisation already
uses `seed`; keeping the streams separate makes the mask sequence independent
of the parameter draw. The loss is recorded before the update, so `loss_[0]` is
the initial loss and the curve is not shifted by one step.

### The transformer block

All transformer variants use the same forward function; the `causal` flag
decides whether the mask is applied.

```python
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
```

`K.transpose(0, 2, 1)` keeps the batch axis and swaps time and feature axes, so
the product is `(batch, L, L)`. `np.triu(..., 1)` is true strictly above the
diagonal, so position $t$ can attend to itself but not to $t+1$. The
`-1e9` is finite on purpose; a fully masked row would otherwise produce
`-inf - -inf` in the softmax. The cache stores the pre-normalisation residual
and the normalisation statistics because the backward pass needs both.

### SASRec: one query position

SASRec trains on the last position and lets the causal attention carry the
gradient back to the whole prefix.

```python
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
```

`dx2` is zero at every position except the last, because only the last row
enters the loss. The backward pass still produces a non-zero `dx` at earlier
positions: the last query attends to them, so their keys and values receive
gradient. `np.add.at` is the line a naive implementation gets wrong. If an item
appears twice in a prefix, or in several rows of the batch, `dembedding[inputs]
+= dx` with fancy indexing would keep only the last contribution; `np.add.at`
accumulates every one. The position gradient is summed over the batch because
the same position embedding is shared by every sequence.

### BERT4Rec: mask every query

BERT4Rec appends a mask token and also masks random prefix items. Every masked
position contributes to the loss.

```python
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
```

The appended column is item id zero, but its embedding is overwritten by
`x[mask] = self.mask_`, so the id is a placeholder rather than a real input.
`dmask` is computed before `dx[mask] = 0.0`: the gradient at a masked position
belongs to the mask vector, not to the item that happened to occupy the
placeholder. The random prefix mask is a boolean OR, so the final position is
always masked even when `mask_probability` is zero. The loss averages over all
masked positions in the batch, which is why the printed BERT loss is around
1.09 while the causal variants reach 0.002; the numbers measure different
quantities.

### GRU4Rec: forward and backward through time

The GRU forward pass is a loop over the prefix, caching the gates and the
candidate at every step.

```python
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
```

The candidate reads `reset * hidden`, not `hidden`: the reset gate is applied
before the recurrent weight, which is the GRU convention. `current @ W` and
`hidden @ U` are separate products because the input and the state have
different weights. The new state is a convex combination of the candidate and
the old state, with the update gate as the weight.

The backward pass walks the cached steps in reverse and accumulates the
gradient into the parameter dictionaries.

```python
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
```

`dprevious` starts as the direct path through the update gate and then receives
the candidate path through `reset` and the reset-gate path. At the end of the
loop `dh = dprevious` carries the total gradient to the previous time step. The
order matters: the candidate gradient must be computed before the reset-gate
gradient, because the reset gate reads the previous state and the candidate
reads the reset gate. A missing `+=` here produces a model that trains slowly
and silently rather than one that crashes.

### Caser: horizontal and vertical pooling

The horizontal convolutions build a window for each kernel width and pool the
maximum over time.

```python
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
```

`reshape(batch, kernel * factors)` flattens the window so one matrix multiply
can score every filter. `argmax` returns the time index of the strongest
activation per filter; `take_along_axis` uses it to gather that activation.
The cache keeps `index`, because the backward pass needs to know which position
won the max.

The vertical filter and the classifier are one `einsum` and one MLP.

```python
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
```

`einsum("bld,fl->bfd")` sums over the time axis for each filter and each
embedding dimension, so a vertical filter is shared across positions but not
across dimensions. The max is over the embedding axis, leaving four features,
one per vertical filter. The paper's vertical filter is vector-valued; this
implementation reduces it to a scalar per filter, which keeps the feature
width small. The concatenation has $3\cdot6+4=22$ columns before the MLP.
Caser has no shared output head: `mlp_W2` maps the hidden layer directly to
item logits, so `output_W_` and `output_b_` are not part of its parameter set.

### Serving

`recommend` masks seen items and breaks ties by item id.

```python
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
```

`scores` returns a fresh array from the encoder, but the copy before masking is
still necessary for `scores` implementations that share a buffer. `-np.inf`
removes seen items from the finite set, and `np.lexsort` uses the score as the
primary key and the item id as the secondary key. `predict_next` does not
exclude seen items, so it can return an item already in the prefix; that is
useful for measuring the model's raw preference, not for a user-facing list.

### What the demo checks

The data generator makes the order visible in a single line.

```python
    for row in range(count):
        step = int(rng.choice((1, 2, 3)))
        start = int(rng.integers(items))
        sequences[row] = (start + step * np.arange(length)) % items
```

The step is constant within a sequence and the sequence wraps modulo 12. The
next item is `(last + step) % 12`, so a model that reads the differences can
solve the task exactly. The shuffled baseline keeps the target and permutes the
seven prefix positions, which destroys the differences while preserving the
set.

The demo asserts that the loss falls, the test accuracy is perfect, and the
causal models degrade under shuffling.

```python
        assert model.loss_[-1] < model.loss_[0]
        assert model.accuracy(test) == 1.0
        assert model.predict_next(test[0, :-1]) == test[0, -1]
```

The perfect test accuracy is not a claim about real data; it says the encoder
can represent the rule and the optimiser finds it. The shuffled numbers are the
more informative check: SASRec, GRU4Rec and Caser fall below 0.5, while
BERT4Rec stays above 0.5, which is the expected difference between reading
order and reading a set.

## Complexity

Let $B$ be the number of sequences, $L$ the prefix length, $d$ the
embedding size, $h$ the hidden width, $|V|$ the vocabulary size, $E$ the
epochs, $F=6$ the horizontal filters per width and $P=4$ the vertical
filters. A transformer epoch costs

$$
O\left(BL^2d+BLd^2+BLdh+Bd|V|\right)
\qquad (19)$$

time and $O(BL^2+BLd+d|V|)$ memory. The first term is the attention matrix,
the second the query/key/value and output projections, the third the
feed-forward network, and the last the output softmax. SASRec and BERT4Rec pay
the same transformer cost; BERT4Rec uses $L+1$ positions and applies the
output layer only to the masked subset.

A GRU epoch costs

$$
O\left(BLd^2+Bd|V|\right)
\qquad (20)$$

time and $O(BLd+d|V|)$ memory. The recurrence removes the $L^2$ attention
term but serialises the $L$ steps, so it is cheaper for long sequences on a
CPU and harder to parallelise on a GPU. The demo's $L=7$ is too short for the
asymptotic difference to matter; the parameter count is the clearer signal:
GRU4Rec has 1,980 parameters, SASRec 2,732 and BERT4Rec 2,764.

A Caser epoch costs

$$
O\left(BLdF+BLdP+B(3F+P)h+Bh|V|\right)
\qquad (21)$$

time, with the same order of memory, because the horizontal filters touch
$O(L)$ windows per width and the vertical filter is a dense $P$-by-$L$
mix per dimension. The demo's Caser has 1,950 parameters.

With the demo's $B=240$, $L=7$, $d=16$, $h=32$, $|V|=12$ and
$E=200$, one SASRec epoch performs about 3.7 million multiply-adds and the
full run about 735 million. The output softmax is only $240\cdot16\cdot12$
multiply-adds per epoch because the vocabulary is tiny; on a catalogue of a
million items the same term is $240\cdot16\cdot10^6$, which is why production
systems sample negatives or retrieve candidates before the softmax. The
attention term is $240\cdot49\cdot16\approx188$ thousand multiply-adds per
epoch, small here but quadratic in $L$ and dominant for long sessions.

The demo's full-batch loop is the other simplification. One Adam step per epoch
means 200 updates in total, not 200 passes over mini-batches. Full batch is
deterministic and removes the batch-size hyperparameter, but it also means the
gradient is averaged over all 240 sequences, and the model cannot use stochastic
regularisation. Production training uses mini-batches, dropout and many more
epochs; the per-epoch operation counts above scale linearly with the number of
batches.

## Failure modes

1. **The target leaks into the prefix.** A bidirectional encoder trained with
   the target in its input will report perfect accuracy and learn nothing
   useful. The demo appends a mask token, never the target, and the shuffled
   baseline keeps the target out of the input. A high shuffled score for
   BERT4Rec (0.683) is not leakage: the target is absent, but the set of prefix
   items plus the position slots narrows the answer to a few candidates. The
   diagnostic is to assert that the target is not in the prefix and to compare
   against a model trained with the target deliberately included; the latter
   will be suspiciously perfect on a task that should be hard.

2. **The full softmax dominates the catalogue.** With 12 items the output layer
   is negligible; with a million it is the whole cost. The exact gradient in
   (14) needs one logit per item per example, and the normaliser is the reason
   sampled softmax and hierarchical softmax exist. Profile the share of time in
   the output layer; if it is large, switch to sampled negatives or a
   two-stage retrieve-then-rank system. A full softmax is still the right
   choice for a small catalogue and for a correctness reference.

3. **BERT4Rec's loss is not a next-item loss.** The training loss averages over
   masked prefix items and the final query, so it is larger and less directly
   comparable than the causal losses. In the demo it is 1.09 against 0.002 for
   SASRec, yet both reach 1.000 accuracy. Do not choose a variant by comparing
   the printed loss across variants; compare the same metric on the same test
   set. Also check `mask_probability`: too high turns the model into a
   denoiser, too low removes the auxiliary prefix supervision.

4. **The fixed prefix length is a serving constraint.** `scores` requires
   exactly `length_` items because the position table is fixed. A real session
   has variable length; left-pad with a reserved token and mask the padding out
   of attention, or refit with the serving length. Caser needs at least three
   prefix items because its widest horizontal filter is three. The diagnostic
   is a clear error rather than a silent reshape: a shorter sequence should
   raise, not be padded with item zero.

5. **Sparse item ids waste the embedding table.** `n_items_ = max(id) + 1`
   allocates a row per gap. Database ids often have large gaps, so a catalogue
   of 10,000 items can produce a million-row table. Remap ids to a contiguous
   range outside the model and keep the inverse mapping for serving. The
   diagnostic is to compare `n_items_` with the number of distinct ids.

6. **The model can memorise a small catalogue.** The demo's cycles have a
   deterministic next item, so 1.000 accuracy says the rule was learned, not
   that the model will generalise. On real data, evaluate with a temporal split,
   report coverage and novelty, and check whether the same few items dominate
   every recommendation. A full softmax on a small catalogue is especially prone
   to popularity collapse because the popular item's gradient is shared by many
   sequences.

7. **A single seed is not a result.** The demo checks that the same seed
   reproduces the scores and that a different seed changes them, but it does not
   report variance across seeds. On a real dataset, run at least three seeds and
   report the spread; a one-point difference between variants is often noise.
   The deterministic full-batch loop removes batch-order noise, not
   initialisation noise.

## Applications

- **Session-based e-commerce.** The current session is a short sequence, and
  the next click or purchase is the target. GRU4Rec and SASRec are the standard
  baselines; Caser is competitive when sessions are short and the signal is in
  recent n-grams.
- **News and content feeds.** The order of reads matters, and the catalogue
  changes daily. A sequential encoder can be retrained or fine-tuned on recent
  sessions, and the output layer can be replaced by a candidate scorer over a
  retrieved set.
- **Music and video.** Playlists and watch histories are long sequences with
  strong local structure. A GRU or a causal transformer models the session; a
  bidirectional model is useful for offline tasks such as filling in a skipped
  track or predicting a masked event.
- **Next-basket and reorder prediction.** Grocery baskets are sequences of
  baskets, and the next basket depends on the previous ones. The same encoders
  apply after each basket is pooled into an item vector.
- **Query and action suggestion.** Search queries, commands and UI actions form
  sequences. The next-item objective is the same; the vocabulary is queries or
  actions instead of products.
- **Where it is a trap.** A new item with no interactions has no useful
  embedding, and a new user with no history has no prefix. Use content features
  or a popularity fallback for cold start. A very long history is better served
  by a retrieval stage that selects a relevant window than by a quadratic
  attention over everything. And if the order genuinely does not matter,
  item-item CF or matrix factorisation is simpler and often stronger.

## References

- Hidasi, Karatzoglou, Baltrunas and Tikk (2016), *Session-based
  Recommendations with Recurrent Neural Networks*. GRU4Rec, session-parallel
  mini-batches and the ranking loss for short sessions.
- Hidasi and Karatzoglou (2018), *Recurrent Neural Networks with Top-k Gains
  for Session-based Recommendations*. The improved GRU4Rec objective and the
  analysis of negative sampling.
- Kang and McAuley (2018), *Self-Attentive Sequential Recommendation*. SASRec,
  the causal transformer block and the next-item training scheme.
- Sun, Liu, Wu, Pei, Lin, Ou and Jiang (2019), *BERT4Rec: Sequential
  Recommendation with Bidirectional Encoder Representations from
  Transformers*. The Cloze objective, the mask token and the bidirectional
  encoder.
- Tang and Wang (2018), *Personalized Top-N Sequential Recommendation via
  Convolutional Sequence Embedding*. Caser, horizontal and vertical
  convolutions, and max pooling over time.
- Wang, Hu, Wang, Cao, Sheng and Orgun (2019), *Sequential Recommender
  Systems: Challenges, Progress and Prospects*. A survey that places the four
  encoders in the wider design space.
- Quadrana, Cremonesi and Jannach (2018), *Sequence-Aware Recommender
  Systems*. A survey of session-based and sequence-aware models, with the
  evaluation pitfalls.
