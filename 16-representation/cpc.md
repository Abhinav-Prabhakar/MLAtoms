# Contrastive predictive coding — learn a representation by predicting the future

Contrastive predictive coding asks one part of a sequence to recognise another.
A context vector built from the past is scored against the true future latent
and against the futures of other sequences; the cross-entropy over those
candidates is the loss. No labels are needed. The task forces the context to
keep the information that makes the future predictable, which is the mutual
information between the past and the future.

This atom implements four variants. `cpc` is the reference objective: a causal
context, one linear predictor per step, and an unnormalised dot-product
critic. `vqvae_cpc` quantises the target latents with an EMA codebook and sends
a straight-through gradient through the encoder. `infonce_cpc` uses a
normalised cosine critic with a learned temperature and draws negatives from
every frame in the batch. `autoregressive_cpc` replaces the independent
per-step heads with one shared recurrent predictor that feeds each prediction
into the next.

The demo builds 16 noisy observations of a rotating two-dimensional state, one
per phase on a circle, and a test set whose phases sit halfway between the
training phases. Base CPC reaches mean top-1 accuracy 0.934 at one to four
steps ahead, against 0.070 for an untrained encoder and 0.005 for a
context-free baseline. VQ-CPC reaches 0.914 with 22 of its 32 codes in use and
codebook perplexity 21.71. The recurrent predictor reaches 0.873. The
normalised global-pool variant faces 256 candidates per query and reaches
0.227 top-1 and 0.895 top-5, against 0.005 untrained. Analytic gradients match
central differences to 2.7e-10 or better for the three continuous variants.
All 25 malformed calls are refused, and two runs are identical.

## Intuition

A future observation is hard to predict in full. It contains noise, nuisance
variation and many degrees of freedom that do not matter for the task. A
generative model that reconstructs every pixel or every coordinate spends most
of its capacity on those details. Contrastive predictive coding changes the
question: instead of predicting the future exactly, learn a representation in
which the true future can be **recognised** among distractors.

The representation is split into an encoder and a context. The encoder maps
each frame to a latent vector, and the context summarises the frames up to time
\(t\). A predictor maps the context to a guess for the latent at time
\(t+k\). If the guess is close to the true future latent \(z_{t+k}\) and far
from the latents of other sequences, the context must contain the information
that distinguishes the true continuation from the alternatives. That is the
information the representation is asked to keep.

The contrastive part is what supplies the negatives. A regression loss would
ask for the exact future and would be dominated by unpredictable noise. A
softmax over one positive and many negatives only asks for a ranking, which is
a much easier and more stable target. The negative pool can be other sequences
in the batch, other frames from the same sequence, or a queue of past keys. The
choice changes the difficulty and the shortcut the model can learn.

The context in this file is a causal convolution with one learnable kernel per
latent dimension. It is deliberately small: the subject is the objective, not
the sequence encoder. A production system replaces it with a GRU, a temporal
convolution or a Transformer. The prediction heads are linear maps, one per
step. The encoder is a per-frame linear map. That is enough to learn a rotating
state exactly, and it keeps the gradient derivation short enough to check by
hand.

Why does the loss learn anything useful? The optimal critic for InfoNCE is
proportional to the density ratio \(p(z_{t+k}\mid c_t)/p(z_{t+k})\). A critic
that ranks the true future above the marginal must have learned which parts of
the future are predictable from the context. The loss is a lower bound on the
mutual information between the context and the future, so maximising it pushes
the representation to preserve that information. The bound is loose for small
batches, which is why the number of negatives matters.

The demo makes the shortcut visible. If the amplitudes vary, the dot-product
critic prefers a large-norm target to a nearby small-norm one, and accuracy
collapses even when the prediction is accurate. With equal amplitudes the same
model reaches 0.934. If the test phases are new but the dynamics are shared,
the model generalises; if each sequence has its own frequency and the encoder
is linear, it cannot. Both failures are properties of the model class and the
critic, not of the optimiser.

## Variants

| variant | target | predictor | negatives | strength | weakness |
|:--|:--|:--|:--|:--|:--|
| `cpc` | latent | per-step heads | batch | simple | norm-sensitive |
| `vqvae_cpc` | code | per-step heads | batch | denoising | code collapse |
| `infonce_cpc` | unit latent | per-step heads | every frame | scale-free | ambiguous |
| `autoregressive_cpc` | latent | recurrent head | batch | compact | compounding |

- **`cpc`** — the reference objective. Each step \(k\) has its own linear head
  \(W_k\), and the score is an unnormalised dot product. This is the most
  literal form of the paper and the baseline the other variants are read
  against. It is also the most sensitive to the norm of the target: a large
  latent can win a comparison it does not deserve. In the demo it reaches mean
  accuracy 0.934, with 0.950 at one step and 0.925 at four.

- **`vqvae_cpc`** — quantise the target latent with a codebook trained by
  exponential moving averages, then score the predictions against the chosen
  code vectors. The encoder receives a straight-through gradient from the
  target branch and a commitment penalty that keeps its output near the
  codebook. The discrete bottleneck removes nuisance variation and makes the
  target distribution finite, which is useful when the future is noisy. The
  risk is codebook collapse: if a few codes absorb all frames, the target
  becomes uninformative. The demo uses 22 of 32 codes with perplexity 21.71 and
  reaches 0.914.

- **`infonce_cpc`** — L2-normalise the predictions and the targets, divide the
  cosine similarity by a learned temperature, and draw negatives from every
  frame in the batch rather than only the matching time step. Normalisation
  removes the norm shortcut; the temperature lets the model choose how sharply
  to rank. The larger pool makes the task harder and the bound tighter, but it
  also introduces near-duplicate negatives when the sequence is periodic. With
  256 candidates the demo reaches 0.227 top-1 and 0.895 top-5, against 0.005
  untrained.

- **`autoregressive_cpc`** — one shared predictor
  \(p_k=\tanh(p_{k-1}R+cS+b)\) is applied repeatedly, with each prediction fed
  back as the state for the next one. The model has fewer parameters than the
  per-step heads and represents the multi-step prediction as a trajectory
  rather than a set of independent guesses. The cost is compounding error: a
  mistake at step one is part of the input at step two. The demo reaches 0.873,
  with a visible dip at three steps (0.794) before recovering at four (0.912).

All variants share `fit`, `encode`, `context`, `predict`, `loss`, `accuracy`
and, for VQ-CPC, `codes`. The code interface is a matrix of integers: `encode`
returns `(batch, length, latent)` and `predict` returns
`(batch, positions, steps, latent)`. The number of valid context positions is
`length - steps - (context - 1)`, because the first full context starts after
`context - 1` frames and the last prediction needs `steps` frames of future.

## Derivation

### Encoder, context and prediction

Let a batch of sequences be \(X\in R^{B\times T\times D}\), with \(B\)
sequences of length \(T\) and feature dimension \(D\). The encoder is applied
to each frame independently:

$$
z_{b,t}=x_{b,t}W_e+b_e,\qquad z_{b,t}\in R^H.
\qquad (1)$$

The context is a causal convolution with a separate kernel
\(a_j\in R^H\) for each lag \(j=0,\dots,L-1\):

$$
c_{b,t}=\sum_{j=0}^{L-1}a_j\odot z_{b,t-j},
\qquad (2)$$

where \(z_{b,s}=0\) for \(s<0\), and \(\odot\) is the elementwise product. The
kernel is shared across sequences and time but not across latent dimensions.
That is the smallest model that can represent a different oscillation in each
dimension. The initial kernel is \(a_{L-1}=1\) and all other lags zero, so the
context starts as the current frame and learns to look further back.

For each offset \(k=1,\dots,K\), a linear head predicts the latent at
\(t+k\):

$$
p_{b,t,k}=c_{b,t}W_k+b_k,\qquad W_k\in R^{H\times H}.
\qquad (3)$$

The prediction is made from the same context for every \(k\); the heads are
independent. This is the base variant. The recurrent variant replaces (3) with
a shared nonlinear map, derived below.

### The InfoNCE objective

For a fixed step \(k\), let \(i=(b,t)\) index a context and let
\(z_{i}^{+}=z_{b,t+k}\) be its positive target. The negatives are the targets
of the other sequences at the same time,
\(\{z_{b',t+k}\}_{b'\neq b}\). The logits are dot products
\(s_{ij}=p_i^{\top}z_j\), and the loss is the mean negative log-softmax of the
positive:

$$
L_k=-\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp(p_i^{\top}z_i^{+})}
{\sum_{j=1}^{N}\exp(p_i^{\top}z_j)}.
\qquad (4)$$

Here \(N=B T'\) is the number of contexts, with \(T'=T-K-(L-1)\). The total
objective averages the \(K\) steps. The softmax denominator is the contrast:
the positive has to beat every negative, not just exceed a fixed threshold.
Write the softmax probabilities as

$$
q_{ij}=\frac{\exp(s_{ij})}{\sum_{l}\exp(s_{il})}.
\qquad (5)$$

The gradient with respect to the prediction and the target is the usual
cross-entropy gradient:

$$
\frac{\partial L}{\partial p_i}=\frac{1}{N}\sum_j(q_{ij}-\delta_{ij})z_j,
\qquad
\frac{\partial L}{\partial z_j}=\frac{1}{N}\sum_i(q_{ij}-\delta_{ij})p_i.
\qquad (6)$$

The code accumulates the target gradient back into the encoder output, so the
encoder is trained from both sides of the comparison. There is no stop-gradient
in the base variant. The target branch is what makes the representation
discriminative; removing it turns the objective into a prediction loss with a
fixed target space.

The usual motivation is the InfoNCE bound. With \(N\) candidates and an optimal
critic, the loss for step \(k\) satisfies

$$
I(z_{t+k};c_t)\ge \log N-L_k.
\qquad (7)$$

A constant critic gives \(L_k=\log N\) and a bound of zero, which is correct
because a constant critic carries no information. A perfect critic gives
\(L_k=0\) and a bound of \(\log N\), the number of candidates it can
distinguish. The bound is loose for small \(N\), which is why large batches and
large negative pools are useful. The derivation of the exact constant is in the
references; the code only needs the cross-entropy and its gradient.

### Gradients through the context

The context feeds every prediction at time \(t\), so the gradient with respect
to a context vector is the sum of the head gradients. The kernel gradient is
the correlation between the upstream context gradient and the lagged latent:

$$
\frac{\partial L}{\partial a_j}
=\sum_{b,t}\frac{\partial L}{\partial c_{b,t}}\odot z_{b,t-j}.
\qquad (8)$$

The same product is scattered back to \(z_{b,t-j}\) with weight \(a_j\), and
the encoder then receives the sum of the context path and the target path. The
implementation stores the padded latent sequence once and slices it for each
lag; the backward pass mirrors those slices. The boundary is the only subtle
part: a context at \(t<L-1\) would use zero padding, so training starts at
\(t=L-1\) and never asks the model to predict from an incomplete context.

### The normalised critic

The unnormalised dot product mixes direction and magnitude. If one target has
a larger norm, it can dominate the softmax even when its direction is wrong.
The fix is to compare unit vectors:

$$
u_i=\frac{p_i}{\lVert p_i\rVert},\qquad
v_j=\frac{z_j}{\lVert z_j\rVert},\qquad
s_{ij}=\frac{u_i^{\top}v_j}{\tau},
\qquad (9)$$

where \(\tau=\exp(\lambda)\) is a learned temperature. A smaller \(\tau\)
sharpens the softmax and makes the ranking more decisive. The gradient through
the normalisation is the projection onto the tangent plane:

$$
\frac{\partial L}{\partial p_i}
=\frac{g_i-u_i(g_i^{\top}u_i)}{\lVert p_i\rVert},
\qquad (10)$$

where \(g_i=\partial L/\partial u_i\). The code implements this in
`_unnormalize`. The temperature gradient follows from
\(\partial s_{ij}/\partial\lambda=-s_{ij}\):

$$
\frac{\partial L}{\partial\lambda}
=-\sum_{i,j}\frac{\partial L}{\partial s_{ij}}s_{ij}.
\qquad (11)$$

The global-pool variant replaces the \(N=B\) candidates at one time with all
\(B T\) frames in the batch. The positive is still the frame at \(t+k\), but
the negatives now include other times from the same sequence. That is a harder
task and a tighter bound, at the cost of an \(O(B^2T^2)\) logits matrix per
step. The demo's 256-candidate pool is why its top-1 accuracy is lower than the
batch-pool variants even though its top-5 accuracy is high.

### The recurrent predictor

The autoregressive variant shares one predictor across steps:

$$
p_{t,0}=c_t,\qquad
p_{t,k}=\tanh\left(p_{t,k-1}R+c_tS+b\right).
\qquad (12)$$

Each prediction is the state for the next one, so the model generates a
trajectory instead of K independent guesses. Backpropagation through time
starts from the last step and carries a state gradient backwards:

$$
\delta_k=\left(g_k+\delta_{k+1}R^{\top}\right)\odot
\left(1-p_{t,k}^2\right),
\qquad (13)$$

with \(\delta_{K+1}=0\) and \(g_k=\partial L/\partial p_{t,k}\). The parameter
gradients are
\(\sum_k p_{t,k-1}^{\top}\delta_k\) for \(R\),
\(\sum_k c_t^{\top}\delta_k\) for \(S\), and \(\sum_k\delta_k\) for \(b\).
The context receives \(\sum_k\delta_kS^{\top}\) plus the gradient of the
initial state \(p_{t,0}=c_t\). The code's `_recurrent_backward` is exactly this
recursion, written as a loop over `reversed(range(self.steps))`.

### Discrete targets

VQ-CPC replaces the continuous target by its nearest codebook vector. Let the
codebook be \(E=\{e_1,\dots,e_C\}\subset R^H\). The encoder output is assigned
to

$$
q_t=\mathrm{arg\,min}_{c}\lVert z_t-e_c\rVert^2,
\qquad
\hat z_t=e_{q_t}.
\qquad (14)$$

The target branch of the loss sees \(\hat z_t\), and the encoder receives the
straight-through gradient

$$
\frac{\partial L}{\partial z_t}
\approx \frac{\partial L}{\partial\hat z_t}
+2\beta\left(z_t-\hat z_t\right),
\qquad (15)$$

where the second term is the commitment loss
\(\beta\lVert z_t-\hat z_t\rVert^2\). The codebook itself is not updated by
backpropagation. It follows an exponential moving average of the frames
assigned to each code:

$$
e_c\leftarrow \gamma e_c+(1-\gamma)
\frac{1}{\lvert S_c\rvert}\sum_{t\in S_c}z_t,
\qquad S_c=\{t:q_t=c\}.
\qquad (16)$$

The codebook is initialised from a random sample of encoded training frames,
not from small Gaussian noise. That detail matters: with a small random
codebook the nearest-code assignment collapses to a few cells before the
encoder has learned a useful scale. Initialising at the data scale gives the
demo 22 used codes and perplexity 21.71. Empty codes keep their old vector; a
production implementation usually reseeds them at a random frame or at the
farthest point.

### Measuring accuracy

For step \(k\), the top-1 accuracy is the fraction of contexts whose true
future is the nearest candidate under the model's score:

$$
\mathrm{acc}_k=\frac{1}{N}\sum_{b,t}\mathbf{1}\left[
\mathrm{arg\,max}_{b'}\,
p_{b,t,k}^{\top}z_{b',t+k}=b\right].
\qquad (17)$$

The normalised variant uses cosine similarity and the global pool, so its
candidate set is larger and its chance level is \(1/(BT)\) rather than
\(1/B\). The demo reports per-step accuracy, the mean, and the untrained and
context-free baselines. It also reports top-5 for the global pool, because
top-1 over 256 candidates understates how often the correct future is near the
top.

## Code walkthrough

The file has one class, `CPC`, and four branches selected by `variant`. The
helpers at the top are shape checks, a stable log-softmax, row normalisation,
and the two InfoNCE implementations. The class stores parameters in a
dictionary so the same `fit` loop can update the encoder, the context kernel,
the heads and the temperature without a separate optimiser per variant.

### Stable log-softmax

The loss is computed in log space, not by clipping probabilities.

```python
def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Log-softmax over the last axis, shifted for stability."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
```

The shift by the row maximum is the usual overflow guard. The second line
subtracts the log-sum-exp, so the result is a normalised log-probability
without ever forming a probability that could underflow. A naive
`np.log(probs + 1e-12)` changes the gradient when the true class is rare, which
is exactly the regime a hard negative pool creates. This version keeps the
gradient exact, and the finite-difference check confirms it.

### The batch objective

`_batch_infonce` is the core of the reference variant.

```python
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
```

The `einsum` puts the candidate axis last, which lets a single `_log_softmax`
normalise over candidates. The diagonal positive is addressed by the two row
index arrays; the `[:, None]` and `[None, :]` shapes are what make the
broadcasting select `logits[b, n, b]` rather than a square submatrix. The
gradient is the softmax minus the one-hot, divided by the number of terms, then
multiplied by the other side of the dot product. Both `dpred` and `dtarget` are
returned because both branches of the comparison need gradients.

### Causal context

The context is a per-dimension causal convolution.

```python
    def _context_with(self, z: np.ndarray, params: dict[str, np.ndarray]):
        weights = params["raw_context"]
        batch, length, dim = z.shape
        padded = np.concatenate(
            [np.zeros((batch, self.context_size - 1, dim)), z], axis=1)
        context = np.zeros_like(z)
        for lag in range(self.context_size):
            context += weights[lag][None, None, :] * padded[:, lag:lag + length]
        return context, weights, padded
```

The padding puts `context_size - 1` zeros in front, so the slice for lag zero
ends at the current frame and the slice for the largest lag starts at the
oldest visible frame. The weight is a vector, so each latent dimension learns
its own filter; a scalar kernel would force every dimension to share the same
time constant. The function also returns the padded array because the backward
pass needs the same slices to compute the kernel gradient.

### Heads and the recurrent predictor

The base heads are one `einsum` with a step axis.

```python
    def _heads_with(self, context: np.ndarray,
                    params: dict[str, np.ndarray]) -> np.ndarray:
        return (np.einsum("bth,kho->btko", context, params["W"])
                + params["b"][None, None, :, :])
```

The output is `(batch, length, steps, latent)`. The `k` axis is kept separate
so the loss can slice one step at a time and the backward pass can address the
matching head. The bias broadcast adds one vector per step.

The autoregressive variant replaces the head with a loop.

```python
        states = [context]
        state = context
        for step in range(self.steps):
            pre = state @ params["R"] + context @ params["S"] + params["b"]
            state = np.tanh(pre)
            states.append(state)
            predictions[:, :, step] = state
        return predictions, states
```

`states[0]` is the context, and `states[k]` is the prediction after `k`
applications. The context appears at every step through `S`, which keeps the
recurrence anchored to the past; without it the predictor would drift toward a
fixed point independent of the input. The list of states is the cache for the
backward pass.

### The training loop

The loss loop scatters each step's target gradient back to the encoder output.

```python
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
```

The `first` offset skips the contexts that do not have a full kernel, and
`positions` stops before the last target would leave the sequence. The target
slice starts at `start = first + step + 1`, which is why the target for a
one-step prediction is the next frame, not the current one. The `dz` scatter
uses `+=` because different steps and different contexts can point at the same
frame. For VQ-CPC, `targets` is the quantised copy and the same scatter becomes
the straight-through path.

The context and head gradients are the mirror image.

```python
        dpadded = np.zeros_like(padded)
        draw = np.zeros_like(weights)
        for lag in range(self.context_size):
            dpadded[:, lag:lag + length] += (
                weights[lag][None, None, :] * dcontext)
            draw[lag] = np.sum(
                dcontext * padded[:, lag:lag + length], axis=(0, 1))
        dz += dpadded[:, self.context_size - 1:]
        grads["raw_context"] = draw
```

`dpadded` accumulates the contribution of each lag to the padded input, and the
final slice drops the zero padding. `draw` sums the upstream gradient times
the lagged latent over batch and time, which is equation (8). The head
gradients are two `einsum` calls: one contracts the context with the prediction
gradient, the other contracts the prediction gradient with the head to produce
the context gradient.

### Backpropagation through time

The recurrent predictor needs a backward loop, not a single matrix product.

```python
        for step in reversed(range(self.steps)):
            total = dpredictions[:, :, step] + dstate
            dpre = total * (1.0 - states[step + 1] ** 2)
            dR += np.einsum("bth,bto->ho", states[step], dpre)
            dS += np.einsum("bth,bto->ho", context, dpre)
            db += dpre.sum(axis=(0, 1))
            dstate = dpre @ params["R"].T
            dcontext += dpre @ params["S"].T
        dcontext += dstate
```

`dstate` is the gradient arriving from the next step, so `total` combines the
direct loss gradient with the future one. The `1 - states[step + 1] ** 2` is the
tanh derivative at the state produced by this step. `dR` uses the previous
state, `dS` uses the context, and the final `dcontext += dstate` handles the
initial condition \(p_0=c\). The loop runs backwards because the state at step
\(k\) depends on the state at step \(k-1\).

### The global pool

`_global_infonce` is the normalised variant's loss and the densest part of the
file.

```python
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
```

The target index is a flattened frame id, `b * length + start + n`, because the
candidate pool is every frame in the batch. The two gradients with respect to
the normalised vectors are divided by the temperature, and the gradients with
respect to the unnormalised vectors are produced by `_unnormalize`. The
temperature gradient is the negative sum of the logits weighted by the
softmax gradient; this is where a missing step in the accumulation would show
up as a factor of `steps`. The finite-difference check covers it.

### Quantisation and the codebook

The discrete branch is small.

```python
    def _quantize(self, z: np.ndarray):
        if self.codebook_ is None:
            raise ValueError("the codebook is not initialised")
        codes = _sqdist(z.reshape(-1, z.shape[-1]),
                        self.codebook_).argmin(axis=1)
        codes = codes.reshape(z.shape[:2])
        return codes, self.codebook_[codes]
```

`_sqdist` computes squared Euclidean distances by the expansion
\(\lVert z\rVert^2+\lVert e\rVert^2-2z^{\top}e\), which is cheaper than
materialising the difference for every pair. The codebook update is an EMA over
the assigned frames.

```python
        for index in range(self.codebook_size):
            members = flat[codes == index]
            if len(members):
                self.codebook_[index] = (
                    self.decay * self.codebook_[index]
                    + (1.0 - self.decay) * members.mean(axis=0))
```

The loop is over codes, not frames, so it is linear in the codebook size plus
the number of frames. Empty codes are left untouched; a production system
should reseed them, because an empty code is capacity that never comes back.
The codebook is initialised from a random sample of encoded training frames in
`initialize`, which sets the scale before the first EMA update.

### Evaluation

The accuracy method handles both candidate pools.

```python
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
```

The global pool already has candidates on the last axis, so the sort is a
direct `argsort` over that axis. The batch pool has candidates on axis one, so
the result is transposed to put positions in the middle before slicing top-k.
The `target` is a sequence id in the batch case and a flattened frame id in the
global case. Mixing those two conventions is the easiest way to get a plausible
but wrong accuracy, which is why the two branches are kept explicitly separate.

### What the demo asserts

The demo checks the claim of each variant, not just that it runs.

```python
        assert np.all(accuracy > untrained)
        assert model.loss_[0] > model.loss_[-1]
        threshold = 0.05 if variant == "infonce_cpc" else 0.5
        assert accuracy.mean() > threshold
```

Every variant must beat its untrained encoder at every step and reduce its
loss. The threshold is lower for the global pool because 256 candidates make
the task much harder; its top-5 accuracy, reported separately, is the fairer
comparison. The context-free baseline uses the current latent as the prediction
and reaches 0.005, so the gain is not coming from the encoder alone. The VQ
section asserts that at least eight codes are used, the perplexity is above
two, and the codes are integers in range. The gradient section checks a sample
of every parameter array against central differences.

## Complexity

Let \(B\) be the batch size, \(T\) the sequence length, \(D\) the input
dimension, \(H\) the latent dimension, \(L\) the context length, \(K\) the
number of prediction steps, and \(C\) the codebook size. One full-batch epoch
costs \(O(BTDH)\) for the encoder, \(O(BTLH)\) for the context, and
\(O(BTKH^2)\) for the heads. The batch InfoNCE adds \(O(B^2TKH)\) for the
logits and their gradients. The total is
\(O(BT(DH+LH+KH^2)+B^2TKH)\), which is linear in the batch for fixed \(H\)
except for the contrastive term.

The global-pool variant is the expensive branch: for each of \(K\) steps it
compares \(BT\) contexts with \(BT\) candidates, so the logits cost
\(O(KB^2T^2H)\). That is quadratic in both batch and length. The demo's
\(B=16\), \(T=16\), \(H=8\), \(K=4\) gives about two million multiply-adds per
epoch, which is small, but a production run would use a queue or a sampled
negative pool rather than the full batch.

The recurrent predictor costs \(O(BTKH^2)\) for the forward pass and the same
for the backward pass, with \(O(BTH)\) memory for the cached states. VQ-CPC
adds \(O(BTCH)\) for the nearest-code search and \(O(BT H+CH)\) for the EMA
update. Memory for the base variant is \(O(BTH+B^2T)\) per step; the global
variant needs \(O(B^2T^2)\) for its logits, which is the reason it is the first
thing to batch or sample when the sequences get long.

The demo's operation counts are 16 training and 16 test sequences, length 16,
8 dimensions, 8 latent dimensions, a context of 3, 4 prediction steps, 32
codes, 800 epochs, 256 candidates in the global pool, 25 malformed calls. The
exact wall-clock time is machine-dependent and is not part of the contract.

## Failure modes

1. **The dot product rewards norm, not direction.** An unnormalised critic
   compares \(p^{\top}z\), so a large-norm target can beat a closer small-norm
   one. In an earlier version of the demo, amplitudes varied by \pm30% and the
   base accuracy fell from 0.99 to 0.43 even though the prediction error was
   tiny. Diagnose by comparing the dot-product ranking with a cosine ranking;
   normalise the targets or use `infonce_cpc`.

2. **Batch negatives can be solved by identifying the sequence.** With a small
   number of training sequences, the model can memorise each sequence's phase
   instead of learning the dynamics. Training loss collapses while held-out
   phases fail. The fix is more sequences, hard negatives from the same
   sequence, a stop-gradient target encoder, or an evaluation that holds out
   whole trajectories. The demo holds out phases and reports the untrained
   baseline so this failure is visible.

3. **A global pool is ambiguous when the data repeats.** A periodic sequence has
   frames that are almost identical at different times. A 256-way pool then
   contains several correct-looking negatives, and top-1 understates the
   representation. The demo's global variant reaches 0.227 top-1 but 0.895
   top-5. Report top-k and inspect the candidate set before concluding that the
   encoder is bad.

4. **VQ codebooks collapse.** If the codebook starts too small, a few codes
   absorb every frame, the target loses information, and the loss stalls near
   \(\log B\). The demo initialises the codebook from encoded training frames;
   monitor the number of used codes and the perplexity. A commitment term,
   EMA decay and periodic reseeding of empty codes are the usual remedies.

5. **The learned temperature runs away.** In the normalised variant the
   temperature fell to about 0.0017, making the logits large and the softmax
   nearly one-hot. That is not automatically wrong, but it makes gradients
   sensitive and can saturate. Clip the gradient, bound the temperature, or use
   a fixed temperature when the negative pool is small.

6. **A linear encoder cannot represent heterogeneous dynamics.** The demo uses
   one frequency. With four frequencies and a linear encoder, the model can
   only learn a compromise, and accuracy falls. A GRU, a temporal convolution
   or a Transformer is the right fix; the objective does not change. Diagnose
   by fitting a linear probe per frequency or by comparing with an oracle
   predictor.

7. **The context is too short for the dynamics.** A three-frame kernel cannot
   see a slow oscillation, and a one-step predictor cannot learn a long
   dependency. The context length and the number of steps are the two capacity
   knobs. Plot accuracy against \(k\): a sharp drop at the first step that the
   context cannot see is the signature.

8. **No stop-gradient can collapse the representation.** When the same encoder
   produces both the prediction and the target, the loss can be reduced by
   shrinking all latents or by making them identical. Normalisation, a
   stop-gradient on the target, or a momentum target encoder prevents this.
   The base variant keeps gradients on both sides; the demo's normalised
   variant is the safer default for a new dataset.

9. **The evaluation pool changes the meaning of accuracy.** Batch accuracy asks
   "which sequence is this?", while a same-sequence pool asks "which time is
   this?". The first can be high from sequence identity alone; the second tests
   temporal prediction. Report both, and state the chance level. The demo's
   batch chance is 1/16 and its global chance is 1/256.

10. **A small batch makes the bound loose.** InfoNCE with 16 negatives is a
    weak estimate of mutual information, and the gradient is noisy. The bound
    improves with more negatives, but more negatives also make the task harder
    and the logits matrix larger. A queue decouples the two; a larger batch is
    the simplest fix when memory allows.

## Applications

- **Speech representation.** wav2vec and wav2vec 2.0 use CPC-style objectives
  on raw audio; vq-wav2vec adds a discrete codebook so a language model can be
  trained on the codes. The context is a convolutional stack and the negatives
  come from masked or future frames.
- **Video and images.** CPC on frames predicts future latents and learns
  representations that transfer to classification with few labels. The image
  variant treats patches as a sequence and predicts the next patch's latent.
- **Reinforcement learning.** A CPC auxiliary loss gives an agent a compact
  state representation from observations; predicting future latents is a
  self-supervised signal that does not need rewards. It is particularly useful
  when the reward is sparse.
- **Time series and sensors.** Wearable, industrial and medical sequences have
  abundant unlabelled data and a natural prediction horizon. CPC learns
  features before a small labelled fine-tuning set.
- **Recommender sequences.** A user's interaction history is a sequence of item
  embeddings; predicting the next item's latent with in-batch negatives is a
  cheap pretraining task for a ranker.
- **Genomics and text.** Nucleotide or token sequences can be encoded and
  predicted at multiple horizons; the objective is the same, and the negative
  pool can be sampled from a corpus.
- **Where it is a trap.** Independent tabular rows have no temporal structure,
  so there is nothing for the context to predict. Tiny batches make the bound
  weak. A deterministic low-dimensional system may be solved by a linear
  predictor, and a task that needs calibrated probabilities should not use an
  InfoNCE score as one. Finally, a batch of sequences from different
  distributions can teach the model to identify the distribution rather than
  the dynamics.

## References

- van den Oord, Li and Vinyals (2018), *Representation Learning with
  Contrastive Predictive Coding*. The original objective, the InfoNCE bound
  and the speech experiments.
- Baevski, Zhou, Mohamed and Auli (2020), *wav2vec 2.0: A Framework for
  Self-Supervised Learning of Speech Representations*. Masked latent
  prediction with a quantised target and a contrastive loss.
- Schneider, Baevski, Collobert and Auli (2019), *wav2vec: Unsupervised
  Pre-training for Speech Recognition*. The convolutional CPC encoder for
  speech.
- Baevski, Schneider and Auli (2019), *vq-wav2vec: Self-Supervised Learning of
  Discrete Speech Representations*. The discrete codebook and the straight-
  through estimator used by `vqvae_cpc`.
- van den Oord, Vinyals and Kavukcuoglu (2017), *Neural Discrete Representation
  Learning*. The VQ-VAE codebook, commitment loss and EMA updates.
- Poole, Ozair, van den Oord, Alemi and Tucker (2019), *On Variational Bounds of
  Mutual Information*. The family of bounds that contains InfoNCE and explains
  its finite-batch behaviour.
- Henaff (2020), *Data-Efficient Image Recognition with Contrastive Predictive
  Coding*. CPC on image patches and the effect of the prediction horizon.
- Chen, Kornblith, Norouzi and Hinton (2020), *A Simple Framework for
  Contrastive Learning of Visual Representations*. The normalised temperature-
  scaled critic that `infonce_cpc` follows.
- He, Fan, Wu, Xie and Girshick (2020), *Momentum Contrast for Unsupervised
  Visual Representation Learning*. The queue and momentum encoder that make a
  large negative pool affordable.
- Liu, Zhang, Hou, Wang and Li (2021), *Self-supervised Learning: Generative or
  Contrastive*. A survey that places CPC among the generative and contrastive
  families.
