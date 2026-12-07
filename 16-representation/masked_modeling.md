# Masked modelling — hide part of the input, predict it back

Masked modelling turns an unlabelled sequence into a supervised problem by
corrupting it and asking the model to undo the corruption. The label is the
input, so no annotation is needed; the difficulty is choosing a corruption
that cannot be solved by copying. BERT masks tokens and predicts them from
both sides. RoBERTa changes the mask every epoch. ELECTRA replaces tokens with
plausible samples and asks a discriminator to spot the replacements. MAE hides
most of an image's patches and reconstructs them from the visible ones. A
denoising autoencoder adds noise instead of hiding anything.

This atom implements all five behind three classes. `MaskedLanguageModel`
covers `bert_mlm` and `roberta`; `Electra` covers `electra`; `MaskedAutoencoder`
covers `mae` and `denoising_ae`. The language models share one windowed
bag-of-context encoder, and the autoencoders share one patch encoder. The
encoder is deliberately not a Transformer: a full attention stack already has
its own atom in chapter 12, and the subject here is the masking objective.

The demo builds a cyclic-shift corpus and a synthetic patch dataset. On the
corpus, static BERT masks reach 1.000 training accuracy and 0.417 on held-out
sequences, while dynamic RoBERTa masks reach 0.953 and 0.875. The ELECTRA
discriminator reaches 0.972 balanced accuracy with recall 1.000 and specificity
0.944. MAE reconstructs masked patches with MSE 0.0195 against a per-position
mean baseline of 0.9414, and the denoising autoencoder reduces a noisy input's
MSE from 0.2484 to 0.0208. The demo also checks the 80/10/10 corruption
fractions, a sample of analytic gradients against finite differences, determinism,
and 39 malformed calls.

## Intuition

A language model trained on next-token prediction only ever sees the left
context. A masked model sees both sides at once, which is why BERT's
representations transfer so well to tasks that need the whole sentence. The
cost is that the mask token does not exist at fine-tuning time, so the model
must not become dependent on it.

Suppose 15% of the tokens are replaced by `[MASK]` and the model is asked to
recover them. The task is easy to cheat: if the model only ever sees `[MASK]`
during pretraining, it can learn a special "predict the missing word" mode and
ignore the token at every other position. At fine-tuning there is no `[MASK]`,
so that mode is useless. BERT's fix is the 80/10/10 split: 80% of the chosen
positions become `[MASK]`, 10% become a random token, and 10% stay unchanged.
The model cannot tell which positions are the ones being scored, so it must
keep a good representation of every token.

Static masks create a second, subtler leak. If the same positions are masked
every epoch, a small model can memorise the answer for each fixed
(sequence, position) pair instead of learning the rule. The gradient at a
masked position always sees the same context, so the loss can go to zero
without a generalising solution. RoBERTa's dynamic masking resamples the
positions every epoch, which makes memorisation useless: the model has to
solve a fresh subset each time. The demo makes the difference visible on a
tiny corpus: static masks reach 1.000 on the training views and 0.417 on new
sequences; dynamic masks reach 0.953 and 0.875. The gap is the point.

ELECTRA changes the question. Instead of asking "what token belongs here?", it
asks "was this token replaced?" for every position. The generator is a small
masked language model; it proposes a replacement at a sampled position, and
the discriminator sees the resulting sequence and scores all \(T\) positions.
A masked language model gets a learning signal from \(k\) positions per
sequence; the discriminator gets one from all \(T\). That density is why
ELECTRA can match BERT with less compute. The catch is that the generator must
be weaker than the discriminator: if the generator is perfect, every token is
original, every label is zero, and the discriminator has nothing to learn.

MAE inverts the usual autoencoder. A standard autoencoder compresses
everything and reconstructs everything; the bottleneck is the dimension. MAE
removes 75% of the patches and shows only the remaining 25% to the encoder.
The bottleneck is the missing information itself, which is much harder to
bypass. The decoder is shallow and cheap because the hard work happens in the
encoder: to reconstruct a masked patch, the encoder must infer the global
structure from four visible patches. If the encoder saw the masked patches,
even through a skip connection, the task would collapse to copying.

A denoising autoencoder is the same idea with a different corruption. Every
patch is visible, but each is corrupted by Gaussian noise; the model
reconstructs the clean image. The bottleneck is the noise, and the model
learns a manifold on which the clean data lies. MAE's masking is a harsher
corruption than Gaussian noise because the missing patches carry no
information at all, which is why MAE can use a much larger corruption rate.

The encoder in this file is a windowed bag of neighbours, not self-attention.
For position \(i\) it averages the embeddings of the tokens within two steps
and adds a position embedding. That is enough to make the cyclic-shift corpus
learnable, and it keeps the file focused on the objectives. A real system
would swap in a Transformer; the loss, the corruption policy and the gradient
checks would not change.

## Variants

| variant | corruption | scored positions | loss | encoder sees |
|:--|:--|:--|:--|:--|
| `bert_mlm` | 15% masked, 80/10/10 | masked only | token CE | corrupted sequence |
| `roberta` | same, resampled each epoch | masked only | token CE | corrupted sequence |
| `electra` | generator samples | all positions | weighted BCE | replaced sequence |
| `mae` | 75% of patches hidden | hidden patches | patch MSE | visible patches only |
| `denoising_ae` | Gaussian noise | all patches | patch MSE | noisy patches |

- **`bert_mlm`** — the original recipe. Masks are sampled once per sequence
  and stored, so every epoch sees the same corrupted input. Pick it when the
  corpus is large enough that mask memorisation is not a concern, or when you
  want the preprocessing cost to be paid once. The demo's static model
  overfits the training views but still recovers 41.7% of tokens on unseen
  sequences, which is better than chance (6.25%) but far from the dynamic
  result.
- **`roberta`** — the same objective with fresh masks and fresh 80/10/10 draws
  every epoch. Pick it for small corpora, long training runs, or any setting
  where the model has enough capacity to memorise. It costs one mask sample
  per sequence per epoch, which is negligible next to the forward pass. The
  demo's dynamic model reaches 0.875 on held-out sequences.
- **`electra`** — replaced-token detection. A small generator is trained for
  `gen_epochs`, frozen, and then used to propose replacements while a wider
  discriminator learns to spot them. Pick it when compute is the constraint:
  the discriminator's loss covers every position, not just the masked ones.
  The generator should be roughly a quarter to a half of the discriminator's
  width; a generator that is too strong makes the task impossible.
- **`mae`** — masked autoencoding. The encoder sees only the visible patches;
  the decoder reconstructs every position but the loss is applied only to the
  hidden ones. Pick it for images, audio spectrograms, point clouds, or any
  modality where a mask token would be awkward. The 75% ratio is the paper's
  default; it is high enough that interpolation from neighbours cannot solve
  the task.
- **`denoising_ae`** — the classical denoising objective. Every patch is
  visible but noisy; the model reconstructs the clean image. Pick it when the
  corruption you expect at test time is noise rather than missing data, or as
  a baseline for MAE. It is also the easier optimisation problem: the encoder
  sees all \(P\) patches, so the gradient is denser.

All five share the same pattern: corrupt, encode, predict, and apply the loss
only where the corruption happened. They differ in what is corrupted, what the
model is asked to output, and how the loss is weighted.

## Derivation

### The masked language modelling objective

Let \(x=(x_1,\dots,x_T)\) be a sequence of token ids from a vocabulary of size
\(V\), and let \(M\subseteq\{1,\dots,T\}\) be the set of masked positions with
\(|M|=k\). The corrupted input is \(\tilde{x}\). The model assigns a
probability to every vocabulary item at every masked position, and the loss is
the mean negative log-likelihood of the true tokens:

$$
\mathcal{L}_{\mathrm{MLM}}(\theta)
= -\frac{1}{|M|}\sum_{i\in M}
\log p_\theta(x_i\mid\tilde{x}).
\qquad (1)$$

The mean, rather than the sum, keeps the gradient scale independent of the
mask ratio. It also makes the loss comparable across sequences with different
mask counts. In this implementation \(k=\mathrm{round}(0.15\,T)\), with a minimum
of one, so a 16-token sequence masks two positions.

### The corruption policy

Each masked position is corrupted independently. Draw
\(u_i\sim\mathrm{Unif}(0,1)\) and a random token
\(r_i\sim\mathrm{Unif}(V\setminus\{x_i\})\), then set

$$
\tilde{x}_i=
\begin{cases}
m & u_i<0.8,\\
r_i & 0.8\le u_i<0.9,\\
x_i & u_i\ge 0.9,
\end{cases}
\qquad (2)$$

where \(m\) is the mask id, a reserved row of the embedding table. The random
branch samples from \(V-1\) tokens and skips the original, so the replacement
is always a genuine alternative. The keep branch leaves the token untouched;
the model still has to predict it, but it can do so by copying the input. That
is intentional: the copy path is only 10% of the positions, and it stops the
model from assuming that every scored position is a mask.

The three branches are sampled independently per position, so a sequence can
contain a mixture of masks, random tokens and originals. In the demo, 2,000
draws give 0.796 mask, 0.102 random and 0.101 keep, which is within sampling
error of the target.

### The encoder and the softmax head

The encoder is a single-layer bag of neighbours. For position \(i\), let
\(N(i)=\{j:0<|j-i|\le w\}\) be the indices within window \(w\). Then

$$
c_i = E_{x_i}
+ \frac{1}{|N(i)|}\sum_{j\in N(i)} E_{x_j}
+ P_i,
\qquad
h_i=\tanh(W_1 c_i+b_1),
\qquad (3)$$

where \(E\in R^{(V+1)\times d}\) is the token embedding table (the extra row
is the mask), \(P\in R^{T\times d}\) is the position embedding, and
\(W_1\in R^{d\times d}\). The context vector is the token itself plus the
mean of its neighbours plus its position. At the boundaries the neighbour set
is smaller, so the mean is taken over however many neighbours exist. The mask
token has its own embedding row, which is how the model represents "something
was removed here".

The output head is untied from the embedding table. A separate matrix
\(W\in R^{d\times V}\) and bias \(b\in R^{V}\) produce logits, and a softmax
turns them into probabilities:

$$
p_\theta(x_i=v\mid\tilde{x})
=
\frac{\exp(h_i^\top W_v+b_v)}
{\sum_{u=1}^{V}\exp(h_i^\top W_u+b_u)}.
\qquad (4)$$

Tying the head to the embedding table is common in large models and saves
\(dV\) parameters. This implementation leaves them untied because the demo is
small and the extra capacity makes the optimisation easier to reason about.

### The gradient

Let \(z_i=h_i^\top W+b\) be the logit vector at position \(i\) and
\(e_{x_i}\) the one-hot vector of the true token. The cross-entropy gradient
with respect to the logits is the predicted distribution minus the target:

$$
\frac{\partial\mathcal{L}_{\mathrm{MLM}}}{\partial z_i}
=
\frac{1}{|M|}
\left(p_\theta(\cdot\mid\tilde{x})-e_{x_i}\right).
\qquad (5)$$

The \(1/|M|\) factor is the mean in equation (1). The gradient reaches the
encoder only through the masked positions: `dc` is zero everywhere else in
the code. That is why the visible positions cost a forward pass but no
backward pass through the head, and it is the first place a naive
implementation goes wrong. If you forget the division by \(|M|\), the
gradient is \(k\) times too large and the learning rate that worked for one
mask ratio fails for another.

### Static versus dynamic masks

BERT samples the mask set once, during preprocessing, and stores the corrupted
sequences. RoBERTa samples a new set every epoch. Formally, for sequence \(s\)
and epoch \(e\),

$$
M_s^{(e)}=
\begin{cases}
M_s & \text{static (BERT)},\\
\sim\mathrm{Unif}\{M\subseteq[T]:|M|=k\} & \text{dynamic (RoBERTa)}.
\end{cases}
\qquad (6)$$

where \([T]=\{1,\dots,T\}\). With a static mask, the training objective is a
sum of \(|M|\) fixed classification problems per sequence. A model with
enough capacity can lower the loss by storing the answer for each pair
\((s,i)\) rather than learning the function that maps context to token. The
demo makes this concrete: 32 training sequences, two masked positions each,
64 fixed answers. The static model fits all 64 (training accuracy 1.000) but
recovers only 41.7% of the tokens when the same sequences are masked
differently. The dynamic model sees a fresh subset every epoch, cannot
memorise a fixed answer key, and reaches 87.5% on held-out sequences.

The cost of dynamic masking is one extra mask sample per sequence per epoch.
The benefit is that the model cannot distinguish the training distribution
from the evaluation distribution: both are fresh draws from the same masking
process.

### ELECTRA: replaced-token detection

ELECTRA trains two models. A generator \(G\), a small masked language model,
is trained with equation (1). At each step a set of positions is sampled, the
generator's input is corrupted with the 80/10/10 policy, and a token
\(\hat{x}_i\sim p_G(\cdot\mid\tilde{x})\) is sampled at every selected
position. The discriminator \(D\) sees the sequence with those samples in
place and predicts, for every position, whether the token is original or
replaced.

The combined objective is

$$
\min_{G}\ \mathcal{L}_{\mathrm{MLM}}(G)
\;+\;
\min_{D}\ \mathrm{E}_{x}\,
\mathcal{L}_{\mathrm{RTD}}\bigl(D(G(x))\bigr),
\qquad (7)$$

with the discriminator's loss treated as a constant when differentiating the
generator. In the paper both models are trained jointly; here the generator is
trained first and then frozen. That is a deliberate simplification, and it
also makes the asymmetry explicit: the generator is a proposal mechanism, not
a competitor.

The discriminator loss is a weighted binary cross-entropy over all \(T\)
positions. Let \(y_i=1[\hat{x}_i\ne x_i]\) be the replacement label and
\(s_i=h_i^\top w+b\) the discriminator score. Then

$$
\mathcal{L}_{\mathrm{RTD}}
=
-\sum_{i=1}^{T}
\frac{w(y_i)}{\sum_{j=1}^{T}w(y_j)}
\left[
y_i\log\sigma(s_i)
+(1-y_i)\log(1-\sigma(s_i))
\right],
\qquad (8)$$

with \(w(y)=1+(\lambda-1)y\) and \(\lambda=5\). The weight compensates for the
low replacement rate: with two sampled positions out of 16 and a generator
that is right most of the time, only about 9% of positions are positive. An
unweighted loss can reach a low value by predicting "original" everywhere.
The weighted loss makes a positive count five times as much as a negative, and
the normalisation by the sum of weights keeps the gradient scale stable.

The demo reports recall on replaced tokens, specificity on originals, and
their mean. Accuracy alone is misleading here: an all-original classifier
scores 87.5% accuracy but has zero recall and a balanced accuracy of 0.5. The
trained discriminator reaches recall 1.000 and specificity 0.944, for a
balanced accuracy of 0.972.

### MAE: masked autoencoding

An image is a set of \(P\) patches, each a vector in \(R^{d_p}\). A subset
\(V\subseteq\{1,\dots,P\}\) is visible and the rest, \(M\), is hidden. The
encoder sees only the visible patches and pools them into one latent vector:

$$
z=\frac{1}{|V|}\sum_{i\in V}\tanh(W_e x_i+b_e).
\qquad (9)$$

The mean pool is the simplest function that is invariant to the order of the
visible patches. It is also the first place information is lost: the encoder
does not record which patches were visible, only their average. The decoder
gets the latent back at every position, concatenated with a learned position
embedding \(p_i\):

$$
\hat{x}_i
=
W_2\tanh\left(
W_1\begin{bmatrix}z\\ p_i\end{bmatrix}+b_1
\right)+b_2.
\qquad (10)$$

The position embedding tells the decoder which patch it is reconstructing, but
not which patches the encoder saw. That asymmetry is deliberate: the latent
must carry the global structure, and the decoder cannot recover the missing
patches by looking at them.

The loss is applied only to the hidden patches:

$$
\mathcal{L}_{\mathrm{MAE}}
=
\frac{1}{|M|\,d_p}
\sum_{i\in M}\lVert\hat{x}_i-x_i\rVert_2^2.
\qquad (11)$$

The \(1/(|M|d_p)\) normalisation makes the loss the mean squared error per
coordinate over the hidden set, independent of the mask ratio. MAE uses a 75%
mask ratio by default: four visible patches out of sixteen. The paper's
ablation finds that a high ratio is what forces the encoder to reason globally
rather than interpolate from nearby patches; at a low ratio the task is close
to copying.

### Denoising autoencoders

A denoising autoencoder keeps every patch but corrupts each one with Gaussian
noise. With \(\epsilon_i\sim N(0,I)\) and noise scale \(\sigma\),

$$
\mathcal{L}_{\mathrm{DAE}}
=
\mathrm{E}_{x}\,\mathrm{E}_{\epsilon}
\left[
\frac{1}{P d_p}
\sum_{i=1}^{P}
\lVert f(x_i+\sigma\epsilon_i)-x_i\rVert_2^2
\right].
\qquad (12)$$

The model is asked to recover the clean patch from a noisy one. The noise
forces the encoder to learn a manifold on which the clean data lies: directions
off the manifold are the ones the noise excites, and the reconstruction
projects them back. Unlike MAE, the encoder sees every patch, so the gradient
is denser and the optimisation is easier. The demo uses \(\sigma=0.5\) at
evaluation and \(\sigma=0.4\) during training, which keeps the test noise
slightly outside the training distribution.

### The reconstruction gradient

For the MAE loss in equation (11), the gradient with respect to a
reconstruction is

$$
\frac{\partial\mathcal{L}_{\mathrm{MAE}}}{\partial\hat{x}_i}
=
\frac{2}{|M|d_p}\left(\hat{x}_i-x_i\right).
\qquad (13)$$

The factor two comes from differentiating the square; the denominator is the
number of coordinates in the masked set, not the whole image. In the code this
is the line `2.0 * difference / difference.size`, where `difference` already
contains only the target patches. The gradient then flows through the decoder,
through the mean pool, and into the encoder. The mean pool's derivative is a
sum over the decoder positions followed by a division by \(|V|\); the code
does the sum in `d_latent` and the division in `d_hidden`.

## Code walkthrough

The file has three layers: the corruption helpers, the language-model
encoders, and the patch autoencoder. Read it in that order.

### The corruption policy

`_corrupt` is the entry point for every language-model variant. It takes a
sequence, the chosen positions and an RNG, and returns a corrupted copy plus
one label per position.

```python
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
```

The non-obvious line is `if replacement >= sequence[position]`. Sampling
uniformly from \(V-1\) and then skipping the original is the
standard way to draw from \(V\setminus\{x_i\}\) without a rejection loop. If
you sample from \(V\) and allow the original, the random branch sometimes
produces an unchanged token, which silently turns 10% of the random draws into
keep draws and weakens the corruption.

### Static and dynamic masks

`MaskedLanguageModel.fit` is the only place where the two variants diverge.
The static branch builds every view once, stores it in `self.static_view`, and
reuses it for all epochs.

```python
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
```

The dynamic branch, immediately above it in the file, calls `make_view` inside
the epoch loop instead. That is the whole difference between BERT and RoBERTa
masking: one call site moved by three lines. The `strict=True` on `zip` is not
decoration; it turns a length mismatch into an exception instead of silently
dropping the tail of the corpus.

### The masked cross-entropy gradient

`_masked_grads` is shared by the masked language model and the ELECTRA
generator. The generator is simply a narrower model trained for fewer epochs.

```python
    dlogits = probabilities.copy()
    dlogits[np.arange(len(positions)), target] -= 1.0
    dlogits /= len(positions)
    dc = np.zeros_like(c)
    dc[positions] = dlogits @ W2.T
    grads = encoder.backward(dc, corrupted, c, hidden)
    grads["W2"] = hidden[positions].T @ dlogits
    grads["b2"] = dlogits.sum(axis=0)
    return loss, grads
```

`dlogits` starts as the predicted distribution, subtracts one from the true
class, and divides by the number of masked positions. The scatter into `dc` is
sparse: only the masked rows receive a gradient. This is the code form of
equation (5), and the division is the code form of the mean in equation (1).

### The discriminator

The discriminator's loss is the weighted BCE of equation (8). The weight and
the normalisation are the two lines that matter.

```python
        weights = 1.0 + (self.pos_weight - 1.0) * labels
        bce = -(labels * np.log(probabilities + 1e-12)
                + (1.0 - labels) * np.log(1.0 - probabilities + 1e-12))
        loss = float(np.sum(weights * bce) / weights.sum())

        dlogits = (probabilities - labels) * weights / weights.sum()
```

The denominator is `weights.sum()`, not `len(labels)`. That makes the loss a
weighted mean, and it makes the gradient scale independent of how many
positions happen to be positive in a batch. If you divide by the number of
positions instead, a batch with many replacements produces a much larger
gradient than a batch with few, and the learning rate becomes a function of
the generator's accuracy.

### Freezing the generator

`Electra.fit` is two loops with no shared state except the RNG. The first loop
trains the generator; the second trains the discriminator and never touches
the generator's parameters.

```python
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
```

The freeze is the absence of a call: after the first loop ends, nothing calls
`self.generator.step` again. The 20 generator epochs are deliberately short.
A generator trained to convergence would sample the original token almost
every time, the positive rate would collapse, and the discriminator would have
almost no positives to learn from.

### Building a detection view

`_detect_view` turns a clean sequence into a discriminator input and a label
vector. The label is a comparison, not the generator's internal 80/10/10
choice.

```python
        replaced = corrupted.copy()
        labels = np.zeros(self.length)
        for row, position in enumerate(positions):
            token = int(rng.choice(self.vocab, p=distributions[row]))
            replaced[position] = token
            labels[position] = float(token != sequence[position])
        return replaced, labels
```

If the generator samples the original token, the label is zero and the token
stays in place. That is correct: the discriminator should see original tokens
as negatives even when they were selected for replacement. The 80/10/10
corruption is only used to build the generator's input; the discriminator
always sees sampled vocabulary items, never the mask token.

### The MAE encoder and decoder

`MaskedAutoencoder.encode` is the whole architecture in five lines. The
encoder projects the visible patches and averages them; the decoder broadcasts
the latent to every position and concatenates the position embeddings.

```python
        hidden = np.tanh(image[visible] @ self.We + self.be)
        latent = hidden.mean(axis=0)
        decoder_in = np.concatenate(
            [np.tile(latent, (self.patches, 1)), self.P], axis=1)
        decoder_hidden = np.tanh(decoder_in @ self.W1 + self.b1)
        reconstruction = decoder_hidden @ self.W2 + self.b2
```

`image[visible]` is the line that makes the task hard. The encoder never sees
the masked patches, so it cannot copy them; the only route to the loss is
through the global structure that the visible patches reveal. `np.tile`
repeats the same latent for all \(P\) decoder positions; the position
embedding is what lets one shared decoder produce different outputs at
different positions.

### The mean-pool gradient

The decoder produces a reconstruction at every position, but only the target
positions contribute to the loss. The gradient through the mean pool is the
sum over decoder positions followed by the division by the number of visible
patches.

```python
        d_decoder_in = d_decoder @ self.W1.T
        d_latent = d_decoder_in[:, :self.dim].sum(axis=0)
        dP = d_decoder_in[:, self.dim:]

        d_hidden = np.tile(d_latent / len(visible), (len(visible), 1))
```

The sum in `d_latent` collects the gradient from all \(P\) decoder positions,
including the ones that were not in the loss; those rows of `d_decoder` are
zero, so they contribute nothing. The division by `len(visible)` is the
derivative of the mean. If you forget it, the encoder receives \(|V|\) times
too much gradient and the encoder and decoder learn at different rates.

### The synthetic patches

`_patch_images` builds data with a known low-dimensional structure. Every
patch is a per-position base plus a shared linear mixing of a two-dimensional
latent.

```python
    latent = rng.normal(size=(count, 2))
    mixing = rng.normal(scale=1.0 / np.sqrt(2.0), size=(patch_dim, 2))
    base = rng.normal(scale=0.2, size=(patches, patch_dim))
    images = base[None] + (latent @ mixing.T)[:, None, :]
    images += rng.normal(scale=0.02, size=images.shape)
    return images
```

The same `mixing` is used at every position, which is what makes the masked
patches predictable from any four visible ones: four patches give sixteen
equations for two unknowns. If each position had its own mixing matrix, the
linear decoder would need position-dependent weights and the task would be
much harder. The per-position `base` is what makes the mean baseline strong;
without it, a model could beat the baseline by predicting zero.

### The claim in one place

The demo's central comparison is three assertions. The static model fits its
stored views exactly and fails on fresh ones; the dynamic model does not.

```python
    assert static_train == 1.0
    assert static_test < 0.7
    assert dynamic_train > 0.85 and dynamic_test > 0.85
```

`static_train` is measured on `static.static_view`, the exact corrupted inputs
used during training, which is why it can reach 1.0. `static_test` uses fresh
views of the same sequences, which is the fair test of the rule. The dynamic
model is evaluated on fresh views for both train and test, because it never
saw a fixed view in the first place.

## Complexity

Let \(T\) be the sequence length, \(V\) the vocabulary size, \(d\) the model
width, \(w\) the window radius, \(k\) the number of masked positions per
sequence, \(n\) the number of sequences and \(E\) the number of epochs.

For the masked language model, the parameters are the token table
\((V+1)d\), the position table \(Td\), the encoder \(d^2+d\), and the head
\(dV+V\). The total is \(O(d(V+T+d))\). A forward pass costs
\(O(Twd+Td^2+kdV)\): the neighbour mean is \(O(Twd)\), the encoder matrix is
\(O(Td^2)\), and the head is evaluated only at the \(k\) masked positions.
The backward pass is the same order. Training is
\(O(En(Twd+Td^2+kdV))\), and memory is \(O(Td+d^2+dV)\) per sequence.

ELECTRA pays for two encoders. With generator width \(d_g\) and discriminator
width \(d_d\), the parameters are
\(O(d_g(V+T+d_g)+d_d(V+T+d_d))\), and the discriminator's head is evaluated at
all \(T\) positions, not just \(k\). That is the trade: the discriminator
scores every position while the MLM scores only the masked ones, so it
produces about \(T/k\) times as many labels per sequence. With \(V=d\) the
two heads cost roughly the same, but the discriminator's labels are noisier
because they depend on the generator. The demo therefore trains the
discriminator for 400 epochs and the generator for 20.

For the autoencoders, let \(P\) be the number of patches, \(d_p\) the patch
dimension, \(d\) the latent width, \(e\) the decoder width and \(q\) the
position-embedding dimension. The parameters are
\(O(d_p d+Pq+e(d+q+d_p))\). The MAE forward pass is
\(O(|V|d_p d+Pe(d+q+d_p))\): the encoder touches only the visible patches, while
the decoder touches all \(P\). The DAE forward pass replaces \(|V|\) with
\(P\), so it is more expensive per image but gets a gradient from every patch.
Each autoencoder run has 1,140 parameters and 7,680 updates; each MLM run has
1,072 parameters and 9,600 updates (the demo runs two); ELECTRA has 1,297
parameters and 13,440 updates.

For the language models the encoder matrix multiply dominates, not the
embedding lookup. The windowed neighbour mean is linear in \(w\), which is why
a larger window is cheap here but quadratic in a full attention layer. For the
autoencoders the decoder is the larger term: it touches all \(P\) positions
while the encoder touches only the visible ones. The head is the term that
grows with the vocabulary: \(kdV\) for the MLM, \(Td_d\) for the
discriminator, and no vocabulary at all for the autoencoders.

## Failure modes

1. **Mask leakage.** If the encoder can see the token it is asked to predict,
   the loss collapses and the representation is useless. The common version is
   a skip connection from the input to the decoder, or a "denoising"
   autoencoder that receives the clean image as a second input. The diagnostic
   is suspiciously fast convergence to near-zero loss. In this file the
   guarantee is structural: `image[visible]` never touches the hidden patches,
   and the MLM receives the mask id, not the original id.

2. **Static masks on a small corpus.** The model memorises the answer key and
   the training loss goes to zero while held-out accuracy stays low. The demo
   shows the extreme case: 1.000 training accuracy, 0.417 on fresh masks. The
   diagnostic is the gap between accuracy on the stored views and accuracy on
   fresh views; if it is large, switch to `roberta` or add data. A static mask
   is not wrong in itself, but it needs a corpus large enough that the model
   cannot store the answers.

3. **A generator that is too good.** In ELECTRA, a generator trained to
   convergence produces the original token almost every time. The positive
   rate falls, the discriminator sees mostly negatives, and recall collapses
   even though accuracy looks high. The diagnostic is to report recall and
   specificity separately, not just accuracy. The demo freezes the generator
   after 20 epochs and reports a 0.089 replacement rate; a generator trained
   for 40 epochs in the same setup produced a lower rate and weaker recall.

4. **Reconstruction without a bottleneck.** If the decoder can see the masked
   patches, or if the latent is as wide as the input, the autoencoder learns
   the identity and the loss says nothing about the representation. The
   diagnostic is to probe the latent: train a linear classifier on frozen
   features and compare with a random encoder. Reconstruction loss alone is
   not evidence of a useful representation.

5. **A strong mean baseline.** When the data has a large per-position mean,
   predicting the mean gets a respectable loss without learning anything about
   the latent. The demo's baseline is 0.9414, and a model that only learns the
   mean would look like it is working. The diagnostic is the ratio to the
   baseline, not the raw loss; the demo requires a tenfold improvement.

6. **Class imbalance in replaced-token detection.** With two sampled positions
   out of sixteen and a competent generator, positives are rare. An
   all-original classifier reaches 87.5% accuracy with zero recall. Accuracy
   is the wrong metric; balanced accuracy, or recall at a fixed specificity,
   is the right one.

## Applications

- **BERT and RoBERTa pretraining.** The standard recipe for transfer learning
  on text: pretrain with a masked objective, then fine-tune on the downstream
  task without the mask token. RoBERTa's dynamic masking is the better default
  for small corpora and long training runs. The encoder in this file is a
  stand-in; production systems use a Transformer with self-attention.
- **ELECTRA for compute-limited pretraining.** The discriminator's dense
  signal makes it a strong choice when you can afford a smaller model but not
  a long training run. The generator/discriminator asymmetry is the knob:
  shrink the generator until the replacement rate is in the range where the
  discriminator can learn.
- **MAE for vision and other patch modalities.** ViT pretraining, audio
  spectrograms, point clouds, and any setting where a mask token would be
  awkward. The 75% ratio and the asymmetric encoder/decoder are the parts to
  keep; the patch size and decoder depth are the parts to tune.
- **Denoising autoencoders for signal recovery.** When the corruption is noise
  rather than missing data, a DAE is the natural objective. It is also a
  useful baseline for MAE: if a DAE with the same capacity matches MAE on the
  downstream probe, the masking is not buying anything.
- **Where it is a trap.** Small corpora with static masks, decoders that can
  see the answer, and tasks where the corruption destroys the signal you need
  (for example, masking the one token that determines the label). Masked
  modelling is a pretraining objective, not a substitute for labels when the
  labels are cheap.

## References

- Devlin, Chang, Lee and Toutanova (2019), *BERT: Pre-training of Deep
  Bidirectional Transformers for Language Understanding*. The source of the
  80/10/10 policy and the masked language modelling objective.
- Liu et al. (2019), *RoBERTa: A Robustly Optimized BERT Pretraining
  Approach*. Dynamic masking, longer training, and the argument against
  next-sentence prediction.
- Clark, Luong, Le and Manning (2020), *ELECTRA: Pre-training Text Encoders as
  Discriminators Rather Than Generators*. Replaced-token detection and the
  generator/discriminator asymmetry.
- He et al. (2022), *Masked Autoencoders Are Scalable Vision Learners*. The
  75% mask ratio and the asymmetric encoder/decoder.
- Vincent, Larochelle, Bengio and Manzagol (2008), *Extracting and Composing
  Robust Features with Denoising Autoencoders*. The denoising objective and
  the manifold argument.
- Rogers, Kovaleva and Rumshisky (2020), *A Primer in BERTology: What We Know
  About How BERT Works*. The survey to read after the five papers above.
