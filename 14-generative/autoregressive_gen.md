# Autoregressive generation — the mask is the model

Every density can be written as a product of conditionals. Pick an order for
the variables, and the joint becomes one prediction problem per variable, each
conditioned on the ones before it. For images the order is raster: top-left to
bottom-right, one pixel at a time.

What makes this a family of architectures rather than one algorithm is the
constraint that a prediction may not see the future. That constraint is
enforced structurally — with a mask on the weights, or a triangular mask on the
attention scores — not with a penalty in the loss. A model that cheats during
training gets a beautiful likelihood and produces garbage, because at sampling
time the future does not exist yet.

The demo builds four causal networks over 4x4 binary images that hold one bar
of two pixels. There are only 24 such images, so the best possible
negative log-likelihood is $\log 24 = 3.178$, and every conditional probability
the model is asked for can be computed exactly by counting. That turns the
usual vague "the samples look plausible" into three hard numbers: how far the
likelihood is from the entropy, how far each conditional is from the counted
one, and how often an ancestral sample is a legal image.

## Intuition

Unrolling the image into a sequence is the whole trick. Pixel 7 is predicted
from pixels 1 to 6, pixel 8 from 1 to 7, and the network that does the
predicting is the same at every step. In the convolutional variants it is
literally the same filter everywhere, so "the pixel above" and "the pixel to
the left" mean the same thing in every corner of the image.

```
   1  2  3  4        to predict 11, the model may read
   5  6  7  8        1..10 and nothing else
   9 10 11 12        the mask removes 12..16 from every filter
  13 14 15 16

   type A mask        type B mask        two streams
   # # #              # # #              . # .
   # . .              # # #              # . .
   . . .              # # #              . . .
   sees 4 pixels      sees 9 taps        above + left
```

Three consequences follow, and they are the reason the family is still in use.

**Likelihood is exact.** No bound, no ELBO, no discriminator: the model assigns
a number to every image, and training maximises it directly. That makes it the
natural likelihood baseline for generative modelling, and the reason it appears
inside normalising flows (MAF, MADE) as the conditioner.

**Sampling is the training procedure run forwards.** Draw one pixel from its
conditional, write it into the image, and ask for the next. No noise schedule,
no reverse process, no extra network.

**The mask is a promise about what the model cannot know.** Whether it is kept
is a property of the computation graph, so it can be tested exactly: flip a
pixel and check that every earlier logit is bit-for-bit unchanged. The demo
does that and gets $0.0$ for all four variants, not $10^{-9}$.

## Variants

| Variant | Block | What it adds |
|:--|:--|:--|
| `pixelcnn` | 3x3 masked convolutions | the baseline: type A then type B |
| `gated_pixelcnn` | gated convolutions | multiplicative units instead of ReLU |
| `pixelcnn_pp` | two streams | 3x1 vertical, 1x3 horizontal, 1x1 centre |
| `masked_attention` | causal attention | one layer sees the whole prefix |

### `pixelcnn`

The original. A stack of 3x3 convolutions whose weights are multiplied by a
0/1 mask before use: the first layer sees the four neighbours strictly before
the pixel, later layers may also see the centre because the centre of a
*hidden* feature is not the pixel itself. ReLU between layers, one 1x1
convolution to a logit per pixel.

### `gated_pixelcnn`

Same masks, different nonlinearity:

$$h=\tanh(W_a h)\odot\sigma(W_b h) \qquad (1)$$

Two convolutions per layer instead of one, elementwise multiplied. The sigmoid
factor acts as a learned, input-dependent gate, which is what WaveNet and
PixelCNN++ use. It doubles the parameter count and, on this toy, buys nothing:
$3.420$ against $3.423$.

### `pixelcnn_pp`

PixelCNN++ replaces the 3x3 type-A mask with a factorisation into a vertical
stream and a horizontal stream. Each layer applies a 3x1 convolution over the
rows above and a 1x3 convolution along the current row, adds them, and at later
layers adds a 1x1 convolution of the centre. The point is that a bar's
orientation is easier to reason about when "above" and "left" are separate
channels rather than taps of one filter.

It is also the variant that loses here. Part of that is reach: each layer adds
one row and one column instead of two, so covering a 4x4 image takes five
layers where the plain mask takes three. But the depth table in the
failure-modes section shows that depth alone does not close the gap.

### `masked_attention`

The transformer route: flatten the image to 16 tokens, embed each pixel, and
let a single causal self-attention layer mix the prefix, followed by a small
MLP. Positional embeddings stand in for the convolution's translation
invariance. One layer can reach every earlier pixel, so its conditional error is
the smallest of the four — $0.015$ on average — at quadratic cost in the number
of pixels.

## Derivation

### The factorisation and its loss

For a fixed order $x_1,\dots,x_n$ the chain rule is exact:

$$p(x)=\prod_{t=1}^{n}p(x_t\mid x_{<t}) \qquad (2)$$

so maximum likelihood is a sum of per-pixel classification losses:

$$\mathcal{L}(\theta)=-\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{n}
\log p_\theta(x_{i,t}\mid x_{i,<t}) \qquad (3)$$

For binary pixels the head is a Bernoulli with logit $z_t$:

$$p_\theta(x_t=1\mid x_{<t})=\sigma(z_t),\qquad
\log p_\theta(x_t\mid x_{<t})=x_t\log\sigma(z_t)
+(1-x_t)\log\sigma(-z_t) \qquad (4)$$

The gradient with respect to the logit is the familiar residual,
$\sigma(z_t)-x_t$, and the code divides it by the batch size times the pixel
count so that the learning rate does not depend on the image size.

### The mask

A convolution with kernel $K$ computes, at output position $o$,

$$y_o=b+\sum_{k\in K}W_k\,x_{o+k} \qquad (5)$$

and a masked convolution inserts a 0/1 factor:

$$y_o=b+\sum_{k\in K}M_o(k)\,W_k\,x_{o+k} \qquad (6)$$

with $M_o(k)=1$ exactly when $o+k$ precedes $o$ in raster order. The type-A
mask is this rule applied at the input; the type-B mask is the same rule plus
the centre, which is legal only once the tensor holds hidden features. Both are
built from one predicate in `_mask`, which is why the two masks in the demo
print as `###/#../...` and `###/##./...`.

The cost is receptive field. An odd kernel $k$ reaches $(k-1)/2$ pixels in
each direction, so a stack of $L$ of them has a side of

$$r_L=1+L\,(k-1)/2 \qquad (7)$$

pixels: a 3x3 stack grows by one pixel per layer each way. That single number
explains most of the differences below.

### The gated block

WaveNet's gated activation replaces the ReLU:

$$h=\tanh(W_a h+b_a)\odot\sigma(W_b h+b_b) \qquad (8)$$

The backward pass multiplies by both factors' derivatives; nothing else
changes. The interesting part is not accuracy but conditioning: the gate is a
function of the input, so the same filter can pass or block depending on
context. At 4x4 with 4096 examples there is not enough context for that to pay
off.

### The two streams

PixelCNN++ splits the masked convolution into a vertical and a horizontal part.
With $\ast_v$ a 3x1 correlation over rows above and $\ast_h$ a 1x3 correlation
over the current row's left neighbour,

$$z^{(l)}=W_v^{(l)}\ast_v h^{(l-1)}+W_h^{(l)}\ast_h h^{(l-1)}
+\mathbf{1}_{l>0}\,W_c^{(l)}h^{(l-1)} \qquad (9)$$

$$h^{(l)}=\mathrm{ReLU}\big(z^{(l)}\big) \qquad (10)$$

The centre term is present only for $l>0$: at the input it would be the pixel
itself. Each layer therefore adds one row and one column of reach, half the
plain mask's rate, which is the trade the paper accepts in exchange for
downsampling the vertical stream at higher resolutions. The demo has no
downsampling, so the trade is a pure loss.

### Causal attention

Flatten the image to $n$ tokens with embeddings $E$ and positions $P$. With
$Q=TW_q$, $K=TW_k$, $V=TW_v$ and a mask that forbids the future,

$$A=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}+M\right),
\qquad M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases} \qquad (11)$$

$$T'=\mathrm{ReLU}\big(AVW_1+b_1\big)W_2+b_2 \qquad (12)$$

Here each row of $A$ is a learned, content-dependent average over the whole
prefix, so the receptive field is the entire past after one layer. The price is
that the weights no longer encode "one pixel to the left"; the model has to
learn locality from positional embeddings and data. Production transformers add
a residual connection and layer normalisation around (12); at this size the
plain version trains and the extra machinery would only lengthen the file.

### Sampling

Ancestral sampling runs the same conditionals forwards, feeding each draw back
in:

$$x_t\sim\mathrm{Bernoulli}\big(\sigma(z_t(x_{<t}))\big),
\qquad t=1,\dots,n \qquad (13)$$

If each conditional puts at least $1-\varepsilon_t$ of its mass on a legal next
pixel, a union bound gives

$$\Pr[\text{sample is not in the support}]\le\sum_{t=1}^{n}\varepsilon_t
\le n\max_t\varepsilon_t \qquad (14)$$

which is why a mean conditional error of $0.076$ is not a 7.6% defect. Over 16
pixels the bound is loose but the direction is right: PixelCNN++ produces a
legal bar 41% of the time, while the models with error near $0.02$ are above
84%.

### The exact conditional

Because the support is finite, the best possible conditional is a count. Let
$S_t$ be the training images whose first $t-1$ pixels equal the prefix; then

$$q_t(1)=\frac{1}{\lvert S_t\rvert}\sum_{s\in S_t}s_t \qquad (15)$$

For this data $q_t$ is $0$, $1$ or $1/2$: after the first pixel of a bar the
direction is still open, and after two the rest of the image is forced. The
demo evaluates the model on all 216 reachable prefixes and compares.

## Code walkthrough

### The mask

One predicate builds every mask in the file:

```python
    ph, pw = kh // 2, kw // 2
    rows = []
    for dy in range(kh):
        for dx in range(kw):
            if kind == "vertical":
                ok = dy < ph
            elif kind == "horizontal":
                ok = dy == ph and dx < pw
            elif dy < ph:
                ok = True
            elif dy > ph:
                ok = False
            else:
                ok = dx < pw or (kind == "B" and dx == pw)
            rows.append(np.full(c, 1.0 if ok else 0.0))
    return np.concatenate(rows)[:, None]
```

The three cases are the same rule: a tap is kept when its offset is negative in
row, or zero in row and negative in column. `"B"` adds the centre. The
`vertical` and `horizontal` kinds keep only the tap straight above and the tap
straight left, the two directions PixelCNN++ splits into separate streams; they
drop the diagonals that the type-A mask uses. Returning a column of length
$k_h k_w c$ means the caller can broadcast it over the weight matrix directly.

### Masks as matrix multiplications

A convolution is written as a gather — every patch becomes a row — so that the
forward pass is one matrix product:

```python
    n, h, w, c = x.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    cols = [xp[:, dy:dy + h, dx:dx + w, :]
            for dy in range(kh) for dx in range(kw)]
    return np.stack(cols, axis=3).reshape(n, h, w, kh * kw * c)
```

The patch index is major and the channel index minor, which is the order
`_mask` assumes. Padding first makes the boundary behave like the interior: a
pixel at the top row sees zeros above it, exactly as the mask promises.

```python
    cols = _im2col(x, kh, kw)
    z = cols.reshape(-1, w.shape[0]) @ (w * m) + b
    n, h, wd, _ = x.shape
    return z.reshape(n, h, wd, -1), (cols, x.shape, w, m, kh, kw)
```

Multiplying the weights by the mask once per call, rather than zeroing the
patches, is what makes the mask a property of the parameters. The backward pass
is the transpose, with the same mask on the weight gradient:

```python
    dw = cols.reshape(-1, w.shape[0]).T @ flat * m
    db = flat.sum(axis=0)
    dcols = (flat @ (w * m).T).reshape(cols.shape)
    return _col2im(dcols, shape, kh, kw), dw, db
```

`_col2im` is the adjoint of `_im2col`: scatter-add each patch gradient back to
the pixels it came from, summing the overlaps. The pair is a small
implementation of what every framework's convolution backward does.

### The gated block

Only the activation changes, and the cache has to keep both pre-activations:

```python
                if cfg["gated"]:
                    za, ca = _conv(hidden, p[f"W{j}"], p[f"b{j}"], m, 3, 3)
                    zb, cb = _conv(hidden, p[f"V{j}"], p[f"c{j}"], m, 3, 3)
                    hidden = np.tanh(za) * _sigmoid(zb)
                    caches.append(("gate", str(j), za, zb, ca, cb))
```

The backward pass reconstructs the two factors from `za` and `zb` rather than
storing `tanh` and `sigma`; recomputing costs two elementwise operations and
halves the memory.

### The two-stream block

The vertical and horizontal convolutions read the same hidden state with two
different masks, and the centre enters separately:

```python
            hidden = x
            for j in range(self.layers):
                tag = "" if j == 0 else str(j)
                cin = hidden.shape[-1]
                mv = _mask(3, 1, cin, "vertical")
                mh = _mask(1, 3, cin, "horizontal")
                zv, cv = _conv(hidden, p[f"Wv{tag}"], p[f"bv{tag}"], mv, 3, 1)
                zh, ch = _conv(hidden, p[f"Wh{tag}"], p[f"bh{tag}"], mh, 1, 3)
                z = zv + zh
                cc = None
                if j > 0:
                    zc, cc = _conv(hidden, p[f"Wc{tag}"], p[f"bc{tag}"],
                                   np.ones((self.channels, 1)), 1, 1)
                    z = z + zc
                hidden = np.maximum(z, 0.0)
                caches.append(("vh", tag, z, cc, cv, ch))
```

Note the mask sizes follow `cin`: the first layer reads the single input
channel, later layers read `channels`. Getting that wrong produces a shape
error on the first batch rather than a wrong model, which is the good kind of
bug.

### Causal attention

The token at position $t$ is the pixel at $t-1$, prefixed by a start token, so
the model never needs a mask on the input side — the shift does it:

```python
        seq = np.concatenate([np.full((n, 1), START), bits[:, :-1]],
                             axis=1).astype(int)
        tokens = p["E"][seq] + p["P"][None]
        q = tokens @ p["Wq"]
        k = tokens @ p["Wk"]
        v = tokens @ p["Wv"]
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.d_model)
        future = np.triu(np.ones((h * w, h * w)), k=1).astype(bool)
        scores = np.where(future[None], -1e30, scores)
```

`-1e30` rather than `-inf` keeps the score matrix finite: after subtracting the
row maximum the exponent underflows to exactly zero, so the masked entries
contribute nothing to the forward pass or its gradient.

### Sampling

Sixteen forward passes, each reading the pixels written so far:

```python
        for p in range(self.size * self.size):
            logit = self._forward(x)[0].reshape(n, -1)[:, p]
            flat[:, p] = (rng.random(n) < _sigmoid(logit)).astype(float)
```

The logits at position $p$ depend only on positions before $p$, so the zeros
still sitting in the future do not affect the draw. That is the whole sampling
algorithm, and it is also the place where a leak shows up as garbage rather
than as a suspiciously good loss.

### The causality check

```python
        base = self._forward(x)[0][0, r, c]
        count = 0
        for q in range(self.size * self.size):
            rr, cc = divmod(q, self.size)
            y = x.copy()
            y[0, rr, cc, 0] = 1.0 - y[0, rr, cc, 0]
            if abs(self._forward(y)[0][0, r, c] - base) > 1e-9:
                count += 1
        return count
```

Two uses of the same loop. As a dependency count it measures the receptive
field of one logit — flip each input, see which flips move the output — and
that is how the depth table is produced. The causality test uses the same idea
with the opposite assertion: flip one pixel and require every logit at or
before it to stay exactly the same. The demo asserts equality with `0.0`, not a
tolerance, because a correct mask changes nothing at all.

### The exact conditional

```python
    for i, (key, p) in enumerate(seen.items()):
        x[i, ..., 0].reshape(-1)[:p] = key
        pos[i] = p
        want[i] = seqs[(seqs[:, :p] == np.array(key)).all(axis=1), p].mean()
```

Every prefix of every training image, deduplicated, then the next pixel
averaged over the images that share it. The result is a batch of contexts that
can be scored in one forward pass — the same convention as sampling, with zeros
in the unknown future.

## Complexity

With $n$ pixels, $C$ channels, kernel $k$, and $L$ layers:

| Quantity | Cost |
|:--|:--|
| parameters, conv stack | $O(Lk^2C^2)$ |
| one training step | $O(nk^2C^2)$ per image |
| one conditional pass | $O(nk^2C^2)$ |
| sampling $n$ pixels | $O(n^2k^2C^2)$ |
| attention layer | $O(n^2d)$ time, $O(n^2)$ memory |
| attention sampling | $O(n^3d)$ |

The sampling cost is the tax on exact likelihood: every pixel is a fresh
forward pass, so generation is quadratic in the number of pixels for the
convolutional models and cubic for the attention model. A 32x32 image is 1024
passes; a 256x256 image is 65536, which is why autoregressive image models are
slow samplers and why the field moved to diffusion for high resolution.

The demo's networks are small enough that the constants dominate: 4817
parameters for `pixelcnn`, 7505 for `pixelcnn_pp` at five layers, 4769 for the
attention model.

## Failure modes

**Leakage looks like success.** If the centre tap is left on at the input — a
type-B mask on the raw pixels — the model reads the answer and the training
loss collapses. Nothing in the loss complains. The symptom is a likelihood far
below the entropy and samples that are noise, because at generation time the
centre is zero. The flip test is the only cheap way to catch it, and it costs
one forward pass per pixel.

**A small conditional error compounds.** The mean absolute error in $P(\text{on})$
is $0.023$ for `pixelcnn` and $0.015$ for attention, but the worst prefix is off
by $0.61$ and $0.33$. Sampling multiplies sixteen conditionals, and a mistake
at one pixel changes the context for all the rest. That is the gap between a
likelihood within $0.15$ nats of the entropy and a validity rate of $0.93$.

**The two-stream block trades reach for locality.** On this image
`pixelcnn_pp` needs five layers to see 14 of the 15 causal pixels, while the
plain mask sees all 15 at three. Yet depth does not recover the likelihood:

```
  layers  params    nll   valid
       3    3825  4.392   0.316
       6    9345  4.173   0.400
```

The gap to the entropy falls from $1.21$ nats at three layers to $0.995$ at six
and stops there. Its train and test losses agree to three decimals, so this is
not a variance problem: the functions the narrow taps can express are poorer
here, and the optimum it finds is smoother than the task allows. In the paper
this is offset by downsampling the vertical stream over large images, which the
demo does not do.

**Attention has to learn locality.** One layer reaches everything, so there is
no built-in assumption that nearby pixels matter more; the model must infer
from data that position 5 predicts position 6. Here, with 4096 images and 16
tokens, that is cheap and it wins. At larger images the same architecture needs
more data and more steps before the convolution's prior stops being an
advantage, which is the empirical question behind every conv-or-attention
benchmark.

**Rare prefixes carry the hard cases.** The worst conditional in the demo sits
on the last row, where the prefix forces a pixel on and `pixelcnn` answers
$0.39$; attention's worst is an ambiguous first step, where the truth is $0.5$
and it answers $0.83$. Few of the 24 images pass through any one prefix, so the
contexts that decide the image's structure are the ones with the fewest
examples. A masked model shares weights across positions but not across
prefixes, and that long tail is what makes autoregressive models data-hungry at
scale.

**Sampling temperature is not free.** Dividing the logits by $T<1$ sharpens
every conditional, which raises the valid fraction and biases the distribution
towards the modes — the same trade as any tempered sampler, and the reason a
"95% valid" claim needs the temperature next to it.

## Applications

- **Audio.** WaveNet's dilated causal convolutions made autoregressive
  generation practical for 16 kHz waveforms; the gated block in this atom is its
  unit. Codecs such as SoundStream and EnCodec use the same factorisation over
  discrete codes.
- **Images.** PixelCNN, PixelCNN++, PixelSNAIL and Image Transformer are the
  direct line; ImageGPT showed that a GPT-style causal transformer over pixels
  learns useful representations as well as a sampler.
- **Discrete latent generation.** VQ-VAE and DALL·E model a grid of codebook
  indices autoregressively; the atom's `masked_attention` variant is the
  conditioner used there.
- **Density estimation.** MADE and MAF are masked autoregressive networks used
  as the conditioner inside normalising flows, where exact likelihood is the
  point.
- **Sequences with a natural order.** Time series, event streams, and
  row-level models for tabular data all use the same chain rule with a
  different mask shape.

## References

1. Bengio & Bengio (2000). Modeling high-dimensional discrete data with
   multi-layer neural networks.
2. Larochelle & Murray (2011). The neural autoregressive distribution
   estimator.
3. Uria, Côté, Gregor, Murray & Larochelle (2014). Neural autoregressive
   distribution estimation.
4. Germain, Gregor, Murray & Larochelle (2015). MADE: masked autoencoder for
   distribution estimation.
5. van den Oord, Kalchbrenner & Kavukcuoglu (2016). Pixel recurrent neural
   networks.
6. van den Oord et al. (2016). WaveNet: a generative model for raw audio.
7. Salimans, Karpathy, Chen & Kingma (2017). PixelCNN++: improving the
   PixelCNN with discretized logistic mixture likelihood and other
   modifications.
8. Chen et al. (2018). PixelSNAIL: an improved autoregressive generative model.
9. Parmar et al. (2018). Image transformer.
10. Child, Gray, Radford & Sutskever (2019). Generating long sequences with
    sparse transformers.
11. Chen et al. (2020). Generative pretraining from pixels.
12. Ramesh et al. (2021). Zero-shot text-to-image generation.
13. Papamakarios, Pavlakou & Murray (2017). Masked autoregressive flow for
    density estimation.
14. Zeghidour, Luebs, Omran, Skoglund & Tagliasacchi (2021). SoundStream: an
    end-to-end neural audio codec.
