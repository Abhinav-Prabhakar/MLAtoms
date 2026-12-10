# Energy-based models — the model is a landscape

An energy-based model (EBM) gives every configuration a scalar cost $E(x)$ and
says the probability is

$$p(x)=\frac{e^{-E(x)}}{Z},\qquad Z=\int e^{-E(x)}\,dx \qquad (1)$$

Nothing here is normalised, and that is the point: the model is a function from
points to numbers, and $Z$ is a number you never compute. What you get in
exchange is total freedom in the shape of the function — no invertibility, no
triangular order, no fixed number of mixture components. What you pay is that
maximum likelihood now needs *samples from your own model* at every step, and
the whole family below is a set of answers to "where do those samples come
from?".

The demo makes the question concrete. The data are points on a ring of eight
tight Gaussian modes, so the exact energy and the exact score are known in
closed form. The reference drops the Gaussian normaliser, which shifts every
energy by one constant and leaves the score untouched. Every model below is a
tanh network with 262 parameters (718 for the variant with a class head),
trained on the same 4096 points, and judged on four things: how well its score matches the true one (cosine), how well its
energy ranks the test points (correlation), whether its sampler visits all eight
modes, and how much of the true mode-to-origin energy gap it recovered.

## Intuition

Think of the energy as altitude. Data lives in valleys; the model's job is to
dig those valleys deeper and to fill the empty space between them. The
likelihood gradient splits into exactly two forces:

- the **positive phase**, which lowers the energy under the data, and
- the **negative phase**, which raises the energy under samples from the current
  model.

The second force is the hard one, because "samples from the current model" is
defined by the landscape you are still learning. The standard answer is
Langevin dynamics: walk downhill on $E$ and add noise, and the walk converges to
$e^{-E}$ if you give it long enough. The variants in this atom differ in how far
they let the walk run and where they start it — except one, which replaces the
walk with a classifier.

```mermaid
flowchart LR
    D[data batch] --> P[positive phase<br/>lower E at data]
    C[chains] --> L[Langevin k steps] --> N[negative phase<br/>raise E at samples]
    P --> U[Adam update]
    N --> U
    U --> C
```

Three consequences follow, and they explain almost every failure below.

**The chain is the model's sketch of itself.** Regions the chain visits rarely
receive little negative-phase gradient, so the energy there is whatever the
architecture extrapolates. In the demo the learned score is close to the truth
near the origin and beyond the ring (cosine $0.80$ to $0.96$), but on the rim at
radius $1.5$, where the exact field is steep and has a large sideways component,
it falls to $0.43$ to $0.70$. The model is right where it has evidence and
smooth where it does not.

**Only differences of energy are identifiable.** Adding a constant to $E$ does
not change $p$, so no method can recover the absolute level. What is testable
is the *gap* between two points, and the demo compares the learned gap between
the origin and a mode against the true $136.8$ nats.

**The score is minus the gradient of the energy.** So an EBM is a score model
with an extra promise: its score field must be conservative. A denoising score
network trained in `score_sde` makes no such promise, and is usually not the
gradient of any density.

## Variants

| Variant | Negative particles | Sampler | What it buys |
|:--|:--|:--|:--|
| `ebm` | persistent chains | fixed temperature | the workhorse |
| `contrastive_divergence` | $k$ steps from data | fixed temperature | cheap, biased |
| `langevin` | persistent chains | temperature $4\to1$ | mobility across barriers |
| `jem` | persistent chains | fixed temperature | density + classifier |
| `noise_contrastive` | none: Gaussian noise | not needed | no MCMC at all |

**`ebm` — persistent contrastive divergence.** Keep a buffer of 256 particles,
run 25 Langevin steps on them each iteration, and treat them as the negative
sample. Occasionally reinitialise a particle from the prior so the buffer can
recover from a bad region; here at 5% per step. This is Tieleman's persistent CD,
and the demo's persistence sweep shows why it is the default: with the reset
rate at $1.0$ — a fresh noise sample every step, no memory — the score cosine
collapses to $0.103$ and the sampler covers zero modes.

**`contrastive_divergence` — CD-$k$.** Start each negative at a data point
perturbed by noise and run only 25 steps. There is no buffer and no state, so
the cost per step is the same as `ebm` while the negatives stay close to the
data. That makes it the best variant in the demo by mean distance to a mode
centre ($0.250$) and the worst by energy correlation ($0.614$): it sharpens the
valleys it sees and leaves the rest of the landscape alone.

**`langevin` — tempered chains.** Fade a temperature of 4 down to 1 over
training, and over sampling too. High temperature flattens the landscape, so
particles cross barriers that a cold chain would not; low temperature at the end
sharpens them into the modes. The cost is bias: the negatives are integrated
against a schedule, not against $e^{-E}$, and the demo's weakest score cosine
($0.727$) is the price. It is the right trade when barriers are high relative to
the step size, which is the normal situation above two dimensions.

**`jem` — the classifier is the energy.** Add a linear head $f_y(x)$ and define
the joint energy $E(x,y)=E(x)-f_y(x)$. The marginal is
$E(x)-\log\sum_y e^{f_y(x)}$, so one network supplies both a density and a
classifier, and sampling can be conditioned on a label. In the demo the head is
trained with cross-entropy while the density is trained with the marginal
contrastive term; the paper folds both into $\log p(x,y)$, and the split here
keeps the two gradients legible. Accuracy on test data is $1.000$, and all eight
class-conditional samplers land on their own mode with purity $1.000$.

**`noise_contrastive` — learn the ratio, not the density.** Skip the chain
entirely. Train a logistic classifier to separate data from a fixed Gaussian
$q$, with logit $-E(x)-\log q(x)+b$. At the optimum the logit equals
$\log p-\log q$, so the same network is a density. With no MCMC there is no
mixing problem, and the demo's energy correlation ($0.830$) is the best of the
five — the wide noise distribution puts mass where the chains rarely go.
The price is that nothing is learned where $q$ has no mass, and its samples are
the furthest from the modes ($0.489$).

One training run per variant, 2500 steps of 256 data points and 256 particles
with 25 Langevin steps each:

```text
  variant                params    cos   corr modes  share   dist     gap
  ebm                       262  0.811  0.717     8  0.170  0.339   20.60
  contrastive_divergence    262  0.827  0.614     8  0.146  0.250   42.88
  langevin                  262  0.727  0.486     8  0.191  0.421    7.77
  jem                       718  0.838  0.489     8  0.181  0.298   14.04
  noise_contrastive         263  0.825  0.830     8  0.153  0.489   13.18
```

`cos` is the cosine between the model and the exact score over 512 test points;
`corr` is the Pearson correlation of the model and exact energies; `modes` and
`share` describe 512 samples (how many centres are hit, and the largest share
going to one); `dist` is the mean distance to the nearest centre; `gap` is
$E(0)-E(\text{mode})$ against a true $136.8$. The ordering is not the point —
the spread is. Every variant reaches all eight modes, and every one recovers only
a fraction of the gap: the origin sits 139 nats below a mode, and finite
capacity plus clipped gradients keep the learned walls shallow.

## Derivation

### The likelihood gradient needs no partition function

With $n$ data points, the average log-likelihood is

$$\mathcal{L}(\theta)=\frac1n\sum_i \log p_\theta(x_i)
=-\langle E_\theta\rangle_{\text{data}}-\log Z(\theta) \qquad (2)$$

and the second term differentiates to

$$\nabla_\theta\log Z=\frac1Z\int (-\nabla_\theta E)\,e^{-E}dx
=-\langle\nabla_\theta E\rangle_{\text{model}} \qquad (3)$$

so

$$\nabla_\theta\mathcal{L}
=\langle\nabla_\theta E\rangle_{\text{model}}
-\langle\nabla_\theta E\rangle_{\text{data}} \qquad (4)$$

The intractable $Z$ is gone. Everything left is an average of $\nabla_\theta E$
under two distributions: the data, which you have, and the model, which you
approximate by sampling.

### Langevin dynamics

The overdamped Langevin equation

$$dx=-\nabla E(x)\,dt+\sqrt2\,dW \qquad (5)$$

has $e^{-E}$ as its stationary density, and its Euler discretisation is the loop
in the code:

$$x_{k+1}=x_k-\varepsilon\nabla E(x_k)+\sqrt{2\varepsilon}\,\xi_k,
\qquad \xi_k\sim\mathcal{N}(0,I) \qquad (6)$$

The step size is a real constraint: too large and the discretisation is unstable
(the demo clips both the gradient and the position to keep it honest); too small
and the chain needs more steps than the training loop can afford. A temperature
$T$ multiplies the drift step by $1/T$ and leaves the noise alone, so the
stationary density becomes $e^{-E/T}$: flatter, easier to cross, wrong at the
end unless $T$ returns to 1.

### CD-$k$ and what the bias looks like

CD starts the negative at a data point plus noise and runs $k$ steps, so the
"model" expectation in (4) is really an expectation under $q_k$, the $k$-step
chain from the data. The gradient used is

$$\nabla\mathcal{L}_{\text{CD}}
=\langle\nabla E\rangle_{q_k}-\langle\nabla E\rangle_{\text{data}}
=\nabla\mathcal{L}
+\langle\nabla E\rangle_{q_k}-\langle\nabla E\rangle_{\text{model}}
\qquad (7)$$

The error term is the gap between what the short chain sees and what the model
believes. Since $q_k$ lives in a neighbourhood of the data, the gradient only
ever compares the data with nearby points, and the energy further out is free to
be whatever the architecture says. With a $k$ of 25 at this step size that is
most of the plane. The demo measures the consequence: the best local accuracy
and the worst global calibration.

### Noise-contrastive estimation

Fix a tractable noise density $q$ and train a classifier with logit

$$u(x)=-E_\theta(x)-\log q(x)+b \qquad (8)$$

on positives from the data and negatives from $q$. The logistic loss has its
optimum where $\sigma(u^*)=p/(p+q)$, that is

$$u^*(x)=\log p(x)-\log q(x),\qquad\text{so}\qquad
E_\theta(x)=-\log p(x)+\text{const} \qquad (9)$$

and $b$ absorbs the ratio of sample sizes, zero for the balanced batches here.
Two details matter in the code. The $-\log q$ term is inside the logit, not appended
to the energy: with the sign flipped, the network learns the *ratio* $p/q$ and
sampling from $e^{-E}$ samples the ratio instead of the density. And the noise
must overlap the data — a narrow $q$ would leave the tails unidentified, a wide
one spends its samples far away. The demo's Gaussian with $\sigma_q=3$ against
data at radius $2$ is the sweet spot, which is why this variant calibrates the
energy best even though its samples are the worst.

### JEM

Split the energy into an unconditional part and a class head,
$E(x,y)=E(x)-f_y(x)$. Then

$$p(x)=\sum_y\frac{e^{-E(x,y)}}{Z}
=\frac{e^{-E(x)}}{Z}\sum_y e^{f_y(x)}
\;\Longrightarrow\;
-\log p(x)=E(x)-\log\sum_y e^{f_y(x)} \qquad (10)$$

which is exactly the `jem` branch of `energy`: the quadratic floor minus a
log-sum-exp. Conditioning is the same identity read the other way,

$$p(x\mid y)\propto e^{f_y(x)-E(x)}
\;\Longrightarrow\;
E(x\mid y)=E(x)-f_y(x) \qquad (11)$$

so the conditional score is the unconditional one minus the gradient of column
$y$ of the head. That is the whole implementation of conditional sampling: the
same Langevin loop with one term removed.

### Why an EBM is a score model with a promise

Since $s(x)=-\nabla E(x)=\nabla\log p(x)$, the Jacobian of the score is the
negative Hessian of the energy and must be symmetric:

$$\partial_i s_j=\partial_j s_i \qquad (12)$$

This integrability condition is what separates an EBM from a generic score
network. It also tells you what an EBM cannot represent: a score field with
curl. In exchange it gives you an energy you can compare between points, which
is what anomaly detection and constrained generation use.

### What is identifiable

Only differences survive. For any two points,

$$\log p(x)-\log p(x')=E(x')-E(x) \qquad (13)$$

so the absolute level of $E$ and the value of $Z$ are not recoverable from
samples, and a model can be right about the ordering and wrong about the scale.
This is why the demo reports the mode-to-origin gap rather than an energy value,
and why the fitted constants differ between variants that agree on the score.

## Code walkthrough

The model class is a coercive energy: a positive-definite quadratic floor that
guarantees $e^{-E}$ is integrable, plus tanh bumps that carve the wells.

```python
    def energy(self, x: np.ndarray) -> np.ndarray:
        """(n, DIM) -> (n,) unnormalised log-density, negated."""
        if not self.fitted:
            raise RuntimeError("call fit first")
        x = _check_points(x)
        q, h = self._features(x)
        base = 0.5 * (q ** 2).sum(axis=1) + x @ self.params["b"]
        if "Wy" not in self.params:
            return base + h @ self.params["v"]
        f = self._logits(h)
        top = f.max(axis=1)
        return base - (top + np.log(np.exp(f - top[:, None]).sum(axis=1)))
```

`q = x @ L` with `L` initialised at `0.5 I` is the quadratic floor; the tanh
features and `v` are the bumps. The `jem` branch replaces the bump term with
minus a log-sum-exp of the class logits, which is (10). The `top` shift is not
cosmetic: without adding the maximum back, the result is a *different function
of x*, not a rescaled one, and the score below would stop being its gradient.

The score is the negative gradient of that expression, and it is the only place
where the class head has two forms:

```python
    def _grad(self, x: np.ndarray, label: int | None = None) -> np.ndarray:
        p = self.params
        q, h = self._features(x)
        g = q @ p["L"].T + p["b"]
        if "Wy" not in p:
            return g + ((1.0 - h ** 2) * p["v"]) @ p["W"].T
        if label is None:
            f = self._logits(h)
            soft = np.exp(f - f.max(axis=1, keepdims=True))
            mix = soft / soft.sum(axis=1, keepdims=True)
            back = -((mix @ p["Wy"].T) * (1.0 - h ** 2)) @ p["W"].T
            return g + back
        # Class-conditional: E(x | y) = base(x) - f_y(x), so grad E loses the
        # soft mixture and keeps only column `label` of the head.
        back = -(p["Wy"][:, label] * (1.0 - h ** 2)) @ p["W"].T
        return g + back
```

Unconditionally the head contributes a softmax-weighted mixture of its columns,
because differentiating $\log\sum_y e^{f_y}$ averages over $y$ with weights
$p(y\mid x)$. Conditionally the mixture collapses to the single column, which is
(11). The `(1 - h**2)` factor is the tanh derivative, applied elementwise to
whatever the head sends back.

Training needs $\nabla_\theta E$ for a weighted batch, and the weights are
$-1$ for negatives and $+1$ for data, divided by the batch size:

```python
    def _param_grads(self, x: np.ndarray, w: np.ndarray) -> dict:
        p = self.params
        q, h = self._features(x)
        w = w[:, None]
        grads = {"L": x.T @ (w * q), "b": (w * x).sum(axis=0)}
        if "Wy" not in p:
            coef = w * (1.0 - h ** 2) * p["v"]
            grads["W"] = x.T @ coef
            grads["c"] = coef.sum(axis=0)
            grads["v"] = (w * h).sum(axis=0)
            if "bias" in p:
                grads["bias"] = np.zeros(1)
            return grads
        f = self._logits(h)
        soft = np.exp(f - f.max(axis=1, keepdims=True))
        soft = soft / soft.sum(axis=1, keepdims=True)
        coef = -(w * soft) @ p["Wy"].T * (1.0 - h ** 2)
        grads["W"] = x.T @ coef
        grads["c"] = coef.sum(axis=0)
        grads["Wy"] = h.T @ (-(w * soft))
        grads["by"] = -(w * soft).sum(axis=0)
        if "bias" in p:
            grads["bias"] = np.zeros(1)
        return grads
```

Each line is a chain rule through one factor: `x.T @ (w * q)` for the quadratic,
`x.T @ coef` for the hidden weights with `coef` carrying the tanh derivative,
and the head's gradient is the softmax residual times its input. The `bias` is
the NCE offset, which is not part of $E$, so its energy gradient is zero and
`_nce_step` fills in the real one.

The sampler is one loop, and every variant reuses it:

```python
    def _langevin(self, x: np.ndarray, steps: int, eps: float,
                  rng: np.random.Generator, temp: float = 1.0,
                  label: int | None = None) -> np.ndarray:
        for _ in range(steps):
            g = np.clip(self._grad(x, label), -50.0, 50.0)
            x = x - (eps / temp) * g
            x = x + np.sqrt(2.0 * eps) * rng.normal(size=x.shape)
            x = np.clip(x, -8.0, 8.0)
        return x
```

The drift is divided by the temperature and the noise is not, which is the
discretisation of the $T$-scaled Langevin equation; the clips are the price of a
fixed step size on a landscape with steep walls.

The training loop's only branch that matters is the negative phase:

```python
        for step in range(self.train_steps):
            idx = rng.integers(0, len(x), self.batch)
            xb = x[idx]
            cfg = CONFIG[self.variant]
            if cfg["neg"] == "nce":
                self._nce_step(opt, xb, rng)
                continue
            if cfg["neg"] == "cd":
                neg = xb + rng.normal(0.0, self.eps, xb.shape)
                neg = self._langevin(neg, self.chain_steps, self.eps, rng)
            else:
                temp = 1.0
                if cfg["anneal"]:
                    temp = 4.0 - 3.0 * step / max(self.train_steps - 1, 1)
                neg = self._langevin(chains, self.chain_steps, self.eps, rng,
                                     temp)
                keep = rng.random(len(neg)) >= self.reinit
                fresh = rng.normal(0.0, WIDTH, neg.shape)
                neg = np.where(keep[:, None], neg, fresh)
                chains = neg.copy()
            grads = self._param_grads(xb, np.full(len(xb), 1.0 / len(xb)))
            more = self._param_grads(neg, np.full(len(neg), -1.0 / len(neg)))
            for key in grads:
                grads[key] += more[key]
            if cfg["classify"]:
                self._add_classifier(grads, xb, None if y is None else y[idx])
            opt.step(self.params, grads)
```

Three negative phases, one branch each: CD perturbs a data batch and runs the
chain from there; the persistent variants run the buffer forward and copy the
result back, with `reinit` controlling how often a particle is thrown away; NCE
takes the separate branch that never touches a chain. The two `_param_grads`
calls build $\langle\nabla E\rangle_{\text{data}}
-\langle\nabla E\rangle_{\text{model}}$, which is the negative of (4); Adam
subtracts it, so the update is ascent on the likelihood.

NCE is the one variant whose gradient is a classification loss rather than a
difference of energy averages:

```python
    def _nce_step(self, opt: _Adam, xb: np.ndarray,
                  rng: np.random.Generator) -> None:
        z = rng.normal(0.0, self.noise_sd, xb.shape)
        # logit = -E(x) - log q(x) + b, the textbook NCE classifier. With this
        # sign exp(-E) is a density, not a density ratio, so sample() is
        # consistent with the objective.
        pos = -self.energy(xb) - _log_noise(xb, self.noise_sd)
        neg = -self.energy(z) - _log_noise(z, self.noise_sd)
        pos = pos + self.params["bias"]
        neg = neg + self.params["bias"]
        d_pos = _sigmoid(pos) - 1.0
        d_neg = _sigmoid(neg)
        grads = self._param_grads(xb, -d_pos / len(xb))
        more = self._param_grads(z, -d_neg / len(z))
        for key in grads:
            grads[key] += more[key]
        grads["bias"] = np.array([(d_pos.sum() + d_neg.sum())
                                  / (len(xb) + len(z))])
        opt.step(self.params, grads)
```

`d_pos = sigmoid - 1` and `d_neg = sigmoid` are the logistic residuals with
respect to the logit. Because the logit depends on $-E$, the derivative with
respect to the energy is the negated residual, which is why `_param_grads` gets
`-d_pos` and `-d_neg`. The bias has its own gradient, the sum of both residuals,
because it is not inside $E$ and cannot be reached by the chain rule.

Sampling mirrors (6) and adds the annealed branch and the label:

```python
        if anneal is None:
            anneal = bool(CONFIG[self.variant]["anneal"])
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, width, (int(n), DIM))
        if anneal:
            half = max(steps // 2, 1)
            for i in range(steps):
                temp = 4.0 - 3.0 * min(i / half, 1.0)
                x = self._langevin(x, 1, eps, rng, temp, label)
            return x
        return self._langevin(x, steps, eps, rng, 1.0, label)
```

The temperature reaches 1 at the halfway point and stays there, so the last half
of the budget is a cold chain that settles into modes rather than jumping
between them.

Finally, the metric that turns samples into a verdict:

```python
def mode_stats(samples: np.ndarray, spread: float = SPREAD) -> tuple:
    """(covered modes, largest share, mean distance) relative to the centres."""
    d = np.linalg.norm(samples[:, None, :] - centres()[None], axis=2)
    near = d.argmin(axis=1)
    close = d.min(axis=1) < 4.0 * spread
    share = np.bincount(near[close], minlength=MODES) / max(close.sum(), 1)
    covered = int(np.sum(share > 0.03))
    return covered, float(share.max()), float(d.min(axis=1).mean())
```

`close` is generous — four spreads — so a point counts as "in a mode" without
being exactly on its centre, and `covered` asks for more than 3% of the captured
mass. Without both guards, a sampler that lands one point near each centre and
the rest in the void would look perfect.

## Complexity

With dimension $D$, hidden width $H$, batch $B$, buffer $K$, chain length $k$,
sampling steps $S$ and $N$ samples:

| Quantity | Cost |
|:--|:--|
| parameters | $O(DH)$ |
| one energy evaluation | $O(DH)$ |
| one training step | $O\big(B\,(1+k)\,DH\big)$ |
| memory | $O(DH+K D)$ |
| sampling $N$ points | $O(N\,S\,DH)$ |
| partition function | no general algorithm |

The factor $k$ is the whole story: a fit is $k+1$ forward-backward passes per
data point per step, so CD-25 costs 26 passes where NCE costs 2. At this size a
fit is 2500 steps of 256 data points and 256 particles with 25 chain steps, and
the demo runs five of them plus a four-point persistence sweep.

## Failure modes

**Chains without memory learn nothing.** Reset the buffer every step and the
negatives are independent noise samples: the model is trained to separate data
from a fixed wide Gaussian and never to shape the space between modes. The
sweep, at 1200 steps per fit:

```text
  reinit    cos modes   dist
    0.00  0.811     8  0.584
    0.05  0.780     8  0.506
    0.50  0.158     3  1.238
    1.00  0.103     0  1.572
```

At a 50% reset rate only three modes survive; at 100% the sampler covers nothing
and the score is nearly uncorrelated with the truth. Persistence is not a
tuning detail, it is the mechanism.

**The score is smooth where the truth is steep.** Cosine with the exact score,
by radius:

```text
  variant                  0.5   1.0   1.5   2.0   2.6
  ebm                    0.961 0.883 0.573 0.597 0.870
  contrastive_divergence 0.963 0.892 0.621 0.665 0.821
  langevin               0.801 0.796 0.430 0.542 0.844
  jem                    0.892 0.902 0.701 0.804 0.917
  noise_contrastive      0.965 0.914 0.597 0.740 0.840
```

Radius $1.5$ is the rim between the origin and the modes. The true field there
still points outward, but with a large tangential component toward the nearest
modes, and it is steep: an average magnitude of $43$. Every variant drops to
$0.43$–$0.70$ on the rim while staying above $0.80$ near the origin and beyond
the ring. The radial profile of the `ebm` fit shows which half of that is a
direction problem and which is a scale problem:

```text
     r     true    model   |true|  |model|
   0.5   100.29    22.90   103.75    23.03
   1.0    65.64    12.28    71.94    12.40
   1.5    30.94     1.39    42.89     4.84
   2.0    -3.78    -4.38    26.66     8.79
   2.6   -45.44    -9.05    54.18    12.02
```

Both columns change sign at the ring, so the topology is right. What the model
cannot reproduce is the steepness of a Gaussian tail: a smooth energy with 64
tanh units fits the valley floors and the quadratic rise beyond the ring, and
interpolates across the rim with a gradient an order of magnitude too small.
Nothing in maximum likelihood punishes that directly — the likelihood only sees
where the samples are — which is exactly why the score is the honest diagnostic
and the likelihood is not.

**CD's negatives are too local.** The short chain from data never reaches the
gaps, so the energy is fitted near the data and extrapolated elsewhere. It wins
on distance to a mode centre ($0.250$) and loses on calibration ($0.614$), and
the gap it recovers ($42.9$ of $136.8$) is mostly the quadratic floor rather than
the ring.

**NCE only knows where the noise is.** The Gaussian $q$ with $\sigma_q=3$ covers
the ring and the rim, which is why its correlation is the best ($0.830$), but
the far tails are unconstrained and the classifier can separate the two
distributions without shaping the energy in detail. Its samples are the furthest
from the modes ($0.489$), and its gap ($13.2$) is no better than the MCMC
variants'. Choosing $q$ is choosing which part of the density you care about.

**Tempering buys mixing and pays in bias.** The annealed variant is the weakest
on score cosine ($0.727$) even though its sampler reaches all eight modes. The
negatives are effectively drawn from a sequence of flatter distributions, so the
model is fitted to a blurred version of the target. In two dimensions, where a
cold chain crosses the barrier anyway, that is a pure loss; in high dimensions
it is often the only way to move at all.

**JEM's energy is only as calibrated as its classifier.** Accuracy is perfect
and conditional samples are pure, yet the energy correlation is $0.489$: the
head's logits are trained to rank classes, not to measure altitude, and the
marginal term is a weaker signal than 8-way cross-entropy. The demo also adds
the cross-entropy and marginal gradients on top of each other, which the paper
handles by writing one joint objective; double-counting the positive phase is a
known source of instability in JEM training.

**An energy that is not coercive has no density.** Without the quadratic floor,
$e^{-E}$ need not be integrable and $Z$ can be infinite. The demo enforces
coercivity by construction rather than by a penalty, which is the simplest fix
and the reason `L` starts at $0.5I$ instead of at zero.

**A fixed step size is a hidden assumption.** Langevin diverges if $\varepsilon$
is large relative to the curvature, so the code clips the gradient and the
position. That keeps the demo stable and biases the sampler in the steep regions
— exactly the walls between modes. Adaptive step sizes and preconditioning are
the standard replies, and both add state to the sampler.

**There is no likelihood to report.** With $Z$ unavailable, evaluation is
indirect: sample statistics, comparisons against a known ground truth (only
possible on synthetic data), or downstream tasks. On images this is why EBMs are
judged by FID-like scores and by whether their samples can be distinguished from
data, not by a number that means "nats".

## Applications

- **Anomaly and out-of-distribution detection.** Energy is a scalar score for
  "how much does this input cost?", available without a likelihood and often
  better behaved than a softmax confidence. JEM's head gives the class and the
  energy at once, so OOD detection comes for free with classification.
- **Composition and constraints.** Sums of energies multiply densities, so
  "a face *and* glasses" is $E_{\text{face}}+E_{\text{glasses}}$, and a hard
  constraint is an indicator with energy zero inside and infinity outside.
  Nothing has to be retrained; this is the property diffusion guidance
  approximates with gradients.
- **Structured prediction.** Score a whole output — a parse, a molecule, a
  trajectory — and pick the minimum-energy candidate. The model never needs to
  normalise over the combinatorial space.
- **Verifiers for generators.** An EBM trained on data can rerank samples from a
  fast generator, which is cheaper than making the generator perfect.
- **The ancestor of diffusion.** A diffusion model is trained to approximate
  $\nabla\log p_t$ at every noise level, and its sampler is the same Langevin
  and probability-flow machinery. An EBM is what you get if you insist that the
  score come from one density at every level.
- **Boltzmann machines and NCE in language models.** Restricting the energy to
  pairwise terms gives the Boltzmann machine family; replacing the partition
  function with a logistic classifier is NCE, still used to approximate softmax
  over large vocabularies.

## References

- Ackley, Hinton & Sejnowski, *A learning algorithm for Boltzmann machines*,
  Cognitive Science, 1985.
- Hinton, *Training products of experts by minimizing contrastive divergence*,
  Neural Computation, 2002.
- Teh, Welling, Osindero & Hinton, *Energy-based models for sparse overcomplete
  representations*, JMLR, 2003.
- Hyvärinen, *Estimation of non-normalized statistical models by score
  matching*, JMLR, 2005.
- LeCun, Chopra, Hadsell, Ranzato & Huang, *A tutorial on energy-based
  learning*, 2006.
- Tieleman, *Training restricted Boltzmann machines using approximations to the
  likelihood gradient*, ICML, 2008.
- Gutmann & Hyvärinen, *Noise-contrastive estimation: a new estimation principle
  for unnormalized statistical models*, AISTATS, 2010.
- Song & Ermon, *Generative modeling by estimating gradients of the data
  distribution*, NeurIPS, 2019.
- Du & Mordatch, *Implicit generation and modeling with energy based models*,
  NeurIPS, 2019.
- Nijkamp, Hill, Zhu & Wu, *Learning non-convergent non-persistent short-run MCMC
  toward MLE and its equivalence to adversarial training*, NeurIPS, 2019.
- Grathwohl, Wang, Jacobsen, Duvenaud, Norouzi & Swersky, *Your classifier is
  secretly an energy based model and you should treat it like one*, ICLR, 2020.
