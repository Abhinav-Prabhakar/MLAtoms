# β-VAE — paying for independence

A VAE's posterior is already diagonal: every latent coordinate has its own mean
and variance. Nothing in the reconstruction term stops the encoder from writing
*factor 1* into two coordinates at once, or from mixing factors inside one
coordinate. The only term that objects is the KL to $\mathcal{N}(0,I)$, and it
objects only weakly.

β-VAE turns up the volume on that single term: multiply the KL by $\beta>1$.
On the three-factor data below, $\beta=8$ moves the disentanglement gap from
$0.56/0.83/0.54$ at $\beta=1$ to $0.67/0.89/0.79$, and costs $4.5\times$ the
reconstruction error ($0.72$ versus $0.16$ times the noise floor). $\beta=16$
goes further and breaks the model: reconstruction passes the floor and the gaps
collapse.

So β is doing three jobs with one knob. This atom implements the knob and the
three refutations of it, then measures which part of the price each one refunds:

| variant | one line |
|:--|:--|
| `beta` | one $\beta$ on the whole KL term |
| `beta_tc` | separate weights on the index code, total correlation, dimension KL |
| `factor_vae` | total correlation estimated by a discriminator |
| `dip_vae` | a penalty on the aggregate covariance instead of the KL |

The headline result of the demo: `beta_tc` reaches gaps $0.77/0.96/0.91$ at
$0.25$ times the floor, where `beta` needs $0.72$ times the floor for worse
gaps.

## Intuition

Any invertible linear map of the factors reconstructs just as well.

```
   factors f            latent z = A f              decoder
   f1 ─┐                                    ┌──► f1
       ├─► rotation / shear / rescale ──────┤
   f2 ─┘                                    └──► f2
```

If the decoder is a network, it can undo any smooth invertible mixing, and it
will use the first mixing it finds. Reconstruction is therefore blind to the
orientation of the latent space. The prior is the only term in the objective
that is not blind: $\mathcal{N}(0,I)$ has a preferred basis, and a latent cloud
that is rotated by 45° pays for the rotation in KL.

That is the entire mechanism. "Disentanglement" is not a property the model
discovers about the world; it is the cheapest way to satisfy a factorised prior
when the data really does have independent factors.

The cost is a bottleneck. Shape the KL as
$\mathrm{KL} = I(z;x) + \mathrm{TC}(z) + \sum_j \mathrm{KL}(q_j\|p_j)$ and
$\beta>1$ charges $8\times$ for every nat the latent keeps, whether that nat is
useful for reconstruction or not. The optimum is a narrower latent, and the
information the model drops first is the information that costs the most per
nat — the coupled part. Two coordinates each holding one factor are cheap; one
coordinate holding a mixture of both is expensive.

```
   beta = 1                         beta = 8
   z1 = 0.7 f1 + 0.7 f2             z1 = f1
   z2 = 0.7 f1 - 0.7 f2             z2 = f2
   both coords depend on both       one coord per factor
   KL price: 2 correlated dims      KL price: 2 independent dims
```

The failure is the same mechanism overshooting. At $\beta=16$ the encoder keeps
less than the three factors need, the decoder can no longer tell which cell it
is in, and reconstruction crosses the $3\sigma^2$ floor. The gaps fall because
the remaining latent dimensions are noise: a factor has no best dimension if the
model barely represents it.

## Variants

All four use the same encoder, decoder, data and optimiser. They differ only in
which term is added to the gradient of $z$.

### `beta`

One weight on the whole KL, the original Higgins et al. objective. Cheapest to
tune (one number), cheapest to run (no extra term), and the right default when
the latent is small and the data is genuinely factorised. Its weakness is the
one measured below: the single knob cannot tell useful information from
dependent information, so raising it to fix entanglement costs reconstruction
linearly.

### `beta_tc`

Chen et al.'s decomposition, with three weights
$\alpha,\beta,\gamma$ on the index code, the total correlation and the
dimension-wise KL. The code defaults to $\alpha=\gamma=1$, $\beta_{\mathrm{TC}}=8$.
This is the variant to pick when reconstruction quality is the product: the same
entanglement at a third of the error. It is the most expensive per step, because
each term needs an $n\times n$ table of mixture responsibilities.

### `factor_vae`

Kim & Mnih's estimator. Keep $\beta=1$ and add a discriminator trained to tell
the aggregate posterior from the product of its marginals; the log-odds it
reports *is* the total correlation, and its gradient pushes the encoder to
reduce it. The advantage is that it needs no density model and no closed form.
The disadvantage is everything about GANs: a moving target, batch coupling (the
"product of marginals" is built by shuffling columns *within a minibatch*), and
a floor of chance-level accuracy once the job is done, which makes the estimate
uninformative exactly where you would like to check it.

### `dip_vae`

Kumar et al.'s penalty. Skip the KL decomposition and punish the aggregate
covariance directly:
$\lambda\|\mathrm{Cov}(z)-I\|_F^2$. It is one matrix product, has no batch-size
bias, and it demonstrably decorrelates the latents — off-diagonal mass drops
from $0.659$ to $0.142$. It also demonstrably does not disentangle them: total
correlation rises from $5.47$ to $7.05$ and the gaps fall to $0.12/0.30/0.13$.
Covariance is the second moment, and independence is not a statement about
second moments. Keep it when "axis-aligned" is all you need, as in a controller
with one knob per factor, and never report its result as disentanglement.

## Derivation

### The objective

$$\mathcal{L}=\mathbb{E}_{q(z|x)}\big[\log p(x|z)\big]
  -\beta\,\mathrm{KL}\big(q(z|x)\,\|\,p(z)\big),\qquad p(z)=\mathcal{N}(0,I)
  \qquad (1)$$

With a diagonal Gaussian posterior $q(z|x)=\mathcal{N}(\mu,\mathrm{diag}\,\sigma^2)$
the KL is closed form:

$$\mathrm{KL}=\tfrac12\sum_j\Big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\Big)
  \qquad (2)$$

and the reparameterisation $z=\mu+\sigma\odot\varepsilon$,
$\varepsilon\sim\mathcal{N}(0,I)$, carries the gradient to $\mu$ and
$\log\sigma^2$:

$$\frac{\partial\,\mathrm{KL}}{\partial\mu_j}=\mu_j,\qquad
  \frac{\partial\,\mathrm{KL}}{\partial\log\sigma_j^2}
  =\tfrac12\big(\sigma_j^2-1\big) \qquad (3)$$

### The aggregate decomposition

Equation (2) is a *per-sample* KL. The quantity that governs independence is the
KL of the *aggregate* posterior $q(z)=\mathbb{E}_{p_{\mathrm{data}}}[q(z|x)]$,
and it splits into three interpretable pieces:

$$\mathbb{E}_{p_{\mathrm{data}}}\big[\mathrm{KL}(q(z|x)\|p(z))\big]
  =I(z;x)+\mathrm{TC}(z)+\sum_j\mathrm{KL}\big(q_j(z_j)\|p_j(z_j)\big)
  \qquad (4)$$

with

$$I(z;x)=\mathbb{E}\Big[\log\frac{q(z|x)}{q(z)}\Big],\qquad
  \mathrm{TC}(z)=\mathbb{E}_{q(z)}\Big[\log\frac{q(z)}{\prod_j q_j(z_j)}\Big]
  \qquad (5)$$

$I$ is the information the latent keeps about the input; $\mathrm{TC}$ is the
information the coordinates share with each other and is zero exactly when they
are independent; the last term is the price of each marginal not being
$\mathcal{N}(0,1)$. β-VAE charges $\beta$ for all three. β-TCVAE charges
$\alpha,\beta,\gamma$ separately, and the default choice $\gamma=1$ keeps the
marginals honest while $\beta=8$ squeezes only the coupling.

The demo verifies (4) numerically on the trained models: the three estimates sum
to the closed-form mean KL within $0.8\%$ on 1024 latents, for all four
variants. That check is what makes the terms trustworthy as diagnostics rather
than as decoration.

### Why the per-sample KL cannot see coupling

Here is the reason β must act on the aggregate and not on (2). Write the
per-sample KL for a diagonal posterior and a diagonal prior. Both factorise
over coordinates, so the sum has no cross term — it is structurally incapable of
noticing that coordinate 1 and coordinate 2 are correlated *across samples*.
Coupling lives in the aggregate, not in any single posterior.

For a concrete version, take a joint Gaussian $\mathcal{N}(0,\Sigma)$:

$$\mathrm{KL}\big(\mathcal{N}(0,\Sigma)\|\mathcal{N}(0,I)\big)
  =\tfrac12\big(\mathrm{tr}\,\Sigma-\log\det\Sigma-d\big)\ \ge\ 0
  \qquad (6)$$

With unit variances the trace is fixed at $d$, so the whole penalty is the
log-determinant, and it is zero exactly when $\Sigma$ is diagonal. The demo
checks this on a $2\times2$ pair: the identity gives $0.00000$ and a correlated
matrix with the same trace gives $0.36698$.
A rotation therefore costs KL even though it reconstructs perfectly, which is
the pressure that produces disentanglement.

### What the code adds to the gradient of z

The parameter path is not differentiated through the aggregate. The Gaussian
part of $I$ is exactly the per-sample KL, so it is applied directly to $\mu$ and
$\log\sigma^2$ by (3), weighted by $\alpha$ and $\gamma$; the reconstruction
gradient alone supplies $dz$. What remains to append to $dz$ is the aggregate
correction, with every mixture component held fixed while the sample moves:

$$\Delta z=-\alpha\nabla_z\log\hat q(z)+\beta\nabla_z\mathrm{TC}
   +\gamma\sum_j\nabla_z\log\hat q_j(z_j) \qquad (7)$$

Since
$\nabla_z\mathrm{TC}=\nabla_z\log\hat q(z)-\sum_j\nabla_z\log\hat q_j(z_j)$,
the two mixture terms collapse to

$$\Delta z=(\beta-\alpha)\,\nabla_z\log\hat q(z)
  +(\gamma-\beta)\sum_j\nabla_z\log\hat q_j(z_j) \qquad (8)$$

which is exactly the two lines in `fit`. Two approximations are being made here,
and they are worth stating. The components are frozen, so this is a score
function rather than the full derivative — the reference implementation
backpropagates through the pairwise density table and moves the component means
with the sample. And the exact gradient of $I$ would also contribute the
Gaussian score $-(z-\mu)/\sigma^2$, which is deliberately absent: that term is
the per-sample KL already applied to the parameters. The demo checks the mixture
scores themselves against central differences and gets $3\times10^{-9}$ and
$1\times10^{-7}$.

### FactorVAE: TC as a density ratio

The ratio inside (5) is a likelihood ratio between two distributions of the same
variable, so a classifier can estimate it. Train $D$ to separate
$z\sim q(z)$ from $z\sim\prod_j q_j(z_j)$; at the optimum

$$\log\frac{q(z)}{\prod_j q_j(z_j)}
  =\log\frac{D(z)}{1-D(z)} \qquad (9)$$

and therefore the TC is the expected log-odds of the real samples. The
discriminator's loss is the usual Bernoulli cross-entropy,

$$\mathcal{L}_D=-\mathbb{E}_{q(z)}\big[\log D(z)\big]
  -\mathbb{E}_{\bar q(z)}\big[\log(1-D(z))\big],\qquad
  \bar q(z)=\prod_j q_j(z_j) \qquad (10)$$

and $\bar q$ is sampled by shuffling each column independently — a permutation
within the minibatch, which preserves every marginal and destroys every
dependence.

### DIP: second moments only

The covariance penalty replaces the KL entirely:

$$\Omega=\big\|\mathrm{Cov}_{p_{\mathrm{data}}}(z)-I\big\|_F^2 \qquad (11)$$

and its gradient is a single matrix product. With
$A=\mathrm{Cov}(z)-I$ and centred latents,

$$\frac{\partial\Omega}{\partial z_{ij}}
  =\frac{4}{n}\big((z-\bar z)A\big)_{ij} \qquad (12)$$

Equation (11) is zero for any distribution with identity covariance — including
one whose coordinates are strongly dependent through higher moments, or through
the tails. That is not a technicality; the demo produces a model where $\Omega$
falls by $78\%$ while TC rises by $29\%$.

## Code walkthrough

### The data

Three factors, four levels each, no correlation between them by construction:

```python
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(LEVELS)] * DIM, indexing="ij"),
                    axis=-1).reshape(-1, DIM)
    f = np.repeat(grid, per_level, axis=0)
    f = f[rng.permutation(len(f))]
    x = (f - (LEVELS - 1) / 2.0) * SPACING + rng.normal(0.0, NOISE, f.shape)
```

`f` is the ground truth the model never sees, kept only for scoring.
`np.repeat(grid, per_level, axis=0)` gives every cell the same number of points,
so no factor is easier to find than another; a skewed design would let the
model pass a disentanglement score by learning the marginal frequencies.
`SPACING = 0.9` against `NOISE = 0.06` puts the cells fifteen standard
deviations apart, so a decoder that knows the cell can reach
$3\sigma^2 = 0.0108$ and no better. Every reconstruction number in the output is
divided by that floor.

### The score

Disentanglement is measured as the correlation ratio between each latent
dimension and each factor:

```python
    for j in range(z.shape[1]):
        total = z[:, j].var()
        if total < 1e-12:
            continue
        for k in range(f.shape[1]):
            within = [z[f[:, k] == v, j].var() for v in range(LEVELS)
                      if (f[:, k] == v).sum() > 1]
            out[j, k] = 1.0 - float(np.mean(within)) / total
```

$\eta^2_{jk}=1-\mathbb{E}_v[\mathrm{Var}(z_j\mid f_k=v)]/\mathrm{Var}(z_j)$ is
the fraction of dimension $j$'s variance explained by factor $k$. It is $1$ when
$z_j$ is a function of $f_k$ alone, $0$ when it is independent of $f_k$, and it
does not assume the relation is linear.

```python
    best = s.max(axis=0)
    second = np.sort(s, axis=0)[-2]
    top = s.argmax(axis=0)
    return best, best - second, len(top) - len(set(top.tolist()))
```

`best` says *is the factor represented*; `best - second` says *is it
represented by one dimension or smeared over two*. The gap is the number this
atom optimises, because $\eta^2$ alone can be high for a factor written into
every coordinate. The third value counts collisions — two factors whose best
dimension is the same one, which no per-factor score can see.

### The KL estimator

The aggregate $q(z)$ is the mixture $\frac1n\sum_m q(z|x_m)$ over the batch.
`kl_terms` evaluates all three pieces at the sampled latents:

```python
    n = len(z)
    logc = _log_gauss(z[:, None, :], mu[None, :, :], lv[None, :, :])
    own = logc[np.arange(n), np.arange(n)]
    logq = _logsumexp(logc)[:, 0] - np.log(n)
    marg = np.zeros(n)
    for j in range(z.shape[1]):
        d = z[:, j][:, None] - mu[None, :, j]
        logc = -0.5 * (d ** 2 * np.exp(-lv[:, j])[None] + lv[None, :, j] + LOG2PI)
        marg = marg + _logsumexp(logc)[:, 0] - np.log(n)
    index_code = float(np.mean(own - logq))
    total_corr = float(np.mean(logq - marg))
```

`logc` is the $n\times n$ table of component densities at the $n$ samples;
`own` picks the diagonal, the density of each sample under the component that
generated it. Subtracting $\log n$ turns a sum into a mean, which is the only
place the batch size enters. `marg` repeats the same log-sum-exp one coordinate
at a time — this is the product of marginals $\prod_j q_j(z_j)$, and the
difference `logq - marg` is the TC of (5).

The next line is the one that would be wrong in a naive implementation:

```python
    width = z.shape[1]
    dim_kl = float(np.mean(marg + 0.5 * (z ** 2).sum(axis=1) + 0.5 * width * LOG2PI))
```

The $\tfrac12 d\log 2\pi$ constant must use the number of *latent dimensions*
(`width = z.shape[1]`), not the number of data dimensions. Here the two differ
— six latents for three factors — and using `DIM` biases the decomposition by
$2.7$ nats, which is exactly the size of the residual the demo would then
report. This constant is the difference between "checks out to $0.8\%$" and
"checks out to nothing".

### The training step

One branch per variant, all of them corrections to the same `dz`:

```python
            if self.variant == "beta_tc":
                alpha, weight, gamma = self.alpha, self.tc, self.gamma
                dz = dz + (weight - alpha) * self.logq_grad(z, mu, lv) / n
                dz = dz + (gamma - weight) * self.marginal_grad(z, mu, lv) / n
            elif self.variant == "factor_vae" and step >= WARMUP:
                dz = dz + self.tc * self.discriminator_grad(z)
            elif self.variant == "dip_vae":
                dz = dz + self.dip_grad(z) * self.lam
            if self.variant == "beta_tc":
                w_mu, w_lv = self.alpha, self.gamma
            else:
                w_mu = w_lv = self.beta
```

The `beta_tc` correction is (8). Note that it also changes the parameter
weights: the mixture terms handle TC, so the closed-form KL is weighted
$\alpha,\gamma$ and the usual $\beta$ disappears from the parameter path. The
`factor_vae` branch waits out `WARMUP = 500` steps, because a discriminator
trained on a random encoder learns the wrong thing and its gradient is large.

`w_mu` and `w_lv` are the multipliers in (3), applied after the reparameterised
gradient:

```python
            dmu = dz + w_mu * mu / n
            dlv = dz * eps * 0.5 * sd + w_lv * 0.5 * (np.exp(lv) - 1.0) / n
```

`dz * eps * 0.5 * sd` is the chain rule through $z=\mu+\sigma\odot\varepsilon$
written in terms of $\log\sigma^2$: $\partial z/\partial\log\sigma^2
=\tfrac12\sigma\varepsilon$. Dropping that $\tfrac12$ still trains, but it
trains a different objective: the variance half of the KL is doubled, so the
posterior collapses at half the $\beta$ you thought you set.

### The mixture score

$\nabla_z\log\hat q(z)$ is a responsibility-weighted average of per-component
scores:

```python
    def logq_grad(self, z: np.ndarray, mu: np.ndarray,
                   lv: np.ndarray) -> np.ndarray:
        """d/dz of log of the aggregate mixture at each row."""
        w = _responsibilities(z, mu, lv)
        score = -(z[:, None, :] - mu[None, :, :]) * np.exp(-lv)[None, :, :]
        return (w[:, :, None] * score).sum(axis=1)
```

For a single Gaussian the score is $-(z-\mu)/\sigma^2$; for the mixture it is
$\sum_m r_m(z)\,\mathrm{score}_m(z)$ with $r_m$ the posterior responsibility.
That weight is what makes this a *density-ratio* gradient and not a
reconstruction gradient: components whose density is high at $z$ pull hardest.
It is $O(n^2)$ in the batch for this reason.

### The marginal score

The same computation, one coordinate at a time, against the marginal mixture:

```python
    def marginal_grad(self, z: np.ndarray, mu: np.ndarray,
                       lv: np.ndarray) -> np.ndarray:
        """d/dz of sum_j log q_j(z_j)."""
        out = np.zeros_like(z)
        for j in range(self.latent):
            d = z[:, j][:, None] - mu[None, :, j]
            logc = -0.5 * (d ** 2 * np.exp(-lv[:, j])[None]
                           + lv[None, :, j] + LOG2PI)
            w = np.exp(logc - _logsumexp(logc))
            out[:, j] = (w * -d * np.exp(-lv[:, j])[None]).sum(axis=1)
        return out
```

Coordinate $j$'s marginal ignores every other coordinate, so the result is
diagonal in the latent — each column is computed from one column of `mu` and
`lv`. The difference between this and `logq_grad` is the total correlation, and
that difference is the only thing coupling the coordinates in the objective.

### The discriminator

Column-wise shuffling builds $\bar q$; the rest is a binary classifier on
logits, written with `np.logaddexp` so nothing overflows:

```python
    def _discriminator_step(self, z: np.ndarray, rng: np.random.Generator,
                            opt: _Adam) -> None:
        shuffled = np.stack([z[rng.permutation(len(z)), j]
                             for j in range(self.latent)], axis=1)
        real, cache_r = _mlp_forward(self.disc, z)
        fake, cache_f = _mlp_forward(self.disc, shuffled)
        n = len(z)
        g_r = -np.exp(-real - np.logaddexp(0.0, -real)) / n
        g_f = np.exp(fake - np.logaddexp(0.0, fake)) / n
        _, gr = _mlp_backward(self.disc, cache_r, g_r)
        _, gf = _mlp_backward(self.disc, cache_f, g_f)
        opt.step(self.disc, [a + b for a, b in zip(gr, gf, strict=True)])
```

`-exp(-r - logaddexp(0, -r))` is $-\sigma(-r)$ and
`exp(f - logaddexp(0, f))` is $\sigma(f)$: the derivatives of (10). The shuffle
is per column, so each column is a permutation of itself — the fake sample has
exactly the real marginals. `rng.permutation` inside the column loop draws a
different order per column, which is what makes the product of marginals
genuinely multivariate rather than a single shared permutation.

### The covariance penalty

```python
    def dip_grad(self, z: np.ndarray) -> np.ndarray:
        """d/dz of ||Cov(z) - I||_F^2."""
        centred = z - z.mean(axis=0)
        cov = centred.T @ centred / len(z)
        a = cov - np.eye(self.latent)
        return (4.0 / len(z)) * centred @ a
```

This is (12) in five lines. The factor $4/n$ is easy to drop by accident, and
dropping it turns off the penalty's scale relative to reconstruction — the
variant then behaves like a plain autoencoder. The demo checks every gradient in
this section against central differences, one coordinate at a time, and the
worst error is $1.2\times10^{-7}$.

## Complexity

For one fit: $T$ steps, batch $n$, latent $d$, hidden width $h$.

| term | cost per step | here |
|:--|:--|:--|
| encoder | $O(n\,(D h + h^2 + h d))$ | 256 points |
| decoder | $O(n\,(d h + h^2 + h D))$ | 256 points |
| `beta_tc` mixture | $O(n^2 d)$ | $256^2\cdot6$ |
| `dip_vae` covariance | $O(n d^2)$ | $256\cdot36$ |
| discriminator | $O(n\,(d h_d + h_d^2))$ | 3 steps |

The mixture terms dominate by roughly $40\times$ the network. At
$n=256$, $d=6$ that is $3.1$ MB per temporary and $0.4$ million multiply-adds
per step, which is why `beta_tc` is the slowest variant and why the batch size
is a compromise: the TC estimate wants a large $n$ and the cost is quadratic in
it. The covariance penalty has no such problem and is essentially free.

The whole demo — eleven fits plus the diagnostics — runs in about a minute on
one core, with 11312 parameters per model.

## Failure modes

**β too large collapses the posterior.** At $\beta=16$ reconstruction is
$1.03$ times the floor and the gaps fall to $0.42/0.82/0.53$. The diagnostic is
the pair (reconstruction over floor, number of latent dimensions with
$\mathrm{Var}(\mu_j)>0.05$): the second drops while the first rises. Lower β
until both stabilise; the sweep in the demo shows the useful band is
$4$–$8$ for this data.

**TC near zero is not the same as disentangled.** The estimator has a finite
batch floor: independent columns with the same marginals still report
$\mathrm{TC}=0.078$ for the $\beta=8$ model and $0.102$ for `beta_tc`, while
the $\beta=1$ model — whose latents are far from the prior — has a floor of
$1.486$. `beta_tc` reports $0.282$ and `beta` $0.536$: both are a few tenths
above their own floor and neither is distinguishable from independence at this
batch size. Report the floor with the number, or the number means nothing.

**A discriminator reports chance for two different reasons.** When the latents
really are independent, and when it is too weak to learn, its accuracy is
$0.5$. The demo controls for this by training the same discriminator on the
$\beta=1$ latents, which have $\mathrm{TC}=3.2$: it reaches $0.623$, while on
the $\beta=8$ and `beta_tc` latents it reaches $0.565$ and $0.563$. A FactorVAE
run with a chance-level discriminator and a high TC is broken; one with a
chance-level discriminator and a floor-level TC is finished.

**Covariance zero, dependence not.** `dip_vae` cuts the off-diagonal mass from
$0.659$ to $0.142$ while TC rises from $5.47$ to $7.05$, and one pair of factors
ends up sharing its best latent dimension where the other variants share none.
The diagnostic is to compare the two: if $\Omega$ falls and TC does not, the
model has learned a second-moment decorrelation and nothing more. This is the
expected behaviour of (11), not a bug, and it is the reason DIP is a poor choice
when the downstream consumer needs independent coordinates rather than merely
uncorrelated ones.

**The aggregate estimate is a minibatch quantity.** Every TC and I value in the
output is computed from 1024 latents and is a within-batch statistic. It
converges slowly (the $n^2$ table is an average over $n$ components, not over
the true data distribution), so comparing TC across models with different batch
sizes is meaningless.

## Applications

**β-VAE.** Attribute manipulation in images (Higgins et al.'s dSprites and
CelebA experiments): turn one latent dimension and one attribute moves.
Single-cell expression, where the factors really are independent programmes.
State abstraction for reinforcement learning, where a factorised latent gives
one coordinate per task-relevant variable.

**β-TCVAE.** Anywhere a VAE is already the product and reconstruction quality
is what the user sees: image and audio compression, denoising, super-resolution
front-ends. The separated weights let the reconstruction term stay at $\beta=1$
while the coupling is squeezed, which is where the $3\times$ error reduction in
the table comes from.

**FactorVAE.** Dense latents where a density model is impractical and a small
classifier is cheap; the same trick powers any density-ratio estimator. It is
also the simplest way to *measure* TC without a closed form, provided the
discriminator is validated on a known-dependent control.

**DIP.** Axis alignment for a controller, a physical model, or a downstream
linear layer that benefits from one knob per factor. Not disentanglement: the
demo's numbers are the counterexample.

**The trap.** $\eta^2$ needs the true factors. Every number in this atom is
computed with `f` in hand; on real data nobody has `f`, and the standard
substitute — training a classifier to predict a factor from a latent dimension
— measures the same thing only if the factor labels are right. Locatello et
al. showed that with an unsupervised model and no inductive bias, the choice
among equally good solutions is arbitrary; the prior is that bias, and a
factorised prior is an assumption about the world, not a discovery about it.

## References

- Higgins, Amos, Pfau, Racanière, Matthey, Rezende, Mohamed, Lerchner.
  *β-VAE: Learning Basic Visual Concepts with a Constrained Variational
  Framework.* ICLR 2017. The original knob and the disentanglement metric.
- Burgess, Higgins, Pal, Matthey, Watters, Desjardins, Lerchner.
  *Understanding Disentangling in β-VAE.* 2018. Why the pressure works and
  where it breaks; the source of the "increase capacity slowly" fix.
- Chen, Li, Grosse, Duvenaud. *Isolating Sources of Disentanglement in VAEs.*
  ICLR 2018. The decomposition in (4) and the β-TCVAE weights.
- Kim, Mnih. *Disentangling by Factorising.* ICML 2018. The density-ratio TC
  estimator in (9)–(10).
- Kumar, Sattigeri, Balakrishnan. *Variational Inference of Disentangled
  Latent Variables using a Total Correlation Penalty.* ICLR 2018. The
  covariance-penalty family, of which DIP-VAE is the member implemented here.
- Locatello, Bauer, Lucic, Rätsch, Gelly, Schölkopf, Bachem. *Challenging
  Common Assumptions in the Unsupervised Learning of Disentangled
  Representations.* ICML 2019. The negative result that keeps the field honest.
