# Score-based models — learn $\nabla\log p$, then run it backwards

A diffusion model is usually described as a chain of denoisers. This atom
describes the same object as a *field*: one network $s_\theta(x,\sigma)$ that
estimates the gradient of the log density of the data smoothed by Gaussian
noise of scale $\sigma$. The gradient is enough to generate — push samples along
it with Langevin dynamics, integrate the reverse-time SDE, or solve the
probability-flow ODE — and the same field is what a conditional model needs, one
gradient term away.

The advantage over a density model is that no normalising constant appears.
$\nabla_x\log p(x)=\nabla_x\log \tilde p(x)$ for any unnormalised
$\tilde p$; the integral that makes likelihoods hard is annihilated by the
derivative. The whole modelling problem becomes a regression: at noise level
$\sigma$, the score of the smoothed density is the average of
$-(x-x_0)/\sigma^2$ over the data that could have produced $x$.

The demo trains that regression two ways on 2048 points from eight Gaussians on
a ring. Reweighting every noise level by $\sigma^2$ — the NCSN objective — gives
a score that tracks the exact smoothed-empirical score with cosine $0.992$ at
$\sigma=3$. Leaving the objective unweighted gives cosine $-0.603$ at the same
$\sigma$, because the term at $\sigma=0.06$ is $277$ times larger than the term
at $\sigma=6$. Both
still produce samples that hit all eight modes — which is the other lesson: a
generative sampler is a weak test of a score.

## Intuition

The score is a vector field, and the data is a set of attractors in it.

```
   density (8 modes)              score at sigma = 0.3
        .  .                       ->  <-      ->  <-
      .      .                    ^   .  .   ^      ^
      .      .        ==>          ^ .      . ^
      .      .                     v  .  .  v      v
        .  .                       <-  ->      <-  ->
   peaks on a ring            arrows point to the nearest mode
```

Two facts make this workable.

**Blurring removes the singularity.** The empirical distribution of 2048 points
is a sum of delta functions; its log-density is $-\infty$ everywhere except at
the points, and the score points from everywhere to the nearest data point with
infinite magnitude. Convolve with $\mathcal{N}(0,\sigma^2)$ and the density is
smooth, the score is bounded by roughly $\|x\|/\sigma^2$, and it can be learned
by a network. The price is that the model only ever sees the blurred
distribution, so generation must end at a small but nonzero $\sigma$ — the
reason the distance floor below is $0.125$ rather than $0$.

**A single $\sigma$ cannot do both jobs.** At $\sigma$ large compared with the
ring radius the eight modes have merged into one blob and the score is
essentially $-x/(\text{var}+\sigma^2)$: it knows the coarse shape and nothing
else. At $\sigma$ small the score points precisely, but only locally, and a
Langevin chain started from noise never reaches it. The fix is to use every
$\sigma$ in sequence, from large to small, which is why the model is
*time-dependent*, why the sampler has a schedule, and why the variants below are
mostly about the schedule.

One field, three uses:

```
                       -a sigma^2 s   (probability-flow ODE: deterministic)
   noise  --------->  data
                       -2 a sigma^2 s dt + sqrt(2 a sigma^2) dw   (reverse SDE)
                       eta s + sqrt(2 eta) z  at each sigma      (Langevin)
```

The ODE is invertible and gives exact likelihoods. The SDE injects noise and is
more forgiving of a bad score. Langevin needs no time discretisation at all, just
a list of temperatures. The demo runs all three on the same network and they land
in the same place.

## Variants

| variant | what changes | when to pick it |
|:--|:--|:--|
| `score_matching` | weight $1$ on every level | textbook DSM; low $\sigma$ only |
| `denoising_score` | weight $\sigma^2$ (NCSN) | default; accurate everywhere |
| `predictor_corrector` | SDE + one Langevin step | best quality per call |
| `ode_solver` | probability-flow ODE | likelihoods, inversion |
| `annealed_langevin` | Langevin per level | simplest sampler |

### `score_matching` and `denoising_score`

These are two *trainings*, differing only in the per-sample weight. The first is
the objective of Song et al. (2021), eq. 7: the plain $L^2$ distance between the
model's score and the score of the conditional density. The second is Song &
Ermon's NCSN objective, which multiplies level $\sigma_i$'s term by
$\sigma_i^2$ — exactly enough to cancel the $1/\sigma^2$ that the conditional
score carries.

The consequence is visible in the first table of the demo. With weight $1$ the
loss at $\sigma=0.06$ is $277$ times larger than at $\sigma=6$, so the network
optimises the smallest scale and lets the rest drift: relative error $5.99$ and
cosine $-0.10$ at $\sigma=6$. With weight $\sigma^2$ the per-level terms have
comparable size and every scale is fit to within $\pm0.1$ in cosine until the
empirical score becomes spiky.

### `predictor_corrector`, `ode_solver`, `annealed_langevin`

Three samplers over one trained field.

`predictor_corrector` alternates one reverse-SDE step with one Langevin step at
the same $\sigma$. The predictor moves the samples between noise levels; the
corrector re-equilibrates them at the current one, which fixes the drift error
the predictor accumulates. It is the most accurate sampler per unit of
wall-clock time and the one to use for images.

`ode_solver` drops the noise and integrates the probability-flow ODE, which has
the same marginals as the reverse SDE but is deterministic and invertible. The
demo's round trip — 200 Heun steps down and 200 back — returns the starting
points to $4.3\times10^{-5}$. Determinism buys exact likelihoods (via the
instantaneous change of variables) and lets a 200-step sampler be distilled into
a 4-step one.

`annealed_langevin` ignores the SDE entirely: at each level run a fixed number of
Langevin steps with step size $\propto\sigma_i^2$. It is the easiest to reason
about and the easiest to break, because the step size and the level spacing are
both hand-set.

## Derivation

### The objective

Let $p_\sigma(x)=\int p(x_0)\,\mathcal{N}(x;x_0,\sigma^2 I)\,dx_0$. The score
matching objective is

$$\mathcal{J}(\theta)=\mathbb{E}_{p_\sigma(x)}
  \big\|s_\theta(x,\sigma)-\nabla_x\log p_\sigma(x)\big\|^2 \qquad (1)$$

and it is not computable, because $\nabla\log p_\sigma$ is the thing being
learned. Denoising score matching (Vincent 2011) replaces it with a conditional
expectation that is:

$$\mathcal{J}(\theta)=\mathbb{E}_{p(x_0)p_\sigma(x|x_0)}
  \big\|s_\theta(x,\sigma)-\nabla_x\log p_\sigma(x|x_0)\big\|^2+C \qquad (2)$$

The two differ by a constant that does not involve $\theta$, so the minimisers
coincide. For a Gaussian kernel the conditional score is available in closed
form,

$$\nabla_x\log p_\sigma(x|x_0)=-\frac{x-x_0}{\sigma^2}
  =-\frac{\varepsilon}{\sigma},\qquad x=x_0+\sigma\varepsilon \qquad (3)$$

so training needs nothing but samples: draw $x_0$, draw $\varepsilon$, form
$x$, and regress.

### The network's parameterisation, and why $\sigma^2$

Write $s_\theta(x,\sigma)=f_\theta(x,\sigma)/\sigma$ and let $f_\theta$ regress
$-\varepsilon$. Then (2) becomes $\|f_\theta+\varepsilon\|^2/\sigma^2$: the
$1/\sigma^2$ is the difficulty of the problem at that scale, and it is the
reason the loss must be reweighted.

$$w(\sigma)=1:\ \frac{\|f+\varepsilon\|^2}{\sigma^2},\qquad
  w(\sigma)=\sigma^2:\ \|f+\varepsilon\|^2 \qquad (4)$$

The first column is `score_matching`; the second is `denoising_score`. Because
the two networks share everything else, the demo's first table isolates the
weight's effect with no confound.

The same parameterisation is why a DDPM $\varepsilon$-predictor *is* a score
model: $\varepsilon_\theta(x_t,t)=-\sigma_t\,s_\theta(x_t,\sigma_t)$.

### The forward SDE and its reverse

Choose the variance-exploding process

$$dx=g(t)\,dw,\qquad g(t)^2=\frac{d\sigma^2(t)}{dt}
  \qquad (5)$$

whose marginals are exactly $p_{\sigma(t)}$. Any increasing $\sigma(t)$ works;
the code uses the geometric schedule $\sigma(u)=\sigma_{\max}
(\sigma_{\min}/\sigma_{\max})^u$ so that $d\log\sigma/du$ is the constant
$\alpha=\log(\sigma_{\max}/\sigma_{\min})$.

Anderson's reverse-time result gives a process that runs from
$\sigma_{\max}$ back to $\sigma_{\min}$ and has the same marginals:

$$dx=-g(t)^2\,\nabla_x\log p_t(x)\,dt+g(t)\,d\bar w \qquad (6)$$

with $t$ decreasing. Discretising in $u$ with step $\Delta u>0$:

$$x\leftarrow x+2\alpha\sigma^2\,s_\theta(x,\sigma)\,\Delta u
  +\sigma\sqrt{2\alpha\,\Delta u}\;z,\qquad z\sim\mathcal{N}(0,I)
  \qquad (7)$$

which is `reverse_sde` in six lines. Both coefficients scale with
$g^2=2\alpha\sigma^2$: the drift is what pulls the sample to the data, the
diffusion is what keeps the trajectory distributed as $p_\sigma$ rather than
collapsed onto it.

### The probability-flow ODE

Setting the diffusion to zero while compensating with half the drift leaves the
marginals unchanged:

$$\frac{dx}{dt}=-\tfrac12 g(t)^2\,\nabla_x\log p_t(x)
  \quad\Longrightarrow\quad \frac{dx}{du}=\alpha\sigma^2\,s_\theta(x,\sigma)
  \qquad (8)$$

Integrating (8) from $u=0$ to $u=1$ maps the prior to the data, and because the
right-hand side has no noise the map is a deterministic function of the start
point — invertible when the score is smooth.

For a Gaussian data distribution the solution is available in closed form, which
is what the demo's analytic check exploits. If $p_0=\mathcal{N}(0,vI)$ then
$p_\sigma=\mathcal{N}(0,(v+\sigma^2)I)$ and (8) is linear:

$$\frac{dx}{du}=-\frac{\alpha\sigma^2(u)}{v+\sigma^2(u)}\,x
  \quad\Longrightarrow\quad
  x(1)=x(0)\sqrt{\frac{v+\sigma_{\min}^2}{v+\sigma_{\max}^2}} \qquad (9)$$

so starting from $x(0)\sim\mathcal{N}(0,(v+\sigma_{\max}^2)I)$ ends at
$\mathcal{N}(0,(v+\sigma_{\min}^2)I)$ exactly. The demo starts there rather than
at $\mathcal{N}(0,\sigma_{\max}^2 I)$ — the model's own prior — and gets variance
$1.0094$ against the target $1.0036$.

### Annealed Langevin

At a single noise level the Langevin chain

$$x\leftarrow x+\eta\,s_\theta(x,\sigma)+\sqrt{2\eta}\;z \qquad (10)$$

has stationary distribution $p_\sigma$ for step $\eta$ small enough that
$\eta/\sigma^2<2$. So run it at $\sigma_{\max}$ until it mixes, then lower the
temperature and run again, ending at $\sigma_{\min}$. The demo uses
$\eta=0.2\sigma^2$ and ten geometric levels, thirty steps each. No SDE, no
discretisation of $g$; the error is entirely in the schedule.

## Code walkthrough

### The data and the metric

Eight modes, uniformly, so that a sampler cannot pass by learning the
frequencies of a skewed design:

```python
    rng = np.random.default_rng(seed)
    x = np.vstack([c + rng.normal(0.0, SPREAD, (per_mode, DIM))
                   for c in centres()])
    y = np.repeat(np.arange(MODES), per_mode)
    order = rng.permutation(len(y))
```

```python
    s = np.asarray(samples, dtype=float)
    d = np.linalg.norm(s[:, None, :] - centres()[None], axis=2)
    share = np.bincount(d.argmin(axis=1), minlength=MODES) / len(s)
    return int(np.sum(share > 0.03)), float(share.max()), float(d.min(1).mean())
```

`share` is the fraction of samples that fall nearest each centre. Reporting the
largest share and the mean distance catches the two failure modes that coverage
alone hides: a mode can be "covered" by three samples while 40% of the mass sits
on one, and a sampler can cover all eight while placing every sample at distance
$0.5$ from them.

### The exact score — the reference the model is graded against

This is the most useful function in the file. The data is a finite sample, so its
convolution with a Gaussian is a finite mixture, and the score of that mixture is
closed form:

```python
    diff = x[:, None, :] - np.asarray(data, dtype=float)[None, :, :]
    log_w = -0.5 * (diff ** 2).sum(axis=2) / sigma ** 2
    log_w = log_w - log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    w = w / w.sum(axis=1, keepdims=True)
    return (w[:, :, None] * (-diff / sigma ** 2)).sum(axis=1)
```

`w` is the posterior responsibility of each data point for the sample, and the
returned vector is the responsibility-weighted average of
$-(x-x_i)/\sigma^2$. No training, no approximation beyond the empirical sample
itself. Every score number in the demo is a comparison against it, so a bug in
the network cannot hide behind a bug in the metric. The same function appears in
the integrity check, where its finite differences agree with the gradient of the
log mixture to $8\times10^{-9}$.

### Time features and the network

```python
    u = np.asarray(u, dtype=float)[:, None]
    freq = np.pi * (2.0 ** np.arange(WAVES))[None, :] * u
    return np.concatenate([np.sin(freq), np.cos(freq)], axis=1)
```

$u\in[0,1]$ is log-noise, not noise: level $0.06$ and level $6$ are two decades
apart, and a linear embedding of $\sigma$ would spend almost all its resolution
near the top. Four octaves of sine and cosine over $u$ give the two-layer MLP
enough resolution to tell adjacent scales apart without degenerating into a
lookup table.

### The training step

```python
            x0 = x[rng.integers(0, len(x), self.batch)]
            u = rng.uniform(0.0, 1.0, self.batch)
            sd = self.sigma_max * (self.sigma_min / self.sigma_max) ** u
            eps = rng.normal(0.0, 1.0, x0.shape)
            out, cache = _forward(self.net, x0 + sd[:, None] * eps, _features(u))
            scale = np.ones(self.batch) if weighted else 1.0 / sd ** 2
            dout = 2.0 * scale[:, None] * (out + eps) / self.batch
```

Each point gets its own noise level, drawn log-uniformly. That is the continuous
version of a fixed ladder of levels and it means the network sees a different
grid every step, which costs nothing and removes the ladder as a design choice.
`out + eps` is the residual of (4); `scale` is the variant. The factor $2$ is the
derivative of the square and the $1/\text{batch}$ makes `dout` the gradient of a
mean — the one line where a stray factor of two silently halves the learning
rate.

### The score

```python
        u = np.log(self.sigma_max / sigma) / np.log(self.sigma_max / self.sigma_min)
        u = np.full(len(x), float(np.clip(u, 0.0, 1.0)))
        return _forward(self.net, x, _features(u))[0] / sigma
```

The clip matters. The network was trained on $u\in[0,1]$; asking it for
$\sigma=100$ evaluates features at an extrapolated phase where the answer is
arbitrary, and the sampler asks for exactly that if $\sigma_{\max}$ is set
wrong. Clamping turns an extrapolation into a saturation.

### The reverse SDE

```python
    a = alpha(sigma_min, sigma_max)
    grid = np.linspace(0.0, 1.0, steps + 1)
    for i in range(steps):
        sd = sigma_at(float(grid[i]), sigma_min, sigma_max)
        tau = float(grid[i + 1] - grid[i])
        drift = 2.0 * a * sd ** 2 * score(x, sd) * tau
        x = x + drift + sd * np.sqrt(2.0 * a * tau) * rng.normal(size=x.shape)
```

This is (7) with `tau` $=\Delta u$. The factor `2*a*sd**2` must appear in *both*
the drift and the noise; using it in one and not the other produces samples
whose variance is wrong by the same factor, and the error is invisible in a
scatter plot until it is large. Note that the loop runs $u$ from $0$ to $1$,
i.e. $\sigma$ from $\sigma_{\max}$ down: reversing time reverses the direction
of the grid, not the sign of the drift.

### The probability-flow ODE

```python
        u0, u1 = float(grid[i]), float(grid[i + 1])
        s0, s1 = (sigma_at(u0, sigma_min, sigma_max),
                  sigma_at(u1, sigma_min, sigma_max))
        h = u1 - u0
        f0 = a * s0 ** 2 * score(x, s0)
        guess = x + h * f0
        f1 = a * s1 ** 2 * score(guess, s1)
        x = x + 0.5 * h * (f0 + f1)
```

Heun's method: an Euler predictor, a second evaluation at the predicted point,
and the average of the two slopes. It is second order for one extra network
call, and the ODE is stiff near $u=0$ where $\sigma$ changes fastest in absolute
terms, which is where the second order pays. The `forward=False` branch reverses
`grid`, which is the entire difference between sampling and inversion.

### Annealed Langevin

```python
    total = np.geomspace(sigma_max, sigma_min, levels)
    per_level = max(1, steps // levels)
    for sd in total:
        step = 0.2 * sd ** 2
        for _ in range(per_level):
            x = (x + step * score(x, float(sd))
                 + np.sqrt(2.0 * step) * rng.normal(size=x.shape))
```

`step = 0.2 * sd**2` keeps $\eta/\sigma^2=0.2$ at every level, so the chain is
stable and mixes at the same rate everywhere. A constant step size would be too
large at the first level and too small at the last. `np.geomspace` spaces the
levels evenly in $\log\sigma$, matching the training distribution.

## Complexity

$T$ training steps, batch $n$, network width $h$, input width $d+2W$ with $d=2$
and $W=4$.

| stage | cost | here |
|:--|:--|:--|
| one training step | $O(n(Wh+h^2+hd))$ | $9.2\times10^6$ flops |
| score at one $\sigma$ | $O(n\,h^2)$ | 4.6M multiply-adds |
| reverse SDE | $O(\text{steps}\cdot n h^2)$ | 200 evaluations |
| flow ODE (Heun) | $O(2\,\text{steps}\cdot n h^2)$ | 400 evaluations |
| annealed Langevin | $O(\text{steps}\cdot n h^2)$ | 200 evaluations |

The model is 18178 parameters ($(2+8)\cdot128$, two $128^2$ layers, $128\cdot2$)
and each fit is 4000 steps. The demo fits five networks — `score_matching` and
`denoising_score` separately, and one for each remaining sampler, which is
wasteful but keeps every variant self-contained — plus the analytic checks, in
about thirty seconds.

The exact-score reference is the only quadratic term: $O(nm)$ for $n$ queries
against $m$ data points, $256\times2048$ per call in the table. That is why the
score table uses 256 held-out points rather than the full test set.

## Failure modes

**The unweighted objective ignores the large noise levels.** `score_matching`
reports relative error $5.99$ and cosine $-0.10$ at $\sigma=6$, and $-0.60$ at
$\sigma=3$, while still sampling all eight modes. The diagnostic is the score
table, not the samples: if the cosine at $\sigma_{\max}$ is below $0.9$, the
first third of every trajectory is being pushed by a field that is not the score,
and the model has quietly become a sampler with no theory behind it.

**$\sigma_{\max}$ too small.** The ring has radius $2$ and $\sigma_{\max}=6$; at
that scale the data-blind approximation $-x/(2+\sigma^2)$ is still only cosine
$0.937$ with norm ratio $1.20$. The eight-fold symmetry of the ring survives
three noise lengths of blur. With $\sigma_{\max}=2$ the modes would not merge at
all and the prior $\mathcal{N}(0,\sigma_{\max}^2)$ would be the wrong shape, so
the sampler starts from a distribution the score has never seen. The rule is
$\sigma_{\max}\gtrsim3\times$ the data radius, and the diagnostic is the ratio
of the norm of $s_\theta$ to the norm of $-x/(\mathrm{var}+\sigma^2)$ at
$\sigma_{\max}$.

**$\sigma_{\min}$ too large.** The sampler stops at $\sigma_{\min}$, so every
sample keeps $\sigma_{\min}$ of noise. Here that is $0.06$ per coordinate against
a spread of $0.08$, and the floor is $\sqrt{0.08^2+0.06^2}\,\mathbb{E}\|z\|=
0.125$; the best sampler in the table achieves $0.143$. Making $\sigma_{\min}$
ten times smaller lowers the floor but makes the last steps of the trajectory
depend on a score the network cannot resolve: its cosine against the exact
empirical score at $\sigma=0.3$ is $0.868$, and that is already the weakest point
of the fit.

**Initialising the ODE from the wrong prior.** `sample()` starts at
$\mathcal{N}(0,\sigma_{\max}^2 I)$, which ignores the data's variance
($\mathrm{var}=2$ per coordinate here, $\sigma_{\max}^2=36$). The SDE absorbs
the mismatch because it injects noise at every step; the ODE does not, and its
variance comes out $0.6\%$ high with the correct prior and $2.2\%$ low with
$\mathcal{N}(0,\sigma_{\max}^2 I)$. No harm for images, where
$\sigma_{\max}^2$ is orders of magnitude larger than the data variance, but it
is the reason a distilled ODE sampler needs its prior checked.

## Applications

**Images.** NCSN and the SDE formulation are the direct ancestors of every
score-based image model; `predictor_corrector` is the sampler of choice when
sample quality matters more than speed.

**Audio and speech.** WaveGrad and DiffWave are $\varepsilon$-predictors, i.e.
score models on a spectrogram or a waveform, with the noise ladder chosen to
match the signal's dynamic range rather than a generic geometric schedule.

**Inverse problems — the reason the field, not the density.** Conditional
sampling is one extra gradient: to sample from $p(x\mid y)$ run the reverse SDE
with $\nabla\log p_t(x)+\nabla\log p(y\mid x)$. Inpainting, denoising,
deblurring, MRI reconstruction and super-resolution all become "plug in a
likelihood", with no retraining. A GAN cannot do this, and a density model cannot
do it without an intractable integral.

**Likelihoods and inversion.** The probability-flow ODE gives an exact
log-likelihood by the instantaneous change of variables, and its invertibility
gives an encoder: the demo's round trip is $4.3\times10^{-5}$ after 400 network
calls. That is how a score model is turned into a lossless codec or a 4-step
distillation target.

**The trap.** Sampling quality is a weak test. The unweighted model in the first
table has a score that is anti-correlated with the truth at $\sigma=3$ and still
covers all eight modes, because the reverse SDE only needs the drift to be
roughly inward at large noise. Grade the field against a known score, and grade
the sampler on a distribution whose marginals you can compute.

## References

- Hyvärinen. *Estimation of Non-Normalized Statistical Models by Score
  Matching.* JMLR 2005. The original identity, and why the normalising constant
  disappears.
- Vincent. *A Connection Between Score Matching and Denoising Autoencoders.*
  Neural Computation 2011. Equation (2): the conditional score is enough.
- Song, Ermon. *Generative Modeling by Estimating Gradients of the Data
  Distribution.* NeurIPS 2019. NCSN: the $\sigma^2$ weighting, the noise ladder
  and annealed Langevin.
- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole. *Score-Based Generative
  Modeling through Stochastic Differential Equations.* ICLR 2021. The SDE view,
  the probability-flow ODE, predictor-corrector sampling.
- Anderson. *Reverse-Time Diffusion Equations.* Stochastic Processes and their
  Applications 1982. The theorem behind (6).
- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
  The discrete cousin; $\varepsilon_\theta=-\sigma_t s_\theta$ is the bridge.
- Kadkhodaie, Simoncelli. *Solving Linear Inverse Problems Using the Prior
  Implied by a Denoiser.* 2021. Why the score, not the density, is the right
  object for inverse problems.
