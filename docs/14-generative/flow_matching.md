# Flow matching — regress a velocity, not a density

A flow model is an ordinary differential equation. A network $v_\theta(x,t)$
defines

$$\frac{dx}{dt}=v_\theta(x,t),\qquad x(0)\sim p_0 \qquad (1)$$

and if the field is right, integrating from $t=0$ to $t=1$ turns a standard
normal into a sample from the data. Nothing is simulated during training: no
noising chain, no reverse-time SDE, no likelihood. The field is fit by
regression, one pair of points at a time.

The regression target is the only subtle part. The field that transports the
*marginals* is $v_t(x)=\mathbb{E}[\dot x_t\mid x_t=x]$, which needs the
posterior over the endpoints and is as hard as the density. Flow matching
sidesteps it: choose any path $x_t$ with $x_0\sim p_0$, $x_1\sim p_1$, and
regress the network on the path's *conditional* velocity $\dot x_t$. The
gradients of the conditional and marginal objectives agree, so a minimiser of
the easy problem is a minimiser of the hard one.

Everything else is a design choice about the path and the pairing. The linear
path $x_t=(1-t)x_0+tx_1$ is the default. The trigonometric path
$x_t=\cos(\pi t/2)x_0+\sin(\pi t/2)x_1$ is the variance-preserving alternative.
The pairing can be independent, which is simple but leaves the field averaging
over destinations, or transported, which pairs each noise sample with a nearby
data point and shortens the paths. Rectified flow takes the second idea to its
conclusion: run the model once, record where each sample went, and retrain on
those pairs. The new trajectories are almost straight.

The demo trains all four on 2048 points from eight Gaussians on a ring. The
straightness of the learned trajectories separates them cleanly — $1.446$ for
plain flow matching, $1.001$ after one reflow — and straightness predicts how
few Euler steps suffice: at two steps the reflow model is already at distance
$0.201$ from the nearest mode, while the baseline is at $0.829$. Against the
exact marginal velocity, which is available in closed form because the data is
a Gaussian mixture, the baseline field is $12.9\%$ off in pooled relative
$L^2$; the trigonometric model is $18.2\%$ off and still samples well.

## Intuition

A flow is a set of trajectories that begin in the noise cloud and end on the
data. The network is not asked to know the density; it is asked for the
tangent of the trajectory passing through each point.

```
  prior N(0, I)              learned flow                data (8 modes)
        .   .                .  -->  .                 .  .  .
      .       .             /       \               .          .
      .       .     ==>    |   x   |       ==>     .          .
      .       .             \       /               .          .
        .   .                '  <--  '                 .  .  .

   straight-ish paths with a good coupling; curved crossings with a bad one
```

Three facts make this workable.

**The conditional velocity is free.** Given a pair $(x_0,x_1)$ and a time $t$,
the path and its derivative are closed-form. For the linear path the target is
$x_1-x_0$; for the trigonometric path it is
$-\frac{\pi}{2}\sin(\frac{\pi t}{2})x_0+\frac{\pi}{2}\cos(\frac{\pi t}{2})x_1$.
No model, no expectation, no variance reduction.

**The marginal field is a conditional mean.** At a point $x$, many pairs can
pass through $x_t=x$. The L2-optimal prediction is their average. That average
is exactly the velocity whose flow has $p_t$ as its marginal, by the continuity
equation. So regression on individual pairs estimates the transport field, not
a noisy version of it.

**Straightness is the price of coupling.** With independent pairs, a noise
sample near the origin has no idea which of the eight modes it will become, so
its trajectory must wander while the field averages over destinations. Pair it
with a nearby data point and the trajectory is shorter. Reflow makes the
pairing self-consistent: the model's own output defines the pairs on which it
is retrained, and a straight path can be integrated with one or two Euler
steps.

The trigonometric path is the odd one out. Its marginal velocity is *zero* at
$t=0$: the conditional target is $\frac{\pi}{2}x_1$, but $x_1$ is independent
of $x_0$, so the conditional mean vanishes. The same happens at $t=1$ in the
other direction. The field is therefore small and hard to estimate at both
ends, and a deterministic sampler is sensitive to the error. The stochastic
interpolant sampler adds noise, which lets the trajectory correct itself; the
demo runs both and they land within $0.002$ of each other.

## Variants

| variant | path and pairing | when to pick it |
|:--|:--|:--|
| `flow_matching` | linear, independent | baseline; simple and stable |
| `rectified_flow` | linear, then reflow | few-step sampling |
| `stochastic_interpolant` | trigonometric, independent | noise-robust sampling |
| `optimal_transport` | linear, sorted coupling | shorter paths, cheap OT |

### `flow_matching`

The original conditional flow matching objective with the linear interpolant
and independent pairing. It trains in one pass and produces good samples; its
weakness is curvature. The demo's trajectories are $1.446$ times longer than
the straight-line distance between their endpoints, and Euler needs tens of
steps to average that curvature out.

### `rectified_flow`

Reflow. Train once, integrate the learned ODE from a fresh batch of noise to
get pairs $(z,T(z))$, then train a second model on the linear interpolant
between those pairs. Because the pairs come from a deterministic map, the new
conditional velocity is nearly constant along each path, and the trained field
is nearly straight: $1.001$ in the demo. The second pass costs another full
training run, but it buys a sampler that is accurate at two steps.

The catch is that the pairs are generated by the first model, so its mistakes
are baked into the second. Reflow straightens the transport; it does not fix
missing modes, and the demo's reflow model is slightly *less* accurate at 100
steps ($0.161$ versus $0.133$) than the baseline while being far better at two.

### `stochastic_interpolant`

The trigonometric path, trained by the same regression. Its selling point is
that the velocity determines the score: for this path,
$\nabla\log p_t=-x+\frac{2\sin(\pi t/2)}{\pi\cos(\pi t/2)}v_t$, so the same
network supports both a deterministic ODE sampler and a stochastic one. The
stochastic sampler adds annealed Langevin noise, which preserves the marginals
and repairs some of the field's error. The path itself is curved ($1.234$), so
it is not the few-step choice.

### `optimal_transport`

Pair the noise cloud and the data cloud by optimal transport instead of
independently. The exact assignment is cubic, so the demo uses the standard
relaxation: project both clouds onto the diagonal, sort, and pair by rank. The
mean squared displacement of the pairs drops from $5.967$ to $3.318$, and the
learned trajectories shorten to $1.157$. The cost is a rougher field: the OT
model needs 12000 training steps to reach $0.141$, twice the baseline's budget.

## Derivation

### The continuity equation

Let $p_t$ be the density of $x_t$. Conservation of mass for the flow (1) is

$$\frac{\partial p_t}{\partial t}+\nabla\cdot\big(p_t\,v_t\big)=0
  \qquad (2)$$

If $x_t$ is generated by a path with derivative $\dot x_t$, then
$v_t(x)=\mathbb{E}[\dot x_t\mid x_t=x]$ satisfies (2) whenever the path's
marginals are differentiable. This is the field the network must learn.

### Why the conditional objective works

The marginal objective is

$$\mathcal{L}(\theta)=\mathbb{E}_{t,x_t}
  \big\|v_\theta(x_t,t)-\mathbb{E}[\dot x_t\mid x_t]\big\|^2 \qquad (3)$$

and the conditional one, which is computable from pairs, is

$$\mathcal{L}_{\mathrm{CFM}}(\theta)=\mathbb{E}_{t,x_0,x_1}
  \big\|v_\theta(x_t,t)-\dot x_t\big\|^2 \qquad (4)$$

Expanding both squares, the cross terms differ by a term linear in
$v_\theta$ whose expectation is zero because
$\mathbb{E}[\dot x_t\mid x_t]$ is the conditional mean. The two objectives
differ by $\mathbb{E}[\mathrm{Var}(\dot x_t\mid x_t)]$, a constant in $\theta$.
So their minimisers coincide, and (4) is a simulation-free regression.

### The linear path, and the exact field for a mixture

For $x_t=(1-t)x_0+tx_1$ the derivative is $u=x_1-x_0$, and

$$v_t(x)=\mathbb{E}[x_1\mid x_t=x]-\mathbb{E}[x_0\mid x_t=x] \qquad (5)$$

The demo's data is an equal mixture of eight Gaussians
$\mathcal{N}(\mu_k,\sigma^2I)$, so $p_t$ is the same mixture convolved with
$\mathcal{N}(0,(1-t)^2I)$ and every posterior is closed form:

$$p_t(x)=\frac{1}{8}\sum_{k=1}^{8}
  \mathcal{N}\big(x;\,t\mu_k,\,[(1-t)^2+t^2\sigma^2]I\big) \qquad (6)$$

Write $r_k(x)$ for the responsibility of component $k$ and
$V=(1-t)^2+t^2\sigma^2$. Then

$$\mathbb{E}[x_1\mid x]=\sum_k r_k\Big(\mu_k+
  \frac{t\sigma^2}{V}(x-t\mu_k)\Big),\qquad
  \mathbb{E}[x_0\mid x]=\frac{x-t\,\mathbb{E}[x_1\mid x]}{1-t}
  \qquad (7)$$

and (5) gives the reference field. This is what `mixture_moments` computes;
the demo grades the learned velocity against it on points drawn from $p_t$
itself. The score is $\nabla\log p_t=-\mathbb{E}[x_0\mid x]/(1-t)$, which the
demo checks against finite differences of the log mixture to $2.1\times10^{-9}$.

### The trigonometric path and its derivative

For $x_t=a_tx_0+b_tx_1$ with $a_t=\cos(\frac{\pi t}{2})$ and
$b_t=\sin(\frac{\pi t}{2})$,

$$\dot x_t=\dot a_tx_0+\dot b_tx_1
  =-\frac{\pi}{2}\sin\!\Big(\frac{\pi t}{2}\Big)x_0
  +\frac{\pi}{2}\cos\!\Big(\frac{\pi t}{2}\Big)x_1 \qquad (8)$$

The coefficients are easy to get wrong: $\dot a$ goes with $x_0$ and $\dot b$
with $x_1$, so the sine multiplies $x_0$ and the cosine multiplies $x_1$.
Writing $-\frac{\pi}{2}a_tx_0+\frac{\pi}{2}b_tx_1$ instead still hits both
endpoints and still looks plausible, but it trains the network on a different
field. The demo's finite-difference check of (8) is the cheapest way to catch
it.

The marginal moments follow the same pattern with $V=a_t^2+b_t^2\sigma^2$:

$$\mathbb{E}[x_1\mid x]=\sum_k r_k\Big(\mu_k+
  \frac{b_t\sigma^2}{V}(x-b_t\mu_k)\Big),\qquad
  \mathbb{E}[x_0\mid x]=\frac{x-b_t\,\mathbb{E}[x_1\mid x]}{a_t}
  \qquad (9)$$

and $v_t=\dot a_t\mathbb{E}[x_0\mid x]+\dot b_t\mathbb{E}[x_1\mid x]$.

### The score, and the stochastic sampler

For this path the score is available from the same posterior:

$$\nabla\log p_t(x)=-\frac{\mathbb{E}[x_0\mid x]}{a_t} \qquad (10)$$

Eliminating $\mathbb{E}[x_0\mid x]$ between (10) and the velocity identity
$v_t=\dot a_t\mathbb{E}[x_0]+\dot b_t\mathbb{E}[x_1]$ gives

$$\nabla\log p_t(x)=-x+\frac{2b_t}{\pi a_t}\,v_t(x) \qquad (11)$$

The demo checks (11) against the exact mixture score to $2.7\times10^{-15}$.
Because the right-hand side needs only $v_t$, a single trained network supports
the stochastic interpolant SDE

$$dx=\Big(v_t+\frac{\varepsilon}{2}\nabla\log p_t\Big)dt
  +\sqrt{\varepsilon}\,dw \qquad (12)$$

For any $\varepsilon(t)\ge0$ the Fokker-Planck equation cancels the extra
diffusion against the score drift, so the marginals stay $p_t$. The code
anneals $\varepsilon$ to zero by $t=0.9$, because $a_t\to0$ makes (11)
singular at the data end.

### Reflow

Let $T$ be the map defined by integrating the trained field from $t=0$ to $1$.
Reflow draws $z\sim p_0$, sets $x_1=T(z)$, and trains a new field on the pairs
$(z,x_1)$. If the new field were exactly the straight-line field
$v(x,t)=x_1-z$ along each pair, one Euler step would be exact. The demo
measures the residual curvature as

$$S=\frac{\mathbb{E}\big[\int_0^1\|\dot x_t\|\,dt\big]}
  {\mathbb{E}\big[\|x_1-x_0\|\big]} \qquad (13)$$

which is $1$ for a straight line. One reflow pass takes the baseline from
$1.446$ to $1.001$; the residual is the second-order error of the first model.
Repeated passes can straighten further, at the cost of another training run
and a greater risk of inheriting the first model's blind spots.

### The transport coupling

The static OT problem is

$$\min_{\pi\in\Pi(p_0,p_1)}
  \int\|x_1-x_0\|^2\,d\pi(x_0,x_1) \qquad (14)$$

with $\Pi$ the couplings with the right marginals. The exact solution in one
dimension is the monotone rearrangement: sort both samples and pair by rank.
In two dimensions the demo projects onto the diagonal $u=(1,1)/\sqrt2$ and
applies the one-dimensional rule. That is not the full OT map, but it is a
valid coupling and it lowers the cost by $44\%$ on the demo's batch. A better
coupling means shorter paths, which is the same quantity reflow optimises.

### Euler integration

All samplers in the file are forward Euler:

$$x_{k+1}=x_k+h\,v_\theta(x_k,t_k),\qquad h=1/K \qquad (15)$$

For a smooth field the global error is $O(h)$, with a constant proportional to
the curvature of the trajectories. A straight field has zero curvature, which
is why the reflow row of the step table is flat and the baseline row is not.

## Code walkthrough

### The two paths

```python
    t = np.asarray(t, dtype=float)[:, None]
    if kind == "linear":
        return (1.0 - t) * x0 + t * x1, x1 - x0
    if kind == "trig":
        a, b = np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)
        u = (-0.5 * np.pi * b * x0 + 0.5 * np.pi * a * x1)
        return a * x0 + b * x1, u
```

The time is reshaped once so that both branches broadcast over rows. The
trigonometric derivative is the corrected version of (8); the demo checks it
against a central difference of $x_t$ with $h=10^{-6}$ and gets
$3.3\times10^{-10}$. That check is worth writing before any training: the
wrong coefficients are invisible in the endpoint test, because both endpoints
are hit regardless.

### The coupling

```python
    if kind == "independent":
        return x1
    if kind != "sorted":
        raise ValueError(f"unknown coupling {kind!r}")
    direction = np.ones(x0.shape[1]) / np.sqrt(x0.shape[1])
    a = np.argsort(x0 @ direction, kind="stable")
    b = np.argsort(x1 @ direction, kind="stable")
    out = np.empty_like(x1)
    out[a] = x1[b]
    return out
```

`out[a] = x1[b]` is the rank pairing: the $i$-th smallest projection of $x_0$
is matched with the $i$-th smallest projection of $x_1$. `stable` keeps ties
deterministic. The projection is onto the diagonal rather than the direction
between the means because the ring is symmetric; any fixed direction gives the
same quality by symmetry, and the diagonal is the neutral choice.

### The exact field

```python
    mu = centres()
    var = a * a + b * b * SPREAD ** 2
    d = np.asarray(x, dtype=float)[:, None, :] - b * mu[None]
    log_r = -0.5 * (d ** 2).sum(axis=2) / var
    log_r = log_r - log_r.max(axis=1, keepdims=True)
    r = np.exp(log_r)
    r = r / r.sum(axis=1, keepdims=True)
    ex1 = (r[:, :, None] * (mu[None] + (b * SPREAD ** 2 / var) * d)).sum(axis=1)
    ex0 = (np.asarray(x, dtype=float) - b * ex1) / a
    return da * ex0 + db * ex1, -ex0 / a
```

This is (7) and (9) in one function, parameterised by the path's coefficients.
The log-sum-exp shift is not optional: at $t=0.05$ the responsibilities span
many orders of magnitude and the naive exponential underflows. The same
function returns the score, so the finite-difference check and the velocity
check share a reference. It assumes an independent coupling, which is why it is
used only for `flow_matching` and `stochastic_interpolant`.

### Features and the training step

```python
    t = np.asarray(t, dtype=float)[:, None]
    freq = np.pi * (2.0 ** np.arange(WAVES))[None, :] * t
    return np.concatenate([t, np.sin(freq), np.cos(freq)], axis=1)
```

```python
            t = rng.uniform(0.0, 1.0, self.batch)
            xt, u = path(cfg["path"], x0, x1, t)
            out, cache = _forward(net, xt, _features(t))
            dout = 2.0 * (out - u) / self.batch
            opt.step(net, _backward(net, cache, dout))
```

Three octaves of sine and cosine over $[0,1]$, plus the raw time, give the
two-layer MLP enough resolution to distinguish $t=0.1$ from $t=0.2$ without
turning the time input into a lookup table. The factor $2$ is the derivative of
the squared error and the $1/\text{batch}$ makes `dout` the gradient of the
mean; together with Adam's scale invariance, dropping either one changes the
effective learning rate by a large factor.

### Reflow

```python
        self.net = self._train(rng, x)
        if CONFIG[self.variant]["passes"] > 1:
            self.fitted = True
            start = rng.normal(0.0, 1.0, (len(x), DIM))
            end = euler(self.velocity, start, self.sample_steps)
            self.pairs = (start, end)
            self.net = self._train(rng, end, pairs=self.pairs)
```

The first model is set `fitted` before it is used, because `velocity` refuses
to run otherwise. `euler` uses the same 100-step grid as sampling, so the pairs
are exactly what the sampler would produce. The second `_train` call ignores
the coupling and draws the stored pairs, which is the whole point: the pairing
is now the model's own.

### Querying the field

```python
        x = _check_data(x)
        t = np.asarray(t, dtype=float)
        if t.shape != (len(x),):
            raise ValueError("t must have one value per row of x")
        if not np.all(np.isfinite(t)) or np.any(t < 0.0) or np.any(t > 1.0):
            raise ValueError("t must lie in [0, 1]")
        return _forward(self.net, x, _features(t))[0]
```

One time per row, not one scalar for the batch. That choice costs a broadcast
at the call site but makes the field usable for the exact checks, where each
row can sit at a different $t$. The range check turns an extrapolation into an
error instead of a silent garbage value.

### Euler and the stochastic sampler

```python
    dt = 1.0 / steps
    for i in range(steps):
        x = x + dt * velocity(x, np.full(len(x), i * dt))
    return x
```

```python
    h = 1.0 / steps
    for i in range(steps):
        t = i * h
        v = velocity(x, np.full(len(x), t))
        score = score_from_velocity(x, t, v)
        local = eps * max(0.0, 1.0 - t / NOISE_CUTOFF) ** 2
        x = (x + h * (v + 0.5 * local * score)
             + np.sqrt(local * h) * rng.normal(size=x.shape))
```

The deterministic loop is (15) with the field evaluated at the left endpoint.
The stochastic loop is (12): the score is recovered from the same velocity, the
noise is scaled by $\sqrt{\varepsilon h}$, and `NOISE_CUTOFF=0.9` switches it
off before the score's $1/a_t$ factor explodes. With `noise=1.0` the demo's
distance moves from $0.127$ to $0.129$ — the noise neither helps nor hurts at
this scale, which is the correct outcome for a field that is already close.

### Straightness

```python
    x = x0.copy()
    length = np.zeros(len(x))
    dt = 1.0 / steps
    for i in range(steps):
        nxt = x + dt * velocity(x, np.full(len(x), i * dt))
        length += np.linalg.norm(nxt - x, axis=1)
        x = nxt
    return float(np.mean(length) / np.mean(np.linalg.norm(x - x0, axis=1)))
```

The length is accumulated over the *discrete* trajectory, so `steps` must be
large enough that the polyline is a good approximation to the curve; 100 steps
is ample. The ratio is (13). It is the single most useful diagnostic in the
file: it predicts the few-step error better than the 100-step distance does,
and it distinguishes the variants even when all of them have converged.

## Complexity

With $d=2$, $W=3$, one hidden width $h=128$ and $T$ training steps:

| stage | cost | here |
|:--|:--|:--|
| one training step | $O(n(Wh+h^2+hd))$ | $9.1\times10^6$ flops |
| one fit | $O(T\,n(Wh+h^2+hd))$ | 6000 steps, about 6 s |
| one Euler step | $O(n\,h^2)$ | 256 rows, 4.6M flops |
| straightness | $O(K\,n\,h^2)$ | 100 evaluations |
| exact field | $O(8n)$ per time | 8 mixture components |
| sorted coupling | $O(n\log n)$ | 2048 pairs |

The network has 18050 parameters: $9\cdot128+128$, two $128^2$ layers, and
$128\cdot2+2$. The demo fits four models — the reflow model twice and the OT
model for twice as many steps — in about 37 s. The exact field is cheap
because the mixture has eight components; for a real dataset it would be
unavailable, which is exactly why the learned field is the useful object.

## Failure modes

**A path whose derivative is wrong.** The endpoint check passes for any
interpolant that starts at $x_0$ and ends at $x_1$, so it cannot catch swapped
coefficients in $\dot x_t$. We hit this: the trigonometric model trained on
$-\frac{\pi}{2}a_tx_0+\frac{\pi}{2}b_tx_1$ instead of (8) produced samples at
radius $2.40$ instead of $2.00$, rotated by $25^\circ$, with a mode distance of
$0.56$. The finite-difference check of $x_t$ against $\dot x_t$ caught it in
one line. Do that check before spending a training run.

**Grading the field on the wrong points.** At $t=0.5$ the exact velocity on
the *data* is $0.19$, and the model's absolute error there is $0.23$: on that
input the field looks wrong. But the data is far in the tail of $p_t$ at
$t=0.5$ — the path has already contracted — and on points actually drawn from
$p_t$ the same time has a field of $1.16$ and a relative error of $0.13$. The
demo therefore draws its test points from $x_t=a_tx_0+b_tx_1$. Grading on the
data manifold at mid-time measures extrapolation, not the field the sampler
uses, and it is the fastest way to convince yourself a working model is broken.

**Too few Euler steps.** Two steps on the baseline leave the samples at
distance $0.829$; the same two steps on the reflow model give $0.201$. The step
count is not a free parameter: it must resolve the trajectories' curvature, and
curvature is measured by (13), not guessed from the sample count.

**The one-dimensional coupling is not OT.** Sorting by one projection is exact
only when the cost is that projection. In two dimensions it can pair points
that cross, and the OT model needs 12000 steps to reach $0.141$, twice the
baseline's budget. The full assignment is $O(n^3)$ and is the honest choice
when the batch is small; Sinkhorn replaces it with a soft coupling at
$O(n^2)$ per iteration.

**Reflow inherits the first model's errors.** The reflow pairs come from the
model being improved, so a missing mode stays missing, and the second model's
100-step distance ($0.161$) is slightly worse than the baseline's ($0.133$).
Reflow buys straightness and few-step accuracy, not fidelity. It is also not
free: the second pass doubles the training cost, and repeating it has
diminishing returns.

**The score identity is conditional on the coupling.** Equation (11) uses
$x_1\perp x_0$ and $x_0\sim\mathcal{N}(0,I)$. With the sorted coupling the
joint is different, so the identity no longer holds and the stochastic sampler
would use the wrong score. The code refuses `noise > 0` on every path except
`trig`, which keeps the assumption local and testable.

**The trigonometric path's boundary layers.** Its marginal velocity is zero at
both endpoints in expectation, and the field changes quickly in the first and
last few percent of the time interval. The three-octave feature cannot resolve
a boundary layer narrower than about $0.1$, which is part of why the SI field's
pooled error ($0.182$) is worse than the linear path's ($0.129$). The samples
are still good because the ODE spends little time there and the stochastic
sampler can correct.

## Applications

**Images and video.** Rectified flow and OT-CFM are the training objectives
behind Stable Diffusion 3 and several video models. The appeal is the same as
here: a simulation-free regression, a straight-ish path, and a sampler that can
be distilled to a handful of steps.

**Speech and audio.** Flow matching for mel-spectrograms and waveforms
(Matcha-TTS, Voicebox) trains on the same conditional objective; the path is
often chosen so that the model's outputs are in a perceptually sensible range,
and the few-step property matters for real-time synthesis.

**Robot policies.** A policy that outputs an action chunk is a conditional
generative model. Flow-matching policies are cheaper to train than diffusion
policies and faster at inference, because a straight transport needs fewer
function evaluations inside the control loop.

**Distillation and fast sampling.** Reflow is the conceptual ancestor of
consistency models and progressive distillation: define the map, retrain on its
pairs, and repeat. Each round trades a training run for a lower step count.

**Inverse problems and conditioning.** The field can be conditioned on a label
or a measurement by adding a guidance term to the velocity, just as in
diffusion. The advantage is that the base model is a deterministic map, so a
conditional flow can be composed with a measurement operator without a
reverse-time SDE.

**The trap.** A low distance to the nearest mode does not prove the field is
right; a smooth wrong field can still land in the right basin. The demo
therefore checks three things at once: the field against a closed-form
reference, the sampler at several step counts, and the score identity for the
one path where it holds. Each catches a different bug.

## References

- Lipman, Chen, Ben-Hamu, Nickel, Le. *Flow Matching for Generative Modeling.*
  ICLR 2023. The conditional objective and the linear path.
- Liu, Gong, Liu. *Flow Straight and Fast: Learning to Generate and Transfer
  Data with Rectified Flow.* ICLR 2023. Reflow, straightness, few-step
  sampling.
- Albergo, Vanden-Eijnden. *Building Normalizing Flows with Stochastic
  Interpolants.* ICLR 2023. The trigonometric interpolant and its SDE.
- Tong, Fatras, Malkin, Huguet, Zhang, Rector-Brooks, Wolf, Bengio.
  *Improving and Generalizing Flow-Based Generative Models with Minibatch
  Optimal Transport.* 2024. OT-CFM and the coupling's effect on path length.
- Pooladian, Ben-Hamu, Domingo-Enrich, Amos, Lipman, Chen. *Multisample Flow
  Matching: Improving Transport Paths for Generative Models.* NeurIPS 2023.
- Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image
  Synthesis.* ICML 2024. The image-scale evidence for rectified flow.
- Lipman, Havasi, Holderrieth, Shaul, Le, Karrer, Chen, Lopez-Paz, Ben-Hamu,
  Nickel. *Flow Matching Guide and Code.* 2024. A current reference for the
  design space.
- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole. *Score-Based Generative
  Modeling through Stochastic Differential Equations.* ICLR 2021. The score
  and SDE view that (11) and (12) specialise.
