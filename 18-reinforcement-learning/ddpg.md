# DDPG — deterministic policy gradients, target smoothing and OU noise

Deep deterministic policy gradient (DDPG) extends DQN to continuous actions by
replacing the max over actions with a deterministic actor. The actor
$\mu_\theta(s)$ outputs one action; the critic $Q_\phi(s,a)$ scores
state-action pairs; the actor is updated by following the critic's gradient
with respect to the action, chained through the actor — the deterministic
policy gradient theorem. Target copies of both networks supply the bootstrap,
samples come from a replay buffer, and exploration is noise added to the
actor's output during data collection. The TD3 atom that follows this one
repairs DDPG's three known weaknesses; this atom keeps the original design
visible.

The demo is the point-mass task from the SAC atom. After 3,000 environment
steps the three variants return $-0.434$ (`ddpg`, Gaussian exploration),
$-0.532$ (`target_smoothing`) and $-0.853$ (`ou_noise`) per episode, against
$-0.352$ for the greedy heuristic that moves straight at the origin. Their
deterministic actions at position $+1$ are $-0.987$, $-0.994$ and $-0.962$;
at position $-1$ they are $+0.999$, $+0.966$ and $+0.997$, so all three have
learned the saturating shape of the optimal controller, with OU noise the least
accurate of the three. The demo also verifies the deterministic actor gradient
against finite differences, the OU recursion's noiseless decay, the two-stage
clipping of target smoothing, and the soft target update at its endpoints.

## Intuition

### A deterministic actor needs the critic's gradient, not its argmax

In continuous control the max over actions in the Q-learning target cannot be
computed by enumeration. DDPG replaces it with a learned maximiser: the actor
is trained so that $\mu_\theta(s)$ approximately maximises $Q_\phi(s,\cdot)$,
and the target uses the target actor at the next state. The actor's loss is
$-Q_\phi(s,\mu_\theta(s))$; differentiating through the critic gives
$\partial Q/\partial a$ at the actor's action, and differentiating through the
actor gives the rest of the chain. The actor therefore climbs the critic's
surface locally, which is exactly the deterministic policy gradient:
$\nabla_\theta J=\mathbb{E}[\nabla_\theta\mu_\theta(s)\,
\nabla_a Q_\phi(s,a)|_{a=\mu_\theta(s)}]$.

### Exploration is someone else's job

A deterministic policy explores nothing by itself. DDPG adds noise to the
actor's output while collecting data and removes the noise when acting. White
Gaussian noise explores independently at each step, which is poor for systems
with inertia — consecutive random actions cancel out. Ornstein-Uhlenbeck noise
is temporally correlated: it wanders smoothly, so the mass keeps pushing in one
direction long enough to discover the consequences. The original DDPG paper
used OU noise for physical systems for exactly this reason. On the demo the
OU variant is the worst of the three, because the point mass has no momentum to
speak of and the correlated noise mostly overshoots the target.

### Targets move slowly on purpose

The critic's target contains the target actor and the target critic. If those
moved with every gradient step, the critic would regress towards a target that
chases its own updates — the same feedback loop DQN's frozen target network
breaks. Polyak averaging with a small $\tau$ makes the targets lag smoothly
instead of jumping at a sync interval. The price is staleness: for roughly
$1/\tau$ updates the targets describe an older policy.

### Smoothing the target action

The bootstrap evaluates the target critic at the target actor's action, a point
chosen to maximise a neighbouring critic. Any sharp peak in the critic — often
an artefact of approximation rather than a real optimum — gets selected and
reinforced. Target smoothing adds a small clipped Gaussian perturbation to the
target action before evaluating the critic, so the target averages the critic
over a neighbourhood of the actor's action instead of probing a single point.
TD3 later adopted this as one of its three ingredients; here it is isolated as
a variant so its effect can be measured on its own.

## Variants

| Variant | Exploration | Target action | Demo return |
|:--|:--|:--|--:|
| `ddpg` | Gaussian, $\sigma=0.1$ | target actor | $-0.434$ |
| `target_smoothing` | Gaussian, $\sigma=0.1$ | actor plus clipped noise | $-0.532$ |
| `ou_noise` | Ornstein-Uhlenbeck | target actor | $-0.853$ |

All three share one critic, target actor and critic networks with
$\tau=0.005$, a replay buffer of 5,000, batches of 64, Adam at
$3\times10^{-3}$ and 500 warmup steps of uniform random actions. The greedy
heuristic scores $-0.352$ and the zero policy $-21.875$, so every variant is
within 0.9 of the heuristic and more than 20 above doing nothing. The ordering
among the variants is not stable across problems; what is stable is that all
three learn the saturating control law.

| Variant | $a(-1)$ | $a(0)$ | $a(1)$ | Updates |
|:--|--:|--:|--:|--:|
| `ddpg` | $+0.999$ | $+0.149$ | $-0.987$ | 2,501 |
| `target_smoothing` | $+0.966$ | $+0.081$ | $-0.994$ | 2,501 |
| `ou_noise` | $+0.997$ | $+0.280$ | $-0.962$ | 2,501 |

## Derivation

### The deterministic policy gradient

For a deterministic policy $\mu_\theta$ and its action-value function $Q^\mu$,
the objective $J(\theta)=\mathbb{E}[Q^\mu(s,\mu_\theta(s))]$ has gradient

$$
\nabla_\theta J(\theta)=\mathbb{E}_{s\sim\rho^\mu}\left[
\nabla_\theta\mu_\theta(s)\,
\nabla_a Q^\mu(s,a)\big|_{a=\mu_\theta(s)}\right].
\qquad (1)$$
This is the deterministic analogue of the policy gradient theorem: the score
function $\nabla\log\pi$ is replaced by the Jacobian of the action itself,
because the policy has no density to differentiate. With a critic standing in
for $Q^\mu$, the actor loss is $-Q_\phi(s,\mu_\theta(s))$ and (1) is its
gradient by the chain rule.

### The critic target

The critic is trained by temporal-difference regression on the target

$$
y=r+\gamma(1-d)\,Q_{\bar\phi}\left(s',\mu_{\bar\theta}(s')\right),
\qquad (2)$$
where $\bar\theta,\bar\phi$ are the target networks and $d$ is the terminal
flag. This is Q-learning with the max replaced by the target actor. The loss
is the mean squared error $\frac1N\sum(Q_\phi(s,a)-y)^2$ over a replay batch.

### The tanh chain rule

The actor here is $\mu_\theta(s)=\tanh(u_\theta(s))$ with $u$ the network's
linear output, so the gradient of the actor loss $-Q$ with respect to $u$ is

$$
\frac{\partial(-Q)}{\partial u}
=-\frac{\partial Q}{\partial a}\left(1-\tanh^2 u\right)
=-\frac{\partial Q}{\partial a}(1-a^2).
\qquad (3)$$
The factor $1-a^2$ is the derivative of $\tanh$. It vanishes at saturation,
which is the mechanism behind failure mode 3 below: a saturated actor receives
almost no gradient through the critic, however large $\partial Q/\partial a$
is. The demo verifies (3) against finite differences.

### Ornstein-Uhlenbeck exploration

The OU process is the stochastic differential equation
$dx=\theta(\mu-x)\,dt+\sigma\,dW$, discretised by Euler-Maruyama as

$$
x_{t+1}=x_t+\theta(\mu-x_t)\Delta t+\sigma\sqrt{\Delta t}\,\epsilon_t,
\qquad \epsilon_t\sim\mathcal{N}(0,1).
\qquad (4)$$
With $\mu=0$ the mean-reversion term pulls the noise back at rate $\theta$ per
unit time; without the noise term the state decays geometrically,
$x_t=x_0(1-\theta\Delta t)^t$, which the demo checks exactly. The process is
reset to zero at the start of every episode. Its stationary variance is
$\sigma^2/(2\theta)$ in continuous time, here $0.2^2/(2\cdot0.15)\approx0.133$,
so the exploration noise has standard deviation about $0.36$ — much larger than
the Gaussian variant's $0.1$, which accounts for much of its worse return.

### Target smoothing

The smoothed target action is

$$
\tilde a=\mathrm{clip}\left(\mu_{\bar\theta}(s')
+\mathrm{clip}(\epsilon,-c,c),\,-1,\,1\right),
\qquad \epsilon\sim\mathcal{N}(0,\sigma_s^2).
\qquad (5)$$
Two clips, in this order: the inner clip bounds the perturbation so no single
target is dominated by an outlier draw, and the outer clip keeps the result a
valid action. The critic target (2) then evaluates $Q_{\bar\phi}$ at
$\tilde a$.

### Soft target updates

Both target networks follow their online counterparts by Polyak averaging,

$$
\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi,
\qquad
\bar\theta\leftarrow(1-\tau)\bar\theta+\tau\theta,
\qquad (6)$$
applied parameter-array by parameter-array after every gradient step. At
$\tau=1$ the targets copy the online networks; at $\tau=0$ they never move. The
demo asserts both endpoints of `_soft_update_array`.

## Code walkthrough

The file follows the SAC atom's structure: MLP helpers with manual
backpropagation, Adam over parameter dictionaries, a replay buffer, the
point-mass environment, and the `DDPG` class.

### The update

`_update` computes the target, steps the critic, steps the actor, then softens
both targets. The target-action smoothing hooks in before the target critic
evaluates:

```python
        next_action = self._mean_action(target_actor, next_obs)
        if self.variant == "target_smoothing":
            noise = rng.normal(0.0, self.smooth_noise, next_action.shape)
            next_action = _smooth_target_action(next_action, noise, self.smooth_clip)
```

`_smooth_target_action` is (5), inner clip first:

```python
    smoothed = action + np.clip(noise, -clip, clip)
    return np.clip(smoothed, -1.0, 1.0)
```

The actor step routes the critic's action-gradient through the tanh:

```python
        dout = _deterministic_actor_gradient(dinputs[:, -1:], action) / count
        grads, _ = _mlp_backward(actor, actor_cache, dout)
        actor_opt.step(actor, grads)
```

`_deterministic_actor_gradient` is (3) as a helper so the demo can check it
against finite differences without a network:

```python
    return -dq_da * (1.0 - action**2)
```

Note the sign: the actor minimises $-Q$, so the gradient is the negative of
the critic's action gradient times the tanh derivative. Flipping this sign
trains the actor to minimise the critic, and the demo's return assertions catch
it immediately.

### Exploration

During collection the behaviour action is the actor's output plus noise, clipped
to the box, and the OU state is reset at episode boundaries:

```python
                if self.variant == "ou_noise":
                    noise_state = _ou_update(
                        noise_state,
                        float(rng.standard_normal()),
                        theta=self.ou_theta,
                        sigma=self.ou_sigma,
                        dt=self.ou_dt,
                    )
                    action += noise_state
```

`_ou_update` is (4) with the draw passed in, which makes it testable without a
generator:

```python
    return float(
        state + theta * (mean - state) * dt + sigma * np.sqrt(dt) * noise
    )
```

The deterministic action used for evaluation never includes noise; `mean_action`
applies the tanh and nothing else.

### Soft targets

```python
            for key in target_params:
                target_params[key] = _soft_update_array(
                    target_params[key], online[key], self.tau
                )
```

Both the actor and the critic have target copies, and both are updated by the
same helper.

## Complexity

Let $d$ be the observation dimension, $h$ the hidden width and $N$ the batch
size.

| Operation | Time | Memory |
|:--|:--|:--|
| Actor forward | $O(Ndh)$ | $O(Nh)$ |
| Critic forward | $O(N(d+1)h)$ | $O(Nh)$ |
| One update | $O(Ndh)$ | $O(Nh)$ plus replay |
| Replay | $O(1)$ per transition | $O(Cd)$ for capacity $C$ |
| Parameters | $O(hd+h^2)$ per network | actor, critic, two targets |

The demo uses $d=1$, $h=32$, $N=64$ and 3,000 steps per variant, of which 2,501
produce updates. All three variants together finish in a couple of seconds. The
actor update costs one extra critic backward pass (for $\partial Q/\partial a$)
per step, which is the structural cost of the deterministic policy gradient
relative to a value-only method.

## Failure modes

1. **The critic chases the actor's errors.** The target actor approximately
   maximises the target critic, so positive critic noise at the chosen actions
   is selected into the target. This is the overestimation loop that TD3's
   twin critics and delayed updates were built to break; it is present in all
   three variants here.

2. **A sharp critic peak becomes the policy.** A narrow spurious maximum in
   $Q_\phi(s,\cdot)$ attracts the actor, which then generates data confirming
   the peak. Target smoothing (5) is the mitigation in this atom; it widens
   the effective peak the target sees.

3. **Tanh saturation kills the actor gradient.** Equation (3) carries the
   factor $1-a^2$. Once $|u|$ is large the actor's gradient vanishes even if
   the critic wants the action moved. On this task saturation is the correct
   answer at the extremes, but in general it freezes the policy prematurely.
   Weight decay on the actor's output layer and smaller initialisation are the
   usual defences.

4. **Exploration noise scale.** Too little noise and the replay buffer never
   contains the actions that would correct a wrong critic; too much and most
   transitions are uninformative. The OU variant's stationary standard
   deviation is about 0.36 against the Gaussian variant's 0.1, and its return
   is correspondingly worse here. The original OU motivation (inertia) does not
   apply to this memoryless point mass.

5. **OU state leaking across episodes.** The noise state is reset at every
   episode boundary. Carrying it across would correlate successive episodes
   and make the behaviour policy depend on evaluation order.

6. **Stale targets.** With $\tau=0.005$ the targets lag by roughly 200 updates.
   If the online networks move fast, the critic regresses towards values of an
   policy that no longer exists. Raising $\tau$ trades that staleness for the
   feedback loop the targets exist to prevent.

7. **Replay distribution shift.** The buffer mixes transitions from the random
   warmup policy and every intermediate actor. Off-policy learning makes this
   legal, but early narrow data can pin the critic in regions the current
   actor never visits, and the actor gradient is evaluated exactly there.

8. **Termination versus truncation.** The fixed-horizon episodes are treated as
   terminal, which defines this task. In a continuing task the same flag would
   need to bootstrap, and mislabelling a timeout as terminal biases values
   near the horizon by the full bootstrapped amount.

9. **No entropy, no stochasticity.** Unlike SAC there is no entropy term keeping
   the actor soft. The deterministic action at the origin is 0.149 for `ddpg`
   rather than 0, a residual bias the deterministic gradient has no pressure to
   remove once the critic is locally flat.

10. **One critic, one opinion.** A single critic's errors are the actor's
    objective. Every safeguard in the TD3 atom — twin critics, delayed actor
    updates, target smoothing — exists because DDPG's failure mode is not
    divergence in the tabular sense but confident convergence to the critic's
    mistakes.

## Applications

DDPG was the first practical deep algorithm for continuous control with
bounded actions: robotic manipulation, locomotion and process control where a
deterministic controller is required and samples come from a replay buffer.
Its structure — actor, critic, targets, replay, additive exploration noise —
became the template that TD3 and SAC refined. The OU exploration process
survives in robotics codebases long after the field moved to Gaussian noise,
because temporally correlated perturbations move inertial systems in ways
white noise cannot.

Target smoothing appears wherever a bootstrap evaluates a learned maximiser:
the same trick reappears in discrete-action methods that smooth the max over
actions. The deterministic policy gradient itself is the continuous-action
analogue of the score-function estimator, and its chain-rule form (1) is the
version that generalises to differentiable simulators and model-based planning
through learned dynamics.

## References

- Silver, Lever, Heess, Degris, Wierstra and Riedmiller (2014), *Deterministic
  Policy Gradient Algorithms*. The deterministic policy gradient theorem.
- Lillicrap, Hunt, Pritzel et al. (2016), *Continuous Control with Deep
  Reinforcement Learning*. DDPG: actor, critic, targets, replay and OU noise.
- Uhlenbeck and Ornstein (1930), *On the Theory of the Brownian Motion*. The
  exploration process in (4).
- Fujimoto, van Hoof and Meger (2018), *Addressing Function Approximation Error
  in Actor-Critic Methods*. The diagnosis that TD3 answers.
- Haarnoja, Zhou, Abbeel and Levine (2018), *Soft Actor-Critic Algorithms and
  Applications*. The maximum-entropy alternative in the previous atom.
- Mnih, Badia, Mirza et al. (2016), *Asynchronous Methods for Deep
  Reinforcement Learning*. Replay and target-network practice of the era.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*. The
  policy gradient theorem and deterministic policies in textbook form.
