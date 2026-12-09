# TD3 — twin critics, delayed updates and target policy smoothing

TD3 is DDPG with three repairs, each aimed at a specific failure of the
deterministic actor-critic loop. Clipped double Q-learning keeps two critics
and takes their minimum in the target, which cancels the positive bias that a
single critic accumulates by selecting its own errors. Delayed policy updates
train the critic twice for every actor update, so the actor climbs a critic
that has had time to become accurate. Target policy smoothing adds clipped
noise to the target action, so the bootstrap averages the critic over a
neighbourhood instead of probing the single point that maximises it. Together
they turn DDPG's tendency to converge confidently to its critic's mistakes into
an algorithm that is markedly more stable at the same sample cost.

This atom implements all four combinations on the point-mass task: the full
`td3`, and each ingredient alone (`twin_critic`, `delayed_update`,
`target_policy_smoothing`) against the single-critic DDPG base. After 3,000
environment steps the returns per episode are $-0.525$ (full TD3), $-0.572$
(twin only), $-0.417$ (delay only) and $-0.401$ (smoothing only), against
$-0.352$ for the greedy heuristic and $-0.434$ for plain DDPG from the previous
atom. The delayed variants perform exactly 1,250 actor updates against 2,501
critic updates; the others update the actor on every step. On this forgiving
task every variant learns the saturating control law, which is precisely why
the atom isolates the ingredients: the differences that matter appear on harder
problems, and here they can be measured without confounding.

## Intuition

### The minimum of two critics is a bias correction

A single critic's target contains the target actor, which approximately
maximises that same critic. Estimation noise that is positive at the maximising
action is therefore selected into the target, and the critic regresses towards
its own inflated values. With two critics trained on different minibatches,
their errors are only weakly correlated, and the minimum of the two is a
pessimistic estimate whose downward bias roughly cancels the selection effect.
Clipped double Q-learning is not an ensemble average; averaging would keep half
the bias. The minimum is the point.

### Delay lets the critic catch up

The actor update is only as good as the critic it climbs. If the actor moves on
every step, it chases a critic that is still fitting yesterday's policy, and the
two can oscillate or co-adapt into a shared error. Updating the actor every
second critic step (the demo's `policy_delay` of 2) gives the critic time to
become a consistent evaluator before the policy moves again. The cost is
nothing in samples — the same transitions are reused — and half the actor
compute.

### Smoothing stops the target from probing peaks

The bootstrap evaluates the target critic at the target actor's action, a point
chosen because a critic likes it. Sharp peaks in the critic are usually
approximation artefacts. Adding a small bounded perturbation to the target
action and evaluating there averages the critic over a ball around the actor's
output, so a peak narrower than the smoothing clip contributes only in
proportion to its width. The actor itself is unchanged; only the target is
smoothed.

### Why all three

The three repairs address the same loop from different sides: the twin minimum
removes the bias in the values, the delay removes the staleness in the
evaluation, and the smoothing removes the exploitability of the target point.
The original TD3 ablation found each ingredient helps and the combination
helps most; the variant table here reproduces that structure on a problem
small enough to see every mechanism.

## Variants

| Variant | Critics | Actor updates | Target smoothing | Demo return |
|:--|:--|:--|:--|--:|
| `td3` | two, minimum | every 2nd step | yes | $-0.525$ |
| `twin_critic` | two, minimum | every step | no | $-0.572$ |
| `delayed_update` | one | every 2nd step | no | $-0.417$ |
| `target_policy_smoothing` | one | every step | yes | $-0.401$ |

All variants share the DDPG skeleton from the previous atom: Gaussian
exploration with $\sigma=0.1$, replay of 5,000, batches of 64, Adam at
$3\times10^{-3}$, soft targets with $\tau=0.005$ and a smoothing noise of
$\sigma_s=0.2$ clipped at $c=0.5$ where used.

| Variant | $a(-1)$ | $a(0)$ | $a(1)$ | Actor updates |
|:--|--:|--:|--:|--:|
| `td3` | $+1.000$ | $-0.207$ | $-0.971$ | 1,250 |
| `twin_critic` | $+0.993$ | $+0.061$ | $-0.987$ | 2,501 |
| `delayed_update` | $+0.995$ | $-0.085$ | $-0.964$ | 1,250 |
| `target_policy_smoothing` | $+1.000$ | $-0.065$ | $-0.965$ | 2,501 |

The greedy heuristic scores $-0.352$; every variant is within 0.23 of it. The
ordering of the single-ingredient variants is not meaningful at this scale —
the demo's purpose is the mechanism checks: the twin minimum, the exact delay
arithmetic, the smoothing clips and the deterministic actor gradient.

## Derivation

### The TD3 target

With target critics $\bar\phi_1,\bar\phi_2$, a target actor
$\bar\theta$ and smoothing noise $\epsilon$, the critic target is

$$
y=r+\gamma(1-d)\min_{i=1,2}Q_{\bar\phi_i}
\left(s',\tilde a\right),
\qquad
\tilde a=\mathrm{clip}\left(\mu_{\bar\theta}(s')
+\mathrm{clip}(\epsilon,-c,c)\right),
\qquad (1)$$
with $\epsilon\sim\mathcal{N}(0,\sigma_s^2)$ drawn independently per sample.
Dropping the minimum recovers the DDPG target; dropping the smoothing recovers
the unsmoothed twin target. Both critics regress towards the same target $y$,
each on the same batch — their independence comes from different
initialisations and the different minibatch orderings of their shared history,
not from different targets.

### Why the minimum reduces overestimation

Write each critic as $Q_i=Q^\star+\varepsilon_i$ with estimation errors
$\varepsilon_i$. The actor's implicit maximisation selects the action where a
single critic's error is largest, so

$$
\mathbb{E}\left[\max_a \hat Q(s,a)\right]\ge\max_a Q^\star(s,a),
\qquad (2)$$
with equality only for noiseless estimates. For the minimum of two independent
errors, $\mathbb{E}[\min(\varepsilon_1,\varepsilon_2)]\le0$: the minimum is
biased downwards by an amount that grows with the error variance. Clipped
double Q-learning chooses the estimator whose bias points away from the
maximisation, so the selection effect and the minimum's bias oppose each other
instead of compounding.

### The delayed actor gradient

On actor steps the loss is $-Q(s,\mu_\theta(s))$ with $Q$ the pointwise
minimum of the two critics. Its gradient flows through whichever critic is
smaller at the sampled action:

$$
\nabla_\theta\left[-Q\right]
=-\nabla_\theta\mu_\theta(s)\,\nabla_a Q_{i^\star}(s,a)
\big|_{a=\mu_\theta(s)},
\qquad
i^\star=\arg\min_i Q_{\phi_i}(s,\mu_\theta(s)).
\qquad (3)$$
Through the tanh output layer this picks up the factor $(1-a^2)$ as in the
DDPG atom. The delay is a schedule, not a different gradient: the actor is
updated on critic steps where the update counter is divisible by
`policy_delay`, and skipped otherwise. The target actor is soft-updated only
on actor steps, which keeps its lag tied to the actor's own movement rather
than to the critic's.

### Smoothing as local averaging

Formally the smoothed target replaces $Q_{\bar\phi}(s',\mu_{\bar\theta}(s'))$
by

$$
\mathbb{E}_{\epsilon}\left[Q_{\bar\phi}\left(s',
\mathrm{clip}(\mu_{\bar\theta}(s')+\mathrm{clip}(\epsilon))\right)\right],
\qquad (4)$$
one Monte Carlo sample of which is used per transition. If the critic has a
spurious peak of width $w\ll c$ at the actor's action, the average sees it
weighted by roughly $w/c$ instead of in full. Smooth true optima, whose width
exceeds the clip, are barely affected.

## Code walkthrough

The file inherits the DDPG skeleton from the previous atom — same MLP helpers,
replay buffer and point-mass environment — and changes `_update` to maintain
two critics, a delayed actor and the smoothed twin target.

### The twin target

Both target critics evaluate the (possibly smoothed) target action, and the
target takes their minimum:

```python
        target_values = []
        for index in range(2 if self.twin else 1):
            out, _ = _mlp_forward(target_critics[index], target_inputs)
            target_values.append(out[:, 0])
        next_q = (
            np.minimum(target_values[0], target_values[1])
            if self.twin
            else target_values[0]
        )
```

With one critic — the `delayed_update` and `target_policy_smoothing` ablations
— the loop runs once and `next_q` is that critic, which is exactly the DDPG
target.

### The delay

The critic counter decides whether the actor moves:

```python
        self.updates_ += 1
        if self.delayed and self.updates_ % self.policy_delay != 0:
            for index in range(2 if self.twin else 1):
                for key in target_critics[index]:
                    target_critics[index][key] = _soft_update_array(
                        target_critics[index][key], critics[index][key], self.tau
                    )
            return
```

On skipped steps the target critics still soft-update; only the actor and its
target wait. The demo asserts the resulting counts exactly: 1,250 actor updates
for 2,501 critic updates at delay 2.

### The actor gradient through the minimum

The gradient is routed through the smaller critic at each sampled action:

```python
        dout = _deterministic_actor_gradient(dq_da.reshape(-1, 1), action) / count
        grads, _ = _mlp_backward(actor, actor_cache, dout)
        actor_opt.step(actor, grads)
```

`dq_da` is assembled by backpropagating a unit vector through each critic and
selecting per sample with the mask of whichever critic attained the minimum.
That selection is the subgradient of the pointwise minimum, and it is the only
place the actor's gradient sees the second critic.

### Smoothing

```python
        if self.smoothing:
            noise = rng.normal(0.0, self.smooth_noise, next_action.shape)
            next_action = _smooth_target_action(next_action, noise, self.smooth_clip)
```

`_smooth_target_action` clips the noise first and the action second:

```python
    smoothed = action + np.clip(noise, -clip, clip)
    return np.clip(smoothed, -1.0, 1.0)
```

The noise is drawn fresh for every sample of every batch, so (4) is estimated
with a new draw each time a transition is reused.

## Complexity

Let $d$ be the observation dimension, $h$ the hidden width and $N$ the batch
size.

| Operation | Time | Memory |
|:--|:--|:--|
| One critic update | $O(Ndh)$ | $O(Nh)$ |
| Twin critic updates | $O(2Ndh)$ | $O(2Nh)$ |
| Actor update (delayed, amortised) | $O(Ndh/\text{delay})$ | $O(Nh)$ |
| Replay | $O(1)$ per transition | $O(Cd)$ for capacity $C$ |
| Parameters | $O(hd+h^2)$ per network | actor, two critics, three targets |

The demo runs 3,000 steps per variant with 2,501 gradient steps after warmup.
Twin critics roughly double the critic cost of the single-critic ablations;
the delay halves the actor cost. All four variants together finish in a few
seconds.

## Failure modes

1. **Underestimation from the minimum.** The twin minimum is biased downwards,
   by more when the critics disagree. If one critic is systematically
   pessimistic in a region, the target inherits that pessimism and the actor
   avoids the region. The bias is the price of removing overestimation.

2. **Correlated critics.** Both critics train on the same batches towards the
   same target. If their errors become correlated — shared data order, similar
   initialisation — the minimum stops cancelling anything. Independent
   minibatches per critic would decorrelate them further at extra cost.

3. **Delay is not free.** Halving the actor updates halves the actor's
   progress per sample in the regime where the critic is already accurate.
   The delay trades actor speed for critic consistency; with a very accurate
   critic it is pure cost.

4. **Smoothing width.** A clip $c$ much smaller than the action scale does
   nothing; much larger and the target evaluates actions the actor would never
   take, dragging the critic towards values of irrelevant actions. The demo's
   $c=0.5$ on a $[-1,1]$ action range is aggressive by the standards of the
   original paper (0.5 on a range of 2, the same proportion).

5. **The actor still climbs the minimum.** Equation (3) differentiates through
   the smaller critic, so the actor receives no signal from the larger one.
   Where the two critics disagree about which action is best, the actor follows
   the pessimist.

6. **Target staleness compounded.** Soft targets already lag by $1/\tau$
   updates; the delay adds up to `policy_delay` more steps of critic lag behind
   the actor's target. With a large delay the smoothed target action comes from
   a noticeably older policy.

7. **Tanh saturation.** As in DDPG, the $(1-a^2)$ factor freezes the actor at
   saturation. All four variants saturate on this task because saturation is
   correct here; on tasks where the optimum is interior, saturation is a trap.

8. **One environment, one ordering.** The variant returns differ by amounts
   that are within seed noise. The demo asserts mechanism counts and rough
   performance, not a ranking; a ranking claim would need multiple seeds and a
   harder task.

9. **Termination handling.** The fixed-horizon terminal flag is baked into
   the target through $(1-d)$. Treating a time-limit truncation as terminal
   would bias values near the horizon in all four variants alike.

## Applications

TD3 is the standard off-policy baseline for continuous control in robotics and
simulator benchmarks where DDPG's instability was the obstacle: the twin
minimum and the delay together removed most of the seed-to-seed variance that
made DDPG painful to tune. Its smoothed, pessimistic target is the direct
ancestor of the pessimism principle in offline RL, where the minimum over
critics becomes a penalty for leaving the data distribution.

Clipped double Q-learning also appears in discrete-action methods that
maintain twin value functions, and the delayed-update schedule is copied by
any actor-critic that separates the critic's timescale from the actor's. The
smoothing idea — evaluate the bootstrap at a perturbed maximiser — recurs in
distributional and conservative variants wherever a learned argmax is too
sharp to trust.

## References

- Fujimoto, van Hoof and Meger (2018), *Addressing Function Approximation Error
  in Actor-Critic Methods*. TD3: clipped double Q-learning, delayed updates
  and target policy smoothing.
- Lillicrap, Hunt, Pritzel et al. (2016), *Continuous Control with Deep
  Reinforcement Learning*. DDPG, the base algorithm.
- Silver, Lever, Heess, Degris, Wierstra and Riedmiller (2014), *Deterministic
  Policy Gradient Algorithms*. The deterministic policy gradient theorem.
- van Hasselt (2010), *Double Q-learning*. The original decoupling of action
  selection and evaluation.
- Thrun and Schwartz (1993), *Issues in Using Function Approximation for
  Reinforcement Learning*. The overestimation analysis behind (2).
- Haarnoja, Zhou, Abbeel and Levine (2018), *Soft Actor-Critic Algorithms and
  Applications*. The maximum-entropy alternative with the same twin critics.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Deterministic policies and their gradients in textbook form.
