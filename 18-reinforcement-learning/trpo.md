# TRPO — natural gradients, conjugate gradients and the KL line search

TRPO makes the trust region literal. Where PPO clips a surrogate or subtracts a
KL penalty, TRPO maximises the same surrogate subject to the mean KL divergence
from the old policy staying below a radius $\delta$. The constraint is
quadratic in the parameters to second order, and the resulting step is the
natural gradient: the ordinary policy gradient preconditioned by the inverse
Fisher information matrix. Because the Fisher matrix is never formed in large
problems, the products it needs are computed by conjugate gradients on
Fisher-vector products obtained by automatic differentiation. A backtracking
line search then checks the two things the quadratic model only approximates —
that the surrogate actually improved and that the KL actually stayed inside the
radius.

This atom implements the full method on a tabular softmax policy over the
four-state fork, plus two ablations: the natural step without the line search,
and the line search applied to the plain policy gradient. After 80 iterations
with $\delta=0.02$ all three variants choose the optimal action in both states.
TRPO and the natural-gradient ablation saturate both states to probability
1.000 and match the exact values (0.8800, 1.0000) to the printed precision;
the line-search variant reaches 0.996 and 0.936, a policy error of 0.0214.
Every accepted TRPO and line-search step respects the KL radius (maxima 0.0199
and 0.0150), while the unchecked natural step reaches a mean KL of 0.1414 —
seven times the radius — because the quadratic approximation underestimates
the true divergence away from the centre. The demo also verifies the Fisher
matrix's symmetry, positive semidefiniteness and logit-shift nullspace, a
finite-difference check of the surrogate gradient, and conjugate gradients
against a direct solve.

## Intuition

### Parameter distance is the wrong metric

A step of fixed size in logit space changes the policy by very different
amounts depending on where the policy currently sits. Near a uniform
distribution a logit change of 0.1 barely moves the probabilities; near
saturation the same change can halve or double a small probability. The
surrogate is a local model fitted at the old policy, and its quality degrades
with the distance the policy moves in distribution space, not in parameter
space. Measuring the step by KL divergence — the quantity that controls both
the true objective's change and the variance of the importance weights — is
what makes the trust region meaningful across the whole run.

### The natural gradient is steepest in distribution space

Steepest ascent depends on the metric. In Euclidean parameter space the
steepest direction is the gradient. Under the Fisher-Rao metric, which measures
distance between nearby distributions, the steepest direction is
$F^{-1}g$: the same gradient, preconditioned so that directions the policy is
insensitive to are amplified and directions it is sensitive to are damped. The
TRPO step is the natural gradient scaled to exactly fill the KL radius under
the quadratic approximation $\tfrac12 d^{\top}Fd\le\delta$. Two policies a
natural step apart are, to second order, equally far apart in distribution
space however the logits are parameterised — which is why the same
$\delta$ works across problems of very different scales.

### The line search buys back the guarantee

The quadratic model is exact only at the centre. TRPO therefore treats its
step as a proposal and verifies it: shrink by half until the surrogate on the
batch is at least as good as at the old policy and the exact mean KL is within
the radius. If no shrink succeeds, the parameters do not move. That check is
what converts the method from a heuristic step-size rule into one with a
monotonic-improvement argument (up to batch sampling error): accepted steps do
not decrease the surrogate, and rejected steps are no-ops. The ablation in
this atom shows the check matters — the unchecked natural step leaves the
radius by a factor of seven on this small problem.

### Why conjugate gradients

The Fisher matrix here has one entry per parameter-pair; for a neural policy
that is millions of entries, but only its products with vectors are needed.
Conjugate gradients solves $(F+\lambda I)d=g$ using one Fisher-vector product
per iteration, and Fisher-vector products for a policy are computable without
forming $F$ (in this tabular implementation they are formed directly, because
the parameter count is eight). The damping $\lambda I$ handles the nullspace:
shifting all logits of a state by a constant changes nothing, so $F$ has a zero
eigenvalue per state, and the damped system is the well-defined version of the
natural-gradient equation.

## Variants

| Variant | Direction | Step length | Check |
|:--|:--|:--|:--|
| `trpo` | natural gradient | scaled to $\delta$, then backtracked | surrogate and KL |
| `natural_pg` | natural gradient | scaled to $\delta$ | none |
| `line_search` | plain gradient | fixed start, then backtracked | surrogate and KL |

All three share the actor, the critic, the advantage estimator and the batch
budget: 80 iterations, 8 episodes per iteration, $\gamma=0.9$,
$\lambda=0.95$, $\delta=0.02$, damping $10^{-3}$ and 20 conjugate-gradient
iterations.

| Variant | $\pi(r\mid0)$ | $\pi(l\mid1)$ | Critic | Policy | Accepted | Max KL |
|:--|--:|--:|--:|--:|--:|--:|
| `trpo` | 1.000 | 1.000 | 0.0000 | 0.0000 | 80/80 | 0.0199 |
| `natural_pg` | 1.000 | 1.000 | 0.0000 | 0.0000 | 80/80 | 0.1414 |
| `line_search` | 0.996 | 0.936 | 0.0382 | 0.0214 | 80/80 | 0.0150 |

The three variants converge to the same policy on this problem, which is the
point of the comparison: the differences are in the path and in the guarantees,
not the endpoint. `natural_pg` gets there through steps that violate its own
radius, `trpo` stays inside it, and the plain-gradient line search stays inside
it more slowly because its direction is not preconditioned.

## Derivation

### The constrained problem

Let $L(\theta)$ be the surrogate objective (the importance-weighted advantage
mean, as in the PPO atom) and let $\bar D_{\mathrm{KL}}(\theta_{\mathrm{old}},
\theta)$ be the mean KL divergence under the old policy's state distribution.
TRPO solves

$$
\max_\theta\ L(\theta)
\quad\text{subject to}\quad
\bar D_{\mathrm{KL}}(\theta_{\mathrm{old}},\theta)\le\delta.
\qquad (1)$$
The theoretical justification is the performance-difference bound: the true
objective differs from the surrogate by at most a constant times the maximum
KL divergence, so a step that improves the surrogate while keeping the KL
small improves the true objective up to that penalty.

### Linearisation and the natural step

Expand both sides to first and second order around $\theta_{\mathrm{old}}$.
The KL divergence has zero first derivative at the centre (it is minimised
there), and its Hessian is the Fisher information matrix

$$
\bar D_{\mathrm{KL}}\approx\tfrac12(\theta-\theta_{\mathrm{old}})^{\top}
F(\theta-\theta_{\mathrm{old}}),
\qquad
F=\mathbb{E}_{\pi_{\mathrm{old}}}\left[\nabla_\theta\log\pi_\theta(a\mid s)\,
\nabla_\theta\log\pi_\theta(a\mid s)^{\top}\right].
\qquad (2)$$
The linearised problem,
$\max_d\ g^{\top}d$ subject to $\tfrac12 d^{\top}Fd\le\delta$ where
$g=\nabla L(\theta_{\mathrm{old}})$, has the closed-form solution

$$
d^\star=\sqrt{\frac{2\delta}{g^{\top}F^{-1}g}}\;F^{-1}g,
\qquad
\text{with damped solve }(F+\lambda I)d=g.
\qquad (3)$$
This is the natural-gradient direction scaled to fill the radius. The damping
$\lambda$ replaces the exact inverse: $F$ is singular along the per-state
logit-shift directions (adding a constant to every logit of a state leaves the
softmax unchanged), and the damped system is also the standard Levenberg
regularisation of the step.

### The score and the gradient

For a tabular softmax with logits $z(s)$, the score of a sampled action is

$$
\nabla_{z(s)}\log\pi(a\mid s)=e_a-\pi(\cdot\mid s),
\qquad (4)$$
placed in the block of parameters belonging to state $s$ and zero elsewhere.
The surrogate gradient at the old parameters (ratio identically one) is the
advantage-weighted mean of the scores,

$$
g=\frac{1}{N}\sum_{t=1}^{N}A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t),
\qquad (5)$$
and the Fisher matrix is the unweighted second moment of the same scores,
$F=\frac1N\sum_t \nabla\log\pi_t\nabla\log\pi_t^{\top}$. Both are computed from
one pass over the batch.

### The KL of a tabular step

For a candidate $\theta$, the exact mean KL used by the line search is

$$
\bar D_{\mathrm{KL}}=\frac{1}{N}\sum_{t=1}^{N}\sum_a
\pi_{\mathrm{old}}(a\mid s_t)
\log\frac{\pi_{\mathrm{old}}(a\mid s_t)}{\pi_\theta(a\mid s_t)}.
\qquad (6)$$
It is zero at $\theta=\theta_{\mathrm{old}}$, it is not symmetric, and it is
exactly what the quadratic model (2) approximates. The asymmetry means the
check penalises losing probability mass the old policy had, the same direction
as the PPO penalty.

### The backtracking acceptance rule

Starting from the scaled proposal $d^\star$, the line search tries
$\theta_{\mathrm{old}}+\beta^k d^\star$ for $k=0,1,2,\dots$ with
$\beta=0.5$ and accepts the first candidate satisfying

$$
L(\theta_{\mathrm{cand}})\ge L(\theta_{\mathrm{old}})
\quad\text{and}\quad
\bar D_{\mathrm{KL}}(\theta_{\mathrm{old}},\theta_{\mathrm{cand}})\le\delta.
\qquad (7)$$
If all attempts fail the parameters are unchanged. Halving preserves the
direction, so the search explores the ray of natural steps from the full step
down to nothing; because both acceptance quantities are continuous and the
centre satisfies (7) with equality in the surrogate and strict inequality in
the KL as soon as the step is small enough, the search terminates in exact
arithmetic. In floating point a finite cap (20 attempts here) bounds the work.

### Conjugate gradients

Solving $(F+\lambda I)d=g$ by conjugate gradients needs only products
$(F+\lambda I)v$. Starting from $d_0=0$ with residual $r_0=g$, each iteration
moves along a direction $p_k$ that is conjugate to the previous ones with
respect to $F+\lambda I$, which guarantees termination in at most the parameter
dimension in exact arithmetic and fast convergence in practice because the
spectrum clusters. The implementation stops on a residual norm below
$10^{-10}$ or after the iteration cap, and stops entirely if a direction has
non-positive curvature — impossible for a damped Fisher matrix, but cheap
insurance against a numerically indefinite product.

## Code walkthrough

The file mirrors the PPO atom's collection machinery and adds the Fisher
matrix, the conjugate-gradient solver, and the line search. The policy table
has eight logits; the Fisher matrix is $8\times8$.

### Scores and the gradient

`_policy_gradient` builds each sample's score into the block of its state:

```python
    for index in range(count):
        block = np.zeros((theta.shape[0], n_actions))
        block[states[index]] = onehot[index] - probs[index]
        scores[index] = block.ravel()
    gradient = (advantages @ scores) / count
```

The gradient is the advantage-weighted mean of the scores, equation (5). The
demo checks it against finite differences of the surrogate itself, which
catches a transposed block or a missing normalisation immediately.

### The natural direction

The direction and its scale are computed together; the scale is (3) with the
Fisher quadratic form of the damped direction in the denominator:

```python
                direction = _conjugate_gradient(
                    lambda v, f=fisher: f @ v + self.damping * v,
                    gradient,
                    self.cg_iterations,
                    self.cg_tol,
                )
                denom = float(direction @ (fisher @ direction))
                scale = (
                    float(np.sqrt(2.0 * self.delta / denom)) if denom > 0.0 else 0.0
                )
```

The lambda binds `fisher` as a default argument so the closure captures the
matrix of this iteration, not a later rebinding.

### Conjugate gradients

The solver is the textbook recurrence. Each iteration needs one matvec:

```python
    for _ in range(iterations):
        projected = matvec(direction)
        denom = float(direction @ projected)
        if denom <= 0.0 or not np.isfinite(denom):
            break
        step = residual_sq / denom
        solution += step * direction
        residual -= step * projected
```

The demo solves the same damped system directly with `np.linalg.solve` and
compares. On an eight-parameter problem the two agree to $10^{-6}$; on a neural
policy only the iterative version is affordable.

### The line search

The acceptance loop is equation (7) verbatim, with the scale halved on each
failure:

```python
                for _ in range(self.max_backtrack):
                    candidate = theta + (scale * direction).reshape(theta.shape)
                    kl_value = _kl_mean(candidate, states, old_probs)
                    new_surrogate = _surrogate(
                        candidate, states, actions, advantages, old_logp
                    )
                    if kl_value <= self.delta and new_surrogate >= old_surrogate:
                        theta = candidate
                        accepted = True
                        break
                    scale *= self.backtrack
```

Both conditions are evaluated on the batch that produced the gradient. That is
the standard TRPO practice and also its weakness: the check certifies the
batch surrogate, not the true objective, so a small or unrepresentative batch
can accept a step that the population objective would reject.

`natural_pg` skips this loop entirely and always accepts. Its KL trace is the
diagnostic that shows what the check costs and what it buys: a maximum mean KL
of 0.1414 against a radius of 0.02, reached because (2) underestimates the
divergence of a long step.

## Complexity

Let $P$ be the parameter count ($P=n\,m$ here), $N$ the batch size and $C$ the
conjugate-gradient iterations.

| Operation | Time | Memory |
|:--|:--|:--|
| One episode | $O(Hm)$ | $O(H)$ |
| Scores and gradient | $O(NP)$ | $O(NP)$ |
| Fisher matrix | $O(NP^2)$ | $O(P^2)$ |
| One CG iteration | $O(P^2)$ with explicit $F$ | $O(P)$ |
| Line search (worst case) | $O(BNP)$ for $B$ attempts | $O(Nm)$ |
| Parameters | $O(P)$ | $O(P)$ |

The demo has $P=8$, $N\le160$ and $C=20$, so an iteration is microseconds of
vector work plus the episode sampling; the whole file runs in a fraction of a
second. At neural scale the explicit Fisher matrix is the part that disappears:
products are computed by double backpropagation through the log-probabilities,
at $O(C)$ times the cost of one gradient. The line search multiplies the batch
evaluation cost by the number of attempts actually taken, which is usually one
or two.

## Failure modes

1. **The radius is in KL units, not reward units.** A $\delta$ that is timid on
   one problem is reckless on another, because the same KL buys different
   amounts of surrogate improvement. There is no universal value; 0.01 to 0.05
   in mean KL per update is the usual range and it must be retuned when the
   state distribution changes character.

2. **The quadratic model lies far from the centre.** The unchecked
   `natural_pg` step reaches seven times its radius on this eight-parameter
   problem. The line search is not decoration; without it the trust region is
   a hope.

3. **Batch-certified acceptance.** Both conditions in (7) are evaluated on the
   batch that produced the gradient, so the check cannot detect a step that
   overfits the batch. Small batches make the surrogate noisy in exactly the
   direction the step moves. The usual repair is a separate evaluation batch
   for the acceptance test.

4. **Fisher singularity.** Per-state logit shifts are exact null directions of
   the tabular Fisher matrix. The damping handles them, but a large damping
   rotates the natural direction back towards the plain gradient, and a small
   one lets CG spend its iterations in the nullspace. The demo's $10^{-3}$ is
   small relative to the Fisher entries here.

5. **CG tolerance versus step quality.** Stopping CG early gives a direction
   between the gradient and the natural gradient. That is usually acceptable,
   but the scale formula (3) assumes the direction is the full natural step;
   with a truncated solve the quadratic form in the denominator is computed for
   the truncated direction, so the scaling stays consistent with the direction
   actually taken.

6. **Mean KL hides worst-case states.** The radius constrains the mean
   divergence over visited states. A state visited once in the batch can move
   arbitrarily far while the mean stays inside $\delta$. Rare states are where
   tabular policies are least constrained, and the demo's fork has only two
   non-terminal states, so the effect is invisible here.

7. **Rejected steps still cost a batch.** When the line search fails every
   attempt, the iteration collects data and discards the update. With a small
   radius or a badly scaled direction this wastes most of the sample budget.

8. **The critic is not part of the guarantee.** The surrogate uses a learned
   critic's advantages. Monotonic improvement of the batch surrogate does not
   imply improvement of the true return if the critic is biased, which is why
   TRPO in practice is paired with GAE and a well-trained value function.

9. **Cost of the products.** At neural scale each CG iteration is a
   Fisher-vector product, roughly two backpropagations. Twenty iterations make
   one TRPO update cost tens of gradient evaluations, which is the computational
   motivation for PPO's clipped surrogate.

10. **Deterministic overconfidence.** Nothing in the trust region prevents the
    policy from saturating. On the demo both natural variants reach probability
    1.000 in both states; in a stochastic environment that saturation would
    destroy exploration and the Fisher matrix would become singular in the
    directions that matter.

## Applications

TRPO was the first widely used deep RL algorithm with a monotonic-improvement
argument, and its descendants fill the safety-critical end of the spectrum:
robotics fine-tuning where a bad update can damage hardware, and any setting
where a policy must not regress between deployments. The natural-gradient step
with a KL constraint appears again inside PPO's penalty form, inside
trust-region variants of actor-critic for continuous control, and in
natural-gradient methods for variational inference and policy search more
broadly, wherever the metric on distributions matters more than the metric on
parameters.

In language-model training the literal constrained problem is almost never
solved — the cost of the Fisher products at transformer scale is prohibitive —
but the KL radius survives as the penalty and clipping machinery of PPO and as
explicit KL budgets in RLHF pipelines. The line-search acceptance test is the
part that modern implementations most often drop, and the `natural_pg`
ablation here shows the size of the resulting excursion on a problem small
enough to measure exactly.

## References

- Kakade (2001), *A Natural Policy Gradient*. The natural gradient for
  policies.
- Amari (1998), *Natural Gradient Works Efficiently in Learning*. The
  Fisher-Rao metric.
- Schulman, Levine, Abbeel, Jordan and Moritz (2015), *Trust Region Policy
  Optimization*. The constrained problem, the natural step and the line
  search.
- Schulman, Moritz, Levine, Jordan and Abbeel (2016), *High-Dimensional
  Continuous Control Using Generalized Advantage Estimation*. The advantage
  estimator used here.
- Schulman, Wolski, Dhariwal, Radford and Klimov (2017), *Proximal Policy
  Optimization Algorithms*. The first-order approximation of TRPO.
- Nocedal and Wright (2006), *Numerical Optimization*, chapter 5. Conjugate
  gradients and line searches.
- Martens (2020), *New Insights and Perspectives on the Natural Gradient*.
  The modern treatment of natural-gradient methods.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Policy gradients and trust regions in textbook form.
