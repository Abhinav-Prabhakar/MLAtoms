# Offline RL — CQL, IQL, BCQ, TD3+BC and AWAC from a fixed dataset

Offline RL learns from a fixed dataset with no environment interaction. The
catch is distribution shift: value functions are only accurate where data
lies, but a policy optimised against them will happily leave that region —
and then believe its own extrapolations. The five algorithms here attack that
problem from different directions. All five train on the same 20,000
transitions collected by a noisy behaviour policy on the point mass
(35% uniform-random actions, otherwise expert plus noise; the behaviour
policy itself scores $-5.202$ per episode against the expert's $-0.352$).

Every variant improves on the data by a wide margin: TD3+BC reaches $-0.373$,
IQL $-0.399$, AWAC $-0.490$, BCQ $-0.524$ and CQL $-0.833$. Two caveats are
part of the result. First, the ordering is not a ranking of the algorithms in
general — this state space is one-dimensional and the dataset covers it
densely, so every safeguard is stronger than it needs to be. Second, the
conservatism diagnostic does not separate the methods the way the literature
suggests: mean Q-value on data actions minus that on uniform-random actions
is $+0.116$ for CQL and $+0.156$ for TD3+BC. Because 35% of the dataset is
itself uniform-random, "data action" and "random action" overlap heavily,
and ordinary TD already produces much of the gap. The dataset is honest
about that limitation rather than hiding it.

## Intuition

### Constrain the actor to the data (TD3+BC, AWAC, BCQ)

The simplest offline fix is to never let the policy propose actions the
behaviour policy would not. TD3+BC adds a behaviour-cloning penalty to the
DDPG actor loss, normalised so the Q term and the cloning term trade off at
a fixed exchange rate. AWAC drops the Q-gradient through the actor entirely
and instead weights cloning of dataset actions by their advantage — good
actions get cloned harder. BCQ goes furthest: at act time it samples
candidates from a learned behaviour model, perturbs them slightly, and picks
the Q-argmax. In all three, the policy is a prisoner of the dataset by
design; only the jail differs.

### Pessimism in the critic instead (CQL)

CQL keeps a free actor but makes the critic conservative: Q-values at
actions the policy or a uniform sampler proposes are pushed down, Q-values
at dataset actions are pushed up, by a log-sum-exp penalty. The actor then
maximises a critic that systematically distrusts unfamiliar actions, so
leaving the data manifold is penalised in value space rather than forbidden
in action space.

### Never query Q off-support (IQL)

IQL removes the actor from the Bellman target altogether. A value function
is fit to dataset Q-values by expectile regression (a τ=0.9 expectile sits
above the mean but below the max, extracting the good tail without querying
unseen actions), Q is trained toward $r+\gamma V(s')$ using only dataset
actions, and the policy is extracted afterwards by advantage-weighted
regression. No target ever evaluates the policy's own actions, so there is
nothing for extrapolation error to feed on.

## Variants

| Variant | Actor constraint | Critic | Return |
|:--|:--|:--|--:|
| `td3_bc` | BC penalty in actor loss | twin TD3 critics | $-0.373$ |
| `iql` | advantage-weighted cloning | twin Q + expectile V | $-0.399$ |
| `awac` | advantage-weighted cloning | twin Q, policy target | $-0.490$ |
| `bcq` | behaviour-model candidates | single Q, candidate-max target | $-0.524$ |
| `cql` | free (values penalised) | twin Q + conservative penalty | $-0.833$ |

Shared settings: 3,000 minibatch steps of 256 from the same dataset, hidden
width 64, Adam $3\times10^{-3}$, $\gamma=0.95$, soft target updates
$\tau=0.005$ where targets exist. CQL's penalty weight is $\alpha=1.0$ with
10 candidate actions per state (5 noisy-actor, 5 uniform); TD3+BC uses
$\alpha=2.5$ after Q-normalisation; IQL uses expectile $\tau=0.9$ and
weight temperature $\beta=3.0$; AWAC uses temperature $\lambda=1.0$; BCQ
samples 32 candidates from a 21-bin behaviour model, perturbed by
$\pm0.05$.

All five saturate correctly at the extremes ($a(-1)\approx+1$, $a(1)\approx-1$)
and differ at the origin, where the optimal action is 0: TD3+BC leaves
$a(0)=-0.064$, IQL $+0.010$, AWAC $+0.027$, BCQ $+0.106$, CQL $-0.294$. CQL's
larger residual bias is the visible price of its pessimism near the origin,
where the free actor is chasing a penalised critic.

## Derivation

### TD3+BC

The actor maximises Q minus a cloning penalty, with the penalty coefficient
normalised by the current Q scale so that $\alpha$ is dimensionless:

$$
\pi=\arg\max_\pi\;
\mathbb{E}_{(s,a)\sim\mathcal{D}}\left[
\lambda\,Q(s,\pi(s))-(\pi(s)-a)^2\right],
\qquad
\lambda=\frac{\alpha}{\frac1N\sum_i|Q(s_i,\pi(s_i))|}.
\qquad (1)$$

### CQL

The critic minimises TD error plus a conservative term that pushes down
Q-values at sampled non-data actions and up at data actions:

$$
\alpha\left(
\mathbb{E}_{s\sim\mathcal{D}}\left[
\log\sum_a\exp Q(s,a)\right]
-\mathbb{E}_{(s,a)\sim\mathcal{D}}\left[Q(s,a)\right]
\right),
\qquad (2)$$

with the sum over actions estimated from actor samples plus uniform samples
(10 per state here). The actor then maximises the resulting pessimistic Q
with the ordinary deterministic gradient (the original formulation wraps
SAC; the penalty mechanism is identical).

### IQL's expectile value

IQL's value function regresses toward dataset Q-values under the expectile
loss at level $\tau$:

$$
\mathcal{L}_V(\theta)=\mathbb{E}_{(s,a)\sim\mathcal{D}}
\left[\left|\tau-\mathbf{1}\{Q_{\bar\phi}(s,a)-V_\theta(s)<0\}\right|
\left(Q_{\bar\phi}(s,a)-V_\theta(s)\right)^2\right],
\qquad (3)$$

with $\tau=0.9$: positive residuals (Q above V) are weighted $\tau$, negative
ones $1-\tau$, so $V$ tracks an upper expectile of the action-value
distribution — optimistic within the data, silent outside it. Q then trains
toward $r+\gamma(1-d)V(s')$ with no policy anywhere in the target.

### Advantage-weighted extraction

Both IQL and AWAC extract the actor by weighted cloning with detached
weights from an advantage estimate $\hat{A}$:

$$
w=\min\left(100,\;\exp\left(\hat{A}/\lambda_{\mathrm{temp}}\right)\right),
\qquad
\mathcal{L}_{\pi}=\mathbb{E}_{\mathcal{D}}\left[
w\,\|\pi(s)-a\|^2\right],
\qquad (4)$$

with $\hat{A}=Q(s,a)-V(s)$ for IQL ($\lambda_{\mathrm{temp}}=1/\beta$) and
$\hat{A}=Q(s,a)-Q(s,\pi(s))$ for AWAC. Weights are mean-normalised per batch
here for stability.

### BCQ's constrained argmax

BCQ's policy is an inference procedure, not a network:

$$
\pi(s)=\arg\max_{a\in\mathcal{G}(s)\oplus\mathcal{U}(-\delta,\delta)}Q(s,a),
\qquad (5)$$

where $\mathcal{G}(s)$ is a generative model of behaviour actions (a 21-bin
conditional classifier here, standing in for the original VAE) and $\delta$
is the perturbation bound. The same constrained max defines the critic's
target, so Q is only ever evaluated at behaviour-plausible actions.

## Code walkthrough

The file shares the DDPG atom's MLP helpers and point-mass environment, adds
`collect_dataset` for the behaviour mixture, and implements the five
algorithms behind one `OfflineRL` class.

### TD3+BC normalisation

```python
                lam = self.bc_alpha / (float(np.mean(np.abs(q_now))) + 1e-8)
```

This is the $\lambda$ of (1), recomputed per batch from the detached Q
magnitude so $\alpha=2.5$ keeps the same meaning as Q's scale drifts.

### CQL penalty gradient

```python
                dout[: count * 2 * per_side, 0] = (
                    self.cql_alpha * weights.ravel() / count
                )
```

`weights` are the softmax over candidate Q-values, so this row block is the
gradient of the log-sum-exp in (2); the data-action rows additionally carry
$2(Q-y)/N-\alpha/N$ (TD error minus the penalty's upward push), all in one
backward pass.

### IQL expectile step

```python
            v_grad = _expectile_grad(v_out[:, 0], q_data, self.expectile)
            v_dout = (v_grad / count).reshape(-1, 1)
```

`_expectile_grad` is the derivative of (3): residuals above the expectile
are weighted $\tau$, below it $1-\tau$.

### BCQ constrained choice

```python
            picks = np.argmax(best, axis=1)
            return candidates[np.arange(count), picks].reshape(-1, 1)
```

Candidates come from the behaviour model plus $\pm0.05$ perturbations —
(5) verbatim at act time.

## Complexity

Let $B$ be batch size, $h$ hidden width, $G$ BCQ candidates.

| Operation | Time per step | Memory |
|:--|:--|:--|
| Twin critic TD step | $O(2Bh)$ | $O(Bh)$ |
| CQL penalty | $O((2\cdot5B+B)h)$ forwards | $O(Bh)$ |
| IQL step (V + 2Q + actor) | $O(4Bh)$ | $O(Bh)$ |
| BCQ critic step | $O(BGh)$ candidate scoring | $O(BG)$ |
| BCQ behaviour pretrain | $O(800\cdot Bh)$ once | $O(h\cdot21)$ |

The full demo (dataset collection plus five 3,000-step fits) takes about
14 seconds. BCQ is the most expensive per step because every target requires
scoring $32$ candidates per state.

## Failure modes

1. **The dataset defines the ceiling — and the blind spots.** Every variant
   is bounded by the coverage of 20,000 transitions with 35% uniform actions.
   That coverage is unusually dense for offline RL; sparser data would widen
   the differences these numbers compress, and all five methods degrade
   first exactly where coverage thins.

2. **Conservatism is hard to measure on covered data.** The data-vs-random Q
   gaps (+0.116 CQL, +0.156 TD3+BC) do not rank the algorithms, because the
   dataset's own random actions make the comparison mushy. A cleaner test
   needs actions far outside the data support (e.g. states never visited),
   where TD3+BC's free-running critic extrapolates confidently and CQL's is
   pushed down by construction.

3. **CQL's actor bias.** Pessimism leaks into the actor objective: CQL's
   $a(0)=-0.294$ is the largest origin bias of the five. Where the critic is
   pushed down unevenly across actions, the actor inherits the unevenness.

4. **IQL's expectile is a policy-free optimism with limits.** $V$ chases the
   upper expectile of dataset actions; if the best dataset action at some
   state is still bad, V is confidently wrong there, and advantage weights
   (clamped at 100) then clone it hard. The $\tau=0.9$ choice is a bias
   dial, not a constant of nature.

5. **AWAC's baseline is the current policy.** $\hat{A}=Q(s,a)-Q(s,\pi(s))$
   uses the evolving actor as its own baseline, so weights drift as $\pi$
   improves; the normalisation hides scale changes that a fixed V would
   expose.

6. **BCQ's behaviour model is the constraint.** The 21-bin classifier fixes
   candidate resolution at ~0.095 action units before perturbation; a
   behaviour policy with sharp state-dependence needs a better generative
   model (the original VAE) or the candidate set misses the good actions
   entirely. BCQ also pays candidate-scoring cost at every actuation —
   there is no distilled actor.

7. **Terminal handling is baked into the data.** Fixed-horizon timeouts are
   stored as terminal, so all targets cut bootstrap at episode end. In a
   continuing task the same flag would need timeout-aware bootstrapping.

8. **No variant can exceed its data's information.** None of the five beats
   the expert (−0.352) meaningfully; TD3+BC at −0.373 is within noise of it.
   Offline methods rearrange dataset information — stitching good segments
   via Q is IQL's hope — they do not create new information.

## Applications

Offline RL is the practical regime for robotics fleets (logged teleoperation
data), healthcare (recorded treatment trajectories), and recommendation
(logged impressions), wherever exploration is expensive, dangerous or
impossible. TD3+BC and IQL are the usual first baselines; CQL appears where
OOD overestimation is the binding constraint; BCQ where a behaviour model is
already available; AWAC where a simple weighted-cloning fine-tune of an
existing actor is wanted. The constrained-actor patterns here also reappear
online as behaviour-regularised fine-tuning of pretrained policies.

## References

- Kumar, Fu, Soh, Tucker and Levine (2020), *Stabilizing Off-Policy
  Q-Learning via Bootstrapping Error Reduction*. TD3+BC.
- Kumar, Zhou, Tucker and Levine (2020), *Conservative Q-Learning for
  Offline Reinforcement Learning*. CQL and the penalty in (2).
- Kostrikov, Nair and Levine (2022), *Offline Reinforcement Learning with
  Implicit Q-Learning*. IQL, expectile value regression.
- Nair, Dalal, Gupta and Levine (2020), *Accelerating Online Reinforcement
  Learning with Offline Datasets*. AWAC: advantage-weighted actor-critic.
- Fujimoto, van Hoof and Meger (2019), *Off-Policy Deep Reinforcement
  Learning without Exploration (BCQ)*. Behaviour-model candidates and
  perturbation.
- Levine, Kumar, Tucker and Fu (2020), *Offline Reinforcement Learning:
  Tutorial, Review, and Perspectives on Open Problems*. The survey framing
  this atom follows.
- Fujimoto, van Hoof and Meger (2018), *Addressing Function Approximation
  Error in Actor-Critic Methods*. TD3, underlying `td3_bc`.
