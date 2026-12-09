# Model-based RL — Dyna-Q, learned dynamics, MPC/CEM planning and MOPO

Model-based methods learn a transition model and use it in one of two ways:
to generate extra training data offline, or to plan online by simulating
candidate action sequences. This atom implements both patterns. The tabular
`dyna` variant learns the corridor's transitions exactly and replays them for
simulated Q updates. The other three variants learn an ensemble of one-step
dynamics networks on the point mass and then act by planning: `learned_model`
shoots random action sequences through a single model, `mpc` refines sequences
with the cross-entropy method (CEM) against the ensemble mean, and `mopo`
shoots random sequences but subtracts a penalty proportional to ensemble
disagreement from every predicted reward.

On the thirteen-state corridor, Dyna-Q with 30 simulated updates per real
step reaches the optimal policy in 18 real steps with cumulative reward
$-0.16$, against 43 steps and $-0.41$ with no planning. On the point mass the
learned ensemble predicts held-out transitions with next-position RMSE 0.033
and reward RMSE 0.102. Planned rollouts from starts $\pm1.5, \pm0.75$ average
$-1.074$ (`learned_model`), $-0.766$ (`mpc`, CEM) and $-1.233$ (`mopo`), against
$-35.156$ for the zero policy. The penalty that defines MOPO hurts slightly
here — the state space is small and well covered, so pessimism buys nothing —
which is itself the honest lesson: uncertainty penalties pay only where the
model is actually wrong.

## Intuition

### A model turns one experience into many updates

Tabular Q-learning learns only from transitions it has taken. Dyna-Q stores
every observed transition in a model and, after each real step, draws stored
state-action pairs and applies the same Q update to the model's predictions.
In a deterministic corridor the stored model becomes exact after a handful of
visits, and the simulated updates propagate the terminal reward backwards
along the corridor many steps per real episode. Planning is worth most
exactly where real experience is scarcest.

### Planning replaces the actor with search

For the learned variants there is no actor network. At each state the agent
samples candidate action sequences, rolls each through the learned model,
scores the predicted cumulative reward, and executes the first action of the
best sequence. Because the model is differentiable only in the weak sense of
being a neural network, the search is derivative-free: random shooting,
refined by CEM in the `mpc` variant. The computation moves from training time
to acting time — every decision costs a batch of model evaluations.

### Ensembles measure where the model is ignorant

A single dynamics network is wrong somewhere and silent about where. An
ensemble trained on different bootstrap resamples agrees where data is dense
and disagrees where it is sparse, so the prediction standard deviation across
members is a usable proxy for epistemic uncertainty. MOPO subtracts a multiple
of that disagreement from the predicted reward, which makes the planner avoid
regions the model cannot be trusted in — the regions where a planner would
otherwise exploit model errors most aggressively.

### The planner will find the model's mistakes

Any optimiser run against a learned model finds the inputs where the model
overpromises. Random shooting already does this mildly; CEM, which iterates
towards the model's preferred sequences, does it more. This is why the
ensemble-mean scorer matters (averaging shrinks idiosyncratic peaks) and why
the MOPO penalty exists. On the demo's small state space all three planners
survive, but the ordering — CEM best, single-model shooting middle, penalised
shooting worst — already shows the tension between exploitation and distrust.

## Variants

| Variant | Model | Planner | Uncertainty use | Mean return |
|:--|:--|:--|:--|--:|
| `dyna` | tabular, exact | Q-learning updates | n/a | corridor result below |
| `learned_model` | one network | random shooting | none (single member) | $-1.074$ |
| `mpc` | ensemble mean | CEM refinement | averaging only | $-0.766$ |
| `mopo` | ensemble mean | random shooting | penalty $\\beta=5$ | $-1.233$ |

The learned variants share everything upstream: 2,500 random-action
transitions, five networks with 32 hidden units trained for 1,200 minibatch
steps each on bootstrap resamples, a planning horizon of 6 and 128 candidate
sequences per decision. Held-out next-position RMSE is 0.033 and reward RMSE
0.102; mean ensemble disagreement (standard deviation over members, averaged
over both outputs and the test set) is 0.035.

| Variant | Return from $-1.5$ | from $-0.75$ | from $0.75$ | from $1.5$ | Mean |
|:--|--:|--:|--:|--:|--:|
| `learned_model` | $-1.62$ | $-0.58$ | $-0.42$ | $-1.67$ | $-1.074$ |
| `mpc` | $-1.37$ | $-0.16$ | $-0.16$ | $-1.37$ | $-0.766$ |
| `mopo` | $-1.85$ | $-0.46$ | $-0.70$ | $-1.92$ | $-1.233$ |

The Dyna-Q comparison is on the corridor, a different environment with a
tabular model: planning 0 reaches the optimal policy in 43 real steps
(cumulative reward $-0.41$), planning 30 in 18 steps ($-0.16$).

## Derivation

### Dyna-Q

Dyna-Q maintains Q-values and a model $\\hat{M}(s,a)=(\\hat{r},\\hat{s}')$ storing
the last observed outcome of each pair. Each real transition updates Q as
usual, and then $K$ simulated updates draw a previously seen pair and apply
the same Bellman backup to the model's stored outcome:

$$
Q(s,a)\\leftarrow Q(s,a)+\\alpha\\left[r+\\gamma\\max_{a'}Q(s',a')-Q(s,a)\\right],
\\qquad (1)$$

with $(r,s')$ from the model instead of the environment for the simulated
updates. In a deterministic environment the model is exact once every visited
pair has been stored, so the simulated backups are identical in form to real
ones — the only difference is that they cost no environment steps, which is
the entire point.

### The learned one-step model

The ensemble members regress the one-step outcome $(s',r)$ on $(s,a)$:

$$
\\hat{f}_\\phi(s,a)\\approx(s',r),
\\qquad
\\mathcal{L}(\\phi)=\\frac{1}{N}\\sum_{i=1}^{N}
\\left\\|\\hat{f}_\\phi(s_i,a_i)-(s_i',r_i)\\right\\|^2.
\\qquad (2)$$

Members differ by initialisation and by a bootstrap resample of the training
transitions. The ensemble mean is the prediction used for planning; the
per-output standard deviation across members is the uncertainty estimate.

### Shooting scores and the MOPO penalty

A candidate sequence $a_{0:H}$ is scored by rolling the model forward and
discounting predicted rewards. With an uncertainty penalty the score is

$$
J(a_{0:H})=\\sum_{h=0}^{H-1}\\gamma^h
\\left(\\hat{r}_h-\\beta\\,\\sigma_h\\right),
\\qquad (3)$$

where $\\sigma_h$ is the ensemble standard deviation of the next-position
prediction at step $h$. Setting $\\beta=0$ gives the plain shooting score.
The penalty enters every term, so a sequence that wanders into uncertain
regions is charged repeatedly, in proportion to how long it stays there. The
demo verifies the monotonicity directly: with $\\beta=20$ every sequence score
is at most its $\\beta=0$ value, and the mean score strictly decreases.

### CEM refinement

The `mpc` variant starts from a Gaussian over action sequences and iterates:

$$
\\mu\\leftarrow\\mathrm{mean}(\\text{elites}),
\\qquad
\\sigma\\leftarrow\\max(\\mathrm{std}(\\text{elites}),\\,0.05),
\\qquad (4)$$

resampling around the new centre each round and keeping the best first action
seen. Three rounds of 128 candidates with the top 16 retained is the demo
budget. The floor on $\\sigma$ prevents collapse onto a single sequence, which
would make the planner a pure model-error maximiser.

## Code walkthrough

The file reuses the MLP helpers, Adam and the point-mass environment from the
DDPG atom, and adds the corridor environment and the `ModelBasedRL` class.

### Dyna-Q planning

After each real update, the class draws stored pairs and replays them through
the same backup:

```python
            keys = list(model.keys())
            for _ in range(self.dyna_planning):
                seen_state, seen_action = keys[int(rng.integers(len(keys)))]
                seen_reward, seen_next, seen_done = model[(seen_state, seen_action)]
                seen_boot = 0.0 if seen_done else float(q[seen_next].max())
                q[seen_state, seen_action] += self.alpha * (
                    seen_reward + self.gamma * seen_boot - q[seen_state, seen_action]
                )
```

Equation (1) is applied verbatim; the model just supplies older transitions.

### Training the ensemble

Each member sees a bootstrap resample and trains by plain regression:

```python
            for _ in range(self.train_steps):
                pick = rng.integers(0, self.data_steps, self.batch_size)
                out, cache = _mlp_forward(params, sample_x[pick])
                dout = 2.0 * (out - sample_y[pick]) / self.batch_size
                grads, _ = _mlp_backward(params, cache, dout)
                opt.step(params, grads)
```

The bootstrap is what decorrelates the members and makes their disagreement
meaningful in (3).

### Scoring sequences

`plan_scores` is (3) with the penalty as an argument, so the demo can toggle
it on identical sequences:

```python
        for step in range(horizon):
            mean, std = self.model_predict(states, seqs[:, step : step + 1])
            total += discount * (mean[:, 1] - beta * std[:, 0])
            states = np.clip(mean[:, 0:1], -2.0, 2.0)
            discount *= self.gamma
```

State clipping keeps rollouts inside the region where the model was trained;
without it a six-step rollout can leave the data manifold entirely.

### CEM elite refit

```python
                elite_idx = np.argsort(scores)[-self.cem_elites :]
                elites = seqs[elite_idx]
                best_first = float(seqs[int(np.argmax(scores)), 0])
                centre = elites.mean(axis=0)
                spread = np.maximum(elites.std(axis=0), 0.05)
```

This is (4). Note `np.argmax` here is plain numpy, not a math macro.

## Complexity

Let $K$ be the ensemble size, $h$ the hidden width, $N$ the data size and
$M\\times H$ the candidate sequences times horizon.

| Operation | Time | Memory |
|:--|:--|:--|
| Data collection | $O(N)$ env steps | $O(N)$ |
| Ensemble training | $O(K\\cdot\\text{steps}\\cdot B h)$ | $O(Kh^2)$ |
| One plan (shooting) | $O(KMH)$ model evals | $O(MH)$ |
| One plan (CEM) | $O(\\text{iters}\\cdot KMH)$ | $O(MH)$ |
| Dyna-Q step | $O(1+K_{\\mathrm{dyna}})$ updates | $O(|S||A|)$ |

Training dominates at fit time (1.51 s for the whole demo, including three
ensemble fits and 300 planned decisions). At act time the CEM variant pays
three times the shooting cost for its better mean return ($-0.766$ against
$-1.074$), which is the usual trade: more model evaluations per decision buys
a better decision.

## Failure modes

1. **Model exploitation.** The planner maximises predicted reward, so it
   seeks out actions where the model overpromises. A single model
   (`learned_model`) is most exposed; ensemble averaging and the MOPO penalty
   are mitigations, not cures. On a harder task the single-model planner's
   return can collapse entirely while its predicted score looks excellent.

2. **Compounding rollout error.** Six steps of model predictions feed each
   other; small one-step errors grow roughly linearly in position here and
   faster in unstable systems. The horizon is therefore a trust radius: long
   enough to see the goal, short enough that the model still describes the
   trajectory. Held-out one-step RMSE 0.033 becomes a visibly smoothed
   trajectory by step six.

3. **The penalty is only as good as the disagreement.** Ensemble members
   trained on bootstrap resamples of one dataset share most of their blind
   spots. Where all members extrapolate the same wrong way, the penalty is
   zero and MOPO plans straight through the error. Disagreement measures
   data sparsity, not model correctness.

4. **Penalty miscalibration.** With $\\beta=5$ on a well-covered state space,
   MOPO is the worst of the three planners ($-1.233$ against $-0.766$ for
   CEM). The penalty charges for uncertainty that does not correspond to
   error. The coefficient must scale with how wrong the model actually is,
   which is environment-dependent.

5. **Dyna's model is only as good as its coverage.** Simulated updates draw
   uniformly from seen pairs. Unvisited pairs never get simulated, and in a
   stochastic environment the stored single outcome is a sample, not the
   distribution (the classic Dyna-Q limitation, repaired by Dyna-Q+ with
   exploration bonuses for untried actions).

6. **Random data, narrow distribution.** The ensemble trains on uniform
   random actions, which cover this one-dimensional state space well. In
   higher dimensions random actions concentrate near the start state, and the
   planner — which visits good states, not random ones — immediately leaves
   the training distribution. Iterative data collection under the current
   planner (the model-based analogue of DAgger) is the standard repair.

7. **CEM collapse.** Without the $\\sigma$ floor, elites can converge to one
   sequence that exploits a model peak. The floor bounds how sharply the
   planner can commit, at the cost of never fully refining.

8. **Act-time cost.** Planning costs $O(KMH)$ per decision forever; there is
   no amortised actor to distill it into. Latency-critical control needs the
   planner distilled into a policy network, which reintroduces approximation
   error of a different kind.

9. **Reward is modelled too.** The ensemble predicts reward as a regression
   target. If the true reward has sharp features (a sparse goal bonus), the
   smooth network rounds them off and the planner aims at the rounded
   version. Modelling only dynamics and computing reward analytically avoids
   this where the reward function is known.

## Applications

Dyna-Q is the textbook bridge between model-free and model-based learning:
planning with a tabular model is exactly prioritised sweeping with uniform
priorities. Learned-model MPC is the workhorse of model-based control for
robotics and process control, where a simulator-shaped model is available or
learnable and decisions must respect constraints that a policy network would
have to learn implicitly. CEM planning against a learned model is precisely
the planner in PETS-style probabilistic ensembles; MOPO's uncertainty penalty
is the template for offline model-based RL, where the penalty keeps the
policy inside the data distribution.

The Dyna pattern — store transitions, replay them through a model — also
underlies modern hybrid methods that mix real and imagined rollouts in one
buffer. The exploration atom later in this chapter revisits the consequences
of planning against a model that is wrong in exactly the places the planner
prefers to go.

## References

- Sutton (1990), *Integrated Architectures for Learning, Planning, and
 Reacting Based on Approximating Dynamic Programming*. Dyna-Q.
- Ross and Bagnell (2010), *Efficient Reductions for Realization of
  iiReinforcement Learning in Uncertain Environments*. Model error compounds
  over rollouts.
- Chua, Calandra, McAllister and Levine (2018), *Deep Reinforcement Learning
  in a Handful of Trials Using Probabilistic Dynamics Models*. PETS
  ensembles and trajectory sampling.
- Yu, Thomas, Yu, Ermon, Zou, Levine, Finn and Ma (2020), *MOPO: Model-based
  iiOffline Policy Optimization*. The uncertainty-penalised model.
- Rubinstein and Kroese (2004), *The Cross-Entropy Method*. The planner's
  refinement scheme.
- Deisenroth and Rasmussen (2011), *PILCO: A Model-Based and Data-Efficient
  iiApproach to Policy Search*. Gaussian-process dynamics with planning.
- Nagabandi, Kahn, Fearing and Levine (2018), *Neural Network Dynamics for
  iiModel-Based Deep Reinforcement Learning with Stochastic Sampling*.
  Ensembles for dynamics.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  iiPlanning, Dyna-Q and model-based methods in textbook form.
