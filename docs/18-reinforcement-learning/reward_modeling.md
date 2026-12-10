# Reward modelling & DPO — Bradley–Terry models and direct preference optimisation

Preference-based fine-tuning has two families. The classical pipeline trains
a reward model on pairwise preferences, then optimises a policy against it
under a KL penalty to a reference policy (RLHF, and its PPO implementation).
The direct family — DPO, IPO, KTO, ORPO — skips the reward model and
optimises the policy on the preference data itself, using the fact that the
KL-regularised optimum has a closed form in terms of the reward. This atom
implements both families on a synthetic task with known ground truth: 4
prompts, 12 responses with fixed feature vectors, true reward
$r^*(x,y)=\theta_x\cdot\phi_y$, and Bradley–Terry preference pairs sampled
from true-reward differences.

Results (expected true reward, averaged over prompts; uniform policy $-0.379$,
greedy-by-truth policy $2.063$): exact KL-regularised RLHF reaches 2.046 and
PPO-RLHF 2.041 — both essentially at the greedy value and within 0.007 total
variation of their analytic optima. DPO reaches 1.776 (total variation 0.333
to its analytic optimum under the true reward, against 0.892 for uniform),
IPO 1.509, KTO 1.070 on unpaired feedback, and ORPO 0.311 at its customary
$\lambda=0.1$. The reward model itself recovers the true reward ordering
with centred correlation 0.998. ORPO's modest number is instructive rather
than broken: pure supervised fitting on the chosen responses is worth only
0.283 here, because Bradley–Terry winners against uniform opponents carry a
weak signal (the empirical chosen distribution peaks at just 0.144 per
prompt); the odds-ratio term needs a much larger weight ($\lambda=5$ reaches
0.736) when there is no pretrained SFT initialisation to lean on.

## Intuition

### Preferences identify rewards only up to a constant — and that is enough

Bradley–Terry comparisons see reward differences, so adding a constant to
all rewards of a prompt changes nothing. The reward model is therefore only
identified after centring per prompt, which is exactly the metric the demo
reports (correlation 0.998). For policy optimisation the unidentifiable part
is irrelevant: softmax policies and KL penalties are invariant to it.

### The KL-regularised optimum is a softmax of reward

Maximising $\mathbb{E}_\pi[r]-\beta\,\mathrm{KL}(\pi\|\pi_{\mathrm{ref}})$
over policies gives $\pi^*(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)
\exp(r(x,y)/\beta)$ in closed form. RLHF approximates this by gradient
ascent; DPO inverts it — if the optimal policy has this form, then
$r(x,y)=\beta\log(\pi^*(y\mid x)/\pi_{\mathrm{ref}}(y\mid x))+\mathrm{const}$,
and substituting into the Bradley–Terry likelihood yields a loss directly on
policy log-ratios, with no reward model at all.

### Direct methods differ in what the implicit reward must satisfy

DPO keeps the logistic form and inherits its tendency to push log-ratios
without bound on separable data. IPO replaces the logistic with a regression
to a fixed log-ratio gap, bounding the optimum. KTO drops pairs entirely:
binary good/bad feedback becomes desirable/undesirable value terms around a
KL reference point. ORPO keeps an explicit SFT term and adds an odds-ratio
penalty, so the policy is simultaneously cloned toward chosen responses and
pushed away from rejected ones in odds space.

### Exact gradients are available because the response set is finite

With 12 responses and tabular-logit policies, every expectation in RLHF,
DPO, IPO, KTO and ORPO is a finite sum. The demo therefore optimises with
exact full-batch gradients (PPO-RLHF excepted, which samples deliberately to
mirror practice) and can measure distance to the analytic optimum directly —
something no language-model-scale implementation can do.

## Variants

| Variant | Reward model | Data | Objective | True reward |
|:--|:--|:--|:--|--:|
| `reward_model` | trained | pairs | Bradley–Terry fit only | $-0.379$ (= ref) |
| `rlhf` | trained | pairs | expected reward $+\beta$ KL, exact | 2.046 |
| `ppo_rlhf` | trained | pairs | same, sampled + clipped | 2.041 |
| `dpo` | none (implicit) | pairs | logistic on log-ratios | 1.776 |
| `ipo` | none (implicit) | pairs | squared log-ratio gap | 1.509 |
| `kto` | none (implicit) | unpaired | desirable/undesirable values | 1.070 |
| `orpo` | none (implicit) | pairs | NLL $+\lambda$ odds-ratio | 0.311 |

Shared settings: reference policy uniform, $\beta=0.1$, IPO $\tau=0.1$,
ORPO $\lambda=0.1$, Adam at $0.05$, 400 reward-model steps and 300 policy
steps (PPO-RLHF: 80 rounds × 3 epochs of 512 samples). The reward model is
linear, $\hat{r}(x,y)=\psi_x\cdot\phi_y$ — correctly specified here, since
the ground truth is linear in the same features.

Distances to analytic optima: RLHF sits 0.007 total variation from the
softmax-of-learned-reward optimum; DPO sits 0.333 from the softmax-of-true-
reward optimum with the same $\beta$ (uniform is 0.892 away).

## Derivation

### Bradley–Terry and the reward model

Preferences follow

$$
P(y_w\succ y_l\mid x)=\sigma\left(r(x,y_w)-r(x,y_l)\right),
\qquad (1)$$

so the reward model minimises

$$
\mathcal{L}_{\mathrm{RM}}(\psi)=-\sum_i\log\sigma\left(
\psi_{x_i}\cdot\phi_{y_{w,i}}-\psi_{x_i}\cdot\phi_{y_{l,i}}\right).
\qquad (2)$$

The gradient weights each pair by $1-\sigma(\Delta\hat{r})$, the model's
current probability of being wrong — confident correct pairs stop teaching.

### The KL-regularised optimum

For reward $\hat{r}$ and coefficient $\beta$,

$$
\max_\pi\;\mathbb{E}_{y\sim\pi}[\hat{r}(x,y)]
-\beta\,\mathrm{KL}(\pi\|\pi_{\mathrm{ref}}),
\qquad
\pi^*(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\hat{r}(x,y)/\beta\right).
\qquad (3)$$

The exact RLHF variant ascends this objective with the closed-form softmax
gradient (score-function term minus $\beta$ times the KL gradient
$\pi\odot(\log\pi-\log\pi_{\mathrm{ref}}-\mathrm{KL})$). PPO-RLHF instead
samples responses, penalises the sampled log-ratio, subtracts a per-prompt
baseline, and applies the clipped surrogate — reaching 2.041 against the
exact method's 2.046.

### DPO and IPO

Substituting the inverted form of (3) into (1) gives the DPO loss on
log-ratios $h_\pi=\log\frac{\pi(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}$:

$$
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}\left[\log\sigma(\beta h_\pi)\right],
\qquad
\mathcal{L}_{\mathrm{IPO}}=\mathbb{E}\left[\left(h_\pi-\tfrac{1}{2\tau}\right)^2\right].
\qquad (4)$$

For tabular softmax logits the policy terms in $\nabla h_\pi$ cancel,
leaving $e_{y_w}-e_{y_l}$; only the scalar coefficients differ. IPO's fixed
target gap $1/(2\tau)=5$ at $\tau=0.1$ is what bounds its optimum where
DPO's logistic keeps pushing.

### KTO

KTO consumes unpaired labels $s\in\{0,1\}$ (desirable or not) around the
reference point $z_0(x)=\mathrm{KL}(\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}})$:

$$
\mathcal{L}_{\mathrm{KTO}}=\mathbb{E}\left[
s\left(1-\sigma(\beta(r_\theta-z_0))\right)
+(1-s)\left(1-\sigma(\beta(z_0-r_\theta))\right)\right],
\qquad (5)$$

with $r_\theta=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)$.
Here the labels are generated as Bernoulli$(\sigma(r^*(x,y)-\bar{r}^*_x))$,
the natural unpaired analogue of (1).

### ORPO

ORPO adds an odds-ratio term to supervised likelihood on the chosen
response. With $\mathrm{odds}(y)=\pi(y\mid x)/(1-\pi(y\mid x))$,

$$
\mathcal{L}_{\mathrm{ORPO}}=-\log\pi(y_w\mid x)
-\lambda\log\sigma\left(\log\mathrm{odds}(y_w)-\log\mathrm{odds}(y_l)\right).
\qquad (6)$$

Since $\partial\log\mathrm{odds}(y)/\partial z=(1+\mathrm{odds}(y))(e_y-\pi)$
for softmax logits $z$, the odds term's gradient grows with the chosen
response's own probability — the mechanism that must overcome the flat
chosen distribution measured above.

## Code walkthrough

The file defines the ground-truth task (`PreferenceTask`), the reward model,
and one policy optimiser per variant, all over tabular per-prompt logits with
a uniform reference policy.

### Reward-model training

```python
        for _ in range(self.rm_steps):
            rewards_w = np.sum(psi[prompts] * feat_w, axis=1)
            rewards_l = np.sum(psi[prompts] * feat_l, axis=1)
            probs = _sigmoid(rewards_w - rewards_l)
            coeff = -(1.0 - probs) / count
            grad = np.zeros_like(psi)
            np.add.at(grad, prompts, coeff[:, None] * (feat_w - feat_l))
            opt.step(params, {"psi": grad})
```

This is (2) accumulated per prompt row; full-batch Adam for 400 steps
recovers the centred rewards at correlation 0.998.

### DPO coefficient

```python
            if kind == "dpo":
                coeff = -self.beta * (1.0 - _sigmoid(self.beta * delta)) / count
```

`delta` is $h_\pi$ (the reference terms vanish for a uniform reference but
are kept conceptually); the scatter step applies $e_{y_w}-e_{y_l}$.

### Exact RLHF gradient

```python
            grad = (
                -probs * (rewards_hat - expected)
                + self.beta * probs * (log_ratio - kl_rows[:, None])
            ) / self.n_prompts
```

First term: ascent on expected reward. Second: descent on $\beta$ times the
KL gradient derived under (3). Their balance lands 0.007 total variation
from the closed-form optimum.

### ORPO coefficients

```python
                weight = self.orpo_lambda * (1.0 - _sigmoid(logodds_gap))
                coeff_w = (-1.0 - weight * (1.0 + odds_w)) / count
                coeff_l = (weight * (1.0 + odds_l)) / count
```

The $-1$ in `coeff_w` is the NLL term; finite-difference checks confirm the
ORPO and KTO analytic gradients against their losses to about $10^{-10}$.

## Complexity

Let $K$ be prompts, $M$ responses, $d$ the feature dimension and $N$ pairs.

| Operation | Time | Memory |
|:--|:--|:--|
| Reward-model step | $O(Nd)$ | $O(Kd+Md)$ |
| DPO/IPO/ORPO step | $O(NM)$ (softmax) $+O(N)$ scatter | $O(KM)$ |
| Exact RLHF step | $O(KM)$ | $O(KM)$ |
| KTO step | $O(NM+KM)$ | $O(KM)$ |
| PPO-RLHF round | $O(\text{epochs}\cdot B\cdot M)$ | $O(KM)$ |

Everything is dense small-matrix work: the full demo (seven fits) finishes in
about half a second. At language-model scale the pair counts, sequence
lengths and sampling costs dominate instead, which is why the direct methods
exist.

## Failure modes

1. **Reward-model misspecification.** The linear $\psi_x\cdot\phi_y$ recovers
   the truth (correlation 0.998) because the truth is linear in the same
   features. A nonlinear ground truth would cap the achievable correlation
   and bias every downstream policy, including the exact RLHF optimum —
   which would then be the optimum of the wrong reward, reached confidently
   (TV 0.007 to the wrong target).

2. **Weak chosen signal (ORPO/SFT).** Bradley–Terry winners against uniform
   opponents tilt the chosen distribution only mildly (peak frequency
   0.144). Pure cloning of chosen responses is worth 0.283 expected reward
   here; ORPO needs $\lambda=5$ to reach 0.736 through the odds term alone.
   In practice ORPO's small default $\lambda$ assumes a policy already
   SFT-pretrained into the right region — absent here by construction.

3. **DPO's unbounded log-ratios.** The logistic loss never stops pushing
   $h_\pi$ on separable pairs; with finite steps and Adam it halts at TV
   0.333 from the analytic optimum rather than diverging, but longer
   training drifts further toward degenerate confidence. IPO's fixed-gap
   regression is the structural fix, at the price of the constant
   $1/(2\tau)$ replacing the logistic's implicit scale.

4. **$\beta$ is a reward-scale commitment.** Both the RLHF optimum and the
   DPO analytic target scale as $r/\beta$. Halving $\beta$ doubles the
   logit gaps the policy must represent; there is no scale-free choice.

5. **KTO reference-point direction.** The implementation uses
   $z_0=\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}})$ per prompt; published
   variants differ in the reference-point convention, and the choice changes
   gradients when the policy moves far from the reference. KTO is also the
   only variant here whose data (unpaired Bernoulli feedback) is generated
   by a different mechanism than Bradley–Terry pairs, so cross-variant
   comparisons inherit that modelling choice.

6. **PPO's sampling noise is real but small here.** With 512 samples per
   round over 12 responses, PPO-RLHF lands within 0.005 of exact RLHF. At
   sequence scale the variance that clipping and baselines fight is orders
   of magnitude larger; the toy numbers flatter the sampled method.

7. **Uniform reference.** Keeping $\pi_{\mathrm{ref}}$ uniform removes the
   usual anchor to a pretrained policy. All KL terms are then pure
   entropy-like regularisers toward uniform, and conclusions about
   drift from a meaningful reference do not transfer directly.

8. **Finite-pair overfitting.** 4,000 pairs over 48 reward parameters is
   generous; at realistic pair/parameter ratios the reward model's
   per-prompt constants and the direct methods' log-ratios both overfit
   label noise, and early stopping replaces the step counts used here.

## Applications

The RLHF pipeline (reward model, then KL-regularised policy optimisation) is
the standard alignment stack for language models; PPO-RLHF is its original
form and DPO its most widely adopted replacement, with IPO/KTO/ORPO as
production variants trading the logistic loss for bounded-gap, unpaired-data
and SFT-combined objectives respectively. The same mathematics applies
wherever feedback is comparative rather than cardinal: ranking search
results, tutoring dialogue, recommendation slates. The finite-response
setting here mirrors best-of-n reranking and short-answer selection, where
the analytic optima are actually computable and the demo's TV measurements
are meaningful.

## References

- Bradley and Terry (1952), *Rank Analysis of Separated Pairs of
  Observations*. The preference model in (1).
- Christiano, Brown, Amodei et al. (2017), *Deep Reinforcement Learning from
  Human Feedback*. The reward-model-plus-RL pipeline.
- Ziegler, Stiennon, Wu et al. (2019), *Fine-Tuning Language Models from
  Human Preferences*. KL-regularised RLHF at scale.
- Ouyang, Wu, Jiang et al. (2022), *Training Language Models to Follow
  Instructions with Human Feedback*. InstructGPT and the PPO-RLHF stack.
- Rafailov, Sharma, Mitchell, Ermon, Manning and Finn (2023), *Direct
  Preference Optimization: Your Language Model is Secretly a Reward
  Model*. DPO and the closed-form inversion of (3).
- Azar, Guo, Walser and Rowland (2024), *A General Theoretical Paradigm to
  Understand Learning from Human Preferences*. IPO and the $\psi$-PO
  unification.
- Halpern, Sadhukhan, Xu and Lee (2023), *Prospect Theory for Human
  Feedback*. The KTO algorithm from the Kahneman–Tversky value function.
- Hong, Ke, Saragih and Antonoglou (2024), *ORPO: Monolithic Preference
  Optimization without Reference Model*. The odds-ratio objective in (6).
- Schulman, Wolski, Dhariwal, Radford and Klimov (2017), *Proximal Policy
  Optimization Algorithms*. The clipped surrogate in `ppo_rlhf`.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Policy gradients underlying the exact and sampled RLHF variants.
