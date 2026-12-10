# 18 · Reinforcement learning

> Learning from consequences: values, policies, models and preferences.

RL is the study of sequential decisions under delayed reward. This folder builds the Bellman machinery first, then the deep algorithms, then the alignment-flavoured ones (offline RL, reward models, DPO) that dominate current practice.

<!-- catalog:begin -->
**18 atoms · 87 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[MDP solvers](mdp.md)**<br>[`mdp.py`](mdp.py) · 4 variants<br><span class="atom-table__blurb">Value iteration, policy iteration and convergence guarantees.</span> | 1 | [`value_iteration`](mdp.md#value_iteration) [`policy_iteration`](mdp.md#policy_iteration) [`modified_policy_iteration`](mdp.md#modified_policy_iteration) [`linear_programming`](mdp.md#linear_programming) |
| **[Temporal-difference learning](td_learning.md)**<br>[`td_learning.py`](td_learning.py) · 7 variants<br><span class="atom-table__blurb">TD(0), SARSA, Q-learning, n-step returns and traces.</span> | 1 | [`td0`](td_learning.md#td0) [`sarsa`](td_learning.md#sarsa) [`q_learning`](td_learning.md#q_learning) [`expected_sarsa`](td_learning.md#expected_sarsa) [`n_step`](td_learning.md#n_step) [`sarsa_lambda`](td_learning.md#sarsa_lambda) [`q_lambda`](td_learning.md#q_lambda) |
| **[DQN](dqn.md)**<br>[`dqn.py`](dqn.py) · 7 variants<br><span class="atom-table__blurb">Replay, target networks and the improvements that mattered.</span> | 1 | [`dqn`](dqn.md#dqn) [`double_dqn`](dqn.md#double_dqn) [`dueling`](dqn.md#dueling) [`prioritized`](dqn.md#prioritized) [`n_step_dqn`](dqn.md#n_step_dqn) [`c51`](dqn.md#c51) [`rainbow_lite`](dqn.md#rainbow_lite) |
| **[REINFORCE](reinforce.md)**<br>[`reinforce.py`](reinforce.py) · 4 variants<br><span class="atom-table__blurb">The policy gradient theorem, baselines and variance reduction.</span> | 1 | [`vanilla`](reinforce.md#vanilla) [`baseline`](reinforce.md#baseline) [`returns_normalized`](reinforce.md#returns_normalized) [`entropy_bonus`](reinforce.md#entropy_bonus) |
| **[Actor-critic](actor_critic.md)**<br>[`actor_critic.py`](actor_critic.py) · 5 variants<br><span class="atom-table__blurb">A2C and generalised advantage estimation.</span> | 1 | [`a2c`](actor_critic.md#a2c) [`a3c`](actor_critic.md#a3c) [`gae`](actor_critic.md#gae) [`td_ac`](actor_critic.md#td_ac) [`n_step_ac`](actor_critic.md#n_step_ac) |
| **[PPO](ppo.md)**<br>[`ppo.py`](ppo.py) · 5 variants<br><span class="atom-table__blurb">Clipped surrogate objective and the trust-region intuition.</span> | 1 | [`clip`](ppo.md#clip) [`kl_penalty`](ppo.md#kl_penalty) [`adaptive_kl`](ppo.md#adaptive_kl) [`recurrent_ppo`](ppo.md#recurrent_ppo) [`ppo_lagrangian`](ppo.md#ppo_lagrangian) |
| **[SAC](sac.md)**<br>[`sac.py`](sac.py) · 4 variants<br><span class="atom-table__blurb">Maximum-entropy RL with automatic temperature tuning.</span> | 1 | [`sac`](sac.md#sac) [`sac_discrete`](sac.md#sac_discrete) [`automatic_temperature`](sac.md#automatic_temperature) [`twin_q`](sac.md#twin_q) |
| **[Bandits](bandits.md)**<br>[`bandits.py`](bandits.py) · 7 variants<br><span class="atom-table__blurb">Exploration versus exploitation, from UCB to LinUCB.</span> | 1 | [`epsilon_greedy`](bandits.md#epsilon_greedy) [`ucb1`](bandits.md#ucb1) [`ucb_improved`](bandits.md#ucb_improved) [`thompson`](bandits.md#thompson) [`linucb`](bandits.md#linucb) [`exp3`](bandits.md#exp3) [`contextual`](bandits.md#contextual) |
| **[TRPO](trpo.md)**<br>[`trpo.py`](trpo.py) · 3 variants<br><span class="atom-table__blurb">Natural gradient, conjugate gradient and line search.</span> | 2 | [`trpo`](trpo.md#trpo) [`natural_pg`](trpo.md#natural_pg) [`line_search`](trpo.md#line_search) |
| **[DDPG](ddpg.md)**<br>[`ddpg.py`](ddpg.py) · 3 variants<br><span class="atom-table__blurb">Deterministic policy gradients with target smoothing.</span> | 2 | [`ddpg`](ddpg.md#ddpg) [`target_smoothing`](ddpg.md#target_smoothing) [`ou_noise`](ddpg.md#ou_noise) |
| **[TD3](td3.md)**<br>[`td3.py`](td3.py) · 4 variants<br><span class="atom-table__blurb">Twin critics and delayed policy updates.</span> | 2 | [`td3`](td3.md#td3) [`twin_critic`](td3.md#twin_critic) [`delayed_update`](td3.md#delayed_update) [`target_policy_smoothing`](td3.md#target_policy_smoothing) |
| **[Model-based RL](model_based.md)**<br>[`model_based.py`](model_based.py) · 4 variants<br><span class="atom-table__blurb">Dyna, learned dynamics and model-predictive control.</span> | 2 | [`dyna`](model_based.md#dyna) [`learned_model`](model_based.md#learned_model) [`mpc`](model_based.md#mpc) [`mopo`](model_based.md#mopo) |
| **[AlphaZero](alphazero.md)**<br>[`alphazero.py`](alphazero.py) · 4 variants<br><span class="atom-table__blurb">Monte Carlo tree search with policy/value networks and self-play.</span> | 2 | [`alphazero`](alphazero.md#alphazero) [`muzero`](alphazero.md#muzero) [`puct`](alphazero.md#puct) [`self_play`](alphazero.md#self_play) |
| **[Imitation learning](imitation.md)**<br>[`imitation.py`](imitation.py) · 4 variants<br><span class="atom-table__blurb">Behaviour cloning, DAgger and GAIL.</span> | 2 | [`behavior_cloning`](imitation.md#behavior_cloning) [`dagger`](imitation.md#dagger) [`gail`](imitation.md#gail) [`sqil`](imitation.md#sqil) |
| **[Reward modelling & DPO](reward_modeling.md)**<br>[`reward_modeling.py`](reward_modeling.py) · 7 variants<br><span class="atom-table__blurb">RLHF, preference models and direct preference optimisation.</span> | 2 | [`rlhf`](reward_modeling.md#rlhf) [`dpo`](reward_modeling.md#dpo) [`ipo`](reward_modeling.md#ipo) [`kto`](reward_modeling.md#kto) [`orpo`](reward_modeling.md#orpo) [`reward_model`](reward_modeling.md#reward_model) [`ppo_rlhf`](reward_modeling.md#ppo_rlhf) |
| **[Offline RL](offline_rl.md)**<br>[`offline_rl.py`](offline_rl.py) · 5 variants<br><span class="atom-table__blurb">CQL and IQL: learn without exploration.</span> | 3 | [`cql`](offline_rl.md#cql) [`iql`](offline_rl.md#iql) [`bcq`](offline_rl.md#bcq) [`td3_bc`](offline_rl.md#td3_bc) [`awac`](offline_rl.md#awac) |
| **[Exploration bonuses](exploration.md)**<br>[`exploration.py`](exploration.py) · 6 variants<br><span class="atom-table__blurb">Count-based, RND and curiosity-driven exploration.</span> | 3 | [`count_based`](exploration.md#count_based) [`rnd`](exploration.md#rnd) [`curiosity`](exploration.md#curiosity) [`icm`](exploration.md#icm) [`entropy_bonus`](exploration.md#entropy_bonus) [`noise`](exploration.md#noise) |
| **[Multi-agent RL](multi_agent.md)**<br>[`multi_agent.py`](multi_agent.py) · 4 variants<br><span class="atom-table__blurb">Self-play, MADDPG and value factorisation.</span> | 3 | [`self_play`](multi_agent.md#self_play) [`maddpg`](multi_agent.md#maddpg) [`qmix`](multi_agent.md#qmix) [`vdn`](multi_agent.md#vdn) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
