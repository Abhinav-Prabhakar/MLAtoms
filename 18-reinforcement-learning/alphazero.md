# AlphaZero — PUCT search, self-play training and a learned dynamics model

AlphaZero replaces the hand-written evaluation of a game-playing engine with
two learned networks: a policy head that proposes moves and a value head that
scores them. Self-play games are generated with Monte Carlo tree search (MCTS)
guided by the current networks; the search's visit distribution becomes the
policy target and the game outcome becomes the value target. This atom runs
that loop on tic-tac-toe, small enough that an exact minimax solver provides
ground truth for every claim the demo makes.

Four variants separate the ingredients. `puct` is search alone: PUCT selection
with uniform priors and random-playout leaf values, no networks at all. It
beats a random opponent 20W-0D-0L as X and 15W-5D-0L as O over 20 games each.
`self_play` is learning alone: games sampled from the raw policy head, trained
with outcome-weighted likelihood, no search anywhere; its policy head goes
19W-6D-5L against random over 30 games. `alphazero` combines them — 20 rounds
of 24 self-play games with 200-simulation searches produce 3,856 training
samples — and then draws exact minimax on both colours at 256 evaluation
simulations, with raw policy-head agreement of 0.845 against the exact optimal
move on 200 random positions. `muzero` swaps the true rules for a learned
dynamics model inside the tree: the model reproduces held-out boards exactly
(accuracy 1.000) and its model-based search agrees with the exact optimal move
on 80% of 100 sampled positions.

## Intuition

### Search improves the policy; the outcome trains the value

MCTS with even a weak value function plays better than the raw policy prior,
because it tries moves, evaluates the resulting positions, and concentrates
visits on the winners. Recording that visit distribution as a training target
distils the search back into the network — expert iteration. The value head
trains on final outcomes instead, which is slower and noisier, but it is what
lets later searches evaluate positions the tree does not reach.

### PUCT makes priors and visits trade off explicitly

The selection rule adds an exploration bonus proportional to the prior and to
the square root of the parent's visit count, discounted by the child's own
visits. A move the network likes is tried early; a move the network dismisses
is still retried as the parent's count grows, unless its backed-up value is
poor. The prior therefore shapes the search without ever overriding the
evidence the search itself accumulates.

### Self-play creates its own curriculum

Early networks are near-random, so early games are near-random and the value
head learns coarse outcome correlations. As play improves, the positions
visited concentrate on relevant lines — openings that survive get replayed
with better follow-ups. Temperature sampling in the first few moves keeps the
opening book diverse; greedy move choice afterwards focuses the data. There is
no external opponent and no dataset: the only ground truth is the rules and
the final result.

### A learned model can stand in for the rules

MuZero's contribution is that the tree does not need the true simulator. If a
dynamics network predicts the next board well enough, search inside the model
improves play almost as much as search inside the rules. This atom implements
a faithful-in-spirit simplification: the "latent state" is the board itself
(no learned representation), the dynamics network predicts the next board
planes plus a reward head, and it is trained once on random-play transitions
and then frozen while policy and value refine through model-based self-play.

## Variants

| Variant | Search | Networks | Model | Headline result |
|:--|:--|:--|:--|:--|
| `puct` | PUCT + playouts | none | true rules | unbeaten vs random, both colours |
| `self_play` | none | policy + value | true rules | 19W-6D-5L vs random (head only) |
| `alphazero` | PUCT + networks | policy + value | true rules | draws perfect play, both colours |
| `muzero` | PUCT + networks | policy + value | learned | 0.800 optimal-move agreement |

Shared settings: policy network 27→64→9, value network 27→32→1, dynamics
network 27→64→19 for `muzero`, Adam at $3\times10^{-3}$, $c_{\mathrm{puct}}=1.25$.
AlphaZero training uses 200 simulations per move; evaluation in the demo uses
256. The exact solver values the empty board at 0 (a draw under perfect play)
and rates the win-in-one test position at $+1$.

| Variant | Metric | Value |
|:--|--:|--:|
| `alphazero` | policy-head agreement (200 positions) | 0.845 |
| `muzero` | dynamics exact-board accuracy (held-out) | 1.000 |
| `muzero` | model-MCTS agreement (100 positions) | 0.800 |

## Derivation

### The PUCT selection rule

At a node with visit counts $N(s,a)$, backed-up values $Q(s,a)$ measured from
the perspective of the player who moved, and prior $P(s,a)$ from the policy
head, selection maximises

$$
\mathrm{argmax}_a\left[Q(s,a)+c_{\mathrm{puct}}\,P(s,a)\,
\frac{\sqrt{\sum_b N(s,b)}}{1+N(s,a)}\right].
\qquad (1)$$

The bonus decays as a move is visited and grows with the parent's total
visits, so every legal move is retried infinitely often in the limit while
promising moves are explored first. With a uniform prior and random-playout
values, (1) is the `puct` variant; with network priors and values it is the
AlphaZero search.

### Temperature targets

The training target at a visited state is the normalised visit distribution
tempered by $\tau$:

$$
\pi(a\mid s)\propto N(s,a)^{1/\tau},
\qquad (2)$$

with $\tau=1$ for the first four plies of each self-play game (sampling) and
$\tau\to0$ afterwards (the most-visited move). Early sampling keeps openings
varied; the greedy tail concentrates data on lines that matter.

### Policy and value losses

For a recorded state $s$ with search target $\pi(\cdot\mid s)$ and final
outcome $z\in\{-1,0,1\}$ from the mover's perspective, training minimises

$$
\mathcal{L}_{\mathrm{policy}}=-\sum_a\pi(a\mid s)\log p_\theta(a\mid s),
\qquad
\mathcal{L}_{\mathrm{value}}=(v_\phi(s)-z)^2.
\qquad (3)$$

Policy probabilities are masked to legal moves before the loss. In the
`self_play` variant there is no search target, so the policy loss becomes
outcome-weighted likelihood: weight $\tfrac12(z+1)\in\{0,\tfrac12,1\}$ on the
log-probability of each action actually played.

### The learned dynamics model

The `muzero` variant replaces the expansion rule with a network
$g_\phi$ mapping (board planes, action) to the next board planes and a reward:

$$
(\hat{s}',\hat{r})=g_\phi(s,a),
\qquad (4)$$

trained by regression on transitions from random games. Thresholding the two
board planes at 0.5 and overwriting the played cell with the mover's stone
decodes a legal child board. On held-out random play the decoded board matches
the true next board on every sampled transition (accuracy 1.000), because the
rule — place your stone on the chosen empty cell — is simple enough for a
one-hidden-layer network to represent exactly over this small state space.

## Code walkthrough

The file contains the tic-tac-toe rules, an exact negamax solver used only
for verification, the PUCT search, and the `AlphaZero` class with its four
variants.

### Selection scores

`_puct_scores` is (1) for a single node:

```python
    total = float(np.sum(counts))
    bonus = c_puct * np.asarray(priors) * np.sqrt(total) / (1.0 + np.asarray(counts))
    return np.asarray(q_values) + bonus
```

The demo checks it against a hand computation on two actions.

### Backing up values

Leaf values are negated at each ply as they travel to the root, because edge
values are stored from the mover's perspective:

```python
        mover_value = -value
        for parent, action in reversed(path):
            edge_n[parent][action] += 1
            edge_w[parent][action] += mover_value
            mover_value = -mover_value
```

An oracle-leaf test (exact values, uniform priors) concentrates 177 of 200
visits on the centre reply to a corner opening, which is the only drawing
move — the sign bookkeeping is verified against the solver, not assumed.

### Outcome targets

Self-play records each position with the mover's eventual outcome:

```python
        for past_board, target in records:
            player = _player_to_move(past_board)
            z = 0.0 if winner == 0 else (1.0 if winner == player else -1.0)
            samples.append((past_board, target, z))
```

Empirically these labels correlate $+0.54$ with the exact value of the
recorded position under an untrained network, confirming the perspective
convention before any training happens.

### Model-based expansion

The MuZero child decoder thresholds the predicted planes and forces the
played stone:

```python
        for index in range(9):
            if index == action:
                cells.append(mover)
            elif pred[index] >= 0.5 and pred[index] >= pred[9 + index]:
                cells.append(1)
            elif pred[9 + index] >= 0.5:
                cells.append(2)
            else:
                cells.append(0)
```

The forced stone guarantees the modelled board differs from its parent in
exactly the intended cell even when the network's planes are noisy.

## Complexity

Let $S$ be the simulations per move and $G$ the self-play games per round.

| Operation | Time | Memory |
|:--|:--|:--|
| One MCTS simulation | $O(\text{depth})$ selection + 1 leaf eval | $O(S)$ nodes |
| One move (search) | $O(S)$ leaf evals | $O(S)$ |
| Self-play round | $O(G\cdot H\cdot S)$ evals, $H$ = moves/game | replay $O(GH)$ |
| Network training | $O(\text{steps}\cdot B\cdot h)$ per net | $O(h^2)$ |
| Exact solver (demo only) | $O(3^9)$ states, memoised | $O(3^9)$ |

Training dominates: the AlphaZero fit (20 rounds × 24 games × 200 simulations)
takes most of the demo's 32 seconds, because every leaf evaluation is an
individual small forward pass. Batching leaf evaluations across simulations
(the virtual-loss trick) is how production implementations avoid this; here
clarity wins over speed.

## Failure modes

1. **The bootstrapping trap.** Early value estimates are outcomes under weak
   play, not true values, and they can rank a drawn position above a won one.
   With only 48 training simulations this atom's value head rated the losing
   corner reply above the drawing centre reply, and search amplified the
   error into a confident policy (0.82 on the losing move). Raising training
   search to 200 simulations broke the trap: the centre reply reached 0.78
   prior probability and the value ranking corrected. Search strength during
   training is not a detail; it is what makes the improvement operator improve
   anything.

2. **Policy-only play is much weaker.** The `self_play` head loses 5 of 30
   games to a uniformly random opponent. Outcome-weighted cloning has no
   lookahead to correct systematic mistakes; the search at act time is worth
   roughly the gap between 19W-6D-5L and never losing to perfect play.

3. **Search-only play has a playout ceiling.** `puct` never loses to random in
   the demo, but random playouts misjudge sharp positions: a forced win two
   moves deep looks average until a playout happens to find it. The learned
   value head exists precisely to evaluate unexplored leaves.

4. **No root noise.** Real AlphaZero adds Dirichlet noise to the root prior in
   self-play to force exploration of openings the current net dismisses.
   Temperature sampling covers this partially here; a position the policy
   rates near zero after ply four may never be sampled again.

5. **The MuZero simplification.** The representation is the board itself, so
   nothing is learned about abstraction, and the dynamics network is trained
   once on random play and frozen. Against a strong opponent the model would
   face positions random play never reaches; its 1.000 held-out accuracy is
   measured on the distribution it trained on. The reward head is auxiliary —
   modelled terminal boards are scored by the true terminal rule on the
   decoded board.

6. **Deterministic tie-breaking.** At zero visits all PUCT scores are zero
   and the lowest-indexed action is chosen first. In larger games this biases
   early sims; random tie-breaking or prior-ordered selection is the usual fix.

7. **Shared-trunk interference is avoided by construction.** Separate policy
   and value networks cannot trade off representation quality, at double the
   parameters and compute. Production AlphaZero shares a trunk; the failure
   mode that creates (value gradients distorting policy features) is real but
   out of scope here.

8. **Tic-tac-toe is too small to stress anything.** Every interesting quantity
   saturates: exact-board dynamics accuracy 1.000, draws on both colours. The
   numbers verify mechanisms — selection, backup signs, outcome labels,
   model decoding — rather than scaling behaviour.

## Applications

AlphaZero-style search-plus-learning is the template for game engines (chess,
shogi, Go), for planning in robotics where a learned model replaces the true
simulator (the MuZero pattern), and increasingly for reasoning systems that
search over candidate solutions with a learned prior and verifier — the same
policy-improvement loop with tokens instead of moves. The PUCT rule appears
wherever a prior's proposals must be balanced against accumulating evidence
under a visit budget. The separation exercised here — search as an improvement
operator, networks as its distillation — is the part that transfers: any
system that trains a fast model on the outputs of a slow search is running
expert iteration, whether or not it plays games.

## References

- Silver, Huang, Maddison et al. (2016), *Mastering the Game of Go with Deep
  Neural Networks and Tree Search*. The policy/value + MCTS combination.
- Silver, Hubert, Schrittwieser et al. (2018), *A General Reinforcement
  Learning Algorithm that Masters Chess, Shogi, and Go through Self-Play*.
  AlphaZero: one algorithm, self-play only.
- Schrittwieser, Antonoglou, Hubert et al. (2020), *Mastering Atari, Go,
  Chess and Shogi by Planning with a Learned Model*. MuZero and the learned
  dynamics model.
- Kocsis and Szepesvári (2006), *Bandit Based Monte-Carlo Planning*. UCB
  selection in trees, the ancestor of PUCT.
- Rosin (2011), *Multi-Armed Bandits with Episode Context*. The PUCT rule.
- Coulom (2006), *Efficient Selectivity and Backup Operators in Monte-Carlo
  Tree Search*. Playout values and backup design.
- Anthony, Tian and Barber (2017), *Thinking Fast and Slow with Deep Learning
  and Tree Search*. Expert iteration as the training principle.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
  Monte Carlo tree search in textbook form.
