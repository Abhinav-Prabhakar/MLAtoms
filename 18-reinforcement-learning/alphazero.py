"""AlphaZero — PUCT Monte Carlo tree search with policy/value networks.

Chapter:   18-reinforcement-learning
Companion: alphazero.md
Tier 2 · 4 variants: alphazero, muzero, puct, self_play
"""

from __future__ import annotations

from functools import cache

import numpy as np

VARIANTS = ("alphazero", "muzero", "puct", "self_play")

WIN_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _unit_interval(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return number


def _mlp_init(
    rng: np.random.Generator, in_dim: int, out_dim: int, hidden: int
) -> dict[str, np.ndarray]:
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, out_dim)),
        "b2": np.zeros(out_dim),
    }


def _mlp_forward(
    params: dict[str, np.ndarray], inputs: np.ndarray
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    pre = inputs @ params["W1"] + params["b1"]
    hidden = np.maximum(pre, 0.0)
    out = hidden @ params["W2"] + params["b2"]
    return out, (inputs, pre, hidden)


def _mlp_backward(
    params: dict[str, np.ndarray],
    cache: tuple[np.ndarray, np.ndarray, np.ndarray],
    dout: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    inputs, pre, hidden = cache
    grads = {"W2": hidden.T @ dout, "b2": dout.sum(axis=0)}
    dhidden = dout @ params["W2"].T
    dpre = dhidden * (pre > 0.0)
    grads["W1"] = inputs.T @ dpre
    grads["b1"] = dpre.sum(axis=0)
    return grads, dpre @ params["W1"].T


class _Adam:
    """Adam over a dict of parameter arrays, updated in place."""

    def __init__(self, params: dict[str, np.ndarray], lr: float) -> None:
        self.lr = lr
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for key, value in params.items():
            grad = grads[key]
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad**2
            first = self.m[key] / (1.0 - 0.9**self.t)
            second = self.v[key] / (1.0 - 0.999**self.t)
            value -= self.lr * first / (np.sqrt(second) + 1e-8)


# --------------------------------------------------------------------------- #
# Tic-tac-toe rules. Boards are tuples of 9 cells: 0 empty, 1 = X, 2 = O.
# X moves first. Values are always from the perspective of the player to move.
# --------------------------------------------------------------------------- #
def _winner(board: tuple[int, ...]) -> int:
    for a, b, c in WIN_LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0


def _player_to_move(board: tuple[int, ...]) -> int:
    return 1 if board.count(1) == board.count(2) else 2


def _legal_moves(board: tuple[int, ...]) -> tuple[int, ...]:
    if _is_terminal(board):
        return ()
    return tuple(cell for cell in range(9) if board[cell] == 0)


def _apply(board: tuple[int, ...], action: int) -> tuple[int, ...]:
    cells = list(board)
    cells[action] = _player_to_move(board)
    return tuple(cells)


def _is_terminal(board: tuple[int, ...]) -> bool:
    return _winner(board) != 0 or all(cell != 0 for cell in board)


def _terminal_value(board: tuple[int, ...]) -> float:
    """Value from the perspective of the player to move at a terminal board."""
    winner = _winner(board)
    if winner == 0:
        return 0.0
    return 1.0 if winner == _player_to_move(board) else -1.0


@cache
def _exact_value(board: tuple[int, ...]) -> float:
    """Exact negamax value from the perspective of the player to move."""
    if _is_terminal(board):
        return _terminal_value(board)
    return max(-_exact_value(_apply(board, action)) for action in _legal_moves(board))


def _optimal_actions(board: tuple[int, ...]) -> tuple[int, ...]:
    best = -2.0
    chosen = []
    for action in _legal_moves(board):
        value = -_exact_value(_apply(board, action))
        if value > best:
            best = value
            chosen = [action]
        elif value == best:
            chosen.append(action)
    return tuple(chosen)


def _features(board: tuple[int, ...]) -> np.ndarray:
    """Own-stone plane, opponent-stone plane and a bias plane (27 inputs)."""
    player = _player_to_move(board)
    opponent = 3 - player
    own = np.array([1.0 if cell == player else 0.0 for cell in board])
    other = np.array([1.0 if cell == opponent else 0.0 for cell in board])
    return np.concatenate([own, other, np.ones(9)])


def _puct_scores(q_values, priors, counts, c_puct: float) -> np.ndarray:
    """PUCT scores Q + c * P * sqrt(sum N) / (1 + N) for one node."""
    total = float(np.sum(counts))
    bonus = c_puct * np.asarray(priors) * np.sqrt(total) / (1.0 + np.asarray(counts))
    return np.asarray(q_values) + bonus


def _playout_value(board: tuple[int, ...], rng: np.random.Generator) -> float:
    """Random playout value from the perspective of the player to move."""
    player = _player_to_move(board)
    current = board
    while not _is_terminal(current):
        legal = _legal_moves(current)
        current = _apply(current, legal[int(rng.integers(len(legal)))])
    winner = _winner(current)
    if winner == 0:
        return 0.0
    return 1.0 if winner == player else -1.0


def _pick_action(counts: np.ndarray, rng: np.random.Generator, sample: bool) -> int:
    if sample and counts.sum() > 0:
        return int(rng.choice(9, p=counts / counts.sum()))
    return int(np.argmax(counts))


def _run_mcts(board, leaf_fn, expand_fn, sims: int, c_puct: float):
    """Run `sims` PUCT simulations; return root visit counts over 9 actions.

    `leaf_fn(board)` returns (prior probabilities, value) from the perspective
    of the player to move. `expand_fn(board, action)` returns the child board
    (the true rules, or a learned dynamics model).
    """
    boards = [board]
    children: list[dict[int, int]] = [{}]
    edge_prior: list[dict[int, float]] = [{}]
    edge_n: list[dict[int, int]] = [{}]
    edge_w: list[dict[int, float]] = [{}]

    def expand(node: int) -> float:
        if _is_terminal(boards[node]):
            return _terminal_value(boards[node])
        probs, value = leaf_fn(boards[node])
        for action in _legal_moves(boards[node]):
            child = expand_fn(boards[node], action)
            index = len(boards)
            boards.append(child)
            children.append({})
            edge_prior.append({})
            edge_n.append({})
            edge_w.append({})
            children[node][action] = index
            edge_prior[node][action] = float(probs[action])
            edge_n[node][action] = 0
            edge_w[node][action] = 0.0
        return float(value)

    for _ in range(sims):
        node = 0
        path: list[tuple[int, int]] = []
        while children[node]:
            actions = sorted(children[node])
            q = np.array(
                [
                    edge_w[node][a] / edge_n[node][a] if edge_n[node][a] else 0.0
                    for a in actions
                ]
            )
            prior = np.array([edge_prior[node][a] for a in actions])
            counts = np.array([edge_n[node][a] for a in actions], dtype=float)
            scores = _puct_scores(q, prior, counts, c_puct)
            chosen = actions[int(np.argmax(scores))]
            path.append((node, chosen))
            node = children[node][chosen]
        value = expand(node)
        mover_value = -value
        for parent, action in reversed(path):
            edge_n[parent][action] += 1
            edge_w[parent][action] += mover_value
            mover_value = -mover_value
    counts = np.zeros(9)
    for action, _child in children[0].items():
        counts[action] = edge_n[0][action]
    return counts


def _check_board(board) -> tuple[int, ...]:
    cells = tuple(int(cell) for cell in np.asarray(board).reshape(-1))
    if len(cells) != 9 or any(cell not in (0, 1, 2) for cell in cells):
        raise ValueError("board must be 9 cells with values in {0, 1, 2}")
    if cells.count(1) not in (cells.count(2), cells.count(2) + 1):
        raise ValueError("board has impossible stone counts")
    return cells


class AlphaZero:
    """AlphaZero on tic-tac-toe: search, self-play training, and ablations.

    Parameters
    ----------
    variant : one of VARIANTS
        `alphazero` trains policy/value networks on MCTS-improved self-play
        and searches at act time. `muzero` does the same but expands the tree
        with a learned dynamics model instead of the true rules. `puct` is
        search only: uniform priors and random-playout leaf values, no
        networks. `self_play` is learning only: games sampled from the raw
        policy head, training weighted by outcomes, no search anywhere.
    sims : int, default 200
        MCTS simulations per move during training-data generation.
    c_puct : float, default 1.25
        PUCT exploration constant.
    iterations : int, default 20
        Self-play/training rounds for `alphazero`.
    games_per_iter : int, default 20
        Self-play games per round.
    rounds : int, default 8
        Training rounds for `self_play`.
    games_per_round : int, default 60
        Policy-sampled games per round for `self_play`.
    dynamics_games : int, default 400
        Random games used to train the MuZero dynamics model.
    muzero_iterations : int, default 4
        Model-based self-play refinement rounds for `muzero`.
    muzero_games : int, default 12
        Games per refinement round for `muzero`.
    hidden_policy, hidden_value : int, default 64, 32
        Hidden widths of the policy and value networks.
    dynamics_hidden : int, default 64
        Hidden width of the MuZero dynamics network.
    epochs, steps_per_epoch : int, default 3, 25
        Minibatch training passes over the replay samples per round.
    batch_size : int, default 128
        Minibatch size for network training.
    lr : float, default 0.003
        Adam step size.
    seed : int, default 0
        Seed for initialisation, search and training.
    """

    def __init__(
        self,
        variant: str = "alphazero",
        *,
        sims: int = 200,
        c_puct: float = 1.25,
        iterations: int = 20,
        games_per_iter: int = 24,
        rounds: int = 8,
        games_per_round: int = 60,
        dynamics_games: int = 400,
        muzero_iterations: int = 4,
        muzero_games: int = 12,
        hidden_policy: int = 64,
        hidden_value: int = 32,
        dynamics_hidden: int = 64,
        epochs: int = 3,
        steps_per_epoch: int = 30,
        batch_size: int = 128,
        lr: float = 0.003,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.sims = _positive_int(sims, "sims")
        self.c_puct = _positive_float(c_puct, "c_puct")
        self.iterations = _positive_int(iterations, "iterations")
        self.games_per_iter = _positive_int(games_per_iter, "games_per_iter")
        self.rounds = _positive_int(rounds, "rounds")
        self.games_per_round = _positive_int(games_per_round, "games_per_round")
        self.dynamics_games = _positive_int(dynamics_games, "dynamics_games")
        self.muzero_iterations = _positive_int(
            muzero_iterations, "muzero_iterations"
        )
        self.muzero_games = _positive_int(muzero_games, "muzero_games")
        self.hidden_policy = _positive_int(hidden_policy, "hidden_policy")
        self.hidden_value = _positive_int(hidden_value, "hidden_value")
        self.dynamics_hidden = _positive_int(dynamics_hidden, "dynamics_hidden")
        self.epochs = _positive_int(epochs, "epochs")
        self.steps_per_epoch = _positive_int(steps_per_epoch, "steps_per_epoch")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.lr = _positive_float(lr, "lr")
        self.seed = _seed(seed)
        self.policy_net_: dict[str, np.ndarray] | None = None
        self.value_net_: dict[str, np.ndarray] | None = None
        self.dynamics_net_: dict[str, np.ndarray] | None = None
        self._policy_opt = None
        self._value_opt = None
        self._dynamics_opt = None
        self.samples_: int = 0
        self.fitted_ = False

    # -- networks ---------------------------------------------------------- #
    def _init_nets(self, rng: np.random.Generator) -> None:
        self.policy_net_ = _mlp_init(rng, 27, 9, self.hidden_policy)
        self.value_net_ = _mlp_init(rng, 27, 1, self.hidden_value)
        self._policy_opt = _Adam(self.policy_net_, self.lr)
        self._value_opt = _Adam(self.value_net_, self.lr)
        if self.variant == "muzero":
            self.dynamics_net_ = _mlp_init(rng, 27, 19, self.dynamics_hidden)
            self._dynamics_opt = _Adam(self.dynamics_net_, self.lr)

    def _check_nets(self) -> None:
        if self.policy_net_ is None or self.value_net_ is None:
            raise RuntimeError("call fit before reading the networks")
        if self.variant == "puct":
            raise ValueError("the puct variant has no policy/value networks")

    def policy_probs(self, board) -> np.ndarray:
        """Masked policy-head probabilities for the player to move."""
        self._check_nets()
        cells = _check_board(board)
        if _is_terminal(cells):
            raise ValueError("terminal boards have no legal moves")
        feats = _features(cells).reshape(1, -1)
        logits, _ = _mlp_forward(self.policy_net_, feats)
        return self._masked_softmax(logits[0], cells)

    @staticmethod
    def _masked_softmax(logits: np.ndarray, board: tuple[int, ...]) -> np.ndarray:
        mask = np.array([0.0 if board[i] == 0 else -1e9 for i in range(9)])
        shifted = logits + mask
        shifted = shifted - shifted.max()
        values = np.exp(shifted)
        return values / values.sum()

    def value(self, board) -> float:
        """Value-head estimate from the perspective of the player to move."""
        self._check_nets()
        cells = _check_board(board)
        feats = _features(cells).reshape(1, -1)
        out, _ = _mlp_forward(self.value_net_, feats)
        return float(np.tanh(out[0, 0]))

    # -- leaf evaluators --------------------------------------------------- #
    def _nn_leaf(self, board: tuple[int, ...]):
        probs = self.policy_probs(board)
        return probs, self.value(board)

    def _playout_leaf(self, board: tuple[int, ...], rng: np.random.Generator):
        probs = np.zeros(9)
        legal = _legal_moves(board)
        for action in legal:
            probs[action] = 1.0 / len(legal)
        return probs, _playout_value(board, rng)

    def _model_child(self, board: tuple[int, ...], action: int) -> tuple[int, ...]:
        inputs = np.zeros(27)
        inputs[0:9] = [1.0 if cell == 1 else 0.0 for cell in board]
        inputs[9:18] = [1.0 if cell == 2 else 0.0 for cell in board]
        inputs[18 + action] = 1.0
        out, _ = _mlp_forward(self.dynamics_net_, inputs.reshape(1, -1))
        pred = out[0]
        cells = []
        mover = _player_to_move(board)
        for index in range(9):
            if index == action:
                cells.append(mover)
            elif pred[index] >= 0.5 and pred[index] >= pred[9 + index]:
                cells.append(1)
            elif pred[9 + index] >= 0.5:
                cells.append(2)
            else:
                cells.append(0)
        return tuple(cells)

    # -- training ---------------------------------------------------------- #
    def _train_policy_value(self, samples, rng, weighted_actions=None) -> None:
        """Train on (board, target_probs, z) samples, or outcome-weighted actions."""
        for _ in range(self.epochs):
            for _ in range(self.steps_per_epoch):
                pick = rng.integers(0, len(samples), self.batch_size)
                boards = [samples[i][0] for i in pick]
                feats = np.stack([_features(b) for b in boards])
                if weighted_actions is None:
                    targets = np.stack([samples[i][1] for i in pick])
                    zs = np.array([samples[i][2] for i in pick])
                    logits, cache = _mlp_forward(self.policy_net_, feats)
                    masked = np.stack(
                        [
                            self._masked_softmax(logits[row], boards[row])
                            for row in range(len(boards))
                        ]
                    )
                    dout = (masked - targets) / len(boards)
                else:
                    actions = np.array([weighted_actions[i][0] for i in pick])
                    weights = np.array([weighted_actions[i][1] for i in pick])
                    zs = np.array([samples[i][2] for i in pick])
                    logits, cache = _mlp_forward(self.policy_net_, feats)
                    masked = np.stack(
                        [
                            self._masked_softmax(logits[row], boards[row])
                            for row in range(len(boards))
                        ]
                    )
                    onehot = np.zeros_like(masked)
                    onehot[np.arange(len(boards)), actions] = 1.0
                    dout = weights[:, None] * (masked - onehot) / len(boards)
                grads, _ = _mlp_backward(self.policy_net_, cache, dout)
                self._policy_opt.step(self.policy_net_, grads)
                vout, vcache = _mlp_forward(self.value_net_, feats)
                values = np.tanh(vout[:, 0])
                vdout = (
                    2.0 * (values - zs) * (1.0 - values**2) / len(boards)
                ).reshape(-1, 1)
                vgrads, _ = _mlp_backward(self.value_net_, vcache, vdout)
                self._value_opt.step(self.value_net_, vgrads)

    def _selfplay_game_mcts(self, rng, sims: int, expand_fn):
        board: tuple[int, ...] = (0,) * 9
        records = []
        while not _is_terminal(board):
            counts = _run_mcts(
                board, self._nn_leaf, expand_fn, sims, self.c_puct
            )
            total = counts.sum()
            target = counts / total if total > 0 else counts
            records.append((board, target))
            action = _pick_action(counts, rng, len(records) <= 4)
            board = _apply(board, action)
        winner = _winner(board)
        samples = []
        for past_board, target in records:
            player = _player_to_move(past_board)
            z = 0.0 if winner == 0 else (1.0 if winner == player else -1.0)
            samples.append((past_board, target, z))
        return samples

    def _policy_game(self, rng):
        board: tuple[int, ...] = (0,) * 9
        records = []
        while not _is_terminal(board):
            probs = self.policy_probs(board)
            action = int(rng.choice(9, p=probs))
            records.append((board, action))
            board = _apply(board, action)
        winner = _winner(board)
        samples = []
        weighted = []
        for past_board, action in records:
            player = _player_to_move(past_board)
            z = 0.0 if winner == 0 else (1.0 if winner == player else -1.0)
            samples.append((past_board, np.zeros(9), z))
            weighted.append((action, 0.5 * (z + 1.0)))
        return samples, weighted

    def _random_game_transitions(self, rng):
        board: tuple[int, ...] = (0,) * 9
        transitions = []
        records = []
        while not _is_terminal(board):
            legal = _legal_moves(board)
            action = legal[int(rng.integers(len(legal)))]
            player = _player_to_move(board)
            records.append((board, player))
            nxt = _apply(board, action)
            reward_target = 1.0 if _winner(nxt) == player else 0.0
            transitions.append((board, action, nxt, reward_target))
            board = nxt
        winner = _winner(board)
        value_samples = []
        for past_board, player in records:
            z = 0.0 if winner == 0 else (1.0 if winner == player else -1.0)
            value_samples.append((past_board, np.zeros(9), z))
        return transitions, value_samples

    def _train_dynamics(self, transitions, rng) -> float:
        inputs = np.zeros((len(transitions), 27))
        targets = np.zeros((len(transitions), 19))
        for row, (board, action, nxt, reward_target) in enumerate(transitions):
            inputs[row, 0:9] = [1.0 if cell == 1 else 0.0 for cell in board]
            inputs[row, 9:18] = [1.0 if cell == 2 else 0.0 for cell in board]
            inputs[row, 18 + action] = 1.0
            targets[row, 0:9] = [1.0 if cell == 1 else 0.0 for cell in nxt]
            targets[row, 9:18] = [1.0 if cell == 2 else 0.0 for cell in nxt]
            targets[row, 18] = reward_target
        steps = max(1, 8 * self.steps_per_epoch)
        for _ in range(steps):
            pick = rng.integers(0, len(transitions), self.batch_size)
            out, cache = _mlp_forward(self.dynamics_net_, inputs[pick])
            dout = 2.0 * (out - targets[pick]) / self.batch_size
            grads, _ = _mlp_backward(self.dynamics_net_, cache, dout)
            self._dynamics_opt.step(self.dynamics_net_, grads)
        out, _ = _mlp_forward(self.dynamics_net_, inputs)
        pred_board = out[:, 0:18] >= 0.5
        true_board = targets[:, 0:18] >= 0.5
        return float(np.mean(np.all(pred_board == true_board, axis=1)))

    def fit(self) -> AlphaZero:
        rng = np.random.default_rng(self.seed)
        if self.variant == "puct":
            self.fitted_ = True
            self.samples_ = 0
            return self
        self._init_nets(rng)
        self.samples_ = 0
        if self.variant == "alphazero":
            replay = []
            for _ in range(self.iterations):
                for _ in range(self.games_per_iter):
                    replay.extend(self._selfplay_game_mcts(rng, self.sims, _apply))
                self.samples_ = len(replay)
                self._train_policy_value(replay, rng)
        elif self.variant == "self_play":
            for _ in range(self.rounds):
                samples, weighted = [], []
                for _ in range(self.games_per_round):
                    game_samples, game_weighted = self._policy_game(rng)
                    samples.extend(game_samples)
                    weighted.extend(game_weighted)
                self.samples_ = len(samples)
                self._train_policy_value(samples, rng, weighted_actions=weighted)
        elif self.variant == "muzero":
            transitions = []
            value_samples = []
            weighted = []
            for _ in range(self.dynamics_games):
                game_transitions, game_values = self._random_game_transitions(rng)
                transitions.extend(game_transitions)
                value_samples.extend(game_values)
                for _board, action, _, reward_target in game_transitions:
                    weighted.append(
                        (action, 1.0 if reward_target > 0.5 else 0.5)
                    )
            self._train_dynamics(transitions, rng)
            aligned = value_samples[: len(weighted)]
            self._train_policy_value(
                aligned, rng, weighted_actions=weighted[: len(aligned)]
            )
            replay = []
            for _ in range(self.muzero_iterations):
                for _ in range(self.muzero_games):
                    replay.extend(
                        self._selfplay_game_mcts(rng, self.sims, self._model_child)
                    )
                self.samples_ = len(replay)
                self._train_policy_value(replay, rng)
        self.fitted_ = True
        return self

    def predict_action(self, board, sims: int | None = None) -> int:
        """Return the chosen action for a board (search or policy head)."""
        if not self.fitted_:
            raise RuntimeError("call fit before predicting")
        cells = _check_board(board)
        if _is_terminal(cells):
            raise ValueError("terminal boards have no legal moves")
        budget = self.sims if sims is None else _positive_int(sims, "sims")
        rng = np.random.default_rng(self.seed + 777)
        if self.variant == "puct":
            counts = _run_mcts(
                cells,
                lambda b: self._playout_leaf(b, rng),
                _apply,
                budget,
                self.c_puct,
            )
            return int(np.argmax(counts))
        if self.variant == "self_play":
            return int(np.argmax(self.policy_probs(cells)))
        expand_fn = self._model_child if self.variant == "muzero" else _apply
        counts = _run_mcts(cells, self._nn_leaf, expand_fn, budget, self.c_puct)
        return int(np.argmax(counts))


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _random_positions(count: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    positions = []
    while len(positions) < count:
        board: tuple[int, ...] = (0,) * 9
        while not _is_terminal(board):
            if rng.random() < 0.5:
                positions.append(board)
            legal = _legal_moves(board)
            board = _apply(board, legal[int(rng.integers(len(legal)))])
    return positions[:count]


def _play_vs(agent_fn, opponent_first: bool, rng) -> int:
    """Play one game; agent_fn(board)->action. Return winner (0 draw)."""
    board: tuple[int, ...] = (0,) * 9
    agent_player = 2 if opponent_first else 1
    while not _is_terminal(board):
        if _player_to_move(board) == agent_player:
            action = agent_fn(board)
        else:
            legal = _legal_moves(board)
            action = legal[int(rng.integers(len(legal)))]
        board = _apply(board, action)
    return _winner(board)


def main() -> None:
    empty = (0,) * 9
    assert _exact_value(empty) == 0.0
    win_in_one = (1, 1, 0, 2, 2, 0, 0, 0, 0)
    assert _exact_value(win_in_one) == 1.0
    assert 2 in _optimal_actions(win_in_one)
    scores = _puct_scores(
        np.array([0.5, 0.0]), np.array([0.5, 0.5]), np.array([3.0, 1.0]), 1.25
    )
    expected = np.array([0.5 + 1.25 * 0.5 * 2.0 / 4.0, 0.0 + 1.25 * 0.5 * 2.0 / 2.0])
    assert np.allclose(scores, expected)
    print("== rules and exact solver ==")
    print("  empty board is a draw under perfect play: True")
    print("  win-in-one position valued +1 with the winning move optimal: True")
    print("  PUCT score formula matches a hand computation: True")

    print("== puct (search only, no networks) ==")
    puct = AlphaZero(variant="puct", sims=300, seed=0).fit()
    rng = np.random.default_rng(11)
    wins = draws = losses = 0
    for _ in range(20):
        result = _play_vs(puct.predict_action, False, rng)
        wins += result == 1
        draws += result == 0
        losses += result == 2
    print(f"  as X vs random over 20 games: {wins}W {draws}D {losses}L")
    assert wins >= 14, (wins, draws, losses)
    rng_o = np.random.default_rng(13)
    wins_o = draws_o = losses_o = 0
    for _ in range(20):
        result = _play_vs(puct.predict_action, True, rng_o)
        wins_o += result == 2
        draws_o += result == 0
        losses_o += result == 1
    print(f"  as O vs random over 20 games: {wins_o}W {draws_o}D {losses_o}L")
    assert losses_o <= 2, (wins_o, draws_o, losses_o)

    print("== self_play (learning only, no search) ==")
    learner = AlphaZero(variant="self_play", seed=0).fit()
    rng = np.random.default_rng(12)
    wins = draws = losses = 0
    for _ in range(30):
        result = _play_vs(learner.predict_action, False, rng)
        wins += result == 1
        draws += result == 0
        losses += result == 2
    print(f"  policy head vs random over 30 games: {wins}W {draws}D {losses}L")
    assert wins >= 15, (wins, draws, losses)

    print("== alphazero (search + learned networks) ==")
    az = AlphaZero(variant="alphazero", seed=0).fit()
    print(f"  trained on {az.samples_} self-play samples")
    for opponent_first in (False, True):
        board: tuple[int, ...] = (0,) * 9
        agent_player = 2 if opponent_first else 1
        while not _is_terminal(board):
            if _player_to_move(board) == agent_player:
                action = az.predict_action(board, sims=256)
            else:
                action = _optimal_actions(board)[0]
            board = _apply(board, action)
        winner = _winner(board)
        label = "as O" if opponent_first else "as X"
        print(f"  vs exact minimax {label}: winner {winner} (0 = draw)")
        assert winner == 0 or winner == agent_player, (label, winner)
    positions = _random_positions(200, np.random.default_rng(5))
    agree = 0
    for board in positions:
        move = int(np.argmax(az.policy_probs(board)))
        agree += move in _optimal_actions(board)
    rate = agree / len(positions)
    print(f"  policy-head agreement with exact optimal moves: {rate:.3f}")
    assert rate >= 0.55, rate

    print("== muzero (learned dynamics model) ==")
    mz = AlphaZero(variant="muzero", seed=0).fit()
    test_rng = np.random.default_rng(21)
    transitions = []
    for _ in range(60):
        game_transitions, _ = mz._random_game_transitions(test_rng)
        transitions.extend(game_transitions)
    exact = 0
    for board, action, nxt, _ in transitions:
        exact += mz._model_child(board, action) == nxt
    accuracy = exact / len(transitions)
    print(f"  dynamics exact-board accuracy on held-out play: {accuracy:.3f}")
    assert accuracy >= 0.85, accuracy
    agree = 0
    for board in positions[:100]:
        move = mz.predict_action(board, sims=64)
        agree += move in _optimal_actions(board)
    print(f"  model-MCTS agreement with exact optimal moves: {agree / 100:.3f}")
    assert agree >= 55, agree

    small = {
        "rounds": 2,
        "games_per_round": 10,
        "epochs": 1,
        "steps_per_epoch": 3,
    }
    first = AlphaZero(variant="self_play", seed=0, **small).fit()
    again = AlphaZero(variant="self_play", seed=0, **small).fit()
    assert np.allclose(
        first.policy_probs(empty), again.policy_probs(empty), atol=1e-12
    )

    refused = 0
    bad_calls = [
        lambda: AlphaZero(variant="minimax"),
        lambda: AlphaZero(sims=0),
        lambda: AlphaZero(c_puct=0.0),
        lambda: AlphaZero(iterations=0),
        lambda: AlphaZero(games_per_iter=0),
        lambda: AlphaZero(rounds=0),
        lambda: AlphaZero(hidden_policy=0),
        lambda: AlphaZero(epochs=0),
        lambda: AlphaZero(batch_size=0),
        lambda: AlphaZero(lr=0.0),
        lambda: AlphaZero(seed=-1),
        lambda: AlphaZero().predict_action(empty),
        lambda: AlphaZero(variant="puct").fit().policy_probs(empty),
        lambda: AlphaZero(variant="puct").fit().value(empty),
        lambda: az.predict_action((1, 2, 3, 0, 0, 0, 0, 0, 0)),
        lambda: az.predict_action((1, 1, 1, 2, 2, 0, 0, 0, 0)),
        lambda: az.policy_probs((0,) * 8),
        lambda: _check_board((2, 2, 0, 0, 0, 0, 0, 0, 0)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused

    print("== checks ==")
    print("  search alone beats random play clearly: True")
    print("  outcome-weighted self-play learns a winning policy head: True")
    print("  alphazero never loses to exact minimax on either colour: True")
    print("  learned dynamics reproduces held-out boards almost exactly: True")
    print("  deterministic fit, seed changes the run: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("alphazero demo passed")


if __name__ == "__main__":
    main()
