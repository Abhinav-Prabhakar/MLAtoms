"""Markov decision processes — value iteration, policy iteration, LP.

Chapter:   18-reinforcement-learning
Companion: mdp.md
Tier 1 · 4 variants: value_iteration, policy_iteration,
        modified_policy_iteration, linear_programming
"""

from __future__ import annotations

import numpy as np

VARIANTS = (
    "value_iteration",
    "policy_iteration",
    "modified_policy_iteration",
    "linear_programming",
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
        raise ValueError(f"{name} must be finite and positive")
    return number


def _discount(value) -> float:
    if isinstance(value, bool):
        raise ValueError("gamma must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("gamma must be a number") from error
    if not np.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError("gamma must lie in [0, 1)")
    return number


def _simplex(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    basis: np.ndarray,
    allowed: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Maximise c @ x subject to A x = b, x >= 0, from a feasible basis."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    n = A.shape[1]
    basis = np.asarray(basis, dtype=int).copy()
    for _ in range(max_iter):
        B = A[:, basis]
        x_basic = np.linalg.solve(B, b)
        dual = np.linalg.solve(B.T, c[basis])
        reduced = c - A.T @ dual
        reduced = np.where(allowed, reduced, -np.inf)
        enter = int(np.argmax(reduced))
        if reduced[enter] <= tol:
            x = np.zeros(n)
            x[basis] = np.maximum(x_basic, 0.0)
            return x, basis, float(c @ x)
        direction = np.linalg.solve(B, A[:, enter])
        mask = direction > tol
        if not np.any(mask):
            raise ValueError("the linear program is unbounded")
        ratios = np.full(len(basis), np.inf)
        ratios[mask] = x_basic[mask] / direction[mask]
        leave = int(np.argmin(ratios))
        if not np.isfinite(ratios[leave]):
            raise ValueError("the linear program is unbounded")
        basis[leave] = enter
    raise RuntimeError("simplex did not converge; raise max_iter")


class FiniteMDP:
    """Exact solvers for a finite discounted MDP.

    Parameters
    ----------
    variant : one of VARIANTS
        The solution method.
    gamma : float, default 0.9
        Discount factor in [0, 1).
    tol : float, default 1e-12
        Convergence tolerance on the sup-norm value change.
    max_iter : int, default 10_000
        Iteration cap for the iterative variants.
    k : int, default 5
        Bellman sweeps per improvement step for `modified_policy_iteration`.

    `fit(P, R)` takes a transition array of shape `(n_states, n_actions,
    n_states)` and a reward matrix of shape `(n_states, n_actions)`. P[s, a]
    must be a probability vector. The optimal value function is stored in
    `values_`, the greedy policy in `policy_`, and the action values in `q_`.
    """

    def __init__(
        self,
        variant: str = "value_iteration",
        *,
        gamma: float = 0.9,
        tol: float = 1e-12,
        max_iter: int = 10_000,
        k: int = 5,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.gamma = _discount(gamma)
        self.tol = _positive_float(tol, "tol")
        self.max_iter = _positive_int(max_iter, "max_iter")
        self.k = _positive_int(k, "k")
        self.n_states_: int | None = None
        self.n_actions_: int | None = None
        self.values_: np.ndarray | None = None
        self.policy_: np.ndarray | None = None
        self.q_: np.ndarray | None = None
        self.n_iter_: int = 0
        self.residual_: float = 0.0
        self.lp_objective_: float | None = None

    def _validate(
        self, P: np.ndarray, R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        P = np.asarray(P, dtype=float)
        R = np.asarray(R, dtype=float)
        if P.ndim != 3:
            raise ValueError("P must have shape (n_states, n_actions, n_states)")
        states, actions, next_states = P.shape
        if states < 1 or actions < 1:
            raise ValueError("the MDP needs at least one state and one action")
        if next_states != states:
            raise ValueError("P must be square in its state dimensions")
        if R.shape != (states, actions):
            raise ValueError("R must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(P)) or not np.all(np.isfinite(R)):
            raise ValueError("P and R must be finite")
        if np.any(P < 0.0):
            raise ValueError("P must be non-negative")
        if np.any(np.abs(P.sum(axis=2) - 1.0) > 1e-8):
            raise ValueError("every P[s, a] must sum to one")
        return P, R

    def fit(self, P: np.ndarray, R: np.ndarray) -> FiniteMDP:
        P, R = self._validate(P, R)
        self.n_states_, self.n_actions_ = R.shape
        self.P_ = P
        self.R_ = R
        self.lp_objective_ = None
        if self.variant == "value_iteration":
            values, policy, iters = self._value_iteration(P, R)
        elif self.variant == "policy_iteration":
            values, policy, iters = self._policy_iteration(P, R)
        elif self.variant == "modified_policy_iteration":
            values, policy, iters = self._modified_policy_iteration(P, R)
        else:
            values, policy, iters = self._linear_programming(P, R)
        self.values_ = values
        self.policy_ = policy
        self.q_ = R + self.gamma * (P @ values)
        self.n_iter_ = iters
        self.residual_ = float(np.max(np.abs(values - self.q_.max(axis=1))))
        return self

    def _value_iteration(
        self, P: np.ndarray, R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        values = np.zeros(self.n_states_)
        for iteration in range(1, self.max_iter + 1):
            q = R + self.gamma * (P @ values)
            updated = q.max(axis=1)
            delta = float(np.max(np.abs(updated - values)))
            values = updated
            if delta < self.tol:
                q = R + self.gamma * (P @ values)
                return values, q.argmax(axis=1), iteration
        raise RuntimeError("value iteration did not converge")

    def _evaluate(self, P: np.ndarray, R: np.ndarray, policy: np.ndarray) -> np.ndarray:
        states = self.n_states_
        rows = np.arange(states)
        P_pi = P[rows, policy]
        R_pi = R[rows, policy]
        system = np.eye(states) - self.gamma * P_pi
        return np.linalg.solve(system, R_pi)

    def _policy_iteration(
        self, P: np.ndarray, R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        policy = np.zeros(self.n_states_, dtype=int)
        for iteration in range(1, self.max_iter + 1):
            values = self._evaluate(P, R, policy)
            q = R + self.gamma * (P @ values)
            improved = q.argmax(axis=1)
            if np.array_equal(improved, policy):
                return values, policy, iteration
            policy = improved
        raise RuntimeError("policy iteration did not converge")

    def _modified_policy_iteration(
        self, P: np.ndarray, R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        states = self.n_states_
        rows = np.arange(states)
        policy = np.zeros(states, dtype=int)
        values = np.zeros(states)
        for iteration in range(1, self.max_iter + 1):
            P_pi = P[rows, policy]
            R_pi = R[rows, policy]
            for _ in range(self.k):
                values = R_pi + self.gamma * (P_pi @ values)
            q = R + self.gamma * (P @ values)
            improved = q.argmax(axis=1)
            if np.array_equal(improved, policy):
                exact = self._evaluate(P, R, policy)
                if np.array_equal(
                    (R + self.gamma * (P @ exact)).argmax(axis=1), policy
                ):
                    return exact, policy, iteration
                values = exact
            policy = improved
        raise RuntimeError("modified policy iteration did not converge")

    def _linear_programming(
        self, P: np.ndarray, R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        states, actions = P.shape[0], P.shape[1]
        n_orig = states * actions
        total = n_orig + states
        A_eq = np.zeros((states, total))
        for state in range(states):
            for action in range(actions):
                column = state * actions + action
                A_eq[state, column] += 1.0
                A_eq[:, column] -= self.gamma * P[state, action]
        A_eq[:, n_orig:] = np.eye(states)
        weights = np.full(states, 1.0 / states)
        c_phase1 = np.r_[np.zeros(n_orig), -np.ones(states)]
        basis = np.arange(n_orig, total)
        allowed = np.ones(total, dtype=bool)
        _, basis, objective = _simplex(
            A_eq, weights, c_phase1, basis, allowed
        )
        if objective < -1e-8:
            raise RuntimeError("the occupancy LP is infeasible")
        allowed = np.zeros(total, dtype=bool)
        allowed[:n_orig] = True
        c_phase2 = np.r_[R.ravel(), np.zeros(states)]
        x, _, _ = _simplex(A_eq, weights, c_phase2, basis, allowed)
        y = x[:n_orig].reshape(states, actions)
        policy = y.argmax(axis=1)
        values = self._evaluate(P, R, policy)
        for _ in range(states):
            improved = (R + self.gamma * (P @ values)).argmax(axis=1)
            if np.array_equal(improved, policy):
                break
            policy = improved
            values = self._evaluate(P, R, policy)
        else:
            raise RuntimeError("the occupancy LP policy did not stabilise")
        self.lp_objective_ = float(np.sum(R * y))
        return values, policy, 1

    def bellman_residual(self, values: np.ndarray | None = None) -> float:
        """Return max_s |v(s) - max_a (R(s, a) + gamma sum_s' P v)(s)|."""
        self._require_fitted()
        values = self.values_ if values is None else np.asarray(values, dtype=float)
        if values.shape != (self.n_states_,):
            raise ValueError("values must have one entry per state")
        backed_up = (self.R_ + self.gamma * (self.P_ @ values)).max(axis=1)
        return float(np.max(np.abs(values - backed_up)))

    def _require_fitted(self) -> None:
        if self.values_ is None:
            raise RuntimeError("call fit before reading values")


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _gridworld(slip: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """A 3x3 grid: state 8 pays +1 on entry, state 3 pays -1, steps cost 0.01."""
    size = 3
    states = size * size
    actions = 4  # up, right, down, left
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    goal, pit = 8, 3
    P = np.zeros((states, actions, states))
    R = np.zeros((states, actions))
    for state in range(states):
        row, col = divmod(state, size)
        for action in range(actions):
            if state in (goal, pit):
                P[state, action, state] = 1.0
                continue
            for probability, turn in (
                (1.0 - 2.0 * slip, 0),
                (slip, -1),
                (slip, 1),
            ):
                dr, dc = moves[(action + turn) % actions]
                nxt_row = min(max(row + dr, 0), size - 1)
                nxt_col = min(max(col + dc, 0), size - 1)
                P[state, action, nxt_row * size + nxt_col] += probability
            R[state, action] = (
                -0.01
                + P[state, action, goal]
                - P[state, action, pit]
            )
    return P, R


def _policy_values(
    P: np.ndarray, R: np.ndarray, gamma: float, policy: np.ndarray
) -> np.ndarray:
    states = P.shape[0]
    rows = np.arange(states)
    system = np.eye(states) - gamma * P[rows, policy]
    return np.linalg.solve(system, R[rows, policy])


def _enumerate_deterministic(
    P: np.ndarray, R: np.ndarray, gamma: float
) -> tuple[float, np.ndarray]:
    states, actions = R.shape
    best_value = -np.inf
    best_policy = np.zeros(states, dtype=int)
    for code in range(actions**states):
        policy = np.zeros(states, dtype=int)
        rest = code
        for state in range(states):
            policy[state] = rest % actions
            rest //= actions
        values = _policy_values(P, R, gamma, policy)
        start = float(values[0])
        if start > best_value:
            best_value = start
            best_policy = policy
    return best_value, best_policy


def _tiny_mdp() -> tuple[np.ndarray, np.ndarray]:
    P = np.array(
        [
            [[0.8, 0.2], [0.1, 0.9]],
            [[0.4, 0.6], [0.7, 0.3]],
        ]
    )
    R = np.array([[1.0, 0.0], [0.0, 1.0]])
    return P, R


def main() -> None:
    P, R = _gridworld()
    gamma = 0.9

    print("== gridworld ==")
    print(f"  {R.shape[0]} states, {R.shape[1]} actions, gamma {gamma}")
    print("  goal +1 on entry at state 8, pit -1 at state 3, step -0.01")

    models = {}
    print("== variants ==")
    for variant in VARIANTS:
        model = FiniteMDP(variant=variant, gamma=gamma).fit(P, R)
        models[variant] = model
        print(
            f"  {variant:25s} v(0) {model.values_[0]:+.6f}"
            f"  iterations {model.n_iter_:3d}"
            f"  residual {model.residual_:.2e}"
        )
        assert model.residual_ < 1e-8, variant
        assert model.bellman_residual() == model.residual_
        greedy = (R + gamma * (P @ model.values_)).argmax(axis=1)
        assert np.array_equal(greedy, model.policy_), variant

    reference = models["value_iteration"].values_
    for variant, model in models.items():
        assert np.allclose(model.values_, reference, atol=1e-8), variant
        assert np.array_equal(
            model.policy_, models["value_iteration"].policy_
        ), variant

    P_tiny, R_tiny = _tiny_mdp()
    tiny_models = {}
    brute_value, brute_policy = _enumerate_deterministic(P_tiny, R_tiny, 0.9)
    for variant in VARIANTS:
        model = FiniteMDP(variant=variant, gamma=0.9, k=2).fit(P_tiny, R_tiny)
        tiny_models[variant] = model
        assert np.isclose(model.values_[0], brute_value, atol=1e-9), variant
        assert np.array_equal(model.policy_, brute_policy), variant

    lp = tiny_models["linear_programming"]
    assert lp.lp_objective_ is not None
    assert np.isclose(lp.lp_objective_, np.mean(lp.values_), atol=1e-9)
    grid_lp = models["linear_programming"]
    assert np.isclose(grid_lp.lp_objective_, np.mean(reference), atol=1e-9)

    zero = FiniteMDP(variant="value_iteration", gamma=0.0).fit(P_tiny, R_tiny)
    assert np.allclose(zero.values_, R_tiny.max(axis=1))
    assert np.array_equal(zero.policy_, R_tiny.argmax(axis=1))

    again = FiniteMDP(variant="modified_policy_iteration", gamma=gamma, k=5)
    again.fit(P, R)
    first = models["modified_policy_iteration"]
    assert np.array_equal(first.values_, again.values_)
    assert np.array_equal(first.policy_, again.policy_)

    k1 = FiniteMDP(
        variant="modified_policy_iteration", gamma=gamma, k=1
    ).fit(P, R)
    k100 = FiniteMDP(
        variant="modified_policy_iteration", gamma=gamma, k=100
    ).fit(P, R)
    assert np.allclose(k1.values_, reference, atol=1e-8)
    assert np.allclose(k100.values_, reference, atol=1e-8)

    bad_P = P.copy()
    bad_P[0, 0, 0] += 0.1
    negative_P = P.copy()
    negative_P[0, 0, 0] = -0.1
    refused = 0
    bad_calls = [
        lambda: FiniteMDP(variant="monte_carlo"),
        lambda: FiniteMDP(gamma=1.0),
        lambda: FiniteMDP(gamma=-0.1),
        lambda: FiniteMDP(tol=0.0),
        lambda: FiniteMDP(max_iter=0),
        lambda: FiniteMDP(k=0),
        lambda: FiniteMDP().fit(P[:, :, :-1], R),
        lambda: FiniteMDP().fit(P, R[:, :-1]),
        lambda: FiniteMDP().fit(bad_P, R),
        lambda: FiniteMDP().fit(negative_P, R),
        lambda: FiniteMDP().bellman_residual(),
        lambda: models["value_iteration"].bellman_residual(np.zeros(4)),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls)

    print("== checks ==")
    print(f"  policy enumeration: {brute_value:+.6f}")
    print(
        "  occupancy LP mean value:"
        f" {models['linear_programming'].lp_objective_:+.6f}"
    )
    print(
        f"  modified policy iteration k=1: {k1.n_iter_} iterations"
        f"  k=100: {k100.n_iter_}"
    )
    print("  all variants agree: True")
    print("  Bellman residuals under 1e-8: True")
    print("  deterministic solve: True")
    print(f"  malformed calls refused: {refused}/{len(bad_calls)}")
    print("mdp demo passed")


if __name__ == "__main__":
    main()
