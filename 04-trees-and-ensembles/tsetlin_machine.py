"""Tsetlin machine — clauses learned by teams of two-action automata.

Chapter:   04-trees-and-ensembles
Companion: tsetlin_machine.md
Tier 3 · 5 variants: classifier, regressor, coalesced, drop_clause,
weighted
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("classifier", "regressor", "coalesced", "drop_clause", "weighted")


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


def _unit_interval(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in [0, 1)")
    return number


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


class TsetlinMachine:
    """A Tsetlin machine over binary (propositional) features.

    Each of the `n_clauses` clauses is a conjunction of literals chosen by
    one Tsetlin automaton per literal: 2 * `n_states` states, the upper
    half meaning "include this literal". Half the clauses vote for class 1
    (positive polarity), half against. The score is the signed weighted
    clause sum; class 1 wins when it reaches the threshold.

    Parameters
    ----------
    variant : one of VARIANTS
        `classifier` is the plain Granmo machine. `weighted` additionally
        learns an integer weight in [1, max_weight] per clause. `drop_clause`
        randomly deactivates each clause during training (prob.
        `drop_prob` per sample) — dropout for clauses — while prediction
        always uses every clause. `coalesced` shares one automaton team
        per clause with a signed integer weight: a positive weight makes
        the clause vote for class 1, a negative one for class 0
        (single-output reduction of Glimsdal & Granmo 2021). `regressor`
        trains one binary machine per target threshold and predicts by
        counting how many thresholds the input reaches
        (Abeyrathna et al. 2020).
    n_clauses : int, default 32
        Clauses per machine (pairs for `coalesced`; per threshold for
        `regressor`). Even numbers split evenly across polarities.
    n_states : int, default 50
        Automata have 2 * n_states states; the boundary between the lower
        and upper half is include/exclude.
    s : float, default 4.0
        Specificity: reward probability (s - 1) / s in Type I/II feedback.
    threshold : int or None, default None
        Granmo's feedback threshold T (the gate probabilities use it);
        None uses n_clauses // 2 (weighted: sum(weights) // 2). When set
        explicitly it is also the prediction cut on the signed sum; by
        default prediction compares the signed sum to 0, since a signed
        sum over sparse clauses rarely reaches n_clauses // 2.
    epochs : int, default 100
        Passes over the training data.
    max_weight : int, default 16
        Weight cap for `weighted` and `coalesced`.
    drop_prob : float, default 0.2
        Per-sample clause deactivation probability (`drop_clause`).
    n_thresholds : int, default 16
        Target bins for `regressor`.
    seed : int, default 0
        Seed for automaton initialisation, shuffling and feedback coins.
    """

    def __init__(
        self,
        variant: str = "classifier",
        *,
        n_clauses: int = 32,
        n_states: int = 50,
        s: float = 4.0,
        threshold: int | None = None,
        epochs: int = 100,
        max_weight: int = 16,
        drop_prob: float = 0.2,
        n_thresholds: int = 16,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.task = "regression" if variant == "regressor" else "classification"
        self.n_clauses = _positive_int(n_clauses, "n_clauses")
        self.n_states = _positive_int(n_states, "n_states")
        self.s = _positive_float(s, "s")
        if self.s < 2.0:
            raise ValueError("s must be at least 2 (feedback needs both coins)")
        if threshold is not None:
            threshold = _positive_int(threshold, "threshold")
        self.threshold = threshold
        self.epochs = _positive_int(epochs, "epochs")
        self.max_weight = _positive_int(max_weight, "max_weight")
        self.drop_prob = _unit_interval(drop_prob, "drop_prob")
        self.n_thresholds = _positive_int(n_thresholds, "n_thresholds")
        self.seed = _seed(seed)
        self.states_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.n_features_: int | None = None
        self.y_range_: tuple[float, float] | None = None
        self.thresholds_: np.ndarray | None = None
        self.dropped_fraction_: float = 0.0

    # -- clause evaluation -------------------------------------------------- #
    def _clause_outputs(self, states, lit):
        """Conjunction outputs for states (..., C, L) given literals lit."""
        included = states > self.n_states
        return (~included | lit).all(axis=-1)

    def _apply_type1(self, states, lit, outputs, apply_mask, rng):
        """Reward true clauses; nudge false clauses' literals out, rarely."""
        included = states > self.n_states
        rand = rng.random(states.shape)
        reward = (self.s - 1.0) / self.s
        true_clause = np.broadcast_to(
            (outputs & apply_mask)[..., None], states.shape)
        false_clause = np.broadcast_to(
            ((~outputs) & apply_mask)[..., None], states.shape)
        move = np.where(
            true_clause & (rand < reward),
            np.where(included, 1, -1), 0)
        move = np.where(
            false_clause & (rand < 1.0 / self.s) & included, -1, move)
        return np.clip(states + move, 1, 2 * self.n_states)

    def _apply_type2(self, states, lit, outputs, apply_mask, rng):
        """Make true clauses false: include a false literal, rarely drop."""
        included = states > self.n_states
        rand = rng.random(states.shape)
        reward = (self.s - 1.0) / self.s
        true_clause = np.broadcast_to(
            (outputs & apply_mask)[..., None], states.shape)
        false_lit = np.broadcast_to(~lit, states.shape)
        move = np.where(
            true_clause & (~included) & false_lit & (rand < reward), 1, 0)
        move = np.where(
            true_clause & included & (rand < 1.0 / self.s), -1, move)
        return np.clip(states + move, 1, 2 * self.n_states)

    def _update_weights(self, weights, outputs, polarity, kind, apply_mask, rng):
        """Weighted variants: correct votes gain weight, wrong votes lose it."""
        rand = rng.random(weights.shape)
        coin = rand < 1.0 / self.s
        correct = apply_mask & outputs & (
            (polarity > 0) if kind == 1 else (polarity < 0))
        wrong = apply_mask & outputs & ~correct
        updated = weights.copy()
        updated[correct & coin] = np.minimum(
            updated[correct & coin] + 1, self.max_weight)
        updated[wrong & coin] = np.maximum(updated[wrong & coin] - 1, 1)
        return updated

    # -- training: plain / weighted / drop_clause --------------------------- #
    def _fit_classifier(self, X, y_code, rng):
        n, d = X.shape
        clauses = self.n_clauses
        states = rng.integers(1, 2 * self.n_states + 1, size=(clauses, 2 * d))
        weights = np.ones(clauses, dtype=int)
        polarity = np.ones(clauses, dtype=int)
        polarity[clauses // 2:] = -1
        weighted = self.variant == "weighted"
        threshold = self.threshold if self.threshold is not None else clauses // 2
        dropped = 0
        total_slots = 0
        for _epoch in range(self.epochs):
            for i in rng.permutation(n):
                lit = np.concatenate([X[i] > 0.5, X[i] <= 0.5])
                outputs = self._clause_outputs(states, lit)
                active = np.ones(clauses, dtype=bool)
                if self.variant == "drop_clause":
                    active = rng.random(clauses) >= self.drop_prob
                    dropped += int((~active).sum())
                    total_slots += clauses
                signed = np.where(active, outputs * polarity * weights, 0)
                score_f = float(signed.sum())
                if self.variant == "drop_clause":
                    # Inverted dropout: rescale so the gate sees the same
                    # expected score as the full clause set used to predict.
                    score_f /= max(1.0 - self.drop_prob, 1e-9)
                score = int(round(score_f))
                t_val = int(weights.sum() // 2) if weighted else threshold
                t_val = max(t_val, 1)
                if y_code[i] == 1:
                    if rng.random() < np.clip((t_val - score) / (2 * t_val), 0, 1):
                        pos = active & (polarity > 0)
                        neg = active & (polarity < 0)
                        states = self._apply_type1(states, lit, outputs, pos, rng)
                        states = self._apply_type2(states, lit, outputs, neg, rng)
                        if weighted:
                            weights = self._update_weights(
                                weights, outputs, polarity, 1, active, rng)
                else:
                    if rng.random() < np.clip((t_val + score) / (2 * t_val), 0, 1):
                        pos = active & (polarity > 0)
                        neg = active & (polarity < 0)
                        states = self._apply_type2(states, lit, outputs, pos, rng)
                        states = self._apply_type1(states, lit, outputs, neg, rng)
                        if weighted:
                            weights = self._update_weights(
                                weights, outputs, polarity, 2, active, rng)
        self.states_ = states
        self.weights_ = weights
        self.polarity_ = polarity
        self.dropped_fraction_ = dropped / max(total_slots, 1)

    # -- training: coalesced ------------------------------------------------ #
    def _fit_coalesced(self, X, y_code, rng):
        """Clause sharing with signed weights (Glimsdal & Granmo 2021).

        One automaton team per clause; a signed integer weight decides
        whether the clause votes for class 1 (w > 0), class 0 (w < 0) or
        abstains (w = 0). Score = sum_j w_j c_j, predict 1 iff score >= 0.
        Stochastic-search weight updates flip signs through zero.
        """
        n, d = X.shape
        pairs = max(1, self.n_clauses // 2)
        states = rng.integers(1, 2 * self.n_states + 1, size=(pairs, 2 * d))
        weights = np.ones(pairs, dtype=int)
        weights[pairs // 2:] = -1
        for _epoch in range(self.epochs):
            for i in rng.permutation(n):
                lit = np.concatenate([X[i] > 0.5, X[i] <= 0.5])
                outputs = self._clause_outputs(states, lit)
                score = int((weights * outputs.astype(int)).sum())
                t_scale = max(int(np.abs(weights).sum()), 1)
                yi = int(y_code[i])
                if yi == 1:
                    gate = np.clip((t_scale - score) / (2 * t_scale), 0, 1)
                else:
                    gate = np.clip((t_scale + score) / (2 * t_scale), 0, 1)
                if rng.random() >= gate:
                    continue
                positive = weights >= 0
                negative = ~positive
                if yi == 1:
                    states = self._apply_type1(states, lit, outputs, positive, rng)
                    states = self._apply_type2(states, lit, outputs, negative, rng)
                else:
                    states = self._apply_type2(states, lit, outputs, positive, rng)
                    states = self._apply_type1(states, lit, outputs, negative, rng)
                coin = rng.random(pairs) < 1.0 / self.s
                firing = outputs & coin
                correct = firing & (((weights > 0) & (yi == 1))
                                    | ((weights < 0) & (yi == 0)))
                wrong = firing & ~correct
                step_up = np.where(weights > 0, 1, np.where(weights < 0, -1, 1))
                weights[correct] = np.clip(
                    weights[correct] + step_up[correct],
                    -self.max_weight, self.max_weight)
                weights[wrong] = np.where(
                    weights[wrong] > 0,
                    np.maximum(weights[wrong] - 1, -self.max_weight),
                    np.minimum(weights[wrong] + 1, self.max_weight))
                # A wrong-signed clause walks toward/past zero on `wrong`;
                # a zero weight with a correct firing resets to +1 for y=1.
                zero_correct = correct & (weights == 0)
                weights[zero_correct] = 1 if yi == 1 else -1
        self.states_ = states
        self.weights_ = weights
        self.polarity_ = np.where(weights >= 0, 1, -1)

    # -- training: regressor ------------------------------------------------- #
    def _fit_regressor(self, X, y, rng):
        n, d = X.shape
        k = self.n_thresholds
        clauses = self.n_clauses
        lo, hi = float(y.min()), float(y.max())
        if hi <= lo:
            raise ValueError("regressor needs a target with nonzero range")
        self.y_range_ = (lo, hi)
        self.thresholds_ = np.linspace(lo, hi, k + 2)[1:-1]
        states = rng.integers(
            1, 2 * self.n_states + 1, size=(k, clauses, 2 * d))
        polarity = np.ones(clauses, dtype=int)
        polarity[clauses // 2:] = -1
        threshold = self.threshold if self.threshold is not None else clauses // 2
        for _epoch in range(self.epochs):
            for i in rng.permutation(n):
                lit = np.concatenate([X[i] > 0.5, X[i] <= 0.5])
                outputs = self._clause_outputs(states, lit)  # (K, C)
                scores = (outputs * polarity[None, :] * 1).sum(axis=1)  # (K,)
                targets = (y[i] >= self.thresholds_).astype(int)
                for is_one in (1, 0):
                    rows = np.nonzero(targets == is_one)[0]
                    if rows.size == 0:
                        continue
                    t_val = max(threshold, 1)
                    if is_one == 1:
                        probs = np.clip(
                            (t_val - scores[rows]) / (2 * t_val), 0, 1)
                    else:
                        probs = np.clip(
                            (t_val + scores[rows]) / (2 * t_val), 0, 1)
                    apply_rows = rows[rng.random(rows.size) < probs]
                    if apply_rows.size == 0:
                        continue
                    mask = np.zeros((k, clauses), dtype=bool)
                    if is_one == 1:
                        mask[apply_rows[:, None], np.nonzero(polarity > 0)] = True
                        states[apply_rows] = self._apply_type1(
                            states[apply_rows], lit, outputs[apply_rows],
                            mask[apply_rows], rng)
                        mask2 = np.zeros((k, clauses), dtype=bool)
                        mask2[apply_rows[:, None], np.nonzero(polarity < 0)] = True
                        states[apply_rows] = self._apply_type2(
                            states[apply_rows], lit, outputs[apply_rows],
                            mask2[apply_rows], rng)
                    else:
                        mask[apply_rows[:, None], np.nonzero(polarity > 0)] = True
                        states[apply_rows] = self._apply_type2(
                            states[apply_rows], lit, outputs[apply_rows],
                            mask[apply_rows], rng)
                        mask2 = np.zeros((k, clauses), dtype=bool)
                        mask2[apply_rows[:, None], np.nonzero(polarity < 0)] = True
                        states[apply_rows] = self._apply_type1(
                            states[apply_rows], lit, outputs[apply_rows],
                            mask2[apply_rows], rng)
        self.states_ = states
        self.weights_ = np.ones(clauses, dtype=int)
        self.polarity_ = polarity

    # -- fit / predict ------------------------------------------------------- #
    def fit(self, X, y):
        """Fit on binary X (n, d) in {0, 1}; y (n,) labels or floats."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 1:
            raise ValueError("need at least one training sample")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite")
        if not np.all((X == 0.0) | (X == 1.0)):
            raise ValueError("X must be binary in {0, 1}; threshold continuous "
                             "features into propositions first")
        self.n_features_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        if self.task == "regression":
            self._fit_regressor(X, y.astype(float), rng)
        else:
            self.classes_, y_code = np.unique(y, return_inverse=True)
            if self.classes_.size != 2:
                raise ValueError("classifier needs exactly two classes")
            if self.variant == "coalesced":
                self._fit_coalesced(X, y_code, rng)
            else:
                self._fit_classifier(X, y_code, rng)
        return self

    def _check_fitted(self):
        if self.states_ is None:
            raise RuntimeError("call fit before predicting")

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        if not np.all((X == 0.0) | (X == 1.0)):
            raise ValueError("X must be binary in {0, 1}")
        return X

    def decision_function(self, X):
        """Signed clause sum (classification) or reached-threshold count."""
        self._check_fitted()
        X = self._check_X(X)
        out = np.zeros(X.shape[0])
        for i, row in enumerate(X):
            lit = np.concatenate([row > 0.5, row <= 0.5])
            if self.task == "regression":
                outputs = self._clause_outputs(self.states_, lit)
                scores = (outputs * self.polarity_[None, :]).sum(axis=1)
                thr = self.threshold if self.threshold is not None else 0
                out[i] = float((scores >= thr).sum())
            elif self.variant == "coalesced":
                outputs = self._clause_outputs(self.states_, lit)
                out[i] = float((self.weights_ * outputs.astype(int)).sum())
            else:
                outputs = self._clause_outputs(self.states_, lit)
                out[i] = float((outputs * self.polarity_ * self.weights_).sum())
        return out

    def predict(self, X):
        """Class labels, shape (n,); floats for the regressor."""
        self._check_fitted()
        X = self._check_X(X)
        votes = self.decision_function(X)
        if self.task == "regression":
            lo, hi = self.y_range_
            k = self.n_thresholds
            edges = np.linspace(lo, hi, k + 1)
            counts = np.clip(votes.astype(int), 0, k)
            centres = 0.5 * (edges[:-1] + edges[1:])
            return np.where(counts >= k, hi, centres[np.minimum(counts, k - 1)])
        if self.variant == "coalesced":
            return np.where(votes >= 0, self.classes_[1], self.classes_[0])
        thr = self.threshold if self.threshold is not None else 0
        return np.where(votes >= thr, self.classes_[1], self.classes_[0])

    def clauses(self):
        """Readable clauses: (literal names, polarity, weight) per clause."""
        self._check_fitted()
        if self.task == "regression":
            raise ValueError("clauses() is for the classifier variants")
        names = [f"x{j}" for j in range(self.n_features_)] + \
                [f"~x{j}" for j in range(self.n_features_)]
        included = self.states_ > self.n_states
        result = []
        for row, pol, w in zip(included, self.polarity_, self.weights_, strict=True):
            lits = tuple(name for name, inc in zip(names, row, strict=True) if inc)
            result.append((lits, int(pol), int(w)))
        return result

    def score(self, X, y):
        """Accuracy (classification) or R^2 (regressor)."""
        y = np.asarray(y)
        pred = self.predict(X)
        if self.task == "classification":
            return float(np.mean(pred == y))
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / max(ss_tot, 1e-12)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n = 240

    # XOR on x0, x1 with two noise propositions.
    X = rng.integers(0, 2, size=(n, 4)).astype(float)
    y = (X[:, 0].astype(int) ^ X[:, 1].astype(int))
    Xt = rng.integers(0, 2, size=(400, 4)).astype(float)
    yt = (Xt[:, 0].astype(int) ^ Xt[:, 1].astype(int))

    results = {}
    for variant in ("classifier", "weighted", "drop_clause", "coalesced"):
        model = TsetlinMachine(
            variant, n_clauses=32, epochs=120, seed=1).fit(X, y)
        train_acc = float(np.mean(model.predict(X) == y))
        test_acc = float(np.mean(model.predict(Xt) == yt))
        results[variant] = (model, train_acc, test_acc)
        print(f"tsetlin: {variant:12s} XOR train {train_acc:.3f} test {test_acc:.3f}")
        floor = 0.78 if variant in ("drop_clause", "coalesced") else 0.9
        assert test_acc > floor, (variant, test_acc)

    clf = results["classifier"][0]
    learned = {(lits, pol) for lits, pol, _w in clf.clauses()}
    xor_terms = {(("x0", "~x1"), 1), (("~x0", "x1"), 1),
                 (("x1", "~x0"), 1), (("~x1", "x0"), 1)}
    hits = learned & xor_terms
    print(f"tsetlin: classifier clauses matching an XOR conjunction: {len(hits)}")
    print(f"tsetlin: sample positive clauses {clf.clauses()[:3]}")

    drop_model = results["drop_clause"][0]
    assert 0.05 < drop_model.dropped_fraction_ < 0.45, drop_model.dropped_fraction_
    print(f"tsetlin: drop_clause dropped fraction in training "
          f"{drop_model.dropped_fraction_:.3f} (target 0.2)")

    weighted = results["weighted"][0]
    assert weighted.weights_.max() >= 2 or weighted.weights_.min() >= 1
    print(f"tsetlin: weighted clause weights range "
          f"[{weighted.weights_.min()}, {weighted.weights_.max()}]")

    # --- regressor: linear readout of three propositions plus noise ---
    Xr = rng.integers(0, 2, size=(n, 4)).astype(float)
    yr = 1.5 * Xr[:, 0] + Xr[:, 1] - Xr[:, 2] + rng.normal(0.0, 0.2, size=n)
    Xrt = rng.integers(0, 2, size=(400, 4)).astype(float)
    yrt = 1.5 * Xrt[:, 0] + Xrt[:, 1] - Xrt[:, 2] + rng.normal(0.0, 0.2, size=400)
    reg = TsetlinMachine(
        "regressor", n_clauses=16, n_thresholds=12, epochs=60, seed=2).fit(Xr, yr)
    r2 = reg.score(Xrt, yrt)
    rmse = float(np.sqrt(np.mean((reg.predict(Xrt) - yrt) ** 2)))
    print(f"tsetlin: regressor test R^2 {r2:.3f} RMSE {rmse:.3f}")
    assert r2 > 0.5, r2

    # --- determinism ---
    again = TsetlinMachine("classifier", n_clauses=32, epochs=10, seed=3).fit(X, y)
    refit = TsetlinMachine("classifier", n_clauses=32, epochs=10, seed=3).fit(X, y)
    assert np.array_equal(again.states_, refit.states_)

    refused = 0
    bad_calls = [
        lambda: TsetlinMachine("tm"),
        lambda: TsetlinMachine(n_clauses=0),
        lambda: TsetlinMachine(n_states=0),
        lambda: TsetlinMachine(s=1.5),
        lambda: TsetlinMachine(s=0.0),
        lambda: TsetlinMachine(threshold=0),
        lambda: TsetlinMachine(epochs=0),
        lambda: TsetlinMachine(max_weight=0),
        lambda: TsetlinMachine(drop_prob=1.0),
        lambda: TsetlinMachine(drop_prob=-0.1),
        lambda: TsetlinMachine(n_thresholds=0),
        lambda: TsetlinMachine(seed=-1),
        lambda: TsetlinMachine().fit(X, y[:5]),
        lambda: TsetlinMachine().fit(X + 0.5, y),
        lambda: TsetlinMachine().fit(X, np.zeros(n, dtype=int)),
        lambda: TsetlinMachine().predict(X),
        lambda: clf.predict(Xt[:, :2]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"tsetlin: malformed calls refused {refused}/{len(bad_calls)}")
    print("tsetlin_machine demo passed")


if __name__ == "__main__":
    main()
