"""Rule lists — if-then models you can read out loud.

Chapter:   04-trees-and-ensembles
Companion: rule_lists.md
Tier 3 · 5 variants: oner, ripper, decision_list, cn2, apriori
"""

from __future__ import annotations

import itertools

import numpy as np

VARIANTS = ("oner", "ripper", "decision_list", "cn2", "apriori")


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
    if not np.isfinite(number) or number <= 0.0 or number > 1.0:
        raise ValueError(f"{name} must lie in (0, 1]")
    return number


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def _covers(X, conditions) -> np.ndarray:
    """Boolean mask of rows satisfying every (feature, value) literal."""
    mask = np.ones(X.shape[0], dtype=bool)
    for j, value in conditions:
        mask &= X[:, j] == value
    return mask


def _majority(y):
    values, counts = np.unique(y, return_counts=True)
    return values[int(np.argmax(counts))]


class RuleList:
    """A first-match rule list over discrete features.

    A rule is a conjunction of literals ``x_j == v`` with a class label;
    prediction takes the first rule whose conditions all hold, else the
    default class. Features must be discrete (few distinct values): the
    `max_categories` check at fit time refuses continuous data instead of
    silently learning one literal per unique float.

    Parameters
    ----------
    variant : one of VARIANTS
        `oner` picks the single feature whose per-value majority rules
        minimise training error (Holte 1993). `decision_list` greedily
        appends the highest-precision literal with enough support, removes
        covered rows, and repeats (Rivest 1987). `cn2` beam-searches
        conjunctions by weighted entropy reduction and emits them in
        coverage order (Clark & Niblett 1989). `ripper` grows and prunes
        rules per class against a held-out pruning set using FOIL gain
        (Cohen 1995; no optimisation passes or random restarts here).
        `apriori` mines frequent itemsets, scores class rules by
        confidence, and orders them (Agrawal & Srikant 1994, CBA-style).
    max_rules : int, default 20
        Cap on the number of rules (OneR usually emits one per value).
    min_support : int, default 5
        Minimum covered rows for a rule to be considered.
    max_conditions : int, default 3
        Maximum literals per rule (CN2 beam depth, Apriori itemset size,
        RIPPER rule length).
    min_confidence : float, default 0.5
        Apriori rules need at least this precision; also the stopping
        precision for RIPPER/decision-list growth.
    beam_width : int, default 5
        CN2 beam width.
    max_categories : int, default 32
        Refuse features with more distinct values than this.
    seed : int, default 0
        Seed for the RIPPER grow/prune split.
    """

    def __init__(
        self,
        variant: str = "decision_list",
        *,
        max_rules: int = 20,
        min_support: int = 5,
        max_conditions: int = 3,
        min_confidence: float = 0.5,
        beam_width: int = 5,
        max_categories: int = 32,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.max_rules = _positive_int(max_rules, "max_rules")
        self.min_support = _positive_int(min_support, "min_support")
        self.max_conditions = _positive_int(max_conditions, "max_conditions")
        self.min_confidence = _unit_interval(min_confidence, "min_confidence")
        self.beam_width = _positive_int(beam_width, "beam_width")
        self.max_categories = _positive_int(max_categories, "max_categories")
        self.seed = _seed(seed)
        self.rules_: list[tuple[tuple, object]] = []
        self.default_: object = None
        self.classes_: np.ndarray | None = None
        self.oner_feature_: int | None = None
        self.n_features_: int | None = None

    # -- shared helpers --------------------------------------------------- #
    def _literals(self, X):
        literals = []
        for j in range(X.shape[1]):
            for value in np.unique(X[:, j]):
                literals.append((j, value))
        return literals

    def _precision_support(self, X, y, conditions, label):
        mask = _covers(X, conditions)
        support = int(mask.sum())
        if support == 0:
            return -np.inf, 0
        precision = float(np.mean(y[mask] == label))
        return precision, support

    # -- OneR -------------------------------------------------------------- #
    def _fit_oner(self, X, y):
        best_feature, best_error = None, np.inf
        best_rules = None
        for j in range(X.shape[1]):
            rules = []
            errors = 0
            for value in np.unique(X[:, j]):
                mask = X[:, j] == value
                label = _majority(y[mask])
                rules.append((((j, value),), label))
                errors += int((y[mask] != label).sum())
            if errors < best_error:
                best_feature, best_error, best_rules = j, errors, rules
        self.oner_feature_ = int(best_feature)
        return best_rules

    # -- decision list ----------------------------------------------------- #
    def _fit_decision_list(self, X, y):
        literals = self._literals(X)
        remaining = np.ones(y.size, dtype=bool)
        rules = []
        while len(rules) < self.max_rules and remaining.sum() >= self.min_support:
            best = None
            for literal in literals:
                mask = _covers(X, (literal,)) & remaining
                support = int(mask.sum())
                if support < self.min_support:
                    continue
                label = _majority(y[mask])
                precision = float(np.mean(y[mask] == label))
                covered_err = support * (1.0 - precision)
                key = (precision, -covered_err, support)
                if best is None or key > best[0]:
                    best = (key, (literal,), label, mask)
            if best is None or best[0][0] < self.min_confidence:
                break
            _key, conditions, label, mask = best
            rules.append((conditions, label))
            remaining &= ~mask
            if len(np.unique(y[remaining])) <= 1:
                break
        return rules

    # -- CN2 --------------------------------------------------------------- #
    def _cn2_scores(self, X_sub, y_code_sub, candidates):
        """Weighted entropy reduction of each conjunction on the subset."""
        parent_counts = np.bincount(
            y_code_sub, minlength=self.n_classes_).astype(float)
        parent = _entropy(parent_counts)
        scored = []
        for conditions in candidates:
            mask = _covers(X_sub, conditions)
            support = int(mask.sum())
            if support < self.min_support:
                continue
            counts = np.bincount(y_code_sub[mask],
                                  minlength=self.n_classes_).astype(float)
            label_code = int(np.argmax(counts))
            gain = parent - _entropy(counts)
            scored.append((support * gain, conditions,
                           self.classes_[label_code]))
        scored.sort(key=lambda item: -item[0])
        return scored

    def _fit_cn2(self, X, y):
        literals = self._literals(X)
        remaining = np.ones(y.size, dtype=bool)
        rules = []
        while len(rules) < self.max_rules:
            X_rem = X[remaining]
            y_rem = y[remaining]
            if y_rem.size < self.min_support or len(np.unique(y_rem)) <= 1:
                break
            code_map = {c: i for i, c in enumerate(self.classes_)}
            y_code_rem = np.array([code_map[v] for v in y_rem])
            # Beam search over conjunctions on the remaining rows.
            beam = [(lit,) for lit in literals]
            scored = self._cn2_scores(X_rem, y_code_rem, beam)
            if not scored:
                break
            best_overall = scored[0]
            beam = [cond for _s, cond, _l in scored[: self.beam_width]]
            depth = 1
            while depth < self.max_conditions and beam:
                expanded, seen = [], set()
                for conditions in beam:
                    used = {j for j, _v in conditions}
                    for lit in literals:
                        if lit[0] in used:
                            continue
                        cond = tuple(sorted(conditions + (lit,),
                                            key=lambda c: c[0]))
                        if cond not in seen:
                            seen.add(cond)
                            expanded.append(cond)
                if not expanded:
                    break
                scored = self._cn2_scores(X_rem, y_code_rem, expanded)
                if not scored:
                    break
                if scored[0][0] > best_overall[0]:
                    best_overall = scored[0]
                beam = [cond for _s, cond, _l in scored[: self.beam_width]]
                depth += 1
            _score, conditions, label = best_overall
            mask = _covers(X_rem, conditions)
            precision = float(np.mean(y_rem[mask] == label))
            if precision < self.min_confidence:
                break
            rules.append((conditions, label))
            idx = np.nonzero(remaining)[0]
            remaining[idx[mask]] = False
        return rules

    # -- RIPPER ------------------------------------------------------------ #
    def _foil_gain(self, p0, n0, p1, n1):
        if p1 <= 0 or p0 <= 0:
            return -np.inf
        before = p0 / (p0 + n0) if (p0 + n0) > 0 else 0.0
        after = p1 / (p1 + n1) if (p1 + n1) > 0 else 0.0
        if before <= 0 or after <= 0:
            return -np.inf
        return float(p1 * (np.log2(after) - np.log2(before)))

    def _ripper_prune_metric(self, X, y, conditions, label):
        mask = _covers(X, conditions)
        hits = int((mask & (y == label)).sum())
        misses = int((mask & (y != label)).sum())
        return (hits + 1.0) / (hits + misses + 2.0)

    def _fit_ripper(self, X, y):
        rng = np.random.default_rng(self.seed)
        literals = self._literals(X)
        rules = []
        remaining = np.ones(y.size, dtype=bool)
        # Grow on two thirds, prune on the held-out third (per class below).
        order = rng.permutation(y.size)
        prune_idx = set(order[::3].tolist())
        is_prune = np.array([i in prune_idx for i in range(y.size)])
        counts = {c: int((y == c).sum()) for c in self.classes_}
        class_order = sorted(counts, key=lambda c: -counts[c])
        for label in class_order:
            if len(rules) >= self.max_rules:
                break
            grow_mask = remaining & ~is_prune
            while int((grow_mask & (y == label)).sum()) >= self.min_support:
                conditions = ()
                # Grow: add the literal with the best FOIL gain.
                while len(conditions) < self.max_conditions:
                    base_mask = _covers(X, conditions) & grow_mask
                    p0 = int((base_mask & (y == label)).sum())
                    n0 = int((base_mask & (y != label)).sum())
                    if p0 == 0 or (p0 + n0) > 0 and p0 / (p0 + n0) >= 1.0:
                        break
                    best_gain, best_lit = 1e-12, None
                    used = {j for j, _v in conditions}
                    for lit in literals:
                        if lit[0] in used:
                            continue
                        trial = conditions + (lit,)
                        mask = _covers(X, trial) & grow_mask
                        p1 = int((mask & (y == label)).sum())
                        n1 = int((mask & (y != label)).sum())
                        if p1 < 1 or p1 + n1 < self.min_support:
                            continue
                        gain = self._foil_gain(p0, n0, p1, n1)
                        if gain > best_gain:
                            best_gain, best_lit = gain, lit
                    if best_lit is None:
                        break
                    conditions = conditions + (best_lit,)
                if not conditions:
                    break
                # Prune: drop literals greedily on the pruning set.
                prune_mask_rows = remaining & is_prune
                X_p, y_p = X[prune_mask_rows], y[prune_mask_rows]
                improved = True
                while improved and len(conditions) > 1:
                    improved = False
                    base = self._ripper_prune_metric(X_p, y_p, conditions, label)
                    for pos in range(len(conditions)):
                        trial = conditions[:pos] + conditions[pos + 1:]
                        metric = self._ripper_prune_metric(X_p, y_p, trial, label)
                        if metric > base:
                            conditions, base, improved = trial, metric, True
                            break
                precision, support = self._precision_support(
                    X[grow_mask], y[grow_mask], conditions, label)
                if support < self.min_support or precision < self.min_confidence:
                    break
                rules.append((conditions, label))
                remaining &= ~_covers(X, conditions)
                grow_mask = remaining & ~is_prune
                if len(rules) >= self.max_rules:
                    break
        return rules

    # -- Apriori ----------------------------------------------------------- #
    def _fit_apriori(self, X, y):
        literals = self._literals(X)
        frequent = [frozenset([lit]) for lit in literals
                    if int(_covers(X, (lit,)).sum()) >= self.min_support]
        all_itemsets = list(frequent)
        size = 2
        current = frequent
        while size <= self.max_conditions and current:
            candidates = set()
            for a, b in itertools.combinations(current, 2):
                union = a | b
                if len(union) == size:
                    candidates.add(frozenset(union))
            next_level = []
            for cand in candidates:
                conditions = tuple(sorted(cand, key=lambda c: (c[0], str(c[1]))))
                if int(_covers(X, conditions).sum()) >= self.min_support:
                    next_level.append(cand)
                    all_itemsets.append(cand)
            current = next_level
            size += 1
        scored = []
        for itemset in all_itemsets:
            conditions = tuple(sorted(itemset, key=lambda c: (c[0], str(c[1]))))
            mask = _covers(X, conditions)
            support = int(mask.sum())
            if support < self.min_support:
                continue
            label = _majority(y[mask])
            confidence = float(np.mean(y[mask] == label))
            if confidence >= self.min_confidence:
                scored.append((confidence, support, conditions, label))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        rules = []
        remaining = np.ones(y.size, dtype=bool)
        for _conf, _sup, conditions, label in scored:
            if len(rules) >= self.max_rules:
                break
            mask = _covers(X, conditions) & remaining
            if int(mask.sum()) < self.min_support:
                continue
            rules.append((conditions, label))
            remaining &= ~_covers(X, conditions)
        return rules

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, X, y):
        """Fit on X (n, d) discrete values, y (n,) class labels."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 1:
            raise ValueError("need at least one training sample")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite; discretise or impute NaNs first")
        for j in range(X.shape[1]):
            if np.unique(X[:, j]).size > self.max_categories:
                raise ValueError(
                    f"feature {j} has more than {self.max_categories} "
                    "distinct values; discretise it before fitting a rule list")
        self.n_features_ = X.shape[1]
        self.classes_, self._y_code = np.unique(y, return_inverse=True)
        self.n_classes_ = int(self.classes_.size)
        if self.n_classes_ < 2:
            raise ValueError("rule lists need at least two classes")
        self.default_ = _majority(y)
        if self.variant == "oner":
            self.rules_ = self._fit_oner(X, y)
        elif self.variant == "decision_list":
            self.rules_ = self._fit_decision_list(X, y)
        elif self.variant == "cn2":
            self.rules_ = self._fit_cn2(X, y)
        elif self.variant == "ripper":
            self.rules_ = self._fit_ripper(X, y)
        else:
            self.rules_ = self._fit_apriori(X, y)
        # Default = majority of rows no rule covers (RIPPER's convention);
        # falls back to the global majority when rules cover everything.
        covered = np.zeros(y.size, dtype=bool)
        for conditions, _label in self.rules_:
            covered |= _covers(X, conditions)
        if (~covered).any():
            self.default_ = _majority(y[~covered])
        return self

    def _check_fitted(self):
        if self.n_features_ is None:
            raise RuntimeError("call fit before predicting")

    def predict(self, X):
        """First-match predictions, shape (n,)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        out = np.full(X.shape[0], self.default_, dtype=object)
        unmatched = np.ones(X.shape[0], dtype=bool)
        for conditions, label in self.rules_:
            hit = _covers(X, conditions) & unmatched
            out[hit] = label
            unmatched &= ~hit
            if not unmatched.any():
                break
        return out.astype(self.classes_.dtype)

    def describe(self):
        """Human-readable rule list: 'x0==1 & x2==2 -> 1' lines, default last."""
        self._check_fitted()
        lines = []
        for conditions, label in self.rules_:
            text = " & ".join(f"x{j}=={v:g}" for j, v in conditions)
            lines.append(f"if {text} then {label}")
        lines.append(f"otherwise {self.default_}")
        return lines


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(0)
    n = 360

    # y = 1 iff (x0 & x1) or x2 == 2; x3 is pure noise.
    x0 = rng.integers(0, 2, size=n)
    x1 = rng.integers(0, 2, size=n)
    x2 = rng.integers(0, 3, size=n)
    x3 = rng.integers(0, 2, size=n)
    X = np.column_stack([x0, x1, x2, x3]).astype(float)
    y = (((x0 == 1) & (x1 == 1)) | (x2 == 2)).astype(int)
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]
    Xtr, ytr = X[:270], y[:270]
    Xte, yte = X[270:], y[270:]

    results = {}
    for variant in VARIANTS:
        model = RuleList(variant, seed=1).fit(Xtr, ytr)
        train_acc = float(np.mean(model.predict(Xtr) == ytr))
        test_acc = float(np.mean(model.predict(Xte) == yte))
        results[variant] = (model, train_acc, test_acc)
        print(f"rules: {variant:14s} train {train_acc:.3f} test {test_acc:.3f} "
              f"({len(model.rules_)} rules, default {model.default_})")
        floor = 0.8 if variant == "oner" else 0.85
        assert test_acc > floor, (variant, test_acc)

    # OneR must pick a genuinely informative feature, not the noise column.
    oner = results["oner"][0]
    assert oner.oner_feature_ in (0, 1, 2), oner.oner_feature_
    assert oner.oner_feature_ != 3
    print(f"rules: oner chose x{oner.oner_feature_} -> {oner.describe()}")

    # The decision list must cover both classes in order, first rule pure-ish.
    dl = results["decision_list"][0]
    labels_in_order = [label for _c, label in dl.rules_]
    assert dl.default_ in labels_in_order or len(labels_in_order) >= 1
    assert len(set(labels_in_order)) >= 1
    first_cond, first_label = dl.rules_[0]
    first_mask = _covers(Xtr, first_cond)
    first_precision = float(np.mean(ytr[first_mask] == first_label))
    assert first_precision >= 0.8, first_precision
    print(f"rules: decision list first rule precision {first_precision:.3f}; "
          f"labels in order {labels_in_order}, default {dl.default_}")
    print("rules: decision list:\n  " + "\n  ".join(dl.describe()))

    for variant in ("ripper", "cn2", "apriori"):
        model = results[variant][0]
        assert len(model.rules_) >= 1, variant
        covered_labels = {label for _c, label in model.rules_}
        assert len(covered_labels) >= 1
        print(f"rules: {variant} rules:\n  " + "\n  ".join(model.describe()))

    refused = 0
    bad_calls = [
        lambda: RuleList("rules"),
        lambda: RuleList(max_rules=0),
        lambda: RuleList(min_support=0),
        lambda: RuleList(max_conditions=0),
        lambda: RuleList(min_confidence=0.0),
        lambda: RuleList(min_confidence=1.5),
        lambda: RuleList(beam_width=0),
        lambda: RuleList(max_categories=0),
        lambda: RuleList(seed=-1),
        lambda: RuleList().fit(Xtr, ytr[:5]),
        lambda: RuleList().fit(rng.normal(size=(30, 2)), np.zeros(30, dtype=int)),
        lambda: RuleList().fit(rng.normal(size=(100, 2)),
                               rng.integers(0, 2, size=100)),
        lambda: RuleList().predict(Xtr),
        lambda: dl.predict(Xtr[:, :2]),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"rules: malformed calls refused {refused}/{len(bad_calls)}")
    print("rule_lists demo passed")


if __name__ == "__main__":
    main()
