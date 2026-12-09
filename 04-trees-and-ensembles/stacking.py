"""Stacking & blending — ensembles of ensembles, honest about leakage.

Chapter:   04-trees-and-ensembles
Companion: stacking.md
Tier 2 · 6 variants: voting, averaging, stacking, blending, oof,
rank_average
"""

from __future__ import annotations

import copy

import numpy as np

VARIANTS = ("voting", "averaging", "stacking", "blending", "oof",
            "rank_average")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _nonnegative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _unit_fraction(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not np.isfinite(number) or number <= 0.0 or number >= 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
    return number


def _seed(value) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def fold_assignment(n: int, n_folds: int, seed: int) -> np.ndarray:
    """Fold id per row: a seeded permutation dealt round-robin."""
    n = _positive_int(n, "n")
    n_folds = _positive_int(n_folds, "n_folds")
    if n_folds > n:
        raise ValueError("n_folds cannot exceed n")
    rng = np.random.default_rng(_seed(seed))
    order = rng.permutation(n)
    folds = np.empty(n, dtype=int)
    folds[order] = np.arange(n) % n_folds
    return folds


# --------------------------------------------------------------------------- #
# Small self-contained base learners
# --------------------------------------------------------------------------- #
class _TreeLearner:
    """Minimal CART (Gini for classification, variance for regression)."""

    def __init__(self, task, max_depth=6, min_samples_leaf=3):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def _impurity(self, y):
        if self.task == "classification":
            p = np.bincount(y, minlength=2) / y.size
            return float(1.0 - (p * p).sum())
        return float(np.var(y))

    def _leaf(self, y):
        if self.task == "classification":
            counts = np.bincount(y, minlength=2).astype(float)
            return {"leaf": True, "proba": counts / counts.sum(),
                    "value": int(np.argmax(counts))}
        return {"leaf": True, "value": float(np.mean(y))}

    def _grow(self, X, y, depth):
        node = self._leaf(y)
        if (depth >= self.max_depth or y.size < 2 * self.min_samples_leaf
                or self._impurity(y) <= 1e-12):
            return node
        best = None
        parent = self._impurity(y)
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            if values.size < 2:
                continue
            for thr in 0.5 * (values[:-1] + values[1:]):
                left = X[:, j] <= thr
                n_l = int(left.sum())
                if n_l < self.min_samples_leaf or y.size - n_l < self.min_samples_leaf:
                    continue
                gain = parent - (n_l * self._impurity(y[left])
                                 + (y.size - n_l) * self._impurity(y[~left])) / y.size
                if best is None or gain > best[0]:
                    best = (gain, j, float(thr))
        if best is None or best[0] <= 1e-12:
            return node
        _gain, j, thr = best
        left = X[:, j] <= thr
        node.update({"leaf": False, "feature": j, "threshold": thr,
                     "left": self._grow(X[left], y[left], depth + 1),
                     "right": self._grow(X[~left], y[~left], depth + 1)})
        return node

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.root_ = self._grow(X, np.asarray(y), 0)
        return self

    def _walk(self, x):
        node = self.root_
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] \
                else node["right"]
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._walk(row)["value"] for row in X])

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        return np.array([self._walk(row)["proba"]
                         for row in np.asarray(X, dtype=float)])


class _KNearest:
    def __init__(self, task, k=5):
        self.task = task
        self.k = k

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        return self

    def _neighbours(self, X):
        X = np.asarray(X, dtype=float)
        distances = ((X[:, None, :] - self.X_[None, :, :]) ** 2).sum(axis=2)
        return np.argsort(distances, axis=1)[:, : self.k]

    def predict(self, X):
        idx = self._neighbours(X)
        if self.task == "classification":
            return np.array([int(np.bincount(self.y_[row], minlength=2).argmax())
                             for row in idx])
        return self.y_[idx].mean(axis=1)

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        idx = self._neighbours(X)
        out = np.zeros((idx.shape[0], 2))
        for code in (0, 1):
            out[:, code] = (self.y_[idx] == code).mean(axis=1)
        return out


class _GaussianNB:
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_, self.vars_, self.priors_ = [], [], []
        for c in self.classes_:
            rows = X[y == c]
            self.means_.append(rows.mean(axis=0))
            self.vars_.append(rows.var(axis=0) + 1e-9)
            self.priors_.append(rows.shape[0] / y.size)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        logp = []
        for mean, var, prior in zip(self.means_, self.vars_, self.priors_, strict=True):
            terms = -0.5 * (np.log(2 * np.pi * var) + (X - mean) ** 2 / var)
            logp.append(np.log(prior) + terms.sum(axis=1))
        logp = np.column_stack(logp)
        logp -= logp.max(axis=1, keepdims=True)
        probs = np.exp(logp)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _RidgeLearner:
    """Closed-form ridge; binary scores become probabilities via a sigmoid."""

    def __init__(self, task, alpha=1.0):
        self.task = task
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.x_mean_ = X.mean(axis=0)
        Xc = X - self.x_mean_
        if self.task == "classification":
            self.classes_ = np.unique(y)
            target = (y == self.classes_[1]).astype(float)
        else:
            target = y.astype(float)
        self.y_mean_ = float(target.mean())
        gram = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(gram, Xc.T @ (target - self.y_mean_))
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.x_mean_) @ self.coef_ + self.y_mean_

    def predict(self, X):
        scores = self.decision_function(X)
        if self.task == "classification":
            return np.where(scores >= 0.5, self.classes_[1], self.classes_[0])
        return scores

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        p1 = 1.0 / (1.0 + np.exp(-(self.decision_function(X) - 0.5) * 4.0))
        return np.column_stack([1.0 - p1, p1])


def make_default_learners(task: str):
    """The four base learners used when `learners=None`."""
    if task == "classification":
        return [_TreeLearner(task), _KNearest(task), _GaussianNB(),
                _RidgeLearner(task)]
    return [_TreeLearner(task), _KNearest(task), _RidgeLearner(task)]


# --------------------------------------------------------------------------- #
# Meta-learners
# --------------------------------------------------------------------------- #
class _LogisticMeta:
    def __init__(self, alpha=1e-3, iters=600, lr=0.3):
        self.alpha = alpha
        self.iters = iters
        self.lr = lr

    def fit(self, Z, y):
        Z = np.asarray(Z, dtype=float)
        y = np.asarray(y, dtype=float)
        n, m = Z.shape
        Xa = np.column_stack([Z, np.ones(n)])
        w = np.zeros(m + 1)
        for _ in range(self.iters):
            logits = Xa @ w
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            grad = Xa.T @ (probs - y) / n
            grad[:-1] += self.alpha * w[:-1]
            w -= self.lr * grad
        self.w_ = w
        return self

    def predict_proba1(self, Z):
        Z = np.asarray(Z, dtype=float)
        Xa = np.column_stack([Z, np.ones(Z.shape[0])])
        logits = Xa @ self.w_
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


class _RidgeMeta:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, Z, y):
        Z = np.asarray(Z, dtype=float)
        y = np.asarray(y, dtype=float)
        self.z_mean_ = Z.mean(axis=0)
        self.y_mean_ = float(y.mean())
        Zc = Z - self.z_mean_
        gram = Zc.T @ Zc + self.alpha * np.eye(Z.shape[1])
        self.coef_ = np.linalg.solve(gram, Zc.T @ (y - self.y_mean_))
        return self

    def predict(self, Z):
        Z = np.asarray(Z, dtype=float)
        return (Z - self.z_mean_) @ self.coef_ + self.y_mean_


# --------------------------------------------------------------------------- #
# The ensemble
# --------------------------------------------------------------------------- #
class Stacking:
    """Combine base learners by voting, averaging, ranks or a meta-learner.

    Parameters
    ----------
    variant : one of VARIANTS
        `voting` is a hard majority vote (classification only; ties break
        toward the averaged probabilities). `averaging` averages predicted
        probabilities or values. `rank_average` averages per-learner
        percentile ranks (classification thresholds the average at 0.5;
        regression maps ranks back through the training prediction
        quantiles). `stacking` trains a meta-learner on out-of-fold (OOF)
        base predictions, then refits the base learners on all data.
        `oof` trains the meta-learner the same way but predicts by
        averaging the fold models themselves — no refit — and exposes
        `oof_predictions_` for inspection. `blending` trains base learners
        on the first (1 - blend_fraction) of a seeded shuffle and the
        meta-learner on blend_fraction held out; those part-trained models
        are the prediction models.
    task : 'classification' or 'regression'
        Classification is binary in this atom (meta features are the
        positive-class probabilities); multiclass raises at fit time.
    learners : list or None
        Objects with fit/predict (and predict_proba for classification
        meta/voting variants). None uses `make_default_learners(task)`.
        Learners are deep-copied before every fit, so folds never share
        state with the caller's objects.
    n_folds : int, default 5
        Folds for OOF predictions (`stacking`, `oof`).
    blend_fraction : float, default 0.2
        Holdout fraction for the meta-learner (`blending`).
    meta_alpha : float, default 1e-3
        L2 strength of the logistic meta-learner; the ridge meta-learner
        uses max(meta_alpha, 1.0) so regression stacking stays stable.
    seed : int, default 0
        Seed for fold assignment and the blending shuffle.
    """

    def __init__(
        self,
        variant: str = "stacking",
        *,
        task: str = "classification",
        learners=None,
        n_folds: int = 5,
        blend_fraction: float = 0.2,
        meta_alpha: float = 1e-3,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        if variant == "voting" and task != "classification":
            raise ValueError("voting is classification only; use averaging "
                             "for regression")
        self.variant = variant
        self.task = task
        if learners is not None:
            if not isinstance(learners, (list, tuple)) or len(learners) == 0:
                raise ValueError("learners must be a non-empty list or None")
            for learner in learners:
                if not hasattr(learner, "fit") or not hasattr(learner, "predict"):
                    raise ValueError("each learner needs fit and predict")
        self.learners = learners
        self.n_folds = _positive_int(n_folds, "n_folds")
        self.blend_fraction = _unit_fraction(blend_fraction, "blend_fraction")
        self.meta_alpha = _nonnegative_float(meta_alpha, "meta_alpha")
        self.seed = _seed(seed)
        self.base_models_: list = []          # refit / blending models
        self.fold_models_: list[list] = []    # oof variant: per-fold models
        self.meta_ = None
        self.classes_: np.ndarray | None = None
        self.oof_predictions_: np.ndarray | None = None
        self.oof_score_: float | None = None
        self.blend_predictions_: np.ndarray | None = None
        self.blend_train_size_: int | None = None
        self._rank_reference_: np.ndarray | None = None
        self._rank_threshold_: float = 0.5
        self.n_features_: int | None = None

    # -- base prediction plumbing ----------------------------------------- #
    def _meta_features(self, models, X):
        """(n, L) matrix: P(positive class) or regression predictions."""
        columns = []
        for model in models:
            if self.task == "classification":
                if not hasattr(model, "predict_proba"):
                    raise ValueError(
                        "classification meta-training needs predict_proba "
                        "on every learner")
                columns.append(model.predict_proba(X)[:, 1])
            else:
                columns.append(np.asarray(model.predict(X), dtype=float))
        return np.column_stack(columns)

    def _fit_full(self, prototypes, X, y):
        models = []
        for proto in prototypes:
            model = copy.deepcopy(proto)
            model.fit(X, y)
            models.append(model)
        return models

    def _oof_matrix(self, prototypes, X, y_code, folds):
        n = X.shape[0]
        meta = np.zeros((n, len(prototypes)))
        fold_models = []
        for fold in range(self.n_folds):
            train_idx = np.nonzero(folds != fold)[0]
            test_idx = np.nonzero(folds == fold)[0]
            if test_idx.size == 0:
                fold_models.append([])
                continue
            y_train = y_code[train_idx] if self.task == "classification" \
                else y_code[train_idx].astype(float)
            models = self._fit_full(prototypes, X[train_idx], y_train)
            meta[test_idx] = self._meta_features(models, X[test_idx])
            fold_models.append(models)
        return meta, fold_models

    def _make_meta(self):
        if self.task == "classification":
            return _LogisticMeta(alpha=self.meta_alpha)
        return _RidgeMeta(alpha=max(self.meta_alpha, 1.0))

    def _meta_target(self, y_code):
        return y_code.astype(float)

    # -- fit --------------------------------------------------------------- #
    def fit(self, X, y):
        """Fit on X (n, d) finite; y (n,) binary labels or floats."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n, d) and y must be (n,)")
        if X.shape[0] < 2:
            raise ValueError("need at least two training samples")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite; impute NaNs before fitting")
        n = X.shape[0]
        if self.n_folds > n:
            raise ValueError("n_folds cannot exceed n")
        if self.task == "classification":
            self.classes_, y_code = np.unique(y, return_inverse=True)
            if self.classes_.size != 2:
                raise ValueError(
                    "this atom's classification is binary; got "
                    f"{self.classes_.size} classes")
        else:
            y_code = y.astype(float)
            self.classes_ = None
        self.n_features_ = X.shape[1]
        prototypes = (self.learners if self.learners is not None
                      else make_default_learners(self.task))
        y_fit = y_code if self.task == "classification" else y_code
        self.base_models_, self.fold_models_ = [], []
        self.meta_ = None
        self.oof_predictions_ = None
        self.blend_predictions_ = None

        if self.variant in ("stacking", "oof"):
            folds = fold_assignment(n, self.n_folds, self.seed)
            meta_X, fold_models = self._oof_matrix(
                prototypes, X, y_code, folds)
            self.oof_predictions_ = meta_X
            simple = meta_X.mean(axis=1)
            if self.task == "classification":
                self.oof_score_ = float(np.mean((simple >= 0.5) == (y_code == 1)))
            else:
                ss_res = float(((y_code - simple) ** 2).sum())
                ss_tot = float(((y_code - y_code.mean()) ** 2).sum())
                self.oof_score_ = 1.0 - ss_res / max(ss_tot, 1e-12)
            self.meta_ = self._make_meta().fit(meta_X, self._meta_target(y_code))
            if self.variant == "stacking":
                self.base_models_ = self._fit_full(prototypes, X, y_fit)
            else:
                self.fold_models_ = fold_models
        elif self.variant == "blending":
            rng = np.random.default_rng(self.seed)
            order = rng.permutation(n)
            n_hold = max(1, int(round(self.blend_fraction * n)))
            hold_idx, train_idx = order[:n_hold], order[n_hold:]
            self.blend_train_size_ = int(train_idx.size)
            self.base_models_ = self._fit_full(
                prototypes, X[train_idx], y_fit[train_idx])
            meta_X = self._meta_features(self.base_models_, X[hold_idx])
            self.blend_predictions_ = meta_X
            self.meta_ = self._make_meta().fit(
                meta_X, self._meta_target(y_code[hold_idx]))
        elif self.variant in ("voting", "averaging", "rank_average"):
            self.base_models_ = self._fit_full(prototypes, X, y_fit)
            if self.variant == "rank_average":
                train_preds = self._meta_features(self.base_models_, X)
                if self.task == "regression":
                    self._rank_reference_ = np.sort(train_preds.mean(axis=1))
                else:
                    # Threshold tuned on the training batch's average
                    # ranks (batch-relative ranks need a batch-relative
                    # cut; 0.5 is rarely the right one).
                    train_ranks = self._batch_ranks(train_preds)
                    best_thr, best_acc = 0.5, -1.0
                    for thr in np.unique(train_ranks):
                        acc = float(np.mean((train_ranks >= thr)
                                            == (y_code == 1)))
                        if acc > best_acc:
                            best_thr, best_acc = float(thr), acc
                    self._rank_threshold_ = best_thr
        return self

    def _check_fitted(self):
        if self.n_features_ is None:
            raise RuntimeError("call fit before predicting")
        if self.variant == "oof" and not self.fold_models_:
            raise RuntimeError("call fit before predicting")
        if self.variant != "oof" and not self.base_models_:
            raise RuntimeError("call fit before predicting")

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X must be (n, n_features) with the fitted width")
        return X

    def _oof_meta_features(self, X):
        """Average each learner's fold models, then stack the columns."""
        columns = []
        n_learners = len(self.fold_models_[0]) if self.fold_models_ else 0
        for li in range(n_learners):
            preds = []
            for fold_models in self.fold_models_:
                if not fold_models:
                    continue
                single = [fold_models[li]]
                preds.append(self._meta_features(single, X)[:, 0])
            columns.append(np.mean(preds, axis=0))
        return np.column_stack(columns)

    # -- predict ------------------------------------------------------------ #
    def predict_proba(self, X):
        """Positive-class probabilities, shape (n, 2) (classification)."""
        if self.task != "classification":
            raise ValueError("predict_proba is classification only")
        self._check_fitted()
        X = self._check_X(X)
        if self.variant == "voting":
            votes = np.zeros((X.shape[0], 2))
            averaged = self._meta_features(self.base_models_, X)
            for model in self.base_models_:
                pred_code = np.where(model.predict(X) == self.classes_[1], 1, 0)
                votes[np.arange(X.shape[0]), pred_code] += 1.0
            frac = votes / len(self.base_models_)
            tied = frac[:, 0] == frac[:, 1]
            if tied.any():
                avg_p1 = averaged.mean(axis=1)
                frac[tied, 1] = np.where(avg_p1[tied] >= 0.5, frac[tied, 1] + 1e-9,
                                         frac[tied, 1])
                frac = frac / frac.sum(axis=1, keepdims=True)
            return frac
        if self.variant == "averaging":
            p1 = self._meta_features(self.base_models_, X).mean(axis=1)
            return np.column_stack([1.0 - p1, p1])
        if self.variant == "rank_average":
            scores = self._average_ranks(X)
            return np.column_stack([1.0 - scores, scores])
        if self.variant == "oof":
            p1 = self.meta_.predict_proba1(self._oof_meta_features(X))
        else:
            p1 = self.meta_.predict_proba1(
                self._meta_features(self.base_models_, X))
        return np.column_stack([1.0 - p1, p1])

    @staticmethod
    def _batch_ranks(meta):
        ranks = np.empty_like(meta, dtype=float)
        for col in range(meta.shape[1]):
            order = np.argsort(meta[:, col], kind="mergesort")
            ranks[order, col] = (np.arange(meta.shape[0]) + 1) / (
                meta.shape[0] + 1)
        return ranks.mean(axis=1)

    def _average_ranks(self, X):
        return self._batch_ranks(self._meta_features(self.base_models_, X))

    def predict(self, X):
        """Predicted labels (classification) or values (regression)."""
        self._check_fitted()
        X = self._check_X(X)
        if self.variant == "rank_average" and self.task == "regression":
            scores = self._average_ranks(X)
            grid = np.linspace(0.0, 1.0, self._rank_reference_.size)
            return np.interp(scores, grid, self._rank_reference_)
        if self.task == "regression":
            if self.variant == "oof":
                return self.meta_.predict(self._oof_meta_features(X))
            if self.variant in ("stacking", "blending"):
                return self.meta_.predict(
                    self._meta_features(self.base_models_, X))
            return self._meta_features(self.base_models_, X).mean(axis=1)
        if self.variant == "rank_average":
            scores = self._average_ranks(X)
            return np.where(scores >= self._rank_threshold_,
                            self.classes_[1], self.classes_[0])
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y):
        """Accuracy (classification) or R^2 (regression)."""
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
    n = 300

    X = rng.uniform(-1.5, 1.5, size=(n, 2))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 1.0).astype(int)
    y[rng.random(n) < 0.08] ^= 1
    Xt = rng.uniform(-1.5, 1.5, size=(500, 2))
    yt = ((Xt[:, 0] ** 2 + Xt[:, 1] ** 2) > 1.0).astype(int)

    results = {}
    for variant in VARIANTS:
        model = Stacking(variant, seed=1).fit(X, y)
        test_acc = float(np.mean(model.predict(Xt) == yt))
        train_acc = float(np.mean(model.predict(X) == y))
        results[variant] = (model, train_acc, test_acc)
        print(f"stacking: {variant:13s} train {train_acc:.3f} test {test_acc:.3f}")
        assert test_acc > 0.82, (variant, test_acc)

    # --- OOF predictions are honest: recompute fold 0 by hand ---
    stack = results["stacking"][0]
    assert stack.oof_predictions_.shape == (n, 4), stack.oof_predictions_.shape
    folds = fold_assignment(n, 5, 1)
    fold0 = np.nonzero(folds == 0)[0]
    prototypes = make_default_learners("classification")
    manual = []
    for proto in prototypes:
        learner = copy.deepcopy(proto)
        learner.fit(X[folds != 0], y[folds != 0])
        manual.append(learner.predict_proba(X[fold0])[:, 1])
    manual = np.column_stack(manual)
    assert np.allclose(manual, stack.oof_predictions_[fold0]), "OOF leakage"
    oof_simple = stack.oof_predictions_.mean(axis=1)
    oof_acc = float(np.mean((oof_simple >= 0.5) == (y == 1)))
    in_sample = np.column_stack(
        [m.predict_proba(X)[:, 1] for m in stack.base_models_]).mean(axis=1)
    in_acc = float(np.mean((in_sample >= 0.5) == (y == 1)))
    test_acc_stack = results["stacking"][2]
    print(f"stacking: fold-0 OOF recomputation matches exactly; "
          f"OOF acc {oof_acc:.3f} vs in-sample {in_acc:.3f} "
          f"vs test {test_acc_stack:.3f}")
    assert in_acc >= oof_acc
    assert abs(oof_acc - test_acc_stack) < abs(in_acc - test_acc_stack) + 0.05

    # --- oof keeps fold models; stacking refits on all data ---
    oof_model = results["oof"][0]
    assert len(oof_model.fold_models_) == 5
    assert all(len(fm) == 4 for fm in oof_model.fold_models_)
    assert len(stack.base_models_) == 4
    assert oof_model.oof_predictions_.shape == (n, 4)

    # --- blending trains base learners on a strict subset ---
    blend = results["blending"][0]
    assert blend.blend_train_size_ < n
    assert blend.blend_predictions_.shape[0] == n - blend.blend_train_size_
    print(f"stacking: blending base models saw {blend.blend_train_size_}/{n} rows")

    # --- regression smoke test for the meta path ---
    def f(values):
        return np.sin(1.5 * values[:, 0]) + 0.5 * values[:, 1] ** 2

    Xr = rng.uniform(-2.0, 2.0, size=(n, 2))
    yr = f(Xr) + rng.normal(0.0, 0.15, size=n)
    Xrt = rng.uniform(-2.0, 2.0, size=(500, 2))
    yrt = f(Xrt) + rng.normal(0.0, 0.15, size=500)
    for variant in ("averaging", "stacking", "rank_average"):
        model = Stacking(variant, task="regression", seed=2).fit(Xr, yr)
        r2 = model.score(Xrt, yrt)
        print(f"stacking: regression {variant:13s} test R^2 {r2:.3f}")
        assert r2 > 0.7, (variant, r2)

    refused = 0
    bad_calls = [
        lambda: Stacking("majority"),
        lambda: Stacking(task="clustering"),
        lambda: Stacking("voting", task="regression"),
        lambda: Stacking(learners=[]),
        lambda: Stacking(learners=[object()]),
        lambda: Stacking(n_folds=0),
        lambda: Stacking(blend_fraction=0.0),
        lambda: Stacking(blend_fraction=1.0),
        lambda: Stacking(meta_alpha=-1.0),
        lambda: Stacking(seed=-1),
        lambda: Stacking().fit(X, y[:3]),
        lambda: Stacking().fit(X, rng.integers(0, 3, size=n)),
        lambda: Stacking().predict(X),
        lambda: Stacking(learners=make_default_learners("regression"))
        .fit(Xr, yr).predict_proba(Xr),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"stacking: malformed calls refused {refused}/{len(bad_calls)}")
    print("stacking demo passed")


if __name__ == "__main__":
    main()
