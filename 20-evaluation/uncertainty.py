"""Uncertainty estimation — epistemic and aleatoric error, decomposed.

Chapter:   20-evaluation
Companion: uncertainty.md
Tier 2 · 6 variants: mc_dropout, deep_ensembles, quantile_regression,
evidential, gaussian_process, swag

A point prediction hides two different failures. Epistemic uncertainty says
"the model has not seen enough data here" and shrinks with more data;
aleatoric uncertainty says "the world is noisy here" and does not. The
variants read the split differently:

    mc_dropout          one net, dropout left on at prediction time
    deep_ensembles      several independently trained nets, spread across them
    quantile_regression pinball-loss quantiles; width is aleatoric by design
    evidential          a Normal-Inverse-Gamma head with closed-form split
    gaussian_process    exact GP posterior: latent variance + noise variance
    swag                Gaussian fitted to SGD iterates along one trajectory

`fit(X, y)` takes `X` of shape `(n, d)` and `y` of shape `(n,)`.
`predict(X)` returns `(mean, total_std)`, each `(n_test,)`.
`decompose(X)` returns a dict with `mean`, `epistemic`, `aleatoric` and
`total` (standard deviations, not variances) plus `variance_*` counterparts
under the keys `epistemic_var` and `aleatoric_var`.
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = (
    "mc_dropout",
    "deep_ensembles",
    "quantile_regression",
    "evidential",
    "gaussian_process",
    "swag",
)


# --------------------------------------------------------------------------- #
# Validation and small helpers
# --------------------------------------------------------------------------- #
def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if int(value) < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


def _check_xy(X, y) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n, d)")
    if y.ndim != 1:
        raise ValueError("y must be a 1-D array of shape (n,)")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    if X.shape[0] < 20:
        raise ValueError("uncertainty estimation needs at least 20 rows")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    return X, y


def _augment(X: np.ndarray) -> np.ndarray:
    return np.column_stack([X, np.ones(X.shape[0])])


def _ridge_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    A = _augment(X)
    pen = ridge * np.eye(A.shape[1])
    pen[-1, -1] = 0.0
    return np.linalg.solve(A.T @ A + pen, A.T @ y)


def _nelder_mead(fun, x0: np.ndarray, step=0.2, iters: int = 1200) -> np.ndarray:
    """Nelder-Mead simplex (step may be scalar or per-coordinate)."""
    x0 = np.asarray(x0, dtype=float)
    steps = (
        np.full(x0.size, float(step))
        if np.ndim(step) == 0
        else np.asarray(step, dtype=float)
    )
    simplex = [x0.copy()]
    for i in range(x0.size):
        point = x0.copy()
        point[i] += steps[i]
        simplex.append(point)
    vals = np.array([fun(p) for p in simplex])
    for _ in range(iters):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = vals[order]
        if np.max(np.abs(vals[1:] - vals[0])) < 1e-11:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        f_ref = fun(reflected)
        if f_ref < vals[0]:
            expanded = centroid + 2.0 * (centroid - simplex[-1])
            f_exp = fun(expanded)
            if f_exp < f_ref:
                simplex[-1], vals[-1] = expanded, f_exp
            else:
                simplex[-1], vals[-1] = reflected, f_ref
        elif f_ref < vals[-2]:
            simplex[-1], vals[-1] = reflected, f_ref
        else:
            contracted = centroid + 0.5 * (simplex[-1] - centroid)
            f_con = fun(contracted)
            if f_con < vals[-1]:
                simplex[-1], vals[-1] = contracted, f_con
            else:
                for i in range(1, x0.size + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = fun(simplex[i])
    return simplex[int(np.argmin(vals))]


def _pinball(y: np.ndarray, pred: np.ndarray, tau: float) -> float:
    resid = y - pred
    return float(np.mean(np.where(resid >= 0.0, tau * resid, (tau - 1.0) * resid)))


def _digamma(x: np.ndarray) -> np.ndarray:
    """Digamma by recurrence up to x >= 8, then the asymptotic series."""
    x = np.asarray(x, dtype=float).copy()
    out = np.zeros_like(x)
    for _ in range(12):
        small = x < 8.0
        out[small] -= 1.0 / x[small]
        x[small] += 1.0
        if not np.any(small):
            break
    inv = 1.0 / x
    inv2 = inv * inv
    out += np.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0)
    )
    return out


# --------------------------------------------------------------------------- #
# Small MLP (shared by mc_dropout, deep_ensembles, swag)
# --------------------------------------------------------------------------- #
def _mlp_init(rng: np.random.Generator, d: int, hidden: int) -> dict:
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / d), (d, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, 1)),
        "b2": np.zeros(1),
    }


def _mlp_forward(params, X, rng=None, dropout: float = 0.0):
    pre = X @ params["W1"] + params["b1"]
    hidden = np.maximum(pre, 0.0)
    mask = None
    if dropout > 0.0 and rng is not None:
        keep = 1.0 - dropout
        mask = (rng.random(hidden.shape) < keep).astype(float) / keep
        hidden = hidden * mask
    out = hidden @ params["W2"] + params["b2"]
    return out[:, 0], (X, pre, hidden, mask)


def _mlp_backward(params, cache, dout):
    X, pre, hidden, mask = cache
    grads = {"W2": hidden.T @ dout[:, None], "b2": np.array([dout.sum()])}
    dhidden = dout[:, None] @ params["W2"].T
    if mask is not None:
        dhidden = dhidden * mask
    dpre = dhidden * (pre > 0.0)
    grads["W1"] = X.T @ dpre
    grads["b1"] = dpre.sum(axis=0)
    return grads


def _adam_train(params, X, y, rng, iters, lr, dropout=0.0):
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(val) for k, val in params.items()}
    for t in range(1, iters + 1):
        pred, cache = _mlp_forward(params, X, rng, dropout)
        dout = 2.0 * (pred - y) / y.size
        grads = _mlp_backward(params, cache, dout)
        for k in params:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            step = lr * (m[k] / (1.0 - 0.9**t)) / (
                np.sqrt(v[k] / (1.0 - 0.999**t)) + 1e-8
            )
            params[k] -= step
    return params


def _copy_params(params) -> dict:
    return {k: val.copy() for k, val in params.items()}


# --------------------------------------------------------------------------- #
# Estimator
# --------------------------------------------------------------------------- #
class Uncertainty:
    """Uncertainty decomposition under one of six constructions.

    Parameters
    ----------
    variant : one of VARIANTS
    seed : int, default 0
    hidden : int, default 16
        Hidden width of the MLP variants.
    n_members : int, default 5
        Ensemble size for `deep_ensembles`.
    mc_samples : int, default 30
        Stochastic passes / weight samples for `mc_dropout` and `swag`.
    iters : int, default 300
        Full-batch Adam iterations for the MLP variants.
    lr : float, default 0.01
        Adam step size.
    dropout : float, default 0.2
        Dropout rate for `mc_dropout`; must lie in [0, 1).
    bootstrap : bool, default True
        Resample rows per member for `deep_ensembles`.
    evidential_reg : float, default 0.01
        Evidence regulariser weight for the evidential NLL.
    """

    def __init__(
        self,
        variant: str = "deep_ensembles",
        seed: int = 0,
        *,
        hidden: int = 16,
        n_members: int = 5,
        mc_samples: int = 30,
        iters: int = 300,
        lr: float = 0.01,
        dropout: float = 0.2,
        bootstrap: bool = True,
        evidential_reg: float = 0.01,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if isinstance(dropout, bool):
            raise ValueError("dropout must lie in [0, 1)")
        dropout_value = float(dropout)
        if not np.isfinite(dropout_value) or not 0.0 <= dropout_value < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        self.variant = variant
        self.seed = _seed(seed)
        self.hidden = _positive_int(hidden, "hidden")
        self.n_members = _positive_int(n_members, "n_members")
        self.mc_samples = _positive_int(mc_samples, "mc_samples")
        self.iters = _positive_int(iters, "iters")
        self.lr = _positive_float(lr, "lr")
        self.dropout = dropout_value
        self.bootstrap = bool(bootstrap)
        if not np.isfinite(evidential_reg) or evidential_reg < 0.0:
            raise ValueError("evidential_reg must be non-negative")
        self.evidential_reg = float(evidential_reg)
        self.params_list_: list[dict] | None = None

    # -- standardisation --------------------------------------------------- #
    def _standardise_fit(self, X, y) -> None:
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0)
        self.x_std_[self.x_std_ < 1e-12] = 1.0
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0

    def _standardise_X(self, X) -> np.ndarray:
        return (X - self.x_mean_) / self.x_std_

    # -- fits -------------------------------------------------------------- #
    def fit(self, X, y) -> Uncertainty:
        """Fit on `X` shape `(n, d)`, `y` shape `(n,)`."""
        X, y = _check_xy(X, y)
        self.n_features_in_ = X.shape[1]
        self._standardise_fit(X, y)
        Xs = self._standardise_X(X)
        ys = (y - self.y_mean_) / self.y_std_
        rng = np.random.default_rng(self.seed)
        if self.variant == "mc_dropout":
            self._fit_mc_dropout(Xs, ys, rng)
        elif self.variant == "deep_ensembles":
            self._fit_ensembles(Xs, ys, rng)
        elif self.variant == "swag":
            self._fit_swag(Xs, ys, rng)
        elif self.variant == "quantile_regression":
            self._fit_quantiles(X, y)
        elif self.variant == "evidential":
            self._fit_evidential(X, y)
        else:
            self._fit_gp(Xs, ys)
        return self

    def _resid_std(self, Xs, ys) -> float:
        if self.variant == "deep_ensembles":
            preds = np.stack(
                [_mlp_forward(p, Xs)[0] for p in self.params_list_]
            )
            pred = preds.mean(axis=0)
        else:
            pred = _mlp_forward(self.params_list_[0], Xs)[0]
        return float(np.std(ys - pred) * self.y_std_)

    def _fit_mc_dropout(self, Xs, ys, rng) -> None:
        params = _mlp_init(rng, Xs.shape[1], self.hidden)
        params = _adam_train(
            params, Xs, ys, rng, self.iters, self.lr, dropout=self.dropout
        )
        self.params_list_ = [params]
        self.aleatoric_std_ = self._resid_std(Xs, ys)

    def _fit_ensembles(self, Xs, ys, rng) -> None:
        n = Xs.shape[0]
        members = []
        for _ in range(self.n_members):
            child = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            idx = child.integers(0, n, n) if self.bootstrap else np.arange(n)
            params = _mlp_init(child, Xs.shape[1], self.hidden)
            params = _adam_train(
                params, Xs[idx], ys[idx], child, self.iters, self.lr
            )
            members.append(params)
        self.params_list_ = members
        self.aleatoric_std_ = self._resid_std(Xs, ys)

    def _fit_swag(self, Xs, ys, rng) -> None:
        params = _mlp_init(rng, Xs.shape[1], self.hidden)
        params = _adam_train(params, Xs, ys, rng, self.iters, self.lr)
        # Constant-lr SGD phase; collect snapshots for the Gaussian fit.
        snapshots = []
        sgd_iters = max(60, self.iters // 2)
        for t in range(sgd_iters):
            pred, cache = _mlp_forward(params, Xs)
            dout = 2.0 * (pred - ys) / ys.size
            grads = _mlp_backward(params, cache, dout)
            for k in params:
                params[k] -= 0.08 * grads[k]
            if t >= sgd_iters // 2 and t % 5 == 0:
                snapshots.append(_copy_params(params))
        if not snapshots:
            snapshots.append(_copy_params(params))
        self.swag_mean_ = {
            k: np.mean([s[k] for s in snapshots], axis=0) for k in params
        }
        self.swag_std_ = {
            k: np.std([s[k] for s in snapshots], axis=0) for k in params
        }
        self.aleatoric_std_ = float(
            np.std(ys - _mlp_forward(params, Xs)[0]) * self.y_std_
        )
        self.params_list_ = [params]

    def _basis(self, X: np.ndarray) -> np.ndarray:
        """[1, x, x^2] basis on standardised inputs (for linear variants)."""
        Xs = self._standardise_X(X)
        return np.column_stack([np.ones(X.shape[0]), Xs, Xs**2])

    def _fit_quantiles(self, X, y) -> None:
        self.quantile_coefs_ = {}
        B = self._basis(X)
        for tau in (0.1, 0.5, 0.9):
            # Basis already carries the intercept; reuse pinball + NM.
            start = np.linalg.lstsq(B, y, rcond=None)[0]
            resid = y - B @ start
            start = start.copy()
            start[0] += float(np.quantile(resid, tau))

            def loss(w, tau=tau):
                return _pinball(y, B @ w, tau) + 1e-5 * float(np.sum(w[1:] ** 2))

            step = np.full(B.shape[1], 0.1)
            step[0] = 0.2
            self.quantile_coefs_[tau] = _nelder_mead(loss, start, step, 900)

    def _nig_outputs(self, raw: np.ndarray):
        mu = raw[:, 0]
        # nu = 1 + exp(.) floors the pseudo-count at 1 (see .md, failure
        # modes): an unfloored head can drive nu -> 0 and explode the
        # epistemic variance beta / (nu (alpha - 1)).
        nu = 1.0 + np.exp(np.clip(raw[:, 1], -8.0, 6.0))
        alpha = 1.0 + np.exp(np.clip(raw[:, 2], -8.0, 6.0))
        beta = np.exp(np.clip(raw[:, 3], -10.0, 6.0))
        return mu, nu, alpha, beta

    def _fit_evidential(self, X, y) -> None:
        # A shared-hidden-layer MLP with a four-output NIG head, trained
        # by Adam on the NIG negative log-likelihood plus the evidence
        # regulariser. Analytic output gradients (checked against finite
        # differences in development) are backpropagated by hand.
        Xs = self._standardise_X(X)
        ys = (y - self.y_mean_) / self.y_std_
        rng = np.random.default_rng(self.seed + 4242)
        d, h = Xs.shape[1], self.hidden
        params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / d), (d, h)),
            "b1": np.zeros(h),
            "W2": rng.normal(0.0, 0.1 / np.sqrt(h), (h, 4)),
            "b2": np.array([0.0, 0.0, math.log(2.0), math.log(0.5)]),
        }
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(val) for k, val in params.items()}
        lam = self.evidential_reg
        n = ys.size
        for t in range(1, 701):
            pre = Xs @ params["W1"] + params["b1"]
            hidden = np.maximum(pre, 0.0)
            raw = hidden @ params["W2"] + params["b2"]
            mu, nu, alpha, beta = self._nig_outputs(raw)
            # Marginalising the NIG gives a Student-t predictive with
            # q = r^2 nu / (2 beta (nu+1)); the gradients below are the
            # exact derivatives of its NLL (finite-difference checked).
            r = ys - mu
            abs_r = np.abs(r)
            share = nu / (nu + 1.0)
            q = r**2 * share / (2.0 * beta)
            scale_t = (alpha + 0.5) / (1.0 + q)
            d_mu = scale_t * (-r * share / beta) - lam * np.sign(r) * (
                2.0 * nu + alpha
            )
            d_nu = (
                -0.5 / (nu * (nu + 1.0))
                + scale_t * (r**2 / (2.0 * beta * (nu + 1.0) ** 2))
                + lam * abs_r * 2.0
            )
            d_alpha = (
                _digamma(alpha)
                - _digamma(alpha + 0.5)
                + np.log1p(q)
                + lam * abs_r
            )
            d_beta = 0.5 / beta - scale_t * q / beta
            D = np.column_stack(
                [
                    d_mu,
                    d_nu * (nu - 1.0),
                    d_alpha * (alpha - 1.0),
                    d_beta * beta,
                ]
            ) / n
            grads = {
                "W2": hidden.T @ D,
                "b2": D.sum(axis=0),
                "W1": Xs.T @ ((D @ params["W2"].T) * (pre > 0.0)),
                "b1": ((D @ params["W2"].T) * (pre > 0.0)).sum(axis=0),
            }
            for k in params:
                grad = np.clip(grads[k], -20.0, 20.0)
                m_adam[k] = 0.9 * m_adam[k] + 0.1 * grad
                v_adam[k] = 0.999 * v_adam[k] + 0.001 * grad**2
                params[k] -= self.lr * (
                    m_adam[k] / (1.0 - 0.9**t)
                ) / (np.sqrt(v_adam[k] / (1.0 - 0.999**t)) + 1e-8)
        self.evidential_params_ = params

    def _evidential_predict(self, X):
        Xs = self._standardise_X(X)
        p = self.evidential_params_
        hidden = np.maximum(Xs @ p["W1"] + p["b1"], 0.0)
        raw = hidden @ p["W2"] + p["b2"]
        mu_s, nu, alpha, beta_s = self._nig_outputs(raw)
        mean = mu_s * self.y_std_ + self.y_mean_
        beta = beta_s * self.y_std_**2
        return mean, nu, alpha, beta

    def _fit_gp(self, Xs, ys) -> None:
        n = Xs.shape[0]
        if n > 800:
            raise ValueError("exact GP here is O(n^3); use n <= 800 rows")
        self.X_train_ = Xs.copy()
        self.y_train_std_ = ys.copy()
        sq = (
            np.sum(Xs**2, axis=1)[:, None]
            + np.sum(Xs**2, axis=1)[None, :]
            - 2.0 * (Xs @ Xs.T)
        )
        sq = np.maximum(sq, 0.0)
        best = None
        for length in (0.4, 0.8, 1.4, 2.2, 3.2):
            K = np.exp(-0.5 * sq / length**2)
            for noise in (1e-4, 0.01, 0.05, 0.2):
                try:
                    L = np.linalg.cholesky(K + (noise + 1e-10) * np.eye(n))
                except np.linalg.LinAlgError:
                    continue
                alpha_vec = np.linalg.solve(
                    L.T, np.linalg.solve(L, ys)
                )
                ll = -0.5 * float(ys @ alpha_vec) - float(
                    np.sum(np.log(np.diag(L)))
                )
                if best is None or ll > best[0]:
                    best = (ll, length, noise, L, alpha_vec)
        if best is None:
            raise ValueError("GP Cholesky failed for every hyperparameter pair")
        _, self.gp_length_, self.gp_noise_, self.gp_L_, self.gp_alpha_ = best

    # -- prediction -------------------------------------------------------- #
    def _check_fitted(self) -> None:
        if self.params_list_ is None and self.variant in (
            "mc_dropout", "deep_ensembles", "swag"
        ):
            raise RuntimeError("call fit before predicting")
        if self.variant == "quantile_regression" and not hasattr(
            self, "quantile_coefs_"
        ):
            raise RuntimeError("call fit before predicting")
        if self.variant == "evidential" and not hasattr(
            self, "evidential_params_"
        ):
            raise RuntimeError("call fit before predicting")
        if self.variant == "gaussian_process" and not hasattr(
            self, "gp_alpha_"
        ):
            raise RuntimeError("call fit before predicting")

    def decompose(self, X) -> dict[str, np.ndarray]:
        """Return mean and epistemic/aleatoric standard deviations.

        Keys: `mean`, `epistemic`, `aleatoric`, `total`, each `(n_test,)`,
        plus `epistemic_var` and `aleatoric_var`.
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have shape (n_test, {self.n_features_in_})"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        if self.variant in ("mc_dropout", "deep_ensembles", "swag"):
            mean_s, epi_s = self._mlp_decompose(X)
            mean = mean_s * self.y_std_ + self.y_mean_
            epi = epi_s * self.y_std_
            alea = np.full(X.shape[0], self.aleatoric_std_)
        elif self.variant == "quantile_regression":
            B = self._basis(X)
            q10 = B @ self.quantile_coefs_[0.1]
            mean = B @ self.quantile_coefs_[0.5]
            q90 = B @ self.quantile_coefs_[0.9]
            alea = np.maximum(q90 - q10, 0.0) / 2.5631
            epi = np.zeros(X.shape[0])
        elif self.variant == "evidential":
            mean, nu, alpha, beta = self._evidential_predict(X)
            alea_var = beta / np.maximum(alpha - 1.0, 1e-9)
            epi_var = alea_var / np.maximum(nu, 1e-9)
            epi, alea = np.sqrt(epi_var), np.sqrt(alea_var)
        else:  # gaussian_process
            mean_s, latent_var = self._gp_predict(X)
            mean = mean_s * self.y_std_ + self.y_mean_
            epi = np.sqrt(np.maximum(latent_var, 0.0)) * self.y_std_
            alea = np.full(
                X.shape[0], math.sqrt(self.gp_noise_) * self.y_std_
            )
        total = np.sqrt(epi**2 + alea**2)
        return {
            "mean": mean,
            "epistemic": epi,
            "aleatoric": alea,
            "total": total,
            "epistemic_var": epi**2,
            "aleatoric_var": alea**2,
        }

    def _mlp_decompose(self, X):
        Xs = self._standardise_X(X)
        rng = np.random.default_rng(self.seed + 7919)
        if self.variant == "mc_dropout":
            params = self.params_list_[0]
            preds = np.stack(
                [
                    _mlp_forward(params, Xs, rng, self.dropout)[0]
                    for _ in range(self.mc_samples)
                ]
            )
        elif self.variant == "deep_ensembles":
            preds = np.stack(
                [_mlp_forward(p, Xs)[0] for p in self.params_list_]
            )
        else:  # swag: sample weights from the diagonal Gaussian
            preds = []
            for _ in range(self.mc_samples):
                sampled = {
                    k: self.swag_mean_[k]
                    + self.swag_std_[k] * rng.normal(size=self.swag_mean_[k].shape)
                    for k in self.swag_mean_
                }
                preds.append(_mlp_forward(sampled, Xs)[0])
            preds = np.stack(preds)
        return preds.mean(axis=0), preds.std(axis=0)

    def _gp_predict(self, X):
        Xs = self._standardise_X(X)
        sq = (
            np.sum(Xs**2, axis=1)[:, None]
            + np.sum(self.X_train_**2, axis=1)[None, :]
            - 2.0 * (Xs @ self.X_train_.T)
        )
        K_star = np.exp(-0.5 * np.maximum(sq, 0.0) / self.gp_length_**2)
        mean = K_star @ self.gp_alpha_
        sol = np.linalg.solve(self.gp_L_, K_star.T)
        var = 1.0 - np.sum(sol**2, axis=0)
        return mean, np.maximum(var, 0.0)

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean, total_std)`, each of shape `(n_test,)`."""
        out = self.decompose(X)
        return out["mean"], out["total"]


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def _gen(rng: np.random.Generator, n: int, lo: float, hi: float):
    X = rng.uniform(lo, hi, size=(n, 1))
    sigma = 0.15 + 0.15 * np.abs(X[:, 0])
    y = np.sin(1.5 * X[:, 0]) + sigma * rng.normal(size=n)
    return X, y


def main() -> None:
    rng = np.random.default_rng(0)
    X, y = _gen(rng, 180, -2.0, 2.0)
    Xte, yte = _gen(np.random.default_rng(1), 600, -2.0, 2.0)
    Xood, _ = _gen(np.random.default_rng(2), 300, 3.0, 4.5)

    for variant in VARIANTS:
        model = Uncertainty(variant, seed=0, iters=250).fit(X, y)
        out = model.decompose(Xte)
        mean, total = out["mean"], out["total"]
        rmse = float(np.sqrt(np.mean((mean - yte) ** 2)))
        lo = mean - 1.645 * total
        hi = mean + 1.645 * total
        cov90 = float(np.mean((yte >= lo) & (yte <= hi)))
        out_ood = model.decompose(Xood)
        epi_in = float(np.mean(out["epistemic"]))
        epi_out = float(np.mean(out_ood["epistemic"]))
        alea = float(np.mean(out["aleatoric"]))
        print(f"uncertainty: {variant:20s} rmse {rmse:.3f} cov90 {cov90:.3f} "
              f"epi in {epi_in:.3f} ood {epi_out:.3f} alea {alea:.3f} "
              f"total in {float(np.mean(total)):.3f}")
        assert rmse < 0.55, (variant, rmse)
        assert 0.55 <= cov90 <= 0.995, (variant, cov90)
        assert np.all(total > 0.0)
        if variant in ("gaussian_process", "deep_ensembles", "mc_dropout"):
            assert epi_out > 1.3 * epi_in, (variant, epi_in, epi_out)
        if variant == "gaussian_process":
            assert epi_out > 0.5 * model.y_std_, epi_out
        if variant == "quantile_regression":
            width_in = float(np.mean(total))
            width_out = float(np.mean(out_ood["total"]))
            assert width_out > width_in, (width_in, width_out)
        if variant == "evidential":
            assert float(np.mean(out_ood["total"])) > float(np.mean(total))

    # --- uncertainty should rank errors: high-std points err more ---
    model = Uncertainty("deep_ensembles", seed=0, iters=250).fit(X, y)
    mean, total = model.predict(Xte)
    err = np.abs(mean - yte)
    hi_mask = total >= np.median(total)
    err_hi = float(np.mean(err[hi_mask]))
    err_lo = float(np.mean(err[~hi_mask]))
    assert err_hi > err_lo, (err_hi, err_lo)
    print(f"uncertainty: deep ensembles MAE high-std {err_hi:.3f} vs "
          f"low-std {err_lo:.3f}")

    # --- GP: latent (epistemic) variance saturates far from the data ---
    gp = Uncertainty("gaussian_process", seed=0).fit(X, y)
    far = gp.decompose(np.array([[8.0], [-8.0]]))
    assert np.all(far["epistemic"] > 0.8 * gp.y_std_), far["epistemic"]
    print(f"uncertainty: gp epistemic sd at |x|=8 is "
          f"{float(np.mean(far['epistemic'])):.3f} (y sd {gp.y_std_:.3f})")

    # --- determinism ---
    a = Uncertainty("mc_dropout", seed=5, iters=60).fit(X, y)
    b = Uncertainty("mc_dropout", seed=5, iters=60).fit(X, y)
    ma, sa = a.predict(Xte[:20])
    mb, sb = b.predict(Xte[:20])
    assert np.array_equal(ma, mb) and np.array_equal(sa, sb)

    refused = 0
    bad_calls = [
        lambda: Uncertainty(variant="unknown"),
        lambda: Uncertainty(seed=-1),
        lambda: Uncertainty(hidden=0),
        lambda: Uncertainty(n_members=0),
        lambda: Uncertainty(mc_samples=0),
        lambda: Uncertainty(iters=0),
        lambda: Uncertainty(lr=0.0),
        lambda: Uncertainty(dropout=1.0),
        lambda: Uncertainty(dropout=-0.1),
        lambda: Uncertainty("deep_ensembles").fit(X[:10], y[:10]),
        lambda: Uncertainty("deep_ensembles").fit(X, y[:-1]),
        lambda: Uncertainty("deep_ensembles").predict(Xte),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"uncertainty: deterministic mc-dropout refit and {refused}/"
          f"{len(bad_calls)} malformed calls refused")
    print("uncertainty demo passed")


if __name__ == "__main__":
    main()
