"""Partial least squares — PLS1, PLS2, NIPALS, SIMPLS and kernel PLS.

Chapter:   02-linear-models
Companion: pls.md
Tier 3 · 5 variants: pls1, pls2, nipals, simpls, kernel_pls
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("pls1", "pls2", "nipals", "simpls", "kernel_pls")


def _positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


class PLSRegression:
    """PLS regression by latent components, centred (optionally scaled).

    Parameters
    ----------
    variant : one of VARIANTS
        `pls1` fits each output separately by the closed-form weight
        w proportional to X^T y at every component. `pls2` fits joint
        components for multivariate Y by the NIPALS iteration.
        `nipals` is that iteration exposed directly (it agrees with
        `pls2`). `simpls` extracts the same joint components from the
        SVD of the cross-covariance X^T Y (de Jong). `kernel_pls`
        works with Gram matrices X X^T and Y Y^T, recovering scores
        without the wide X, then maps back through the stored X.
    n_components : int, default 2
        Number of latent components.
    scale : bool, default False
        Standardise columns of X by their standard deviation.
    max_iter : int, default 500
        Inner power iterations for NIPALS / kernel PLS.
    tol : float, default 1e-10
        Inner-iteration convergence tolerance.
    """

    def __init__(
        self,
        variant: str = "pls1",
        n_components: int = 2,
        *,
        scale: bool = False,
        max_iter: int = 500,
        tol: float = 1e-10,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"variant must be one of {VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self.n_components = _positive_int(n_components, "n_components")
        if not isinstance(scale, bool):
            raise ValueError("scale must be a boolean")
        self.scale = scale
        self.max_iter = _positive_int(max_iter, "max_iter")
        if isinstance(tol, bool) or float(tol) <= 0:
            raise ValueError("tol must be positive")
        self.tol = float(tol)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.W_: object = None
        self.loadings_: np.ndarray | None = None
        self.y_loadings_: np.ndarray | None = None
        self.scores_: object = None
        self.x_mean_: np.ndarray | None = None
        self.y_mean_: np.ndarray | None = None

    # -- component extraction --------------------------------------------- #
    def _coef_from(self, W, P, Q) -> np.ndarray:
        middle = np.linalg.solve(P.T @ W, Q.T)
        return W @ middle

    def _nipals_components(self, Xc, Yc):
        n, d = Xc.shape
        m = Yc.shape[1]
        k = self.n_components
        Xr, Yr = Xc.copy(), Yc.copy()
        W = np.zeros((d, k))
        P = np.zeros((d, k))
        Q = np.zeros((m, k))
        for a in range(k):
            j0 = int(np.argmax(np.sum(Yr**2, axis=0)))
            u = Yr[:, j0].copy()
            if np.linalg.norm(u) < 1e-14:
                raise RuntimeError("NIPALS hit a zero residual output")
            w = t = q = None
            for _ in range(self.max_iter):
                w_raw = Xr.T @ u
                nw = np.linalg.norm(w_raw)
                if nw < 1e-14:
                    raise RuntimeError("NIPALS hit a zero X weight")
                w = w_raw / nw
                t = Xr @ w
                nt = float(t @ t)
                if nt < 1e-14:
                    raise RuntimeError("NIPALS hit a zero score vector")
                q_raw = Yr.T @ t
                nq = np.linalg.norm(q_raw)
                if nq < 1e-14:
                    raise RuntimeError("NIPALS hit a zero Y loading")
                q = q_raw / nq
                u_new = Yr @ q
                nu = np.linalg.norm(u_new)
                if nu < 1e-14:
                    raise RuntimeError("NIPALS hit a zero u vector")
                u_new = u_new / nu
                shift = np.linalg.norm(u_new - u)
                u = u_new
                if shift < self.tol:
                    break
            assert w is not None and t is not None
            p = Xr.T @ t / float(t @ t)
            q_load = Yr.T @ t / float(t @ t)
            W[:, a], P[:, a], Q[:, a] = w, p, q_load
            Xr = Xr - np.outer(t, p)
            Yr = Yr - np.outer(t, q_load)
        return W, P, Q

    def _simpls_components(self, Xc, Yc):
        n, d = Xc.shape
        m = Yc.shape[1]
        k = self.n_components
        Xr, Yr = Xc.copy(), Yc.copy()
        W = np.zeros((d, k))
        P = np.zeros((d, k))
        Q = np.zeros((m, k))
        for a in range(k):
            U, _s, _Vt = np.linalg.svd(Xr.T @ Yr, full_matrices=False)
            w = U[:, 0].copy()
            if a:
                prev = P[:, :a]
                coef, *_ = np.linalg.lstsq(prev, w, rcond=None)
                w = w - prev @ coef
                nw = np.linalg.norm(w)
                if nw < 1e-10:
                    raise RuntimeError(
                        "SIMPLS weight collapsed; reduce n_components"
                    )
                w = w / nw
            t = Xr @ w
            tt = float(t @ t)
            if tt < 1e-14:
                raise RuntimeError("SIMPLS hit a zero score vector")
            p = Xr.T @ t / tt
            q = Yr.T @ t / tt
            W[:, a], P[:, a], Q[:, a] = w, p, q
            Xr = Xr - np.outer(t, p)
            Yr = Yr - np.outer(t, q)
        return W, P, Q

    def _kernel_coef(self, Xc, Yc):
        n, d = Xc.shape
        k = self.n_components
        K = Xc @ Xc.T
        Yr = Yc.copy()
        T = np.zeros((n, k))
        for a in range(k):
            j0 = int(np.argmax(np.sum(Yr**2, axis=0)))
            u = Yr[:, j0].copy()
            nu0 = np.linalg.norm(u)
            if nu0 < 1e-14:
                raise RuntimeError("kernel PLS hit a zero output")
            u = u / nu0
            t = np.zeros(n)
            for _ in range(self.max_iter):
                t_raw = K @ u
                nt = np.linalg.norm(t_raw)
                if nt < 1e-14:
                    raise RuntimeError("kernel PLS hit a zero score")
                t_new = t_raw / nt
                q_raw = Yr.T @ t_new
                u_raw = Yr @ q_raw
                nu = np.linalg.norm(u_raw)
                if nu < 1e-14:
                    raise RuntimeError("kernel PLS hit a zero u vector")
                u_new = u_raw / nu
                shift = np.linalg.norm(t_new - t)
                t, u = t_new, u_new
                if shift < self.tol:
                    break
            T[:, a] = t
            proj = np.eye(n) - np.outer(t, t)
            K = proj @ K @ proj
            Yr = Yr - np.outer(t, Yr.T @ t)
        gram_inv = np.linalg.pinv(T.T @ T)
        fitted = T @ (gram_inv @ T.T @ Yc)
        # Scores lie in the column space of X, so the primal PLS
        # coefficient is the minimum-norm map X -> fitted values.
        coef = np.linalg.pinv(Xc) @ fitted
        W_star = np.linalg.pinv(Xc) @ T
        return coef, W_star, T

    # -- fit / predict ----------------------------------------------------- #
    def fit(self, X, Y) -> PLSRegression:
        """Fit; X is (n, d), Y is (n,) or (n, m).

        coef_ has shape (d,) for a 1D Y and (d, m) otherwise;
        intercept_ matches ((m,) for 2D Y, scalar-shaped (1,) for 1D).
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n, d)")
        Yarr = np.asarray(Y, dtype=float)
        single = Yarr.ndim == 1
        if single:
            Yarr = Yarr.reshape(-1, 1)
        elif Yarr.ndim == 2 and Yarr.shape[1] == 1:
            single = True
            Yarr = Yarr.reshape(-1, 1)
        if Yarr.ndim != 2 or Yarr.shape[0] != X.shape[0]:
            raise ValueError("X and Y must share the same number of rows")
        n, d = X.shape
        m = Yarr.shape[1]
        if self.n_components > min(n, d):
            raise ValueError("n_components must not exceed min(n, d)")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Yarr))):
            raise ValueError("X and Y must be finite")
        self._single = single
        self.x_mean_ = X.mean(axis=0)
        self.y_mean_ = Yarr.mean(axis=0)
        Xc = X - self.x_mean_
        Yc = Yarr - self.y_mean_
        if self.scale:
            sd = X.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
        else:
            sd = np.ones(d)
        Xs = Xc / sd
        Ws: list[np.ndarray] = []
        coef_s = np.zeros((d, m))
        scores_list: list[np.ndarray] = []
        if self.variant == "pls1":
            for j in range(m):
                W, P, Q = self._nipals_components(Xs, Yc[:, [j]])
                coef_s[:, j] = self._coef_from(W, P, Q)[:, 0]
                Ws.append(W)
                W_star = W @ np.linalg.solve(P.T @ W, np.eye(W.shape[1]))
                scores_list.append(Xs @ W_star)
                if j == 0:
                    self.loadings_ = P
                    self.y_loadings_ = Q
            self.W_ = Ws if m > 1 else Ws[0]
            self.scores_ = scores_list if m > 1 else scores_list[0]
        elif self.variant in ("pls2", "nipals"):
            W, P, Q = self._nipals_components(Xs, Yc)
            coef_s = self._coef_from(W, P, Q)
            self.W_ = W
            self.loadings_ = P
            self.y_loadings_ = Q
            W_star = W @ np.linalg.solve(P.T @ W, np.eye(W.shape[1]))
            self.scores_ = Xs @ W_star
        elif self.variant == "simpls":
            W, P, Q = self._simpls_components(Xs, Yc)
            coef_s = self._coef_from(W, P, Q)
            self.W_ = W
            self.loadings_ = P
            self.y_loadings_ = Q
            W_star = W @ np.linalg.solve(P.T @ W, np.eye(W.shape[1]))
            self.scores_ = Xs @ W_star
        else:  # kernel_pls
            coef_s, W_star, T = self._kernel_coef(Xs, Yc)
            self.W_ = W_star
            self.loadings_ = Xs.T @ T @ np.linalg.pinv(T.T @ T)
            self.y_loadings_ = (np.linalg.pinv(T.T @ T) @ T.T @ Yc).T
            self.scores_ = T
        coef = coef_s / sd[:, None]
        self.coef_ = coef[:, 0] if single else coef
        intercept = self.y_mean_ - self.x_mean_ @ coef
        self.intercept_ = intercept if not single else intercept[:1]
        return self

    def predict(self, X) -> np.ndarray:
        """Predict; X is (n, d). Returns (n,) for 1D Y fits, else (n, m)."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("call fit before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n, d)")
        coef = np.asarray(self.coef_)
        if coef.ndim == 1:
            coef = coef.reshape(-1, 1)
        if X.shape[1] != coef.shape[0]:
            raise ValueError("X must have shape (n, d) with d fitted columns")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite")
        out = X @ coef + np.asarray(self.intercept_).ravel()[None, :]
        return out.ravel() if getattr(self, "_single", False) else out


def main() -> None:
    rng = np.random.default_rng(0)
    n, d, k_true = 160, 24, 3
    Z = rng.normal(size=(n, k_true))
    A = rng.normal(size=(k_true, d))
    X = Z @ A + 0.3 * rng.normal(size=(n, d))
    beta_latent = rng.normal(size=k_true)
    y = Z @ beta_latent + rng.normal(0, 0.5, size=n)
    Zt = rng.normal(size=(400, k_true))
    Xt = Zt @ A + 0.3 * rng.normal(size=(400, d))
    yt = Zt @ beta_latent + rng.normal(0, 0.5, size=400)

    # Univariate: pls1, nipals and simpls agree; kernel follows.
    preds = {}
    for variant in ("pls1", "nipals", "simpls", "kernel_pls"):
        model = PLSRegression(variant, n_components=3).fit(X, y)
        pred = model.predict(Xt)
        preds[variant] = pred
        rmse = float(np.sqrt(np.mean((pred - yt) ** 2)))
        print(f"{variant:12s} test RMSE {rmse:.3f} (noise sd 0.5)")
        assert rmse < 0.85, (variant, rmse)
    agree = float(np.abs(preds["pls1"] - preds["nipals"]).max())
    print(f"pls1 vs nipals max prediction diff: {agree:.2e}")
    assert agree < 1e-6, agree
    agree_s = float(np.abs(preds["pls1"] - preds["simpls"]).max())
    print(f"pls1 vs simpls max prediction diff: {agree_s:.2e}")
    assert agree_s < 1e-5, agree_s
    agree_k = float(np.abs(preds["pls1"] - preds["kernel_pls"]).max())
    print(f"pls1 vs kernel_pls max prediction diff: {agree_k:.3f}")
    assert agree_k < 0.05, agree_k

    # Multivariate Y: every joint variant recovers the latent map.
    B_true = rng.normal(size=(k_true, 2))
    Y = Z @ B_true + 0.3 * rng.normal(size=(n, 2))
    Yt = Zt @ B_true + 0.3 * rng.normal(size=(400, 2))
    mpreds = {}
    for variant in VARIANTS:
        model = PLSRegression(variant, n_components=3).fit(X, Y)
        pred = model.predict(Xt)
        mpreds[variant] = pred
        rmse = float(np.sqrt(np.mean((pred - Yt) ** 2)))
        print(f"multi {variant:12s} test RMSE {rmse:.3f} (noise sd 0.3)")
        assert rmse < 0.45, (variant, rmse)
    for variant in ("nipals", "simpls", "kernel_pls"):
        diff = float(
            np.abs(mpreds[variant] - mpreds["pls2"]).max()
        )
        print(f"multi pls2 vs {variant} max diff: {diff:.3f}")
        assert diff < 0.08, (variant, diff)

    # Noiseless exact low-rank case: three components reproduce Y.
    X_exact = Z @ A
    y_exact = Z @ rng.normal(size=k_true)
    exact = PLSRegression("pls2", n_components=3).fit(X_exact, y_exact)
    train_rmse = float(
        np.sqrt(np.mean((exact.predict(X_exact) - y_exact) ** 2))
    )
    print(f"noiseless rank-3 train RMSE with 3 components: {train_rmse:.2e}")
    assert train_rmse < 1e-6, train_rmse

    # More components never hurt training fit here; too many are refused.
    few = PLSRegression("pls1", n_components=1).fit(X, y)
    many = PLSRegression("pls1", n_components=6).fit(X, y)
    r_few = float(np.mean((few.predict(X) - y) ** 2))
    r_many = float(np.mean((many.predict(X) - y) ** 2))
    assert r_many <= r_few + 1e-9, (r_many, r_few)
    print(f"train MSE: 1 component {r_few:.3f}, 6 components {r_many:.3f}")

    refused = 0
    fitted = PLSRegression("pls1", n_components=2).fit(X, y)
    bad_calls = [
        lambda: PLSRegression(variant="cca"),
        lambda: PLSRegression(n_components=0),
        lambda: PLSRegression(n_components=1.5),
        lambda: PLSRegression(scale=1),
        lambda: PLSRegression(max_iter=0),
        lambda: PLSRegression(tol=0.0),
        lambda: PLSRegression(n_components=1000).fit(X, y),
        lambda: PLSRegression().fit(X, y[:-1]),
        lambda: PLSRegression().fit(np.full_like(X, np.nan), y),
        lambda: PLSRegression().predict(X),
        lambda: fitted.predict(np.ones((3, 5))),
    ]
    for call in bad_calls:
        try:
            call()
        except (ValueError, RuntimeError):
            refused += 1
    assert refused == len(bad_calls), refused
    print(f"malformed calls refused: {refused}/{len(bad_calls)}")
    print("pls demo passed")


if __name__ == "__main__":
    main()
