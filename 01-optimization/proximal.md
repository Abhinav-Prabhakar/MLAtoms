# Proximal methods — ISTA, FISTA, ADMM for nonsmooth objectives

When the objective is a smooth part plus a nonsmooth part that has a cheap
proximal operator — $\lambda\|w\|_1$ by soft-thresholding, a ball constraint
by projection — the proximal gradient step replaces the hard part with its
prox. On the demo lasso ($n=60$, $d=12$, $\lambda=0.5$, optimum 2.330923),
ISTA and FISTA both converge to machine precision, FISTA is ahead of ISTA at
30 iterations ($1.4\times10^{-6}$ vs $3.0\times10^{-6}$ objective gap), and
proximal Newton needs only 4 outer iterations. ADMM and split Bregman land on
the same optimum in 662 iterations — in this file they are, honestly, the
same iteration wearing two derivations (see failure mode 3).

| Variant | 30-iter gap | Final gap | Iterations |
|:--|--:|--:|--:|
| `ista` | $3.0\times10^{-6}$ | $0$ | — |
| `fista` | $1.4\times10^{-6}$ | $0$ | — |
| `proximal_gd` ($1/L$) | = ISTA | $0$ | — |
| `backtracking` | — | $0$ | — ($\hat L=128$) |
| `admm` | — | $1.6\times10^{-14}$ | 662 |
| `split_bregman` | — | $1.6\times10^{-14}$ | 662 |
| `proximal_newton` | — | $0$ | 4 outer |
| `projected_gd` (ball) | — | obj. 40.317 | — |

## Intuition

### Forward-backward splitting

Take a gradient step on the smooth part (the "forward" step), then apply the
proximal operator of the nonsmooth part (the "backward" step). For the lasso
the prox is soft-thresholding, so coordinates with small magnitude are set
exactly to zero — sparsity for free, which gradient descent alone never
produces. ISTA is this scheme with step $1/L$, $L$ the Lipschitz constant of
$\nabla(\tfrac12\|Xw-y\|^2)$, here the largest eigenvalue of $X^{\top}X$
($L=131.06$ on the demo).

### Acceleration and splitting

FISTA adds momentum extrapolation to ISTA and improves the worst-case rate
from $O(1/k)$ to $O(1/k^2)$ in function value. When the problem does not fit
one prox — two nonsmooth terms, or a coupling constraint — splitting methods
(ADMM, split Bregman) introduce a consensus variable $z$ tied to $w$ by a
quadratic penalty and alternate minimisation. Ball-constrained least squares
is the degenerate case: the prox *is* the projection, giving projected
gradient descent.

## Variants

| Variant | Step | Needs | Pick when |
|:--|:--|:--|:--|
| `ista` | prox, step $1/L$ | $L$ | baseline forward-backward |
| `fista` | ISTA + momentum | $L$ | faster simple lasso solver |
| `proximal_gd` | prox, given step | step size | generic prox, tuned step |
| `projected_gd` | projection onto ball | radius | norm-constrained LS |
| `admm` | split $w,z$, penalty $\rho$ | $\rho$ | two nonsmooth terms |
| `backtracking` | ISTA, $\hat L$ grown | initial $\hat L$ | $L$ unknown |
| `split_bregman` | = ADMM here | $\rho$ (as $\mu$) | Bregman-friendly problems |
| `proximal_newton` | Newton model $+$ prox | inner ISTA | ill-conditioned $X$ |

## Derivation

### Proximal gradient (ISTA)

Minimising the smooth part's quadratic upper bound plus the nonsmooth term
gives the update

$$
w^{+}=\mathrm{prox}_{\eta\lambda\|\cdot\|_1}
\left(w-\eta\nabla f(w)\right),
\qquad \eta\le 1/L,
\qquad (1)$$
where for the $\ell_1$ norm the prox is soft-thresholding,

$$
\mathrm{prox}_{\kappa\|\cdot\|_1}(x)_i
=\mathrm{sign}(x_i)\max(|x_i|-\kappa,0).
\qquad (2)$$

### FISTA

With $t_1=1$, $t_{k+1}=\tfrac12(1+\sqrt{1+4t_k^2})$, extrapolate then apply
(1) at the extrapolated point $z_k$:

$$
z_k=w_k+\frac{t_{k-1}-1}{t_k}(w_k-w_{k-1}),
\qquad w_{k+1}=\mathrm{prox}(z_k-\eta\nabla f(z_k)).
\qquad (3)$$

### ADMM / split Bregman

Split $w=z$ with scaled dual $u$ and penalty $\rho$:

$$
w\leftarrow\arg\min_w\tfrac12\|Xw-y\|^2+\tfrac{\rho}{2}\|w-z+u\|^2,
\qquad z\leftarrow\mathrm{prox}_{\lambda/\rho}(w+u),
\qquad u\leftarrow u+w-z.
\qquad (4)$$

The $w$-update is the linear solve $(X^{\top}X+\rho I)w=X^{\top}y+\rho(z-u)$;
in split-Bregman language the same $u$ is the Bregman variable $b$ of
Goldstein and Osher, and (4) is their iteration verbatim.

### Proximal Newton

Replace $f$ by its quadratic model with Hessian $H=X^{\top}X$ and solve the
nonsmooth subproblem with a few inner ISTA steps on that model:

$$
w^{+}\approx\arg\min_w\left\{
g^{\top}(w-w_k)+\tfrac12(w-w_k)^{\top}H(w-w_k)
+\lambda\|w\|_1\right\}.
\qquad (5)$$

### Projected gradient

For $\min\tfrac12\|Xw-y\|^2$ s.t. $\|w\|_2\le R$ the prox of the indicator of
the ball is projection, $w\leftarrow w\min(1,R/\|w\|)$, interleaved with the
gradient step exactly as in (1).

## Code walkthrough

Soft-thresholding is the only nonsmooth ingredient the lasso variants need:

```python
    return np.sign(arr) * np.maximum(np.abs(arr) - kappa, 0.0)
```

The one line that matters is `np.maximum(..., 0.0)`: without the floor at
zero this is ridge shrinkage, not sparsification. Demo check 1 pins
$[2,-0.5,0.3]$ at $\kappa=1$ to exactly $[1,0,0]$.

FISTA's momentum coefficient is the other place implementations silently go
wrong — the ratio is $(t_{k-1}-1)/t_k$ with the *new* $t$ in the denominator:

```python
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_val * t_val))
            z_var = w_new + ((t_val - 1.0) / t_new) * (w_new - w)
            t_val = t_new
```

Backtracking accepts a step only when the descent lemma (quadratic upper
bound) actually holds at the candidate, doubling $\hat L$ otherwise:

```python
                if f_cand <= upper + 1e-12:
                    accepted = True
                    break
                lip_hat *= 2.0
```

Note this certifies a *local* $\hat L$: on the demo it settles at 128, below
the global $L=131.06$, and that is correct behaviour, not a bug (failure
mode 2).

ADMM and split Bregman share one loop here — the $w$-solve via a Cholesky
factor computed once, then soft-threshold and dual ascent:

```python
            rhs = X.T @ y + rho * (z - dual)
            x_var = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
            z_new = soft_threshold(x_var + dual, lam / rho)
            dual = dual + x_var - z_new
```

The sign of `dual` in `rhs` is the classic trap: with $u$ the scaled dual,
the centre is $z-u$; flipping it (as an early draft here did for split
Bregman) converges smoothly to a wrong fixed point.

## Complexity

$n$ samples, $d$ features, $T$ iterations. `solve_lasso` precomputes
$X^{\top}X$ and its largest eigenvalue once, $O(nd^2)$.

| Variant | Per iteration | Extra memory |
|:--|:--|:--|
| `ista` / `proximal_gd` / `backtracking` | $O(nd)$ | $O(d)$ |
| `fista` | $O(nd)$ | $O(d)$ |
| `projected_gd` | $O(nd)$ | $O(d)$ |
| `admm` / `split_bregman` | $O(d^2)$ triangular solves | $O(d^2)$ factor |
| `proximal_newton` | $O(d^3)$ factor $+$ inner ISTA $O(nd)$ | $O(d^2)$ |

Everything runs in well under a second on the demo sizes; the $O(d^3)$
factorisations only pay off when $X^{\top}X$ is factorised once and reused
for hundreds of iterations.

## Failure modes

1. **Step above $1/L$ diverges.** For `proximal_gd` with a user step
   $\eta>1/L$ the forward step is no longer a descent step and the iteration
   can oscillate or blow up — the prox cannot rescue a bad forward step.
   The demo only asserts agreement between `proximal_gd` at $1/L$ and ISTA.
2. **Backtracking $\hat L$ is local, not global.** $\hat L$ certifies the
   descent lemma only along visited points (128 vs global 131.06 here), so
   it must be re-grown whenever the iterate moves; freezing $\hat L$ from an
   early phase silently breaks the guarantee later.
3. **ADMM ≡ split Bregman on this problem.** Both are (4) with $u\equiv b$;
   the demo's identical 662-iteration runs are the tell. They diverge as
   algorithms only when the two subproblems differ (e.g. Bregman iterations
   for constrained problems with exact Bregman-distance subproblems). Pick
   whichever derivation your problem fits; do not expect different results.
4. **ADMM stopping on step size alone.** Monitoring only $\|z^{+}-z\|$
   stopped split Bregman at iteration 60 with gap 0.15 in an early draft
   (the iterate was barely moving per-step but far from optimal). Watch the
   primal residual $\|w-z\|$ and dual residual $\rho\|z^{+}-z\|$ together.
5. **FISTA is non-monotone.** The extrapolated sequence can increase the
   objective between iterations even while converging at $O(1/k^2)$; if a
   monotone safeguard is needed, restart $t$ whenever the objective rises
   (adaptive restart), at some rate cost.
6. **Proximal Newton needs a sane inner solve.** Too few inner ISTA steps
   make the "Newton" direction a damped-gradient step; the demo uses 30
   inner iterations, giving 4 outer iterations to machine precision. With
   $H$ in the model, remember the $\ell_1$ term is *not* scaled by the inner
   step alone — see (5).

## Applications

The lasso family (ISTA/FISTA) is the standard sparse-regression workhorse and
the inner loop of countless sparse-coding routines. Projected gradient is
the template for constrained and norm-ball training (weight clipping,
spectral normalisation variants). ADMM is the distributed/consensus method
behind federated and embedded deployments where the $z$-update (often on
another device) is the expensive part. Proximal Newton appears in GLM
fitting (logistic lasso) where $X^{\top}X$ is ill-conditioned and ISTA's
$1/L$ step is tiny. Backtracking variants are the default in libraries
because $L$ is rarely known analytically for real losses.

## References

- Beck, A. and Teboulle, M. (2009). *A Fast Iterative Shrinkage-Thresholding
  Algorithm for Linear Inverse Problems*. SIAM Journal on Imaging Sciences.
  (ISTA/FISTA)
- Boyd, S., Parikh, N., Chu, E., Peleato, B. and Eckstein, J. (2011).
  *Distributed Optimization and Statistical Learning via the Alternating
  Direction Method of Multipliers*. Foundations and Trends in Machine
  Learning.
- Goldstein, T. and Osher, S. (2009). *The Split Bregman Method for L1
  Regularized Problems*. SIAM Journal on Imaging Sciences.
- Parikh, N. and Boyd, S. (2014). *Proximal Algorithms*. Foundations and
  Trends in Optimization.
- Lee, J. D., Sun, Y., Saunders, M. A. and Wright, S. J. (2014). *Proximal
  Newton-type Methods for Minimizing $\ell_1$-regularized M-estimators*.
  arXiv:1403.2193 / NeurIPS.
- Moreau, J.-J. (1965). *Proximité et dualité dans un espace hilbertien*.
  Bulletin de la Société Mathématique de France. (Proximal point)
