# Second-order methods — Newton, quasi-Newton and trust regions

Curvature turns a gradient step into a model step: instead of asking "which
way is downhill", a second-order method asks "where does the local quadratic
model say the bottom is", and goes there. On the demo's ill-conditioned
quadratic (eigenvalues 1 to 100, rotated) plain Newton lands on the optimum
in one step to $1.3\times10^{-15}$; on Rosenbrock's banana valley BFGS
reaches $f=8.4\times10^{-26}$ and L-BFGS ($m=5$) matches it in 14 iterations.
The eight variants differ in how much curvature information they can afford
to keep, and in what they do when the model is wrong.

| Variant | Quadratic error $\|x-x^*\|$ | Rosenbrock $f$ | Iterations |
|:--|--:|--:|--:|
| `newton` | $1.3\times10^{-15}$ | — | 1 |
| `damped_newton` | $1.1\times10^{-10}$ | $6.5\times10^{-19}$ | 21 |
| `trust_region` | $4.4\times10^{-15}$ | $4.2\times10^{-23}$ | 25 |
| `bfgs` | — | $8.4\times10^{-26}$ | — |
| `lbfgs` | — | $8.6\times10^{-26}$ | 14 |
| `nonlinear_cg` | $2.5\times10^{-13}$ | $5.6\times10^{-18}$ | — |
| `gauss_newton` | — | exp. fit $f=3.1\times10^{-4}$ | — |
| `levenberg_marquardt` | — | exp. fit $f=3.1\times10^{-4}$ | — |

## Intuition

### The quadratic model is the whole idea

Near a point $x$, any smooth objective looks like its Taylor expansion.
Gradient descent uses only the linear term and guesses a step length; Newton
uses the quadratic term and solves for the bottom of the model directly. When
the model is exact (a quadratic objective) Newton is exact in one step; when
it is wrong the variants below are different ways of distrusting it — damping
shrinks towards gradient descent, a trust region caps the step length, and
the quasi-Newton methods skip the Hessian entirely and build curvature memory
from gradient differences ($s$ and $y$ pairs) instead.

### Least squares has cheaper curvature

For residuals $r(x)$ with $f=\tfrac12\|r\|^2$, the Hessian is
$J^{\top}J+\sum_i r_i\nabla^2 r_i$. Gauss-Newton drops the second term, which
is small near a good fit — and avoids second derivatives altogether.
Levenberg-Marquardt interpolates between that model and gradient descent by
adding $\lambda\,\mathrm{diag}(J^{\top}J)$.

## Variants

| Variant | Curvature | Step rule | Needs | Pick when |
|:--|:--|:--|:--|:--|
| `newton` | exact $H$ | $p=-H^{-1}g$ | `hess` | $H$ SPD and cheap, small $d$ |
| `damped_newton` | exact $H$ | $(H+\lambda I)^{-1}$ | `hess` | need monotone decrease |
| `gauss_newton` | $J^{\top}J$ | normal equations | `jac` | LS, small residuals |
| `levenberg_marquardt` | $J^{\top}J$ | damped normal eqs. | `jac` | poor start |
| `bfgs` | learned $H^{-1}$ | dense secant update | — | $d$ up to a few hundred |
| `lbfgs` | last $m$ pairs | two-loop recursion | — | large $d$, $O(md)$ memory |
| `nonlinear_cg` | conjugacy | Polak-Ribière$^{+}$ | — | large $d$, cheap gradients |
| `trust_region` | exact $H$ | model min in ball | `hess` | indefinite $H$ |

## Derivation

### Newton and its damped form

Setting the gradient of the quadratic model to zero gives the Newton step,

$$
p=-H^{-1}g.
\qquad (1)$$

Damped Newton replaces $H$ by $H+\lambda I$ and increases $\lambda$ tenfold
whenever the trial point does not decrease $f$; as $\lambda\to\infty$ the
step tends to a short gradient step, so a decrease is eventually found.

### Gauss-Newton and Levenberg-Marquardt

Linearising $r(x+p)\approx r+Jp$ and minimising $\tfrac12\|r+Jp\|^2$ gives

$$
J^{\top}J\,p=-J^{\top}r.
\qquad (2)$$

Levenberg-Marquardt damps (2) by $\lambda\,\mathrm{diag}(J^{\top}J)$ and
adapts $\lambda$ by the gain ratio of actual to predicted decrease,

$$
\rho=\frac{f(x)-f(x+p)}
{-\left(\tfrac12 p^{\top}J^{\top}Jp-(J^{\top}r)^{\top}p\right)}.
\qquad (3)$$

A step with $\rho>0$ is accepted and $\lambda$ shrinks (fast when $\rho$ is
near 1); a rejected step grows $\lambda$ and retries. This file follows
Nielsen's update: $\lambda\leftarrow\lambda\max(\tfrac13,1-(2\rho-1)^3)$ on
acceptance, $\lambda\leftarrow\nu\lambda$, $\nu\leftarrow2\nu$ on rejection.

### BFGS and the secant condition

Quasi-Newton methods maintain an inverse-Hessian estimate $H_k$ constrained
by the secant equation from the last step $s=x_{k+1}-x_k$, $y=g_{k+1}-g_k$:

$$
H_{k+1}y=s.
\qquad (4)$$

BFGS is the symmetric rank-two update satisfying (4) that stays closest to
$H_k$; the demo asserts (4) holds to $5\times10^{-22}$ for the final pair.
L-BFGS stores the last $m$ pairs and applies the same update implicitly via
the two-loop recursion, starting each application from the scaled identity
$\gamma I$ with $\gamma=s^{\top}y/y^{\top}y$.

### Nonlinear CG and the trust-region step

Polak-Ribière$^{+}$ restarts conjugacy whenever the β formula goes negative:

$$
\beta=\max\left(0,\frac{g_{k+1}^{\top}(g_{k+1}-g_k)}
{g_k^{\top}g_k}\right),
\qquad p_{k+1}=-g_{k+1}+\beta p_k.
\qquad (5)$$

The trust-region variant minimises the quadratic model subject to
$\|p\|\le\Delta$. Via the eigendecomposition $H=Q\Lambda Q^{\top}$ the
solution is $p(\lambda)=-Q(\Lambda+\lambda I)^{-1}Q^{\top}g$, where
$\lambda=0$ if the unconstrained Newton step fits inside the radius and
otherwise $\lambda$ is bisected until $\|p(\lambda)\|=\Delta$ exactly. The
radius adapts by the same gain-ratio logic as (3).

## Code walkthrough

The entry point is `minimise(f, grad, x0, variant=..., hess=..., jac=...)`;
variants that lack their required callable are refused before any evaluation.
The trust-region subproblem is solved exactly in the eigenbasis:

```python
    sym = 0.5 * (hess + hess.T)
    values, vectors = np.linalg.eigh(sym)
    rotated = vectors.T @ grad_vec
    if values.min() > 0.0:
        step = -vectors @ (rotated / values)
        if float(np.linalg.norm(step)) <= radius:
            return step
```

The non-obvious line is the Newton-step check inside the radius test: if $H$
is positive definite and its unconstrained step fits, that step is the exact
constrained minimiser; otherwise we must add $\lambda I$ until the step
shrinks onto the boundary — including when the smallest eigenvalue is
negative, where $\lambda$ starts above $-\lambda_{\min}$.

BFGS keeps the dense inverse Hessian and updates it around the line search;
its first update is replaced by the standard scaling
$H_0=(s^{\top}y/y^{\top}y)I$:

```python
            sy = float(step_vec @ y_vec)
            if sy > 1e-12 * float(step_vec @ step_vec):
                rho = 1.0 / sy
                left = np.eye(dim) - rho * np.outer(step_vec, y_vec)
                right = np.eye(dim) - rho * np.outer(y_vec, step_vec)
                h_inv = left @ h_inv @ right + rho * np.outer(step_vec, step_vec)
                h_inv = 0.5 * (h_inv + h_inv.T)
```

The conditional is load-bearing: a pair with $s^{\top}y\le0$ would destroy
positive definiteness, so it is skipped and the previous $H$ kept. The
symmetrisation line guards against round-off asymmetry accumulating over
hundreds of updates.

The line searches are shared: BFGS, L-BFGS and nonlinear CG use the
derivative-bisection `_line_minimise` (approximate exact search, which
guarantees $s^{\top}y>0$), while `damped_newton` and `gauss_newton` use plain
Armijo backtracking. LM's gain-ratio update:

```python
                    if ratio > 0.0:
                        x, fx = trial, trial_f
                        factor = max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                        lam *= factor
                        accepted = True
                        break
                    lam *= nu
                    nu *= 2.0
```

On rejection $\nu$ doubles as well as $\lambda$, so repeated failures grow
$\lambda$ super-exponentially and the loop escapes quickly instead of
creeping.

## Complexity

$d$ = dimension, $m$ = L-BFGS memory, $T$ = iterations.

| Variant | Per iteration | Memory |
|:--|:--|:--|
| `newton` / `damped_newton` | $O(d^3)$ solve $+$ Hessian | $O(d^2)$ |
| `trust_region` | $O(d^3)$ eigendecomposition | $O(d^2)$ |
| `gauss_newton` / `levenberg_marquardt` | $O(md^2)$ normal equations | $O(md)$ |
| `bfgs` | $O(d^2)$ update $+$ line search | $O(d^2)$ |
| `lbfgs` | $O(md)$ two-loop $+$ line search | $O(md)$ |
| `nonlinear_cg` | $O(d)$ $+$ line search (extra grad evals) | $O(d)$ |

On the demo problems the whole file runs in about a tenth of a second; the
line searches dominate the BFGS/L-BFGS/CG cost, not the algebra.

## Failure modes

1. **Pure Newton diverges off-quadratic.** The full step (1) has no safeguard:
   far from a minimum, or where $H$ is indefinite, it can step uphill or
   past the valley. The demo only runs Newton on a quadratic; on Rosenbrock
   use `damped_newton` or `trust_region`.
2. **Skipped BFGS pairs stall progress.** When the line search fails the
   curvature condition $s^{\top}y>0$ too often, $H$ freezes and BFGS degrades
   to scaled gradient descent (visible in the demo's early L-BFGS attempt
   with plain Armijo: $f$ stuck at 3.1). The derivative-based line search in
   this file exists precisely to prevent that.
3. **Gauss-Newton needs small residuals.** Dropping
   $\sum_i r_i\nabla^2 r_i$ is only sound when $r$ is small or the model is
   near-linear; with large residuals the $J^{\top}J$ model can point uphill.
   LM's damping is the standard repair, and in the demo's exponential fit
   both variants land at the same $f=3.1\times10^{-4}$.
4. **Trust-region radius collapse.** Repeated rejections shrink $\Delta$ by
   $\times\tfrac14$; if the model is bad at every scale the radius underflows
   and steps become gradient-descent-sized. The diagnostic is a radius that
   only ever shrinks — check the Hessian, not the radius logic.
5. **CG conjugacy is fragile.** Nonlinear CG's finite termination on
   quadratics needs near-exact line searches: with a $10^{-10}$-relative
   derivative tolerance the demo's CG took 50 iterations and stalled at
   error $2\times10^{-3}$ instead of terminating in $d$ steps. The bisection
   here runs to machine precision for that reason.
6. **Line-search cost dominates.** `_line_minimise` spends up to ~100 gradient
   evaluations per iteration. On expensive objectives a Wolfe search with
   zoom (a handful of evaluations) is the production choice; this file
   trades evaluations for the curvature guarantee.

## Applications

Newton and trust-region methods are the default for small dense smooth
problems (calibration, curve fitting, interior-point subproblems). BFGS and
L-BFGS are workhorses for medium-scale smooth optimisation (this repo's
logistic-regression atom uses the same family). Levenberg-Marquardt is the
standard nonlinear least-squares solver in scientific computing. Nonlinear CG
survives in PDE-constrained optimisation where storing even $m$ curvature
pairs is too much. In deep learning none of these run directly at scale, but
their ideas reappear as Shampoo/SOAP preconditioners and K-FAC — see the
sibling atoms in this chapter.

## References

- Broyden, C. G. (1970). *The Convergence of a Class of Double-rank
  Minimization Algorithms 1. General Considerations*. Mathematics of
  Computation.
- Fletcher, R. and Powell, M. J. D. (1963). *A Rapidly Convergent Descent
  Method for Minimisation*. The Computer Journal. (BFGS)
- Goldfarb, D. (1970). *A Family of Variable-Metric Methods Derived by
  Variational Means*. Mathematics of Computation.
- Shanno, D. F. (1970). *Conditioning of Quasi-Newton Methods for Function
  Minimization*. Mathematics of Computation.
- Liu, D. C. and Nocedal, J. (1989). *On the Limited Memory BFGS Method for
  Large Scale Optimization*. Mathematical Programming.
- Hestenes, M. R. and Stiefel, E. (1952). *Methods of Conjugate Gradients for
  Solving Linear Systems*. Journal of Research of the National Bureau of
  Standards.
- Polak, E. and Ribière, G. (1969). *Note sur la convergence de méthodes de
  directions conjuguées*. Revue Française d'Informatique et de Recherche
  Opérationnelle.
- Levenberg, K. (1944). *A Method for the Solution of Certain Non-Linear
  Problems in Least Squares*. Quarterly of Applied Mathematics.
- Marquardt, D. W. (1963). *An Algorithm for Least-Squares Estimation of
  Nonlinear Parameters*. Journal of the Society for Industrial and Applied
  Mathematics.
- Conn, A. R., Gould, N. I. M. and Toint, P. L. (2000). *Trust Region
  Methods*. SIAM.
- Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*. Springer.
