# SOAP — Adam inside the Shampoo eigenbasis

SOAP keeps Shampoo's two-sided preconditioners but replaces the
$L^{-1/4}GR^{-1/4}$ step with ordinary Adam in the preconditioners'
eigenbasis, refreshed only every few steps. On the demo's ill-conditioned
quadratic all four variants converge, but at very different learning rates:
`soap` reaches $3.04\times10^{-5}$ in 600 steps at $\eta=0.05$, `shampoo`
$4.97\times10^{-4}$ at $\eta=0.01$, `soap_muon` $1.19\times10^{-2}$ at
$\eta=0.01$, and `grafted` $2.53\times10^{-2}$ in 1500 steps at
$\eta=0.001$. The preconditioners stay symmetric PSD and the eigenbases
orthonormal (asserted), and grafting makes the step exactly
$\eta\|G\|_F$ long (0.2926 on the demo's test gradient).

| Variant | Demo error $\|W-W^*\|_F$ | Demo $\eta$ / steps |
|:--|:--|:--|
| `soap` | $3.04\times10^{-5}$ | 0.05 / 600 |
| `shampoo` | $4.97\times10^{-4}$ | 0.01 / 600 |
| `soap_muon` | $1.19\times10^{-2}$ | 0.01 / 600 |
| `grafted` | $2.53\times10^{-2}$ | 0.001 / 1500 |

## Intuition

### Two-sided whitening

Shampoo tracks $L\approx\mathbb{E}[GG^{\top}]$ and
$R\approx\mathbb{E}[G^{\top}G]$ per matrix and steps with
$L^{-1/4}GR^{-1/4}$: both row and column correlations are whitened at once,
which a diagonal (Adam) preconditioner cannot express. SOAP's insight is
that the expensive part — the eigendecompositions of $L$ and $R$ — can be
done rarely, frozen into bases $Q_L,Q_R$, while Adam's cheap per-coordinate
adaptivity runs inside those bases every step.

### Why the variants differ so much in lr

SOAP's Adam normalisation makes its step scale-free, like Adam. Raw
Shampoo's step is homogeneous of degree $1/2$ in $G$ and grafted's of
degree 1, so both inherit SGD-like lr sensitivity — the demo needs
$10$–$50\times$ smaller $\eta$ for them. That sensitivity is genuine
Shampoo behaviour, not a bug in this implementation (see failure mode 2).

## Variants

| Variant | Update | Step length |
|:--|:--|:--|
| `soap` | Adam on $Q_L^{\top}GQ_R$ | scale-free |
| `shampoo` | $L^{-1/4}GR^{-1/4}$ direct | $O(\|G\|^{1/2})$ |
| `soap_muon` | polar factor, rotated | $\eta$ per sing. val. |
| `grafted` | Shampoo dir. rescaled | exactly $\eta\|G\|_F$ |

Tensors with ndim $>2$ are flattened to $(\mathrm{shape}[0],-1)$ matrices;
1-D tensors become single columns, where SOAP reduces to Adam.

## Derivation

### Preconditioners and bases

With EMA rate $\beta_2$,

$$
L\leftarrow\beta_2L+(1-\beta_2)GG^{\top},
\qquad R\leftarrow\beta_2R+(1-\beta_2)G^{\top}G.
\qquad (1)$$

Eigenbases $Q_L,Q_R$ are refreshed every `preconditioner_frequency` steps.
Between refreshes the bases are stale by design — that is the saving.

### The four updates

SOAP runs Adam on the rotated gradient and rotates back,

$$
\tilde G=Q_L^{\top}GQ_R,
\qquad \Delta W=-\eta\,Q_L\,\mathrm{Adam}(\tilde G)\,Q_R^{\top}.
\qquad (2)$$

Shampoo skips the rotation entirely,

$$
\Delta W=-\eta\,L^{-1/4}GR^{-1/4},
\qquad (3)$$

with an eigenvalue floor $\max(\varepsilon,10^{-6}\lambda_{\max})$ in the
inverse roots (without it, null directions are amplified by
$\varepsilon^{-1/4}$). `soap_muon` replaces Adam in (2) by the polar factor
of $\tilde G$, and `grafted` rescales (3) to length $\eta\|G\|_F$:

$$
\Delta W=-\eta\|G\|_F\frac{L^{-1/4}GR^{-1/4}}{\|L^{-1/4}GR^{-1/4}\|_F}.
\qquad (4)$$

## Code walkthrough

Preconditioners accumulate first, bases refresh second — refreshing from
zero matrices on step 1 was the original bug here ($\varepsilon^{-1/4}$
blow-up):

```python
        grad_mats = [_as_matrix(grad)[0] for grad in converted]
        for i, g_mat in enumerate(grad_mats):
            left_mat, right_mat = self.left[i], self.right[i]
            left_mat *= self.beta2
            left_mat += (1.0 - self.beta2) * (g_mat @ g_mat.T)
            right_mat *= self.beta2
            right_mat += (1.0 - self.beta2) * (g_mat.T @ g_mat)
        if (t - 1) % self.frequency == 0:
            self._refresh_bases()
```

SOAP's rotated-Adam core:

```python
            if self.variant == "soap":
                rotated = q_left.T @ g_mat @ q_right
                m, v = self.m_rot[i], self.v_rot[i]
                m *= self.beta1
                m += (1.0 - self.beta1) * rotated
                v *= self.beta2
                v += (1.0 - self.beta2) * rotated * rotated
```

and grafting is one rescaling line whose norm identity the demo asserts to
$10^{-9}$:

```python
                update = (
                    direction * (g_norm / d_norm) if d_norm > 0.0 else direction
                )
```

## Complexity

Per $m\times n$ matrix ($q=\min(m,n)$): preconditioner updates $O(mnq)$,
eigendecompositions $O(m^3+n^3)$ every `preconditioner_frequency` steps,
rotations $O(mnq)$ per step. State $O(m^2+n^2+2mn)$ — the bases and roots
dominate. SOAP amortises the $O(m^3+n^3)$ cost over the frequency window;
raw Shampoo pays it (in root form) at the same cadence here.

| Variant | Per-step time | State |
|:--|:--|:--|
| `soap` | $O(mnq)$ + amortised eig. | $O(m^2+n^2+2mn)$ |
| `shampoo` / `grafted` | $O(mnq)$ + amortised roots | $O(m^2+n^2)$ |
| `soap_muon` | $O(mnq)$ + SVD of rotated | $O(m^2+n^2)$ |

## Failure modes

1. **Stale bases.** Between refreshes $Q_L,Q_R$ describe old curvature; with
   `preconditioner_frequency` too large the rotated Adam moments adapt to a
   basis that no longer whitens. The demo's 10-step cadence is a compromise,
   not a constant of nature.
2. **Shampoo lr sensitivity is real.** EMA Shampoo at SOAP's $\eta=0.05$
   diverges on the demo (overflow within a few hundred steps); $\eta=0.01$
   converges. The degree-$1/2$ homogeneity means there is no scale-free
   regime to hide in — tune $\eta$ per problem, as the demo does.
3. **Null-direction amplification.** Without the eigenvalue floor in
   $L^{-1/4},R^{-1/4}$, directions $G$ never explores get multiplied by
   $\varepsilon^{-1/4}\approx10^{2}$ and destabilise training. The floor
   $10^{-6}\lambda_{\max}$ is heuristic; rank-deficient layers want care.
4. **Flattening changes the geometry.** ndim $>2$ tensors become
   $(\mathrm{shape}[0],-1)$ matrices, so SOAP sees only row-vs-rest
   correlation. Convolutional filters have richer structure that this
   flattening discards; production SOAP reshapes per layer type.
5. **Grafted inherits SGD's conditioning.** Rescaling to $\eta\|G\|_F$ fixes
   Shampoo's length but keeps its direction; on the demo quadratic the
   gain $\eta\kappa$ still limits $\eta$ to $10^{-3}$.

## Applications

SOAP/Shampoo are large-model optimisers: they beat AdamW on transformers at
scale by capturing matrix curvature Adam misses, at higher memory cost.
`grafted` (Shampoo direction, SGD length) is the variant shipped in some
production stacks because it drops into existing lr schedules. `soap_muon`
combines the eigenbasis idea with Muon's orthogonalisation. For small dense
problems the $O(m^3+n^3)$ refreshes are rarely worth it over Adam or L-BFGS.

## References

- Gupta, V., Koren, T. and Singer, Y. (2018). *Shampoo: Preconditioned
  Stochastic Tensor Optimization*. International Conference on Machine
  Learning.
- Vyas, N., Morcos, Z., Adams, R. P. and Zamani, H. (2024). *SOAP:
  Improving and Stabilizing Shampoo using Adam*. arXiv:2409.11321.
- Kingma, D. P. and Ba, J. (2015). *Adam: A Method for Stochastic
  Optimization*. International Conference on Learning Representations.
- Jordan, K., Byrd, Y., Chen, B., et al. (2024). *Muon: An optimizer for
  hidden layers in neural networks*. (Technical report / blog post.)
