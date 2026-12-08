# Deep CTR models — wide, deep and explicit interactions

Once categorical features have embeddings, the question is what to do with
them. A linear model on the embeddings can only add, an MLP can approximate any
interaction but learns it slowly, and an explicit interaction block can inject
the right inductive bias. This atom implements four answers on one shared
trunk: Wide & Deep, DeepFM, a cross network and AutoInt. All four have a wide
linear part, a one-hidden-layer MLP over concatenated field embeddings, and a
variant-specific block between them.

The demo builds 8000 rows with 6 categorical fields of 8 categories each and a
label that depends on linear effects, pairwise dot products and a product of
two projections. It trains on 6000 rows and tests on 2000. The prior reaches
log loss 0.6737. `wide_deep` reaches 0.5858, `deepfm` 0.5551, `dcn` 0.5758 and
`autoint` 0.5799, with 866, 866, 940 and 918 parameters. The manual gradients
match central differences on 32 coordinates, two fits with the same seed are
identical, a different seed changes the weights, and 14 malformed calls are
refused.

## Intuition

A recommender or an ad ranker sees fields, not numbers: user id, item id,
device, hour, publisher. The standard encoding is one embedding vector per
category, concatenated into a single dense vector $x_0$. Everything after that
is a function of $x_0$.

The wide part is a linear model on the one-hot categories. It memorises
specific combinations that appear often: this user and this item, this device
and this hour. Memorisation is valuable but does not generalise to a pair that
was never seen. The deep part is an MLP on $x_0$. It can generalise through the
shared embedding geometry, but a ReLU network needs data and width to
approximate a product of many inputs.

The four variants differ in what sits between the two.

DeepFM adds the factorisation-machine term. It computes all pairwise dot
products of the field embeddings in $O(md)$ rather than $O(m^2d)$ by using the
identity $(\sum e_f)^2-\sum e_f^2$. The pairwise structure is then explicit,
and the MLP is free to model higher-order effects.

The cross network multiplies the input with a learned projection of the current
layer, adds it back, and repeats. Each layer increases the polynomial degree by
one, so two layers give explicit crosses of order up to three. It is a
structured alternative to letting an MLP discover the same products.

AutoInt treats the fields as a set and runs self-attention over them. Each
field attends to every other field, the attention weights are learned per pair,
and the residual output is pooled. The interaction pattern is no longer fixed
by position: the model decides which fields should talk to each other.

All four are trained here with full-batch Adam and manual backpropagation.
That makes the comparison controlled: the same embeddings, the same MLP, the
same optimiser, and only the interaction block changes.

## Variants

| Variant | Interaction block | Extra parameters | Main settings |
|:--|:--|--:|:--|
| `wide_deep` | none | 0 | `n_factors`, `hidden` |
| `deepfm` | second-order FM | 0 | `n_factors`, `hidden` |
| `dcn` | cross layers | $D+L(D+1)$ | `n_cross_layers` |
| `autoint` | field self-attention | $3d^2+d$ | `n_factors` |

`wide_deep` is the baseline and the cheapest. It is the right choice when the
wide part already carries the memorised crosses and the deep part only needs to
smooth them. It is also the variant with the least inductive bias, so it
needs the most data to learn the pairwise terms from scratch.

`deepfm` adds the pairwise term at almost no cost: the FM block has no
parameters of its own because it reuses the embeddings. It is the strongest variant on
this data and the usual default for CTR when the features are categorical and
the interactions are mostly second order.

`dcn` replaces the FM block with cross layers. Two layers of width $D$ add
$2(D+1)$ parameters and produce explicit crosses up to degree three. It is a
good fit when the important interactions are products of a few fields rather
than a sum of all pairs.

`autoint` replaces the fixed interaction with attention. It is the most
flexible and the most expensive: the attention matrix is $m\times m$ per row,
and the projections add $3d^2+d$ parameters. It is also the most interpretable,
because the attention weights can be inspected per field pair.

The shared settings are `n_factors`, `hidden`, `n_epochs`, `learning_rate`,
`reg` and `seed`. `n_cross_layers` only affects `dcn`.

## Derivation

### Shared trunk

There are $m$ fields and field $f$ has $C_f$ categories. The embedding table
for field $f$ is $E_f\in\mathbb{R}^{C_f\times d}$. A row with categories
$x_1,\dots,x_m$ produces

$$
e_f=E_f[x_f],\qquad x_0=\left[e_1;\dots;e_m\right]\in\mathbb{R}^{D},
\qquad D=md.
\qquad (1)$$

The wide part is a linear weight per category,

$$
z_{\mathrm{lin}}=b+\sum_{f=1}^{m}w_{f,x_f},
\qquad (2)$$

and the deep part is a one-hidden-layer ReLU network,

$$
h=\mathrm{ReLU}\left(x_0W_1+b_1\right),\qquad
z_{\mathrm{deep}}=h\,w_2+b_2.
\qquad (3)$$

The final logit is $z=z_{\mathrm{lin}}+z_{\mathrm{deep}}+z_{\mathrm{int}}$,
where $z_{\mathrm{int}}$ is the variant block, and the probability is
$p=\sigma(z)$. Training minimises binary cross-entropy plus L2 on the
embeddings, linear weights, network weights and interaction weights.

The MLP is deliberately one hidden layer. The paper's deep part is deeper, but
one layer keeps the manual backward pass auditable and is enough to separate
the variants on this data. Stacking more layers changes only the middle of the
chain.

### DeepFM

The interaction term is the sum of all pairwise dot products,

$$
z_{\mathrm{fm}}
=\sum_{f<g}e_f^\top e_g
=\frac{1}{2}\sum_{r=1}^{d}\left[
\left(\sum_{f=1}^{m}e_{f,r}\right)^2-\sum_{f=1}^{m}e_{f,r}^2
\right].
\qquad (4)$$

The right-hand form costs $O(md)$ instead of $O(m^2d)$ and is what the code
computes. Let $s=\sum_f e_f$. The derivative with respect to one field
embedding is

$$
\frac{\partial z_{\mathrm{fm}}}{\partial e_f}=s-e_f,
\qquad (5)$$

so the backward pass needs one subtraction per field and no pair loop. This is
the reason the FM block is nearly free: it adds an explicit second-order
inductive bias without adding parameters or a quadratic cost.

### Cross network

The cross network starts at $x_0$ and applies

$$
x_{l+1}=x_0\odot\left(x_l^\top w_l\right)+b_l+x_l,
\qquad l=0,\dots,L-1,
\qquad (6)$$

where $\odot$ broadcasts the scalar $x_l^\top w_l$ across the $D$ coordinates.
The output is projected to a scalar, $z_{\mathrm{cross}}=x_L^\top u$. Each
layer is a rank-one outer product between the input and a learned direction,
plus a residual. Two layers can represent terms of the form
$x_{0,i}x_{0,j}x_{0,k}$, which is why the block is described as bounded-degree
explicit crossing.

For backpropagation, let $t_l=x_l^\top w_l$ and let $dx_{l+1}$ be the gradient
of the loss with respect to the layer output. With
$dt_l=\left(dx_{l+1}\odot x_0\right)\mathbf{1}$ the row sums, one layer sends

$$
\frac{\partial L}{\partial b_l}=\sum_i dx_{l+1,i},\qquad
\frac{\partial L}{\partial w_l}=x_l^\top dt_l,
\qquad
dx_l=dx_{l+1}+dt_l\odot w_l.
\qquad (7)$$

The input also receives $dx_{l+1}\odot t_l$ through the gate. At the bottom of
the stack, the identity path from the first layer feeds $x_0$ directly, so after
the loop the remaining $dx_0$ must be added once more. That term is easy to miss
and was a real bug in this implementation before the gradient check caught it.

### AutoInt

AutoInt treats the $m$ field embeddings as a set. Stack them into
$E\in\mathbb{R}^{m\times d}$ and compute

$$
Q=EW_Q,\quad K=EW_K,\quad V=EW_V,\quad
A=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right),
\qquad
H=AV+E,\quad z_{\mathrm{att}}=\left(\sum_f H_f\right)^\top u.
\qquad (8)$$

The softmax is over the $m$ fields in each row, so each field distributes one
unit of attention across its peers. The residual $+E$ keeps the original
embedding, and the sum over fields makes the output permutation-equivariant.
The paper uses multiple heads; this implementation uses one head so the
backward pass stays short, and because six fields do not need many subspaces.

With $dH$ the gradient of the loss with respect to $H$, the backward pass is

$$
dO=dH,\quad
dA=dO\,V^\top,\quad
dV=A^\top dO,\quad
dS=A\odot\left(dA-\mathrm{rowsum}(dA\odot A)\right),
\qquad (9)$$

followed by
$dQ=dS\,K/\sqrt{d}$ and $dK=dS^\top Q/\sqrt{d}$. The embedding gradient
receives the residual $dH$ plus $dQ\,W_Q^\top+dK\,W_K^\top+dV\,W_V^\top$, and
the projection gradients are the usual outer products. The softmax backward is
the standard subtraction of the weighted row sum; everything else is a matrix
product.

### Adam and regularisation

All parameters are updated with Adam,

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\qquad
\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon},
\qquad (10)$$

with bias correction $\hat m_t=m_t/(1-\beta_1^t)$ and
$\hat v_t=v_t/(1-\beta_2^t)$. L2 is added to the gradient of the embeddings,
the linear weights and every weight matrix, but not to the biases. The demo
uses $\eta=0.005$, 150 full-batch steps and $\lambda=10^{-3}$.

The full batch is a deliberate simplification. Production CTR models use
mini-batches, dropout and often batch normalisation; none of those are needed
to compare interaction blocks, and leaving them out keeps the backward pass
honest. The train-test gap in the demo is the price: `wide_deep` reaches 0.536
on train and 0.586 on test.

## Code walkthrough

The file is laid out as a stable sigmoid, the model, and the demo. The model
keeps one embedding table per field, a linear weight per category, one hidden
layer, and the arrays for the selected interaction block.

### Shared forward pass

The embeddings are gathered by column, concatenated, and pushed through the
linear and deep parts.

```python
        E = [self.E_[f][X[:, f]] for f in range(m)]
        x0 = np.concatenate(E, axis=1)
        cache: dict = {"X": X, "E": E, "x0": x0}
        linear = np.full(n, float(self.b_))
        for f in range(m):
            linear += self.w_[f][X[:, f]]
        pre1 = x0 @ self.W1_ + self.b1_
        hidden = np.maximum(pre1, 0.0)
        deep = hidden @ self.w2_ + self.b2_
```

`E` is a list of `(n, d)` matrices, one per field, and `np.concatenate` along
`axis=1` produces the `(n, m*d)` input. The linear part uses one weight vector
per field and accumulates with a Python loop, which is fine for a handful of
fields and keeps the indexing obvious. `pre1` is cached because the ReLU mask
is needed in the backward pass.

### DeepFM block

The FM term is the squared sum minus the sum of squares.

```python
        if self.variant == "deepfm":
            s = np.zeros((n, d))
            sq = np.zeros((n, d))
            for e in E:
                s += e
                sq += e * e
            inter = 0.5 * np.sum(s * s - sq, axis=1)
            cache["s"] = s
```

`sq` is the elementwise sum of squares; `s` is the sum of the embeddings. The
expression is (4) evaluated for every row at once. The backward pass only needs
`s`, not `sq`, because the derivative with respect to $e_f$ is $s-e_f$.

### Cross block

The cross layers store every intermediate activation and gate.

```python
        elif self.variant == "dcn":
            x_list = [x0]
            t_list: list[np.ndarray] = []
            x = x0
            for w, b in zip(self.cross_W_, self.cross_b_, strict=False):
                t = x @ w
                x = x0 * t[:, None] + b + x
                x_list.append(x)
                t_list.append(t)
            inter = x @ self.u_
```

`t` is the scalar gate for each row, `x0 * t[:, None]` broadcasts it across the
width, and the residual `+ x` preserves the previous layer. The lists are the
cache for the backward pass: layer $l$ needs $x_l$ and $t_l$.

The backward walk mirrors the forward expression.

```python
            dx = dz[:, None] * self.u_
            grads["u"] = cache["x_list"][-1].T @ dz
            for layer in reversed(range(self.n_cross_layers)):
                x_prev = cache["x_list"][layer]
                t = cache["t_list"][layer]
                w = self.cross_W_[layer]
                grads[f"cb{layer}"] = np.sum(dx, axis=0)
                dt = np.sum(dx * x0, axis=1)
                grads[f"cw{layer}"] = x_prev.T @ dt
                dx0 += dx * t[:, None]
                dx = dx + dt[:, None] * w
            dx0 += dx
```

`dt` is the gradient through the gate, `x_prev.T @ dt` the gradient for the
projection, and `dx * t` the gradient that flows into the gate's input. The
final `dx0 += dx` is the direct path from the first cross layer back to $x_0$;
without it, the embedding gradient is incomplete.

### AutoInt block

The attention block works on a stack of the field embeddings.

```python
        elif self.variant == "autoint":
            E_stack = np.stack(E, axis=1)
            Q = E_stack @ self.Wq_
            K = E_stack @ self.Wk_
            V = E_stack @ self.Wv_
            scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
            scores -= np.max(scores, axis=-1, keepdims=True)
            A = np.exp(scores)
            A /= np.sum(A, axis=-1, keepdims=True)
            attn_out = A @ V
            H = attn_out + E_stack
            g = np.sum(H, axis=1)
            inter = g @ self.attn_u_
```

`E_stack` has shape `(n, m, d)`, so `Q @ K.transpose(0, 2, 1)` is an
`(n, m, m)` matrix of field-pair scores. The max subtraction stabilises the
softmax; it does not change the result because softmax is shift-invariant.
`H` adds the residual, `g` pools over fields, and `attn_u_` projects to a
scalar.

The backward pass is the longest branch, but it is the chain rule applied to
(9).

```python
            dH = np.broadcast_to(
                dz[:, None, None] * self.attn_u_[None, None, :],
                (n, m, d),
            ).copy()
            grads["au"] = cache["g"].T @ dz
            dO = dH
            dE = dH.copy()
            dA = dO @ V.transpose(0, 2, 1)
            dV = A.transpose(0, 2, 1) @ dO
            dS = A * (dA - np.sum(dA * A, axis=-1, keepdims=True))
            scale = 1.0 / np.sqrt(d)
            dQ = (dS @ K) * scale
            dK = (dS.transpose(0, 2, 1) @ Q) * scale
```

`dH` is broadcast from one vector to every field because the pooled output sums
them. `dO` and `dE` both start from `dH`: one path goes through the attention
output, the other through the residual. `dS` is the softmax backward, and the
two `scale` factors come from the $1/\sqrt{d}$ in the scores.

The projection gradients reuse the flattened field axis.

```python
            E2 = E_stack.reshape(-1, d)
            dQ2 = dQ.reshape(-1, d)
            dK2 = dK.reshape(-1, d)
            dV2 = dV.reshape(-1, d)
            grads["Wq"] = E2.T @ dQ2
            grads["Wk"] = E2.T @ dK2
            grads["Wv"] = E2.T @ dV2
            dE += (dQ2 @ self.Wq_.T).reshape(n, m, d)
            dE += (dK2 @ self.Wk_.T).reshape(n, m, d)
            dE += (dV2 @ self.Wv_.T).reshape(n, m, d)
            dx0 += dE.reshape(n, m * d)
```

Each projection is a matrix product over the $m$ fields, which is why the
field axis is flattened first. The embedding gradient receives all three
projection paths and the residual, then the final loop adds the shared
embedding gradient from the deep part.

### Adam and the gradient check

Adam is implemented over a parameter dictionary, so the same code updates the
embeddings, the linear weights and whichever interaction arrays the variant
created.

```python
        for key, param in params.items():
            g = grads[key]
            if key in decay:
                g = g + self.reg * param
            m = self._m[key]
            v = self._v[key]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * g * g
            m_hat = m / (1.0 - beta1**self._t)
            v_hat = v / (1.0 - beta2**self._t)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
```

The decay set is built per variant, so `dcn` regularises its cross weights and
`autoint` regularises its attention projections, while the biases are left
alone. The `m` and `v` dictionaries are allocated once in `fit`; the update
mutates the arrays in place.

The demo checks every branch against a central difference before trusting it.

```python
            old = flat[index]
            flat[index] = old + eps
            plus = model._loss_only(X, y)
            flat[index] = old - eps
            minus = model._loss_only(X, y)
            flat[index] = old
            numeric = (plus - minus) / (2.0 * eps)
            analytic = grad[index] + model.reg * old
            assert np.isclose(analytic, numeric, atol=1e-6), (key, index)
```

The analytic gradient from `_backward` does not include the L2 term, because
Adam adds it at update time. The check adds `reg * old` explicitly before
comparing. Two coordinates per selected array are checked for all four
variants: 32 checks in total. This is what caught the missing direct `dx0`
term in the cross network and the missing L2 term in the first draft of the
check itself.

## Complexity

Let $n$ be the rows, $m$ the fields, $d$ the embedding dimension, $D=md$,
$H$ the hidden width, $L$ the cross layers and $P$ the parameter count.

| Variant | Forward per epoch | Memory |
|:--|:--|:--|
| `wide_deep` | $O(nD+nDH)$ | $O(nD+P)$ |
| `deepfm` | $O(nD+nDH)$ | $O(nD+P)$ |
| `dcn` | $O(nDL+nDH)$ | $O(nDL+P)$ |
| `autoint` | $O(nm^2d+nDH)$ | $O(nm^2+P)$ |

The shared linear and embedding work is $O(nD)$. The MLP dominates when $H$ is
large; the interaction block dominates when the fields are many. DeepFM is
linear in $D$ because of the squared-sum identity, while a naive pair loop
would be $O(nm^2d)$. AutoInt is quadratic in $m$ because attention compares
every pair of fields, and it stores the attention matrix during training, which
is the main memory difference.

For the demo, $D=24$, $H=24$, $m=6$ and $d=4$. The attention matrix is only
$6\times6$ per row, so all four variants take about the same time; the gap
would grow with hundreds of fields. Parameters are 866 for the two shared
models, 940 for the cross network and 918 for AutoInt. The cross network adds
$D+L(D+1)=24+2\cdot25=74$; AutoInt adds $3d^2+d=52$.

## Failure modes

1. **Embedding overfitting.** High-cardinality fields give the model one free
   vector per category, and rare categories are memorised. L2, dropout on the
   embeddings, or hashing with a fixed bucket count are the usual remedies. The
   demo has only 8 categories per field, so the problem is mild; at production
   cardinalities it dominates.

2. **The wide part cannot generalise.** A linear model on raw one-hots only
   scores combinations it has seen. Wide & Deep works when the wide part is fed
   hand-built crosses; feeding it raw fields and expecting generalisation is a
   common mistake. The deep part is what covers unseen pairs.

3. **Shared embeddings can conflict.** DeepFM uses the same $E_f$ for the FM
   term and the MLP. The second-order gradient and the deep gradient pull the
   same vector in different directions, and on small data one can drown the
   other. Field-aware factors or separate embedding tables for the two paths
   are the escape hatch.

4. **Cross-depth instability.** Each cross layer multiplies by $x_0$, so deep
   stacks can explode or vanish depending on the input scale. Layer
   normalisation, a smaller learning rate, or one or two layers are safer. The
   demo uses two.

5. **Attention over few fields is noisy.** With six fields, each softmax has
   six candidates and the attention weights are estimated from limited data.
   Multi-head attention and a residual plus normalisation help; the single head
   here is a teaching simplification, not a production recommendation.

6. **Full-batch training hides optimisation issues.** The demo uses Adam on the
   whole dataset, no dropout and no early stopping. A production model uses
   mini-batches, which change the regularisation and the learning-rate scale.
   Do not transfer the demo's hyperparameters directly.

7. **Leakage through the split.** CTR logs are temporal and biased by the
   logging policy. A random split lets the model see the future and the
   exposure mechanism, and offline log loss improves while online results do
   not. Split by time and evaluate with the policy that will serve the model.

## Applications

These four models are the standard baselines for click-through-rate prediction
and recommender ranking. Wide & Deep is the memorisation-plus-generalisation
pattern that powered app recommendations at Google Play. DeepFM is a strong
default for any categorical dataset because it adds pairwise interactions
without feature engineering. The cross network is useful when the important
signals are products of a few fields, such as user × item × context. AutoInt is
attractive when the interaction pattern itself is the object of study, because
the attention weights can be read as field-pair importances.

The shared trunk is also a template. Replace the categorical fields with
hashed ids, swap the MLP for a deeper tower, or add a sequence encoder before
the attention block, and the same training loop applies. The next atoms, NCF
and the cold-start models, make the user and item towers explicit and study
what happens when one side has little data.

## References

- Cheng, Koc, Harmsen, Shaked, Chandra, Aradhye, Anderson, Corrado, Chai, Ispir,
  Anil, Haque, Hong, Jain, Liu and Shah (2016), *Wide & Deep Learning for
  Recommender Systems*. The wide-plus-deep pattern.
- Guo, Tang, Ye, Li and He (2017), *DeepFM: A Factorization-Machine based Neural
  Network for CTR Prediction*. The FM block sharing embeddings with the MLP.
- Wang, Fu, Fu and Wang (2017), *Deep & Cross Network for Ad Click Predictions*.
  The cross layer and its bounded-degree crosses.
- Song, Shi, Xiao, Hu, Song, Zhang, Xiao and Wu (2019), *AutoInt: Automatic
  Feature Interaction Learning via Self-Attentive Neural Networks*. Field
  attention for CTR.
- Rendle (2010), *Factorization Machines*. The pairwise factorisation that
  DeepFM turns into a neural block.
- Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*. The
  optimiser used by all four variants.
