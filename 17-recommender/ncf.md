# Neural collaborative filtering — towers instead of a dot product

Matrix factorisation scores a user-item pair with an inner product. That is a
strong prior when the data really is bilinear, but it is a restriction: every
latent dimension must mean the same thing for every user and every item, and
the score can only grow linearly as the two vectors align. Neural collaborative
filtering replaces the inner product with a learned function and lets the
network decide how user and item representations should interact.

This atom implements three variants on one training loop. `gmf` is generalised
matrix factorisation: the elementwise product of two embeddings, projected by
a learned weight vector. `mlp` concatenates the embeddings and pushes them
through ReLU layers. `neumf` runs both branches and fuses their outputs. The
demo builds 400 users and 100 items from a bilinear score plus a genre effect,
samples 12 positives per user, splits them 9 for training and 3 for testing,
and adds three sampled negatives per positive. The popularity baseline reaches
HR@10 0.552 and NDCG@10 0.153. `gmf` reaches 0.945 / 0.556, `mlp` 0.917 /
0.472 and `neumf` 0.907 / 0.468, with test log loss 0.409, 0.439 and 0.479.
The manual gradients match central differences on 24 coordinates, two fits
with the same seed are identical, a different seed changes the weights, and 16
malformed calls are refused.

## Intuition

The input is implicit feedback: a user either interacted with an item or did
not. There is no rating, so the model is trained on positive pairs and sampled
negative pairs, and the target is a probability that the pair belongs together.
That is exactly the setup of a binary classifier, and the loss is binary cross
entropy.

The three variants answer the question "how should two ids interact?" in three
ways.

Generalised matrix factorisation keeps the geometry of MF but learns a weight
per latent dimension. Plain MF sums the products, which is GMF with every
weight fixed at one. Letting the weights vary lets the model decide which
dimensions matter, at the cost of a handful of parameters. GMF is the cheapest
variant and the one to try first.

The MLP variant concatenates the two embeddings and applies a stack of ReLU
layers. Nothing in the network is constrained to be bilinear, so it can learn
thresholds, conjunctions and non-monotone preferences: "this user likes this
item only when two latent traits occur together", for example. The price is
that the network needs more data to discover those shapes, and it no longer has
the dot product's inductive bias.

NeuMF runs both branches. GMF provides a linear, well-behaved interaction; the
MLP adds a nonlinear correction. The two representations are concatenated and
projected to a scalar. The original paper pretrains the branches and then
fine-tunes the fusion; this implementation trains everything jointly, and it
keeps separate embedding tables for the two branches, because the geometry
that makes a good GMF vector is not the geometry that makes a good MLP input.

The demo's labels come from a bilinear score plus a genre indicator, so the
data-generating process is close to GMF's assumption. GMF wins, the MLP is
close behind, and NeuMF has the lowest training loss but the highest test
loss. That is not a bug in NeuMF; it is what happens when extra capacity meets
3600 positive pairs. On a real catalogue with millions of interactions, the
nonlinear branch has enough data to pay for itself.

## Variants

| Variant | Interaction | Embeddings | Test log loss | HR@10 | NDCG@10 |
|:--|:--|--:|--:|--:|--:|
| `gmf` | elementwise product, projected | one table | 0.409 | 0.945 | 0.556 |
| `mlp` | concatenation, ReLU tower | one table | 0.439 | 0.917 | 0.472 |
| `neumf` | concatenation of both | two tables | 0.479 | 0.907 | 0.468 |

`gmf` has 2005 parameters, `mlp` 2289 and `neumf` 4293 in the demo. The first
two use one user table and one item table; `neumf` allocates a separate pair of
tables for each branch, which is the main reason it has roughly twice the
parameters.

All three use `factors`, `hidden`, `epochs`, `batch_size`, `learning_rate`,
`reg` and `seed`. `hidden` is a tuple, so `(16, 8)` means two ReLU layers with
16 and 8 units. `hidden` is ignored by `gmf`.

## Derivation

### Setup and loss

Let $u$ index users, $i$ items, and $y\in\{0,1\}$ the label of a sampled pair.
The model produces a logit $s(u,i)$ and a probability $p=\sigma(s)$. Over a
mini-batch of size $B$ the loss is

$$
L=\frac{1}{B}\sum_{b=1}^{B}\left[\log\left(1+e^{s_b}\right)-y_b s_b\right]
+\frac{\lambda}{2}\sum_{\theta\in\mathcal{D}}\|\theta\|^2,
\qquad (1)$$

where $\mathcal{D}$ is the set of decayed parameters. The first term is the
numerically stable form of binary cross entropy: $\log(1+e^s)-ys$ equals
$-\left[y\log\sigma(s)+(1-y)\log(1-\sigma(s))\right]$. Its derivative with
respect to the logit is $\sigma(s)-y$, so with $dz=(\hat p-y)/B$ every branch
starts from the same scalar.

The demo samples three negatives per positive, uniformly from the items the
user has not interacted with. Training pairs are shuffled every epoch and
split into mini-batches of 256.

### Generalised matrix factorisation

Each user has $p_u\in\mathbb{R}^{d}$ and each item $q_i\in\mathbb{R}^{d}$. GMF
computes

$$
g=p_u\odot q_i,\qquad s=b+w^\top g,
\qquad (2)$$

with a global bias $b$ and a learned projection $w\in\mathbb{R}^{d}$. Setting
$w=\mathbf{1}$ recovers the plain inner product plus bias. The gradient with
respect to the embedding uses the chain rule through the elementwise product:

$$
\frac{\partial s}{\partial p_u}=w\odot q_i,\qquad
\frac{\partial s}{\partial q_i}=w\odot p_u,\qquad
\frac{\partial s}{\partial w}=g.
\qquad (3)$$

With $dz$ from (1), the updates are
$\nabla_w=\sum_b g_b\,dz_b$,
$\nabla_{p_u}=\sum_b (dz_b w)\odot q_{i_b}$ and
$\nabla_{q_i}=\sum_b (dz_b w)\odot p_{u_b}$. The sums are scatter-adds over
the batch, because an embedding row can appear many times.

### MLP tower

The MLP branch concatenates the two embeddings and applies $L$ ReLU layers:

$$
h_0=\left[p_u;q_i\right],\qquad
a_l=h_{l-1}W_l+b_l,\qquad
h_l=\mathrm{ReLU}(a_l),\qquad
s=b+w_{\mathrm{out}}^\top h_L.
\qquad (4)$$

The backward pass starts from $dh_L=dz\,w_{\mathrm{out}}$ and walks down:

$$
da_l=dh_l\odot\mathbf{1}\left[a_l>0\right],\qquad
\nabla_{W_l}=h_{l-1}^\top da_l,\qquad
\nabla_{b_l}=\sum_b da_l,\qquad
dh_{l-1}=da_l W_l^\top.
\qquad (5)$$

The mask matters twice. It zeroes the gradient of a unit that is off, and it
must be applied before the weight gradient is formed: $\nabla_{W_l}$ uses
$da_l$, not $dh_l$. Using $dh_l$ gives dead units a nonzero gradient and is
invisible whenever all units are active, which is why the gradient check in
this file perturbs coordinates in a model small enough to have dead units. The
first draft had exactly this bug, and the check caught it.

After the last layer, $dh_0$ is split back into the user and item halves and
scattered into their embedding tables.

### NeuMF

The fused model keeps two user tables and two item tables. The GMF branch uses
$p^g_u,q^g_i$ and produces $g=p^g_u\odot q^g_i$. The MLP branch uses
$p^m_u,q^m_i$ and produces $h_L$ as in (4). Their outputs are concatenated and
projected:

$$
f=\left[g;h_L\right],\qquad s=b+w_f^\top f.
\qquad (6)$$

The backward pass splits $df=dz\,w_f$ into $dg=df_{1:d}$ and
$dh_L=df_{d+1:}$. The GMF half follows (3) with its own tables, and the MLP
half follows (5). Separate tables cost $2d(n_u+n_i)$ parameters instead of
$d(n_u+n_i)$, but they let each branch keep the geometry its interaction
function needs.

The original NeuMF concatenates the pretrained GMF and MLP representations and
fine-tunes the result. This implementation trains jointly from random
initialisation, which is simpler but gives the fusion less structure to work
with. The demo's train-test gap is the visible consequence.

### Adam

All parameters are updated with Adam,

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad
\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon},
\qquad (7)$$

with $\hat m_t=m_t/(1-\beta_1^t)$ and $\hat v_t=v_t/(1-\beta_2^t)$. The demo
uses $\eta=0.008$, $\beta_1=0.9$, $\beta_2=0.999$, 20 epochs and
$\lambda=2\times10^{-4}$. Biases and the global bias are not decayed; the
embeddings, the MLP weights and the projection vectors are.

## Code walkthrough

The file has the usual three parts: scalar helpers, the model, and the demo.
Inside the model, `_forward` dispatches on the variant and caches everything
the backward pass needs.

### Forward dispatch

The GMF branch is one product and one projection. The MLP branch is a loop
over the stored weight matrices.

```python
        if self.variant == "neumf":
            Pg, Qg = self.Ug_[users], self.Vg_[items]
            Pm, Qm = self.Um_[users], self.Vm_[items]
            cache.update({"Pg": Pg, "Qg": Qg, "Pm": Pm, "Qm": Qm})
        else:
            P, Q = self.U_[users], self.V_[items]
            cache.update({"P": P, "Q": Q})
        if self.variant in ("gmf", "neumf"):
            g = Pg * Qg if self.variant == "neumf" else P * Q
            cache["g"] = g
            if self.variant == "gmf":
                logits = logits + g @ self.wg_
        if self.variant in ("mlp", "neumf"):
            if self.variant == "neumf":
                h = np.concatenate([Pm, Qm], axis=1)
            else:
                h = np.concatenate([P, Q], axis=1)
            h_list = [h]
            a_list = []
            for W, bh in zip(self.W_, self.bh_, strict=False):
                a = h @ W + bh
                h = np.maximum(a, 0.0)
                a_list.append(a)
                h_list.append(h)
            cache["h_list"] = h_list
            cache["a_list"] = a_list
            if self.variant == "mlp":
                logits = logits + h @ self.w_out_
            else:
                f = np.concatenate([cache["g"], h], axis=1)
                cache["f"] = f
                logits = logits + f @ self.wf_
```

`Pg` and `Qg` are the GMF tables and `Pm`, `Qm` the MLP tables; the two names
only differ for `neumf`, and for `gmf` or `mlp` a single table is read into
`P` and `Q`. The hidden loop stores both the pre-activation `a` and the
post-activation `h`, because the backward pass needs the mask from `a` and the
input from `h`. The final layer is kept outside the loop so that `mlp` and
`neumf` can use different projections.

### MLP backward

The mask is applied before the weight gradient.

```python
        for layer in reversed(range(len(self.W_))):
            da = dh * (a_list[layer] > 0.0)
            grads[f"W{layer}"] = h_list[layer].T @ da
            grads[f"bh{layer}"] = np.sum(da, axis=0)
            dh = da @ self.W_[layer].T
        d = self.factors
        return dh[:, :d], dh[:, d:]
```

`dh` enters as the gradient with respect to the layer's output. `da` is the
gradient with respect to its pre-activation, and that is what the weight and
bias gradients use. The propagated `dh` is then $da_lW_l^\top$. The final line
splits the concatenated input gradient into the user and item halves; the
caller scatters them into the embedding tables with `np.add.at`.

### Fusing the branches

The NeuMF branch is the only place where the two interaction functions meet.

```python
        else:
            grads["wf"] = cache["f"].T @ dz
            df = dz[:, None] * self.wf_
            dg = df[:, : self.factors]
            dh = df[:, self.factors :]
            dPg = dg * cache["Qg"]
            dQg = dg * cache["Pg"]
            dPm, dQm = self._mlp_backward(cache, dh, grads)
            np.add.at(grads["Ug"], cache["users"], dPg)
            np.add.at(grads["Vg"], cache["items"], dQg)
            np.add.at(grads["Um"], cache["users"], dPm)
            np.add.at(grads["Vm"], cache["items"], dQm)
```

`df` is split at `factors`: the first block belongs to the GMF product, the
second to the MLP output. The GMF gradient uses (3) and the two branch tables;
the MLP gradient goes through `_mlp_backward`. The four scatter-adds are kept
separate so a user or item that appears many times in a batch accumulates all
of its contributions.

### Adam

Adam keeps one state pair per parameter name.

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

The state dictionaries are created once in `fit`, after the variant has
allocated its parameters, so they contain exactly the right arrays. The decay
set is built by `_decay_keys`, which excludes every bias and includes the
embeddings, the hidden weights, `wg`, `w_out` and `wf` as appropriate.

### Gradient check

The check perturbs one coordinate, recomputes the loss on both sides, and
compares the central difference with the analytic gradient plus the L2 term.

```python
        for index in range(min(2, flat.size)):
            old = flat[index]
            flat[index] = old + eps
            plus = model._loss_only(users, items, labels)
            flat[index] = old - eps
            minus = model._loss_only(users, items, labels)
            flat[index] = old
            numeric = (plus - minus) / (2.0 * eps)
            analytic = grad[index] + model.reg * old
            assert np.isclose(analytic, numeric, atol=1e-6), (key, index)
            checked += 1
```

`_backward` deliberately omits the L2 term, because Adam adds it at update
time; the check adds `reg * old` explicitly. Two coordinates are checked in
each of `U`, `V`, the first hidden weight matrix and the projection, for every
variant. The tiny model uses 20 users, 12 items and a single five-unit hidden
layer, which is small enough to produce dead ReLU units and therefore to expose
the mask bug described above.

## Complexity

Let $B$ be the batch size, $d$ the embedding size, $H_l$ the width of hidden
layer $l$, $H$ the last hidden width, $P_{\mathrm{mlp}}$ the number of MLP
weights, and $F=2dH_1+\sum_l H_{l-1}H_l$ the per-row cost of the tower.

| Variant | Forward per batch | Parameters |
|:--|:--|:--|
| `gmf` | $O(Bd)$ | $d(n_u+n_i)+d+1$ |
| `mlp` | $O(BF)$ | $d(n_u+n_i)+P_{\mathrm{mlp}}$ |
| `neumf` | $O(B(d+F))$ | $2d(n_u+n_i)+P_{\mathrm{mlp}}+d+H$ |

The GMF variant is linear in the embedding size and has no hidden layers.
The MLP dominates when the tower is wide; the first layer maps $2d$ inputs to
$H_1$, so it costs $2dH_1$ per row. NeuMF pays for both branches and for the
fusion vector. In the demo $d=4$, $H_1=16$ and $H_2=8$; the whole training run
is a few thousand small matrix products.

Memory is dominated by the embedding tables, which are $O(d(n_u+n_i))$ for
GMF and MLP and twice that for NeuMF. The cached activations are $O(BH)$ per
layer, and the attention-free architecture means no quadratic term appears
anywhere. Scoring one user requires one forward pass over all items, which is
$O(n_i d)$ for GMF and $O(n_i(2dH_1+\cdots))$ for the towers; production
systems precompute item vectors and use an approximate nearest-neighbour index
for the GMF part.

## Failure modes

1. **Negative sampling defines the task.** Uniform negatives are easy: most
   random items are obviously irrelevant, so the model learns a coarse
   popularity signal. Sampling negatives by popularity, or by the current
   model's score, produces a harder and more useful decision boundary. The
   choice also changes the meaning of the reported log loss, which is why the
   demo reports both loss and top-$k$ metrics.

2. **Pointwise loss is not a ranking loss.** Binary cross entropy treats every
   pair independently. A model can have low log loss and still rank poorly,
   because the loss does not compare items within a user's list. BPR, softmax
   over items, or a listwise loss targets the ordering directly. The demo's
   HR@10 and NDCG@10 are the honest metrics; the loss is only a training
   signal.

3. **Overfitting on sparse positives.** Each user has nine positives in the
   demo. The MLP and the fusion have enough capacity to memorise them: NeuMF
   reaches 0.248 training loss and 0.479 test loss. Regularisation, dropout,
   smaller towers, or pretraining the branches are the usual remedies. Early
   stopping on a validation split is the cheapest.

4. **Dead ReLUs hide gradient bugs.** A unit whose pre-activation is negative
   for every row contributes nothing to the loss, so its incoming weights
   should receive no data gradient. The weight gradient must use the masked
   pre-activation gradient, not the post-activation one. This is easy to get
   wrong and invisible on a model where every unit is active. Keep the
   gradient check, and make it use a tiny model.

5. **Separate tables double the parameters.** NeuMF's two embedding pairs are
   necessary for a faithful fusion, but they cost memory and data. On a cold
   catalogue, sharing one table or falling back to GMF is often better. The
   variant is a capacity decision, not a free improvement.

6. **New ids cannot be scored.** The model learns one vector per id. A user or
   item that appears after training has no row, and the code rejects it. Cold
   start needs content features, a hash bucket, or a popularity fallback. The
   next atom makes those options explicit.

7. **Random splits leak the future.** Implicit-feedback logs are produced by a
   policy that changed over time. A random split lets the model see future
   interactions and the exposure mechanism, inflating offline metrics. Split
   by time, and evaluate with the same candidate set the serving system will
   use.

## Applications

Neural collaborative filtering is the bridge between matrix factorisation and
deep recommenders. GMF is a drop-in upgrade to MF when a little extra capacity
helps. The MLP branch is the standard way to mix id embeddings with content or
context features: replace one half of the concatenation with a feature vector
and the same tower becomes a feature-based ranker. NeuMF is the template for
two-tower retrieval, where the user tower and the item tower are scored by a
learned interaction and the item tower is precomputed for nearest-neighbour
search.

The training loop also generalises. The negative sampler can be swapped for
BPR triples, the pointwise loss for a softmax over a sampled candidate set, and
the id embeddings for hashed or content-derived vectors. Those changes are the
subject of the following atoms.

## References

- He, Liao, Zhang, Nie, Hu and Chua (2017), *Neural Collaborative Filtering*.
  GMF, MLP and the NeuMF fusion, plus the pretraining procedure.
- Rendle (2010), *Factorization Machines*. The bilinear interaction that GMF
  generalises.
- Hu, Koren and Volinsky (2008), *Collaborative Filtering for Implicit Feedback
  Datasets*. Confidence-weighted implicit MF, the baseline NCF improves on.
- Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*. The
  optimiser used here.
- Bayer, He, Kanagal and Pentland (2017), *A Generic Coordinate Descent
  Framework for Learning from Implicit Feedback*. A strong non-neural
  alternative on implicit data.
