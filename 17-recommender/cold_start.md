# Cold start — content profiles, hybrid factors and exploration

A collaborative model learns from interactions, so it has nothing to say about
a user who has just arrived or an item that was listed this morning. The
standard escape is to use side information: item descriptions, tags, images or
categories. This atom implements three ways to turn that side information into
a ranking, on one interface: `content_based` builds a profile from the
features of the items a user has touched, `hybrid` learns a map from features
to collaborative factors and blends the two scores, and `exploration` adds an
optimism bonus that rewards items whose features the user's few observations
do not yet pin down.

The demo builds 120 items from 6 content features. Item factors are a noisy
linear function of the features, so content is informative but not sufficient.
There are 500 warm users with 10 interactions each and 80 cold users with 3
observed items and 5 held-out positives. The popularity baseline reaches HR@5
0.637, NDCG@5 0.190 and catalogue coverage 0.058. `content_based` reaches
0.850 / 0.324 / 0.842, `hybrid` 0.938 / 0.543 / 0.633 and `exploration`
0.875 / 0.351 / 0.500 with an optimism weight of 0.2. The demo also checks that
cosine scores stay in $[-1,1]$, that the blend limits match the pure content
ranking, that fits are deterministic, that a different seed moves the factors,
and that 16 malformed calls are refused.

## Intuition

Warm recommendation learns a vector per user and a vector per item, and scores
the pair with their inner product. The vectors absorb everything the
interactions say, including things no content tag records. A cold user has no
vector, and a cold item has no row in the item table. Content features are the
only signal both sides can share.

The simplest use of content is a profile. Take the features of the items the
user has already clicked, average them, and rank the catalogue by cosine
similarity to that average. It is transparent, needs no training, and works
from the first click. It also cannot distinguish "this user likes mystery" from
"this user likes long books that happen to be mysteries": every feature counts
once, with whatever weight the feature carries.

The hybrid variant keeps the collaborative geometry. It trains a matrix
factorisation on the warm users, then fits a ridge regression from item
features to the learned item factors. The regression is a
content-to-collaboration dictionary: a new item gets a collaborative vector
before anyone has touched it. For a cold user, the observed items give a small
linear system, and solving it yields a user vector in the same space. The final
score mixes the collaborative estimate with the content profile, weighted by
how many observations the user has: content dominates at one click,
collaboration takes over as the session grows.

Exploration takes a different stance. With three observations, the user vector
is uncertain, and an item that looks mediocre under the current estimate might
be the one that resolves the uncertainty. A Bayesian linear model over the
features gives both a mean and a variance for each candidate. The optimistic
score is the mean plus a multiple of the standard deviation, so the ranking
deliberately spends some slots on informative items. That lowers immediate
accuracy and raises the chance of discovering a taste the profile would have
missed.

## Variants

| Variant | Signal | Training | Test HR@5 | NDCG@5 | Coverage |
|:--|:--|:--|--:|--:|--:|
| `content_based` | feature cosine | none | 0.850 | 0.324 | 0.842 |
| `hybrid` | factors plus content | MF and ridge | 0.938 | 0.543 | 0.633 |
| `exploration` | UCB over features | closed form | 0.875 | 0.351 | 0.500 |

`content_based` needs no training; the warm matrix is used only for the
popularity fallback. `hybrid` trains a small biased
matrix factorisation on the warm matrix, which is why it needs `factors`,
`epochs`, `learning_rate` and `reg`. `exploration` is closed form: its only
active settings are `ridge`, which controls the prior precision, and `beta`,
which controls how much of the score is optimism.

All three take the same `fit(R, F)` and `scores(observed)` calls, so the demo
can compare them on identical cold users. `blend` only affects `hybrid`; with
`blend` close to zero the collaborative score dominates, and with a very large
value the score is the content ranking.

The coverage column is the fraction of the 120 items that appear in any user's
top five. Content has the highest coverage because cosine similarities are spread out;
the hybrid concentrates on items its factors expect to win; exploration covers
less than either but far more than popularity, because its optimism bonus
spreads some slots across items the posterior cannot rule out.

## Derivation

### Content profile

Let $x_i\in\mathbb{R}^{k}$ be the feature vector of item $i$ and let
$S$ be the set of items the cold user has touched. The profile and score are

$$
\bar x=\frac{1}{|S|}\sum_{i\in S}x_i,\qquad
s_i=\frac{\bar x^\top x_i}{\|\bar x\|\,\|x_i\|}.
\qquad (1)$$

Cosine similarity ignores magnitude, so a long description and a short one
with the same direction are treated alike. When $S$ is empty there is no
profile, and the implementation falls back to the warm popularity vector. That
is a deliberate choice: a user with no signal should see what works, not a
random list.

### Hybrid factorisation

The warm matrix $R\in\{0,1\}^{n_u\times n_i}$ is modelled with a biased
factorisation,

$$
s_{ui}=\mu+b_u+b_i+p_u^\top q_i,\qquad
L=\frac{1}{n_un_i}\sum_{u,i}\left[\log\left(1+e^{s_{ui}}\right)-R_{ui}s_{ui}\right]
+\frac{\lambda}{2}\left(\|P\|^2+\|Q\|^2\right),
\qquad (2)$$

trained full-batch with Adam. The bias terms absorb the popularity of users and
items; the factors carry the personal signal. This is a deliberately small
model: the point is to produce usable item factors, not to win a benchmark.

The content-to-factor map is a ridge regression from features to the learned
item factors,

$$
W=\arg\min_{W}\|FW-Q\|^2+\lambda\|W\|^2
=\left(F^\top F+\lambda I\right)^{-1}F^\top Q,
\qquad (3)$$

so a new item with features $x$ receives $\hat q=x^\top W$ without any
interactions. For a cold user, the observed items give a tiny least-squares
problem with a target of one:

$$
p=\arg\min_{p}\sum_{i\in S}\left(p^\top\hat q_i-1\right)^2+\lambda\|p\|^2
=\left(\hat Q_S^\top\hat Q_S+\lambda I\right)^{-1}\hat Q_S^\top\mathbf{1}.
\qquad (4)$$

The target of one is a modelling choice: the observed items are treated as
positive examples of the user's taste, and the ridge term keeps the solution
finite when $|S|<d$. The collaborative score is $\hat q_i^\top p$. It is
standardised across the catalogue, then blended with the content score:

$$
s_i=\alpha\,\tilde s^{\mathrm{cf}}_i+(1-\alpha)\,s^{\mathrm{content}}_i,
\qquad
\alpha=\frac{|S|}{|S|+\kappa}.
\qquad (5)$$

The standardisation is necessary because the two scores live on different
scales: the collaborative score is an unnormalised inner product, while the
cosine lies in $[-1,1]$. The weight $\alpha$ is the only place where the amount
of evidence enters. At $|S|=3$ and $\kappa=4$, content still gets four sevenths
of the score; at $|S|=40$, collaboration dominates.

### Exploration

The exploration variant puts a Bayesian linear model on the reward. The user's
taste is a coefficient vector $\theta\in\mathbb{R}^{k}$, with a zero-mean
Gaussian prior of precision $\lambda$. Each observed item contributes a
pseudo-observation with target one. The posterior precision and mean are

$$
A=\lambda I+\sum_{i\in S}x_ix_i^\top,\qquad
b=\sum_{i\in S}x_i,\qquad
\theta=A^{-1}b.
\qquad (6)$$

The predictive variance of item $i$ is $x_i^\top A^{-1}x_i$, so the optimistic
score is

$$
s_i=x_i^\top\theta+\beta\sqrt{x_i^\top A^{-1}x_i}.
\qquad (7)$$

The first term exploits what the user seems to like; the second explores items
whose direction the observations do not constrain. With $S$ empty, $\theta=0$
and the score is $\beta\|x_i\|/\sqrt{\lambda}$, which ranks by feature norm:
the model starts by showing distinctive items and learns from the response.
The bonus shrinks as observations accumulate, because $A^{-1}$ shrinks in every
direction.

The UCB is a one-step policy. It does not plan a sequence of recommendations,
and it assumes the reward is linear in the features. Those are strong
assumptions, but they make the exploration term auditable, which is the point
of the atom.

## Code walkthrough

The file has scalar helpers, the model, and the demo. The model keeps the
features, a popularity fallback, and whichever arrays the variant needs.

### Fit and the content map

`fit` validates the warm matrix and the feature matrix, then builds the
variant-specific state.

```python
        self.n_items_ = n_items
        self.features_ = F
        self.popularity_ = R.mean(axis=0)
        self.loss_ = []
        if self.variant == "hybrid":
            self.P_, self.Q_ = self._fit_factors(R)
            gram = F.T @ F + self.ridge * np.eye(F.shape[1])
            self.W_ = np.linalg.solve(gram, F.T @ self.Q_)
            self.Q_hat_ = F @ self.W_
```

The ridge map is one `solve`: the Gram matrix is $k\times k$, where $k$ is
the number of features, not the number of items, so this stays cheap even for a
large catalogue. `Q_hat_` is the content-predicted factor for every item,
including warm ones; the cold path only ever reads it.

### The factorisation

The internal MF is full-batch and uses the same logit form as (2).

```python
        for step in range(1, self.epochs + 1):
            logits = mu + bu[:, None] + bi[None, :] + P @ Q.T
            prob = _sigmoid(logits)
            dz = (prob - R) / R.size
            grads = {
                "P": dz @ Q + self.reg * P,
                "Q": dz.T @ P + self.reg * Q,
                "bu": dz.sum(axis=1),
                "bi": dz.sum(axis=0),
                "mu": np.array(float(dz.sum())),
            }
```

`dz` is the gradient of the mean binary cross entropy with respect to the
logits. The factor gradients are matrix products over the whole warm matrix,
and the bias gradients are row and column sums. There is no sampling here: with
500 users and 120 items the full matrix is small, and a deterministic gradient
is easier to reason about than a negative sampler.

### Content scores

The profile path centres on the mean feature vector and a cosine product.

```python
    def _content_scores(self, observed: np.ndarray) -> np.ndarray:
        F = self.features_
        if observed.size == 0:
            return self.popularity_.copy()
        profile = F[observed].mean(axis=0)
        unit_profile = profile / max(float(np.linalg.norm(profile)), 1e-12)
        return _unit_rows(F) @ unit_profile
```

`_unit_rows` divides every row by its norm, so the matrix product is a vector
of cosines. The `max` guard handles a profile that is exactly zero, which can
happen if the observed features cancel. The empty branch returns a copy of the
popularity vector so the caller cannot mutate the stored state.

### Hybrid scores

The hybrid path solves for a user vector and blends two standardised scores.

```python
        content = self._content_scores(observed)
        if observed.size == 0:
            return content
        q_hat = self.Q_hat_
        q_seen = q_hat[observed]
        gram = q_seen.T @ q_seen + self.ridge * np.eye(q_seen.shape[1])
        p = np.linalg.solve(gram, q_seen.T @ np.ones(len(observed)))
        collaborative = q_hat @ p
        scale = float(np.std(collaborative))
        if scale > 0.0:
            collaborative = (collaborative - np.mean(collaborative)) / scale
        weight = len(observed) / (len(observed) + self.blend)
        return weight * collaborative + (1.0 - weight) * content
```

`q_seen` has shape $|S|\times d$, so the Gram matrix is $d\times d$ and the
solve is constant-time in the catalogue. The collaborative score is
standardised to zero mean and unit variance before mixing, because otherwise
the inner product's scale would drown the cosine. `weight` implements (5); with
`blend` at four and three observations, content still has the larger share.

### Exploration scores

The exploration path builds the posterior in feature space.

```python
        if self.variant == "exploration":
            F = self.features_
            if observed.size == 0:
                theta = np.zeros(F.shape[1])
                A = self.ridge * np.eye(F.shape[1])
            else:
                X = F[observed]
                A = self.ridge * np.eye(F.shape[1]) + X.T @ X
                theta = np.linalg.solve(A, X.T @ np.ones(len(observed)))
            solved = np.linalg.solve(A, F.T)
            uncertainty = np.sqrt(np.maximum(np.sum(F * solved.T, axis=1), 0.0))
            bonus = self.beta * uncertainty
            if observed.size == 0:
                return bonus
            return F @ theta + bonus
```

`A` is $k\times k$, so `np.linalg.solve(A, F.T)` computes $A^{-1}x_i$ for every
item in one call. The elementwise product with `F` then gives the quadratic
form, and the `maximum` guards against a tiny negative value from round-off
before the square root. The empty branch returns the pure bonus, which is the
prior-variance ranking described above.

### Checking the limits

The demo pins the behaviour at the two ends of the blend.

```python
    empty = models["hybrid"].scores(np.array([], dtype=int))
    pure = models["content_based"].scores(np.array([], dtype=int))
    assert np.allclose(empty, pure)
    conservative = ColdStart(variant="hybrid", blend=1e12).fit(R, F)
    near = conservative.scores(observed[0])
    assert np.corrcoef(near, content_scores)[0, 1] > 0.999
```

With no observed items, the hybrid has no user vector and must fall back to the
content score, so the two arrays are identical. As the blend constant grows,
the weight on collaboration goes to zero, and the hybrid ranking must converge
to the content ranking. Correlating the scores rather than comparing ranks
avoids ties. These limits are the cheapest way to catch a sign error in the
weight or a missed branch.

## Complexity

Let $n_u$ and $n_i$ be the warm users and items, $k$ the number of content
features, $d$ the factor dimension, $|S|$ the cold user's observations, and
$E$ the number of factorisation epochs.

| Variant | Fit | Score one user | Memory |
|:--|:--|:--|:--|
| `content_based` | $O(n_ik)$ | $O(n_ik)$ | $O(n_ik)$ |
| `hybrid` | $O(En_un_id+n_ik(d+k)+k^3)$ | $O(n_id+d^3)$ | $O(n_ik+n_id+n_ud)$ |
| `exploration` | $O(n_ik)$ | $O(n_ik^2+k^3)$ | $O(n_ik)$ |

The hybrid fit is dominated by the factorisation when the warm matrix is
large; the ridge map and the solves are cubic in $d$ and $k$, which are small.
Scoring is linear in the catalogue for every variant: a cosine product for
content, a matrix-vector product for the hybrid, and a quadratic form for
exploration. Exploration additionally factors a $k\times k$ matrix once per
call; caching the factorisation between calls would remove the cubic term at
the price of stale uncertainty.

The demo's matrices are tiny, so all three variants run in well under a second.
The numbers that matter at production scale are $n_i k$ for the feature store
and $n_i d$ for the item factors, not the model itself.

## Failure modes

1. **Content is a proxy, not the target.** Features describe what an item is,
   not why a user chose it. A category that correlates with popularity can
   dominate the profile, and an item with a missing or noisy description gets a
   poor vector. Inspect the feature weights, and keep a popularity fallback for
   users whose profile is empty or degenerate.

2. **The cold user has no click at all.** With $S=\emptyset$, content_based
   returns popularity, hybrid returns content, and exploration returns a
   feature-norm prior. None is personalised. The first session should be
   designed for learning: ask for a few preferences, show diverse items, and
   treat the first clicks as evidence rather than as a stable profile.

3. **The ridge map only knows the warm catalogue.** Features that never
   appeared among warm items are mapped by extrapolation, and the resulting
   factors can be far outside the training distribution. Clipping the mapped
   factors to the observed range, or fitting the map on a broader sample, makes
   the cold item scores less wild.

4. **The blend constant is a hyperparameter, not a constant.** $\kappa$ should
   reflect how quickly a user's vector becomes reliable, which depends on the
   catalogue and the feedback density. Too large and the model stays
   content-based forever; too small and a single click swings the ranking. Tune
   it on a held-out session, not on the same three observations used to fit.

5. **Exploration can hurt the metric it is measured on.** A UCB policy spends
   slots on uncertain items, so its top-$k$ hit rate can be lower than a
   greedy policy's. That is not a failure if the exploration uncovers
   a taste that improves later rounds, but it is a failure if the system is
   evaluated only on the current list. Track cumulative reward and coverage,
   not just the first ranking.

6. **Feedback loops amplify early mistakes.** Showing an item because it is
   uncertain produces a click or an impression that becomes training data.
   If the policy only learns from what it shows, the catalogue narrows. Keep a
   random or popularity control group, and log propensities so the logs can be
   corrected later.

7. **Held-out positives are a noisy ruler.** Five positives per user cannot
   distinguish a 0.02 difference in NDCG. Report confidence intervals, use more
   users, and pair ranking metrics with coverage and diversity. A single number
   on 80 synthetic users is a sanity check, not a benchmark.

## Applications

Cold start is the first screen of every recommender: a new user opens the app,
a new item is listed, a new article is published. Content profiles are the
cheapest baseline and the fallback when nothing else is available. The hybrid
map is the standard way to give a new item a collaborative vector before it
has interactions, and the same ridge trick appears in attribute-to-latent
models and in two-tower retrieval, where the item tower can consume content
features directly.

The exploration variant is a contextual bandit in miniature. The same UCB
score, with a richer feature map and a properly tracked posterior, is used for
news recommendation, ad allocation and any setting where the cost of showing an
item is low and the value of learning is high. The linear assumption is the
main limitation; replacing the features with a learned representation keeps the
algorithm and loses the closed form.

## References

- Schein, Popescul, Ungar and Pennock (2002), *Methods and Metrics for
  Cold-Start Recommendations*. Content profiles and the cold-start evaluation
  problem.
- Li, Chu, Langford and Schapire (2010), *A Contextual-Bandit Approach to
  Personalized News Article Recommendation*. The LinUCB algorithm behind the
  exploration variant.
- Rendle (2010), *Factorization Machines*. The factorisation used inside the
  hybrid.
- Saveski and Mantrach (2014), *Item Cold-Start Recommendations: Learning Local
  Collective Embeddings*. Mapping content to collaborative factors.
- Volkovs, Yu and Poutanen (2017), *DropoutNet: Addressing Cold Start in
  Recommender Systems*. A neural alternative that trains for missing inputs.
