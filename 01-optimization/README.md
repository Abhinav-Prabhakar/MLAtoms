# 01 · Optimization

> How a gradient becomes an update: first-order, adaptive, matrix-preconditioned and schedule design.

Optimisation is where most practical failures hide. This folder walks the ladder from SGD to matrix-orthogonalised updates, then covers the classical machinery (Newton, EM, proximal methods) that modern deep learning quietly reuses.

<!-- catalog:begin -->
**16 atoms · 97 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[SGD](sgd.md)**<br>[`sgd.py`](sgd.py) · 8 variants<br><span class="atom-table__blurb">The base update and the three ideas that made it work.</span> | 1 | [`vanilla`](sgd.md#vanilla) [`momentum`](sgd.md#momentum) [`nesterov`](sgd.md#nesterov) [`dampening`](sgd.md#dampening) [`weight_decay_l2`](sgd.md#weight_decay_l2) [`decoupled_wd`](sgd.md#decoupled_wd) [`clipping`](sgd.md#clipping) [`nesterov_restart`](sgd.md#nesterov_restart) |
| **[Adam / AdamW](adam.md)**<br>[`adam.py`](adam.py) · 8 variants<br><span class="atom-table__blurb">Bias-corrected moments with decoupled weight decay.</span> | 1 | [`adam`](adam.md#adam) [`adamw`](adam.md#adamw) [`amsgrad`](adam.md#amsgrad) [`nadam`](adam.md#nadam) [`adamax`](adam.md#adamax) [`radam`](adam.md#radam) [`adan`](adam.md#adan) [`eps_inside_sqrt`](adam.md#eps_inside_sqrt) |
| **[Adaptive methods](adaptive.md)**<br>[`adaptive.py`](adaptive.py) · 7 variants<br><span class="atom-table__blurb">Per-coordinate step sizes and their pathologies.</span> | 1 | [`adagrad`](adaptive.md#adagrad) [`adadelta`](adaptive.md#adadelta) [`rmsprop`](adaptive.md#rmsprop) [`rmsprop_centered`](adaptive.md#rmsprop_centered) [`yogi`](adaptive.md#yogi) [`signsgd`](adaptive.md#signsgd) [`sm3`](adaptive.md#sm3) |
| **[Schedules](schedules.md)**<br>[`schedules.py`](schedules.py) · 13 variants<br><span class="atom-table__blurb">Where to spend the learning rate over a training run.</span> | 1 | [`constant`](schedules.md#constant) [`step`](schedules.md#step) [`multistep`](schedules.md#multistep) [`exponential`](schedules.md#exponential) [`cosine`](schedules.md#cosine) [`cosine_restarts`](schedules.md#cosine_restarts) [`linear_warmup`](schedules.md#linear_warmup) [`one_cycle`](schedules.md#one_cycle) [`cyclical`](schedules.md#cyclical) [`plateau`](schedules.md#plateau) [`polynomial`](schedules.md#polynomial) [`inv_sqrt`](schedules.md#inv_sqrt) [`wsd`](schedules.md#wsd) |
| **[EM / MM](em.md)**<br>[`em.py`](em.py) · 6 variants<br><span class="atom-table__blurb">The monotone algorithm hiding inside k-means, GMMs, HMMs and VAEs.</span> | 1 | [`em`](em.md#em) [`mm`](em.md#mm) [`map_em`](em.md#map_em) [`gmm_em`](em.md#gmm_em) [`incremental_em`](em.md#incremental_em) [`hard_em`](em.md#hard_em) |
| **[Second-order](second_order.md)**<br>[`second_order.py`](second_order.py) · 8 variants<br><span class="atom-table__blurb">Curvature, quasi-Newton and trust regions.</span> | 2 | [`newton`](second_order.md#newton) [`damped_newton`](second_order.md#damped_newton) [`gauss_newton`](second_order.md#gauss_newton) [`levenberg_marquardt`](second_order.md#levenberg_marquardt) [`bfgs`](second_order.md#bfgs) [`lbfgs`](second_order.md#lbfgs) [`nonlinear_cg`](second_order.md#nonlinear_cg) [`trust_region`](second_order.md#trust_region) |
| **[Proximal methods](proximal.md)**<br>[`proximal.py`](proximal.py) · 8 variants<br><span class="atom-table__blurb">Optimisation when the objective has a nonsmooth part.</span> | 2 | [`ista`](proximal.md#ista) [`fista`](proximal.md#fista) [`proximal_gd`](proximal.md#proximal_gd) [`projected_gd`](proximal.md#projected_gd) [`admm`](proximal.md#admm) [`backtracking`](proximal.md#backtracking) [`split_bregman`](proximal.md#split_bregman) [`proximal_newton`](proximal.md#proximal_newton) |
| **[Weight averaging](weight_averaging.md)**<br>[`weight_averaging.py`](weight_averaging.py) · 7 variants<br><span class="atom-table__blurb">Free accuracy by averaging the trajectory instead of the gradients.</span> | 2 | [`ema`](weight_averaging.md#ema) [`swa`](weight_averaging.md#swa) [`swa_gaussian`](weight_averaging.md#swa_gaussian) [`model_soup`](weight_averaging.md#model_soup) [`greedy_soup`](weight_averaging.md#greedy_soup) [`checkpoint_avg`](weight_averaging.md#checkpoint_avg) [`polyak`](weight_averaging.md#polyak) |
| **[Lion](lion.md)**<br>[`lion.py`](lion.py) · 4 variants<br><span class="atom-table__blurb">Sign-based momentum from a single EMA; memory-light and strong on transformers.</span> | 2 | [`lion`](lion.md#lion) [`signum`](lion.md#signum) [`signsgd_momentum`](lion.md#signsgd_momentum) [`lion_tiny`](lion.md#lion_tiny) |
| **[LAMB](lamb.md)**<br>[`lamb.py`](lamb.py) · 3 variants<br><span class="atom-table__blurb">Layerwise adaptive moments for very large batches.</span> | 2 | [`lamb`](lamb.md#lamb) [`lans`](lamb.md#lans) [`lamb_no_bias`](lamb.md#lamb_no_bias) |
| **[Muon](muon.md)**<br>[`muon.py`](muon.py) · 4 variants<br><span class="atom-table__blurb">Orthogonalised momentum via Newton-Schulz; spectral-norm constrained updates.</span> | 3 | [`muon`](muon.md#muon) [`nesterov_muon`](muon.md#nesterov_muon) [`newton_schulz`](muon.md#newton_schulz) [`muon_hybrid`](muon.md#muon_hybrid) |
| **[SOAP](soap.md)**<br>[`soap.py`](soap.py) · 4 variants<br><span class="atom-table__blurb">Adam run inside the Shampoo preconditioner's eigenbasis.</span> | 3 | [`soap`](soap.md#soap) [`shampoo`](soap.md#shampoo) [`soap_muon`](soap.md#soap_muon) [`grafted`](soap.md#grafted) |
| **[Natural gradient](natural_gradient.md)**<br>[`natural_gradient.py`](natural_gradient.py) · 5 variants<br><span class="atom-table__blurb">Step in distribution space, not parameter space.</span> | 3 | [`ngd`](natural_gradient.md#ngd) [`fisher_diag`](natural_gradient.md#fisher_diag) [`kfac`](natural_gradient.md#kfac) [`ekfac`](natural_gradient.md#ekfac) [`tnt`](natural_gradient.md#tnt) |
| **[SAM](sam.md)**<br>[`sam.py`](sam.py) · 5 variants<br><span class="atom-table__blurb">Sharpness-aware minimisation: seek flat minima, generalise better.</span> | 3 | [`sam`](sam.md#sam) [`asan`](sam.md#asan) [`friendly_sam`](sam.md#friendly_sam) [`gsam`](sam.md#gsam) [`look_sam`](sam.md#look_sam) |
| **[Zeroth-order](zeroth_order.md)**<br>[`zeroth_order.py`](zeroth_order.py) · 4 variants<br><span class="atom-table__blurb">Optimise when gradients are unavailable or untrustworthy.</span> | 3 | [`spsa`](zeroth_order.md#spsa) [`finite_differences`](zeroth_order.md#finite_differences) [`evolution_strategies`](zeroth_order.md#evolution_strategies) [`ars`](zeroth_order.md#ars) |
| **[Lookahead](lookahead.md)**<br>[`lookahead.py`](lookahead.py) · 3 variants<br><span class="atom-table__blurb">Slow and fast weights: a wrapper that stabilises any optimiser.</span> | 3 | [`lookahead_k`](lookahead.md#lookahead_k) [`lookahead_radam`](lookahead.md#lookahead_radam) [`slow_fast`](lookahead.md#slow_fast) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
