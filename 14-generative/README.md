# 14 · Generative models

> Models that produce data: latent, adversarial, flow and diffusion.

Four families, one question: how do you represent and sample a distribution? Latent-variable models give you a decoder, GANs give you sharpness, flows give you exact likelihood, diffusion gives you both quality and control.

<!-- catalog:begin -->
**13 atoms · 64 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Variational autoencoder](vae.md)**<br>[`vae.py`](vae.py) · 5 variants<br><span class="atom-table__blurb">ELBO, reparameterisation and posterior collapse.</span> | 1 | [`standard`](vae.md#standard) [`conditional`](vae.md#conditional) [`iwae`](vae.md#iwae) [`beta`](vae.md#beta) [`collapse_fix`](vae.md#collapse_fix) |
| **[GAN](gan.md)**<br>[`gan.py`](gan.py) · 7 variants<br><span class="atom-table__blurb">Minimax training, loss variants and mode collapse.</span> | 1 | [`vanilla`](gan.md#vanilla) [`dcgan`](gan.md#dcgan) [`lsgan`](gan.md#lsgan) [`hinge`](gan.md#hinge) [`non_saturating`](gan.md#non_saturating) [`conditional`](gan.md#conditional) [`infogan`](gan.md#infogan) |
| **[Diffusion (DDPM)](diffusion.md)**<br>[`diffusion.py`](diffusion.py) · 6 variants<br><span class="atom-table__blurb">Forward/reverse processes, noise schedules and the ELBO.</span> | 1 | [`ddpm`](diffusion.md#ddpm) [`linear_schedule`](diffusion.md#linear_schedule) [`cosine_schedule`](diffusion.md#cosine_schedule) [`v_prediction`](diffusion.md#v_prediction) [`epsilon_prediction`](diffusion.md#epsilon_prediction) [`latent_diffusion`](diffusion.md#latent_diffusion) |
| **[Wasserstein GAN](wgan.md)**<br>[`wgan.py`](wgan.py) · 4 variants<br><span class="atom-table__blurb">Wasserstein distance, Lipschitz constraints and gradient penalty.</span> | 2 | [`wgan`](wgan.md#wgan) [`wgan_gp`](wgan.md#wgan_gp) [`wgan_lp`](wgan.md#wgan_lp) [`spectral_norm`](wgan.md#spectral_norm) |
| **[DDIM](ddim.md)**<br>[`ddim.py`](ddim.py) · 4 variants<br><span class="atom-table__blurb">Deterministic, fast sampling and the eta knob.</span> | 2 | [`ddim`](ddim.md#ddim) [`eta_sampling`](ddim.md#eta_sampling) [`ddim_inversion`](ddim.md#ddim_inversion) [`few_step`](ddim.md#few_step) |
| **[Guidance](guidance.md)**<br>[`guidance.py`](guidance.py) · 4 variants<br><span class="atom-table__blurb">Trading diversity for fidelity at sampling time.</span> | 2 | [`classifier`](guidance.md#classifier) [`classifier_free`](guidance.md#classifier_free) [`negative_prompt`](guidance.md#negative_prompt) [`rescale_cfg`](guidance.md#rescale_cfg) |
| **[Normalising flows](flows.md)**<br>[`flows.py`](flows.py) · 6 variants<br><span class="atom-table__blurb">Exact likelihoods through invertible transformations.</span> | 2 | [`realnvp`](flows.md#realnvp) [`glow`](flows.md#glow) [`coupling`](flows.md#coupling) [`autoregressive_flow`](flows.md#autoregressive_flow) [`spline_flow`](flows.md#spline_flow) [`continuous_flow`](flows.md#continuous_flow) |
| **[VQ-VAE](vq_vae.md)**<br>[`vq_vae.py`](vq_vae.py) · 6 variants<br><span class="atom-table__blurb">Discrete codebooks, straight-through gradients, codebook collapse.</span> | 2 | [`vq_vae`](vq_vae.md#vq_vae) [`vq_vae2`](vq_vae.md#vq_vae2) [`ema_codebook`](vq_vae.md#ema_codebook) [`commitment_loss`](vq_vae.md#commitment_loss) [`straight_through`](vq_vae.md#straight_through) [`residual_vq`](vq_vae.md#residual_vq) |
| **[Beta-VAE](beta_vae.md)**<br>[`beta_vae.py`](beta_vae.py) · 4 variants<br><span class="atom-table__blurb">Disentanglement pressure and its decomposition.</span> | 3 | [`beta`](beta_vae.md#beta) [`beta_tc`](beta_vae.md#beta_tc) [`factor_vae`](beta_vae.md#factor_vae) [`dip_vae`](beta_vae.md#dip_vae) |
| **[Score-based models](score_sde.md)**<br>[`score_sde.py`](score_sde.py) · 5 variants<br><span class="atom-table__blurb">Score matching, probability-flow ODEs, predictors and correctors.</span> | 3 | [`score_matching`](score_sde.md#score_matching) [`denoising_score`](score_sde.md#denoising_score) [`predictor_corrector`](score_sde.md#predictor_corrector) [`ode_solver`](score_sde.md#ode_solver) [`annealed_langevin`](score_sde.md#annealed_langevin) |
| **[Autoregressive generation](autoregressive_gen.md)**<br>[`autoregressive_gen.py`](autoregressive_gen.py) · 4 variants<br><span class="atom-table__blurb">PixelCNN-style masked likelihoods.</span> | 3 | [`pixelcnn`](autoregressive_gen.md#pixelcnn) [`gated_pixelcnn`](autoregressive_gen.md#gated_pixelcnn) [`pixelcnn_pp`](autoregressive_gen.md#pixelcnn_pp) [`masked_attention`](autoregressive_gen.md#masked_attention) |
| **[Energy-based models](energy_based.md)**<br>[`energy_based.py`](energy_based.py) · 5 variants<br><span class="atom-table__blurb">Energy functions, contrastive divergence and Langevin sampling.</span> | 3 | [`ebm`](energy_based.md#ebm) [`contrastive_divergence`](energy_based.md#contrastive_divergence) [`langevin`](energy_based.md#langevin) [`jem`](energy_based.md#jem) [`noise_contrastive`](energy_based.md#noise_contrastive) |
| **[Flow matching](flow_matching.md)**<br>[`flow_matching.py`](flow_matching.py) · 4 variants<br><span class="atom-table__blurb">Optimal-transport paths and rectified flow.</span> | 3 | [`flow_matching`](flow_matching.md#flow_matching) [`rectified_flow`](flow_matching.md#rectified_flow) [`stochastic_interpolant`](flow_matching.md#stochastic_interpolant) [`optimal_transport`](flow_matching.md#optimal_transport) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
