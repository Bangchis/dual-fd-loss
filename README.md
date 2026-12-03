# dual-fd-loss

Experimental code for post-training a few-step generator with a **Fréchet loss in dual form**:
instead of computing the Fréchet distance (FD) in closed form from population statistics, a small
quadratic critic is learned from minibatches and tells every generated sample where to move.

The closed-form FD loss with EMA statistics (FD-loss, [Yang et al. 2026](https://arxiv.org/abs/2604.28190))
is included as the baseline, written in the same per-sample form so the two can be compared like for like.

> **Status.** A research prototype. The losses, the staged backward pass and the training loop are
> unit-tested and run end to end on a synthetic problem. The FLUX.2 klein adapter is tested only with
> tiny randomly initialised components; **it has not been run with the real pretrained weights**, and
> no result on real images exists yet. See [What has and has not been tested](#what-has-and-has-not-been-tested).

## Idea

Let `x` be encoder features of generated images and `y` of reference images, projected so that the
reference features have mean 0 and covariance `S_r`. The Fréchet distance is the 2-Wasserstein dual
restricted to quadratic potentials `phi(x) = 0.5 x^T A x + b^T x`:

```
FD = E|x|^2 + E|y|^2 - 2 min_{A,b} [ E phi(x) + E phi*(y) ],     phi*(y) = 0.5 (y - b)^T A^-1 (y - b)
```

* **Critic.** `(A, b)` is the transport map `x -> A x + b`. It takes one small step per batch
  (`m`, `M` are the batch mean and second moment):

  ```
  A <- A - lr/2 * (A M A - (S_r + b b^T))        b <- b - lr * (b + A m)
  ```

  The fixed point is the exact Gaussian optimal-transport map (`A Sigma_g A = S_r`). The step is linear
  in the batch moments, so (before clipping) its expectation does not depend on the batch size. A
  trust region (`max_rel_step`) and an optional eigenvalue clip (`eig_clip`) keep it stable.
* **Generator.** With the critic fixed, each sample regresses onto its own target:
  `loss = mean_i 0.5 |x_i - sg(A x_i + b)|^2`.

The baseline replaces the learned `(A, b)` by the closed-form map computed from EMA statistics. In both
cases the gradient with respect to the features is exactly half the gradient of FD
(`tests/test_losses.py::test_loss_gradient_is_half_the_fd_gradient`).

With a quadratic critic the two losses share the same optimum. What the dual form adds is (a) inexact,
regularised updates instead of an exact solve, and (b) a place to extend the critic (prompt-conditional
`b(c)`, a non-quadratic residual). A fixed (not learned) higher-order term is available, see
[Matching moments beyond the second](#matching-moments-beyond-the-second-optional); the
prompt-conditional critic is not implemented.

## Install

```bash
pip install -e ".[dev]"            # losses, toy experiment, tests
pip install -e ".[flux,dev]"       # + diffusers / peft / timm for FLUX.2 klein
pytest                             # 45 tests, about a minute on CPU
```

## Layout

```
configs/            YAML configs; every tunable value is defined in dualfd/config.py
dualfd/
  config.py         configuration schema (dataclasses) and loader
  stats.py          moments, Fréchet distance, Gaussian OT map
  projection.py     PCA / whitening of features with the reference statistics
  losses/           dual_fd.py (critic), closed_form_fd.py (EMA baseline), higher_order.py (3rd/4th
                    moments), base.py (shared interface)
  metrics.py        sliced Wasserstein and held-out moment errors
  encoders.py       frozen feature encoders ("identity", "timm:<model>")
  generators/       toy.py (MLP), flux2_klein.py (diffusers + LoRA), base.py (interface)
  staged.py         staged backward pass (generator / decoder / encoder graphs never coexist)
  trainer.py        training loop, evaluation, checkpoints
  monitor.py        colour statistics, diversity (overall and within prompt), image grids, JSONL logs
scripts/            command-line entry points (see below)
tests/              unit and end-to-end tests
docs/               flux2_klein_4xH100.md: step-by-step runbook for 4 GPUs and how the critic works (Vietnamese)
```

## Quick check on a synthetic problem (CPU)

```bash
python scripts/toy_experiment.py --config configs/toy.yaml --batch-sizes 4 16 64 --seeds 0 1 2
```

An MLP generator (32-dim output) is trained towards a mixture of Gaussians; "features" are the raw
outputs. Total generated samples are equal across rows (48k). FD is measured on 4,096 samples;
cells are mean [min, max] over 3 seeds.

| loss | batch | steps | FD at end |
|---|---|---|---|
| dual_fd | 4 | 12000 | 6.21 [5.32, 7.29] |
| dual_fd | 16 | 3000 | 6.13 [5.56, 6.85] |
| dual_fd | 64 | 750 | 121.8 [120.1, 122.8] |
| closed_form_fd | 4 | 12000 | 5.31 [4.35, 6.14] |
| closed_form_fd | 16 | 3000 | 12.19 [11.06, 13.00] |
| closed_form_fd | 64 | 750 | 64.8 [60.1, 73.7] |

FD at initialisation is about 166 for every seed; fresh samples of the target itself score 0.14.

What this does and does not show:

* Both losses train at batch 4 and 16. The dual critic needs enough *updates*: with only 750 steps
  (batch 64) it has not caught up and does worse than the baseline.
* It is a 32-dimensional toy with no encoder and no images. It says nothing yet about image quality,
  collapse or colour drift on a real model.
* The settings matter (single-seed sweep at batch 16): `eig_clip: 4` slowed the dual loss a lot
  (FD 92-99 at the end instead of about 6), and the baseline needed `ema_decay: 0.99` rather than
  `0.999` (with 0.999 it ended at FD 89 with gradient clipping and above its starting value without).
  `configs/toy.yaml` uses the better value for each.

## Matching moments beyond the second (optional)

FD only sees the mean and the covariance. `loss.higher_order.enabled=true` adds a term that matches
3rd and 4th moments (any `orders >= 3`) without storing moment tensors: features are projected onto the
`k` principal axes plus `num_random_directions` random unit directions, and on each 1-D projection the
expectation of normalised Hermite polynomials (`He_3 = s^3 - 3s`, `He_4 = s^4 - 6s^2 + 3`) is matched
to the reference. Each expectation is a scalar tracked by an EMA, so it works with small batches; see
`dualfd/losses/higher_order.py`. It needs the reference *features* (`data.reference_features`), not only
their statistics, and it can be combined with either Fréchet loss.

```bash
python scripts/toy_experiment.py --config configs/toy.yaml --target manifold \
    --higher-order off on --seeds 0 1 2 -- projection.k=8 train.steps=12000
```

Toy results at batch 16, 12,000 steps, mean over 3 seeds. `SW` is the sliced 2-Wasserstein distance and
`err3` / `err4` the 3rd / 4th Hermite-moment errors, all on random directions **not** used for training;
`FDw` is FD in the working space. "floor" is what fresh samples of the target itself score.

Target `manifold` (3-dimensional skewed latent, curved embedding in 32 dimensions, `k = 8`):

| loss | higher order | FDw | SW | err3 | err4 |
|---|---|---|---|---|---|
| dual_fd | off | 0.50 | 0.319 | 0.334 | 0.339 |
| dual_fd | on | 0.67 | 0.274 | 0.179 | 0.290 |
| closed_form_fd | off | 2.59 | 0.491 | 0.478 | 0.524 |
| closed_form_fd | on | 2.01 | 0.393 | 0.287 | 0.425 |
| floor | | 0.02 | 0.095 | 0.031 | 0.059 |

Target `mixture` (four Gaussians in 32 dimensions, `k = 32`):

| loss | higher order | FDw | SW | err3 | err4 |
|---|---|---|---|---|---|
| dual_fd | off | 2.38 | 0.178 | 0.099 | 0.099 |
| dual_fd | on | 2.18 | 0.179 | 0.103 | 0.101 |
| closed_form_fd | off | 5.35 | 0.269 | 0.172 | 0.227 |
| closed_form_fd | on | 4.91 | 0.242 | 0.134 | 0.160 |
| floor | | 0.09 | 0.039 | 0.016 | 0.019 |

Reading these honestly:

* On the manifold target the 3rd-moment error drops clearly with the dual loss (0.334 -> 0.179, the
  seed ranges do not overlap) and `SW` improves a little (0.319 -> 0.274). The 4th-moment error is
  inconclusive (seed range 0.17-0.42 with the term on) and `FDw` gets slightly worse and noisier.
* On the mixture target the term makes no measurable difference for the dual loss: random 1-D
  projections of a 32-dimensional mixture are close to Gaussian, so there is little for it to match.
* Every row is still far from the floor. The term helps where the data are visibly non-Gaussian along
  projections; it is not a fix for everything two moments miss (e.g. multi-modality).
* A single-seed sweep on the manifold target found `weight: 1` best; `5` and `20` hurt `FDw` and `SW`.
  With `k = 16` (more directions than the data really span) the Fréchet part itself did badly.

## FLUX.2 klein: the first real experiment

`configs/flux2_klein.yaml` distils `black-forest-labs/FLUX.2-klein-base-4B` (multi-step) into a one-step
student with LoRA. Put your prompts, one per line, in `data/prompts.txt`
(`data/prompts.example.txt` shows the format).

### Step 0 — check the critic on cached features (no generator training)

```bash
CFG=configs/flux2_klein.yaml
REF=outputs/flux2_klein/reference

# a. reference images from the multi-step teacher (with guidance). Image i uses prompt i and its own
#    seed, so the work can be split across GPUs with --start; rerunning skips images that exist.
python scripts/sample_teacher.py --config $CFG --num 5000 --out-dir $REF/images
#    e.g. on GPU 1 of 4:  CUDA_VISIBLE_DEVICES=1 python scripts/sample_teacher.py ... --start 1250 --num 1250

# b. features and statistics, training encoder and held-out encoder
python scripts/extract_features.py --config $CFG --source folder --images-dir $REF/images --out $REF/feats_dinov2.pt
python scripts/compute_stats.py --features $REF/feats_dinov2.pt --out $REF/stats_dinov2.pt
python scripts/extract_features.py --config $CFG --source folder --images-dir $REF/images --encoder heldout --out $REF/feats_clip.pt
python scripts/compute_stats.py --features $REF/feats_clip.pt --out $REF/stats_clip.pt

# c. features of the student at initialisation (the base model run in one step)
python scripts/extract_features.py --config $CFG --source student --num 5000 --out outputs/flux2_klein/student_init/feats_dinov2.pt

# d. run the critic on those features
python scripts/check_critic.py --config $CFG --features outputs/flux2_klein/student_init/feats_dinov2.pt
```

`check_critic.py` prints the FD of the student features before and after the learned map, and after
the exact closed-form map. Healthy: `critic_finite: True` and `fd_after_dual_critic` far below
`fd_student`. `fd_student` itself tells you how far the one-step initialisation is from the teacher.

### Step 1 — train, with the baseline next to it

```bash
WARM=train.warm_start_features=outputs/flux2_klein/student_init/feats_dinov2.pt
python scripts/train.py --config $CFG $WARM
python scripts/train.py --config $CFG $WARM loss.type=closed_form_fd train.output_dir=outputs/flux2_klein/closed_form_fd
```

`train.warm_start_features` initialises the critic (or the baseline's statistics) from the features
cached in step 0c instead of generating new samples. Training uses one GPU per process;
[docs/flux2_klein_4xH100.md](docs/flux2_klein_4xH100.md) lays out four parallel arms for a 4-GPU machine.
The fixed evaluation set is 4 prompts × 4 seeds (`eval.fixed_prompt_repeats`): one prompt per row of
the image grid, and `diversity/within_prompt_dist` in `eval.jsonl` drops towards 0 if the student
starts ignoring the noise for a prompt.

Any config value can be overridden as `key=value`. Each run directory contains:

* `train.jsonl` — loss, gradient norms, learning rate;
* `eval.jsonl` — on a fixed set of (prompt, seed) pairs: `color/*` (brightness, contrast, channel means,
  saturation) and `diversity/mean_pairwise_dist`; on `eval.fd_samples` samples: `fd/train_encoder`,
  `fd/working_space`, `fd/heldout_encoder`, and, if `data.reference_features` is set,
  `sample/sliced_wasserstein` and `sample/moment_err_order*`; plus critic diagnostics;
* `samples/step_*.png` — the fixed set as an image grid;
* `checkpoints/step_*.pt` — LoRA weights, loss state, optimiser (`train.resume=<path>` continues a run).

What to look at, comparing the two runs:

1. `fd/heldout_encoder` over steps (the encoder not used for training);
2. `color/brightness` and the channel means over steps — oscillation shows up here;
3. the image grids — collapse shows up here, and as a falling `diversity/mean_pairwise_dist`.

### Knobs worth knowing

| key | meaning |
|---|---|
| `loss.type` | `dual_fd` or `closed_form_fd` |
| `loss.dual.critic_lr`, `max_rel_step` | critic step size and trust region |
| `loss.dual.eig_clip` | bound on the critic's eigenvalues (off by default; slows convergence) |
| `loss.closed_form.ema_decay`, `shrinkage` | baseline statistics; `shrinkage > 0` is the regularised baseline |
| `loss.higher_order.*` | optional 3rd/4th-moment term (`enabled`, `orders`, `weight`, `num_random_directions`, `clip`, `start_after_updates`) |
| `data.reference_features` | reference feature file; needed for the higher-order term and for `sample/*` metrics |
| `projection.mode`, `projection.k` | `pca_whiten` / `pca` / `none`, number of directions kept |
| `train.batch_size` | samples per update (gradient is exact for this batch, whatever the chunk sizes) |
| `train.stat_refresh_batch` | extra no-gradient samples per step, only for the statistics / critic |
| `train.warm_start_samples` | samples used to initialise the statistics / critic before step 1 |
| `train.warm_start_features`, `warm_start_epochs` | same, from a cached student feature file (takes precedence; no generation) |
| `eval.num_fixed`, `eval.fixed_prompt_repeats` | fixed monitoring set: number of images and seeds per prompt |
| `generator.chunk_size`, `decode_chunk_size`, `encoder.chunk_size` | memory vs speed; do not change the result |
| `generator.flux2_klein.num_steps` | sampling steps of the student (start from 4 if 1 is too far) |

Memory: the backward pass is staged, so peak memory is one chunk of the heaviest stage (see
`dualfd/staged.py`), at the cost of one extra generator forward pass per step. With 4B parameters, the
frozen weights are loaded in `weights_dtype` (bf16 by default) and only the LoRA weights are trained in
float32. The VAE decode at the training resolution is usually the largest single stage. None of this has
been measured on the real model yet.

## What has and has not been tested

Tested (CPU, `pytest`):

* statistics, FD, Gaussian OT map, PCA / whitening;
* loss gradient equals half the FD gradient; the dual critic converges to the closed-form map from
  batches of 16 and stays positive definite under extreme batches;
* the staged backward pass reproduces the end-to-end gradient;
* the trainer end to end on the toy problem with both losses, checkpoints and resume, `check_critic.py`;
* the higher-order term: Hermite normalisation, that it detects skewness, that following its gradient
  reduces held-out moment errors;
* the FLUX.2 klein adapter with tiny random components: an `n`-step student reproduces the diffusers
  pipeline run for `n` steps without guidance, gradients reach the LoRA weights, teacher sampling ignores LoRA;
* the documented FLUX workflow script by script (sharded `sample_teacher.py`, `extract_features.py`,
  `compute_stats.py`, `check_critic.py`, `train.py` for both losses) on a tiny randomly initialised
  pipeline saved to disk, including the text encoder and tokenizer path. This checks the plumbing, not
  the numbers.

Not tested:

* anything with the real FLUX.2 klein weights, a real encoder's pretrained weights, a GPU, or mixed precision;
* memory use and speed.

Not implemented: prompt-conditional critic, a learned non-quadratic critic, multi-GPU training,
export of the LoRA weights in the diffusers LoRA format.

## References

* Yang et al., *Representation Fréchet Loss for Visual Generation*, 2026. https://arxiv.org/abs/2604.28190
* FLUX.2 [klein] base 4B model card. https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
