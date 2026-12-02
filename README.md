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
`b(c)`, a non-quadratic residual). Neither extension is implemented here.

## Install

```bash
pip install -e ".[dev]"            # losses, toy experiment, tests
pip install -e ".[flux,dev]"       # + diffusers / peft / timm for FLUX.2 klein
pytest                             # 31 tests, about 30 s on CPU
```

## Layout

```
configs/            YAML configs; every tunable value is defined in dualfd/config.py
dualfd/
  config.py         configuration schema (dataclasses) and loader
  stats.py          moments, Fréchet distance, Gaussian OT map
  projection.py     PCA / whitening of features with the reference statistics
  losses/           dual_fd.py (critic), closed_form_fd.py (EMA baseline), base.py (shared interface)
  encoders.py       frozen feature encoders ("identity", "timm:<model>")
  generators/       toy.py (MLP), flux2_klein.py (diffusers + LoRA), base.py (interface)
  staged.py         staged backward pass (generator / decoder / encoder graphs never coexist)
  trainer.py        training loop, evaluation, checkpoints
  monitor.py        colour statistics, image grids, JSONL logs
scripts/            command-line entry points (see below)
tests/              unit and end-to-end tests
```

## Quick check on a synthetic problem (CPU)

```bash
python scripts/toy_experiment.py --config configs/toy.yaml --batch-sizes 4 16 64 --seeds 0 1 2
```

An MLP generator (32-dim output) is trained towards a mixture of Gaussians; "features" are the raw
outputs. Total generated samples are equal across rows (48k). FD is measured on 4,096 samples;
cells are mean [min, max] over 3 seeds.

| loss | batch | steps | FD at start | FD at end |
|---|---|---|---|---|
| dual_fd | 4 | 12000 | 166.1 | 6.31 [5.42, 7.49] |
| dual_fd | 16 | 3000 | 166.1 | 6.12 [4.38, 7.64] |
| dual_fd | 64 | 750 | 166.1 | 121.6 [120.6, 123.1] |
| closed_form_fd | 4 | 12000 | 166.1 | 5.23 [5.08, 5.43] |
| closed_form_fd | 16 | 3000 | 166.1 | 14.14 [12.77, 15.66] |
| closed_form_fd | 64 | 750 | 166.1 | 58.06 [48.58, 66.23] |

What this does and does not show:

* Both losses train at batch 4 and 16. The dual critic needs enough *updates*: with only 750 steps
  (batch 64) it has not caught up and does worse than the baseline.
* It is a 32-dimensional toy with no encoder and no images. It says nothing yet about image quality,
  collapse or colour drift on a real model.
* The settings matter (single-seed sweep at batch 16): `eig_clip: 4` slowed the dual loss a lot
  (FD 92-99 at the end instead of about 6), and the baseline needed `ema_decay: 0.99` rather than
  `0.999` (with 0.999 it ended at FD 89 with gradient clipping and above its starting value without).
  `configs/toy.yaml` uses the better value for each.

## FLUX.2 klein: the first real experiment

`configs/flux2_klein.yaml` distils `black-forest-labs/FLUX.2-klein-base-4B` (multi-step) into a one-step
student with LoRA. Put your prompts, one per line, in `data/prompts.txt`
(`data/prompts.example.txt` shows the format).

### Step 0 — check the critic on cached features (no generator training)

```bash
CFG=configs/flux2_klein.yaml
REF=outputs/flux2_klein/reference

# a. reference images from the multi-step teacher (with guidance)
python scripts/sample_teacher.py --config $CFG --num 5000 --out-dir $REF/images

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
python scripts/train.py --config $CFG
python scripts/train.py --config $CFG loss.type=closed_form_fd train.output_dir=outputs/flux2_klein/closed_form_fd
```

Any config value can be overridden as `key=value`. Each run directory contains:

* `train.jsonl` — loss, gradient norms, learning rate;
* `eval.jsonl` — on a fixed set of (prompt, seed) pairs: `color/*` (brightness, contrast, channel means,
  saturation) and `diversity/mean_pairwise_dist`; on `eval.fd_samples` samples: `fd/train_encoder`,
  `fd/working_space`, `fd/heldout_encoder`; plus critic diagnostics;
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
| `projection.mode`, `projection.k` | `pca_whiten` / `pca` / `none`, number of directions kept |
| `train.batch_size` | samples per update (gradient is exact for this batch, whatever the chunk sizes) |
| `train.stat_refresh_batch` | extra no-gradient samples per step, only for the statistics / critic |
| `train.warm_start_samples` | samples used to initialise the statistics / critic before step 1 |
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
* the FLUX.2 klein adapter with tiny random components: an `n`-step student reproduces the diffusers
  pipeline run for `n` steps without guidance, gradients reach the LoRA weights, teacher sampling ignores LoRA.

Not tested:

* anything with the real FLUX.2 klein weights, a real encoder's pretrained weights, a GPU, or mixed precision;
* `sample_teacher.py` (needs the real model); `extract_features.py` was only smoke-run with a randomly
  initialised encoder on random images and with the toy generator;
* memory use and speed.

Not implemented: prompt-conditional critic, higher-order (non-quadratic) critic, multi-GPU training,
export of the LoRA weights in the diffusers LoRA format.

## References

* Yang et al., *Representation Fréchet Loss for Visual Generation*, 2026. https://arxiv.org/abs/2604.28190
* FLUX.2 [klein] base 4B model card. https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
