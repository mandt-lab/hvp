<h1 align="center">Hierarchical Variational Policies for Reward-Guided Diffusion</h1>
<h3 align="center"><strong>NeurIPS&nbsp;2026</strong></h3>

<div align="center">
  Kushagra Pandey *
  &emsp;<b>·</b>&emsp;
  Farrin Marouf Sofian *
  &emsp;<b>·</b>&emsp;
  Jan Niklas Groeneveld
  &emsp;<b>·</b>&emsp;
  Felix Draxler
  &emsp;<b>·</b>&emsp;
  Stephan Mandt
  <br>
  University of California, Irvine &emsp; (* equal contribution)
</div>

<p align="center">
  <a href="https://openreview.net/forum?id=AJenxpWZXp"><b>Paper (OpenReview)</b></a>
</p>

<p align="center">
  <img src="assets/sr4_comparison.jpg" alt="4x super-resolution of an ImageNet image: measurement, reference, SHVP, AHVP, RED-Diff, HyperNoise, DEFT and Adjoint Matching" width="100%">
</p>
<p align="center">
  <em>4x super-resolution on ImageNet-256: SHVP and AHVP (ours) next to RED-Diff, HyperNoise, DEFT and Adjoint Matching.</em>
</p>

## Overview

Guiding a pretrained diffusion model towards a downstream objective, such as an
inverse problem, usually needs expensive test-time optimization. We instead
amortize the guidance into two lightweight policies that sit on top of a frozen
diffusion model:

<p align="center">
  <img src="assets/overview.gif" alt="Animation of AHVP sampling, unrolled over time. A noise predictor E_phi maps Gaussian noise and the measurement y to the initial noise x_T. Then, at every step, a policy pi_psi samples a control u_t from the state x_t and the measurement; the control is added to the state and the frozen pretrained denoiser steps to x_{t-1}, until the sample x_0." width="100%">
</p>
<p align="center">
  <em>AHVP samples in a single rollout. (1) The noise predictor E<sub>φ</sub> sets the initial noise x<sub>T</sub> from the measurement y. (2) At every step, the policy π<sub>ψ</sub> samples a control u<sub>t</sub> that perturbs x<sub>t</sub> before the frozen denoiser.</em>
</p>

- **AHVP** (Amortized Hierarchical Variational Policies) is fully amortized. A
  noise policy predicts the initial state, and a per-step policy adds a control
  to the state at every denoising step. Sampling is a single 8-step rollout with
  no inner optimization.
- **SHVP** (Semi-amortized HVP) uses the AHVP policies as an initialization and
  refines each control with a few gradient steps.

## Results

<p align="center">
  <img src="assets/quality_speed.png" alt="LPIPS against runtime per sample for 4x super-resolution on FFHQ-256 and ImageNet-256: AHVP and SHVP lie below the baselines of similar runtime" width="100%">
</p>
<p align="center">
  <em>Perceptual quality (LPIPS, lower is better) against runtime per sample on 4x super-resolution. On FFHQ, HyperNoise and Adjoint Matching have the same runtime and LPIPS, so their markers are drawn side by side.</em>
</p>

<p align="center">
  <img src="assets/hdr_comparison.jpg" alt="HDR reconstructions of an FFHQ face and an ImageNet rabbit: measurement, reference, SHVP, AHVP, RED-Diff, DAPS, HyperNoise, NDTM, DEFT and Adjoint Matching" width="100%">
</p>
<p align="center">
  <em>HDR reconstruction on FFHQ-256 (top) and ImageNet-256 (bottom). Red boxes mark artifacts in baseline samples; green boxes mark the same regions in ours.</em>
</p>

AHVP and SHVP on all four tasks, as LPIPS / FID (lower is better) with the
runtime per sample in the column header:

| Task | FFHQ-256<br>AHVP (0.6 s) | FFHQ-256<br>SHVP (4.1 s) | ImageNet-256<br>AHVP (1.3 s) | ImageNet-256<br>SHVP (5.8 s) |
|---|:---:|:---:|:---:|:---:|
| Super-resolution 4x | 0.073 / 45.17 | 0.059 / 38.50 | 0.244 / 84.44 | 0.202 / 65.54 |
| Super-resolution 8x | 0.219 / 88.33 | 0.134 / 62.48 | 0.514 / 192.07 | 0.445 / 135.66 |
| Random inpainting (90%) | 0.113 / 80.21 | 0.065 / 44.53 | 0.239 / 111.27 | 0.309 / 100.55 |
| HDR | 0.089 / 45.76 | 0.073 / 43.35 | 0.138 / 61.01 | 0.135 / 50.63 |

All numbers use 8 sampling steps and 100 evaluation images; runtimes are measured
on a single A6000 GPU. Table 1 of the paper has the full comparison with the
baselines.

## Quickstart

```bash
git clone https://github.com/mandt-lab/hvp.git && cd hvp
conda env create -f environment.yaml && conda activate hvp

export EXP_ROOT=/path/to/experiments           # runs are written here
export CKPT_ROOT=/path/to/checkpoints          # the pretrained diffusion models are downloaded here
export FFHQ_ROOT=/path/to/ffhq_lmdb            # the FFHQ LMDBs are built here
export FFHQ_IMAGES=/path/to/images1024x1024    # the 70,000 FFHQ images, read only by setup.sh

bash scripts/setup.sh ffhq                     # one-time setup
bash scripts/run_baseline.sh ddrm sr4 ffhq     # optional: check the installation with a 10-step baseline

bash scripts/train_stage1.sh sr4 ffhq          # Stage 1: noise policy
bash scripts/train_stage2.sh sr4 ffhq          # Stage 2: per-step policy
bash scripts/sample.sh ahvp sr4 ffhq           # sample the 100 evaluation images and compute the metrics
```

[`scripts/setup.sh`](scripts/setup.sh) checks the Python environment, downloads
the pretrained diffusion model and the metric weights, builds the FFHQ LMDBs and
verifies the result. It can be re-run at any time: finished steps are skipped,
and it lists what is still missing until the setup is complete. The only thing
it cannot fetch is the data itself:

- **FFHQ:** the 1024x1024 images from the
  [FFHQ dataset](https://github.com/NVlabs/ffhq-dataset), passed as `FFHQ_IMAGES`.
- **ImageNet:** `ILSVRC2012_img_val.tar` and `ILSVRC2012_devkit_t12.tar.gz` from
  [image-net.org](https://www.image-net.org/download.php), placed in
  `$IMAGENET_ROOT`. Then run `bash scripts/setup.sh imagenet` and use `imagenet`
  in place of `ffhq` above.

The train and sample scripts use 4 GPUs by default; set `NUM_GPUS` to change
that. The sections below describe each step in detail.

## Installation

```bash
git clone https://github.com/mandt-lab/hvp.git
cd hvp

conda env create -f environment.yaml
conda activate hvp

# or, in an existing Python 3.11 environment
pip install -r requirements.txt
```

A CUDA GPU is required. Evaluation needs the LPIPS and Inception weights, which
are downloaded on first use; `scripts/setup.sh` fetches them ahead of time, for
machines whose compute nodes have no internet access.

The scripts read four paths from the environment:

```bash
export EXP_ROOT=/path/to/experiments     # runs are written here
export CKPT_ROOT=/path/to/checkpoints    # pretrained diffusion models (absolute path)
export FFHQ_ROOT=/path/to/ffhq_lmdb      # FFHQ LMDBs, built below
export IMAGENET_ROOT=/path/to/ILSVRC2012
```

## Pretrained diffusion models

The policies are trained on top of two public unconditional checkpoints, which
`scripts/setup.sh` downloads:

| Dataset | Checkpoint | Expected path |
|---|---|---|
| ImageNet-256 | [`256x256_diffusion_uncond.pt`](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt) from [ADM](https://github.com/openai/guided-diffusion) | `$CKPT_ROOT/imagenet/256x256_diffusion_uncond.pt` |
| FFHQ-256 | [`ffhq_10m.pt`](https://drive.google.com/uc?id=1BGwhRWUoguF-D8wlZ65tf227gp3cDUDh) from [DPS](https://github.com/DPS2022/diffusion-posterior-sampling) | `$CKPT_ROOT/ffhq/ffhq_10m.pt` |

If they are missing, they are also downloaded the first time they are needed. To
fetch them by hand instead, for example on a machine without internet access or
when Google Drive refuses the automated download:

```bash
mkdir -p $CKPT_ROOT/imagenet $CKPT_ROOT/ffhq
wget -P $CKPT_ROOT/imagenet https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
gdown 1BGwhRWUoguF-D8wlZ65tf227gp3cDUDh -O $CKPT_ROOT/ffhq/ffhq_10m.pt
```

`ffhq_10m.pt` is also in the DPS authors'
[Google Drive folder](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh).

## Data

`scripts/setup.sh` runs the steps below once the downloads are in place.

- **FFHQ.** Download the 1024x1024 images of the
  [FFHQ dataset](https://github.com/NVlabs/ffhq-dataset) (70,000 PNGs,
  either in one folder or in the `00000/` to `69000/` subfolders of the official
  download). Then build the two LMDBs the
  code reads, which hold the images at 256x256 and take about 14 GB:

  ```bash
  python utils/create_ffhq_lmdb.py --split train      --ffhq_img_path /path/to/images1024x1024 --ffhq_lmdb_path $FFHQ_ROOT
  python utils/create_ffhq_lmdb.py --split validation --ffhq_img_path /path/to/images1024x1024 --ffhq_lmdb_path $FFHQ_ROOT
  ```

  The script follows the train/validation split of the paper, stored in
  [`misc/ffhq_split.npz`](misc/ffhq_split.npz). Policies are trained on the first
  1,000 training images and evaluated on the first 100 validation images.
- **ImageNet.** Only the validation set is needed. Download
  `ILSVRC2012_img_val.tar` and `ILSVRC2012_devkit_t12.tar.gz` from
  [image-net.org](https://www.image-net.org/download.php) into `$IMAGENET_ROOT`;
  they are unpacked into `val/<wnid>/*.JPEG` the first time the dataset is
  loaded, so make that first run a single-GPU one. An existing copy in the
  torchvision `ImageNet` layout works as it is. Policies are trained on the
  10,000 validation images listed in
  [`misc/palette_10k.txt`](misc/palette_10k.txt) and evaluated on the 100 images
  in [`misc/sr3_top100.txt`](misc/sr3_top100.txt).

## Code layout

| Path | Contents |
|---|---|
| [`main.py`](main.py) | Sampling and evaluation entry point for every method |
| [`algos/`](algos) | Samplers: `ahvp`, `ahvp_stage1`, `shvp` and the baselines |
| [`train_scripts/inverse_problems/diffusion/`](train_scripts/inverse_problems/diffusion) | Trainers for the two AHVP stages and for the trained baselines |
| [`models/`](models) | Diffusion UNet (guided-diffusion), DiT policy networks, DEFT h-transform |
| [`utils/degredations.py`](utils/degredations.py) | Measurement operators: bicubic super-resolution, random inpainting, HDR |
| [`_configs/`](_configs) | [Hydra](https://hydra.cc/) configs |
| [`scripts/`](scripts) | Setup, train, sample and baseline scripts with the per-task settings of the paper |
| [`scripts_amortized/inverse_problems/`](scripts_amortized/inverse_problems) | SLURM launchers for DEFT and Adjoint Matching, and for batches of baseline runs |

## Running the experiments

The scripts in [`scripts/`](scripts) take a task (`sr4`, `sr8`, `inpainting`,
`hdr`) and a dataset (`ffhq`, `imagenet`) and fill in the settings of the runs
reported in the paper, which are listed in
[`scripts/common.sh`](scripts/common.sh). They read the paths from the
environment variables set under [Installation](#installation).

Every script accepts trailing Hydra overrides, which take precedence over the
presets. Training and sampling with our methods use 4 GPUs by default and the
baselines one; set `NUM_GPUS` (and `BATCH_SIZE`, per GPU) to change that, for
example `NUM_GPUS=1 bash scripts/sample.sh ahvp sr4 ffhq`.

### Training

AHVP is trained in two stages, 50k steps each.

```bash
# Stage 1: noise policy, trained by backpropagating through the 8-step chain
bash scripts/train_stage1.sh sr4 ffhq

# Stage 2: per-step policy on top of the Stage-1 policy, trained with the
# Tweedie estimate (no backpropagation through the chain)
bash scripts/train_stage2.sh sr4 ffhq
```

Runs are written to `$EXP_ROOT/<task>_<dataset>/{stage1,stage2}/`. Set
`RESUME=latest` to continue an interrupted run and `USE_WANDB=True` to log to
Weights & Biases (`exp.wandb_entity` and `exp.wandb_project` choose where).

### Sampling and evaluation

```bash
bash scripts/sample.sh ahvp   sr4 ffhq   # AHVP: one amortized rollout
bash scripts/sample.sh shvp   sr4 ffhq   # SHVP: AHVP + a few gradient steps per control
bash scripts/sample.sh stage1 sr4 ffhq   # Stage-1 noise policy only (HyperNoise)
```

Each call samples the 100 evaluation images and writes them, together with a
`results.csv` holding PSNR, SSIM, LPIPS and FID, to
`$EXP_ROOT/<task>_<dataset>/eval/<method>/`. Seeds are set per process, so the
measurement noise and the inpainting masks depend on the number of GPUs and the
batch size; the reported runs used 4 GPUs with 10 images each.

The numbers also depend slightly on the GPU model. The reported runs used NVIDIA
RTX A6000 GPUs, where this code reproduces them. On RTX 6000 Ada GPUs the same
runs give LPIPS within 0.002 of the reported values and FID up to about 2.5
higher, because FID on 100 images is sensitive to small differences between
samples.

### Ablations

```bash
# Deterministic instead of stochastic policy
RUN_NAME=stage2_det bash scripts/train_stage2.sh sr4 ffhq controller.type=deterministic
STAGE2_CKPT=$EXP_ROOT/sr4_ffhq/stage2_det/checkpoints/controller_state_best.pt EVAL_NAME=ahvp_det \
    bash scripts/sample.sh ahvp sr4 ffhq controller.type=deterministic algo.noise_mult=0.0

# Policy width kappa, at training and at sampling
RUN_NAME=stage2_kappa0.1 bash scripts/train_stage2.sh sr4 ffhq controller.train.noise_mult=0.1
STAGE2_CKPT=$EXP_ROOT/sr4_ffhq/stage2_kappa0.1/checkpoints/controller_state_best.pt EVAL_NAME=ahvp_kappa0.1 \
    bash scripts/sample.sh ahvp sr4 ffhq algo.noise_mult=0.1

# Transfer: evaluate the SRx4 policies on SRx8
STAGE1_CKPT=$EXP_ROOT/sr4_ffhq/stage1/checkpoints/controller_state_best.pt \
STAGE2_CKPT=$EXP_ROOT/sr4_ffhq/stage2/checkpoints/controller_state_best.pt EVAL_NAME=ahvp_from_sr4 \
    bash scripts/sample.sh ahvp sr8 ffhq

# One task-conditioned policy for SRx4 and HDR
bash scripts/train_multitask.sh
```

### Baselines

```bash
bash scripts/run_baseline.sh ddrm sr4 ffhq   # also: dps, reddiff, ncpgdm (C-PiGDM), ndtm
```

DPS, DDRM, RED-Diff, C-$\Pi$GDM and NDTM need no training, only the pretrained
diffusion model, so a DDRM run (10 steps) is also the quickest way to check an
installation. [`run_baseline.sh`](scripts/run_baseline.sh) uses the per-task
hyperparameters of the reported runs and writes to the same `eval/` folder as
`sample.sh`. It rejects the combinations the paper does not report: DPS and
DDRM on HDR, and C-$\Pi$GDM on anything but super-resolution.

DEFT and Adjoint Matching have to be trained first. Both are trained and
evaluated by
[`run_am_deft.sh`](scripts_amortized/inverse_problems/run_am_deft.sh), which
submits SLURM jobs. It reads the same four path variables as the other scripts;
the SLURM account, partition and conda environment are optional environment
variables listed at the top of the script.

## Acknowledgements

This code builds on [RED-Diff](https://github.com/NVlabs/RED-diff) and on our
earlier [NDTM](https://github.com/czi-ai/oc-guidance) release, and uses the
[guided-diffusion](https://github.com/openai/guided-diffusion) UNet, the
[DiT](https://github.com/facebookresearch/DiT) architecture and a port of the
[DEFT](https://github.com/alexdenker/DEFT) h-transform network.

## Citation

```bibtex
@inproceedings{
pandey2026hierarchical,
title={Hierarchical Variational Policies for Reward-Guided Diffusion},
author={Kushagra Pandey and Farrin Marouf Sofian and Jan Niklas Groeneveld and Felix Draxler and Stephan Mandt},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=AJenxpWZXp}
}
```

## License

The code is released under the
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license
([LICENSE](LICENSE)): it may be used, shared and adapted for non-commercial
purposes with attribution. Files that carry an NVIDIA copyright header are
derived from [RED-Diff](https://github.com/NVlabs/RED-diff) and
[NVAE](https://github.com/NVlabs/NVAE) and remain under the NVIDIA Source Code
License, which is also limited to non-commercial use. These files and the other
third-party code are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
with the license texts in [`licenses/`](licenses).

## Contact

Kushagra Pandey (pandeyk1@uci.edu) and Farrin Marouf Sofian (fmaroufs@uci.edu).
