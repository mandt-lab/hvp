#!/usr/bin/env bash
# Multi-task AHVP (Table 5): one task-conditioned per-step policy trained jointly
# on 4x super-resolution and HDR on FFHQ. A task is drawn at every training step
# and the policy receives it as a learned task embedding.
#
# Usage:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... bash scripts/train_multitask.sh [hydra overrides ...]
#
# Writes to $EXP_ROOT/multitask_ffhq/stage2/. This policy uses a smaller DiT (512-dim,
# 2 blocks) and no Stage-1 noise policy. To sample from it, select the task by its
# position in deg.name (bicubic4 -> 0, hdr -> 1):
#
#   STAGE2_CKPT=$EXP_ROOT/multitask_ffhq/stage2/checkpoints/controller_state_best.pt \
#       bash scripts/sample.sh ahvp sr4 ffhq algo.task_id=0 algo.use_latent_policy_init=False \
#           controller.model.num_tasks=2 controller.model.embed_dim=512 controller.model.num_dit_blocks=2
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

load_preset sr4 ffhq # FFHQ data settings and the 8-step schedule from t=400
require_paths

NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-8} # per GPU
USE_WANDB=${USE_WANDB:-False}
EMBED_DIM=512
NUM_BLOCKS=2
RUN_ROOT=$EXP_ROOT/multitask_ffhq

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# shellcheck disable=SC2046,SC2086
python train_scripts/inverse_problems/diffusion/train_per_step_policy_multitask.py \
    --config-name=$CONFIG_NAME \
    diffusion=ddpm \
    classifier=none \
    algo.eta=0.0 \
    $TRAIN_DATA_ARGS \
    dataset.root=\"$DATA_ROOT\" \
    deg=multi_task \
    deg.name=\"bicubic4-hdr\" \
    latent_controller=none \
    $(step_policy_args) \
    controller.model.num_tasks=2 \
    controller.load_from_ckpt=\"${RESUME:-}\" \
    controller.train.num_train_steps=50000 \
    controller.train.optimizer.name=adam \
    controller.train.optimizer.lr=1e-4 \
    controller.train.use_ema=True \
    controller.train.ema_decay=0.9999 \
    controller.train.sigma_y=0.005 \
    controller.train.gamma=1.0 \
    controller.train.noise_mult=0.05 \
    controller.train.w_terminal=1.0 \
    controller.train.w_terminal_per_task="[50.0,1.0]" \
    controller.train.mean_losses=False \
    controller.train.w_score=ddim \
    controller.train.w_control=ddim \
    controller.train.condition_y=True \
    controller.train.condition_u=True \
    controller.train.init_scheme=guided \
    controller.train.use_latent_policy_init=False \
    controller.train.log_freq=1 \
    controller.train.save_freq=100 \
    loader=imagenet256_ddrm \
    loader.batch_size=$BATCH_SIZE \
    loader.num_workers=0 \
    loader.shuffle=true \
    dist.num_processes_per_node=$NUM_GPUS \
    dist.port=$(random_port) \
    exp.t_start=0 \
    exp.t_end=$T_END \
    exp.num_steps=8 \
    exp.stride=ddpm_uniform \
    exp.seed=0 \
    exp.root=\"$RUN_ROOT\" \
    exp.name=stage2 \
    exp.ckpt_root=\"$CKPT_ROOT\" \
    exp.use_wandb=$USE_WANDB \
    "$@"
