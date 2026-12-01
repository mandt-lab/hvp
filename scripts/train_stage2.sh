#!/usr/bin/env bash
# AHVP Stage 2: train the per-step policy pi_psi on top of the Stage-1 noise
# policy. The reward is evaluated on the Tweedie estimate, so nothing is
# backpropagated through the sampling chain.
#
# Usage:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... \
#       bash scripts/train_stage2.sh <task> <dataset> [hydra overrides ...]
#
#   task:    sr4 | sr8 | inpainting | hdr        dataset: ffhq | imagenet
#
# Reads the Stage-1 policy from $EXP_ROOT/<task>_<dataset>/stage1/ (override with
# STAGE1_CKPT) and writes to $EXP_ROOT/<task>_<dataset>/<RUN_NAME>/, where
# RUN_NAME defaults to stage2. Set RESUME=latest to continue an interrupted run.
# Trailing Hydra overrides take precedence over the presets, e.g.
#   controller.type=deterministic            deterministic-policy ablation
#   controller.train.noise_mult=0.1          a different policy width kappa
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ $# -lt 2 ]]; then
    sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi
load_preset "$1" "$2"
shift 2
require_paths

NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-$TRAIN_BATCH_SIZE} # per GPU; the paper used 16 images per step
USE_WANDB=${USE_WANDB:-False}
RUN_NAME=${RUN_NAME:-stage2}

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# shellcheck disable=SC2046,SC2086
python train_scripts/inverse_problems/diffusion/train_per_step_policy.py \
    --config-name=$CONFIG_NAME \
    diffusion=ddpm \
    classifier=none \
    algo.eta=0.0 \
    $TRAIN_DATA_ARGS \
    dataset.root=\"$DATA_ROOT\" \
    $TRAIN_DEG_ARGS \
    $(noise_policy_args) \
    latent_controller.load_from_ckpt=\"$STAGE1_CKPT\" \
    $(step_policy_args) \
    controller.load_from_ckpt=\"${RESUME:-}\" \
    controller.train.num_train_steps=50000 \
    controller.train.optimizer.name=adam \
    controller.train.optimizer.lr=1e-4 \
    controller.train.use_ema=True \
    controller.train.ema_decay=0.9999 \
    controller.train.sigma_y=0.005 \
    controller.train.gamma=1.0 \
    controller.train.noise_mult=0.05 \
    controller.train.w_terminal=$S2_W_T \
    controller.train.w_score=ddim \
    controller.train.w_control=ddim \
    controller.train.condition_y=True \
    controller.train.condition_u=True \
    controller.train.init_scheme=guided \
    controller.train.use_latent_policy_init=True \
    controller.train.latent_policy_use_ema=False \
    controller.train.log_freq=1 \
    controller.train.save_freq=500 \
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
    exp.name=$RUN_NAME \
    exp.ckpt_root=\"$CKPT_ROOT\" \
    exp.use_wandb=$USE_WANDB \
    "$@"
