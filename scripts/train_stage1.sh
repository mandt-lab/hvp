#!/usr/bin/env bash
# AHVP Stage 1: train the initial-noise policy E_phi by backpropagating the
# measurement loss through the 8-step sampling chain.
#
# Usage:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... \
#       bash scripts/train_stage1.sh <task> <dataset> [hydra overrides ...]
#
#   task:    sr4 | sr8 | inpainting | hdr        dataset: ffhq | imagenet
#
# Writes to $EXP_ROOT/<task>_<dataset>/stage1/. Set RESUME=latest to continue an
# interrupted run. Trailing Hydra overrides take precedence over the presets.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ $# -lt 2 ]]; then
    sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi
load_preset "$1" "$2"
shift 2
require_paths

NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-$TRAIN_BATCH_SIZE} # per GPU; the paper used 16 images per step
USE_WANDB=${USE_WANDB:-False}

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# shellcheck disable=SC2046,SC2086
python train_scripts/inverse_problems/diffusion/train_latent_policy.py \
    --config-name=$CONFIG_NAME \
    diffusion=ddpm \
    classifier=none \
    algo.eta=0.0 \
    $TRAIN_DATA_ARGS \
    dataset.root=\"$DATA_ROOT\" \
    $TRAIN_DEG_ARGS \
    $(noise_policy_args) \
    latent_controller.load_from_ckpt=\"${RESUME:-}\" \
    latent_controller.train.num_train_steps=50000 \
    latent_controller.train.optimizer.name=adam \
    latent_controller.train.optimizer.lr=1e-4 \
    latent_controller.train.use_ema=True \
    latent_controller.train.ema_decay=0.9999 \
    latent_controller.train.sigma_y=0.005 \
    latent_controller.train.w_terminal=$S1_W_T \
    latent_controller.train.w_control=1.0 \
    latent_controller.train.init_scheme=guided \
    latent_controller.train.cutoff_steps=10 \
    latent_controller.train.log_freq=1 \
    latent_controller.train.save_freq=100 \
    loader=imagenet256_ddrm \
    loader.batch_size=$BATCH_SIZE \
    loader.num_workers=0 \
    loader.shuffle=true \
    loader.drop_last=$STAGE1_DROP_LAST \
    model.use_checkpoint=True \
    dist.num_processes_per_node=$NUM_GPUS \
    dist.port=$(random_port) \
    exp.t_start=0 \
    exp.t_end=$T_END \
    exp.num_steps=8 \
    exp.stride=ddpm_uniform \
    exp.seed=0 \
    exp.root=\"$RUN_ROOT\" \
    exp.name=stage1 \
    exp.ckpt_root=\"$CKPT_ROOT\" \
    exp.use_wandb=$USE_WANDB \
    "$@"
