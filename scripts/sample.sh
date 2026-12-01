#!/usr/bin/env bash
# Sample with a trained policy on the 100 evaluation images and report PSNR,
# SSIM, LPIPS and FID.
#
# Usage:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... \
#       bash scripts/sample.sh <method> <task> <dataset> [hydra overrides ...]
#
#   method:  ahvp     Stage-1 noise policy + Stage-2 per-step policy, one rollout
#            shvp     AHVP initialisation + a few gradient steps per control
#            stage1   Stage-1 noise policy only (the HyperNoise baseline)
#   task:    sr4 | sr8 | inpainting | hdr        dataset: ffhq | imagenet
#
# Policies are read from $EXP_ROOT/<task>_<dataset>/{stage1,stage2}/ (override
# with STAGE1_CKPT / STAGE2_CKPT). Samples and results.csv are written to
# $EXP_ROOT/<task>_<dataset>/eval/<EVAL_NAME>/, EVAL_NAME defaulting to the method.
# Trailing Hydra overrides take precedence over the presets.
#
# Seeds are per process (rank + seed), so the measurement noise and the
# inpainting masks depend on NUM_GPUS and BATCH_SIZE; the reported runs used 4
# GPUs with 10 images each.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ $# -lt 3 ]]; then
    sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi
METHOD=$1
load_preset "$2" "$3"
shift 3
require_paths

NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-10} # per GPU
EVAL_NAME=${EVAL_NAME:-$METHOD}

case $METHOD in
ahvp)
    SAMPLE_T_END=$POLICY_SAMPLE_T_END
    # shellcheck disable=SC2046
    METHOD_ARGS=(
        algo=ahvp
        algo.init_xT=guided
        algo.use_latent_policy_init=True
        algo.condition_y=True
        algo.condition_u=True
        algo.use_ema=False
        algo.gamma=1.0
        algo.eta="$AHVP_ETA"
        algo.noise_mult="$AHVP_KAPPA"
        $(noise_policy_args)
        "latent_controller.load_from_ckpt=\"$STAGE1_CKPT\""
        $(step_policy_args)
        "controller.load_from_ckpt=\"$STAGE2_CKPT\""
    )
    ;;
shvp)
    SAMPLE_T_END=$POLICY_SAMPLE_T_END
    # shellcheck disable=SC2046
    METHOD_ARGS=(
        algo=shvp
        algo.init_xT=guided
        algo.init_control=amortized
        algo.condition_y=True
        algo.condition_u=True
        algo.use_ema=False
        algo.eta="$SHVP_ETA"
        algo.M="$SHVP_M"
        algo.u_lr="$SHVP_LR"
        algo.combine_fn.gamma_t="$SHVP_GAMMA"
        algo.noise_mult=0.0
        algo.w_terminal=50.0
        algo.w_score=ddim
        algo.w_control=ddim
        $(noise_policy_args)
        "latent_controller.load_from_ckpt=\"$STAGE1_CKPT\""
        $(step_policy_args)
        "controller.load_from_ckpt=\"$STAGE2_CKPT\""
    )
    ;;
stage1)
    SAMPLE_T_END=$T_END
    # shellcheck disable=SC2046
    METHOD_ARGS=(
        algo=ahvp_stage1
        algo.init_scheme=guided
        algo.condition_y=True
        algo.use_ema=False
        algo.eta="$STAGE1_ETA"
        $(noise_policy_args)
        "latent_controller.load_from_ckpt=\"$STAGE1_CKPT\""
    )
    ;;
*)
    echo "Unknown method '$METHOD' (expected: ahvp, shvp, stage1)" >&2
    exit 1
    ;;
esac

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# shellcheck disable=SC2086
python main.py \
    --config-name=$CONFIG_NAME \
    diffusion=ddpm \
    classifier=none \
    $EVAL_DATA_ARGS \
    dataset.root=\"$DATA_ROOT\" \
    $EVAL_DEG_ARGS \
    "${METHOD_ARGS[@]}" \
    loader=imagenet256_ddrm \
    loader.batch_size=$BATCH_SIZE \
    loader.num_workers=0 \
    dist.num_processes_per_node=$NUM_GPUS \
    dist.port=$(random_port) \
    exp.t_start=0 \
    exp.t_end=$SAMPLE_T_END \
    exp.num_steps=8 \
    exp.stride=ddpm_uniform \
    exp.sigma_y=0.005 \
    exp.seed=0 \
    exp.root=\"$RUN_ROOT\" \
    exp.samples_root=\"eval/$EVAL_NAME\" \
    exp.name=samples \
    exp.ckpt_root=\"$CKPT_ROOT\" \
    exp.overwrite=True \
    exp.use_wandb=False \
    exp.smoke_test=0 \
    exp.save_ori=True \
    exp.save_deg=True \
    +exp.compute_fid=True \
    "$@"
