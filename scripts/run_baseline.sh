#!/usr/bin/env bash
# Sample with one of the training-free baselines on the 100 evaluation images and
# report PSNR, SSIM, LPIPS and FID. Only the pretrained diffusion model is needed.
#
# Usage:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... \
#       bash scripts/run_baseline.sh <algo> <task> <dataset> [hydra overrides ...]
#
#   algo:    dps | ddrm | reddiff | ncpgdm (C-PiGDM) | ndtm
#   task:    sr4 | sr8 | inpainting | hdr        dataset: ffhq | imagenet
#
# Samples and results.csv are written to
# $EXP_ROOT/<task>_<dataset>/eval/<EVAL_NAME>/, EVAL_NAME defaulting to the algo.
# The hyperparameters are those of the runs reported in the paper, which used one
# GPU (NUM_GPUS) and the per-run batch size set below (BATCH_SIZE).
# Trailing Hydra overrides take precedence over the presets.
#
# DEFT and Adjoint Matching need training first; see
# scripts_amortized/inverse_problems/run_am_deft.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ $# -lt 3 ]]; then
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi
ALGO=$1
load_preset "$2" "$3"
shift 3
require_paths

unsupported() {
    echo "$ALGO is not reported on $TASK in the paper${1:+ ($1)}" >&2
    exit 1
}

# The baselines drew their inpainting masks from a bank of 1000 masks, except
# NDTM on ImageNet, which used 100.
MASK_COUNT=1000
DIFFUSION=ddpm

case $ALGO in
dps)
    [[ $TASK == hdr ]] && unsupported "unstable"
    [[ $DATASET == ffhq ]] && DEFAULT_BATCH=2 || DEFAULT_BATCH=4
    ALGO_ARGS="algo=dps algo.eta=0.5 algo.grad_term_weight=1.0"
    SCHEDULE="exp.t_start=0 exp.t_end=1000 exp.num_steps=200 exp.stride=ddpm_uniform"
    ;;
ddrm)
    [[ $TASK == hdr ]] && unsupported "linear tasks only"
    [[ $DATASET == ffhq ]] && DEFAULT_BATCH=5 || DEFAULT_BATCH=10
    [[ $TASK == inpainting ]] && DEFAULT_BATCH=1 # inpainting supports batch size 1 only
    ALGO_ARGS="algo=ddrm algo.eta=0.85 algo.eta_b=1.0"
    SCHEDULE="exp.t_start=0 exp.t_end=1000 exp.num_steps=10 exp.stride=ddpm_uniform"
    ;;
reddiff)
    DEFAULT_BATCH=2
    LR=0.2 GRAD_WEIGHT=0.1
    case $TASK/$DATASET in
    sr8/ffhq) LR=0.1 ;;
    hdr/ffhq) LR=0.1 GRAD_WEIGHT=0.5 ;;
    hdr/imagenet) GRAD_WEIGHT=0.5 ;;
    sr4/imagenet) DEFAULT_BATCH=4 ;;
    esac
    ALGO_ARGS="algo=reddiff algo.eta=0.0 algo.lr=$LR algo.grad_term_weight=$GRAD_WEIGHT"
    ALGO_ARGS+=" algo.denoise_term_weight=linear algo.sigma_x0=0.0001"
    SCHEDULE="exp.t_start=0 exp.t_end=1000 exp.num_steps=10 exp.stride=ddpm_uniform"
    ;;
ncpgdm)
    [[ $DATASET == ffhq ]] && DEFAULT_BATCH=2 || DEFAULT_BATCH=4
    case $TASK/$DATASET in
    sr4/ffhq) LAM=-0.3 ;;
    sr8/ffhq) LAM=-0.2 ;;
    sr4/imagenet) LAM=-0.4 ;;
    sr8/imagenet) LAM=-0.5 ;;
    *) unsupported "super-resolution only" ;;
    esac
    DIFFUSION=vpsde
    ALGO_ARGS="algo=ncpgdm algo.lam=$LAM algo.w=4.0 algo.num_eps=1e-9"
    SCHEDULE="exp.t_start=0.6 exp.t_end=0.999 exp.num_steps=10 exp.stride=uniform"
    ;;
ndtm)
    # M: gradient steps per diffusion step; U_LR: their step size; GAMMA: control scale
    DEFAULT_BATCH=5
    case $TASK/$DATASET in
    sr4/ffhq) M=5 U_LR=0.05 ETA=0.0 GAMMA=1.0 NDTM_T_END=400 ;;
    sr8/ffhq) M=5 U_LR=0.05 ETA=0.0 GAMMA=1.0 NDTM_T_END=500 ;;
    inpainting/ffhq) M=2 U_LR=0.05 ETA=0.0 GAMMA=6.0 NDTM_T_END=500 ;;
    hdr/ffhq) M=5 U_LR=0.05 ETA=0.2 GAMMA=1.0 NDTM_T_END=400 ;;
    sr4/imagenet) M=2 U_LR=0.05 ETA=0.1 GAMMA=2.0 NDTM_T_END=600 ;;
    sr8/imagenet) M=2 U_LR=0.07 ETA=0.0 GAMMA=1.0 NDTM_T_END=600 DEFAULT_BATCH=10 ;;
    inpainting/imagenet) M=2 U_LR=0.1 ETA=0.0 GAMMA=1.0 NDTM_T_END=600 DEFAULT_BATCH=10 MASK_COUNT=100 ;;
    hdr/imagenet) M=5 U_LR=0.05 ETA=0.0 GAMMA=1.0 NDTM_T_END=400 DEFAULT_BATCH=10 ;;
    esac
    ALGO_ARGS="algo=ndtm algo.denoise=False algo.M=$M algo.u_lr=$U_LR algo.u_lr_scheduler=linear"
    ALGO_ARGS+=" algo.eta=$ETA algo.combine_fn.name=additive algo.combine_fn.gamma_t=$GAMMA"
    ALGO_ARGS+=" algo.w_terminal=50.0 algo.w_score=ddim algo.w_control=ddim"
    ALGO_ARGS+=" algo.init_xT=guided algo.init_control=zero"
    SCHEDULE="exp.t_start=0 exp.t_end=$NDTM_T_END exp.num_steps=8 exp.stride=ddpm_uniform"
    ;;
*)
    echo "Unknown algo '$ALGO' (expected: dps, ddrm, reddiff, ncpgdm, ndtm)" >&2
    exit 1
    ;;
esac

if [[ $TASK == inpainting ]]; then
    EVAL_DEG_ARGS="$DEG_ARGS deg.mask_count=$MASK_COUNT"
fi

NUM_GPUS=${NUM_GPUS:-1}
BATCH_SIZE=${BATCH_SIZE:-$DEFAULT_BATCH} # per GPU
EVAL_NAME=${EVAL_NAME:-$ALGO}

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# shellcheck disable=SC2086
python main.py \
    --config-name=$CONFIG_NAME \
    diffusion=$DIFFUSION \
    classifier=none \
    $EVAL_DATA_ARGS \
    dataset.root=\"$DATA_ROOT\" \
    $EVAL_DEG_ARGS \
    $ALGO_ARGS \
    $SCHEDULE \
    loader=imagenet256_ddrm \
    loader.batch_size=$BATCH_SIZE \
    loader.num_workers=2 \
    dist.num_processes_per_node=$NUM_GPUS \
    dist.port=$(random_port) \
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
