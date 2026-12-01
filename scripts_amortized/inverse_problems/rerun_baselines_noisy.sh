#!/usr/bin/env bash
# Re-run the in-repo inverse-problem baselines reported in the NeurIPS'26 paper
# (Table 1 / Table 10) with measurement noise, matching AHVP/SHVP.
#
# The original baseline runs passed the noise level as algo.sigma_y, which
# main.py never used, so they were sampled from noiseless measurements. This
# script re-runs every reported baseline with exp.sigma_y=0.005 (main.py doubles
# it, so sigma_y = 0.01 on [-1, 1] images, as stated in the paper).
#
# Every run reuses the exact hyperparameters, run-directory name and evaluation
# images of the run behind the reported numbers, i.e. 100 images per dataset:
# FFHQ validation indices 0-99 and the ImageNet images in misc/sr3_top100.txt.
# Results go to $OUT_ROOT (default: $EXP_ROOT/baseline_results_noisy).
#
# One single-GPU Slurm job is submitted per run, so jobs fill whatever GPUs are
# free. For a single run without SLURM, use scripts/run_baseline.sh.
#
# Usage, from the repo root on the SLURM submit host:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... IMAGENET_ROOT=... \
#   bash scripts_amortized/inverse_problems/rerun_baselines_noisy.sh           # submit all runs
#   DRY_RUN=1 bash scripts_amortized/inverse_problems/rerun_baselines_noisy.sh # write job files only
#   ONLY='^ffhq/sr4/ddrm$' bash ...   # submit only runs whose key matches the regex
#   SKIP='^ffhq/sr4/ddrm$' bash ...   # submit everything except matching runs
# Run keys have the form <dataset>/<task>/<algo>, e.g. imagenet/random_inp/ndtm.
# Site settings (environment variables, all optional):
#   ACCOUNT, PARTITION, EXCLUDE   SLURM account, partition and nodes to avoid
#   SLURM_BIN     folder with sbatch, if it is not on the PATH
#   CONDA_ENV     conda environment activated in every job (default: the active one);
#                 CONDA_SH: the conda.sh to source first (default: found with `conda info --base`)
#
# Not covered: DAPS and MPGD (run from their own codebases), and DPS on HDR and
# C-PiGDM on random inpainting (reported as "--" in the paper).
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${CKPT_ROOT:?Set CKPT_ROOT to the directory with the pretrained diffusion models}"
OUT_ROOT=${OUT_ROOT:-${EXP_ROOT:?Set EXP_ROOT to the directory where runs should be written}/baseline_results_noisy}
FFHQ_ROOT=${FFHQ_ROOT:-}         # needed for the FFHQ runs
IMAGENET_ROOT=${IMAGENET_ROOT:-} # needed for the ImageNet runs
SIGMA_Y=0.005 # main.py multiplies by 2 -> sigma_y = 0.01 on [-1, 1] images

ACCOUNT=${ACCOUNT:-}
PARTITION=${PARTITION:-}
EXCLUDE=${EXCLUDE:-}
SLURM_BIN=${SLURM_BIN:-}
SBATCH=${SLURM_BIN:+$SLURM_BIN/}sbatch
CONDA_ENV=${CONDA_ENV:-${CONDA_DEFAULT_ENV:-}}
CONDA_SH=${CONDA_SH:-}
if [[ -n $CONDA_ENV && -z $CONDA_SH ]]; then
    command -v conda >/dev/null || { echo "conda is not on the PATH: set CONDA_SH to its conda.sh" >&2; exit 1; }
    CONDA_SH=$(conda info --base)/etc/profile.d/conda.sh
fi

DRY_RUN=${DRY_RUN:-0}
ONLY=${ONLY:-}
SKIP=${SKIP:-}
LOG_DIR=$OUT_ROOT/slurm_logs
JOB_DIR=$LOG_DIR/jobs
mkdir -p "$JOB_DIR"

########################## Presets ##########################
dataset_args() {
    case $1 in
    ffhq) echo "--config-name=ffhq256_uncond dataset.root=$FFHQ_ROOT dataset.subset=100" ;;
    imagenet) echo "--config-name=imagenet256_uncond dataset.root=$IMAGENET_ROOT dataset.subset_txt=misc/sr3_top100.txt" ;;
    *) echo "unknown dataset $1" >&2 && exit 1 ;;
    esac
}

deg_args() {
    case $1 in
    sr4) echo "deg=superres deg.factor=4" ;;
    sr8) echo "deg=superres deg.factor=8" ;;
    random_inp) echo "deg=in2_random" ;;
    hdr) echo "deg=hdr deg.alpha=2.0 deg.beta=0.0" ;;
    *) echo "unknown task $1" >&2 && exit 1 ;;
    esac
}

dps() {
    echo "diffusion=ddpm algo=dps algo.eta=0.5 algo.grad_term_weight=1.0" \
        "exp.t_start=0 exp.t_end=1000 exp.num_steps=200 exp.stride=ddpm_uniform"
}

ddrm() {
    echo "diffusion=ddpm algo=ddrm algo.eta=0.85 algo.eta_b=1.0" \
        "exp.t_start=0 exp.t_end=1000 exp.num_steps=10 exp.stride=ddpm_uniform"
}

# reddiff <lr> <grad_term_weight>
reddiff() {
    echo "diffusion=ddpm algo=reddiff algo.eta=0.0 algo.lr=$1 algo.grad_term_weight=$2" \
        "algo.denoise_term_weight=linear algo.sigma_x0=0.0001" \
        "exp.t_start=0 exp.t_end=1000 exp.num_steps=10 exp.stride=ddpm_uniform"
}

# ncpgdm <lam>
ncpgdm() {
    echo "diffusion=vpsde algo=ncpgdm algo.lam=$1 algo.w=4.0 algo.num_eps=1e-9" \
        "exp.t_start=0.6 exp.t_end=0.999 exp.num_steps=10 exp.stride=uniform"
}

# ndtm <M> <u_lr> <eta> <gamma_t> <t_end> <w_terminal> <w_score> <w_control>
# (RB is NDTM with zero score/control weights and w_terminal=1)
ndtm() {
    echo "diffusion=ddpm algo=ndtm algo.denoise=False algo.M=$1 algo.u_lr=$2" \
        "algo.u_lr_scheduler=linear algo.eta=$3 algo.combine_fn.name=additive" \
        "algo.combine_fn.gamma_t=$4 algo.w_terminal=$6 algo.w_score=$7 algo.w_control=$8" \
        "algo.init_xT=guided algo.init_control=zero" \
        "exp.t_start=0 exp.t_end=$5 exp.num_steps=8 exp.stride=ddpm_uniform"
}

########################## Submission ##########################
JOB_INDEX=0

# selected <run key>: the run passes the ONLY / SKIP filters
selected() { [[ -z $ONLY || $1 =~ $ONLY ]] && [[ -z $SKIP || ! $1 =~ $SKIP ]]; }

# Before anything is submitted: every selected run needs its dataset
for dataset in ffhq imagenet; do
    for task in sr4 sr8 random_inp hdr; do
        for algo in dps ndtm rb reddiff ddrm ncpgdm; do
            selected "$dataset/$task/$algo" || continue
            if [[ $dataset == ffhq ]]; then
                : "${FFHQ_ROOT:?Set FFHQ_ROOT to the folder with the FFHQ LMDBs}"
            else
                : "${IMAGENET_ROOT:?Set IMAGENET_ROOT to the folder with the ILSVRC2012 validation set}"
            fi
        done
    done
done

# submit <dataset> <task> <algo> <run_dir> <exp_name> <batch_size> <time_limit> <algo args...>
submit() {
    local dataset=$1 task=$2 algo=$3 run_dir=$4 exp_name=$5 batch=$6 time_limit=$7
    shift 7
    local key="$dataset/$task/$algo"
    JOB_INDEX=$((JOB_INDEX + 1))
    selected "$key" || return 0

    local name="bl_${dataset}_${task}_${algo}"
    local exp_root="$OUT_ROOT/$dataset/$task/baselines/$algo"
    # A distinct rendezvous port per run, since several jobs can share a node
    local port=$((8100 + JOB_INDEX))

    # shellcheck disable=SC2206 # preset values contain no spaces
    local args=(
        $(dataset_args "$dataset") $(deg_args "$task") "$@"
        classifier=none
        loader=imagenet256_ddrm "loader.batch_size=$batch" loader.num_workers=2
        dist.num_processes_per_node=1 "dist.port=$port"
        exp.seed=0 "exp.sigma_y=$SIGMA_Y" "exp.ckpt_root=$CKPT_ROOT"
        "exp.root=$exp_root" "exp.samples_root=\"$run_dir\"" "exp.name=$exp_name"
        exp.overwrite=True exp.use_wandb=False exp.save_ori=True exp.save_deg=True
        exp.smoke_test=0 +exp.compute_fid=True
        "hydra.run.dir=$LOG_DIR/hydra/$name"
    )

    local job_file="$JOB_DIR/$name.sbatch"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=$name"
        [[ -n $ACCOUNT ]] && echo "#SBATCH --account=$ACCOUNT"
        [[ -n $PARTITION ]] && echo "#SBATCH --partition=$PARTITION"
        [[ -n $EXCLUDE ]] && echo "#SBATCH --exclude=$EXCLUDE"
        echo "#SBATCH --nodes=1"
        echo "#SBATCH --gres=gpu:1"
        echo "#SBATCH --cpus-per-task=8"
        echo "#SBATCH --mem=64G"
        echo "#SBATCH --time=$time_limit"
        echo "#SBATCH --output=$LOG_DIR/%x-%j.out"
        echo "set -eo pipefail"
        if [[ -n $CONDA_ENV ]]; then
            echo "source $CONDA_SH"
            echo "conda activate $CONDA_ENV"
        fi
        echo "cd $REPO_ROOT"
        echo "export PYTHONPATH=$REPO_ROOT:\${PYTHONPATH:-}"
        echo "echo \"host=\$(hostname) commit=\$(git rev-parse --short HEAD)\""
        echo "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
        printf 'python main.py'
        printf ' %q' "${args[@]}"
        echo
    } >"$job_file"

    if [[ $DRY_RUN == 1 ]]; then
        echo "[dry-run] $key -> $job_file"
    else
        echo "$key: $("$SBATCH" --parsable "$job_file")"
    fi
}

SR_DPS="task=superres_eta=0.5_grad-term-weight=1.0_t-end=1000_steps=200"
SR_DDRM="task=superres_eta=0.85_eta-b=1.0_t-end=1000_steps=10"
INP_DPS="task=in2_random_mask_prob=0.9_eta=0.5_grad-term-weight=1.0_t-end=1000_steps=200"
INP_DDRM="task=in2_random_mask_prob=0.9_eta=0.85_eta-b=1.0_t-end=1000_steps=10"
reddiff_dir() { echo "task=$1_lr=$2_eta=0.0_sigma-x0=0.0001_grad-term-weight=$3_t-end=1000_steps=10_denoise-term-weight=linear"; }
ncpgdm_dir() { echo "task=superres_sigma_y=0.005_lam=$1_w=4.0_t-end=0.999_steps=10"; }
ndtm_dir() { echo "best_lpips_ndtm_$1_steps=8_u_lr=$2_init_xT=guided_M=$3_t_start=0_t_end=$4_gamma_t=$5_eta=$6_w_terminal=$7_w_control=$8_w_score=$8_$9"; }

# Longest jobs (DPS, 200 steps with gradients) first so they start earliest.
submit ffhq sr4 dps "$SR_DPS" exp 2 05:30:00 $(dps)
submit ffhq sr8 dps "$SR_DPS" exp 2 05:30:00 $(dps)
submit ffhq random_inp dps "$INP_DPS" exp 2 05:30:00 $(dps)
submit imagenet sr4 dps "$SR_DPS" exp 4 05:30:00 $(dps)
submit imagenet sr8 dps "$SR_DPS" exp 4 05:30:00 $(dps)
submit imagenet random_inp dps "$INP_DPS" exp 4 05:30:00 $(dps)

# NDTM and RB (test-time optimisation of the controls)
submit ffhq sr4 ndtm "$(ndtm_dir ffhq_uncond 0.05 5 400 1.0 0.0 50.0 ddim superres4)" samples 5 02:00:00 $(ndtm 5 0.05 0.0 1.0 400 50.0 ddim ddim)
submit ffhq sr4 rb "$(ndtm_dir ffhq_uncond 0.05 5 400 1.0 0.0 1.0 zero superres4)" samples 5 02:00:00 $(ndtm 5 0.05 0.0 1.0 400 1.0 zero zero)
submit ffhq sr8 ndtm "$(ndtm_dir ffhq_uncond 0.05 5 500 1.0 0.0 50.0 ddim superres8)" samples 5 02:00:00 $(ndtm 5 0.05 0.0 1.0 500 50.0 ddim ddim)
submit ffhq random_inp ndtm "$(ndtm_dir ffhq_uncond 0.05 2 500 6.0 0.0 50.0 ddim in2_random)" samples 5 02:00:00 $(ndtm 2 0.05 0.0 6.0 500 50.0 ddim ddim)
submit ffhq hdr ndtm "$(ndtm_dir ffhq_uncond 0.05 5 400 1.0 0.2 50.0 ddim hdr)" samples 5 02:00:00 $(ndtm 5 0.05 0.2 1.0 400 50.0 ddim ddim)
submit imagenet sr4 ndtm "$(ndtm_dir imagenet256_uncond 0.05 2 600 2.0 0.1 50.0 ddim superres4)" samples 5 02:00:00 $(ndtm 2 0.05 0.1 2.0 600 50.0 ddim ddim)
submit imagenet sr4 rb "$(ndtm_dir imagenet256_uncond 0.05 2 600 1.0 0.3 1.0 zero superres4)" samples 5 02:00:00 $(ndtm 2 0.05 0.3 1.0 600 1.0 zero zero)
submit imagenet sr8 ndtm "$(ndtm_dir imagenet256_uncond 0.07 2 600 1.0 0.0 50.0 ddim superres8)" samples 10 02:00:00 $(ndtm 2 0.07 0.0 1.0 600 50.0 ddim ddim)
# The reported ImageNet inpainting NDTM run used a 100-mask bank (deg.mask_count=100)
submit imagenet random_inp ndtm "$(ndtm_dir imagenet256_uncond 0.1 2 600 1.0 0.0 50.0 ddim in2_random_mask_prob=0.9_mask_count=100)" samples 10 02:00:00 $(ndtm 2 0.1 0.0 1.0 600 50.0 ddim ddim) deg.mask_count=100
submit imagenet hdr ndtm "$(ndtm_dir imagenet256_uncond 0.05 5 400 1.0 0.0 50.0 ddim hdr_alpha=2.0_beta=0.0)" samples 10 02:00:00 $(ndtm 5 0.05 0.0 1.0 400 50.0 ddim ddim)

# RED-Diff
submit ffhq sr4 reddiff "$(reddiff_dir superres 0.2 0.1)" exp 2 02:00:00 $(reddiff 0.2 0.1)
submit ffhq sr8 reddiff "$(reddiff_dir superres 0.1 0.1)" exp 2 02:00:00 $(reddiff 0.1 0.1)
submit ffhq random_inp reddiff "$(reddiff_dir in2_random_mask_prob=0.9 0.2 0.1)" exp 2 02:00:00 $(reddiff 0.2 0.1)
submit ffhq hdr reddiff "$(reddiff_dir hdr 0.1 0.5)" exp 2 02:00:00 $(reddiff 0.1 0.5)
submit imagenet sr4 reddiff "$(reddiff_dir superres 0.2 0.1)" exp 4 02:00:00 $(reddiff 0.2 0.1)
submit imagenet sr8 reddiff "$(reddiff_dir superres 0.2 0.1)" exp 2 02:00:00 $(reddiff 0.2 0.1)
submit imagenet random_inp reddiff "$(reddiff_dir in2_random_mask_prob=0.9 0.2 0.1)" exp 2 02:00:00 $(reddiff 0.2 0.1)
submit imagenet hdr reddiff "$(reddiff_dir hdr 0.2 0.5)" exp 2 02:00:00 $(reddiff 0.2 0.5)

# DDRM (linear tasks only; inpainting supports batch size 1 only)
submit ffhq sr4 ddrm "$SR_DDRM" exp 5 02:00:00 $(ddrm)
submit ffhq sr8 ddrm "$SR_DDRM" exp 5 02:00:00 $(ddrm)
submit ffhq random_inp ddrm "$INP_DDRM" exp 1 02:00:00 $(ddrm)
submit imagenet sr4 ddrm "$SR_DDRM" exp 10 02:00:00 $(ddrm)
submit imagenet sr8 ddrm "$SR_DDRM" exp 10 02:00:00 $(ddrm)
submit imagenet random_inp ddrm "$INP_DDRM" exp 1 02:00:00 $(ddrm)

# C-PiGDM (noisy variant; SR only)
submit ffhq sr4 ncpgdm "$(ncpgdm_dir -0.3)" exp 2 02:00:00 $(ncpgdm -0.3)
submit ffhq sr8 ncpgdm "$(ncpgdm_dir -0.2)" exp 2 02:00:00 $(ncpgdm -0.2)
submit imagenet sr4 ncpgdm "$(ncpgdm_dir -0.4)" exp 4 02:00:00 $(ncpgdm -0.4)
submit imagenet sr8 ncpgdm "$(ncpgdm_dir -0.5)" exp 4 02:00:00 $(ncpgdm -0.5)
