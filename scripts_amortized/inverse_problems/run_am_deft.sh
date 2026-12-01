#!/usr/bin/env bash
# Train and evaluate the Adjoint Matching (AM) and DEFT baselines on the
# inverse problems of the paper, on the same schedule as AHVP:
# 8 DDIM steps from the noised pseudoinverse at t_end, the AHVP training data
# (FFHQ train[0:1000], ImageNet misc/palette_10k.txt) and the evaluation images
# of the other baselines (FFHQ val[0:100], ImageNet misc/sr3_top100.txt), with
# exp.sigma_y=0.005 (sigma_y = 0.01 on [-1, 1] images).
#
# Methods
#   am    train_adjoint_matching.py + algo=adjoint_matching. Control: the AHVP
#         per-step DiT (768-dim, 4 blocks FFHQ / 8 ImageNet) on [x_t, A^+ y].
#   deft  train_deft.py + algo=deft. DEFT's small h-transform UNet.
#
# Usage, from the repo root on the SLURM submit host:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... IMAGENET_ROOT=... \
#   MODE=all    bash scripts_amortized/inverse_problems/run_am_deft.sh   # train chain + dependent eval
#   MODE=train  bash ...                                                  # training chains only
#   MODE=sample bash ...                                                  # eval from the latest checkpoints
#   DRY_RUN=1 MODE=all bash ...                                           # write job files only
# Paths (environment variables, as for the scripts in scripts/):
#   EXP_ROOT      training runs go to $EXP_ROOT/amortized_baselines (TRAIN_ROOT), samples and
#                 metrics to $EXP_ROOT/baseline_results_noisy (OUT_ROOT)
#   CKPT_ROOT     pretrained diffusion models; FFHQ_ROOT, IMAGENET_ROOT: the datasets
# Site settings (environment variables, all optional):
#   ACCOUNT, PARTITION   SLURM account and partition of the jobs
#   EXCLUDE, NODELIST    nodes to avoid, or nodes to pin every job to (NODELIST wins)
#   SLURM_BIN     folder with sbatch and scancel, if they are not on the PATH
#   CONDA_ENV     conda environment activated in every job (default: the active one);
#                 CONDA_SH: the conda.sh to source first (default: found with `conda info --base`)
#   WANDB_PYLIB   folder with a newer wandb (pip install --target) for the training jobs
# Filters and overrides (environment variables):
#   ONLY / SKIP   regex on the run key <method>/<dataset>/<task>, e.g. ONLY='^am/ffhq/sr4$'
#   NGPU          GPUs per training job (default 4); BATCH per GPU (default 4)
#   CHAIN         chained training jobs per run, each resuming from the latest checkpoint
#   AM_STEPS, DEFT_STEPS_FFHQ, DEFT_STEPS_IMAGENET   training steps
#   AM_ETA, DEFT_ETA   inference eta (defaults: 1.0 = AM's DDPM transitions, 0.0 = DEFT)
#   AM_FORM       AM loss target form: euler (default, AM App. E.4) or ddpm (consistent with the DDPM kernel)
#   AM_W_TERMINAL override the per-task AM terminal weight (default: the AHVP preset). The AM
#                 paper's r(x) = log p(y|x) means 1/(2 sigma^2) = 5000 for sigma = 0.01 on [-1, 1]
#   SAVE_FREQ     checkpoint frequency; SMOKE_TEST  number of eval batches (0 = all 100 images)
#   TAG           suffix for the run names (e.g. for smoke tests)
#   USE_WANDB     log training to W&B (default True)
#   INIT          guided (default): start from the noised pseudoinverse at the AHVP t_end;
#                 random: start from N(0, I) over the full schedule (t_end=1000, 8 steps), as
#                 in the AM and DEFT papers; AM then also trains from pure-noise rollouts
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${EXP_ROOT:?Set EXP_ROOT to the directory where runs should be written}"
: "${CKPT_ROOT:?Set CKPT_ROOT to the directory with the pretrained diffusion models}"
TRAIN_ROOT=${TRAIN_ROOT:-$EXP_ROOT/amortized_baselines}
OUT_ROOT=${OUT_ROOT:-$EXP_ROOT/baseline_results_noisy}
FFHQ_ROOT=${FFHQ_ROOT:-}         # needed for the FFHQ runs
IMAGENET_ROOT=${IMAGENET_ROOT:-} # needed for the ImageNet runs
SIGMA_Y=0.005

ACCOUNT=${ACCOUNT:-}
PARTITION=${PARTITION:-}
EXCLUDE=${EXCLUDE:-}
NODELIST=${NODELIST:-}
SLURM_BIN=${SLURM_BIN:-}
SBATCH=${SLURM_BIN:+$SLURM_BIN/}sbatch
SCANCEL=${SLURM_BIN:+$SLURM_BIN/}scancel
CONDA_ENV=${CONDA_ENV:-${CONDA_DEFAULT_ENV:-}}
CONDA_SH=${CONDA_SH:-}
if [[ -n $CONDA_ENV && -z $CONDA_SH ]]; then
    command -v conda >/dev/null || { echo "conda is not on the PATH: set CONDA_SH to its conda.sh" >&2; exit 1; }
    CONDA_SH=$(conda info --base)/etc/profile.d/conda.sh
fi

MODE=${MODE:-all}
DRY_RUN=${DRY_RUN:-0}
ONLY=${ONLY:-}
SKIP=${SKIP:-}
NGPU=${NGPU:-4}
BATCH=${BATCH:-4}
CHAIN=${CHAIN:-}
AM_STEPS=${AM_STEPS:-12500}
DEFT_STEPS_FFHQ=${DEFT_STEPS_FFHQ:-12500}       # DEFT: 200 epochs of 1k images at batch 16
DEFT_STEPS_IMAGENET=${DEFT_STEPS_IMAGENET:-125000} # DEFT: 200 epochs of 10k images at batch 16
AM_ETA=${AM_ETA:-1.0}
AM_FORM=${AM_FORM:-euler} # AM target form: euler (default; better at 8 steps) | ddpm
AM_W_TERMINAL=${AM_W_TERMINAL:-}
DEFT_ETA=${DEFT_ETA:-0.0}
SAVE_FREQ=${SAVE_FREQ:-500}
SMOKE_TEST=${SMOKE_TEST:-0}
TAG=${TAG:-}
INIT=${INIT:-guided}
USE_WANDB=${USE_WANDB:-True} # training curves to W&B
WANDB_PYLIB=${WANDB_PYLIB:-}
INIT_TAG=$([[ $INIT == random ]] && echo _init-random || true) # guided runs keep their names
[[ $INIT == guided || $INIT == random ]] || { echo "INIT must be guided or random" >&2; exit 1; }
LOG_DIR=$TRAIN_ROOT/slurm_logs
JOB_DIR=$LOG_DIR/jobs
mkdir -p "$JOB_DIR"

########################## Task presets (from the AHVP Stage-2 scripts) ##########################
# preset <dataset> <task> -> sets T_END W_TERMINAL DIT_BLOCKS DEG_ARGS
preset() {
    case $2 in
    sr4) DEG_ARGS="deg=superres deg.factor=4" ;;
    sr8) DEG_ARGS="deg=superres deg.factor=8" ;;
    random_inp) DEG_ARGS="deg=in2_random" ;;
    hdr) DEG_ARGS="deg=hdr deg.alpha=2.0 deg.beta=0.0" ;;
    esac
    case $1/$2 in
    ffhq/sr4) T_END=400 W_TERMINAL=50.0 ;;
    ffhq/sr8) T_END=500 W_TERMINAL=50.0 ;;
    ffhq/random_inp) T_END=500 W_TERMINAL=25.0 ;;
    ffhq/hdr) T_END=400 W_TERMINAL=1.0 ;;
    imagenet/sr4) T_END=600 W_TERMINAL=50.0 ;;
    imagenet/sr8) T_END=600 W_TERMINAL=1.0 ;;
    imagenet/random_inp) T_END=600 W_TERMINAL=25.0 ;;
    imagenet/hdr) T_END=600 W_TERMINAL=1.0 ;;
    *) echo "unknown run $1/$2" >&2 && exit 1 ;;
    esac
    if [[ $1 == ffhq ]]; then DIT_BLOCKS=4; else DIT_BLOCKS=8; fi
    if [[ $INIT == random ]]; then T_END=1000; fi # pure noise: the full schedule
}

train_data_args() {
    case $1 in
    ffhq) echo "--config-name=ffhq256_uncond dataset=ffhq256_train dataset.root=$FFHQ_ROOT dataset.subset=1000" ;;
    imagenet) echo "--config-name=imagenet256_uncond dataset=imagenet256_val dataset.root=$IMAGENET_ROOT dataset.subset_txt=misc/palette_10k.txt" ;;
    esac
}

eval_data_args() {
    case $1 in
    ffhq) echo "--config-name=ffhq256_uncond dataset.root=$FFHQ_ROOT dataset.subset=100" ;;
    imagenet) echo "--config-name=imagenet256_uncond dataset.root=$IMAGENET_ROOT dataset.subset_txt=misc/sr3_top100.txt" ;;
    esac
}

schedule_args() { echo "exp.t_start=0 exp.t_end=$T_END exp.num_steps=8 exp.stride=ddpm_uniform"; }

am_controller_args() {
    echo "controller=dit controller.model.in_channels=6 controller.model.out_channels=3" \
        "controller.model.embed_dim=768 controller.model.num_dit_blocks=$DIT_BLOCKS" \
        "controller.model.num_heads=8 controller.model.patch_size=4 controller.model.dropout=0.0" \
        "controller.model.mlp_ratio=4.0"
}

deft_net_args() {
    local in_ch=9
    [[ $1 == random_inp ]] && in_ch=13
    echo "algo.htransform.in_channels=$in_ch"
}

########################## Job submission ##########################
# Distinct rendezvous ports per run (chained links of one run never overlap).
# Incremented in run(), i.e. in the parent shell, not inside $(...).
RUN_INDEX=0
PORT_OFFSET=${PORT_OFFSET:-0} # set different values for launcher calls that share a node
REQUIRE_FILE=""
# Set per training link: "<DONE file> <later link names...>". A link that finishes training
# cancels the rest of its chain, which would otherwise wait for GPUs only to exit at once
# (and hold up the eval, which runs after the last link).
CANCEL_ON_DONE=""

# write_and_submit <name> <ngpu> <time> <dependency or ""> <script> <args...>; echoes the job id
write_and_submit() {
    local name=$1 ngpu=$2 time_limit=$3 dep=$4 script=$5
    shift 5
    local job_file="$JOB_DIR/$name.sbatch"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=$name"
        [[ -n $ACCOUNT ]] && echo "#SBATCH --account=$ACCOUNT"
        [[ -n $PARTITION ]] && echo "#SBATCH --partition=$PARTITION"
        if [[ -n $NODELIST ]]; then
            echo "#SBATCH --nodelist=$NODELIST"
        elif [[ -n $EXCLUDE ]]; then
            echo "#SBATCH --exclude=$EXCLUDE"
        fi
        echo "#SBATCH --nodes=1"
        echo "#SBATCH --gres=gpu:$ngpu"
        echo "#SBATCH --cpus-per-task=$((2 * ngpu + 2))" # small, so jobs fit next to CPU-heavy jobs
        echo "#SBATCH --mem=$((48 * ngpu + 16))G"
        echo "#SBATCH --time=$time_limit"
        echo "#SBATCH --output=$LOG_DIR/%x-%j.out"
        echo "set -eo pipefail"
        if [[ -n $CONDA_ENV ]]; then
            echo "source $CONDA_SH"
            echo "conda activate $CONDA_ENV"
        fi
        echo "cd $REPO_ROOT"
        echo "export PYTHONPATH=$REPO_ROOT:\${PYTHONPATH:-}"
        if [[ $USE_WANDB == True && $script != main.py && -n $WANDB_PYLIB ]]; then
            # for environments whose wandb is too old to talk to the W&B server
            echo "export PYTHONPATH=$WANDB_PYLIB:\$PYTHONPATH"
        fi
        echo "echo \"host=\$(hostname) commit=\$(git rev-parse --short HEAD)\""
        echo "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
        if [[ -n $REQUIRE_FILE ]]; then
            # The trainer exits 0 even when a rank crashes, so check it finished
            echo "[[ -f \"$REQUIRE_FILE\" ]] || { echo \"training did not finish: no $REQUIRE_FILE\"; exit 1; }"
        fi
        printf 'python %s' "$script"
        printf ' %q' "$@"
        echo
        if [[ -n $CANCEL_ON_DONE ]]; then
            local done_file later
            read -r done_file later <<<"$CANCEL_ON_DONE"
            if [[ -n $later ]]; then
                echo "if [[ -f \"$done_file\" ]]; then"
                echo "    for n in $later; do $SCANCEL -u \$USER -t PENDING -n \$n || true; done"
                echo "    echo \"training done: cancelled the remaining chain links\""
                echo "fi"
            fi
        fi
    } >"$job_file"
    if [[ $DRY_RUN == 1 ]]; then
        echo "dry_$name"
        return 0
    fi
    if [[ -n $dep ]]; then
        "$SBATCH" --parsable --dependency="afterany:$dep" "$job_file"
    else
        "$SBATCH" --parsable "$job_file"
    fi
}

# selected <run key>: the run passes the ONLY / SKIP filters
selected() { [[ -z $ONLY || $1 =~ $ONLY ]] && [[ -z $SKIP || ! $1 =~ $SKIP ]]; }

# run <method> <dataset> <task>
run() {
    local method=$1 dataset=$2 task=$3
    local key="$method/$dataset/$task"
    selected "$key" || return 0
    preset "$dataset" "$task"
    RUN_INDEX=$((RUN_INDEX + 1))
    local train_port=$((8500 + PORT_OFFSET + 2 * RUN_INDEX)) eval_port=$((8501 + PORT_OFFSET + 2 * RUN_INDEX))

    local steps run_name train_script train_args eval_args eta chain
    if [[ $method == am ]]; then
        [[ -n $AM_W_TERMINAL ]] && W_TERMINAL=$AM_W_TERMINAL
        steps=$AM_STEPS
        eta=$AM_ETA
        chain=${CHAIN:-$([[ $dataset == ffhq ]] && echo 2 || echo 4)}
        run_name="am_dit768x${DIT_BLOCKS}_wterm=${W_TERMINAL}_steps=${steps}_form-${AM_FORM}${INIT_TAG}${TAG}"
        train_script=train_scripts/inverse_problems/diffusion/train_adjoint_matching.py
        # Optimizer and EMA as for the AHVP controller (same network), plus AM's gradient clipping
        train_args="$(am_controller_args) algo=adjoint_matching algo.target_form=$AM_FORM algo.train.w_terminal=$W_TERMINAL algo.train.eta=1.0 algo.train.init_scheme=$INIT controller.train.num_train_steps=$steps controller.train.optimizer.lr=1e-4 controller.train.optimizer.kwargs.betas=[0.95,0.999] controller.train.use_ema=True controller.train.ema_decay=0.999 controller.train.clip_grad=True controller.train.max_grad_norm=1.0 controller.train.log_freq=10 controller.train.save_freq=$SAVE_FREQ controller.load_from_ckpt=latest"
        eval_args="$(am_controller_args) algo=adjoint_matching algo.target_form=$AM_FORM algo.eta=$eta algo.init_xT=$INIT algo.use_ema=True controller.load_from_ckpt=\"$TRAIN_ROOT/am/$dataset/$task/$run_name/checkpoints/controller_state_latest.pt\""
    else
        [[ $dataset == ffhq ]] && steps=$DEFT_STEPS_FFHQ || steps=$DEFT_STEPS_IMAGENET
        eta=$DEFT_ETA
        chain=${CHAIN:-$([[ $dataset == ffhq ]] && echo 1 || echo 3)}
        run_name="deft_unet64_steps=${steps}${INIT_TAG}${TAG}"
        train_script=train_scripts/inverse_problems/diffusion/train_deft.py
        train_args="algo=deft $(deft_net_args "$task") algo.train.num_train_steps=$steps algo.train.save_freq=$SAVE_FREQ algo.train.load_from_ckpt=latest"
        eval_args="algo=deft $(deft_net_args "$task") algo.eta=$eta algo.init_xT=$INIT algo.use_ema=True algo.ckpt=\"$TRAIN_ROOT/deft/$dataset/$task/$run_name/checkpoints/controller_state_latest.pt\""
    fi
    local train_exp_root="$TRAIN_ROOT/$method/$dataset/$task"
    local name="${method}_${dataset}_${task}${INIT_TAG}${TAG}"
    [[ $method == am ]] && name="${name}_${AM_FORM}${AM_W_TERMINAL:+_w$AM_W_TERMINAL}"

    local dep=""
    if [[ $MODE == train || $MODE == all ]]; then
        # shellcheck disable=SC2206 # preset values contain no spaces
        local targs=(
            $(train_data_args "$dataset") $DEG_ARGS $(schedule_args) $train_args
            classifier=none diffusion=ddpm
            loader=imagenet256_ddrm "loader.batch_size=$BATCH" loader.num_workers=4
            loader.shuffle=True loader.drop_last=True loader.persistent_workers=True
            "dist.num_processes_per_node=$NGPU" "dist.port=$train_port"
            exp.seed=0 "exp.sigma_y=$SIGMA_Y" "exp.ckpt_root=$CKPT_ROOT"
            "exp.root=$train_exp_root" "exp.name=\"$run_name\"" "exp.use_wandb=$USE_WANDB"
            "hydra.run.dir=$LOG_DIR/hydra/train_$name"
        )
        local i j later
        for ((i = 1; i <= chain; i++)); do
            later=""
            for ((j = chain; j > i; j--)); do later+=" train_${name}_$j"; done # last link first
            CANCEL_ON_DONE="$train_exp_root/$run_name/checkpoints/DONE$later"
            dep=$(write_and_submit "train_${name}_$i" "$NGPU" 05:50:00 "$dep" "$train_script" "${targs[@]}")
        done
        CANCEL_ON_DONE=""
        echo "$key: training $run_name, $chain chained job(s), last=$dep"
    fi

    if [[ $MODE == sample || $MODE == all ]]; then
        # shellcheck disable=SC2206
        local sargs=(
            $(eval_data_args "$dataset") $DEG_ARGS $(schedule_args) $eval_args
            classifier=none diffusion=ddpm
            loader=imagenet256_ddrm loader.batch_size=5 loader.num_workers=2
            dist.num_processes_per_node=1 "dist.port=$eval_port"
            exp.seed=0 "exp.sigma_y=$SIGMA_Y" "exp.ckpt_root=$CKPT_ROOT"
            "exp.root=$OUT_ROOT/$dataset/$task/baselines/$method" "exp.samples_root=\"${run_name}_eta=$eta\""
            exp.name=samples exp.overwrite=True exp.use_wandb=False exp.save_ori=True exp.save_deg=True
            "exp.smoke_test=$SMOKE_TEST" +exp.compute_fid=True
            "hydra.run.dir=$LOG_DIR/hydra/sample_$name"
        )
        local sdep=""
        [[ $MODE == all ]] && sdep=$dep
        local sid
        REQUIRE_FILE="$train_exp_root/$run_name/checkpoints/DONE"
        sid=$(write_and_submit "sample_${name}" 1 01:30:00 "$sdep" main.py "${sargs[@]}")
        REQUIRE_FILE=""
        echo "$key: eval ${run_name}_eta=$eta -> job $sid${sdep:+ (after $sdep)}"
    fi
}

# Before anything is submitted: every selected run needs its dataset
for method in am deft; do
    for dataset in ffhq imagenet; do
        for task in sr4 sr8 random_inp hdr; do
            selected "$method/$dataset/$task" || continue
            if [[ $dataset == ffhq ]]; then
                : "${FFHQ_ROOT:?Set FFHQ_ROOT to the folder with the FFHQ LMDBs}"
            else
                : "${IMAGENET_ROOT:?Set IMAGENET_ROOT to the folder with the ILSVRC2012 validation set}"
            fi
        done
    done
done

for method in am deft; do
    for dataset in ffhq imagenet; do
        for task in sr4 sr8 random_inp hdr; do
            run "$method" "$dataset" "$task"
        done
    done
done
