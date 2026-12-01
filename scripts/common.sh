# Shared setup and per-task settings for the scripts in this directory.
# Sourced by the other scripts in this directory; not meant to be run on its own.
#
# Paths come from the environment:
#   EXP_ROOT        where runs are written (checkpoints, samples, metrics)
#   CKPT_ROOT       absolute path holding the pretrained diffusion models
#                   (<CKPT_ROOT>/ffhq/ffhq_10m.pt, <CKPT_ROOT>/imagenet/256x256_diffusion_uncond.pt)
#   FFHQ_ROOT       FFHQ LMDB directory (train.lmdb, validation.lmdb)
#   IMAGENET_ROOT   ILSVRC2012 root (torchvision layout, with val/)
# Optional: NUM_GPUS, BATCH_SIZE (per GPU), USE_WANDB.

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# Policy networks: a DiT with 768-dim tokens, 8 heads and patch size 4;
# 4 blocks on FFHQ and 8 on ImageNet. The noise policy sees [x_T, A^+ y] (6
# channels), the per-step policy sees [x_t, A^+ y, u_prev] (9 channels).
EMBED_DIM=768
NUM_HEADS=8
PATCH_SIZE=4

# load_preset <task> <dataset>
#   task:    sr4 | sr8 | inpainting | hdr
#   dataset: ffhq | imagenet
load_preset() {
    : "${EXP_ROOT:?Set EXP_ROOT to the directory where runs should be written}"
    TASK=$1
    DATASET=$2

    case $DATASET in
    ffhq)
        CONFIG_NAME=ffhq256_uncond
        NUM_BLOCKS=4
        DATA_ROOT=${FFHQ_ROOT:-}
        # 1,000 training images; the first 100 validation images for evaluation
        TRAIN_DATA_ARGS="dataset=ffhq256_train dataset.subset=1000"
        EVAL_DATA_ARGS="dataset.subset=100"
        TRAIN_BATCH_SIZE=4
        TRAIN_MASK_COUNT=1000
        STAGE1_DROP_LAST=true
        ;;
    imagenet)
        CONFIG_NAME=imagenet256_uncond
        NUM_BLOCKS=8
        DATA_ROOT=${IMAGENET_ROOT:-}
        # 10,000 training images and 100 disjoint evaluation images, both from
        # the ImageNet validation split
        TRAIN_DATA_ARGS="dataset=imagenet256_val dataset.subset_txt=misc/palette_10k.txt"
        EVAL_DATA_ARGS="dataset.subset_txt=misc/sr3_top100.txt"
        TRAIN_BATCH_SIZE=2
        TRAIN_MASK_COUNT=10000
        STAGE1_DROP_LAST=false
        ;;
    *)
        echo "Unknown dataset '$DATASET' (expected: ffhq, imagenet)" >&2
        return 1
        ;;
    esac

    # Measurement operator
    case $TASK in
    sr4) DEG_ARGS="deg=superres deg.factor=4" ;;
    sr8) DEG_ARGS="deg=superres deg.factor=8" ;;
    inpainting)
        DEG_ARGS="deg=in2_random deg.mask_prob=0.9"
        TRAIN_DEG_ARGS="$DEG_ARGS deg.mask_count=$TRAIN_MASK_COUNT"
        EVAL_DEG_ARGS="$DEG_ARGS deg.mask_count=100"
        ;;
    hdr) DEG_ARGS="deg=hdr deg.alpha=2.0 deg.beta=0.0" ;;
    *)
        echo "Unknown task '$TASK' (expected: sr4, sr8, inpainting, hdr)" >&2
        return 1
        ;;
    esac
    TRAIN_DEG_ARGS=${TRAIN_DEG_ARGS:-$DEG_ARGS}
    EVAL_DEG_ARGS=${EVAL_DEG_ARGS:-$DEG_ARGS}

    # Settings of the runs reported in the paper.
    #   T_END        first timestep of the 8-step schedule (training and sampling)
    #   S1_W_T       Stage-1 terminal weight        S2_W_T   Stage-2 terminal weight
    #   STAGE1_ETA   DDIM eta when sampling with the noise policy only (HyperNoise)
    #   AHVP_ETA / AHVP_KAPPA                       DDIM eta and policy width at sampling
    #   SHVP_ETA / SHVP_M / SHVP_LR / SHVP_GAMMA    DDIM eta, gradient steps per
    #                diffusion step, their step size, and the control scale
    # Entries marked (*) are the closest run we could recover rather than the
    # exact run behind the reported number.
    case $TASK/$DATASET in
    sr4/ffhq)
        T_END=400 S1_W_T=50.0 S2_W_T=50.0
        STAGE1_ETA=0.0
        AHVP_ETA=0.3 AHVP_KAPPA=0.15
        SHVP_ETA=0.6 SHVP_M=5 SHVP_LR=0.07 SHVP_GAMMA=1.0 # (*)
        ;;
    sr4/imagenet)
        T_END=600 S1_W_T=50.0 S2_W_T=50.0
        STAGE1_ETA=0.0                                    # (*)
        AHVP_ETA=0.2 AHVP_KAPPA=0.05                      # (*)
        SHVP_ETA=0.9 SHVP_M=2 SHVP_LR=0.1 SHVP_GAMMA=1.0  # (*)
        ;;
    sr8/ffhq)
        T_END=500 S1_W_T=50.0 S2_W_T=50.0
        STAGE1_ETA=0.0
        AHVP_ETA=0.0 AHVP_KAPPA=0.1
        SHVP_ETA=0.6 SHVP_M=5 SHVP_LR=0.07 SHVP_GAMMA=1.0
        ;;
    sr8/imagenet)
        T_END=600 S1_W_T=50.0 S2_W_T=50.0
        STAGE1_ETA=0.8
        AHVP_ETA=0.0 AHVP_KAPPA=0.2
        SHVP_ETA=0.0 SHVP_M=2 SHVP_LR=0.09 SHVP_GAMMA=1.0
        ;;
    inpainting/ffhq)
        T_END=500 S1_W_T=50.0 S2_W_T=10.0
        STAGE1_ETA=0.4
        AHVP_ETA=0.6 AHVP_KAPPA=0.05
        SHVP_ETA=1.0 SHVP_M=2 SHVP_LR=0.1 SHVP_GAMMA=1.0
        ;;
    inpainting/imagenet)
        T_END=600 S1_W_T=50.0 S2_W_T=10.0
        STAGE1_ETA=0.3
        AHVP_ETA=1.0 AHVP_KAPPA=0.05
        SHVP_ETA=1.0 SHVP_M=2 SHVP_LR=0.07 SHVP_GAMMA=2.0
        ;;
    hdr/ffhq)
        T_END=400 S1_W_T=10.0 S2_W_T=1.0
        STAGE1_ETA=0.2
        AHVP_ETA=0.9 AHVP_KAPPA=0.05
        SHVP_ETA=1.0 SHVP_M=5 SHVP_LR=0.03 SHVP_GAMMA=1.0
        ;;
    hdr/imagenet)
        T_END=600 S1_W_T=1.0 S2_W_T=1.0
        STAGE1_ETA=0.2
        AHVP_ETA=0.3 AHVP_KAPPA=0.2
        SHVP_ETA=0.9 SHVP_M=5 SHVP_LR=0.009 SHVP_GAMMA=1.0
        # AHVP and SHVP were sampled from t=400 on this task
        POLICY_SAMPLE_T_END=400
        ;;
    esac
    POLICY_SAMPLE_T_END=${POLICY_SAMPLE_T_END:-$T_END}

    RUN_ROOT=$EXP_ROOT/${TASK}_${DATASET}
    STAGE1_CKPT=${STAGE1_CKPT:-$RUN_ROOT/stage1/checkpoints/controller_state_best.pt}
    STAGE2_CKPT=${STAGE2_CKPT:-$RUN_ROOT/stage2/checkpoints/controller_state_best.pt}
}

# require_paths: fail early, with a readable message, if a path is not configured
require_paths() {
    : "${CKPT_ROOT:?Set CKPT_ROOT to the absolute path of the pretrained diffusion checkpoints}"
    if [[ -z ${DATA_ROOT:-} ]]; then
        echo "Set FFHQ_ROOT (FFHQ LMDB directory) or IMAGENET_ROOT (ILSVRC2012 root) for this dataset" >&2
        exit 1
    fi
}

# Hydra overrides for the two policy networks
noise_policy_args() {
    echo "latent_controller=dit" \
        "latent_controller.model.image_size=256" \
        "latent_controller.model.in_channels=6" \
        "latent_controller.model.out_channels=3" \
        "latent_controller.model.embed_dim=$EMBED_DIM" \
        "latent_controller.model.num_dit_blocks=$NUM_BLOCKS" \
        "latent_controller.model.num_heads=$NUM_HEADS" \
        "latent_controller.model.patch_size=$PATCH_SIZE"
}

step_policy_args() {
    echo "controller=dit" \
        "controller.type=stochastic_explicit" \
        "controller.model.image_size=256" \
        "controller.model.in_channels=9" \
        "controller.model.out_channels=3" \
        "controller.model.embed_dim=$EMBED_DIM" \
        "controller.model.num_dit_blocks=$NUM_BLOCKS" \
        "controller.model.num_heads=$NUM_HEADS" \
        "controller.model.patch_size=$PATCH_SIZE"
}

# A free-ish port for torch.distributed, so concurrent runs do not collide
random_port() {
    echo $((8000 + RANDOM % 1000))
}
