#!/usr/bin/env bash
# One-time setup before training: checks the Python environment, downloads the
# pretrained diffusion models and the metric weights, prepares the datasets and
# verifies that everything the train and sample scripts need is in place.
#
# Usage:
#   EXP_ROOT=... CKPT_ROOT=... FFHQ_ROOT=... IMAGENET_ROOT=... \
#       bash scripts/setup.sh [ffhq] [imagenet]          (default: both)
#
# What you have to provide, because the script cannot download it:
#   ffhq      FFHQ_IMAGES=/path/to/images1024x1024, the 70,000 FFHQ images
#             (https://github.com/NVlabs/ffhq-dataset). The two LMDBs the code
#             reads are built from them into $FFHQ_ROOT (about 14 GB).
#   imagenet  ILSVRC2012_img_val.tar and ILSVRC2012_devkit_t12.tar.gz from
#             https://www.image-net.org/download.php, placed in $IMAGENET_ROOT.
#             An already unpacked copy (val/<wnid>/*.JPEG and meta.bin) also works.
#
# The script is safe to re-run: finished steps are skipped. It exits with an
# error, listing what is still missing, until the setup is complete.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

DATASETS=("$@")
[[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=(ffhq imagenet)
for ds in "${DATASETS[@]}"; do
    if [[ $ds != ffhq && $ds != imagenet ]]; then
        echo "Unknown dataset '$ds' (expected: ffhq, imagenet)" >&2
        exit 1
    fi
done

: "${EXP_ROOT:?Set EXP_ROOT to the directory where runs should be written}"
: "${CKPT_ROOT:?Set CKPT_ROOT to the absolute path where the pretrained diffusion models should be stored}"
if [[ $CKPT_ROOT != /* ]]; then
    echo "CKPT_ROOT must be an absolute path (got '$CKPT_ROOT')" >&2
    exit 1
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

PROBLEMS=()
step() { printf '\n== %s\n' "$*"; }
ok() { echo "   ok: $*"; }
problem() {
    PROBLEMS+=("$*")
    echo "   MISSING: $*" >&2
}

########################## 1. Python environment ##########################
step "Python environment"
if ! python - <<'PY'; then
import importlib, sys

missing = []
for name in ("torch", "torchvision", "torchmetrics", "torch_fidelity", "torchdiffeq", "timm",
             "hydra", "omegaconf", "numpy", "PIL", "matplotlib", "lmdb", "tqdm", "gdown", "requests"):
    try:
        importlib.import_module(name)
    except Exception as e:
        missing.append(f"{name} ({type(e).__name__})")
if missing:
    print("   cannot import: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
import torch

print(f"   ok: python {sys.version.split()[0]}, torch {torch.__version__}")
PY
    echo "Install the dependencies first:" >&2
    echo "    conda env create -f environment.yaml && conda activate hvp" >&2
    echo "or  pip install -r requirements.txt" >&2
    exit 1
fi
NUM_CUDA=$(python -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
if [[ $NUM_CUDA -gt 0 ]]; then
    ok "$NUM_CUDA CUDA GPU(s) visible (the train and sample scripts default to NUM_GPUS=4)"
else
    problem "no CUDA GPU is visible on this machine; training and sampling need one"
fi

########################## 2. Folders ##########################
step "Folders"
mkdir -p "$EXP_ROOT" "$CKPT_ROOT"
ok "EXP_ROOT=$EXP_ROOT"
ok "CKPT_ROOT=$CKPT_ROOT"

########################## 3. Pretrained diffusion models ##########################
step "Pretrained diffusion models"
if ! python - "$CKPT_ROOT" "${DATASETS[@]}" <<'PY'; then
import os, sys

import gdown
import requests
from tqdm import tqdm

from utils.checkpoints import CKPT_MAP, URL_MAP

ckpt_root, datasets = sys.argv[1], sys.argv[2:]
names = {"ffhq": "ffhq_256", "imagenet": "imagenet_256_uncond"}
failed = False
for ds in datasets:
    url, path = URL_MAP[names[ds]], os.path.join(ckpt_root, CKPT_MAP[names[ds]])
    if os.path.exists(path):
        print(f"   ok: {path}")
        continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"  # only a finished download gets the final name
    print(f"   downloading {url}")
    try:
        if "drive.google.com" in url:
            if gdown.download(url, tmp, quiet=False) is None:
                raise RuntimeError("Google Drive refused the download")
        else:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
        os.replace(tmp, path)
        print(f"   ok: {path}")
    except Exception as e:
        failed = True
        print(f"   download failed ({e}). Fetch it by hand:\n      {url}\n   and save it as {path}", file=sys.stderr)
sys.exit(1 if failed else 0)
PY
    problem "a pretrained diffusion model could not be downloaded (see above)"
fi

########################## 4. Datasets ##########################
# ffhq_lmdb_complete: both LMDBs exist and hold all images
ffhq_lmdb_complete() {
    python - "$FFHQ_ROOT" <<'PY'
import os, sys

import lmdb

for name, count in (("train.lmdb", 63000), ("validation.lmdb", 7000)):
    path = os.path.join(sys.argv[1], name)
    if not os.path.isdir(path):
        sys.exit(1)
    env = lmdb.open(path, readonly=True, lock=False, readahead=False)
    with env.begin() as txn:
        entries, first = txn.stat()["entries"], txn.get(b"0")
    if entries != count or first is None or len(first) != 256 * 256 * 3:
        sys.exit(1)
PY
}

for ds in "${DATASETS[@]}"; do
    case $ds in
    ffhq)
        step "FFHQ"
        if [[ -z ${FFHQ_ROOT:-} ]]; then
            problem "FFHQ_ROOT is not set (the folder that holds, or should hold, the FFHQ LMDBs)"
            continue
        fi
        if ffhq_lmdb_complete; then
            ok "$FFHQ_ROOT/train.lmdb (63,000 images) and validation.lmdb (7,000 images)"
            continue
        fi
        if [[ -z ${FFHQ_IMAGES:-} ]]; then
            problem "the FFHQ LMDBs are not in $FFHQ_ROOT. Download the 1024x1024 images from https://github.com/NVlabs/ffhq-dataset and re-run with FFHQ_IMAGES=/path/to/images1024x1024"
            continue
        fi
        if [[ ! -e $FFHQ_IMAGES/00000.png && ! -e $FFHQ_IMAGES/00000/00000.png ]]; then
            problem "FFHQ_IMAGES=$FFHQ_IMAGES holds neither 00000.png nor 00000/00000.png"
            continue
        fi
        echo "   building the LMDBs from $FFHQ_IMAGES (70,000 images, this takes a while)"
        for split in train validation; do
            # the script prints a counter every 100 images; keep only its summary line
            python utils/create_ffhq_lmdb.py --split $split --ffhq_img_path "$FFHQ_IMAGES" --ffhq_lmdb_path "$FFHQ_ROOT" |
                { grep -v '^[0-9]*$' || true; } || true
        done
        if ffhq_lmdb_complete; then
            ok "$FFHQ_ROOT/train.lmdb (63,000 images) and validation.lmdb (7,000 images)"
        else
            problem "building the FFHQ LMDBs in $FFHQ_ROOT did not finish"
        fi
        ;;
    imagenet)
        step "ImageNet"
        if [[ -z ${IMAGENET_ROOT:-} ]]; then
            problem "IMAGENET_ROOT is not set (the folder with the ILSVRC2012 validation set)"
            continue
        fi
        if [[ ! -d $IMAGENET_ROOT/val || ! -f $IMAGENET_ROOT/meta.bin ]]; then
            if [[ -f $IMAGENET_ROOT/ILSVRC2012_img_val.tar && -f $IMAGENET_ROOT/ILSVRC2012_devkit_t12.tar.gz ]]; then
                echo "   unpacking the validation set in $IMAGENET_ROOT (a few minutes)"
                python -c "import sys, torchvision; torchvision.datasets.ImageNet(sys.argv[1], split='val')" "$IMAGENET_ROOT" ||
                    true
            fi
        fi
        if [[ ! -d $IMAGENET_ROOT/val || ! -f $IMAGENET_ROOT/meta.bin ]]; then
            problem "no ImageNet validation set in $IMAGENET_ROOT. Download ILSVRC2012_img_val.tar and ILSVRC2012_devkit_t12.tar.gz from https://www.image-net.org/download.php into that folder and re-run"
            continue
        fi
        # every image of the training and evaluation subsets must be there
        NUM_ABSENT=$(cat misc/palette_10k.txt misc/sr3_top100.txt | awk -v root="$IMAGENET_ROOT/val/" '{print root $1}' |
            while read -r f; do [[ -f $f ]] || echo "$f"; done | wc -l)
        if [[ $NUM_ABSENT -eq 0 ]]; then
            ok "$IMAGENET_ROOT/val with the training (misc/palette_10k.txt) and evaluation (misc/sr3_top100.txt) images"
        else
            problem "$NUM_ABSENT of the images listed in misc/palette_10k.txt and misc/sr3_top100.txt are not in $IMAGENET_ROOT/val"
        fi
        ;;
    esac
done

########################## 5. Metric weights ##########################
# LPIPS and FID download their networks on first use; fetch them now so that
# evaluation also works on machines without internet access.
step "Metric weights (LPIPS, Inception for FID)"
if python - <<'PY'; then
import warnings

warnings.filterwarnings("ignore")
import torchmetrics
from torch_fidelity.utils import create_feature_extractor

torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity()
create_feature_extractor("inception-v3-compat", ["2048"], cuda=False)
PY
    ok "cached"
else
    problem "the LPIPS or Inception weights could not be downloaded; evaluation will try again"
fi

########################## Summary ##########################
echo
if [[ ${#PROBLEMS[@]} -gt 0 ]]; then
    echo "Setup is not complete yet:" >&2
    for p in "${PROBLEMS[@]}"; do echo "  - $p" >&2; done
    exit 1
fi
DS=${DATASETS[0]}
cat <<EOF
Setup complete. Next steps:
  bash scripts/run_baseline.sh ddrm sr4 $DS    # optional: a 10-step baseline to check the installation
  bash scripts/train_stage1.sh sr4 $DS         # Stage 1: noise policy
  bash scripts/train_stage2.sh sr4 $DS         # Stage 2: per-step policy
  bash scripts/sample.sh ahvp sr4 $DS          # sample and evaluate
EOF
