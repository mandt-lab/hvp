# Third-party notices

This repository is licensed under CC BY-NC 4.0 (see [LICENSE](LICENSE)), except
for the material listed here, which comes from other projects and keeps their
copyright notices and license terms. All license texts are in
[`licenses/`](licenses).

## Files under the NVIDIA Source Code License

Every file that carries an NVIDIA copyright header is derived from NVIDIA code
and remains under the NVIDIA Source Code License. That license permits
non-commercial use only (research or evaluation purposes).

| Files | Source | License text |
| --- | --- | --- |
| `main.py`, `algos/__init__.py`, `algos/ddim.py`, `algos/ddrm.py`, `algos/dps.py`, `algos/reddiff.py` and the files in `_configs/` with an NVIDIA header | [RED-diff](https://github.com/NVlabs/RED-diff), Copyright (c) 2023-2024, NVIDIA Corporation & affiliates | [`licenses/NVIDIA_Source_Code_License_RED-diff.txt`](licenses/NVIDIA_Source_Code_License_RED-diff.txt) |
| `utils/create_ffhq_lmdb.py` | [NVAE](https://github.com/NVlabs/NVAE), Copyright (c) 2020, NVIDIA Corporation | [`licenses/NVIDIA_Source_Code_License_NVAE.txt`](licenses/NVIDIA_Source_Code_License_NVAE.txt) |

To list the files: `git grep -l "NVIDIA CORPORATION"`.

## Code ported from DEFT

`models/deft_htransform.py` and
`train_scripts/inverse_problems/diffusion/train_deft.py` are ports of code from
[DEFT](https://github.com/alexdenker/DEFT), which is distributed under the
NVIDIA Source Code License (the same text as
[`licenses/NVIDIA_Source_Code_License_RED-diff.txt`](licenses/NVIDIA_Source_Code_License_RED-diff.txt)).
In line with that license, these files may be used non-commercially only.

## MIT-licensed code

| Material | Source | License text |
| --- | --- | --- |
| The code base this repository grew out of | [oc-guidance](https://github.com/czi-ai/oc-guidance) (NDTM), Copyright (c) 2024 czi-ai | [`licenses/MIT_oc-guidance.txt`](licenses/MIT_oc-guidance.txt) |
| The diffusion UNet and its utilities in `models/guided_diffusion/` (`unet.py`, `nn.py`, `fp16_util.py`, `logger.py`, `script_util.py`) and `center_crop_arr` in `datasets/imagenet.py` | [guided-diffusion](https://github.com/openai/guided-diffusion), Copyright (c) 2021 OpenAI | [`licenses/MIT_guided-diffusion.txt`](licenses/MIT_guided-diffusion.txt) |

## Other attributions

`models/guided_diffusion/dit.py` implements the Diffusion Transformer
architecture of [DiT](https://github.com/facebookresearch/DiT)
(Copyright (c) Meta Platforms, Inc. and affiliates, CC BY-NC 4.0).

The pretrained diffusion models are not part of this repository. They are
downloaded from the [guided-diffusion](https://github.com/openai/guided-diffusion)
and [DPS](https://github.com/DPS2022/diffusion-posterior-sampling) releases and
are subject to the terms of those releases.
