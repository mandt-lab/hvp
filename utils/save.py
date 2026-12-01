import os

import torch.distributed as dist
import torchvision.utils as tvu


def save_imagenet_result(x, y, info, samples_root, suffix=""):
    """ImageNet layout: <samples_root>/<class_id>/<name>[_<suffix>].png"""
    n = 1 if len(x.shape) == 3 else x.size(0)

    for i in range(n):
        class_dir = os.path.join(samples_root, info["class_id"][i])
        os.makedirs(class_dir, exist_ok=True)
    for i in range(n):
        name = info["name"][i]
        fname = f"{name}_{suffix}.png" if len(suffix) > 0 else f"{name}.png"
        tvu.save_image(x[i], os.path.join(samples_root, info["class_id"][i], fname))


def save_ffhq_result(x, y, info, samples_root, suffix=""):
    """Flat layout: <samples_root>/sample[_<suffix>]_<index>.png"""
    n = 1 if len(x.shape) == 3 else x.size(0)

    for i in range(n):
        idx = info["index"][i]
        fname = f"sample_{suffix}_{idx}.png" if len(suffix) > 0 else f"sample_{idx}.png"
        tvu.save_image(x[i], os.path.join(samples_root, fname))

    dist.barrier()


def save_result(name, x, y, info, samples_root, suffix=""):
    if "ImageNet" in name:
        save_imagenet_result(x, y, info, samples_root, suffix)
    elif "FFHQ" in name:
        save_ffhq_result(x, y, info, samples_root, suffix)
