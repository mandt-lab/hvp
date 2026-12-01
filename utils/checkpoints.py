import os

import gdown
import requests
import torch.distributed as dist
from tqdm import tqdm

from .distributed import get_logger

URL_MAP = {
    "imagenet_256_uncond": "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt",
    # ffhq_10m.pt from the DPS release (https://github.com/DPS2022/diffusion-posterior-sampling)
    "ffhq_256": "https://drive.google.com/uc?id=1BGwhRWUoguF-D8wlZ65tf227gp3cDUDh",
}
CKPT_MAP = {
    "imagenet_256_uncond": "imagenet/256x256_diffusion_uncond.pt",
    "ffhq_256": "ffhq/ffhq_10m.pt",
}


def download(url, local_path, chunk_size=1024):
    if dist.get_rank() == 0:
        from urllib.parse import urlparse

        parsed_url = urlparse(url)
        os.makedirs(os.path.split(local_path)[0], exist_ok=True)
        if parsed_url.hostname == "drive.google.com" or parsed_url.hostname.endswith(
            ".drive.google.com"
        ):
            gdown.download(url, local_path, quiet=False)
        else:
            with requests.get(url, stream=True) as r:
                total_size = int(r.headers.get("content-length", 0))
                with tqdm(total=total_size, unit="B", unit_scale=True) as pbar:
                    with open(local_path, "wb") as f:
                        for data in r.iter_content(chunk_size=chunk_size):
                            if data:
                                f.write(data)
                                pbar.update(chunk_size)
    dist.barrier()


def ckpt_path_adm(name, cfg):
    logger = get_logger('ckpt', cfg)

    ckpt_root = os.path.join(cfg.exp.root, cfg.exp.ckpt_root)
    ckpt = os.path.join(ckpt_root, CKPT_MAP[name])
    if not os.path.exists(ckpt):
        logger.info(URL_MAP[name])
        download(URL_MAP[name], ckpt)
    return ckpt
