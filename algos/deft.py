"""DEFT sampler (Denker et al., 2024) on the AHVP sampling schedule.

The h-transform network is trained by train_scripts/inverse_problems/diffusion/train_deft.py.
Sampling is DDIM with the corrected noise prediction eps_base + h_phi; DEFT
samples with eta=0.
"""

import torch
import torch.distributed as dist
from hydra.utils import call
from omegaconf import DictConfig

from algos.adjoint_matching import transition_mean
from models.deft_htransform import deft_eps, deft_in_channels
from train_scripts.util import initialize
from utils import register_module
from utils.degredations import build_degredation_model


def build_deft_htransform(cfg, device):
    """Build the h-transform network and check it fits the degradation."""
    expected = deft_in_channels(cfg.deg.name)
    if cfg.algo.htransform.in_channels != expected:
        raise ValueError(
            f"DEFT for deg {cfg.deg.name} needs algo.htransform.in_channels={expected}, "
            f"got {cfg.algo.htransform.in_channels}"
        )
    return call(cfg.algo.htransform).to(device)


@register_module(category="algo", name="deft")
class DEFTSampler:
    def __init__(self, model, cfg: DictConfig):
        self.model = model
        self.diffusion = model.diffusion
        self.cfg = cfg
        self.eta = cfg.algo.eta
        self.deg_name = cfg.deg.name
        self.H = build_degredation_model(cfg)

        if cfg.algo.ckpt == "":
            raise ValueError("DEFT needs algo.ckpt (a checkpoint from train_deft.py).")
        device = torch.device(f"cuda:{dist.get_rank()}")
        self.htransform = build_deft_htransform(cfg, device)
        ckpt = torch.load(cfg.algo.ckpt, map_location=device, weights_only=False)
        state_key = "ema_model_state" if cfg.algo.use_ema else "model_state"
        if state_key not in ckpt:
            raise KeyError(f"{state_key} not in {cfg.algo.ckpt}")
        self.htransform.load_state_dict(ckpt[state_key])
        self.htransform.eval().requires_grad_(False)
        print(f"Loaded DEFT h-transform ({state_key}) from {cfg.algo.ckpt}")

    @torch.no_grad()
    def sample(self, x, y, ts, **kwargs):
        y_0 = kwargs["y_0"]
        n = x.size(0)
        ss = [-1] + list(ts[:-1])

        xt = initialize(self.cfg.algo.init_xT, self.cfg, self.H, self.diffusion, x, y_0, ts)

        xt_s, x0_s = [xt.cpu()], []
        for ti, si in zip(reversed(ts), reversed(ss)):
            t = torch.ones(n, device=x.device).long() * ti
            s = torch.ones(n, device=x.device).long() * si
            eps, _, _ = deft_eps(self.model, self.htransform, self.H, self.deg_name, xt, t, y_0, y)
            mean, x0, c1 = transition_mean(self.diffusion, xt, eps, t, s, self.eta)
            xt = mean + c1 * torch.randn_like(xt)
            xt_s.append(xt.cpu())
            x0_s.append(x0.cpu())

        return list(reversed(xt_s)), list(reversed(x0_s))
