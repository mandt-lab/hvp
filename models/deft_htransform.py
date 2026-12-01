"""DEFT: Doob's h-transform Efficient FineTuning (Denker et al., 2024).

Reference: https://arxiv.org/abs/2406.01781, code: https://github.com/alexdenker/DEFT

DEFT keeps the unconditional denoiser frozen and learns a small network that
corrects its noise prediction,

    eps_cond(x_t, y, t) = eps_base(x_t, t) + h_phi(c_t, t),

where the network input c_t stacks the noisy state, the unconditional Tweedie
estimate and the cheap likelihood gradient (plus the measurement and mask for
inpainting). h_phi is trained by plain epsilon matching on (x_0, y) pairs.

This is a port of DEFT's `CondUNetModel` built on this repo's guided-diffusion
UNet: the UNet output plus a learned, time dependent multiple of the likelihood
gradient channels (`use_residual`), with the scaling MLP initialised to a small
constant so the residual starts close to plain guidance.
"""

import torch
import torch.nn as nn

from models.guided_diffusion.nn import linear, timestep_embedding
from models.guided_diffusion.script_util import create_model


def is_inpainting(deg_name: str) -> bool:
    return "inp" in deg_name or "in2" in deg_name


def deft_in_channels(deg_name: str) -> int:
    """Input channels of the h-transform network for a degradation."""
    # [x_t, x0hat, y, mask, grad] for inpainting, [x_t, x0hat, grad] otherwise
    return 13 if is_inpainting(deg_name) else 9


def likelihood_grad(H, deg_name: str, x0: torch.Tensor, y_0: torch.Tensor) -> torch.Tensor:
    """The cheap guidance term -A^T (A(x0) - y), as an image.

    Unscaled by 1/sigma_y^2 as in DEFT's noiseless super-resolution setup; the
    learned time scaling absorbs the constant. For HDR, DEFT uses the
    pseudo-inverse in place of the adjoint, which ignores the clipping.
    """
    with torch.enable_grad():
        x = x0.detach().requires_grad_(True)
        residual = H.H(x) - y_0.detach()
        if deg_name == "hdr":
            return (-residual / H.alpha).detach().view(*x0.shape)
        # -grad_x 0.5 * ||A(x) - y||^2 = -A^T (A(x) - y); exact for linear A
        (grad,) = torch.autograd.grad(0.5 * (residual**2).sum(), x)
    return -grad.detach().view(*x0.shape)


def build_deft_condition(H, deg_name: str, xt, x0hat, y_0):
    """Stack the h-transform network input. The gradient is always last."""
    grad = likelihood_grad(H, deg_name, x0hat, y_0)
    if is_inpainting(deg_name):
        y_img = H.H_pinv(y_0).view(*xt.shape)
        mask = H.singulars().view(*xt.shape)[:, :1]
        return torch.cat([xt, x0hat, y_img, mask, grad], dim=1)
    return torch.cat([xt, x0hat, grad], dim=1)


def deft_eps(cg_model, htransform, H, deg_name, xt, t, y_0, label=None):
    """Conditional noise prediction eps_base + h_phi.

    Returns `(eps, eps_base, x0hat)`. The base model and the network input are
    computed without gradients; gradients flow only into `htransform`.
    """
    diffusion = cg_model.diffusion
    with torch.no_grad():
        eps_base = cg_model(xt, label, t)
        x0hat = diffusion.predict_x_from_eps(xt, eps_base, t)
        condition = build_deft_condition(H, deg_name, xt, x0hat, y_0)
    eps_h = htransform(condition, t.float())
    return eps_base + eps_h, eps_base, x0hat


class DEFTHTransform(nn.Module):
    """Small UNet plus a learned time-scaled likelihood-gradient residual."""

    def __init__(
        self,
        image_size,
        in_channels,
        num_channels=64,
        num_res_blocks=1,
        attention_resolutions="32,16",
        out_channels=3,
        channel_mult="",
        num_heads=4,
        num_head_channels=16,
        num_heads_upsample=-1,
        use_scale_shift_norm=True,
        resblock_updown=True,
        dropout=0.0,
        use_checkpoint=False,
        use_fp16=False,
        init_scaling_bias=0.001,
        use_residual=True,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_channels = num_channels
        self.use_residual = use_residual
        self.unet = create_model(
            image_size=image_size,
            num_channels=num_channels,
            num_res_blocks=num_res_blocks,
            in_channels=in_channels,
            out_channels=out_channels,
            channel_mult=channel_mult,
            learn_sigma=False,
            class_cond=False,
            use_checkpoint=use_checkpoint,
            attention_resolutions=attention_resolutions,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_heads_upsample=num_heads_upsample,
            use_scale_shift_norm=use_scale_shift_norm,
            dropout=dropout,
            resblock_updown=resblock_updown,
            use_fp16=use_fp16,
        )
        time_embed_dim = num_channels * 4
        self.log_likelihood_scaling = nn.Sequential(
            linear(num_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, 1),
        )
        self.log_likelihood_scaling[-1].weight.data.fill_(0.0)
        self.log_likelihood_scaling[-1].bias.data.fill_(init_scaling_bias)

    def get_time_scaling(self, timesteps):
        t_emb = timestep_embedding(timesteps, self.num_channels)
        return self.log_likelihood_scaling(t_emb)[:, 0]

    def forward(self, x, timesteps):
        assert x.shape[1] == self.in_channels, (
            f"h-transform expects {self.in_channels} input channels, got {x.shape[1]}"
        )
        h = self.unet(x, timesteps)
        if not self.use_residual:
            return h
        # epsilon-based parameterisation: the guidance enters with a minus sign,
        # since eps points away from the data (DEFT `epsilon_based=True`)
        scale = self.get_time_scaling(timesteps)[:, None, None, None]
        return h - scale * x[:, -3:]
