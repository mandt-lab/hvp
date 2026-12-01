"""Adjoint Matching (Domingo-Enrich et al., ICLR 2025) for inverse problems.

Reference: https://arxiv.org/abs/2409.08861 (Algorithm 2, App. E.4 for DDIM/DDPM).

The pretrained denoiser stays frozen and a measurement-conditioned network adds
a correction to its noise prediction,

    eps_ft(x_t, t, y) = eps_base(x_t, t) + delta_psi([x_t, A^+ y], t),

with delta_psi zero at initialisation so that eps_ft = eps_base, as AM requires.
Sampling runs the same DDIM schedule as AHVP; `eta=1` gives the DDPM
(memoryless) transitions AM is trained with. The control is not applied on the
final, noiseless step (see `adjoint_matching_target`).
"""

import torch
from omegaconf import DictConfig

from models import build_controller_sampling
from train_scripts.util import initialize
from utils import register_module
from utils.degredations import build_degredation_model


def step_coefficients(diffusion, t, s, eta):
    """DDIM coefficients for a step t -> s: (alpha_t, alpha_s, c1, c2).

    The update is x_s = sqrt(alpha_s) x0_hat + c2 eps + c1 z. With eta=1 this is
    exactly the DDPM transition used by Adjoint Matching.
    """
    alpha_t = diffusion.alpha(t).view(-1, 1, 1, 1)
    alpha_s = diffusion.alpha(s).view(-1, 1, 1, 1)
    c1 = ((1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)).sqrt() * eta
    c2 = ((1 - alpha_s) - c1**2).clamp_min(0.0).sqrt()
    return alpha_t, alpha_s, c1, c2


def transition_mean(diffusion, xt, eps, t, s, eta):
    """Deterministic part of the DDIM/DDPM transition, and the Tweedie estimate."""
    _, alpha_s, c1, c2 = step_coefficients(diffusion, t, s, eta)
    x0 = diffusion.predict_x_from_eps(xt, eps, t)
    return alpha_s.sqrt() * x0 + c2 * eps, x0, c1


def control_input(xt, condition):
    """Input of the control network: the state stacked with A^+ y."""
    return torch.cat([xt, condition], dim=1)


TARGET_FORMS = ("ddpm", "euler")


def adjoint_matching_target(diffusion, t, s, eta, form="ddpm"):
    """Per-step weight and target scale of the Adjoint Matching loss for t -> s.

    form="euler": the Euler-Maruyama loss of AM App. E.4 (second equation),
        loss = w ||delta - sqrt(1 - alpha_t) a_t||^2,  w = (alpha_s - alpha_t) / (alpha_t (1 - alpha_t)),
    with a_t the adjoint at the step's *input* state and every step controlled.
    It is first order in the step size and does not match the exact DDPM kernel
    on coarse schedules (it asks for a large push on the near-noiseless last steps).

    form="ddpm": DDPM form, consistent with the transitions actually used (AM App. E.4, first
    loss). A control delta on eps shifts the transition mean by kappa * delta with
    kappa = d mean / d eps = c2 - sqrt(alpha_s (1 - alpha_t) / alpha_t) < 0, and
    the step's KL cost is ||kappa delta||^2 / (2 c1^2). The optimal shift is
    -c1^2 E[a_s | x_t], with a_s the lean adjoint at the step's *output* state, so

        delta* = scale * a_s,   scale = -c1^2 / kappa,
        loss   = weight * ||delta - scale * a_s||^2,   weight = kappa^2 / c1^2.

    Only defined for stochastic steps (c1 > 0): the final step to alpha_s = 1 is
    noiseless, the control is zero there and it is left out of the loss.
    """
    if form == "euler":
        alpha_t = diffusion.alpha(t).view(-1, 1, 1, 1)
        alpha_s = diffusion.alpha(s).view(-1, 1, 1, 1)
        weight = (alpha_s - alpha_t) / (alpha_t * (1 - alpha_t))
        return weight.view(-1), (1 - alpha_t).sqrt()
    if form != "ddpm":
        raise ValueError(f"Unknown Adjoint Matching target form {form!r}; use one of {TARGET_FORMS}")
    alpha_t, alpha_s, c1, c2 = step_coefficients(diffusion, t, s, eta)
    kappa = c2 - (alpha_s * (1 - alpha_t) / alpha_t).sqrt()
    scale = -(c1**2) / kappa
    weight = kappa**2 / c1**2
    return weight.view(-1), scale


def is_controlled_step(si, form="ddpm"):
    """DDPM form: the control acts on stochastic steps only (not the last step to
    s = -1, which is noiseless). Euler form: every step is controlled."""
    return form == "euler" or si >= 0


def adjoint_offset(form="ddpm"):
    """Index offset of the adjoint in the target: the step's output state (k + 1)
    for the DDPM form, its input state (k) for the Euler form."""
    return 1 if form == "ddpm" else 0


@register_module(category="algo", name="adjoint_matching")
class AdjointMatchingSampler:
    def __init__(self, model, cfg: DictConfig):
        self.model = model
        self.diffusion = model.diffusion
        self.cfg = cfg
        self.eta = cfg.algo.eta
        self.form = cfg.algo.get("target_form", "euler")
        self.H = build_degredation_model(cfg)

        if cfg.controller.load_from_ckpt == "":
            raise ValueError("Adjoint Matching needs controller.load_from_ckpt.")
        controller, ema_controller = build_controller_sampling(
            cfg, use_ema=cfg.algo.use_ema
        )
        controllers = ema_controller if cfg.algo.use_ema else controller
        if list(controllers.keys()) != ["common"]:
            raise ValueError("Adjoint Matching expects a single shared controller.")
        self.controller = controllers["common"].eval()

    @torch.no_grad()
    def sample(self, x, y, ts, **kwargs):
        y_0 = kwargs["y_0"]
        n = x.size(0)
        ss = [-1] + list(ts[:-1])

        xt = initialize(self.cfg.algo.init_xT, self.cfg, self.H, self.diffusion, x, y_0, ts)
        condition = self.H.H_pinv(y_0).view(*x.size())

        xt_s, x0_s = [xt.cpu()], []
        for ti, si in zip(reversed(ts), reversed(ss)):
            t = torch.ones(n, device=x.device).long() * ti
            s = torch.ones(n, device=x.device).long() * si
            eps = self.model(xt, y, t)
            if is_controlled_step(si, self.form):
                eps = eps + self.controller(control_input(xt, condition), t, None)
            mean, x0, c1 = transition_mean(self.diffusion, xt, eps, t, s, self.eta)
            xt = mean + c1 * torch.randn_like(xt)
            xt_s.append(xt.cpu())
            x0_s.append(x0.cpu())

        return list(reversed(xt_s)), list(reversed(x0_s))
