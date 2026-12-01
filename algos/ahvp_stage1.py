import torch
from omegaconf import DictConfig

from utils import register_module
from models import load_noise_policy
from utils.degredations import build_degredation_model
from train_scripts.util import apply_noise_policy, initialize


@register_module(category="algo", name="ahvp_stage1")
class AHVPStage1:
    """
    Stage-1 only variant of AHVP (reported as the HyperNoise baseline).

    The noise policy predicts a residual that is added to the initial state,
    then plain DDIM sampling is used to step from that state to the final
    image. No per-step controls are applied.
    """

    def __init__(self, model, cfg: DictConfig):
        self.model = model
        self.cfg = cfg
        self.use_ema = cfg.algo.use_ema
        self.diffusion = model.diffusion

        self.H = build_degredation_model(cfg)

        # Load the latent controller
        if cfg.latent_controller.load_from_ckpt == "":
            raise ValueError("Latent controller checkpoint path is empty.")

        self.latent_controller = load_noise_policy(cfg, use_ema=self.use_ema)

    @torch.no_grad()
    def sample(self, x, y, ts, **kwargs):
        """
        DDIM sampler with latent policy prediction

        Args:
            x: Initial latents (typically random noise at t=T)
            y: Class labels (optional, for CFG)
            ts: Timesteps tensor (discrete timesteps)
            **kwargs: Additional arguments including y_0

        Returns:
            xt_s: List of states at each timestep (reversed, starting from final state)
            x0_s: List of predicted x0 at each timestep (reversed)
        """
        y_0 = kwargs["y_0"]
        ss = [-1] + list(ts[:-1])

        # Initialize from random noise
        xt = initialize(
            self.cfg.algo.init_scheme, self.cfg, self.H, self.diffusion, x, y_0, ts
        )
        assert (
            xt.shape == x.shape
        ), f"Initialization shape mismatch: {xt.shape} != {x.shape}"

        # Predict the initial state, conditioned on the pseudoinverse
        pseudoinv = self.H.H_pinv(y_0).view(*x.size())
        xt = apply_noise_policy(self.cfg, self.latent_controller, xt, pseudoinv, ts[-1])

        # Store trajectory
        xt_s = [xt.cpu()]
        x0_s = []

        # DDIM sampling loop
        for ti, si in zip(reversed(ts), reversed(ss)):
            n = xt.size(0)

            t = torch.ones(n).to(xt.device).long() * ti
            s = torch.ones(n).to(xt.device).long() * si
            alpha_t = self.model.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.model.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.cfg.algo.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()
            et = self.model.model(xt, t, None)[:, :3]
            x0_pred = self.model.diffusion.predict_x_from_eps(xt, et, t)
            xt = alpha_s.sqrt() * x0_pred + c1 * torch.randn_like(xt) + c2 * et
            xt_s.append(x0_pred.cpu())
            x0_s.append(x0_pred.cpu())
        # Return in reverse order to match codebase convention
        return list(reversed(xt_s)), list(reversed(x0_s))
