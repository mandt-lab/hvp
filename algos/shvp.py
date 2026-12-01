import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig

from models import build_controller_sampling, load_noise_policy
from models.classifier_guidance_model import ClassifierGuidanceModel
from utils import register_module
from train_scripts.util import apply_noise_policy, initialize
from utils.combine_fn import *
from utils.degredations import build_degredation_model, get_degreadation_image
from utils.functions import postprocess

from .ddim import DDIM


def parse_controller_keys(controller):
    ts = ["common"]
    for key, _ in controller.items():
        if key.startswith("time_"):
            ts.append(int(key.split("_")[1]))
    return ts


@register_module(category="algo", name="shvp")
class SHVP(DDIM):
    """
    Semi-amortized Hierarchical Variational Policies (SHVP).

    This sampler:
    1. Predicts the initial state with the amortized Stage-1 noise policy
    2. Uses the amortized per-step policy to initialize the control at each timestep
    3. Then refines each control with a few gradient steps (as in NDTM)
    """

    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):

        self.model = model
        self.diffusion = model.diffusion
        self.cfg = cfg
        self.eta = cfg.algo.eta
        self.sdedit = cfg.algo.sdedit
        self.snrs = []

        self.M = self.cfg.algo.M  # Number of optimization steps
        self.gamma_t = self.cfg.algo.combine_fn.get("gamma_t", None)  # u_t weight
        self.u_lr = self.cfg.algo.u_lr  # learning rate for u_t

        self.H = build_degredation_model(cfg)
        self.F = self._get_f()

        self.use_ema = cfg.algo.use_ema

        # Load the latent controller for initial latent code prediction
        if cfg.latent_controller.load_from_ckpt == "":
            raise ValueError("Latent controller checkpoint path is empty.")

        self.latent_controller = load_noise_policy(cfg, use_ema=self.use_ema)
        print(f"Loaded latent controller from {cfg.latent_controller.load_from_ckpt}")

        # Load the per-step controller for control initialization
        if cfg.controller.load_from_ckpt == "":
            raise ValueError("Controller checkpoint path is empty.")

        controller, ema_controller = build_controller_sampling(
            cfg, use_ema=self.use_ema
        )
        self.controller = controller if not self.use_ema else ema_controller
        controller_keys = parse_controller_keys(self.controller)
        self.per_t = len(controller_keys) != 1

    def _get_f(self):
        combine_fn = self.cfg.algo.combine_fn
        if combine_fn.name == "additive":
            return Additive(gamma_t=self.gamma_t)

    def plot_images(self, ut, step, time, save_path, name="u_t"):
        """
        Saves each batch image in its own folder, with images from all timesteps.

        Args:
            ut (torch.Tensor): Tensor of shape (batch_size, C, H, W)
            step (int): Optimization step
            time (int): Diffusion timestep
            save_path (str): Base directory to save images
            name (str): Name of the type of image being saved (default: "u_t")
        """
        batch_size = ut.shape[0]

        for i in range(batch_size):
            image_folder = os.path.join(save_path, f"{name}_image_{i}")
            os.makedirs(image_folder, exist_ok=True)
            img = ut[i].squeeze().cpu().detach().numpy()

            if img.ndim == 3 and img.shape[0] in [1, 3]:  # (C, H, W) -> (H, W, C)
                img = img.transpose(1, 2, 0)

            # Normalize to [0,1]
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            else:
                img = np.zeros_like(img)
            file_path = os.path.join(
                image_folder, f"{name}_step_{step}_time_{time}.png"
            )
            plt.imsave(file_path, img, cmap="gray" if img.ndim == 2 else None)

    def _get_score_weight(self, scheme, t, s, **kwargs):

        allowed_schemes = {
            "ddpm",
            "ddim",
            "zero",
            "ones",
        }
        assert scheme in allowed_schemes, f"Unknown scheme: {scheme}"

        alpha_t = self.diffusion.alpha(t)
        alpha_s = self.diffusion.alpha(s)
        beta_t = self.diffusion.beta(t)
        alpha_t_im = 1 - beta_t

        if scheme == "zero":
            return torch.tensor([0.0], device=alpha_s.device)
        elif scheme == "ones":
            return torch.tensor([1.0], device=alpha_s.device)
        elif scheme == "ddpm":
            return (beta_t**2) / (alpha_t_im * (1 - alpha_t))
        elif scheme == "ddim":
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()
            c2_ = ((alpha_s / alpha_t) * (1 - alpha_t)).sqrt()
            return (c2 - c2_) ** 2

        else:
            raise ValueError(f"Unknown scheme: {scheme}")

    def _get_control_weight(self, scheme, t, s):
        assert scheme in ["ddpm", "ddim", "zero", "ones"]

        alpha_t = self.diffusion.alpha(t)
        alpha_s = self.diffusion.alpha(s)
        beta_t = self.diffusion.beta(t)
        alpha_t_im = 1 - beta_t

        if scheme == "zero":
            return torch.tensor([0.0], device=alpha_s.device)
        elif scheme == "ones":
            return torch.tensor([1.0], device=alpha_s.device)
        elif scheme == "ddpm":
            return 1 / alpha_t_im
        else:
            return alpha_t / alpha_s

    def get_learning_rate(self, base_lr, current_step, total_steps):
        if self.cfg.algo.u_lr_scheduler == "linear":
            return base_lr * (1.0 - current_step / total_steps)
        else:  # const
            return base_lr

    def sample(self, x, y, ts, **kwargs):
        if self.cfg.exp.use_wandb:
            import wandb

        x_orig = x.clone()
        x = self.initialize_latents(x, y, ts, **kwargs)
        y_0 = kwargs["y_0"]
        bs = x.size(0)
        xt = x

        ss = [-1] + list(ts[:-1])
        xt_s = [xt.cpu()]
        x0_s = []
        uts = []

        def get_save_folder(name):
            save_path = os.path.join(
                self.cfg.exp.root, self.cfg.exp.samples_root, f"{name}_images"
            )
            os.makedirs(save_path, exist_ok=True)
            return save_path

        u_t = torch.zeros_like(xt)
        prev_ut = u_t
        for i, (ti, si) in enumerate(zip(reversed(ts), reversed(ss))):

            t = torch.ones(bs).to(x.device).long() * ti
            s = torch.ones(bs).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1_ = ((1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)).sqrt()
            c1 = c1_ * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            # Initialize control using amortized controller
            u_t = self.initialize_ut(prev_ut, xt, t, y_0, i)
            prev_ut = u_t
            ut_clone = u_t.clone().detach()
            ut_clone.requires_grad = True
            current_lr = self.get_learning_rate(self.u_lr, i, len(ts))
            optimizer = torch.optim.Adam([ut_clone], lr=current_lr)

            # Loss weightings
            w_terminal = self.cfg.algo.w_terminal
            w_score = self._get_score_weight(self.cfg.algo.w_score, t, s, **kwargs)
            w_control = self._get_control_weight(self.cfg.algo.w_control, t, s)

            ####################################################
            ############## Control Optimization ################
            ####################################################
            et = self.model(xt, y, t).detach()
            for _ in range(self.M):
                # Guided state vector
                cxt = self.F(xt, ut_clone, **kwargs)

                # Unguided and guided noise estimates
                et_control = self.model(cxt, y, t)

                # Tweedie's estimate from the guided state vector
                x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)
                x0_pred = torch.clamp(x0_pred, -1, 1)
                score_diff = ((et - et_control) ** 2).view(bs, -1).sum(dim=1)
                c_score = w_score * score_diff

                # Control loss
                control_loss = (
                    ((self.F(xt, ut_clone, **kwargs) - xt) ** 2).view(bs, -1).sum(dim=1)
                )
                c_control = w_control * control_loss * (self.gamma_t**2)

                # Terminal Cost
                c_terminal = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1)
                c_terminal = w_terminal * c_terminal

                # Aggregate Cost and optimize
                c_t = c_score + c_control + c_terminal

                if kwargs["dist"].get_rank() == 0:
                    print(
                        f"Diffusion step: {ti} Terminal Loss: {c_terminal.mean().item()} "
                        f"Control loss: {c_control.mean().item()} Score loss: {c_score.mean().item()}"
                    )

                optimizer.zero_grad()
                c_t.sum().backward()
                optimizer.step()

                if kwargs["dist"].get_rank() == 0:
                    if self.cfg.exp.use_wandb:
                        wandb.log(
                            {
                                "c_score": c_score.mean().item(),
                                "c_control": c_control.mean().item(),
                                "c_terminal": c_terminal.mean().item(),
                            }
                        )

            ###########################################
            ############## DDIM update ################
            ###########################################
            with torch.no_grad():

                u_t = ut_clone.detach()
                cxt = self.F(xt, u_t, **kwargs)
                et_control = self.model(cxt, y, t)
                x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)

                x0_pred = torch.clamp(x0_pred, -1, 1)
                xt = (
                    alpha_s.sqrt() * x0_pred
                    + c1 * torch.randn_like(xt)
                    + c2 * et_control
                )
                uts.append(u_t.cpu())

            xt_s.append(xt.cpu())
            x0_s.append(x0_pred.cpu())

            # Plot to wandb
            if kwargs["dist"].get_rank() == 0:
                if self.cfg.exp.use_wandb:
                    xo = postprocess(x0_pred).cpu()

                    deg_image = postprocess(
                        get_degreadation_image(y_0, self.H, self.cfg)
                    ).cpu()

                    if self.cfg.exp.use_wandb:
                        comparison = torch.cat(
                            [x_orig.cpu()[0], deg_image[0], xo[0]], dim=2
                        )
                        comparison_image = comparison.permute(1, 2, 0).detach().numpy()

                        wandb.log(
                            {
                                f"Comparison": wandb.Image(
                                    comparison_image,
                                    caption=f"Original | {self.cfg.deg.name} | x_0pred",
                                )
                            }
                        )
                # Plot u_t images
                if self.cfg.algo.plot_u:
                    save_path = get_save_folder("u_t")
                    ut_plot_file = self.plot_images(
                        u_t.cpu(), step=i, time=ti, save_path=save_path, name="u_t"
                    )
                    if self.cfg.exp.use_wandb:
                        wandb.log({f"u_t Step {i}": wandb.Image(ut_plot_file)})

        return list(reversed(xt_s)), list(reversed(x0_s))

    @torch.no_grad()
    def initialize_ut(self, ut, xt, t, y_0, i):
        """
        Initialize control using amortized controller.
        Falls back to standard initialization if controller is not available or init_control is not 'amortized'.
        """
        init_control = self.cfg.algo.init_control

        # Use amortized controller initialization
        if init_control == "amortized":
            # Get the controller for this timestep
            if isinstance(t, torch.Tensor):
                ti = t[0].item() if t.numel() > 0 else 0
            else:
                ti = int(t)
            if self.per_t:
                controller = self.controller[f"time_{ti}"]
            else:
                controller = self.controller["common"]
            controller.eval()

            # Prepare condition for controller
            condition = None
            if self.cfg.algo.condition_y:
                condition = self.H.H_pinv(y_0).view(*xt.size())

            if self.cfg.algo.condition_u:
                # Use previous control if available
                condition_u = ut.view(*xt.size()).detach()
                if condition is not None:
                    condition = torch.cat([condition, condition_u], dim=1)
                else:
                    condition = condition_u

            xt_hat = xt
            if condition is not None:
                xt_hat = torch.cat([xt_hat, condition], dim=1)

            # Predict control using amortized controller
            if self.cfg.controller.type == 'deterministic':
                ut_init = controller(xt_hat, t, None)
            elif self.cfg.controller.type == 'stochastic_explicit':
                mean_ut = controller(xt_hat, t, None)
                # Use simple noise scaling for initialization
                noise = self.cfg.algo.noise_mult * torch.randn_like(mean_ut)
                ut_init = mean_ut + noise
            elif self.cfg.controller.type == 'stochastic_implicit':
                noise = torch.randn_like(xt)
                xt_hat = torch.cat([xt_hat, noise], dim=1)
                ut_init = controller(xt_hat, t, None)
            else:
                raise NotImplementedError(
                    f'Controller type {self.cfg.controller.type} not defined'
                )

            return ut_init

        # Fall back to standard initialization methods
        if init_control == "zero":  # constant zero
            return torch.zeros_like(ut)
        elif init_control == "random":  # constant random
            return torch.randn_like(ut)

        elif "causal" in init_control:
            if "zero" in init_control and i == 0:  # causal_zero
                return torch.zeros_like(ut)
            elif "random" in init_control and i == 0:  # causal_random
                return torch.randn_like(ut)
            else:
                return ut

        # Default: return as-is (for causal modes after first step)
        return ut

    @torch.no_grad()
    def initialize_latents(self, x, y, ts, **kwargs):
        """
        Initialize latent code using amortized latent policy.
        Supports random, guided, and latent_policy initialization schemes.
        """
        y_0 = kwargs["y_0"]

        # Start with base initialization (random or guided)
        init_scheme = self.cfg.algo.init_xT
        xt = initialize(init_scheme, self.cfg, self.H, self.diffusion, x, y_0, ts)
        assert (
            xt.shape == x.shape
        ), f"Initialization shape mismatch: {xt.shape} != {x.shape}"

        # Stage 1: predict the initial state, conditioned on the pseudoinverse
        pseudoinv = self.H.H_pinv(y_0).view(*x.size())
        return apply_noise_policy(
            self.cfg, self.latent_controller, xt, pseudoinv, ts[-1]
        )
