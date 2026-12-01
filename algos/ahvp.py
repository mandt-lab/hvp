import torch
from omegaconf import DictConfig

from models import build_controller_sampling, load_noise_policy
from models.classifier_guidance_model import ClassifierGuidanceModel
from train_scripts.util import apply_noise_policy
from utils import register_module
from utils.degredations import build_degredation_model
from .ddim import DDIM


def parse_controller_keys(controller):
    ts = ["common"]
    for key, _ in controller.items():
        if key.startswith("time_"):
            ts.append(int(key.split("_")[1]))
    return ts


def get_timesteps_for_ut_guidance(cfg, timesteps):
    ut_guidance_location = cfg.algo.ut_guidance_location
    if ut_guidance_location == "all":
        return timesteps
    elif ut_guidance_location == "custom":
        return [
            t
            for t in timesteps
            if t >= cfg.algo.ut_guidance_start and t <= cfg.algo.ut_guidance_end
        ]
    else:
        raise ValueError(f"Unknown ut guidance location: {ut_guidance_location}")


@register_module(category="algo", name="ahvp")
class AHVP(DDIM):
    """
    Amortized Hierarchical Variational Policies (AHVP).

    Fully amortized sampler: an (optional) Stage-1 noise policy predicts the
    initial state, then a Stage-2 per-step policy adds a control u_t to the state
    at every DDIM step. No optimization is run at inference.
    """

    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):
        self.model = model
        self.cfg = cfg
        self.use_ema = cfg.algo.use_ema
        self.diffusion = model.diffusion
        self.eta = cfg.algo.eta
        self.sdedit = cfg.algo.sdedit
        self.gamma = cfg.algo.gamma

        self.H = build_degredation_model(cfg)

        # Load the Stage-1 noise policy
        if cfg.algo.use_latent_policy_init:
            self.latent_controller = load_noise_policy(cfg, use_ema=self.use_ema)
            print(
                f"Loaded latent controller from {cfg.latent_controller.load_from_ckpt}"
            )

        # Load the controller
        if cfg.controller.load_from_ckpt == "":
            raise ValueError("Controller checkpoint path is empty.")

        controller, ema_controller = build_controller_sampling(
            cfg, use_ema=self.use_ema
        )
        self.controller = controller if not self.use_ema else ema_controller
        controller_keys = parse_controller_keys(self.controller)
        self.per_t = len(controller_keys) != 1

        # Task index selecting which degradation the amortized policy should solve.
        # Only meaningful for a task conditioned (multi-task) controller; the id
        # must match the position of this degradation in the `-` separated
        # deg.name the policy was trained on.
        self.task_id = getattr(cfg.algo, "task_id", None)
        sample_net = next(iter(self.controller.values()))
        sample_net = getattr(sample_net, "module", sample_net)
        if getattr(sample_net, "num_tasks", None) is not None:
            if self.task_id is None:
                raise ValueError(
                    "The controller is task conditioned but no algo.task_id was given. "
                    "Pass algo.task_id=<index of this degradation in the training "
                    "deg.name> to pick the task embedding."
                )
            print(f"Sampling with task conditioned controller, task_id={self.task_id}")
        elif self.task_id is not None:
            raise ValueError(
                "algo.task_id was given but the controller has no task embedding. "
                "Retrain with controller.model.num_tasks=<n> or drop algo.task_id."
            )

    @torch.no_grad()
    def sample(self, x, y, ts, **kwargs):
        bs = x.size(0)
        y_0 = kwargs["y_0"]
        xt = self.initialize(x, y, ts, **kwargs)
        ss = [-1] + list(ts[:-1])
        ut_ts = get_timesteps_for_ut_guidance(self.cfg, ts)

        if self.cfg.algo.use_latent_policy_init:
            # Stage 1: predict the initial state, conditioned on the pseudoinverse
            pseudoinv = self.H.H_pinv(y_0).view(*xt.size()).detach()
            xt = apply_noise_policy(
                self.cfg, self.latent_controller, xt, pseudoinv, ts[-1]
            )

        xt_s = [xt.cpu()]
        x0_s = []

        prev_ut = torch.zeros_like(xt)

        for ti, si in zip(reversed(ts), reversed(ss)):
            t = torch.ones(bs).to(x.device).long() * ti
            s = torch.ones(bs).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1_ = ((1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)).sqrt()
            c1 = c1_ * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            # Interval guidance
            if ti not in ut_ts:
                et = self.model(xt, y, t, scale=1.0)
                x0_pred = self.diffusion.predict_x_from_eps(xt, et, t)
                xs = alpha_s.sqrt() * x0_pred + c1 * torch.randn_like(xt) + c2 * et
                xt_s.append(xs.cpu())
                x0_s.append(x0_pred.cpu())
                xt = xs
                continue

            # Get the controller
            if self.per_t:
                controller = self.controller[f"time_{ti}"]
            else:
                controller = self.controller["common"]
            controller.eval()

            condition = None
            if self.cfg.algo.condition_y:
                condition = self.H.H_pinv(y_0).view(*xt.size())

            if self.cfg.algo.condition_u:
                condition_u = prev_ut.view(*xt.size())
                condition = torch.cat([condition, condition_u], dim=1)

            xt_hat = xt
            if condition is not None:
                xt_hat = torch.cat([xt_hat, condition], dim=1)

            # Select the task embedding for the degradation being solved. Only
            # forwarded when the controller actually has one, so single degradation
            # controllers keep their original call signature.
            task_kwargs = {}
            if self.task_id is not None:
                task_kwargs["task_ids"] = torch.full(
                    (bs,), int(self.task_id), dtype=torch.long, device=xt.device
                )

            # Sample controls
            if self.cfg.controller.type == 'deterministic':
                ut = controller(xt_hat, t, None, **task_kwargs)
            elif self.cfg.controller.type == 'stochastic_explicit':
                mean_ut = controller(xt_hat, t, None, **task_kwargs)
                noise = self.cfg.algo.noise_mult * c1_ * torch.randn_like(mean_ut)
                ut = mean_ut + noise
            elif self.cfg.controller.type == 'stochastic_implicit':
                noise = self.cfg.algo.noise_mult * c1_ * torch.randn_like(xt_hat)
                ut = controller(xt_hat + noise, t, None, **task_kwargs)
            else:
                raise NotImplementedError(
                    f'Controller type {self.cfg.controller.type} not defined'
                )

            # Guided state vector
            cxt = xt + self.gamma * ut

            # DDIM step on the guided state vector
            cet = self.model(cxt, y, t, scale=1.0)
            x0_pred = self.diffusion.predict_x_from_eps(cxt, cet, t)
            xs = alpha_s.sqrt() * x0_pred + c1 * torch.randn_like(xt) + c2 * cet
            xt_s.append(xs.cpu())
            x0_s.append(x0_pred.cpu())
            xt = xs
            prev_ut = ut

        return list(reversed(xt_s)), list(reversed(x0_s))

    def initialize(self, x, y, ts, **kwargs):
        """
        random: Initialization with x_T ~ N(0, 1)
        guided: Initialization with x_T ~ DDPM(H^(y_0)) - Only for Linear IP
        """
        init_scheme = self.cfg.algo.init_xT
        if init_scheme == "random":
            return super().initialize(x, y, ts, **kwargs)
        elif init_scheme == "guided":
            y_0 = kwargs["y_0"]
            H = self.H
            n = x.size(0)
            x_0 = H.H_pinv(y_0).view(*x.size()).detach()
            ti = ts[-1]
            t = torch.ones(n).to(x.device).long() * ti
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            return alpha_t.sqrt() * x_0 + (1 - alpha_t).sqrt() * torch.randn_like(x_0)
