import os

import torch
from omegaconf import DictConfig

from utils.distributed import get_logger
from models.classifier_guidance_model import ClassifierGuidanceModel


class DDIM:
    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):
        self.model = model
        self.diffusion = model.diffusion
        self.eta = cfg.algo.eta

    def get_std(self, t, s):
        """
        Returns the standard deviation for the noise added during the DDIM step.
        """
        alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
        alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
        return ((1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)).sqrt()

    @torch.no_grad()
    def step(self, x, y, ti, si, **kwargs):
        n = x.size(0)
        xt = x

        t = torch.ones(n).to(x.device).long() * ti
        s = torch.ones(n).to(x.device).long() * si
        alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
        alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
        c1 = ((1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)).sqrt() * self.eta
        c2 = ((1 - alpha_s) - c1**2).sqrt()
        et = self.model(xt, y, t, scale=1.0)
        x0_pred = self.diffusion.predict_x_from_eps(xt, et, t)
        xt = alpha_s.sqrt() * x0_pred + c1 * torch.randn_like(xt) + c2 * et
        return xt, x0_pred


def get_score_weight(cfg, diffusion, t, s):
    allowed_schemes = {
        "ddpm",
        "ddim",
        "zero",
        "ones",
    }
    scheme = cfg.controller.train.w_score
    assert scheme in allowed_schemes, f"Unknown scheme: {scheme}"

    alpha_t = diffusion.alpha(t)
    alpha_s = diffusion.alpha(s)
    beta_t = diffusion.beta(t)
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
        ).sqrt() * cfg.controller.train.eta
        c2 = ((1 - alpha_s) - c1**2).sqrt()
        c2_ = ((alpha_s / alpha_t) * (1 - alpha_t)).sqrt()
        return (c2 - c2_) ** 2

    else:
        raise ValueError(f"Unknown scheme: {scheme}")


def get_control_weight(cfg, diffusion, t, s):
    scheme = cfg.controller.train.w_control
    assert scheme in ["ddpm", "ddim", "zero", "ones"]

    alpha_t = diffusion.alpha(t)
    alpha_s = diffusion.alpha(s)
    beta_t = diffusion.beta(t)
    alpha_t_im = 1 - beta_t

    if scheme == "zero":
        return torch.tensor([0.0], device=alpha_s.device)
    elif scheme == "ones":
        return torch.tensor([1.0], device=alpha_s.device)
    elif scheme == "ddpm":
        return 1 / alpha_t_im
    else:
        return alpha_t / alpha_s


def get_timesteps_for_ut_guidance(cfg, timesteps):
    ut_guidance_location = cfg.controller.train.ut_guidance_location
    logger = get_logger("util", cfg)
    logger.info(f'Guidance mode is set to: {ut_guidance_location}')
    if ut_guidance_location == "all":
        return timesteps
    elif ut_guidance_location == "custom":
        logger.info(
            f'Guidance will be applied between {cfg.controller.train.ut_guidance_start} and {cfg.controller.train.ut_guidance_end}'
        )
        return [
            t
            for t in timesteps
            if t >= cfg.controller.train.ut_guidance_start
            and t <= cfg.controller.train.ut_guidance_end
        ]
    else:
        raise ValueError(f"Unknown ut guidance location: {ut_guidance_location}")


def initialize(init_scheme, cfg, H, diffusion, x, y, ts):
    if init_scheme == "random":
        return torch.randn_like(x)

    elif init_scheme == "guided":
        n = x.size(0)
        x_pinv = H.H_pinv(y).view(*x.size()).detach()
        ti = ts[-1]
        t = torch.ones(n).to(x.device).long() * ti
        alpha_t = diffusion.alpha(t).view(-1, 1, 1, 1)
        return alpha_t.sqrt() * x_pinv + (1 - alpha_t).sqrt() * torch.randn_like(x_pinv)


def apply_noise_policy(cfg, noise_policy, xt, pinv, t_end):
    """
    Stage-1 initial-noise policy: x_T <- x_T + E_phi(x_T, A^+ y).

    :param noise_policy: the trained noise predictor E_phi
    :param xt: the initial state [N, 3, H, W]
    :param pinv: the pseudoinverse reconstruction A^+ y, same shape as `xt`
    :param t_end: the first (largest) timestep of the sampling schedule
    """
    t = torch.ones(xt.size(0)).to(xt.device).long() * t_end
    policy_input = torch.cat([xt, pinv], dim=1)
    if cfg.latent_controller.type == "implicit":
        policy_input = torch.cat([policy_input, torch.randn_like(xt)], dim=1)
    residual = noise_policy(policy_input, t.float(), y=None)[:, :3]
    assert (
        residual.shape == xt.shape
    ), f"Residual shape mismatch: {residual.shape} != {xt.shape}"
    return xt + residual


def count_parameters(model):
    if isinstance(model, torch.nn.ModuleDict):
        n_params = 0
        for _, m in model.items():
            n_params += sum(p.numel() for p in m.parameters() if p.requires_grad)
        return n_params / 1e6
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def save_checkpoint(
    filepath, model, ema_model=None, optimizer=None, step=None, metadata=None
):
    import os

    # Ensure the parent directory exists
    parent_dir = os.path.dirname(filepath)
    if parent_dir:  # Only create directory if there is a parent directory
        os.makedirs(parent_dir, exist_ok=True)

    if isinstance(model, torch.nn.ModuleDict):
        model_state = {k: m.module.state_dict() for k, m in model.items()}
    else:
        model_state = model.module.state_dict()

    checkpoint = {'model_state': model_state}
    if ema_model is not None:
        if isinstance(ema_model, torch.nn.ModuleDict):
            ema_model_state = {k: m.state_dict() for k, m in ema_model.items()}
        else:
            ema_model_state = ema_model.state_dict()
        checkpoint['ema_model_state'] = ema_model_state

    if optimizer is not None:
        if isinstance(optimizer, torch.optim.Optimizer):
            optimizer_state = optimizer.state_dict()
        else:
            optimizer_state = {k: opt.state_dict() for k, opt in optimizer.items()}
        checkpoint['optimizer_state'] = optimizer_state
    if step is not None:
        checkpoint['step'] = step
    if metadata is not None:
        checkpoint['metadata'] = metadata
    # Write then rename, so a job killed mid-write never leaves a corrupt checkpoint
    tmp_path = f"{filepath}.tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, filepath)


def generate_controls(
    cfg,
    controller_net,
    xt,
    t,
    s,
    condition=None,
    sampler_fn=None,
    task_ids=None,
    text_emb=None,
    y=None,
):
    """
    :param task_ids: an optional [N] LongTensor of degradation task indices. Only used
        when the controller was built with a task embedding
        (`controller.model.num_tasks`); left as None the call is identical to a
        single degradation run.
    :param text_emb: an optional [N, text_dim] text embedding for a prompt
        conditioned controller (`controller.model.text_dim`). Fed to the model as
        a keyword, not concatenated onto the input channels.
    :param y: an optional [N] LongTensor of class labels for a class conditional
        controller (`controller.model.class_cond`).
    """
    shape = xt.shape
    if condition is not None:
        xt = torch.cat([xt, condition], dim=1)

    # Only forward the conditioning kwargs that are present, so controllers built
    # without them keep their original two argument call signature
    task_kwargs = {}
    if task_ids is not None:
        task_kwargs["task_ids"] = task_ids
    if text_emb is not None:
        task_kwargs["text_emb"] = text_emb

    if cfg.controller.type == "deterministic":
        ut = controller_net(xt, t, y, **task_kwargs)
        return ut, None, None
    elif cfg.controller.type == "stochastic_explicit":
        # Gaussian policy with std kappa * sigma_t (kappa = noise_mult), where
        # sigma_t is the std of the DDIM transition at this step
        if sampler_fn is None:
            raise ValueError("Sampler function must be provided for the policy std")
        mu = controller_net(xt, t, y, **task_kwargs)
        logvar = sampler_fn.get_std(t, s).view(-1, 1, 1, 1)
        ut = mu + cfg.controller.train.noise_mult * logvar * torch.randn_like(mu)
        return ut, mu, logvar
    elif cfg.controller.type == "stochastic_implicit":
        logvar = sampler_fn.get_std(t, s).view(-1, 1, 1, 1)
        noise = cfg.controller.train.noise_mult * logvar * torch.randn_like(xt)
        ut = controller_net(xt + noise, t, y, **task_kwargs)
        return ut, None, None
    else:
        raise ValueError(f"Unknown controller type: {cfg.controller.type}")


def init_wandb_run(cfg, exp_root, logger=None):
    """W&B run for a baseline trainer, named <method>/<dataset>/<task>/<exp.name>.

    The run id is a hash of exp_root, so chained jobs of one run resume the same
    W&B run instead of starting new ones.
    """
    import hashlib

    import wandb
    from omegaconf import OmegaConf

    parts = os.path.normpath(exp_root).split(os.sep)
    try:
        config = OmegaConf.to_container(cfg, resolve=True)
    except Exception:  # e.g. unresolvable hydra interpolations in a spawned process
        config = OmegaConf.to_container(cfg, resolve=False)
    run = wandb.init(
        entity=cfg.exp.wandb_entity,
        project=cfg.exp.wandb_project,
        name="/".join(parts[-4:]),
        id=hashlib.md5(exp_root.encode()).hexdigest()[:16],
        resume="allow",
        config=config,
    )
    if logger is not None:
        logger.info(f"W&B run: {run.url}")
    return run
