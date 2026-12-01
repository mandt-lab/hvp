from copy import deepcopy
import os

import torch
import torch.distributed as dist
from hydra.utils import call
from torch.nn.parallel import DistributedDataParallel as DDP

from utils.checkpoints import ckpt_path_adm
from utils.distributed import get_logger


def build_model(cfg, wrap_in_ddp=True):
    logger = get_logger("model", cfg)
    model = call(cfg.model)
    map_location = {"cuda:0": f"cuda:{dist.get_rank()}"}
    model_ckpt = ckpt_path_adm(cfg.model.ckpt, cfg)
    logger.info(f"Loading model from {model_ckpt}..")
    model.load_state_dict(torch.load(model_ckpt, map_location=map_location))
    classifier = call(cfg.classifier)

    if getattr(cfg.classifier, "ckpt", None):
        classifier_ckpt = ckpt_path_adm(cfg.classifier.ckpt, cfg)
        logger.info(f"Loading classifier from {classifier_ckpt}..")
        classifier.load_state_dict(
            torch.load(classifier_ckpt, map_location=map_location)
        )
    if classifier is not None:
        classifier.cuda(dist.get_rank())
        if wrap_in_ddp:
            classifier = DDP(
                classifier,
                device_ids=[dist.get_rank()],
                output_device=[dist.get_rank()],
            )

    model.cuda(dist.get_rank())
    if wrap_in_ddp:
        model = DDP(
            model, device_ids=[dist.get_rank()], output_device=[dist.get_rank()]
        )
    return model, classifier


def build_diffusion(cfg):
    logger = get_logger("model", cfg)
    diffusion = call(cfg.diffusion)
    logger.info(f'Loading Diffusion Process: {type(diffusion).__name__}')
    return diffusion


def build_latent_controller_training(
    cfg, use_ema=False, wrap_in_ddp=True, load_from_ckpt=True
):
    def construct_controller():
        controller = call(cfg.latent_controller.model)

        # Check if we need to initialize from a pretrained diffusion model
        if cfg.latent_controller.model.ckpt != "":
            latent_model_ckpt = ckpt_path_adm(cfg.latent_controller.model.ckpt, cfg)
            logger.info('*****************************************************')
            logger.info(f"Initializing latent controller from {latent_model_ckpt}..")
            logger.info('*****************************************************')
            controller.load_state_dict(
                torch.load(latent_model_ckpt, map_location=map_location)
            )
        controller.cuda(dist.get_rank())
        logger.info(f'Loading Latent Controller: {type(controller).__name__}')

        ema_controller = None
        if use_ema:
            logger.info(
                f"EMA enabled on the latent controller parameters with rate: {cfg.latent_controller.train.ema_decay}"
            )
            ema_controller = deepcopy(controller).eval().requires_grad_(False)
        return controller, ema_controller

    logger = get_logger("latent_controller", cfg)
    exp_root = os.path.join(cfg.exp.root, cfg.exp.name)
    controller_ckpt = cfg.latent_controller.load_from_ckpt
    ckpt = None
    map_location = {"cuda:0": f"cuda:{dist.get_rank()}"}
    if controller_ckpt != "" and load_from_ckpt:
        if controller_ckpt == "best":
            ckpt_path = os.path.join(exp_root, "checkpoints", "training_state_best.pt")
        elif controller_ckpt == "latest":
            ckpt_path = os.path.join(
                exp_root, "checkpoints", "training_state_latest.pt"
            )
        else:
            ckpt_path = controller_ckpt

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        else:
            logger.warning(
                f"Checkpoint not found at {ckpt_path}, starting from scratch"
            )
            ckpt = None

    controller, ema_controller = construct_controller()

    # Load from checkpoint (if provided)
    if ckpt is not None:
        logger.info('*****************************************************')
        logger.info(f"Loading controller from {ckpt_path}..")
        logger.info('*****************************************************')
        controller.load_state_dict(ckpt['model_state'])
        if "ema_model_state" in ckpt and use_ema:
            ema_controller.load_state_dict(ckpt['ema_model_state'])

    if wrap_in_ddp:
        controller = DDP(
            controller, device_ids=[dist.get_rank()], output_device=[dist.get_rank()]
        )
    return controller, ema_controller


def build_latent_controller_sampling(cfg, controller=None, use_ema=False):
    def construct_controller():
        controller = call(cfg.latent_controller.model)
        controller.cuda(dist.get_rank())
        controller.eval()

        ema_controller = None
        if use_ema:
            ema_controller = deepcopy(controller).eval().requires_grad_(False)
            ema_controller.eval()
        return controller, ema_controller

    map_location = {"cuda:0": f"cuda:{dist.get_rank()}"}
    controller_ckpt = cfg.latent_controller.load_from_ckpt
    if controller_ckpt == "":
        raise ValueError("Latent controller checkpoint path is empty.")

    if controller_ckpt == "best":
        ckpt_path = os.path.join(
            cfg.exp.root, "checkpoints", "controller_state_best.pt"
        )
    elif controller_ckpt == "latest":
        ckpt_path = os.path.join(
            cfg.exp.root, "checkpoints", "controller_state_latest.pt"
        )
    else:
        ckpt_path = controller_ckpt

    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    if controller is None:
        controller, ema_controller = construct_controller()
    else:
        ema_controller = deepcopy(controller).eval().requires_grad_(False)
        ema_controller.eval()

    controller.load_state_dict(ckpt['model_state'])
    controller.eval()

    if "ema_model_state" in ckpt and use_ema:
        ema_controller.load_state_dict(ckpt['ema_model_state'])
        ema_controller.eval()

    return controller, ema_controller


def load_noise_policy(cfg, use_ema=False):
    """Load the trained Stage-1 initial-noise policy (E_phi in the paper) for sampling."""
    controller, ema_controller = build_latent_controller_sampling(cfg, use_ema=use_ema)
    noise_policy = ema_controller if use_ema else controller
    return noise_policy.eval()


def build_controller_training(cfg, use_ema=False, timestamps=None, wrap_in_ddp=True):
    def construct_controller():
        controller = call(cfg.controller.model)

        # Check if we need to initialize from a pretrained diffusion model
        if cfg.controller.model.ckpt != "":
            ctrl_model_ckpt = ckpt_path_adm(cfg.controller.model.ckpt, cfg)
            logger.info(f"Initializing controller from {ctrl_model_ckpt}..")
            controller.load_state_dict(
                torch.load(ctrl_model_ckpt, map_location=map_location)
            )
        controller.cuda(dist.get_rank())
        logger.info(f'Loading Controller: {type(controller).__name__}')

        ema_controller = None
        if use_ema:
            logger.info(
                f"EMA enabled on the controller parameters with rate: {cfg.controller.train.ema_decay}"
            )
            ema_controller = deepcopy(controller).eval().requires_grad_(False)
        return controller, ema_controller

    logger = get_logger("controller", cfg)
    exp_root = os.path.join(cfg.exp.root, cfg.exp.name)
    controller_ckpt = cfg.controller.load_from_ckpt
    ckpt = None
    map_location = {"cuda:0": f"cuda:{dist.get_rank()}"}
    if controller_ckpt != "":
        if controller_ckpt == "best":
            ckpt_path = os.path.join(exp_root, "checkpoints", "training_state_best.pt")
        elif controller_ckpt == "latest":
            ckpt_path = os.path.join(
                exp_root, "checkpoints", "training_state_latest.pt"
            )
        else:
            ckpt_path = controller_ckpt

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        else:
            logger.warning(
                f"Checkpoint not found at {ckpt_path}, starting from scratch"
            )
            ckpt = None

    ctrl_dict, ema_ctrl_dict = {}, {}

    if timestamps is None:
        logger.info(f"Building single controller for all timesteps")
        controller, ema_controller = construct_controller()

        # Load from checkpoint
        if ckpt is not None:
            logger.info(f"Loading controller from {ckpt_path}..")
            # save_checkpoint stores a ModuleDict as {"common": state}; accept both layouts
            unwrap = lambda s: s["common"] if "common" in s else s
            controller.load_state_dict(unwrap(ckpt['model_state']))
            if "ema_model_state" in ckpt and use_ema:
                ema_controller.load_state_dict(unwrap(ckpt['ema_model_state']))

        if wrap_in_ddp:
            controller = DDP(
                controller,
                device_ids=[dist.get_rank()],
                output_device=[dist.get_rank()],
            )
        ctrl_dict["common"] = controller
        ema_ctrl_dict["common"] = ema_controller
        return torch.nn.ModuleDict(ctrl_dict), torch.nn.ModuleDict(ema_ctrl_dict)

    logger.info(f"Building controller for each timestep")
    for ti in timestamps:
        controller, ema_controller = construct_controller()

        # Load from checkpoint
        map_location = {"cuda:0": f"cuda:{dist.get_rank()}"}

        if ckpt is not None:
            controller.load_state_dict(ckpt['model_state'][f"time_{ti}"])
            if "ema_model_state" in ckpt and use_ema:
                ema_controller.load_state_dict(ckpt['ema_model_state'][f"time_{ti}"])

        if wrap_in_ddp:
            controller = DDP(
                controller,
                device_ids=[dist.get_rank()],
                output_device=[dist.get_rank()],
            )
        ctrl_dict[f"time_{ti}"] = controller
        ema_ctrl_dict[f"time_{ti}"] = ema_controller
    return torch.nn.ModuleDict(ctrl_dict), torch.nn.ModuleDict(ema_ctrl_dict)


def build_controller_sampling(cfg, controller=None, use_ema=False):
    def construct_controller():
        controller = call(cfg.controller.model)
        controller.cuda(dist.get_rank())
        controller.eval()

        ema_controller = None
        if use_ema:
            ema_controller = deepcopy(controller).eval().requires_grad_(False)
            ema_controller.eval()
        return controller, ema_controller

    map_location = {"cuda:0": f"cuda:{dist.get_rank()}"}
    controller_ckpt = cfg.controller.load_from_ckpt
    if controller_ckpt != "":
        if controller_ckpt == "best":
            ckpt_path = os.path.join(
                cfg.exp.root, "checkpoints", "controller_state_best.pt"
            )
        elif controller_ckpt == "latest":
            ckpt_path = os.path.join(
                cfg.exp.root, "checkpoints", "controller_state_latest.pt"
            )
        else:
            ckpt_path = controller_ckpt
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    controller_state = ckpt['model_state']

    ctrl_dict, ema_ctrl_dict = {}, {}
    for k, _ in controller_state.items():
        # One network per key ("common", or "time_<t>" for per-timestep controllers)
        if controller is None:
            ctrl, ema_ctrl = construct_controller()
        else:
            ctrl = controller
            ema_ctrl = deepcopy(controller).eval().requires_grad_(False)
        ctrl.load_state_dict(controller_state[k])
        ctrl.eval()
        ctrl_dict[k] = ctrl
        if "ema_model_state" in ckpt and use_ema:
            ema_ctrl.load_state_dict(ckpt['ema_model_state'][k])
            ema_ctrl.eval()
            ema_ctrl_dict[k] = ema_ctrl
    return torch.nn.ModuleDict(ctrl_dict), torch.nn.ModuleDict(ema_ctrl_dict)
