"""Train a DEFT h-transform for an inverse problem.

DEFT (Denker et al., 2024, https://arxiv.org/abs/2406.01781), ported from the
official implementation (https://github.com/alexdenker/DEFT, `htransform/losses.py`
and `algos/deft.py`). The pretrained denoiser is frozen; a small network h_phi
learns the correction eps_base + h_phi by epsilon matching on (x_0, y) pairs:

    t ~ U{0, ..., t_max - 1},  x_t = sqrt(alpha_t) x_0 + sqrt(1 - alpha_t) z,
    loss = E || z - (eps_base(x_t, t) + h_phi([x_t, x0hat, ..., -A^T(A x0hat - y)], t)) ||^2.

Adaptations to this benchmark: t_max defaults to exp.t_end, the range the AHVP
sampling schedule visits (DEFT trains on all 1000 steps), and the measurements
carry exp.sigma_y noise (multiplied by 2 for [-1, 1] images, as in main.py).

Hydra config: `algo=deft` (network under algo.htransform, training under algo.train).
"""

import os
from copy import deepcopy

import hydra
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP

from algos.deft import build_deft_htransform
from datasets import build_loader
from models import build_diffusion, build_model
from models.classifier_guidance_model import ClassifierGuidanceModel
from models.deft_htransform import deft_eps
from train_scripts.util import count_parameters, init_wandb_run, save_checkpoint
from utils.degredations import build_degredation_model
from utils.distributed import common_init, get_logger, init_processes
from utils.functions import build_optimizer, preprocess


def main(cfg):
    common_init(dist.get_rank(), seed=cfg.exp.seed)
    torch.cuda.set_device(dist.get_rank())
    rank = dist.get_rank()
    device = torch.device(f"cuda:{rank}")
    logger = get_logger(name="main", cfg=cfg)
    exp_root = os.path.join(cfg.exp.root, cfg.exp.name)
    ckpt_dir = os.path.join(exp_root, "checkpoints")
    wandb_run = None
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        if cfg.exp.use_wandb:
            wandb_run = init_wandb_run(cfg, exp_root, logger)
    logger.info(f"cfg is: {cfg}")
    train = cfg.algo.train

    ######################## Data, operator, frozen base model ########################
    loader = build_loader(cfg)
    loader_iter = iter(loader)
    H = build_degredation_model(cfg)
    logger.info(f"Dataset size is {len(loader.dataset)}")

    model, classifier = build_model(cfg, wrap_in_ddp=False)
    n_base = count_parameters(model)  # counts trainable params, so before freezing
    model.eval().requires_grad_(False)
    diffusion = build_diffusion(cfg)
    cg_model = ClassifierGuidanceModel(model, classifier, diffusion, cfg)
    t_max = train.t_max if train.t_max is not None else int(cfg.exp.t_end)
    logger.info(f"Training h-transform on t in [0, {t_max})")

    ######################## h-transform network ########################
    htransform = build_deft_htransform(cfg, device)
    ema = deepcopy(htransform).eval().requires_grad_(False)
    optimizer = build_optimizer(cfg, htransform, optim_config=train.optimizer)
    logger.info(f"Base model parameters: {n_base:.2f}M")
    logger.info(
        f"h-transform parameters: {count_parameters(htransform):.2f}M "
        f"({count_parameters(htransform) / n_base:.1%} of the base)"
    )

    init_step = 0
    spec = train.load_from_ckpt
    if spec:
        path = {
            "latest": os.path.join(ckpt_dir, "training_state_latest.pt"),
            "best": os.path.join(ckpt_dir, "training_state_best.pt"),
        }.get(spec, spec)
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=device, weights_only=False)
            htransform.load_state_dict(ckpt["model_state"])
            ema.load_state_dict(ckpt["ema_model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            init_step = ckpt.get("step", -1) + 1
            del ckpt
            logger.info(f"Resumed from {path} at step {init_step}")
        else:
            logger.info(f"No checkpoint at {path}, starting from scratch")
    htransform_ddp = DDP(htransform, device_ids=[rank], output_device=rank)

    def save(path, step, metrics, with_optimizer):
        save_checkpoint(
            path,
            htransform_ddp,
            ema,
            optimizer if with_optimizer else None,
            step,
            metadata={"config": cfg, **metrics},
        )

    ######################## Training ########################
    latest_freq = max(1, train.save_freq // 5)
    base_lr = train.optimizer.lr
    metrics = {}
    for step_id in range(init_step, train.num_train_steps):
        try:
            x0, label, info = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            x0, label, info = next(loader_iter)
        x0, label = preprocess(x0.cuda()), label.cuda()
        b = x0.shape[0]
        if "inp" in cfg.deg.name or "in2" in cfg.deg.name:
            H.set_indices(info["index"])
        y_0 = H.H(x0)
        y_0 = y_0 + torch.randn_like(y_0) * cfg.exp.sigma_y * 2

        t = torch.randint(0, t_max, (b,), device=device).long()
        alpha_t = diffusion.alpha(t).view(-1, 1, 1, 1)
        z = torch.randn_like(x0)
        xt = alpha_t.sqrt() * x0 + (1 - alpha_t).sqrt() * z

        eps, _, _ = deft_eps(cg_model, htransform_ddp, H, cfg.deg.name, xt, t, y_0, label)
        loss = ((z - eps) ** 2).view(b, -1).sum(dim=1).mean()

        if train.lr_annealing:
            for group in optimizer.param_groups:
                group["lr"] = base_lr * (1 - step_id / train.num_train_steps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if train.clip_grad:
            torch.nn.utils.clip_grad_norm_(htransform.parameters(), train.max_grad_norm)
        optimizer.step()

        # EMA as in DEFT (ema_pytorch): copy until ema_start, then update every ema_every steps
        with torch.no_grad():
            if step_id < train.ema_start:
                for p_ema, p in zip(ema.parameters(), htransform.parameters()):
                    p_ema.copy_(p)
            elif step_id % train.ema_every == 0:
                for p_ema, p in zip(ema.parameters(), htransform.parameters()):
                    p_ema.copy_(p.detach().lerp(p_ema, train.ema_decay))

        metrics = {"loss": loss.item(), "lr": optimizer.param_groups[0]["lr"]}
        if rank == 0 and step_id % train.log_freq == 0:
            scale = htransform.get_time_scaling(torch.tensor([0.0, t_max / 2, t_max - 1], device=device))
            logger.info(
                f"Step: {step_id} Loss: {metrics['loss']:.4f} lr: {metrics['lr']:.2e} "
                f"grad scale(t=0,mid,max): {[round(v, 5) for v in scale.tolist()]}"
            )
            if wandb_run is not None:
                wandb_run.log({"step": step_id, **metrics})
        if rank == 0 and step_id % train.save_freq == 0:
            save(os.path.join(ckpt_dir, f"controller_state_step_{step_id}.pt"), step_id, metrics, False)
        if rank == 0 and step_id % latest_freq == 0:
            save(os.path.join(ckpt_dir, "training_state_latest.pt"), step_id, metrics, True)
            save(os.path.join(ckpt_dir, "controller_state_latest.pt"), step_id, metrics, False)

    if rank == 0 and init_step < train.num_train_steps:
        last = train.num_train_steps - 1
        save(os.path.join(ckpt_dir, "training_state_latest.pt"), last, metrics, True)
        save(os.path.join(ckpt_dir, "controller_state_latest.pt"), last, metrics, False)
        logger.info(f"Finished training at step {last}")
    if rank == 0:
        # Marker read by the launcher: evaluate only fully trained h-transforms
        with open(os.path.join(ckpt_dir, "DONE"), "w") as f:
            f.write(f"{train.num_train_steps}\n")
    if wandb_run is not None:
        wandb_run.finish()


@hydra.main(version_base="1.2", config_path="../../../_configs", config_name="default")
def main_dist(cfg: DictConfig):
    cwd = HydraConfig.get().runtime.output_dir
    if cfg.dist.num_processes_per_node < 0:
        cfg.dist.num_processes_per_node = torch.cuda.device_count()
    size = cfg.dist.num_processes_per_node
    if size > 1:
        world_size = cfg.dist.num_proc_node * size
        mp.spawn(init_processes, args=(world_size, main, cfg, cwd), nprocs=world_size, join=True)
    else:
        init_processes(0, size, main, cfg, cwd)


if __name__ == "__main__":
    main_dist()
