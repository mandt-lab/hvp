"""Train an Adjoint Matching control for an inverse problem.

Adjoint Matching (Domingo-Enrich et al., ICLR 2025, https://arxiv.org/abs/2409.08861),
following Algorithm 2 (App. E.4, DDIM/DDPM) with the practical choices of App. G,
adapted to amortise over measurements y. The pretrained denoiser is frozen and
a control network adds a correction to its noise prediction,

    eps_ft(x_t, t, y) = eps_base(x_t, t) + delta_psi([x_t, A^+ y], t),

with delta_psi zero at initialisation (the DiT's final layer is zero-initialised).

Each iteration
  1. rolls out trajectories with the current control (no gradients), using DDPM
     transitions (eta = algo.train.eta = 1, the memoryless schedule AM needs)
     on the same 8-step schedule and guided initialisation as AHVP;
  2. solves the lean adjoint backward from a_K = grad g(x_0), with the terminal
     cost g(x) = w_terminal * ||y - A(x)||^2 = -r(x), via a_t = J_mu(x_t)^T a_s,
     where mu is the *base* transition mean (no control terms);
  3. regresses delta_psi(x_t) onto -(c1^2 / kappa) * a_s at every stochastic step,
     with a_s the adjoint at the step's output and weight kappa^2 / c1^2 (the DDPM
     form of App. E.4, see `adjoint_matching_target`), optionally clipping each
     term at LCT. The final step is noiseless; the control is zero there.

Hydra config: `algo=adjoint_matching` for the AM settings, the `controller` group
for the network, optimizer, EMA and step counts, `exp.sigma_y` for the
measurement noise (multiplied by 2 for [-1, 1] images, as in main.py).
"""

import os
from contextlib import nullcontext

import hydra
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from algos.adjoint_matching import (
    adjoint_matching_target,
    adjoint_offset,
    control_input,
    is_controlled_step,
    transition_mean,
)
from datasets import build_loader
from models import build_controller_training, build_diffusion, build_model
from models.classifier_guidance_model import ClassifierGuidanceModel
from train_scripts.util import count_parameters, init_wandb_run, initialize, save_checkpoint
from utils.degredations import build_degredation_model
from utils.distributed import common_init, get_logger, init_processes
from utils.functions import build_optimizer, get_timesteps, preprocess


def terminal_cost(H, x0, y_0, w_terminal):
    """g(x) = w_terminal * ||y - A(x)||^2, per sample."""
    b = x0.shape[0]
    return w_terminal * ((y_0 - H.H(x0)) ** 2).view(b, -1).sum(dim=1)


def main(cfg):
    common_init(dist.get_rank(), seed=cfg.exp.seed)
    torch.cuda.set_device(dist.get_rank())
    rank = dist.get_rank()
    logger = get_logger(name="main", cfg=cfg)
    exp_root = os.path.join(cfg.exp.root, cfg.exp.name)
    ckpt_dir = os.path.join(exp_root, "checkpoints")
    wandb_run = None
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        if cfg.exp.use_wandb:
            wandb_run = init_wandb_run(cfg, exp_root, logger)
    logger.info(f"cfg is: {cfg}")

    am = cfg.algo.train
    train = cfg.controller.train

    ######################## Data, operator, frozen base model ########################
    loader = build_loader(cfg)
    H = build_degredation_model(cfg)
    logger.info(f"Dataset size is {len(loader.dataset)}")

    # The base model is frozen and only differentiated w.r.t. its input, so it is
    # not wrapped in DDP (that would expect parameter gradients every backward).
    model, classifier = build_model(cfg, wrap_in_ddp=False)
    n_base = count_parameters(model)  # counts trainable params, so before freezing
    model.eval().requires_grad_(False)
    diffusion = build_diffusion(cfg)
    cg_model = ClassifierGuidanceModel(model, classifier, diffusion, cfg)
    ts = get_timesteps(cfg)
    ss = [-1] + list(ts[:-1])
    form = cfg.algo.get("target_form", "euler")
    logger.info(f"Adjoint Matching target form: {form}")
    if am.eta <= 0:
        raise ValueError("Adjoint Matching needs stochastic (memoryless) rollouts: algo.train.eta > 0")
    logger.info(f"Sampling schedule (t): {list(reversed(ts))}")

    ######################## Control network ########################
    if cfg.controller.model.in_channels != 6:
        raise ValueError("The AM control takes [x_t, A^+ y]: set controller.model.in_channels=6")
    ctrl_dict, ema_dict = build_controller_training(cfg, use_ema=train.use_ema)
    controller, ema_controller = ctrl_dict["common"], ema_dict["common"]
    optimizer = build_optimizer(cfg, controller, optim_config=train.optimizer)
    logger.info(f"Base model parameters: {n_base:.2f}M")
    logger.info(f"Control parameters: {count_parameters(controller):.2f}M")

    # Resume optimizer state and step (the weights were loaded by the builder)
    init_step = 0
    spec = cfg.controller.load_from_ckpt
    if spec:
        path = {
            "latest": os.path.join(ckpt_dir, "training_state_latest.pt"),
            "best": os.path.join(ckpt_dir, "training_state_best.pt"),
        }.get(spec, spec)
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=f"cuda:{rank}", weights_only=False)
            optimizer.load_state_dict(ckpt["optimizer_state"]["common"])
            init_step = ckpt.get("step", -1) + 1
            del ckpt
            logger.info(f"Resumed from {path} at step {init_step}")
        else:
            logger.info(f"No checkpoint at {path}, starting from scratch")

    def save(path, step, metrics, with_optimizer):
        save_checkpoint(
            path,
            ctrl_dict,
            ema_dict if train.use_ema else None,
            {"common": optimizer} if with_optimizer else None,
            step,
            metadata={"config": cfg, **metrics},
        )

    ######################## Training ########################
    # Fresh randomness after a resume, so a chained link does not replay the
    # batches and rollout noise of the first link.
    if init_step > 0:
        torch.manual_seed(cfg.exp.seed + rank + 1_000_003 * init_step)
    epoch = init_step  # any value distinct across links; reshuffled every epoch
    loader.sampler.set_epoch(epoch)
    loader_iter = iter(loader)

    def next_batch():
        nonlocal loader_iter, epoch
        while True:
            try:
                batch = next(loader_iter)
            except StopIteration:
                epoch += 1
                loader.sampler.set_epoch(epoch)
                loader_iter = iter(loader)
                continue
            if batch[0].shape[0] == cfg.loader.batch_size:  # skip the short last batch
                return batch

    latest_freq = max(1, train.save_freq // 5)
    metrics = {}
    for step_id in range(init_step, train.num_train_steps):
        x0, label, info = next_batch()
        x0, label = preprocess(x0.cuda()), label.cuda()
        b, device = x0.shape[0], x0.device
        if "inp" in cfg.deg.name or "in2" in cfg.deg.name:
            H.set_indices(info["index"])
        y_0 = H.H(x0)
        y_0 = y_0 + torch.randn_like(y_0) * cfg.exp.sigma_y * 2
        condition = H.H_pinv(y_0).view(*x0.shape).detach()

        # 1) Rollout with the current control (stop-gradient)
        states = []
        with torch.no_grad():
            xt = initialize(am.init_scheme, cfg, H, diffusion, x0, y_0, ts)
            for ti, si in zip(reversed(ts), reversed(ss)):
                t = torch.full((b,), ti, device=device, dtype=torch.long)
                s = torch.full((b,), si, device=device, dtype=torch.long)
                states.append((t, s, xt))
                eps = cg_model(xt, label, t)
                if is_controlled_step(si, form):
                    eps = eps + controller(control_input(xt, condition), t, None)
                mean, _, c1 = transition_mean(diffusion, xt, eps, t, s, am.eta)
                xt = mean + c1 * torch.randn_like(xt)
            x_final = xt  # the last step (to alpha_s = 1) is noiseless

        # 2) Lean adjoint, backward in time through the base transition mean.
        # adj_at[j] is the adjoint at x_j (x_K = x_final); step k maps x_k -> x_{k+1}
        # and is regressed onto adj_at[k + offset].
        with torch.enable_grad():
            xf = x_final.detach().requires_grad_(True)
            cost = terminal_cost(H, xf, y_0, am.w_terminal)
            (adj,) = torch.autograd.grad(cost.sum(), xf)
        num_steps, offset = len(states), adjoint_offset(form)
        adj_at = [None] * (num_steps + 1)
        adj_at[num_steps] = adj
        for k in reversed(range(offset, num_steps)):  # adj_at[offset..K] are needed
            t, s, x_k = states[k]
            with torch.enable_grad():
                x = x_k.detach().requires_grad_(True)
                mean, _, _ = transition_mean(diffusion, x, cg_model(x, label, t), t, s, am.eta)
                # The VJP is linear in the adjoint, so propagate a unit-RMS copy and rescale:
                # a large adjoint (large w_terminal) otherwise overflows in the backward pass
                # of an fp16 base model (the ImageNet ADM) and turns the adjoint into NaN.
                rms = adj.flatten(1).pow(2).mean(1).sqrt().clamp_min(1e-12)
                rms = rms.view(-1, *([1] * (adj.dim() - 1)))
                (adj,) = torch.autograd.grad(mean, x, grad_outputs=adj / rms)
                adj = adj * rms
            adj_at[k] = adj.detach()

        # 3) Adjoint Matching regression on the stochastic steps, one backward per
        # step; gradients accumulate locally and are all-reduced on the last one.
        trained = [k for k, (t, s, _) in enumerate(states) if is_controlled_step(int(s[0]), form)]
        controller.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total, n_clipped = 0.0, 0
        for i, k in enumerate(trained):
            t, s, x_k = states[k]
            weight, scale = adjoint_matching_target(diffusion, t, s, am.eta, form)
            sync = i == len(trained) - 1
            with nullcontext() if sync else controller.no_sync():
                delta = controller(control_input(x_k, condition), t, None)
                term = weight * ((delta - scale * adj_at[k + offset]) ** 2).view(b, -1).sum(dim=1)
                if am.lct is not None:
                    n_clipped += int((term > am.lct).sum())
                    term = term.clamp(max=am.lct)
                loss_k = term.mean()
                loss_k.backward()
            loss_total += loss_k.item()

        if train.clip_grad:
            torch.nn.utils.clip_grad_norm_(controller.parameters(), train.max_grad_norm)
        optimizer.step()

        if train.use_ema:
            with torch.no_grad():
                for p_ema, p in zip(ema_controller.parameters(), controller.parameters()):
                    p_ema.copy_(p.detach().lerp(p_ema, train.ema_decay))

        ######################## Logging and checkpoints ########################
        metrics = {
            "loss": loss_total,
            "term_loss": cost.mean().item(),
            "adjoint_norm_t0": adj_at[1].view(b, -1).norm(dim=1).mean().item(),
            "clipped_terms": n_clipped,
        }
        if rank == 0 and step_id % train.log_freq == 0:
            logger.info(
                f"Step: {step_id} Loss: {metrics['loss']:.4f} "
                f"Terminal cost: {metrics['term_loss']:.4f} "
                f"|a_T|: {metrics['adjoint_norm_t0']:.3f} clipped: {n_clipped}"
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
        # Marker read by the launcher: evaluate only fully trained controls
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
