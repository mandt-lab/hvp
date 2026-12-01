import os

import hydra
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision.utils as tvu
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from train_scripts.util import (
    count_parameters,
    initialize,
    save_checkpoint,
)

from datasets import build_loader
from models import build_model, build_latent_controller_training, build_diffusion
from models.classifier_guidance_model import ClassifierGuidanceModel
from utils.degredations import build_degredation_model
from utils.distributed import common_init, get_logger, init_processes
from utils.functions import build_optimizer, get_timesteps, preprocess


def main(cfg):
    print("cfg.exp.seed", cfg.exp.seed)
    common_init(dist.get_rank(), seed=cfg.exp.seed)
    torch.cuda.set_device(dist.get_rank())
    wandb_run = None

    ######################## Setup ########################
    logger = get_logger(name="main", cfg=cfg)
    logger.info(f"Experiment name is {cfg.exp.name}")
    exp_root = os.path.join(cfg.exp.root, cfg.exp.name)

    # Setup wandb and checkpoint directory
    if dist.get_rank() == 0:
        if cfg.exp.use_wandb:
            import wandb

            wandb_run = wandb.init(
                entity=cfg.exp.wandb_entity,
                project=cfg.exp.wandb_project,
                name=cfg.exp.name,
                config=dict(cfg),
            )

        ckpt_path = os.path.join(exp_root, "checkpoints")
        os.makedirs(ckpt_path, exist_ok=True)

        # Create debug directory for saving x0_pred images
        debug_path = os.path.join(exp_root, "debug_images")
        os.makedirs(debug_path, exist_ok=True)

    logger.info(f"cfg is: {cfg}")

    ######################## Dataloader Setup ########################
    loader = build_loader(cfg)
    loader_iter = iter(loader)
    H = build_degredation_model(cfg)
    logger.info(f"Dataset size is {len(loader.dataset)}")

    ######################## Diffusion Model Setup ########################
    model, classifier = build_model(cfg)
    model.eval()

    if classifier is not None:
        classifier.eval()
    diffusion = build_diffusion(cfg)
    ts = get_timesteps(cfg)
    ss = [-1] + list(ts[:-1])

    cg_model = ClassifierGuidanceModel(model, classifier, diffusion, cfg)

    ######################## Latent Controller Setup ########################
    # Latent controller is a single controller for all timesteps
    latent_ctrl, ema_latent_ctrl = build_latent_controller_training(
        cfg,
        use_ema=cfg.latent_controller.train.use_ema,
    )

    ####################### Optimizer Setup ########################
    latent_controller_params = count_parameters(latent_ctrl)
    latent_optimizer = build_optimizer(cfg, latent_ctrl)

    if dist.get_rank() == 0:
        if cfg.exp.use_wandb and wandb_run is not None:
            wandb_run.summary["controller_params_millions"] = latent_controller_params

    logger.info(f'Number of denoiser parameters: {count_parameters(model):.2f}M')
    logger.info(f'Number of controller parameters: {latent_controller_params:.2f}M')

    ######################## Checkpoint Loading ########################
    init_step = 0
    best_terminal_cost = float('inf')
    ckpt = None

    # First, try to load the best terminal cost from the best checkpoint if it exists
    best_ckpt_path = os.path.join(exp_root, "checkpoints", "training_state_best.pt")
    if os.path.exists(best_ckpt_path):
        try:
            best_ckpt = torch.load(best_ckpt_path, weights_only=False)
            if 'metadata' in best_ckpt and 'term_loss' in best_ckpt['metadata']:
                best_terminal_cost = best_ckpt['metadata']['term_loss']
                logger.info(f"Loaded best terminal cost: {best_terminal_cost}")
            # Clear checkpoint from memory
            del best_ckpt
        except Exception as e:
            logger.warning(f"Could not load best checkpoint for terminal cost: {e}")

    if cfg.latent_controller.load_from_ckpt != "":
        if cfg.latent_controller.load_from_ckpt == "best":
            load_ckpt_path = os.path.join(
                exp_root, "checkpoints", "training_state_best.pt"
            )
            logger.info(f"Resuming training from best checkpoint")
        elif cfg.latent_controller.load_from_ckpt == "latest":
            load_ckpt_path = os.path.join(
                exp_root, "checkpoints", "training_state_latest.pt"
            )
            logger.info(f"Resuming training from latest checkpoint")
        else:
            load_ckpt_path = cfg.latent_controller.load_from_ckpt
            logger.info(
                f"Resuming training from custom checkpoint: {cfg.latent_controller.load_from_ckpt}"
            )

        if os.path.exists(load_ckpt_path):
            ckpt = torch.load(load_ckpt_path, weights_only=False)
        else:
            logger.warning(
                f"Checkpoint not found at {load_ckpt_path}, starting from scratch"
            )
            ckpt = None

    if ckpt is not None:
        # Load optimizer state
        if 'optimizer_state' in ckpt:
            optimizer_state = ckpt['optimizer_state']
            latent_optimizer.load_state_dict(optimizer_state)
            # Clear optimizer state from memory
            del optimizer_state

        # Load step
        if 'step' in ckpt:
            init_step = ckpt.get('step', 0)
        logger.info(f"Resuming training from step {init_step}")

        # Clear checkpoint from memory and free CUDA cache
        del ckpt
        torch.cuda.empty_cache()

    ######################## Controller Training ########################
    for step_id in range(init_step, cfg.latent_controller.train.num_train_steps):
        # Sample a batch of degraded images and their pseudoinverses
        try:
            x0, label, info = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            x0, label, info = next(loader_iter)

        x0, label = x0.cuda(), label.cuda()

        b = x0.shape[0]
        device = x0.device

        x0 = preprocess(x0)

        idx = info["index"]
        if "inp" in cfg.deg.name or "in2" in cfg.deg.name:
            H.set_indices(idx)
        y = H.H(x0)
        y = y + torch.randn_like(y) * cfg.latent_controller.train.sigma_y * 2

        # Sample a batch of random latents (can be initialized from the pseudoinverse)
        xt = initialize(
            cfg.latent_controller.train.init_scheme, cfg, H, diffusion, x0, y, ts
        )
        assert (
            xt.shape == x0.shape
        ), f"Initialization shape mismatch: {xt.shape} != {x0.shape}"

        pseudoinv = H.H_pinv(y).view(*x0.size()).detach()

        # Resize pseudoinverse to match xt size (should already match, but ensure)
        condition_y = pseudoinv

        # Get the starting timestep (typically the last timestep in the schedule)
        t_start = torch.ones(b).to(device).long() * ts[-1]

        # Predict initial state using latent controller
        # We pass None to the label explicitly as the models are unconditional
        residual = latent_ctrl(
            torch.cat([xt, condition_y], dim=1), t_start.float(), y=None
        )
        assert (
            residual.shape == xt.shape
        ), f"Residual shape mismatch: {residual.shape} != {xt.shape}"
        xt = xt + residual

        # DDIM sampling loop
        count = 0
        for _, (ti, si) in enumerate(zip(reversed(ts), reversed(ss))):
            if count > cfg.latent_controller.train.cutoff_steps:
                break

            n = xt.size(0)
            t = torch.ones(n).to(xt.device).long() * ti
            s = torch.ones(n).to(xt.device).long() * si
            alpha_t = cg_model.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = cg_model.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * cfg.algo.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()
            et = cg_model.model(xt, t, None)[:, :3]
            x0_pred = cg_model.diffusion.predict_x_from_eps(xt, et, t)
            xt = alpha_s.sqrt() * x0_pred + c1 * torch.randn_like(xt) + c2 * et
            count += 1

        # Compute loss
        c_terminal = ((y - H.H(x0_pred)) ** 2).view(b, -1).sum(dim=1)

        # Configify this parameter later
        w_control = cfg.latent_controller.train.w_control
        c_control = ((residual) ** 2).view(b, -1).sum(dim=1)

        # backprop
        c_t = (
            cfg.latent_controller.train.w_terminal * c_terminal + w_control * c_control
        )
        latent_optimizer.zero_grad()
        c_t.sum().backward()
        latent_optimizer.step()

        # Clear gradients and intermediate tensors
        torch.cuda.empty_cache()

        # EMA step (if using EMA)
        if cfg.latent_controller.train.use_ema:
            ema_rate = cfg.latent_controller.train.ema_decay
            with torch.no_grad():
                for p_ema, p_net in zip(
                    ema_latent_ctrl.parameters(), latent_ctrl.parameters()
                ):
                    p_ema.copy_(p_net.detach().lerp(p_ema, ema_rate))

        # Save x0_pred for debugging (only on rank 0 and periodically)
        if dist.get_rank() == 0 and step_id % 50 == 0:
            # Clamp to valid image range and save
            with torch.no_grad():
                x0_pred_clamped = torch.clamp(x0_pred, -1.0, 1.0)
                debug_image_path = os.path.join(
                    exp_root, "debug_images", f"x0_pred_step_{step_id}_ti_{ti}.png"
                )
                tvu.save_image(
                    x0_pred_clamped,
                    debug_image_path,
                    nrow=min(4, b),
                    normalize=True,
                    value_range=(-1, 1),
                )

                # Save pseudoinverse
                pinv = torch.clamp(pseudoinv, -1.0, 1.0)
                debug_pinv_path = os.path.join(
                    exp_root, "debug_images", f"pinv_step_{step_id}_ti_{ti}.png"
                )
                tvu.save_image(
                    pinv,
                    debug_pinv_path,
                    nrow=min(4, b),
                    normalize=True,
                    value_range=(-1, 1),
                )
            logger.info(
                f"Saved debug image to {debug_image_path} and {debug_pinv_path}"
            )
            # Clean up debug tensors
            del x0_pred_clamped, pinv

        ############################# Logging and Checkpointing ############################
        if dist.get_rank() == 0 and step_id % cfg.latent_controller.train.log_freq == 0:
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step_id,
                        "loss": c_t.mean().item(),
                        "term_loss": c_terminal.mean().item(),
                        "control_loss": c_control.mean().item(),
                    }
                )
            logger.info(
                f"Step: {step_id} Loss: {c_t.mean().item()} Terminal Loss: {c_terminal.mean().item()} Control Loss: {c_control.mean().item()}"
            )

            # Periodic memory cleanup
            if step_id % (cfg.latent_controller.train.log_freq * 10) == 0:
                torch.cuda.empty_cache()

        if (
            dist.get_rank() == 0
            and step_id % cfg.latent_controller.train.save_freq == 0
        ):
            # Clear cache before checkpoint saving to free memory
            torch.cuda.empty_cache()

            # Save training state
            training_state_path = os.path.join(
                ckpt_path, f"training_state_step_{step_id}.pt"
            )
            model_state_path = os.path.join(
                ckpt_path, f"controller_state_step_{step_id}.pt"
            )
            metadata = {
                'config': cfg,
                'term_loss': c_terminal.mean().item(),
                'control_loss': c_control.mean().item(),
            }

            save_checkpoint(
                training_state_path,
                latent_ctrl,
                ema_latent_ctrl,
                latent_optimizer,
                step_id,
                metadata=metadata,
            )
            save_checkpoint(
                model_state_path, latent_ctrl, ema_latent_ctrl, metadata=metadata
            )

            # Clear cache after checkpoint saving
            torch.cuda.empty_cache()

        # Save latest checkpoint (save more frequently than the regular checkpoints)
        if (
            dist.get_rank() == 0
            and step_id % max(1, cfg.latent_controller.train.save_freq // 5) == 0
        ):
            # Clear cache before checkpoint saving to free memory
            torch.cuda.empty_cache()

            latest_training_state_path = os.path.join(
                ckpt_path, "training_state_latest.pt"
            )
            latest_model_state_path = os.path.join(
                ckpt_path, "controller_state_latest.pt"
            )
            metadata = {
                'config': cfg,
                'term_loss': c_terminal.mean().item(),
                'control_loss': c_control.mean().item(),
            }

            save_checkpoint(
                latest_training_state_path,
                latent_ctrl,
                ema_latent_ctrl,
                latent_optimizer,
                step_id,
                metadata=metadata,
            )
            save_checkpoint(
                latest_model_state_path, latent_ctrl, ema_latent_ctrl, metadata=metadata
            )

            # Clear cache after checkpoint saving
            torch.cuda.empty_cache()

        # Save best checkpoint based on terminal cost
        if dist.get_rank() == 0:
            if c_terminal.mean().item() < best_terminal_cost:
                training_state_path = os.path.join(ckpt_path, f"training_state_best.pt")
                model_state_path = os.path.join(ckpt_path, f"controller_state_best.pt")

                metadata = {
                    'config': cfg,
                    'term_loss': c_terminal.mean().item(),
                    'control_loss': c_control.mean().item(),
                }
                save_checkpoint(
                    training_state_path,
                    latent_ctrl,
                    ema_latent_ctrl,
                    latent_optimizer,
                    step_id,
                    metadata=metadata,
                )
                save_checkpoint(
                    model_state_path, latent_ctrl, ema_latent_ctrl, metadata=metadata
                )
                best_terminal_cost = c_terminal.mean().item()

    # Save final latest checkpoint at the end of training
    if dist.get_rank() == 0:
        final_latest_training_state_path = os.path.join(
            ckpt_path, "training_state_latest.pt"
        )
        final_latest_model_state_path = os.path.join(
            ckpt_path, "controller_state_latest.pt"
        )
        final_step = cfg.latent_controller.train.num_train_steps - 1
        final_metadata = {
            'config': cfg,
            'term_loss': c_terminal.mean().item(),
            'control_loss': c_control.mean().item(),
        }
        save_checkpoint(
            final_latest_training_state_path,
            latent_ctrl,
            ema_latent_ctrl,
            latent_optimizer,
            final_step,
            metadata=final_metadata,
        )
        save_checkpoint(
            final_latest_model_state_path,
            latent_ctrl,
            ema_latent_ctrl,
            metadata=final_metadata,
        )
        logger.info(f"Final latest checkpoint saved at step {final_step}")

    if wandb_run is not None:
        wandb_run.finish()


@hydra.main(version_base="1.2", config_path="../../../_configs", config_name="default")
def main_dist(cfg: DictConfig):
    cwd = HydraConfig.get().runtime.output_dir

    if cfg.dist.num_processes_per_node < 0:
        size = torch.cuda.device_count()
        cfg.dist.num_processes_per_node = size
    else:
        size = cfg.dist.num_processes_per_node
    if size > 1:
        num_proc_node = cfg.dist.num_proc_node
        num_process_per_node = cfg.dist.num_processes_per_node
        world_size = num_proc_node * num_process_per_node
        mp.spawn(
            init_processes,
            args=(world_size, main, cfg, cwd),
            nprocs=world_size,
            join=True,
        )
    else:
        init_processes(0, size, main, cfg, cwd)


if __name__ == "__main__":
    main_dist()
