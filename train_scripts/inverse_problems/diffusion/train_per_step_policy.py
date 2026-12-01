import os

import hydra
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

import torchvision.utils as tvu
from datasets import build_loader
from models import (
    build_controller_training,
    build_diffusion,
    build_model,
    load_noise_policy,
)
from models.classifier_guidance_model import ClassifierGuidanceModel
from train_scripts.util import (
    DDIM,
    apply_noise_policy,
    count_parameters,
    generate_controls,
    get_control_weight,
    get_score_weight,
    initialize,
    save_checkpoint,
    get_timesteps_for_ut_guidance,
)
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
    H = build_degredation_model(cfg, mode=cfg.exp.deg_mode)
    logger.info(f"Dataset size is {len(loader.dataset)}")

    ######################## Diffusion Model Setup ########################
    model, classifier = build_model(cfg)
    model.eval()

    # We freeze denoiser parameters
    # for param in model.parameters():
    #     param.requires_grad = False

    if classifier is not None:
        classifier.eval()
    diffusion = build_diffusion(cfg)
    ts = get_timesteps(cfg)
    ut_ts = get_timesteps_for_ut_guidance(cfg, ts)
    ss = [-1] + list(ts[:-1])

    cg_model = ClassifierGuidanceModel(model, classifier, diffusion, cfg)

    ######################## Controller Setup ########################
    ctrl_dict, ema_ctrl_dict = build_controller_training(
        cfg,
        use_ema=cfg.controller.train.use_ema,
        timestamps=ut_ts if cfg.controller.train.per_t else None,
    )

    ####################### Optimizer Setup ########################
    controller_params = count_parameters(ctrl_dict)
    optimizer_dict = {}

    if cfg.controller.train.per_t:
        for ti in ut_ts:
            optimizer_dict[f"time_{ti}"] = build_optimizer(cfg, ctrl_dict[f"time_{ti}"])
    else:
        optimizer_dict["common"] = build_optimizer(cfg, ctrl_dict["common"])

    if dist.get_rank() == 0:
        if cfg.exp.use_wandb and wandb_run is not None:
            wandb_run.summary["controller_params_millions"] = controller_params

    logger.info(f'Number of denoiser parameters: {count_parameters(model):.2f}M')
    logger.info(f'Number of controller parameters: {controller_params:.2f}M')

    ######################## Latent Policy Setup (for initialization) ########################
    latent_controller = None
    use_latent_policy_init = getattr(
        cfg.controller.train, 'use_latent_policy_init', False
    )
    if use_latent_policy_init:
        latent_controller = load_noise_policy(
            cfg, use_ema=cfg.controller.train.latent_policy_use_ema
        )
        logger.info(
            f"Loaded latent policy from {cfg.latent_controller.load_from_ckpt} for initialization"
        )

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

    if cfg.controller.load_from_ckpt != "":
        if cfg.controller.load_from_ckpt == "best":
            ckpt_path = os.path.join(exp_root, "checkpoints", "training_state_best.pt")
            logger.info(f"Resuming training from best checkpoint")
        elif cfg.controller.load_from_ckpt == "latest":
            ckpt_path = os.path.join(
                exp_root, "checkpoints", "training_state_latest.pt"
            )
            logger.info(f"Resuming training from latest checkpoint")
        else:
            ckpt_path = cfg.controller.load_from_ckpt
            logger.info(
                f"Resuming training from custom checkpoint: {cfg.controller.load_from_ckpt}"
            )

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, weights_only=False)
        else:
            logger.warning(
                f"Checkpoint not found at {ckpt_path}, starting from scratch"
            )
            ckpt = None

    if ckpt is not None:
        # Load optimizer state
        if 'optimizer_state' in ckpt:
            optimizer_state = ckpt['optimizer_state']
            for k in optimizer_dict.keys():
                optimizer_dict[k].load_state_dict(optimizer_state[k])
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
    for step_id in range(init_step, cfg.controller.train.num_train_steps):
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
        y = y + torch.randn_like(y) * cfg.controller.train.sigma_y * 2

        # Sample a batch of random latents (can be initialized from the pseudoinverse)
        xt = initialize(cfg.controller.train.init_scheme, cfg, H, diffusion, x0, y, ts)
        assert (
            xt.shape == x0.shape
        ), f"Initialization shape mismatch: {xt.shape} != {x0.shape}"

        # Get pseudoinverse as condition
        pseudoinv = H.H_pinv(y).view(*x0.size()).detach()
        condition_y = pseudoinv

        # Optionally initialize from pretrained latent policy
        if use_latent_policy_init and latent_controller is not None:
            with torch.no_grad():
                xt = apply_noise_policy(cfg, latent_controller, xt, condition_y, ts[-1])

        # DDIM Sampling loop (TODO: Abstract this sampling logic from the training loop)
        sampler_fn = DDIM(cg_model, cfg)

        loss_ = 0.0
        term_loss_ = 0.0
        score_loss_ = 0.0
        control_loss_ = 0.0
        prev_ut = torch.zeros_like(xt)
        for ti, si in zip(reversed(ts), reversed(ss)):
            apply_ut_guidance = (
                (ti in ut_ts)
                if cfg.controller.train.ut_guidance_location != "all"
                else True
            )

            # Apply simple DDIM update if not applying ut guidance
            if not apply_ut_guidance:
                with torch.no_grad():
                    xt = sampler_fn.step(xt, label, ti, si)
                continue

            # Inject controls in the remaining guidance steps
            t = torch.ones(b).to(device).long() * ti
            s = torch.ones(b).to(device).long() * si

            # Get the controller for this timestep
            if cfg.controller.train.per_t:
                controller, ema_controller = (
                    ctrl_dict[f"time_{ti}"],
                    ema_ctrl_dict[f"time_{ti}"],
                )
                optimizer = optimizer_dict[f"time_{ti}"]
            else:
                controller, ema_controller = (
                    ctrl_dict["common"],
                    ema_ctrl_dict["common"],
                )
                optimizer = optimizer_dict["common"]

            controller.train()
            ema_controller.eval()

            # Generate controls
            condition = None
            if cfg.controller.train.condition_y:
                condition = H.H_pinv(y).view(*xt.size())

            if cfg.controller.train.condition_u:
                condition_u = prev_ut.view(*xt.size())
                condition = torch.cat([condition, condition_u], dim=1)

            ut, _, _ = generate_controls(
                cfg, controller, xt, t, s, condition=condition, sampler_fn=sampler_fn
            )

            assert (
                ut.shape == xt.shape
            ), f"Control shape mismatch: {ut.shape} != {xt.shape}"

            # Guided state vector
            cxt = xt + cfg.controller.train.gamma * ut

            # Score loss (TODO: Currently passing `None` for the label, modify if needed)
            w_score = get_score_weight(cfg, diffusion, t, s)
            et = cg_model(xt, label, t, scale=1.0).detach()
            et_control = cg_model(cxt, label, t, scale=1.0)
            c_score = ((et - et_control) ** 2).view(b, -1).sum(dim=1)

            # Control loss
            w_control = get_control_weight(cfg, diffusion, t, s)
            c_control = (ut**2).view(b, -1).sum(dim=1)

            # Terminal loss (with the Tweedies estimate)
            x0_pred = diffusion.predict_x_from_eps(cxt, et_control, t)
            w_terminal = cfg.controller.train.w_terminal
            c_terminal = ((y - H.H(x0_pred)) ** 2).view(b, -1).sum(dim=1)

            # Backprop
            c_policy = 0.0  # NOTE: Ignore the policy loss for now
            c_t = (
                w_score * c_score
                + w_control * c_control
                + w_terminal * c_terminal
                + c_policy
            )
            optimizer.zero_grad()
            c_t.sum().backward()

            # Clip gradients (during training we get exploding gradients sometimes)
            if cfg.controller.train.clip_grad:
                torch.nn.utils.clip_grad_norm_(
                    controller.parameters(), cfg.controller.train.max_grad_norm
                )

            optimizer.step()
            loss_ += c_t.mean().item()
            term_loss_ += c_terminal.mean().item()
            score_loss_ += c_score.mean().item()
            control_loss_ += c_control.mean().item()

            # Clear gradients and intermediate tensors
            torch.cuda.empty_cache()

            # EMA step (if using EMA)
            if cfg.controller.train.use_ema:
                ema_rate = cfg.controller.train.ema_decay
                with torch.no_grad():
                    for p_ema, p_net in zip(
                        ema_controller.parameters(), controller.parameters()
                    ):
                        p_ema.copy_(p_net.detach().lerp(p_ema, ema_rate))

            # Sample the next state (DDIM update)
            # NOTE: Gradients are not propagated through this step to prevent backpropagation through the sampling process
            with torch.no_grad():
                # Since the controller params were updated, we generate fresh controls before DDIM update
                ut, _, _ = generate_controls(
                    cfg,
                    controller,
                    xt,
                    t,
                    s,
                    condition=condition,
                    sampler_fn=sampler_fn,
                )
                xt, _ = sampler_fn.step(xt + ut, label, ti, si)

                prev_ut = ut

        # Save x0_pred for debugging (only on rank 0 and periodically)
        if dist.get_rank() == 0 and step_id % 10 == 0:
            # Clamp to valid image range and save
            with torch.no_grad():
                x0_pred_clamped = torch.clamp(x0_pred, -1.0, 1.0)
                debug_image_path = os.path.join(
                    exp_root, "debug_images", f"x0_pred_step_{step_id}.png"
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
        if dist.get_rank() == 0 and step_id % cfg.controller.train.log_freq == 0:
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step_id,
                        "loss": loss_,
                        "term_loss": term_loss_,
                        "score_loss": score_loss_,
                        "control_loss": control_loss_,
                    }
                )
            logger.info(
                f"Step: {step_id} Loss: {loss_} Terminal Loss: {term_loss_} Score Loss: {score_loss_} Control Loss: {control_loss_}"
            )

            # Periodic memory cleanup
            if step_id % (cfg.controller.train.log_freq * 10) == 0:
                torch.cuda.empty_cache()

        if dist.get_rank() == 0 and step_id % cfg.controller.train.save_freq == 0:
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
                'term_loss': term_loss_,
                'score_loss': score_loss_,
                'control_loss': control_loss_,
            }

            save_checkpoint(
                training_state_path,
                ctrl_dict,
                ema_ctrl_dict,
                optimizer_dict,
                step_id,
                metadata=metadata,
            )
            save_checkpoint(
                model_state_path, ctrl_dict, ema_ctrl_dict, metadata=metadata
            )

            # Clear cache after checkpoint saving
            torch.cuda.empty_cache()

        # Save latest checkpoint (save more frequently than the regular checkpoints)
        if (
            dist.get_rank() == 0
            and step_id % max(1, cfg.controller.train.save_freq // 5) == 0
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
                'term_loss': term_loss_,
                'score_loss': score_loss_,
                'control_loss': control_loss_,
            }

            save_checkpoint(
                latest_training_state_path,
                ctrl_dict,
                ema_ctrl_dict,
                optimizer_dict,
                step_id,
                metadata=metadata,
            )
            save_checkpoint(
                latest_model_state_path, ctrl_dict, ema_ctrl_dict, metadata=metadata
            )

            # Clear cache after checkpoint saving
            torch.cuda.empty_cache()

        # Save best checkpoint based on terminal cost
        if dist.get_rank() == 0:
            if term_loss_ < best_terminal_cost:
                # Clear cache before checkpoint saving to free memory
                torch.cuda.empty_cache()

                training_state_path = os.path.join(ckpt_path, f"training_state_best.pt")
                model_state_path = os.path.join(ckpt_path, f"controller_state_best.pt")

                metadata = {
                    'config': cfg,
                    'term_loss': term_loss_,
                    'score_loss': score_loss_,
                    'control_loss': control_loss_,
                }
                save_checkpoint(
                    training_state_path,
                    ctrl_dict,
                    ema_ctrl_dict,
                    optimizer_dict,
                    step_id,
                    metadata=metadata,
                )
                save_checkpoint(
                    model_state_path, ctrl_dict, ema_ctrl_dict, metadata=metadata
                )
                best_terminal_cost = term_loss_

                # Clear cache after checkpoint saving
                torch.cuda.empty_cache()

    # Save final latest checkpoint at the end of training
    if dist.get_rank() == 0:
        # Clear cache before final checkpoint saving to free memory
        torch.cuda.empty_cache()

        final_latest_training_state_path = os.path.join(
            ckpt_path, "training_state_latest.pt"
        )
        final_latest_model_state_path = os.path.join(
            ckpt_path, "controller_state_latest.pt"
        )
        final_step = cfg.controller.train.num_train_steps - 1
        final_metadata = {
            'config': cfg,
            'term_loss': term_loss_,
            'score_loss': score_loss_,
            'control_loss': control_loss_,
        }
        save_checkpoint(
            final_latest_training_state_path,
            ctrl_dict,
            ema_ctrl_dict,
            optimizer_dict,
            final_step,
            metadata=final_metadata,
        )
        save_checkpoint(
            final_latest_model_state_path,
            ctrl_dict,
            ema_ctrl_dict,
            metadata=final_metadata,
        )
        logger.info(f"Final latest checkpoint saved at step {final_step}")

        # Clear cache after final checkpoint saving
        torch.cuda.empty_cache()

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
