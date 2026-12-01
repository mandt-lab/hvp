"""
Train a single per-step policy amortized over several degredation tasks.

The multi-task variant of `train_per_step_policy.py`. One controller is conditioned
on a degredation task embedding, so a single network produces the controls for every
task (e.g. SR4 and SR8) and the task is selected at sampling time with `algo.task_id`.

Tasks come from a `-` separated `deg.name` (e.g. `deg.name=bicubic4-bicubic8`), which
expands to one operator per task; task ids follow that order. The controller needs
`controller.model.num_tasks` set to the number of tasks. One task is drawn per
training step and applied to the whole batch.

Differences from the single task script:
  * `build_task_degredations` returns a list of operators instead of one
  * a task id is drawn per step and passed to the policy as a task embedding
  * costs can be averaged rather than summed (`controller.train.mean_losses`) so
    tasks with a wider measurement space do not dominate
  * per task terminal losses are logged, and the best checkpoint is chosen on a
    smoothed average across tasks rather than whichever task a step happened to draw

The single degredation script is left untouched; use it for single task runs.
"""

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
from utils.degredations import build_task_degredation_models
from utils.distributed import common_init, get_logger, init_processes
from utils.functions import build_optimizer, get_timesteps, preprocess


def build_task_degredations(cfg):
    """
    Build the set of degredation operators the policy is amortized over.

    Tasks are the `-` separated entries of `deg.name` (e.g. `deg.name=sr4-sr8`),
    each built at the full input resolution since they are alternatives rather than
    a cascade.

    Returns a `(H_list, task_names)` pair. Single task runs return lists of
    length one so that the rest of the training loop has a single code path.
    """
    H_list = build_task_degredation_models(cfg)
    task_names = str(cfg.deg.name).split("-")

    if len(task_names) != len(H_list):
        task_names = [f"task_{k}" for k in range(len(H_list))]
    return H_list, task_names


def sample_task_id(num_tasks, device):
    """
    Draw the degredation task for this training step.

    A single task is drawn per step and applied to the whole batch, so the policy
    sees a different task from step to step and is told which one through its task
    embedding. Ranks are seeded differently, so under DDP the gradients averaged in
    a step generally span several tasks.
    """
    if num_tasks == 1:
        # Do not touch the RNG stream so single task runs are unaffected
        return 0
    return int(torch.randint(num_tasks, (1,), device=device).item())


def unwrap_module(module):
    """Strip the DDP wrapper (if any) to reach the underlying controller."""
    return module.module if hasattr(module, "module") else module


def reduce_cost(sq_err, mean_losses):
    """
    Reduce a squared error tensor to one cost per batch element.

    Summing makes a cost scale with the dimension it is measured over, which puts
    the three terms on very different scales (the terminal cost lives in the
    measurement space, the score and control costs in image space) and, across
    tasks, lets a wider measurement dominate. Averaging puts them all on a common
    per element scale. Summing is kept as the default so existing runs, and the
    `w_*` weights tuned for them, are unaffected.
    """
    sq_err = sq_err.view(sq_err.shape[0], -1)
    return sq_err.mean(dim=1) if mean_losses else sq_err.sum(dim=1)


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
    logger.info(f"Dataset size is {len(loader.dataset)}")

    ######################## Degredation Task Setup ########################
    H_list, task_names = build_task_degredations(cfg)
    num_tasks = len(H_list)
    logger.info(f"Training the policy over {num_tasks} task(s): {task_names}")

    # Average every cost over its own dimension rather than summing, so the score,
    # control and terminal terms share a per element scale and no task with a wider
    # measurement space dominates. This changes the relative weighting of the terms,
    # so the `w_*` weights need retuning against a summed run.
    mean_losses = cfg.controller.train.mean_losses
    if mean_losses:
        logger.info(
            "Averaging the score, control and terminal costs over their dimensions. "
            "The w_* weights are on a different scale than in summed runs."
        )
    elif num_tasks > 1:
        logger.warning(
            f"Training {num_tasks} tasks with summed costs: tasks whose measurement "
            f"space is wider will dominate the shared policy. Consider "
            f"controller.train.mean_losses=True."
        )

    # Terminal weight per task. Tasks generally want different weights: how hard a
    # measurement constraint is to satisfy varies with the operator, so a single
    # value is a compromise. `w_terminal_per_task` is a list in `deg.name` order;
    # left unset every task falls back to the scalar `w_terminal`, which keeps single
    # task runs and existing configs behaving exactly as before.
    w_terminal_per_task = cfg.controller.train.get("w_terminal_per_task", None)
    if w_terminal_per_task is None:
        w_terminal_list = [float(cfg.controller.train.w_terminal)] * num_tasks
    else:
        w_terminal_list = [float(w) for w in w_terminal_per_task]
        if len(w_terminal_list) != num_tasks:
            raise ValueError(
                f"controller.train.w_terminal_per_task has {len(w_terminal_list)} "
                f"entries but there are {num_tasks} tasks ({task_names}). Give one "
                f"weight per task, in deg.name order."
            )
        if any(w < 0 for w in w_terminal_list):
            raise ValueError(
                f"controller.train.w_terminal_per_task must be non-negative, got "
                f"{w_terminal_list}."
            )
        logger.info(
            f"Per task terminal weights: {dict(zip(task_names, w_terminal_list))}"
        )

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

    # The task embedding is its own pathway, enabled only by
    # `controller.model.num_tasks`. Left unset (the default) the controller is built
    # without it and training behaves exactly as a single degradation run.
    ctrl_num_tasks = getattr(
        unwrap_module(next(iter(ctrl_dict.values()))), "num_tasks", None
    )
    use_task_embedding = ctrl_num_tasks is not None
    if num_tasks > 1 and not use_task_embedding:
        raise ValueError(
            f"Requested {num_tasks} degredation tasks ({task_names}) but the controller "
            f"has no task embedding. Set controller.model.num_tasks={num_tasks}."
        )
    if use_task_embedding and ctrl_num_tasks < num_tasks:
        raise ValueError(
            f"Controller task embedding holds {ctrl_num_tasks} entries but "
            f"{num_tasks} tasks were requested. Set "
            f"controller.model.num_tasks={num_tasks}."
        )
    if use_task_embedding:
        logger.info(
            f"Task conditioned controller: embedding table of size {ctrl_num_tasks}, "
            f"task ids {dict(enumerate(task_names))}"
        )

    ####################### Optimizer Setup ########################
    controller_params = count_parameters(ctrl_dict)
    optimizer_dict = {}

    # Take the optimizer settings from the controller's own block. `build_optimizer`
    # defaults to the latent controller's block, which is only right for the latent
    # policy scripts and would make `controller.train.optimizer.*` a no-op here.
    optim_config = cfg.controller.train.optimizer

    if cfg.controller.train.per_t:
        for ti in ut_ts:
            optimizer_dict[f"time_{ti}"] = build_optimizer(
                cfg, ctrl_dict[f"time_{ti}"], optim_config=optim_config
            )
    else:
        optimizer_dict["common"] = build_optimizer(
            cfg, ctrl_dict["common"], optim_config=optim_config
        )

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
        if num_tasks > 1:
            logger.warning(
                "Latent policy initialization is task agnostic: the same pretrained "
                f"latent policy will initialize all {num_tasks} tasks."
            )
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

    # A step trains whichever task it drew, so raw per step terminal costs are not
    # comparable across steps: picking the minimum would just single out the
    # intrinsically easiest task. Each task therefore keeps a smoothed estimate of
    # its own terminal cost and the best checkpoint is chosen on their mean, which
    # only becomes finite once every task has been seen. Single task runs keep
    # using the raw per step cost, exactly as before.
    task_term_ema = [None] * num_tasks
    selection_ema_decay = 0.9

    # First, try to load the best terminal cost from the best checkpoint if it exists
    best_ckpt_path = os.path.join(exp_root, "checkpoints", "training_state_best.pt")
    if os.path.exists(best_ckpt_path):
        try:
            best_ckpt = torch.load(best_ckpt_path, weights_only=False)
            if 'metadata' in best_ckpt and 'selection_cost' in best_ckpt['metadata']:
                best_terminal_cost = best_ckpt['metadata']['selection_cost']
                logger.info(f"Loaded best selection cost: {best_terminal_cost}")
            elif 'metadata' in best_ckpt and 'term_loss' in best_ckpt['metadata']:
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

        # Draw one degredation task for this step and apply it to the whole batch.
        # The task index is handed to the policy through its task embedding, so a
        # single network learns the controls for every task.
        task_id = sample_task_id(num_tasks, device)
        H = H_list[task_id]
        ctrl_task_ids = (
            torch.full((b,), task_id, dtype=torch.long, device=device)
            if use_task_embedding
            else None
        )

        idx = info["index"]
        if "inp" in task_names[task_id] or "in2" in task_names[task_id]:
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
                    # `step` returns (x_s, x0_pred); only the state is carried on
                    xt, _ = sampler_fn.step(xt, label, ti, si)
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
                condition = pseudoinv.view(*xt.size())

            if cfg.controller.train.condition_u:
                condition_u = prev_ut.view(*xt.size())
                condition = torch.cat([condition, condition_u], dim=1)

            ut, _, _ = generate_controls(
                cfg,
                controller,
                xt,
                t,
                s,
                condition=condition,
                sampler_fn=sampler_fn,
                task_ids=ctrl_task_ids,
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
            c_score = reduce_cost((et - et_control) ** 2, mean_losses)

            # Control loss
            w_control = get_control_weight(cfg, diffusion, t, s)
            c_control = reduce_cost(ut**2, mean_losses)

            # Terminal loss (with the Tweedies estimate), weighted by the terminal
            # weight of the task this step drew
            x0_pred = diffusion.predict_x_from_eps(cxt, et_control, t)
            w_terminal = w_terminal_list[task_id]
            c_terminal = reduce_cost((y - H.H(x0_pred)) ** 2, mean_losses)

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
                    task_ids=ctrl_task_ids,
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
            costs = {
                "loss": loss_,
                "term_loss": term_loss_,
                "score_loss": score_loss_,
                "control_loss": control_loss_,
            }

            # A step trains a single task, so the per task series are sparse: each
            # step contributes a point only to the task it drew. Wandb renders these
            # as separate lines, so `term_loss/bicubic4` and `term_loss/hdr` can be
            # compared directly.
            per_task_log = (
                {f"{k}/{task_names[task_id]}": v for k, v in costs.items()}
                if num_tasks > 1
                else {}
            )
            if num_tasks > 1:
                per_task_log["task_id"] = task_id

            if wandb_run is not None:
                wandb_run.log({"step": step_id, **costs, **per_task_log})

            task_str = f" Task: {task_names[task_id]}" if num_tasks > 1 else ""
            logger.info(
                f"Step: {step_id}{task_str} Loss: {loss_} Terminal Loss: {term_loss_} Score Loss: {score_loss_} Control Loss: {control_loss_}"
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
                'task_names': task_names,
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
                'task_names': task_names,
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

        # Save best checkpoint based on terminal cost. Multi-task runs compare the
        # mean of the per task smoothed costs instead of this step's raw cost, so
        # that the choice reflects the policy across every task rather than the one
        # task this step happened to draw.
        if num_tasks > 1:
            prev_ema = task_term_ema[task_id]
            task_term_ema[task_id] = (
                term_loss_
                if prev_ema is None
                else selection_ema_decay * prev_ema
                + (1 - selection_ema_decay) * term_loss_
            )
            selection_cost = (
                sum(task_term_ema) / num_tasks
                if all(v is not None for v in task_term_ema)
                else float('inf')
            )
        else:
            selection_cost = term_loss_

        if dist.get_rank() == 0:
            if selection_cost < best_terminal_cost:
                # Clear cache before checkpoint saving to free memory
                torch.cuda.empty_cache()

                training_state_path = os.path.join(ckpt_path, f"training_state_best.pt")
                model_state_path = os.path.join(ckpt_path, f"controller_state_best.pt")

                metadata = {
                    'config': cfg,
                    'term_loss': term_loss_,
                    'selection_cost': selection_cost,
                    'score_loss': score_loss_,
                    'control_loss': control_loss_,
                    'task_names': task_names,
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
                best_terminal_cost = selection_cost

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
            'task_names': task_names,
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
