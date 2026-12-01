# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved

import csv
import datetime
import glob
import os
import re
import shutil
import time

import hydra
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchmetrics
import torch_fidelity
from PIL import Image
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from algos import build_algo
from datasets import build_loader
from models import build_diffusion, build_model
from models.classifier_guidance_model import ClassifierGuidanceModel
from utils import import_modules_into_registry
from utils.degredations import get_degreadation_image
from utils.distributed import common_init, get_logger, init_processes
from utils.functions import get_timesteps, postprocess, preprocess, strfdt
from utils.save import save_result

torch.set_printoptions(sci_mode=False)


import_modules_into_registry()


# Suffixes used by save_result for the non-generated images written alongside each
# sample: the ground truth ("ori"), the degraded image ("deg") and the raw
# measurement ("y"). The measurement is typically at a different resolution than
# the sample (e.g. 64x64 for 4x super-resolution), so it must never be mixed into
# the generated set.
_NON_GENERATED_SUFFIXES = ("ori", "deg", "y")


def _find_samples_imagenet_layout(samples_root):
    """
    Find generated and original samples in ImageNet directory structure:
    samples_root/class_id/name.png (generated), name_ori.png (original),
    name_deg.png (degraded), name_y.png (measurement).
    Returns (generated_paths, original_paths) or (None, None) if nothing found.
    """
    generated_paths = []
    original_paths = []
    for dirpath, _dirnames, filenames in os.walk(samples_root):
        # Skip temporary FID directories
        if os.path.basename(dirpath) in ("gen", "orig"):
            continue
        for f in filenames:
            if not f.endswith(".png"):
                continue
            path = os.path.join(dirpath, f)
            stem = os.path.splitext(f)[0]
            if stem.endswith("_ori"):
                original_paths.append(path)
            elif not any(stem.endswith(f"_{s}") for s in _NON_GENERATED_SUFFIXES):
                generated_paths.append(path)
    return (sorted(generated_paths), sorted(original_paths)) if generated_paths and original_paths else (None, None)


def _filter_by_common_size(paths, logger, tag):
    """
    Drop images whose resolution differs from the majority resolution.

    torch_fidelity collates images into batches without resizing, so a single
    odd-sized file raises "Trying to resize storage that is not resizable" deep
    inside the DataLoader. Filtering here makes that failure explicit instead.
    """
    sizes = {}
    for p in paths:
        try:
            with Image.open(p) as im:
                sizes[p] = im.size
        except Exception as e:  # unreadable / truncated file
            logger.warning(f"Skipping unreadable {tag} sample {p}: {e}")
    if not sizes:
        return []

    counts = {}
    for size in sizes.values():
        counts[size] = counts.get(size, 0) + 1
    common_size = max(counts, key=counts.get)

    kept = [p for p in paths if sizes.get(p) == common_size]
    if len(kept) != len(paths):
        logger.warning(
            f"Dropping {len(paths) - len(kept)} {tag} sample(s) whose resolution differs "
            f"from the majority resolution {common_size[0]}x{common_size[1]}."
        )
    return kept


def compute_fid_from_samples(samples_root, logger, cfg):
    """Compute FID from generated samples using torch_fidelity."""
    # Check if FID computation is enabled
    if not hasattr(cfg.exp, "compute_fid") or not cfg.exp.compute_fid:
        return None
    
    # Resolve path: support structure .../run_name/samples (ImageNet-style)
    if not os.path.exists(samples_root):
        parent = os.path.dirname(samples_root)
        samples_sub = os.path.join(parent, "samples")
        if os.path.isdir(samples_sub):
            samples_root = samples_sub
            logger.info(f"Using samples subdirectory: {samples_root}")
        else:
            logger.warning(f"Samples directory {samples_root} does not exist. Skipping FID computation.")
            return None
    elif os.path.isdir(samples_root):
        # If given path is run dir (e.g. .../run_name), use .../run_name/samples for ImageNet layout
        if os.path.basename(samples_root) != "samples":
            samples_sub = os.path.join(samples_root, "samples")
            if os.path.isdir(samples_sub):
                samples_root = samples_sub
                logger.info(f"Using samples subdirectory: {samples_root}")

    logger.info("Computing FID from generated samples...")

    # Try flat layout first (FFHQ-style: sample_<idx>.png for generated,
    # sample_{ori,deg,y}_<idx>.png for the ground truth / degraded / measurement)
    generated_pattern = os.path.join(samples_root, "sample_*.png")
    generated_paths = sorted(glob.glob(generated_pattern))
    original_pattern = os.path.join(samples_root, "sample_ori_*.png")
    original_paths = sorted(glob.glob(original_pattern))
    filtered_generated_paths = [
        p for p in generated_paths
        if re.fullmatch(r"sample_\d+\.png", os.path.basename(p))
    ]

    # If flat layout insufficient, try ImageNet layout (class_id/name.png, name_ori.png)
    if not filtered_generated_paths or not original_paths:
        gen_imp, orig_imp = _find_samples_imagenet_layout(samples_root)
        if gen_imp is not None and orig_imp is not None:
            filtered_generated_paths = gen_imp
            original_paths = orig_imp
            logger.info("Using ImageNet directory layout (class subdirs).")
        else:
            if not filtered_generated_paths:
                logger.warning(f"No generated samples found in {samples_root}")
                return None
            if not original_paths:
                logger.warning(f"No original samples found in {samples_root}")
                return None

    logger.info(f"Found {len(filtered_generated_paths)} generated samples")
    logger.info(f"Found {len(original_paths)} original samples")

    # Guard against mixed resolutions, which torch_fidelity cannot collate.
    filtered_generated_paths = _filter_by_common_size(filtered_generated_paths, logger, "generated")
    original_paths = _filter_by_common_size(original_paths, logger, "original")
    if not filtered_generated_paths or not original_paths:
        logger.warning("No usable samples left after resolution filtering. Skipping FID computation.")
        return None

    # Create temporary directories in the same directory as samples_root
    generated_temp_dir = os.path.join(samples_root, "gen")
    original_temp_dir = os.path.join(samples_root, "orig")

    os.makedirs(generated_temp_dir, exist_ok=True)
    os.makedirs(original_temp_dir, exist_ok=True)

    logger.info("Copying samples to temporary directories...")

    # Copy generated samples (use indexed names for consistency and to avoid collisions in ImageNet layout)
    n_gen = 0
    for i, src_path in enumerate(filtered_generated_paths):
        ext = os.path.splitext(src_path)[1]
        dst_path = os.path.join(generated_temp_dir, f"sample_{i}{ext}")
        shutil.copy2(src_path, dst_path)
        n_gen += 1

    # Copy original samples (indexed; torch_fidelity only needs two dirs of images)
    for i, src_path in enumerate(original_paths):
        ext = os.path.splitext(src_path)[1]
        dst_path = os.path.join(original_temp_dir, f"sample_ori_{i}{ext}")
        shutil.copy2(src_path, dst_path)
    
    logger.info(f"Copied {n_gen} generated samples to {generated_temp_dir}")
    logger.info(f"Copied {len(original_paths)} original samples to {original_temp_dir}")
    
    # Compute FID using torch_fidelity
    use_cuda = torch.cuda.is_available()
    
    logger.info("Computing FID...")
    logger.info(f"Using CUDA: {use_cuda}")
    
    try:
        # Use directory paths directly with torch_fidelity
        metrics = torch_fidelity.calculate_metrics(
            input1=generated_temp_dir,
            input2=original_temp_dir,
            cuda=use_cuda,
            fid=True,
            verbose=False,
            samples_find_deep=True,
        )
        
        fid_value = metrics.get('frechet_inception_distance')
        
        if fid_value is not None:
            logger.info(f"FID: {fid_value:.4f}")
        else:
            logger.warning("FID computation completed but no FID value was returned.")
            logger.info(f"Available metrics: {list(metrics.keys())}")
        
        return fid_value
        
    except Exception as e:
        logger.error(f"Error computing FID: {e}")
        return None
    finally:
        # Clean up temporary directories
        logger.info("Cleaning up temporary directories...")
        try:
            if os.path.exists(generated_temp_dir):
                shutil.rmtree(generated_temp_dir)
                logger.info(f"Deleted temporary directory: {generated_temp_dir}")
            if os.path.exists(original_temp_dir):
                shutil.rmtree(original_temp_dir)
                logger.info(f"Deleted temporary directory: {original_temp_dir}")
        except Exception as e:
            logger.warning(f"Failed to delete temporary directories: {e}")


def main(cfg):
    print("cfg.exp.seed", cfg.exp.seed)
    common_init(dist.get_rank(), seed=cfg.exp.seed)
    torch.cuda.set_device(dist.get_rank())

    # Setup
    logger = get_logger(name="main", cfg=cfg)
    logger.info(f"Experiment name is {cfg.exp.name}")
    exp_root = cfg.exp.root
    samples_root = cfg.exp.samples_root
    exp_name = cfg.exp.name
    res_file_path = os.path.join(exp_root, samples_root, cfg.exp.res_file_name)
    date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    cfg_snapshot_path = os.path.join(exp_root, samples_root, f"{date}.yaml")
    samples_root = os.path.join(exp_root, samples_root, exp_name)
    dataset_name = cfg.dataset.name
    if dist.get_rank() == 0:
        if cfg.exp.overwrite:
            if os.path.exists(samples_root):
                shutil.rmtree(samples_root)
            os.makedirs(samples_root)
        else:
            if not os.path.exists(samples_root):
                os.makedirs(samples_root)
        if cfg.exp.use_wandb:
            import wandb

            wandb.init(
                entity=cfg.exp.wandb_entity,
                project=cfg.exp.wandb_project,
                name=cfg.exp.name,
                config=dict(cfg),
            )

    logger.info(f"cfg is: {cfg}")
    # Build dataset
    loader = build_loader(cfg)
    logger.info(f"Dataset size is {len(loader.dataset)}")

    # Build model
    model, classifier = build_model(cfg)
    model.eval()
    if classifier is not None:
        classifier.eval()
    diffusion = build_diffusion(cfg)
    cg_model = ClassifierGuidanceModel(model, classifier, diffusion, cfg)

    # Build sampler
    algo = build_algo(cg_model, cfg)

    if cfg.algo.is_conditional:
        H = algo.H

    # Sampling time statistics (only benchmark algo.sample)
    total_sample_time = 0.0
    total_sample_count = 0

    # Set up metrics
    psnr = torchmetrics.image.PeakSignalNoiseRatio(data_range=2.0)
    lpips = torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity()
    ssim = torchmetrics.image.StructuralSimilarityIndexMeasure()
    ms_ssim = torchmetrics.image.MultiScaleStructuralSimilarityIndexMeasure()

    start_time = time.time()
    for it, (x, y, info) in enumerate(loader):
        if cfg.exp.smoke_test > 0 and it >= cfg.exp.smoke_test:
            break

        x, y = x.cuda(), y.cuda()

        # Preprocess
        x = preprocess(x)

        # Timestep discretization
        ts = get_timesteps(cfg)

        kwargs = info
        kwargs["dist"] = dist
        kwargs["use_wandb"] = cfg.exp.use_wandb
        kwargs["logger"] = logger

        if cfg.algo.is_conditional:
            idx = info["index"]
            if "inp" in cfg.deg.name or "in2" in cfg.deg.name:
                H.set_indices(idx)

            # Degradation without noise: y = H.H(x)
            y_clean = H.H(x)

            # Add measurement noise and pass to the sampler
            y_0 = y_clean + torch.randn_like(y_clean) * cfg.exp.sigma_y * 2
            kwargs["y_0"] = y_0

        # Sample
        sample_start_time = time.time()
        if cfg.exp.save_evolution:
            xt_s, _, xt_vis, _, mu_fft_abs_s, mu_fft_ang_s = algo.sample(
                x, y, ts, **kwargs
            )

        else:
            xt_s, _ = algo.sample(x, y, ts, **kwargs)
        sample_elapsed = time.time() - sample_start_time
        batch_size = x.size(0)
        total_sample_time += sample_elapsed
        total_sample_count += batch_size
        # Per-batch sampling benchmark (time per sample in this batch, algo.sample only)
        logger.info(
            f"Iter {it}: sampling time per sample (algo.sample only): {sample_elapsed / batch_size:.6f} seconds"
        )

        # Update metrics
        isnan = torch.isnan(xt_s[0])

        if not (torch.sum(isnan) > 0):
            if isinstance(xt_s, list):
                xt_pred = xt_s[0].float().cpu()
            else:
                xt_pred = xt_s.float().cpu()
            x_target = x.float().cpu()

            psnr.update(xt_pred, x_target)
            lpips.update(
                torch.clip(xt_pred, -1.0, 1.0), torch.clip(x_target, -1.0, 1.0)
            )
            ssim.update(xt_pred, x_target)
            ms_ssim.update(xt_pred, x_target)

        # Dont save if nan was generated
        if not (torch.sum(isnan) > 0):
            if isinstance(xt_s, list):
                xo = postprocess(xt_s[0]).cpu()
            else:
                xo = postprocess(xt_s).cpu()

            save_result(dataset_name, xo, y, info, samples_root, "")

        else:
            logger.info(f"NaN generated at iteration {it}")

        if (cfg.algo.is_conditional) and cfg.exp.save_deg:
            # Save pseudo-inverse degradation image
            xo = postprocess(get_degreadation_image(y_0, H, cfg))
            save_result(dataset_name, xo, y, info, samples_root, "deg")

            # Additionally save the degradation y = H.H(x) (noise-free)
            y_img = postprocess(y_clean)
            # H outputs flattened observations (Batch, DataDim); reshape to (N, C, h, w) for saving
            if y_img.dim() == 2:
                c = cfg.dataset.channels
                n, d = y_img.shape
                y_dim = int((d // c) ** 0.5)
                y_img = y_img.reshape(n, c, y_dim, y_dim)
            save_result(dataset_name, y_img, y, info, samples_root, "y")

        if cfg.exp.save_ori:
            xo = postprocess(x)
            save_result(dataset_name, xo, y, info, samples_root, "ori")

        if it % cfg.exp.logfreq == 0 or cfg.exp.smoke_test > 0 or it < 10:
            now = time.time() - start_time
            now_in_hours = strfdt(datetime.timedelta(seconds=now))
            future = (len(loader) - it - 1) / (it + 1) * now
            future_in_hours = strfdt(datetime.timedelta(seconds=future))
            logger.info(
                f"Iter {it}: {now_in_hours} has passed, expect to finish in {future_in_hours}"
            )

    # Report sampling benchmark (time per sample, only algo.sample)
    if total_sample_count > 0:
        avg_sample_time = total_sample_time / total_sample_count
        logger.info(
            f"Average sampling time per sample (algo.sample only): {avg_sample_time:.6f} seconds"
        )

    # Log metrics
    if len(loader) > 0 and (cfg.algo.is_conditional):
        res_dict = {
            "EXP_NAME": exp_name,
            "PSNR": f"{psnr.compute().item():.5f}",
            "LPIPS": f"{lpips.compute().item():.5f}",
            "SSIM": f"{ssim.compute().item():.5f}",
            "MS_SSIM": f"{ms_ssim.compute().item():.5f}",
        }
        logger.info(res_dict)

        # Sync and dump results to a file
        dist.barrier()

        if dist.get_rank() == 0:
            fields = ["EXP_NAME", "PSNR", "LPIPS", "SSIM", "MS_SSIM"]
            with open(res_file_path, "a") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fields)
                writer.writerow(res_dict)

    logger.info("Done.")
    now = time.time() - start_time
    now_in_hours = strfdt(datetime.timedelta(seconds=now))
    logger.info(f"Total time: {now_in_hours}")

    # Compute FID on generated samples (only on rank 0)
    fid_value = None
    if dist.get_rank() == 0:
        fid_value = compute_fid_from_samples(samples_root, logger, cfg)
        
        # Add FID to results if computed
        if fid_value is not None:
            # Update results file with FID
            fields = ["EXP_NAME", "PSNR", "LPIPS", "SSIM", "MS_SSIM", "FID"]
            rows = []
            file_exists = os.path.exists(res_file_path) and os.path.getsize(res_file_path) > 0
            
            if file_exists:
                try:
                    with open(res_file_path, "r") as csvfile:
                        reader = csv.DictReader(csvfile)
                        # Only keep rows that have the expected structure
                        for row in reader:
                            # Filter row to only include expected fields, and ensure all fields exist
                            filtered_row = {}
                            for field in fields:
                                filtered_row[field] = row.get(field, "")
                            # Only add if EXP_NAME exists (to avoid adding malformed rows)
                            if filtered_row.get("EXP_NAME"):
                                rows.append(filtered_row)
                except Exception as e:
                    logger.warning(f"Error reading existing results file: {e}. Starting fresh.")
                    rows = []
            
            # Update last row or create new one
            if rows and rows[-1].get("EXP_NAME") == exp_name:
                rows[-1]["FID"] = f"{fid_value:.4f}"
            else:
                # Create new row with available metrics
                new_row = {
                    "EXP_NAME": exp_name,
                    "PSNR": f"{psnr.compute().item():.5f}" if len(loader) > 0 and (cfg.algo.is_conditional) else "",
                    "LPIPS": f"{lpips.compute().item():.5f}" if len(loader) > 0 and (cfg.algo.is_conditional) else "",
                    "SSIM": f"{ssim.compute().item():.5f}" if len(loader) > 0 and (cfg.algo.is_conditional) else "",
                    "MS_SSIM": f"{ms_ssim.compute().item():.5f}" if len(loader) > 0 and (cfg.algo.is_conditional) else "",
                    "FID": f"{fid_value:.4f}",
                }
                rows.append(new_row)
            
            # Write updated results
            try:
                with open(res_file_path, "w") as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fields)
                    writer.writeheader()
                    # Only write rows that have all expected fields
                    for row in rows:
                        # Ensure row has all fields
                        complete_row = {field: row.get(field, "") for field in fields}
                        writer.writerow(complete_row)
                logger.info(f"Added FID to results: {fid_value:.4f}")
            except Exception as e:
                logger.error(f"Error writing results file: {e}")

    if dist.get_rank() == 0:
        if cfg.exp.use_wandb:
            wandb.finish()


@hydra.main(version_base="1.2", config_path="_configs", config_name="default")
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
