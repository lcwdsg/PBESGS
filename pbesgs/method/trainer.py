"""Compress a pretrained SH3 model with a fixed Gaussian budget."""

import csv
import gc
import importlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pbesgs import cameras, common, plyio, recovery
from pbesgs import run_utils as ru

from . import representation as native
from .recovery import initialize_compact_model, options, update_geometry_rates
from .selection import select_ids

ROOT = Path(__file__).resolve().parents[2]


def activate():
    upstream = ROOT / "third_party" / "MaskGaussian"
    if not (upstream / "scene/gaussian_model.py").is_file():
        raise FileNotFoundError("See README.md for the pinned MaskGaussian checkout")
    sys.path.insert(0, str(upstream))
    spec = importlib.util.spec_from_file_location(
        "_pbesgs_maskgaussian_model", upstream / "scene/gaussian_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loss = importlib.import_module("utils.loss_utils")
    masked = importlib.import_module("mask_diff_gaussian_rasterization")
    return module.GaussianModel, loss, masked


def create_model(attrs, cls, spatial_scale):
    model = native.new_model(attrs, cls)
    model.spatial_lr_scale = spatial_scale
    model._mask_score = torch.nn.Parameter(
        torch.tensor([10.0, 1.0], device="cuda").repeat(len(attrs["xyz"]), 1)
    )
    model.training_setup(options())
    return model


def render_mask(cam, model, masked, white=False, mask=None):
    settings = masked.GaussianRasterizationSettings(
        image_height=cam.height,
        image_width=cam.width,
        tanfovx=math.tan(cam.fov_x * 0.5),
        tanfovy=math.tan(cam.fov_y * 0.5),
        bg=torch.full((3,), float(white), device="cuda"),
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        sh_degree=3,
        campos=cam.camera_center,
        prefiltered=False,
        debug=False,
    )
    raster = masked.GaussianRasterizer(raster_settings=settings)
    if mask is None:
        mask = model.get_mask
    image, radii = raster(
        means3D=model.get_xyz,
        means2D=torch.zeros_like(model.get_xyz),
        opacities=model.get_opacity,
        masks=mask,
        shs=model.get_features,
        scales=model.get_scaling,
        rotations=model.get_rotation,
    )
    return image, mask, radii


def tensor_model(model):
    # CUDA backward returns (N,1) opacity gradients; keep that training shape.
    return dict(
        xyz=model.get_xyz,
        opacity=model.get_opacity,
        shs=model.get_features,
        scaling=model.get_scaling,
        rotation=model.get_rotation,
    )


def run(campaign, dest, smoke_full=False):
    import os

    from pbesgs.render import render_view

    final_only = os.environ.get("PBESGS_TIMING_FINAL_ONLY") == "1"
    campaign = Path(campaign)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    p = json.loads((campaign / "protocol.json").read_text())
    settings = p["settings"]
    cls, loss, masked = activate()
    common.set_seed(settings["seed"])
    cfg = p["config"]
    scene_name = p["scene"]
    total = 3 if smoke_full else settings["total_steps"]
    cut = 2 if smoke_full else settings["mask_steps"]
    target = settings["target_count"]
    start_iteration = 30000
    started = time.perf_counter()
    original = Path(p["input"]["original"])
    attrs = plyio.read_ply(str(original))
    if smoke_full:
        attrs = plyio.subset(
            attrs, np.arange(0, len(attrs["xyz"]), max(1, len(attrs["xyz"]) // 8192))
        )
        target = min(1024, len(attrs["xyz"]))
    count = len(attrs["xyz"])
    initial_hash = recovery.arrays_hash(attrs)
    started = time.perf_counter()
    scale = p["spatial_scale"]
    model = create_model(attrs, cls, scale)
    if recovery.arrays_hash(native.raw_attributes(model)) != initial_hash:
        raise RuntimeError("PLY initialization changed")
    del attrs
    optimizer_history = "PLY cold start, fresh native Adam; no imported unavailable source moments"
    gc.collect()
    controller = None
    if settings.get("budget_control"):
        from .budget import Controller

        controller = Controller(settings["budget_control"], target / count, smoke_full)
    data = cameras.load_cameras(cfg, scene_name)
    entries = {e["name"]: e for e in data["train_entries"]}
    test_names = {c.image_name for c in data["test"]}
    del data["test"]
    sequence = p["camera_sequence"][:total]
    if len(sequence) != total or set(sequence) - set(entries) or set(sequence) & test_names:
        raise RuntimeError("Invalid train camera sequence")
    cams = {}
    for name, e in entries.items():
        cams[name] = cameras.Camera(
            name,
            data["image_dir"],
            e["qvec"],
            e["tvec"],
            e["model"],
            e["params"],
            e["width"],
            e["height"],
        )
    rows = []
    rates = []
    stage_timings = {}
    stage_started = time.perf_counter()
    ids = None
    budget_state = None
    exact_config = settings.get("exact_k_sampler")
    exact_stats = None
    if exact_config:
        from . import selection as exact

        exact_stats = dict(
            iterations=0,
            target_count=target,
            min_active_count=None,
            max_active_count=None,
            ranking_checked_against_export=False,
            mode=exact_config["mode"],
            surrogate=exact_config["backward"],
        )
    torch.cuda.reset_peak_memory_stats()

    def save_progress(iteration, phase, **extra):
        elapsed = time.perf_counter() - started
        value = dict(
            iteration=iteration,
            total=total,
            phase=phase,
            elapsed_seconds=elapsed,
            gaussians=len(model.get_xyz),
            **extra,
        )
        ru.write_json(dest / "progress.json", value)
        print("MASK_PROGRESS", json.dumps(value), flush=True)

    save_progress(0, "mask_learning")
    scheduler = torch.optim.lr_scheduler.ExponentialLR(model.optimizer, gamma=0.95)
    for local in range(1, total + 1):
        masked_stage = local <= cut
        phase = "mask_learning" if masked_stage else "compact_recovery"
        exact_active = bool(
            masked_stage and exact_config and exact.active(exact_config, local, smoke_full)
        )
        if exact_active:
            phase = "exact_k_learning"
        model.update_learning_rate(start_iteration + local)
        if masked_stage and scheduler is not None and local % 400 == 0:
            scheduler.step()
        if not masked_stage:
            update_geometry_rates(model, local, cut, start_iteration)
        cam = cams[sequence[local - 1]]
        if masked_stage:
            explicit = None
            if exact_active:
                # Same native Gumbel draw/RNG consumption; only forward changes.
                explicit = exact.make_mask(model._mask_score, target, model.get_mask)
                count = int(explicit.detach().sum().item())
                if count != target:
                    raise RuntimeError("Training forward mask is not exact-K")
                exact_stats["iterations"] += 1
                for key, op in (("min_active_count", min), ("max_active_count", max)):
                    exact_stats[key] = (
                        count if exact_stats[key] is None else op(exact_stats[key], count)
                    )
            image, mask, _ = render_mask(
                cam, model, masked, data["white_background"], mask=explicit
            )
            # Avoid retaining a second reference to this iteration's graph.
            if explicit is not None:
                del explicit
            l1 = loss.l1_loss(image, cam.original_image)
            ssim = loss.ssim(image, cam.original_image)
            if controller is None:
                objective = 0.8 * l1 + 0.2 * (1 - ssim + settings["lambda_mask"] * mask.mean() ** 2)
            else:
                budget_term, observation = controller.penalty(model._mask_score, local)
                objective = 0.8 * l1 + 0.2 * (1 - ssim) + budget_term
        else:
            image = render_view(cam, tensor_model(model), data["white_background"])
            l1 = loss.l1_loss(image, cam.original_image)
            ssim = loss.ssim(image, cam.original_image)
            objective = 0.8 * l1 + 0.2 * (1 - ssim)
        if not torch.isfinite(objective):
            raise RuntimeError("Nonfinite training loss")
        objective.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        if masked_stage and controller is not None:
            controller.observe(local, observation)
        if local == 1 or local % 50 == 0 or local == cut or local == total:
            with torch.no_grad():
                keep_prob = (
                    float(torch.softmax(model._mask_score, dim=1)[:, 0].mean().item())
                    if masked_stage
                    else None
                )
                sampled_count = int(mask.sum().item()) if masked_stage else len(model.get_xyz)
            row = dict(
                iteration=local,
                phase=phase,
                camera=sequence[local - 1],
                loss=float(objective.item()),
                l1=float(l1.item()),
                ssim=float(ssim.item()),
                sampled_count=sampled_count,
                mean_keep_probability=keep_prob,
                elapsed_seconds=time.perf_counter() - started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
            if controller is not None:
                values = controller.last_observation if masked_stage else None
                for key in (
                    "target_keep_fraction",
                    "budget_preupdate_probability",
                    "budget_preupdate_error",
                    "budget_dual_used",
                    "budget_dual_next",
                    "budget_loss",
                ):
                    row[key] = values.get(key) if values else None
            if exact_config:
                row["gate_mode"] = (
                    "exact_k"
                    if exact_active
                    else "native_gumbel"
                    if masked_stage
                    else "fixed_model"
                )
            rows.append(row)
            save_progress(
                local,
                phase,
                **{
                    k: v
                    for k, v in row.items()
                    if k not in ("iteration", "phase", "elapsed_seconds")
                },
            )
            with (dest / "losses.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if local in (1, 400, cut, cut + 1, cut + 500, cut + 501, total):
            rates.extend(
                dict(iteration=local, group=g["name"], lr=g["lr"])
                for g in model.optimizer.param_groups
            )
        del image, objective, l1, ssim
        if masked_stage:
            del mask
        if masked_stage and controller is not None:
            del budget_term, observation
        if local == cut:
            torch.cuda.synchronize()
            stage_timings["mask_learning_seconds"] = time.perf_counter() - stage_started
            logits = model._mask_score.detach().cpu().numpy()
            ids = select_ids(logits, target)
            if exact_config:
                forward_ids = (
                    torch.nonzero(
                        exact.hard_mask(model._mask_score, target).flatten(), as_tuple=True
                    )[0]
                    .cpu()
                    .numpy()
                )
                if not np.array_equal(ids, forward_ids):
                    raise RuntimeError("Forward/export TopK rankings differ")
                expected = (
                    1
                    if smoke_full
                    else exact_config["last_iteration"] - exact_config["start_iteration"] + 1
                )
                if exact_stats["iterations"] != expected:
                    raise RuntimeError("Exact-K phase iteration count differs")
                exact_stats["ranking_checked_against_export"] = True
                ru.write_json(dest / "exact_k_control.json", exact_stats)
            if controller is not None:
                with torch.no_grad():
                    actual = float(torch.softmax(model._mask_score, dim=1)[:, 0].mean().item())
                budget_state = controller.state(actual)
                ru.write_json(dest / "budget_control.json", budget_state)
            if not final_only:
                np.save(dest / "mask_logits.npy", logits)
                np.save(dest / "selected_source_ids.npy", ids)
            with torch.no_grad():
                selected = {k: v[ids] for k, v in native.raw_attributes(model).items()}
            if any(not np.isfinite(v).all() for v in selected.values()):
                raise RuntimeError("Nonfinite compact initializer")
            if not final_only:
                np.savez(dest / "compact_initial.npz", **selected)
            before = len(model.get_xyz)
            del logits, model, scheduler
            gc.collect()
            torch.cuda.empty_cache()
            model = initialize_compact_model(selected, cls, scale, create_model)
            del selected
            ru.write_json(
                dest / "hardening.json",
                dict(
                    source_count=before,
                    target_count=target,
                    selected_count=len(ids),
                    retained_fraction=len(ids) / before,
                    rule=settings["export"],
                    test_views_used=False,
                    optimizer_transition="fresh Adam",
                    **(dict(budget_control=budget_state) if controller is not None else {}),
                ),
            )
            save_progress(local, "hardening_complete")
            stage_started = time.perf_counter()
        if not final_only and (local == total or (not smoke_full and local in (cut + 500, 8000))):
            plyio.write_ply(str(dest / f"model_{local}.ply"), native.raw_attributes(model))
    torch.cuda.synchronize()
    stage_timings["compact_recovery_seconds"] = time.perf_counter() - stage_started
    final = native.raw_attributes(model)
    size = plyio.write_ply(str(dest / "final.ply"), final)
    if len(final["xyz"]) != target:
        raise RuntimeError("Exact count mismatch")
    if not smoke_full and size != settings["target_bytes"]:
        raise RuntimeError("Deployment bytes mismatch")
    if recovery.arrays_hash(plyio.read_ply(str(dest / "final.ply"))) != recovery.arrays_hash(final):
        raise RuntimeError("PLY roundtrip changed attributes")
    ru.write_json(
        dest / "sampling.json", dict(sequence=sequence, sha256=ru.identity(sequence), seed=0)
    )
    with (dest / "learning_rates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["iteration", "group", "lr"])
        w.writeheader()
        w.writerows(rates)
    ru.write_json(
        dest / "training.json",
        dict(
            scene=scene_name,
            settings=settings,
            smoke=smoke_full,
            steps=total,
            initial_attrs_sha256=initial_hash,
            output_attrs_sha256=recovery.arrays_hash(final),
            bytes_model=size,
            n_gaussians=len(final["xyz"]),
            wall_seconds=time.perf_counter() - started,
            stage_timings=stage_timings,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            **(dict(budget_control=budget_state) if controller is not None else {}),
            **(dict(exact_k_control=exact_stats) if exact_config else {}),
            optimizer_history=optimizer_history,
            final_update="exactly one Adam step per iteration, including last; differs from upstream pre-step save convention",
        ),
    )
    save_progress(total, "training_complete")
