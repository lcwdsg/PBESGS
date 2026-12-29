"""Shared training/recovery support; not an independent novelty claim."""

from types import SimpleNamespace

from .representation import GEOMETRY


def options(mask_stage=True):
    return SimpleNamespace(
        percent_dense=0.01,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=36000 if mask_stage else 30000,
        feature_lr=0.0025,
        opacity_lr=0.05 if mask_stage else 0.025,
        scaling_lr=0.005,
        rotation_lr=0.001,
        mask_lr=0.01,
    )


def update_geometry_rates(model, local, cut, start_iteration=30000):
    """Same warmup and global-step rates as the sealed reference trainer."""
    for group in model.optimizer.param_groups:
        if group["name"] in GEOMETRY:
            base = (
                model.xyz_scheduler_args(start_iteration + local)
                if group["name"] == "xyz"
                else getattr(
                    options(False),
                    {"scaling": "scaling_lr", "rotation": "rotation_lr"}[group["name"]],
                )
            )
            group["lr"] = base * (0.0 if local - cut <= 500 else 1.0)


def initialize_compact_model(selected, cls, scale, create_model):
    """Fresh Adam after source-order export; discard unused mask group."""
    model = create_model(selected, cls, scale)
    model.training_setup(options(False))
    model._mask_score.requires_grad_(False)
    model.optimizer.param_groups = [g for g in model.optimizer.param_groups if g["name"] != "mask"]
    return model
