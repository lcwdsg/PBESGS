"""Standard FP32 SH3 Gaussian layout, shared with the3DGS input format."""

import numpy as np
import torch

GEOMETRY = ("xyz", "scaling", "rotation")


def raw_attributes(model):
    n = len(model.get_xyz)
    return dict(
        xyz=model._xyz.detach().cpu().numpy().copy(),
        f_dc=model._features_dc.detach().cpu().numpy().reshape(n, 3).copy(),
        f_rest=model._features_rest.detach().cpu().numpy().transpose(0, 2, 1).reshape(n, 45).copy(),
        opacity=model._opacity.detach().cpu().numpy().reshape(n).copy(),
        scaling=model._scaling.detach().cpu().numpy().copy(),
        rotation=model._rotation.detach().cpu().numpy().copy(),
    )


def new_model(attrs, cls):
    model = cls(3)
    n = len(attrs["xyz"])
    shapes = dict(
        xyz=attrs["xyz"],
        f_dc=attrs["f_dc"].reshape(n, 1, 3),
        f_rest=attrs["f_rest"].reshape(n, 3, 15).transpose(0, 2, 1),
        opacity=attrs["opacity"].reshape(n, 1),
        scaling=attrs["scaling"],
        rotation=attrs["rotation"],
    )
    for name, value in shapes.items():
        field = {
            "f_dc": "_features_dc",
            "f_rest": "_features_rest",
            "scaling": "_scaling",
            "rotation": "_rotation",
            "opacity": "_opacity",
            "xyz": "_xyz",
        }[name]
        setattr(
            model,
            field,
            torch.nn.Parameter(torch.as_tensor(np.ascontiguousarray(value), device="cuda")),
        )
    model.active_sh_degree = 3
    return model
