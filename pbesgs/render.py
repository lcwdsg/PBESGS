"""Minimal renderer: 3DGS attributes -> compiled diff-gaussian-rasterization."""

from __future__ import annotations

import math
from functools import partial

import torch
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from .common import AC_COEFFS, SH_DEGREE


def attributes_to_tensors(attrs, device="cuda"):
    xyz = torch.as_tensor(attrs["xyz"], dtype=torch.float32, device=device)
    scaling = torch.exp(torch.as_tensor(attrs["scaling"], dtype=torch.float32, device=device))
    rot = torch.as_tensor(attrs["rotation"], dtype=torch.float32, device=device)
    rot = rot / rot.norm(dim=1, keepdim=True).clamp_min(1e-8)
    opacity = torch.sigmoid(
        torch.as_tensor(attrs["opacity"], dtype=torch.float32, device=device).reshape(-1)
    )
    dc = torch.as_tensor(attrs["f_dc"], dtype=torch.float32, device=device).reshape(-1, 1, 3)
    # the official PLY stores the 45 AC values channel-major: (3 channels, 15 coeffs)
    rest = (
        torch.as_tensor(attrs["f_rest"], dtype=torch.float32, device=device)
        .reshape(-1, 3, AC_COEFFS)
        .transpose(1, 2)
    )
    features = torch.cat([dc, rest], dim=1)  # (N, 16, 3)
    shs = features.contiguous()  # (N, 16, 3) -- verified layout
    return {"xyz": xyz, "scaling": scaling, "rotation": rot, "opacity": opacity, "shs": shs}


def _rasterizer_for_view(cam, bg, sh_degree):
    settings = GaussianRasterizationSettings(
        image_height=cam.height,
        image_width=cam.width,
        tanfovx=math.tan(cam.fov_x * 0.5),
        tanfovy=math.tan(cam.fov_y * 0.5),
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        sh_degree=int(sh_degree),
        campos=cam.camera_center,
        prefiltered=False,
        debug=False,
        antialiasing=False,
    )
    return GaussianRasterizer(raster_settings=settings)


def _render_rgb(rasterizer, tensors, means2d):
    out = rasterizer(
        means3D=tensors["xyz"],
        means2D=means2d,
        opacities=tensors["opacity"],
        shs=tensors["shs"],
        scales=tensors["scaling"],
        rotations=tensors["rotation"],
    )
    return torch.clamp(out[0], 0.0, 1.0)


def render_view(cam, tensors, white_background=False, sh_degree=SH_DEGREE):
    bg = torch.tensor(
        [1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0], dtype=torch.float32, device="cuda"
    )
    rasterizer = _rasterizer_for_view(cam, bg, sh_degree)
    return _render_rgb(rasterizer, tensors, torch.zeros_like(tensors["xyz"]))


def prepare_inference_views(cams, tensors, white_background=False, sh_degree=SH_DEGREE):
    """Prepare frame callables for fixed models and cameras within an inference context."""
    xyz = tensors["xyz"]
    bg = torch.full((3,), float(white_background), dtype=torch.float32, device=xyz.device)
    # The CUDA forward ignores these values. Keep the API's original shape and dtype.
    means2d = torch.zeros_like(xyz)
    return [
        partial(_render_rgb, _rasterizer_for_view(cam, bg, sh_degree), tensors, means2d)
        for cam in cams
    ]
