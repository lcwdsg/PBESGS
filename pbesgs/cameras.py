"""Cameras from COLMAP (sparse/0).  Conventions verified against the reference render:
R = qvec2rotmat(qvec), T = tvec, world_view_transform = that matrix transposed."""

from __future__ import annotations

import math
import os
import re

import numpy as np
import torch
from PIL import Image

from . import colmap_io


def focal2fov(focal, pixels):
    return 2.0 * math.atan(pixels / (2.0 * focal))


def get_world2view_transform(R, T):
    Rt = np.zeros((4, 4), dtype=np.float32)
    Rt[:3, :3] = R  # R is already the world->camera rotation
    Rt[:3, 3] = T
    Rt[3, 3] = 1.0
    return torch.tensor(Rt).transpose(0, 1)


def get_projection_matrix(znear, zfar, fov_x, fov_y):
    tan_half_y, tan_half_x = math.tan(fov_y * 0.5), math.tan(fov_x * 0.5)
    top, bottom = tan_half_y * znear, -tan_half_y * znear
    right, left = tan_half_x * znear, -tan_half_x * znear
    P = torch.zeros(4, 4)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = (zfar + znear) / (znear - zfar)
    P[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    return P


def read_cfg_args(model_dir):
    """white_background recorded by the official training run."""
    out = {"white_background": False, "images": "images"}
    path = os.path.join(model_dir, "cfg_args")
    if not os.path.exists(path):
        return out
    text = open(path, errors="ignore").read()
    m = re.search(r"white_background=(\w+)", text)
    if m:
        out["white_background"] = m.group(1) == "True"
    m = re.search(r"images='([^']+)'", text)
    if m:
        out["images"] = m.group(1)
    return out


def source_dir(cfg, scene):
    entry = cfg["scenes"][scene]
    if entry.get("source_path"):
        return entry["source_path"]
    ds = entry["dataset"]
    root = {"mip360": "mip360", "tandt": "tandt", "db": "db"}[ds]
    return os.path.join(cfg["data_dir"], root, scene)


class Camera:
    def __init__(self, name, image_dir, qvec, tvec, model, params, colmap_w, colmap_h):
        path = os.path.join(image_dir, name)
        with Image.open(path) as pil:
            image = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
        self.image_name = os.path.basename(name)
        self.height, self.width = int(image.shape[0]), int(image.shape[1])
        self.original_image = torch.from_numpy(image).permute(2, 0, 1).contiguous().cuda()
        if model == "SIMPLE_PINHOLE":
            f = float(params[0])
            fx = fy = f
        elif model == "PINHOLE":
            fx, fy = float(params[0]), float(params[1])
        else:
            raise ValueError("unsupported COLMAP camera model: %s" % model)
        self.fov_x = focal2fov(fx, float(colmap_w))
        self.fov_y = focal2fov(fy, float(colmap_h))
        R = colmap_io.qvec2rotmat(qvec)
        self.world_view_transform = get_world2view_transform(R, tvec).cuda()
        self.projection_matrix = (
            get_projection_matrix(0.01, 100.0, self.fov_x, self.fov_y).transpose(0, 1).cuda()
        )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def load_cameras(cfg, scene, holdout=8, max_views=0):
    sc = cfg["scenes"][scene]
    src = source_dir(cfg, scene)
    image_dir = os.path.join(src, sc.get("images", "images"))
    model_dir = sc["model"]
    meta = read_cfg_args(model_dir)
    cameras = colmap_io.read_cameras_binary(os.path.join(src, "sparse", "0", "cameras.bin"))
    images = colmap_io.read_images_binary(os.path.join(src, "sparse", "0", "images.bin"))
    entries = []
    for _, im in sorted(images.items()):
        intr = cameras[im.camera_id]
        entries.append(
            dict(
                name=im.name,
                qvec=im.qvec,
                tvec=im.tvec,
                model=intr.model,
                params=list(intr.params),
                width=intr.width,
                height=intr.height,
            )
        )
    entries.sort(key=lambda e: e["name"])
    test = [e for i, e in enumerate(entries) if i % int(holdout) == 0]
    train = [e for i, e in enumerate(entries) if i % int(holdout) != 0]
    if int(max_views) > 0:
        test = test[: int(max_views)]
    cams = [
        Camera(
            e["name"],
            image_dir,
            e["qvec"],
            e["tvec"],
            e["model"],
            e["params"],
            e["width"],
            e["height"],
        )
        for e in test
    ]
    return {
        "test": cams,
        "train_entries": train,
        "image_dir": image_dir,
        "white_background": meta["white_background"],
        "all_entries": entries,
    }
