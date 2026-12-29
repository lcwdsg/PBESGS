"""Raw 3DGS PLY read/write (activations are not applied)."""

from __future__ import annotations

import os

import numpy as np

from .common import AC_COEFFS

ATTR_NAMES = (
    ["x", "y", "z", "nx", "ny", "nz"]
    + ["f_dc_%d" % i for i in range(3)]
    + ["f_rest_%d" % i for i in range(3 * AC_COEFFS)]
    + ["opacity"]
    + ["scale_%d" % i for i in range(3)]
    + ["rot_%d" % i for i in range(4)]
)


def read_ply(path):
    from plyfile import PlyData

    v = PlyData.read(path)["vertex"]
    return {
        "xyz": np.stack(
            [np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1
        ).astype(np.float32),
        "f_dc": np.stack([np.asarray(v["f_dc_%d" % i]) for i in range(3)], axis=1).astype(
            np.float32
        ),
        "f_rest": np.stack(
            [np.asarray(v["f_rest_%d" % i]) for i in range(3 * AC_COEFFS)], axis=1
        ).astype(np.float32),
        "opacity": np.asarray(v["opacity"]).astype(np.float32),
        "scaling": np.stack([np.asarray(v["scale_%d" % i]) for i in range(3)], axis=1).astype(
            np.float32
        ),
        "rotation": np.stack([np.asarray(v["rot_%d" % i]) for i in range(4)], axis=1).astype(
            np.float32
        ),
    }


def write_ply(path, attrs):
    from plyfile import PlyData, PlyElement

    n = attrs["xyz"].shape[0]
    data = np.empty(n, dtype=[(name, "f4") for name in ATTR_NAMES])
    for i, axis in enumerate(("x", "y", "z")):
        data[axis] = attrs["xyz"][:, i]
    for axis in ("nx", "ny", "nz"):
        data[axis] = 0.0
    for i in range(3):
        data["f_dc_%d" % i] = attrs["f_dc"][:, i]
    for i in range(3 * AC_COEFFS):
        data["f_rest_%d" % i] = attrs["f_rest"][:, i]
    data["opacity"] = np.asarray(attrs["opacity"]).reshape(-1)
    for i in range(3):
        data["scale_%d" % i] = attrs["scaling"][:, i]
    for i in range(4):
        data["rot_%d" % i] = attrs["rotation"][:, i]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(path)
    return int(os.path.getsize(path))


def subset(attrs, idx):
    idx = np.asarray(idx)
    return {k: v[idx] for k, v in attrs.items()}
