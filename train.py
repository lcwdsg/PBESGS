"""Prepare a reproducible single-scene PBES-GS run from a pretrained PLY."""

import argparse
import random
from pathlib import Path

import numpy as np
from plyfile import PlyData

from pbesgs import colmap_io, run_utils
from pbesgs.method.config import PROFILES, settings_for_count


def camera_plan(source, steps, seed=0):
    images = colmap_io.read_images_binary(source / "sparse/0/images.bin")
    views = sorted(images.values(), key=lambda image: image.name)
    train = [image for i, image in enumerate(views) if i % 8]
    if not train:
        raise ValueError("At least two registered images are required")
    centers = []
    for image in train:
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = colmap_io.qvec2rotmat(image.qvec)
        view[:3, 3] = image.tvec
        centers.append(np.linalg.inv(view)[:3, 3:4])
    centers = np.hstack(centers)
    extent = 1.1 * float(
        np.linalg.norm(centers - centers.mean(axis=1, keepdims=True), axis=0).max()
    )
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Training camera centers must have nonzero spatial extent")
    names = [image.name for image in train]
    rng = random.Random(seed)
    rng.shuffle(names)
    # Match the reference loader's RNG state without sampling held-out views.
    rng.shuffle(views[::8])
    sequence, stack = [], []
    for _ in range(steps):
        if not stack:
            stack = names.copy()
        sequence.append(stack.pop(rng.randrange(len(stack))))
    return sequence, float(extent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retain", default="0.10")
    parser.add_argument("--profile", choices=PROFILES, default="full")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source, model = args.source.resolve(), args.model.resolve()
    ply = model / "point_cloud/iteration_30000/point_cloud.ply"
    if not (source / args.images).is_dir():
        parser.error("Missing image directory")
    n = int(PlyData.read(str(ply))["vertex"].count)
    settings = settings_for_count(n, args.profile, args.retain)
    sequence, scale = camera_plan(source, settings["total_steps"], settings["seed"])
    cfg = dict(source_path=str(source), images=args.images, model=str(model))
    plan = dict(
        scene=source.name,
        config={"scenes": {source.name: cfg}},
        input={"original": str(ply)},
        settings=settings,
        spatial_scale=scale,
        camera_sequence=sequence,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    run_utils.write_json(args.output / "protocol.json", plan)
    print(f"{source.name}: {n} input Gaussians, requested K={settings['target_count']}")
    if not args.prepare_only:
        from pbesgs.method.trainer import run

        run(args.output, args.output, smoke_full=args.smoke)


if __name__ == "__main__":
    main()
