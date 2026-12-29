"""Evaluate a fixed Gaussian model on every eighth camera of the saved split."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from pbesgs import cameras, common, plyio, run_utils


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    import lpips

    from pbesgs.render import attributes_to_tensors, prepare_inference_views

    plan = json.loads((args.run / "protocol.json").read_text())
    data = cameras.load_cameras(plan["config"], plan["scene"])
    model = attributes_to_tensors(plyio.read_ply(str(args.run / "final.ply")))
    views = prepare_inference_views(data["test"], model, data["white_background"])

    def sweep():
        for render in views:
            render()

    sweep()
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        sweep()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    metric = lpips.LPIPS(net="vgg").cuda().eval()
    rows = []
    for cam, render in zip(data["test"], views):
        image, ref = render(), cam.original_image
        rows.append(
            dict(
                image=cam.image_name,
                psnr=common.psnr(image, ref),
                ssim=float(common.ssim(image, ref)),
                lpips=metric(image[None], ref[None], normalize=True).item(),
            )
        )
    summary = {k: statistics.mean(row[k] for row in rows) for k in ("psnr", "ssim", "lpips")}
    summary.update(fps=len(views) / statistics.median(times), gaussians=len(model["xyz"]))
    run_utils.write_json(
        args.run / "metrics.json", dict(summary=summary, views=rows, pass_seconds=times)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
