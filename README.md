# PBES-GS: Progressive Budgeting and Exact-K Selection for 3D Gaussian Pruning

[Project Page](https://lcwdsg.github.io/PBESGS/) · [Paper](website/public/assets/PBES-GS.pdf) · [Project website source](website/) · [Training](#prune-a-scene) · [Evaluation](#evaluation)

PBES-GS compresses a pretrained 3D Gaussian Splatting model to a specified number of Gaussians. For an input of N Gaussians and a retention ratio r, the exported model contains K = ⌈rN⌉ Gaussians.

![PBES-GS training and export on Garden](website/public/assets/method.svg)

- **Progressive budgeting** lowers the target ratio to K/N over 1,500 updates. An augmented Lagrangian penalizes deviations of the mean retention probability from the target.
- **Exact-K selection** uses the K highest scores for the forward pass at iterations 4,501–6,000. A stochastic gate supplies surrogate gradients. The trainer recomputes the ranking after the last update and fine-tunes the retained subset for 4,000 iterations.

## Installation

The main experiments used Linux, Python 3.10, PyTorch 2.6.0, CUDA 12.4 and an NVIDIA A100. Install the matching CUDA toolkit with nvcc and a compatible C++ compiler before building the extensions.

```bash
git clone https://github.com/lcwdsg/PBESGS.git
cd PBESGS
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests

mkdir -p third_party
git clone https://github.com/kaikai23/MaskGaussian.git third_party/MaskGaussian
git -C third_party/MaskGaussian checkout 2f581d03d9e493babf7ab31e68c40f92e591f478
git -C third_party/MaskGaussian submodule update --init submodules/simple-knn
git clone https://github.com/kaikai23/mask-diff-gaussian-rasterization.git third_party/masked
git -C third_party/masked checkout 540dc11ef44c64f4c55fb894b3a4879de0cebfe7
git -C third_party/masked submodule update --init --recursive
git clone --recursive --branch dr_aa https://github.com/graphdeco-inria/diff-gaussian-rasterization.git third_party/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./third_party/MaskGaussian/submodules/simple-knn
python -m pip install --no-build-isolation ./third_party/masked
python -m pip install --no-build-isolation ./third_party/diff-gaussian-rasterization
```

The masked rasterizer uses revision `540dc11ef44c64f4c55fb894b3a4879de0cebfe7`. The standard rasterizer must accept `antialiasing=False`. Each dependency retains its upstream license.

## Prune a scene

Use a degree-3, FP32 PLY from a 30,000-iteration 3DGS model trained with every eighth image held out. PBES-GS reads undistorted PINHOLE or SIMPLE_PINHOLE cameras. The paths below illustrate the Garden scene.

```text
data/
├── mip360/garden/
│   ├── images_4/
│   └── sparse/0/{cameras.bin,images.bin}
└── pretrained/garden/
    ├── cfg_args
    └── point_cloud/iteration_30000/point_cloud.ply
```

```bash
python train.py --source data/mip360/garden --images images_4 \
    --model data/pretrained/garden --retain 0.10 \
    --profile full --output outputs/garden-10
```

Use a new output directory for each run. Add `--prepare-only` to inspect the budget and camera sequence on CPU, or `--smoke` to run three updates on a smaller model with CUDA. The smoke run overrides K. The trainer caches images on the GPU. It writes the compact model to `final.ply`, the camera order to `sampling.json`, and the learning trace to `losses.csv`.

### Experimental settings

| Dataset | Image folder | Scenes |
| --- | --- | --- |
| Mip-NeRF 360 | `images_4` | bicycle, flowers, garden, stump, treehill |
| Mip-NeRF 360 | `images_2` | bonsai, counter, kitchen, room |
| Tanks and Temples | `images` | train, truck |
| Deep Blending | `images` | drjohnson, playroom |

Run each of `0.05`, `0.10`, `0.15`, `0.20` and `0.25` independently from the same original model. The loader sorts filenames and holds out indices 0, 8, 16, … for evaluation. It uses seed 0 for camera sampling. For the ablations in Table 3, use 10% retention and vary only the profile.

| Profile | Progressive budgeting | Exact-K during late training |
| --- | :---: | :---: |
| `native_mask` | No | No |
| `budget_only` | Yes | No |
| `exact_only` | No | Yes |
| `full` | Yes | Yes |

All four profiles use the same final Top-K export and fine-tuning protocol. See [budget.py](pbesgs/method/budget.py), [selection.py](pbesgs/method/selection.py) and [trainer.py](pbesgs/method/trainer.py).

## Evaluation

```bash
python evaluate.py --run outputs/garden-10
```

The evaluator saves per-view PSNR, SSIM and VGG LPIPS with normalized RGB inputs in `metrics.json`. LPIPS may download weights on first use. FPS uses one warm-up pass followed by three synchronized passes. Divide the number of test views by the median elapsed time. Average scene scores with equal weights for each dataset.

### Reported results at 10% retention

| Dataset | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |
| --- | ---: | ---: | ---: | ---: |
| Mip-NeRF 360 | 27.145 | 0.804 | 0.303 | 439.8 |
| Tanks and Temples | 23.405 | 0.828 | 0.262 | 616.5 |
| Deep Blending | 29.783 | 0.908 | 0.325 | 504.0 |

## Project website

The [Astro project](website/) includes the paper, comparison images, interactive results and video demos. Use Node.js 24.

```bash
cd website
npm ci
npm run dev
# To generate the static site in dist/
npm run build
```

## Acknowledgments

We build on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and the stochastic gates and masked rasterizer from [MaskGaussian](https://github.com/kaikai23/MaskGaussian). The COLMAP reader retains its BSD notice in [colmap_io.py](pbesgs/colmap_io.py). The website credits its template and font sources in the footer and [font license](website/public/NotoSans-LICENSE.txt).

This release covers PBES-GS pruning from pretrained PLY files and the four ablation profiles. Obtain datasets and pretrained models from their respective providers. The comparison methods and the separate MaskGaussian checkpoint transfer experiment are outside this training entry point.
