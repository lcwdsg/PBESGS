"""Config, metrics (bit-exact 3DGS SSIM), size accounting, small IO helpers."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# SSIM is convolution based: cuDNN's TF32 path on Ampere+ silently drops mantissa bits
# and shifts SSIM by ~1e-2 (measured on the A100), so keep everything in full FP32.
torch.backends.cudnn.allow_tf32 = False
try:
    torch.backends.cuda.matmul.allow_tf32 = False
except Exception:  # pragma: no cover - legacy attribute
    pass

SH_DEGREE = 3
SH_COEFFS = (SH_DEGREE + 1) ** 2  # 16
AC_COEFFS = SH_COEFFS - 1  # 15 per channel, 45 stored values
# stored order in the official PLY: channel-major, each channel = degree1(3)+degree2(5)+degree3(7)


def set_seed(seed):
    """Deterministic training/eval helpers."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _gaussian_window(window_size=11, sigma=1.5):
    gauss = torch.tensor(
        [math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)]
    )
    return gauss / gauss.sum()


def ssim(img1, img2, window_size=11, size_average=True):
    if img1.dim() == 3:
        img1, img2 = img1.unsqueeze(0), img2.unsqueeze(0)
    channel = img1.size(-3)
    window = _gaussian_window(window_size, 1.5).unsqueeze(1)
    window = window.mm(window.t()).float().unsqueeze(0).unsqueeze(0)
    window = window.expand(channel, 1, window_size, window_size).contiguous().type_as(img1)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean() if size_average else ssim_map.mean(1).mean(1).mean(1))


def psnr(img, ref):
    mse = torch.mean((img - ref) ** 2)
    if float(mse) <= 0.0:
        return float("inf")
    return float(-10.0 * torch.log10(mse))
