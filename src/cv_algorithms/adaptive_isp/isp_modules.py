"""Differentiable RGB-domain ISP modules from AdaptiveISP (NeurIPS 2024, Appendix B, Eqs. 12-22).

Provides both the full 10-module differentiable ISP pool (Exposure, White Balance, CCM, Gamma,
Denoise, Sharpen/Blur, Tone Mapping, Contrast, Saturation, Desaturation) and the CV-AD feathered
Gaussian patch Sharpen/Blur operator.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

ISP_MODULE_NAMES = (
    "exposure",
    "white_balance",
    "ccm",
    "gamma",
    "denoise",
    "sharpen_blur",
    "tone_mapping",
    "contrast",
    "saturation",
    "desaturation",
)

# Relative computational costs reported in AdaptiveISP Table 4 (ms)
ISP_MODULE_COSTS: Dict[str, float] = {
    "exposure": 1.7,
    "white_balance": 1.7,
    "ccm": 1.9,
    "gamma": 2.0,
    "denoise": 10.0,
    "sharpen_blur": 6.3,
    "tone_mapping": 2.7,
    "contrast": 2.1,
    "saturation": 2.0,
    "desaturation": 1.9,
}


def compute_luminance(img: torch.Tensor) -> torch.Tensor:
    """Equation 20: I_lum = 0.27*R + 0.67*G + 0.06*B for BCHW images in [0, 1]."""
    return 0.27 * img[:, 0:1] + 0.67 * img[:, 1:2] + 0.06 * img[:, 2:3]


def rgb_to_hsv(img: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable RGB -> HSV conversion for BCHW tensors in [0, 1]."""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    max_c, argmax_c = img.max(dim=1, keepdim=True)
    min_c, _ = img.min(dim=1, keepdim=True)
    delta = max_c - min_c

    h = torch.zeros_like(max_c)
    mask = delta > eps
    r_mask = mask & (argmax_c == 0)
    g_mask = mask & (argmax_c == 1)
    b_mask = mask & (argmax_c == 2)
    h = torch.where(r_mask, ((g - b) / (delta + eps)) % 6.0, h)
    h = torch.where(g_mask, ((b - r) / (delta + eps)) + 2.0, h)
    h = torch.where(b_mask, ((r - g) / (delta + eps)) + 4.0, h)
    h = (h / 6.0) % 1.0

    s = torch.where(max_c > eps, delta / (max_c + eps), torch.zeros_like(max_c))
    v = max_c
    return torch.cat([h, s, v], dim=1)


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """Differentiable HSV -> RGB conversion for BCHW tensors in [0, 1]."""
    h, s, v = hsv[:, 0:1] * 6.0, hsv[:, 1:2], hsv[:, 2:3]
    i = torch.floor(h).long() % 6
    f = h - torch.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def apply_exposure(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 12: I * 2^p with p in [-3.5, 3.5]."""
    gain = torch.pow(2.0, p.view(-1, 1, 1, 1).clamp(-3.5, 3.5))
    return (img * gain).clamp(0.0, 1.0)


def apply_white_balance(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 13: per-channel gains p_R, p_G, p_B in [exp(-0.5), exp(0.5)]."""
    gains = torch.exp(p.clamp(-0.5, 0.5)).view(-1, 3, 1, 1)
    return (img * gains).clamp(0.0, 1.0)


def apply_ccm(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 14: row-normalized 3x3 Color Correction Matrix."""
    b, _, h, w = img.shape
    mat = p.view(b, 3, 3)
    eye = torch.eye(3, device=img.device, dtype=img.dtype).unsqueeze(0)
    mat = eye + 0.5 * mat
    mat = mat / (mat.sum(dim=-1, keepdim=True) + 1e-6)
    flat = img.view(b, 3, h * w)
    out = torch.bmm(mat, flat).view(b, 3, h, w)
    return out.clamp(0.0, 1.0)


def apply_gamma(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 15: I^p with p in [1/3, 3]."""
    g = torch.pow(3.0, p.view(-1, 1, 1, 1).clamp(-1.0, 1.0))
    return torch.pow(img.clamp(1e-5, 1.0), g).clamp(0.0, 1.0)


def apply_denoise(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Differentiable spatial smoothing proxy for Equation 16 (p in [0, 1])."""
    strength = p.view(-1, 1, 1, 1).clamp(0.0, 1.0)
    kernel = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    ) / 16.0
    kernel = kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    smooth = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="reflect"), kernel, groups=3)
    return ((1.0 - strength) * img + strength * smooth).clamp(0.0, 1.0)


def apply_sharpen_blur(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 17: p*I + (1-p)*I_blurred with p in [0, 2] and 1/13 kernel."""
    factor = p.view(-1, 1, 1, 1).clamp(0.0, 2.0)
    kernel = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    ) / 13.0
    kernel = kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    blurred = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="reflect"), kernel, groups=3)
    return (factor * img + (1.0 - factor) * blurred).clamp(0.0, 1.0)


def apply_tone_mapping(img: torch.Tensor, p: torch.Tensor, num_segments: int = 8) -> torch.Tensor:
    """Equation 18: monotonic piecewise-linear tone curve with L=8 slopes in [0.5, 2.0]."""
    slopes = 0.5 + 1.5 * torch.sigmoid(p.view(-1, num_segments))
    total = slopes.sum(dim=1, keepdim=True) + 1e-6
    out = torch.zeros_like(img)
    for k in range(num_segments):
        seg = (num_segments * img - float(k)).clamp(0.0, 1.0)
        out = out + seg * slopes[:, k].view(-1, 1, 1, 1)
    return (out / total.view(-1, 1, 1, 1)).clamp(0.0, 1.0)


def apply_contrast(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 19: cosine-luminance contrast adjustment with p in [-1, 1]."""
    alpha = p.view(-1, 1, 1, 1).clamp(-1.0, 1.0)
    lum = compute_luminance(img).clamp(1e-4, 1.0)
    enhanced = img * (0.5 * (1.0 - torch.cos(math.pi * lum)) / lum)
    return ((1.0 - alpha) * img + alpha * enhanced).clamp(0.0, 1.0)


def apply_saturation(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 21: HSV saturation boost with p in [0, 1]."""
    alpha = p.view(-1, 1, 1, 1).clamp(0.0, 1.0)
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]
    s_new = (s + (1.0 - s) * (0.5 - torch.abs(0.5 - v)) * 0.8).clamp(0.0, 1.0)
    rgb_sat = hsv_to_rgb(torch.cat([h, s_new, v], dim=1))
    return ((1.0 - alpha) * img + alpha * rgb_sat).clamp(0.0, 1.0)


def apply_desaturation(img: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Equation 22: luminance desaturation blend with p in [0, 1]."""
    alpha = p.view(-1, 1, 1, 1).clamp(0.0, 1.0)
    lum = compute_luminance(img).repeat(1, 3, 1, 1)
    return ((1.0 - alpha) * img + alpha * lum).clamp(0.0, 1.0)


def apply_cv_ad_patch_edit(
    patch_rgb: torch.Tensor,
    patch_blurred: torch.Tensor,
    amount: torch.Tensor,
) -> torch.Tensor:
    """Exact CV-AD patch intervention: RGB + amount * (RGB - Gaussian_sigma3(RGB)), clamped to [0, 1].

    `amount < 0` blurs (down to -1.0 = full blur), `amount > 0` sharpens (up to +1.0 = unsharp mask).
    """
    a = amount.view(-1, 1, 1, 1)
    return (patch_rgb + a * (patch_rgb - patch_blurred)).clamp(0.0, 1.0)


class DifferentiableISPPool(nn.Module):
    """Unified wrapper over all 10 differentiable AdaptiveISP modules."""

    def __init__(self) -> None:
        super().__init__()
        self.param_dims: Dict[str, int] = {
            "exposure": 1,
            "white_balance": 3,
            "ccm": 9,
            "gamma": 1,
            "denoise": 1,
            "sharpen_blur": 1,
            "tone_mapping": 8,
            "contrast": 1,
            "saturation": 1,
            "desaturation": 1,
        }

    def forward(self, img: torch.Tensor, module_name: str, raw_param: torch.Tensor) -> torch.Tensor:
        if module_name == "exposure":
            return apply_exposure(img, 3.5 * torch.tanh(raw_param[:, :1]))
        if module_name == "white_balance":
            return apply_white_balance(img, 0.5 * torch.tanh(raw_param[:, :3]))
        if module_name == "ccm":
            return apply_ccm(img, torch.tanh(raw_param[:, :9]))
        if module_name == "gamma":
            return apply_gamma(img, torch.tanh(raw_param[:, :1]))
        if module_name == "denoise":
            return apply_denoise(img, torch.sigmoid(raw_param[:, :1]))
        if module_name == "sharpen_blur":
            return apply_sharpen_blur(img, 2.0 * torch.sigmoid(raw_param[:, :1]))
        if module_name == "tone_mapping":
            return apply_tone_mapping(img, raw_param[:, :8])
        if module_name == "contrast":
            return apply_contrast(img, torch.tanh(raw_param[:, :1]))
        if module_name == "saturation":
            return apply_saturation(img, torch.sigmoid(raw_param[:, :1]))
        if module_name == "desaturation":
            return apply_desaturation(img, torch.sigmoid(raw_param[:, :1]))
        raise ValueError(f"Unknown ISP module: {module_name}")
