"""Full-image 10-module AdaptiveISP Actor-Critic agent for online frozen-DrivoR training (GPU).

Faithfully implements OpenImagingLab/AdaptiveISP (NeurIPS 2024, Fig. 2, Fig. 10, Fig. 12,
Appendices B & C):
  - Policy & Value CNNs operate on downsampled 64x64 4-camera RGB + module usage channels (10)
    + stage channel (1) (+ 3 luminance/contrast/saturation channels for Value network).
  - pi_M selects 1 of 10 differentiable ISP modules per stage (with reuse masking).
  - pi_Theta predicts continuous parameters for the chosen ISP module and receives exact gradients
    through the differentiable ISP filter + frozen DrivoR trajectory scorer.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.cv_algorithms.adaptive_isp.isp_modules import (
    DifferentiableISPPool,
    ISP_MODULE_COSTS,
    ISP_MODULE_NAMES,
    compute_luminance,
    rgb_to_hsv,
)
from src.cv_algorithms.adaptive_isp.networks import AdaptiveISPCNNBackbone


def _frame_extra_stats(img_4cam_64: torch.Tensor) -> torch.Tensor:
    """Compute Figure 12 global luminance, contrast, saturation per camera `(B, 4, 3)`."""
    b, c_cam, ch, h, w = img_4cam_64.shape
    flat = img_4cam_64.reshape(b * c_cam, ch, h, w)
    lum = compute_luminance(flat)
    lum_mean = lum.mean(dim=(2, 3))
    contrast = lum.std(dim=(2, 3))
    sat = rgb_to_hsv(flat)[:, 1:2].mean(dim=(2, 3))
    return torch.cat([lum_mean, contrast, sat], dim=-1).view(b, c_cam, 3)


class OnlineAdaptiveISPAgent(nn.Module):
    """End-to-end AdaptiveISP agent over 4-camera driving frames and 10 differentiable ISP modules."""

    def __init__(
        self,
        num_cameras: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        per_camera_params: bool = False,
    ) -> None:
        super().__init__()
        self.num_cameras = num_cameras
        self.num_modules = len(ISP_MODULE_NAMES)
        self.per_camera_params = per_camera_params
        self.isp_pool = DifferentiableISPPool()

        # Policy input channels per camera: 3 RGB + 10 use + 1 stage = 14 (exact Fig. 12)
        p_in_ch = 3 + self.num_modules + 1
        # Value input channels per camera: 3 RGB + 10 use + 1 stage + 3 (lum, contrast, sat) = 17
        v_in_ch = p_in_ch + 3

        self.policy_backbone = AdaptiveISPCNNBackbone(in_channels=p_in_ch, out_dim=hidden_dim, dropout=dropout)
        self.value_backbone = AdaptiveISPCNNBackbone(in_channels=v_in_ch, out_dim=hidden_dim, dropout=0.0)

        # Module selector head pi_M (softmax over 10 ISP modules)
        self.module_head = nn.Linear(hidden_dim, self.num_modules)

        # Dedicated parameter prediction head pi_Theta for each of the 10 ISP modules
        self.param_heads = nn.ModuleDict({
            name: nn.Linear(hidden_dim, dim)
            for name, dim in self.isp_pool.param_dims.items()
        })
        # Initialize parameter heads near zero so initial ISP transforms start close to identity
        for head in self.param_heads.values():
            nn.init.normal_(head.weight, std=1e-2)
            nn.init.zeros_(head.bias)

        # Critic head V(s)
        self.value_head = nn.Linear(hidden_dim, 1)

        costs = [ISP_MODULE_COSTS[n] for n in ISP_MODULE_NAMES]
        self.register_buffer("module_costs", torch.tensor(costs, dtype=torch.float32))

    def _downsample_4cam(self, rgb_4cam: torch.Tensor) -> torch.Tensor:
        """Downsample `(B, 4, 3, H, W)` -> `(B, 4, 3, 64, 64)`."""
        b, n_cam, ch, h, w = rgb_4cam.shape
        down = nn.functional.adaptive_avg_pool2d(rgb_4cam.reshape(b * n_cam, ch, h, w), (64, 64))
        return down.view(b, n_cam, ch, 64, 64)

    def forward_policy_value(
        self,
        rgb_4cam: torch.Tensor,
        used_mask: torch.Tensor,
        stage_frac: torch.Tensor,
        mask_used: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Predict `(module_logits [B, 10], raw_params_dict, value [B])` from current 4-camera RGB."""
        b, n_cam, _, _, _ = rgb_4cam.shape
        down = self._downsample_4cam(rgb_4cam)  # (B, 4, 3, 64, 64)

        use_ch = used_mask.view(b, 1, self.num_modules, 1, 1).expand(b, n_cam, self.num_modules, 64, 64)
        stg_ch = stage_frac.view(b, 1, 1, 1, 1).expand(b, n_cam, 1, 64, 64)

        # Policy stream
        p_in = torch.cat([down, use_ch, stg_ch], dim=2).reshape(b * n_cam, -1, 64, 64)
        p_feat_cam = self.policy_backbone(p_in).view(b, n_cam, -1)  # (B, 4, H)
        p_feat_global = p_feat_cam.mean(dim=1)  # (B, H)

        module_logits = self.module_head(p_feat_global)  # (B, 10)
        if mask_used:
            module_logits = module_logits.masked_fill(used_mask > 0.5, -1e4)

        param_src = p_feat_cam if self.per_camera_params else p_feat_global
        raw_params = {name: head(param_src) for name, head in self.param_heads.items()}

        # Value stream (with Fig. 12 luminance, contrast, saturation channels)
        stats = _frame_extra_stats(down)  # (B, 4, 3)
        stat_ch = stats.view(b, n_cam, 3, 1, 1).expand(b, n_cam, 3, 64, 64)
        v_in = torch.cat([down, use_ch, stg_ch, stat_ch], dim=2).reshape(b * n_cam, -1, 64, 64)
        v_feat = self.value_backbone(v_in).view(b, n_cam, -1).mean(dim=1)
        value = self.value_head(v_feat).squeeze(-1)  # (B,)

        return module_logits, raw_params, value

    def apply_selected_module(
        self,
        rgb_4cam: torch.Tensor,
        module_idx: int,
        raw_params: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Apply differentiable ISP module `ISP_MODULE_NAMES[module_idx]` to full-res `(B, 4, 3, H, W)`."""
        name = ISP_MODULE_NAMES[module_idx]
        b, n_cam, ch, h, w = rgb_4cam.shape
        flat_img = rgb_4cam.reshape(b * n_cam, ch, h, w)
        p = raw_params[name]
        if self.per_camera_params:
            flat_p = p.reshape(b * n_cam, -1)
        else:
            flat_p = p.unsqueeze(1).expand(b, n_cam, -1).reshape(b * n_cam, -1)
        out = self.isp_pool(flat_img, name, flat_p)
        return out.view(b, n_cam, ch, h, w)
