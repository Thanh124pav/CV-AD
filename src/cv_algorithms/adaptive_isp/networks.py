"""Policy and Value networks following AdaptiveISP (NeurIPS 2024, Appendix C.1, Figs. 10 & 12).

Architecture faithfully mirrors Figure 10:
  - 4 Conv-BN-LeakyReLU(0.2) blocks (k=4, s=2, p=1; channels 32 -> 64 -> 128 -> 256) on 64x64 RGB
  - Extra state channels (EC): module/patch usage record + normalized stage channel
  - Value network additionally receives luminance, contrast, and saturation summary channels (Fig. 12)
  - Decomposed policy heads:
      * pi_M: discrete softmax over patches (0..K-1) + STOP action
      * pi_Theta: action-level distribution over the 4 non-zero edit levels {-1.0, -0.5, +0.5, +1.0}
        conditioned on the selected patch (or 2-level {-1.0, +1.0} on 3^5 exact cube)
  - Optionally fuses frozen DINOv2 + classical CV patch descriptors with the live 64x64 CNN features.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.cv_algorithms.adaptive_isp.isp_modules import compute_luminance, rgb_to_hsv


class AdaptiveISPCNNBackbone(nn.Module):
    """Exact Figure 10 4-layer Conv-BN-LeakyReLU feature extractor for 64x64 inputs."""

    def __init__(self, in_channels: int, out_dim: int = 128, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # 64 -> 32 -> 16 -> 8 -> 4 -> flatten 256*4*4 = 4096 (or adaptive avg pool -> 256*2*2)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(256 * 2 * 2, out_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.conv(x)).flatten(1)
        return self.fc(self.drop(h))


def compute_value_extra_stats(patches_rgb: torch.Tensor) -> torch.Tensor:
    """Compute AdaptiveISP Figure 12 extra channels: mean luminance, contrast, saturation per patch.

    Args:
        patches_rgb: `(B, K, 3, H, W)` in `[0, 1]`.
    Returns:
        `(B, K, 3)` summary tensor `(luminance, contrast, saturation)`.
    """
    b, k, c, h, w = patches_rgb.shape
    flat = patches_rgb.reshape(b * k, c, h, w)
    lum = compute_luminance(flat)
    lum_mean = lum.mean(dim=(2, 3))
    contrast = lum.std(dim=(2, 3))
    sat = rgb_to_hsv(flat)[:, 1:2].mean(dim=(2, 3))
    return torch.cat([lum_mean, contrast, sat], dim=-1).view(b, k, 3)


class AdaptiveISPActorCritic(nn.Module):
    """Joint Policy (pi_M, pi_Theta) and Value (V) network for 5-patch sequential AdaptiveISP.

    Each of the K=5 patches passes through the Figure 10 Conv-BN-LReLU encoder augmented with
    its usage channel, current edit level, and stage channel, fused with optional DINOv2+CV
    patch descriptors and cross-patch self-attention so the policy captures multi-patch interactions.
    """

    def __init__(
        self,
        num_patches: int = 5,
        num_levels: int = 4,
        aux_feat_dim: int = 0,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.num_levels = num_levels
        self.aux_feat_dim = aux_feat_dim

        # Per-patch Policy CNN input: 3 RGB + 1 used + 1 current_amount + 1 stage = 6 channels
        self.policy_cnn = AdaptiveISPCNNBackbone(in_channels=6, out_dim=hidden_dim, dropout=dropout)
        # Per-patch Value CNN input: 6 + 3 (luminance, contrast, saturation per Fig. 12) = 9 channels
        self.value_cnn = AdaptiveISPCNNBackbone(in_channels=9, out_dim=hidden_dim, dropout=0.0)

        in_fuse = hidden_dim + aux_feat_dim + 3  # +3 = [used, current_amount, stage]
        self.policy_proj = nn.Sequential(
            nn.LayerNorm(in_fuse),
            nn.Linear(in_fuse, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.value_proj = nn.Sequential(
            nn.LayerNorm(in_fuse + 3),  # +3 = lum, contrast, sat
            nn.Linear(in_fuse + 3, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Lightweight cross-patch attention (captures 2nd..5th-order patch interactions!)
        self.policy_attn = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.value_attn = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )

        # Policy Head 1 (pi_M): score per patch (K) — matches official OpenImagingLab/AdaptiveISP
        # (no global STOP logit that collapses early; `keep` = 0.0 is an explicit level in pi_Theta)
        self.patch_logit_head = nn.Linear(hidden_dim, 1)

        # Policy Head 2 (pi_Theta): 5-level action distribution {-1.0, -0.5, 0.0, +0.5, +1.0} per patch
        self.level_logit_head = nn.Linear(hidden_dim, num_levels)

        # Critic Head (V): scalar state value
        self.value_head = nn.Linear(hidden_dim, 1)

    def _build_spatial_inputs(
        self,
        patches_rgb: torch.Tensor,
        used_mask: torch.Tensor,
        current_amounts: torch.Tensor,
        stage_frac: torch.Tensor,
        extra_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, k, _, h, w = patches_rgb.shape
        used_ch = used_mask.view(b, k, 1, 1, 1).expand(b, k, 1, h, w)
        amt_ch = current_amounts.view(b, k, 1, 1, 1).expand(b, k, 1, h, w)
        stg_ch = stage_frac.view(b, 1, 1, 1, 1).expand(b, k, 1, h, w)
        parts = [patches_rgb, used_ch, amt_ch, stg_ch]
        if extra_stats is not None:
            parts.append(extra_stats.view(b, k, 3, 1, 1).expand(b, k, 3, h, w))
        return torch.cat(parts, dim=2).reshape(b * k, -1, h, w)

    def forward(
        self,
        patches_rgb: torch.Tensor,
        used_mask: torch.Tensor,
        current_amounts: torch.Tensor,
        stage_frac: torch.Tensor,
        aux_feats: torch.Tensor | None = None,
        mask_used_patches: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(module_logits [B, K+1], level_logits [B, K, num_levels], value [B])`."""
        b, k, _, _, _ = patches_rgb.shape
        state_vec = torch.stack(
            [used_mask, current_amounts, stage_frac.view(b, 1).expand(b, k)], dim=-1
        )  # (B, K, 3)

        # Policy stream
        p_in = self._build_spatial_inputs(patches_rgb, used_mask, current_amounts, stage_frac)
        p_cnn = self.policy_cnn(p_in).view(b, k, -1)
        p_cat = [p_cnn, state_vec]
        if aux_feats is not None and self.aux_feat_dim > 0:
            p_cat.append(aux_feats)
        p_tok = self.policy_attn(self.policy_proj(torch.cat(p_cat, dim=-1)))  # (B, K, H)

        patch_logits = self.patch_logit_head(p_tok).squeeze(-1)  # (B, K)
        if mask_used_patches:
            # Hard-mask already-edited patches to mirror AdaptiveISP's reuse constraint
            patch_logits = patch_logits.masked_fill(used_mask > 0.5, -1e4)
        module_logits = patch_logits  # (B, K)
        level_logits = self.level_logit_head(p_tok)  # (B, K, num_levels)

        # Value stream (with Fig. 12 luminance/contrast/saturation channels)
        stats = compute_value_extra_stats(patches_rgb)
        v_in = self._build_spatial_inputs(patches_rgb, used_mask, current_amounts, stage_frac, stats)
        v_cnn = self.value_cnn(v_in).view(b, k, -1)
        v_cat = [v_cnn, state_vec, stats]
        if aux_feats is not None and self.aux_feat_dim > 0:
            v_cat.append(aux_feats)
        v_tok = self.value_attn(self.value_proj(torch.cat(v_cat, dim=-1)))
        value = self.value_head(v_tok.mean(dim=1)).squeeze(-1)  # (B,)

        return module_logits, level_logits, value
