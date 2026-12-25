"""Task-supervised visual trajectory reranker for the frozen DrivoR scorer."""
from __future__ import annotations
import torch
from torch import nn


def numeric_features(trajectories, ego, baseline, logits):
    n = len(trajectories)
    ego = ego[-1] if ego.ndim == 2 else ego
    scale = trajectories.new_tensor([30., 10., 3.14159265])
    xyz = (trajectories / scale).flatten(1)
    zero = torch.zeros((n, 1, 2), device=trajectories.device, dtype=trajectories.dtype)
    delta = torch.diff(torch.cat([zero, trajectories[:, :, :2]], 1), dim=1) / .5
    speed = delta.norm(dim=-1)
    initial_speed = ego[3].expand(n, 1)
    acceleration = torch.diff(torch.cat([initial_speed, speed], 1), dim=1) / .5
    heading = trajectories[:, :, 2]
    dh = torch.diff(torch.cat([torch.zeros_like(heading[:, :1]), heading], 1), dim=1)
    omega = torch.atan2(torch.sin(dh), torch.cos(dh)) / .5
    ego_scaled = ego / ego.new_tensor([10., 10., 3.14, 15., 15., 4., 4., 1., 1., 1., 1.])
    return torch.cat([xyz, delta.flatten(1) / 15, speed / 15, acceleration / 5, omega,
                      ego_scaled.expand(n, -1), (logits / 5).tanh(), (baseline / 20)[:, None]], -1).clamp(-20, 20)


class VisualTrajectoryReranker(nn.Module):
    def __init__(self, use_visual=True, numeric_dim=82):
        super().__init__()
        self.use_visual = use_visual
        self.numeric_dim = numeric_dim
        self.numeric = nn.Sequential(nn.LayerNorm(numeric_dim), nn.Linear(numeric_dim, 96), nn.GELU())
        if use_visual:
            self.visual = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(), nn.Dropout(.1))
        self.head = nn.Sequential(nn.Linear(224 if use_visual else 96, 128), nn.GELU(), nn.Dropout(.1),
                                  nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 9))

    def forward(self, numeric, global_, local):
        encoded = self.numeric(numeric)
        if self.use_visual:
            if global_.ndim == 1:
                global_ = global_.expand(len(local), -1)
            visual = self.visual(torch.cat([global_, local], -1))
            encoded = torch.cat([encoded, visual], -1)
        return self.head(encoded)


def calibrated_blend(baseline, predicted, native_baseline, native_predicted, alpha):
    # Positive affine normalization uses deployed native scores only, never labels.
    sigma = native_baseline.std(unbiased=False).clamp_min(.1)
    pred_sigma = native_predicted.std(unbiased=False).clamp_min(.02)
    calibrated = (predicted - native_predicted.mean()) / pred_sigma * sigma + native_baseline.mean()
    return baseline + alpha * (calibrated - baseline).clamp(-2 * sigma, 2 * sigma)
