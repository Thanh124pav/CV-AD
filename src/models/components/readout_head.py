"""Frozen-feature readout architectures for trajectory scoring."""

from __future__ import annotations

import torch
from torch import nn


class ReadoutHead(nn.Module):
    """Matched-capacity readout over concatenated global + local frozen backbone features."""

    def __init__(
        self,
        feature_dim: int = 768,
        vis_hidden_dim: int = 128,
        traj_ego_dim: int = 35,
        out_dim: int = 9,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, vis_hidden_dim),
            nn.ReLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(vis_hidden_dim + traj_ego_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(
        self,
        global_feat: torch.Tensor,
        local_feat: torch.Tensor,
        traj: torch.Tensor,
        ego: torch.Tensor,
    ) -> torch.Tensor:
        vis = self.net(torch.cat([global_feat, local_feat], dim=-1))
        if ego.ndim == 1:
            ego = ego.expand(len(traj), -1)
        tau = traj.flatten(-2) / traj.new_tensor([30.0, 10.0, 3.14159265] * 8)
        eg = ego / ego.new_tensor([10.0, 10.0, 3.14, 15.0, 15.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0])
        return self.out(torch.cat([vis, tau, eg], dim=-1))


class TokenHead(nn.Module):
    """Token-depth readout for GTRS visual-depth and DrivoR decoder-prefix features."""

    def __init__(
        self,
        token_dim: int = 256,
        traj_ego_dim: int = 35,
        out_dim: int = 9,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(token_dim)
        self.net = nn.Sequential(
            nn.Linear(token_dim + traj_ego_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(
        self,
        token_feat: torch.Tensor,
        traj: torch.Tensor,
        ego: torch.Tensor,
    ) -> torch.Tensor:
        if ego.ndim == 1:
            ego = ego.expand(len(traj), -1)
        tau = traj.flatten(-2) / traj.new_tensor([30.0, 10.0, 3.14159] * 8)
        eg = ego / ego.new_tensor([10.0, 10.0, 3.14, 15.0, 15.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0])
        return self.net(torch.cat([self.norm(token_feat), tau, eg], dim=-1))
