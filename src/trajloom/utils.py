"""Utility functions for TrajLoom."""

from __future__ import annotations

import torch


def logit_schedule(K: int, device: torch.device | None = None) -> torch.Tensor:
    """Generate logit-spaced timestep schedule in [0, 1].

    Used for K-step fine-tuning (Sec 3.3.3).

    Args:
        K: Number of steps
        device: Target device

    Returns:
        (K+1,) tensor of timesteps from 0 to 1
    """
    t = torch.linspace(0, 1, K + 1, device=device)
    # Logit transform for non-uniform spacing
    eps = 1e-4
    t_clamped = t.clamp(eps, 1 - eps)
    logits = torch.log(t_clamped / (1 - t_clamped))
    # Re-normalize to [0, 1]
    logits = logits - logits[0]
    logits = logits / logits[-1]
    return logits


def generate_synthetic_trajectories(
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    stride: int = 32,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic dense trajectory fields for testing.

    Args:
        batch_size: B
        num_frames: T
        height, width: Spatial dims
        stride: Grid stride
        device: Target device

    Returns:
        (traj_field, vis_mask)
        traj_field: (B, T, H, W, 2) coordinate field in [-1, 1]
        vis_mask: (B, T, H, W) binary visibility
    """
    if device is None:
        device = torch.device("cpu")

    Hc, Wc = height // stride, width // stride

    # Base grid of normalized coordinates
    gy = torch.linspace(-1, 1, Hc, device=device)
    gx = torch.linspace(-1, 1, Wc, device=device)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    base = torch.stack([grid_x, grid_y], dim=-1)  # (Hc, Wc, 2)

    # Generate smooth motion over time
    traj = base.unsqueeze(0).unsqueeze(0).expand(batch_size, num_frames, -1, -1, -1).clone()
    for t_idx in range(num_frames):
        phase = t_idx / max(num_frames - 1, 1)
        dx = 0.1 * torch.sin(torch.tensor(phase * 3.14159)) * torch.randn(
            batch_size, 1, 1, 1, device=device
        )
        dy = 0.05 * torch.cos(torch.tensor(phase * 2.0)) * torch.randn(
            batch_size, 1, 1, 1, device=device
        )
        traj[:, t_idx, :, :, 0] += dx.squeeze()
        traj[:, t_idx, :, :, 1] += dy.squeeze()

    traj = traj.clamp(-1, 1)

    # Visibility: mostly visible, some random occlusion
    vis = (torch.rand(batch_size, num_frames, Hc, Wc, device=device) > 0.1).float()

    return traj, vis
