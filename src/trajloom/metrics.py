"""Evaluation metrics for TrajLoom (Section 4.1.6).

Implements:
- VEPE: Visibility-masked Endpoint Error
- FlowSmoothTV: Flow Total Variation (spatial tearing)
- DivCurlEnergy: Divergence + Curl energy (local instability)
- FVMD: Frechet Video Motion Distance (placeholder)
"""

from __future__ import annotations

import torch


def vepe(
    pred: torch.Tensor,
    gt: torch.Tensor,
    vis: torch.Tensor,
) -> torch.Tensor:
    """Visibility-masked Endpoint Error.

    VEPE = sum(v * ||p_hat - p||_2) / sum(v)

    Args:
        pred: (B, T, Hc, Wc, 2) predicted trajectories
        gt: (B, T, Hc, Wc, 2) ground truth trajectories
        vis: (B, T, Hc, Wc) visibility mask

    Returns:
        Scalar VEPE
    """
    epe = ((pred - gt) ** 2).sum(dim=-1).sqrt()  # (B, T, Hc, Wc)
    vis_sum = vis.sum().clamp(min=1.0)
    return (epe * vis).sum() / vis_sum


def flow_smooth_tv(traj: torch.Tensor) -> torch.Tensor:
    """Flow Total Variation measuring spatial tearing.

    FlowTV = (1/(T-1)) * sum(TV_x(t) + TV_y(t))

    Computed from frame-to-frame flow fields.

    Args:
        traj: (B, T, Hc, Wc, 2) trajectory field

    Returns:
        Scalar FlowTV (lower is better)
    """
    # Compute flow: f(t) = traj(t+1) - traj(t)
    flow = traj[:, 1:] - traj[:, :-1]  # (B, T-1, Hc, Wc, 2)

    T_minus_1 = flow.shape[1]
    if T_minus_1 == 0:
        return torch.tensor(0.0, device=traj.device)

    # Total variation in x direction
    tv_x = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean(dim=[2, 3, 4])
    # Total variation in y direction
    tv_y = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean(dim=[2, 3, 4])

    return ((tv_x + tv_y).sum(dim=1) / T_minus_1).mean()


def div_curl_energy(traj: torch.Tensor) -> torch.Tensor:
    """Divergence + Curl energy measuring local instability.

    DivCurlE = (1/(T-1)) * mean(div^2 + curl^2)

    Args:
        traj: (B, T, Hc, Wc, 2) trajectory field

    Returns:
        Scalar DivCurlE (lower is better)
    """
    flow = traj[:, 1:] - traj[:, :-1]  # (B, T-1, Hc, Wc, 2)
    T_minus_1 = flow.shape[1]
    if T_minus_1 == 0:
        return torch.tensor(0.0, device=traj.device)

    fx = flow[..., 0]  # (B, T-1, Hc, Wc) x-component
    fy = flow[..., 1]  # y-component

    # Spatial derivatives (finite differences)
    # df_x/dx and df_y/dy for divergence
    dfx_dx = fx[:, :, :, 1:] - fx[:, :, :, :-1]
    dfy_dy = fy[:, :, 1:, :] - fy[:, :, :-1, :]

    # df_y/dx and df_x/dy for curl
    dfy_dx = fy[:, :, :, 1:] - fy[:, :, :, :-1]
    dfx_dy = fx[:, :, 1:, :] - fx[:, :, :-1, :]

    # Compute on overlapping region
    min_h = min(dfx_dx.shape[2], dfy_dy.shape[2])
    min_w = min(dfx_dx.shape[3], dfy_dy.shape[3])

    dfx_dx = dfx_dx[:, :, :min_h, :min_w]
    dfy_dy = dfy_dy[:, :, :min_h, :min_w]
    dfy_dx = dfy_dx[:, :, :min_h, :min_w]
    dfx_dy = dfx_dy[:, :, :min_h, :min_w]

    div = dfx_dx + dfy_dy
    curl = dfy_dx - dfx_dy

    energy = (div**2 + curl**2).mean(dim=[2, 3])
    return (energy.sum(dim=1) / T_minus_1).mean()


def fvmd_placeholder(
    pred_traj: torch.Tensor,
    gt_traj: torch.Tensor,
) -> torch.Tensor:
    """Placeholder for FVMD (Frechet Video Motion Distance).

    Full FVMD requires a pretrained motion feature extractor.
    This placeholder computes a simple distributional distance.

    Args:
        pred_traj: (B, T, Hc, Wc, 2)
        gt_traj: (B, T, Hc, Wc, 2)

    Returns:
        Scalar distance
    """
    # Flatten spatial dims and compute mean/cov stats
    pred_flat = pred_traj.reshape(pred_traj.shape[0], -1)
    gt_flat = gt_traj.reshape(gt_traj.shape[0], -1)

    mu_pred = pred_flat.mean(dim=0)
    mu_gt = gt_flat.mean(dim=0)

    return (mu_pred - mu_gt).pow(2).mean()
