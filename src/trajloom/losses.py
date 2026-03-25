"""Loss functions for TrajLoom.

Implements:
- Visibility-masked reconstruction (Huber) loss
- Temporal velocity matching loss
- Multiscale spatial neighbor consistency loss
- KL divergence
- Flow matching loss
- On-policy K-step losses (rollout + consistency)
"""

from __future__ import annotations

import torch


def huber_loss(pred: torch.Tensor, target: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Element-wise Huber loss."""
    diff = pred - target
    abs_diff = diff.abs()
    quadratic = torch.clamp(abs_diff, max=delta)
    linear = abs_diff - quadratic
    return 0.5 * quadratic**2 + delta * linear


def reconstruction_loss(
    offset_hat: torch.Tensor,
    offset_gt: torch.Tensor,
    vis_mask: torch.Tensor,
) -> torch.Tensor:
    """Visibility-masked reconstruction loss (Eq. in Sec 3.2).

    L_rec = sum w(t,p) * rho(hat_x - x) where w = m / sum(m)
    """
    # offset_hat, offset_gt: (B, T, Hc, Wc, 2)
    # vis_mask: (B, T, Hc, Wc)
    mask = vis_mask.unsqueeze(-1)  # (B, T, Hc, Wc, 1)
    mask_sum = mask.sum().clamp(min=1.0)
    weights = mask / mask_sum

    per_elem = huber_loss(offset_hat, offset_gt)
    return (weights * per_elem).sum()


def temporal_velocity_loss(
    offset_hat: torch.Tensor,
    offset_gt: torch.Tensor,
    vis_mask: torch.Tensor,
) -> torch.Tensor:
    """Temporal velocity matching loss.

    L_temporal = mean |delta_hat - delta_gt| where delta = x(t) - x(t-1)
    weighted by pair mask m(t)*m(t-1)
    """
    delta_hat = offset_hat[:, 1:] - offset_hat[:, :-1]  # (B, T-1, Hc, Wc, 2)
    delta_gt = offset_gt[:, 1:] - offset_gt[:, :-1]

    pair_mask = vis_mask[:, 1:] * vis_mask[:, :-1]  # (B, T-1, Hc, Wc)
    pair_mask = pair_mask.unsqueeze(-1)
    mask_sum = pair_mask.sum().clamp(min=1.0)

    return ((delta_hat - delta_gt).abs() * pair_mask).sum() / mask_sum


def spatial_neighbor_loss(
    offset_hat: torch.Tensor,
    offset_gt: torch.Tensor,
    vis_mask: torch.Tensor,
    hops: tuple[int, ...] = (1, 2, 4),
) -> torch.Tensor:
    """Multiscale spatial neighbor consistency loss.

    L_spatial = weighted average over hop distances delta in {1, 2, 4}
    alpha_delta = 1/delta
    """
    total_loss = torch.tensor(0.0, device=offset_hat.device)
    total_weight = 0.0

    for hop in hops:
        alpha = 1.0 / hop

        # Horizontal neighbors
        if offset_hat.shape[3] > hop:
            dh_hat = offset_hat[:, :, :, hop:] - offset_hat[:, :, :, :-hop]
            dh_gt = offset_gt[:, :, :, hop:] - offset_gt[:, :, :, :-hop]
            mask_h = vis_mask[:, :, :, hop:] * vis_mask[:, :, :, :-hop]
            mask_h = mask_h.unsqueeze(-1)
            ms = mask_h.sum().clamp(min=1.0)
            total_loss = total_loss + alpha * ((dh_hat - dh_gt).abs() * mask_h).sum() / ms

        # Vertical neighbors
        if offset_hat.shape[2] > hop:
            dv_hat = offset_hat[:, :, hop:] - offset_hat[:, :, :-hop]
            dv_gt = offset_gt[:, :, hop:] - offset_gt[:, :, :-hop]
            mask_v = vis_mask[:, :, hop:] * vis_mask[:, :, :-hop]
            mask_v = mask_v.unsqueeze(-1)
            ms = mask_v.sum().clamp(min=1.0)
            total_loss = total_loss + alpha * ((dv_hat - dv_gt).abs() * mask_v).sum() / ms

        total_weight += alpha

    return total_loss / max(total_weight, 1e-8)


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence D_KL(q(z|x) || N(0, I))."""
    return -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())


def vae_loss(
    offset_hat: torch.Tensor,
    offset_gt: torch.Tensor,
    vis_mask: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 5e-5,
    lambda_temporal: float = 0.1,
    lambda_spatial: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Complete VAE loss (Sec 3.2).

    L_vae = L_rec + L_st + beta * D_KL
    L_st = lambda_t * L_temporal + lambda_s * L_spatial
    """
    l_rec = reconstruction_loss(offset_hat, offset_gt, vis_mask)
    l_temp = temporal_velocity_loss(offset_hat, offset_gt, vis_mask)
    l_spat = spatial_neighbor_loss(offset_hat, offset_gt, vis_mask)
    l_kl = kl_divergence(mean, logvar)

    l_st = lambda_temporal * l_temp + lambda_spatial * l_spat
    total = l_rec + l_st + beta * l_kl

    return {
        "total": total,
        "reconstruction": l_rec,
        "temporal": l_temp,
        "spatial": l_spat,
        "kl": l_kl,
    }


def flow_matching_loss(
    v_pred: torch.Tensor,
    u_target: torch.Tensor,
    vis_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Visibility-weighted flow-matching loss (Sec 3.3.2).

    L_fm = E[sum w(k,n) ||v_theta - u_t||^2]
    """
    diff_sq = (v_pred - u_target).pow(2).sum(dim=-1)  # (B, T*S)

    if vis_tokens is not None:
        w = vis_tokens / vis_tokens.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return (w * diff_sq).sum(dim=-1).mean()
    return diff_sq.mean()


def kstep_rollout_loss(
    v_preds: list[torch.Tensor],
    z_tildes: list[torch.Tensor],
    z_0: torch.Tensor,
    z_1: torch.Tensor,
    timesteps: torch.Tensor,
    vis_tokens: torch.Tensor | None = None,
    w1: float = 1.0,
    w0: float = 0.5,
) -> torch.Tensor:
    """On-policy K-step rollout loss (Sec 3.3.3).

    L_k-step = (1/K) sum [w1*||v - v^(1)||^2 + w0*||v - v^(0)||^2]
    """
    K = len(v_preds)
    total = torch.tensor(0.0, device=z_0.device)

    for i in range(K):
        ti = timesteps[i]
        v_i = v_preds[i]
        z_tilde_i = z_tildes[i]

        # Endpoint-consistent targets
        v_target_1 = (z_1 - z_tilde_i) / (1 - ti).clamp(min=1e-6)
        v_target_0 = (z_tilde_i - z_0) / ti.clamp(min=1e-6)

        loss_1 = flow_matching_loss(v_i, v_target_1, vis_tokens)
        loss_0 = flow_matching_loss(v_i, v_target_0, vis_tokens)
        total = total + w1 * loss_1 + w0 * loss_0

    return total / K


def kstep_consistency_loss(
    v_preds: list[torch.Tensor],
    z_tildes: list[torch.Tensor],
    z_0: torch.Tensor,
    timesteps: torch.Tensor,
    vis_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Endpoint-consistency loss (Sec 3.3.3).

    Penalizes drift of projected endpoints across consecutive rollout steps.
    """
    K = len(v_preds)
    if K < 2:
        return torch.tensor(0.0, device=z_0.device)

    total = torch.tensor(0.0, device=z_0.device)
    prev_z1_hat = None
    prev_z0_hat = None

    for i in range(K):
        ti = timesteps[i]
        v_i = v_preds[i]
        z_tilde_i = z_tildes[i]

        z1_hat = z_tilde_i + (1 - ti) * v_i
        z0_hat = z_tilde_i - ti * v_i

        if i > 0 and prev_z1_hat is not None and prev_z0_hat is not None:
            total = total + flow_matching_loss(z1_hat, prev_z1_hat.detach(), vis_tokens)
            total = total + flow_matching_loss(z0_hat, prev_z0_hat.detach(), vis_tokens)

        prev_z1_hat = z1_hat
        prev_z0_hat = z0_hat

    return total / max(K - 1, 1)
