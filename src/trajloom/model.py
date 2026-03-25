"""Full TrajLoom pipeline combining VAE and Flow components."""

from __future__ import annotations

import torch
import torch.nn as nn

from trajloom.encoding import compute_grid_anchors, decode_offsets, encode_offsets
from trajloom.flow import TrajLoomFlow
from trajloom.vae import TrajLoomVAE


class TrajLoom(nn.Module):
    """TrajLoom: Dense Future Trajectory Generation.

    Pipeline:
    1. Encode trajectories as grid-anchor offsets
    2. Encode past+future offsets with VAE to get latents
    3. Use flow matching to generate future latents from past
    4. Decode future latents to trajectory predictions
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        latent_channels: int = 16,
        num_heads: int = 4,
        vae_layers: int = 4,
        flow_layers: int = 4,
        temporal_stride: int = 4,
        sigma_init: float = 0.1,
        K: int = 8,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.temporal_stride = temporal_stride

        self.vae = TrajLoomVAE(
            hidden_dim=hidden_dim,
            latent_channels=latent_channels,
            num_heads=num_heads,
            num_layers=vae_layers,
            temporal_stride=temporal_stride,
        )
        self.flow = TrajLoomFlow(
            latent_channels=latent_channels,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=flow_layers,
            sigma_init=sigma_init,
            K=K,
        )

    def forward(
        self,
        traj_field: torch.Tensor,
        vis_mask: torch.Tensor,
        Tp: int,
        Hc: int,
        Wc: int,
    ) -> dict[str, torch.Tensor]:
        """Training forward pass.

        Args:
            traj_field: (B, T, Hc, Wc, 2) absolute trajectory coordinates
            vis_mask: (B, T, Hc, Wc) visibility mask
            Tp: number of past frames
            Hc, Wc: grid dimensions

        Returns:
            Dict with VAE outputs, flow losses, and predictions
        """
        B, T, _, _, _ = traj_field.shape
        S = Hc * Wc
        device = traj_field.device

        # Step 1: Grid-anchor offset encoding
        anchors = compute_grid_anchors(Hc, Wc, device)
        offset_field = encode_offsets(traj_field, anchors)

        # Step 2: VAE encode full sequence
        vae_out = self.vae(offset_field, vis_mask)

        # Step 3: Split latents into past and future
        T_lat = vae_out["T_lat"]
        z_full = vae_out["z"]  # (B, T_lat*S, C)
        z_reshaped = z_full.reshape(B, T_lat, S, self.latent_channels)

        T_lat_past = self.vae.compute_latent_T(Tp)
        T_lat_future = T_lat - T_lat_past

        if T_lat_future <= 0:
            T_lat_future = 1
            T_lat_past = T_lat - 1

        z_past = z_reshaped[:, :T_lat_past].reshape(B, T_lat_past * S, self.latent_channels)
        z_future = z_reshaped[:, T_lat_past:].reshape(
            B, T_lat_future * S, self.latent_channels
        )

        # Step 4: Flow matching
        # Boundary init from last past latent
        z_last = z_reshaped[:, T_lat_past - 1]  # (B, S, C)
        z_0 = self.flow.boundary_init(z_last)
        z_0 = z_0.unsqueeze(1).expand(B, T_lat_future, S, self.latent_channels)
        z_0 = z_0.reshape(B, T_lat_future * S, self.latent_channels)

        # Visibility tokens for future
        vis_future = vis_mask[:, Tp:]
        if vis_future.shape[1] > 0:
            vis_pooled = vis_future.reshape(B, vis_future.shape[1], S)
            # Pool temporally to match latent
            if vis_pooled.shape[1] > T_lat_future:
                vis_pooled = vis_pooled[:, :T_lat_future]
            elif vis_pooled.shape[1] < T_lat_future:
                pad_size = T_lat_future - vis_pooled.shape[1]
                vis_pooled = torch.nn.functional.pad(vis_pooled, (0, 0, 0, pad_size), value=1.0)
            vis_tokens = vis_pooled.reshape(B, T_lat_future * S)
        else:
            vis_tokens = torch.ones(B, T_lat_future * S, device=device)

        flow_losses = self.flow.compute_flow_loss(
            z_0, z_future, z_past, vis_tokens, T_lat_future, S
        )

        return {
            **vae_out,
            **flow_losses,
            "offset_field": offset_field,
            "anchors": anchors,
            "T_lat_past": T_lat_past,
            "T_lat_future": T_lat_future,
        }

    @torch.no_grad()
    def predict(
        self,
        traj_past: torch.Tensor,
        vis_past: torch.Tensor,
        Tx: int,
        Hc: int,
        Wc: int,
        num_sample_steps: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference: predict future trajectories from past observations.

        Args:
            traj_past: (B, Tp, Hc, Wc, 2) past trajectory coordinates
            vis_past: (B, Tp, Hc, Wc) past visibility
            Tx: number of future frames to predict
            Hc, Wc: grid dimensions
            num_sample_steps: ODE integration steps

        Returns:
            (pred_traj, pred_vis) future trajectory predictions
        """
        B, Tp = traj_past.shape[:2]
        S = Hc * Wc
        device = traj_past.device

        anchors = compute_grid_anchors(Hc, Wc, device)
        offset_past = encode_offsets(traj_past, anchors)

        # Encode past
        z_past, _, _, T_lat_past, _ = self.vae.encode(offset_past, vis_past)

        # Boundary init
        z_past_reshaped = z_past.reshape(B, T_lat_past, S, self.latent_channels)
        z_last = z_past_reshaped[:, -1]  # (B, S, C)
        z_0 = self.flow.boundary_init(z_last)

        T_lat_future = self.vae.compute_latent_T(Tx)
        z_0_expanded = z_0.unsqueeze(1).expand(B, T_lat_future, S, self.latent_channels)
        z_0_flat = z_0_expanded.reshape(B, T_lat_future * S, self.latent_channels)

        # Sample future latent via flow
        z_future = self.flow.sample(z_0_flat, z_past, num_sample_steps, T_lat_future, S)

        # Decode
        offset_hat, vis_logits = self.vae.decode(z_future, T_lat_future, S, Tx, Hc, Wc)

        # Convert back to absolute coordinates
        pred_traj = decode_offsets(offset_hat, anchors)
        pred_vis = torch.sigmoid(vis_logits)

        return pred_traj, pred_vis
