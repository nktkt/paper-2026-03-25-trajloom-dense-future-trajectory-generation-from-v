"""TrajLoom-Flow (Section 3.3).

Generates future trajectory latents via conditional flow matching with
boundary-anchored initialization and on-policy K-step fine-tuning.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trajloom.latte import LatteStack
from trajloom.utils import logit_schedule


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device, dtype=torch.float32)
            * (torch.log(torch.tensor(10000.0)) / half)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class HistoryFusion(nn.Module):
    """Token-aligned history fusion module (Sec 3.3.1).

    Injects past trajectory latents into the velocity network.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(
        self, x: torch.Tensor, z_past: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T*S, D) current tokens
            z_past: (B, D_past) or (B, T_p*S, D_past) history latent

        Returns:
            (B, T*S, D) fused tokens
        """
        h = self.proj(z_past)
        if h.dim() == 2:
            h = h.unsqueeze(1).expand_as(x)
        elif h.shape[1] != x.shape[1]:
            # Pool history to match sequence length
            h = F.adaptive_avg_pool1d(h.transpose(1, 2), x.shape[1]).transpose(1, 2)

        gate = self.gate(torch.cat([x, h], dim=-1))
        return x + gate * h


class VelocityNetwork(nn.Module):
    """Velocity prediction network v_theta(z_t, t, c).

    Predicts the velocity field for flow matching.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(latent_channels, hidden_dim)
        self.t_embed = TimestepEmbedder(hidden_dim)
        self.history_fusion = HistoryFusion(hidden_dim)
        self.latte = LatteStack(hidden_dim, num_heads, num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, latent_channels)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        z_past: torch.Tensor | None = None,
        T_lat: int = 1,
        S: int = 1,
    ) -> torch.Tensor:
        """
        Args:
            z_t: (B, T_lat*S, C) noisy latent at time t
            t: (B,) diffusion timestep in [0, 1]
            z_past: (B, T_p_lat*S, C) history latent (optional)
            T_lat: latent temporal length
            S: spatial tokens

        Returns:
            (B, T_lat*S, C) predicted velocity
        """
        x = self.input_proj(z_t)  # (B, T*S, D)
        t_emb = self.t_embed(t)  # (B, D)

        # Add timestep embedding
        x = x + t_emb.unsqueeze(1)

        # History fusion
        if z_past is not None:
            z_past_proj = self.input_proj(z_past)
            x = self.history_fusion(x, z_past_proj)

        x = self.latte(x, T_lat, S)
        x = self.norm(x)
        return self.output_proj(x)


class TrajLoomFlow(nn.Module):
    """TrajLoom-Flow: conditional flow matching for trajectory generation."""

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        sigma_init: float = 0.1,
        sigma_tube: float = 0.05,
        K: int = 8,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.sigma_init = sigma_init
        self.sigma_tube = sigma_tube
        self.K = K

        self.velocity_net = VelocityNetwork(
            latent_channels, hidden_dim, num_heads, num_layers
        )

    def boundary_init(self, z_last_past: torch.Tensor) -> torch.Tensor:
        """Boundary-anchored initialization (Sec 3.3.1).

        z_0(k,n) = z(-1,n) + sigma_0 * eta, eta ~ N(0, I)

        Args:
            z_last_past: (B, S, C) last timestep of past latent

        Returns:
            (B, T_fut*S, C) initialized future latent
        """
        B, S, C = z_last_past.shape
        # Repeat last frame as initialization for future
        z_init = z_last_past.unsqueeze(1)  # (B, 1, S, C)
        noise = torch.randn_like(z_init) * self.sigma_init
        return (z_init + noise).reshape(B, S, C)

    def interpolate(
        self, z_0: torch.Tensor, z_1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Linear interpolation with tube noise.

        z_t = (1-t)*z_0 + t*z_1 + sigma*eps
        """
        t_expanded = t.reshape(-1, 1, 1)
        z_t = (1 - t_expanded) * z_0 + t_expanded * z_1
        noise = torch.randn_like(z_t) * self.sigma_tube
        return z_t + noise

    def compute_flow_loss(
        self,
        z_0: torch.Tensor,
        z_1: torch.Tensor,
        z_past: torch.Tensor | None = None,
        vis_tokens: torch.Tensor | None = None,
        T_lat: int = 1,
        S: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Compute flow matching training loss.

        Args:
            z_0: (B, T_lat*S, C) boundary-initialized latent
            z_1: (B, T_lat*S, C) target future latent
            z_past: (B, ..., C) history latent
            vis_tokens: (B, T_lat*S) visibility weights
            T_lat, S: dimensions

        Returns:
            Dict with fm_loss and optionally k-step losses
        """
        B = z_0.shape[0]
        device = z_0.device

        # Sample random timestep
        t = torch.rand(B, device=device)
        z_t = self.interpolate(z_0, z_1, t)
        u_t = z_1 - z_0  # target velocity

        v_pred = self.velocity_net(z_t, t, z_past, T_lat, S)

        from trajloom.losses import flow_matching_loss
        fm_loss = flow_matching_loss(v_pred, u_t, vis_tokens)

        return {"fm_loss": fm_loss}

    def kstep_rollout(
        self,
        z_0: torch.Tensor,
        z_1: torch.Tensor,
        z_past: torch.Tensor | None = None,
        vis_tokens: torch.Tensor | None = None,
        T_lat: int = 1,
        S: int = 1,
    ) -> dict[str, torch.Tensor]:
        """On-policy K-step fine-tuning (Sec 3.3.3).

        Returns K-step rollout loss + consistency loss.
        """
        device = z_0.device
        timesteps = logit_schedule(self.K, device)

        z_tilde = z_0.clone()
        v_preds = []
        z_tildes = []

        # Detached forward-Euler rollout
        for i in range(self.K):
            ti = timesteps[i]
            t_batch = ti.expand(z_0.shape[0])

            v_i = self.velocity_net(z_tilde, t_batch, z_past, T_lat, S)
            v_preds.append(v_i)
            z_tildes.append(z_tilde.clone())

            # Detached step
            dt = timesteps[i + 1] - timesteps[i]
            z_tilde = z_tilde + dt * v_i.detach()

        from trajloom.losses import kstep_consistency_loss, kstep_rollout_loss
        rollout = kstep_rollout_loss(v_preds, z_tildes, z_0, z_1, timesteps[:self.K], vis_tokens)
        consistency = kstep_consistency_loss(v_preds, z_tildes, z_0, timesteps[:self.K], vis_tokens)

        return {"kstep_loss": rollout, "consistency_loss": consistency}

    @torch.no_grad()
    def sample(
        self,
        z_0: torch.Tensor,
        z_past: torch.Tensor | None = None,
        num_steps: int = 50,
        T_lat: int = 1,
        S: int = 1,
    ) -> torch.Tensor:
        """Sample future latent via ODE integration.

        Args:
            z_0: (B, T_lat*S, C) initial latent (boundary-conditioned)
            z_past: history latent
            num_steps: number of integration steps
            T_lat, S: dimensions

        Returns:
            (B, T_lat*S, C) sampled future latent
        """
        device = z_0.device
        dt = 1.0 / num_steps
        z = z_0.clone()

        for i in range(num_steps):
            t = torch.full((z.shape[0],), i * dt, device=device)
            v = self.velocity_net(z, t, z_past, T_lat, S)
            z = z + dt * v

        return z
