"""Latte-style transformer blocks for spatiotemporal modeling.

The Latte design alternates between temporal attention (across time for each
spatial token) and spatial attention (across space for each timestep).
Used as the backbone for both TrajLoom-VAE and TrajLoom-Flow.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AdaLNModulation(nn.Module):
    """Adaptive Layer Norm with shift/scale modulation."""

    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(cond_dim, 6 * hidden_dim)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.linear(self.silu(cond)).chunk(6, dim=-1)


class TemporalAttention(nn.Module):
    """Self-attention across time dimension for each spatial token."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor, T: int, S: int) -> torch.Tensor:
        """
        Args:
            x: (B*S, T, D) tokens reshaped for temporal attention
            T: number of timesteps
            S: number of spatial tokens
        """
        normed = self.norm(x)
        out = self.attn(normed, normed, normed)[0]
        return x + out


class SpatialAttention(nn.Module):
    """Self-attention across spatial dimension for each timestep."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor, T: int, S: int) -> torch.Tensor:
        """
        Args:
            x: (B*T, S, D) tokens reshaped for spatial attention
            T: number of timesteps
            S: number of spatial tokens
        """
        normed = self.norm(x)
        out = self.attn(normed, normed, normed)[0]
        return x + out


class LatteBlock(nn.Module):
    """Single Latte block: temporal attention -> spatial attention -> MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.temporal_attn = TemporalAttention(dim, num_heads)
        self.spatial_attn = SpatialAttention(dim, num_heads)
        self.norm = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )

    def forward(self, x: torch.Tensor, T: int, S: int) -> torch.Tensor:
        """
        Args:
            x: (B, T*S, D) flattened spatiotemporal tokens
            T: number of timesteps
            S: number of spatial tokens

        Returns:
            (B, T*S, D) updated tokens
        """
        B = x.shape[0]
        D = x.shape[-1]

        # Temporal attention: reshape to (B*S, T, D)
        xt = x.reshape(B, T, S, D).permute(0, 2, 1, 3).reshape(B * S, T, D)
        xt = self.temporal_attn(xt, T, S)
        x = xt.reshape(B, S, T, D).permute(0, 2, 1, 3).reshape(B, T * S, D)

        # Spatial attention: reshape to (B*T, S, D)
        xs = x.reshape(B, T, S, D).reshape(B * T, S, D)
        xs = self.spatial_attn(xs, T, S)
        x = xs.reshape(B, T, S, D).reshape(B, T * S, D)

        # MLP
        x = x + self.mlp(self.norm(x))
        return x


class LatteStack(nn.Module):
    """Stack of Latte blocks."""

    def __init__(
        self, dim: int, num_heads: int, num_layers: int, mlp_ratio: float = 4.0
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [LatteBlock(dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, T: int, S: int) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, T, S)
        return x
