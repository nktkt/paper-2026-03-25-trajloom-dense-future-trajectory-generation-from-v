"""TrajLoom-VAE (Section 3.2).

Learns a compact spatiotemporal latent space for dense trajectory fields.
Encoder maps trajectory offsets to latents; decoder reconstructs them.
Uses visibility-masked reconstruction and spatiotemporal consistency.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trajloom.latte import LatteStack


class TemporalCompressor(nn.Module):
    """Temporal compression via stride-4 1D convolution.

    Maps T frames to ceil(T/4) latent steps along the time axis.
    """

    def __init__(self, channels: int, stride: int = 4) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv1d(channels, channels, kernel_size=stride, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C) temporal sequence

        Returns:
            (B, T', C) compressed sequence
        """
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class TemporalDecompressor(nn.Module):
    """Temporal decompression via transposed convolution."""

    def __init__(self, channels: int, stride: int = 4) -> None:
        super().__init__()
        self.stride = stride
        self.deconv = nn.ConvTranspose1d(channels, channels, kernel_size=stride, stride=stride)

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Args:
            x: (B, T', C) compressed sequence
            target_len: target temporal length T

        Returns:
            (B, T, C) decompressed sequence
        """
        out = self.deconv(x.transpose(1, 2)).transpose(1, 2)
        # Trim or pad to exact target length
        if out.shape[1] > target_len:
            out = out[:, :target_len]
        elif out.shape[1] < target_len:
            pad = target_len - out.shape[1]
            out = F.pad(out, (0, 0, 0, pad))
        return out


class TrajLoomEncoder(nn.Module):
    """VAE encoder: offset field -> mean + logvar of latent z."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 256,
        latent_channels: int = 16,
        num_heads: int = 4,
        num_layers: int = 4,
        temporal_stride: int = 4,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.latte = LatteStack(hidden_dim, num_heads, num_layers)
        self.temporal_compress = TemporalCompressor(hidden_dim, temporal_stride)
        self.norm = nn.LayerNorm(hidden_dim)
        self.to_mean = nn.Linear(hidden_dim, latent_channels)
        self.to_logvar = nn.Linear(hidden_dim, latent_channels)

    def forward(
        self, x: torch.Tensor, T: int, S: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T*S, input_dim) flattened offset tokens
            T: temporal length
            S: spatial tokens

        Returns:
            (mean, logvar) each (B, T'*S, latent_channels)
        """
        B = x.shape[0]
        x = self.input_proj(x)  # (B, T*S, D)
        x = self.latte(x, T, S)  # (B, T*S, D)

        # Temporal compression per spatial token
        x = x.reshape(B, T, S, -1)
        D = x.shape[-1]
        # Process each spatial token's temporal sequence
        x_flat = x.permute(0, 2, 1, 3).reshape(B * S, T, D)
        x_comp = self.temporal_compress(x_flat)  # (B*S, T', D)
        T_lat = x_comp.shape[1]
        x_comp = x_comp.reshape(B, S, T_lat, D).permute(0, 2, 1, 3)
        x_comp = x_comp.reshape(B, T_lat * S, D)

        x_comp = self.norm(x_comp)
        mean = self.to_mean(x_comp)
        logvar = self.to_logvar(x_comp)
        return mean, logvar


class TrajLoomDecoder(nn.Module):
    """VAE decoder: latent z -> reconstructed offset field + visibility."""

    def __init__(
        self,
        output_dim: int = 2,
        hidden_dim: int = 256,
        latent_channels: int = 16,
        num_heads: int = 4,
        num_layers: int = 4,
        temporal_stride: int = 4,
    ) -> None:
        super().__init__()
        self.from_latent = nn.Linear(latent_channels, hidden_dim)
        self.temporal_decompress = TemporalDecompressor(hidden_dim, temporal_stride)
        self.latte = LatteStack(hidden_dim, num_heads, num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        # Output: 2 (offset xy) + 1 (visibility logit)
        self.output_proj = nn.Linear(hidden_dim, output_dim + 1)

    def forward(
        self, z: torch.Tensor, T_lat: int, S: int, T_target: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (B, T_lat*S, C) latent tokens
            T_lat: latent temporal length
            S: spatial tokens
            T_target: target temporal length

        Returns:
            (offsets, vis_logits)
            offsets: (B, T_target*S, 2)
            vis_logits: (B, T_target*S, 1)
        """
        B = z.shape[0]

        x = self.from_latent(z)  # (B, T_lat*S, D)
        D = x.shape[-1]

        # Temporal decompression
        x = x.reshape(B, T_lat, S, D)
        x_flat = x.permute(0, 2, 1, 3).reshape(B * S, T_lat, D)
        x_decomp = self.temporal_decompress(x_flat, T_target)  # (B*S, T, D)
        x_decomp = x_decomp.reshape(B, S, T_target, D).permute(0, 2, 1, 3)
        x_decomp = x_decomp.reshape(B, T_target * S, D)

        x_decomp = self.latte(x_decomp, T_target, S)
        x_decomp = self.norm(x_decomp)
        out = self.output_proj(x_decomp)

        offsets = out[..., :2]
        vis_logits = out[..., 2:3]
        return offsets, vis_logits


class TrajLoomVAE(nn.Module):
    """TrajLoom-VAE: encode and decode dense trajectory offset fields."""

    def __init__(
        self,
        hidden_dim: int = 256,
        latent_channels: int = 16,
        num_heads: int = 4,
        num_layers: int = 4,
        temporal_stride: int = 4,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.temporal_stride = temporal_stride

        self.encoder = TrajLoomEncoder(
            input_dim=2, hidden_dim=hidden_dim, latent_channels=latent_channels,
            num_heads=num_heads, num_layers=num_layers, temporal_stride=temporal_stride,
        )
        self.decoder = TrajLoomDecoder(
            output_dim=2, hidden_dim=hidden_dim, latent_channels=latent_channels,
            num_heads=num_heads, num_layers=num_layers, temporal_stride=temporal_stride,
        )

    def reparameterize(
        self, mean: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def compute_latent_T(self, T: int) -> int:
        """Compute latent temporal length after stride-4 compression."""
        return (T - 1) // self.temporal_stride + 1

    def encode(
        self, offset_field: torch.Tensor, vis_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Encode offset field to latent space.

        Args:
            offset_field: (B, T, Hc, Wc, 2)
            vis_mask: (B, T, Hc, Wc)

        Returns:
            (z, mean, logvar, T_lat, S)
        """
        B, T, Hc, Wc, _ = offset_field.shape
        S = Hc * Wc
        x = offset_field.reshape(B, T, S, 2).reshape(B, T * S, 2)

        mean, logvar = self.encoder(x, T, S)
        z = self.reparameterize(mean, logvar)
        T_lat = self.compute_latent_T(T)
        return z, mean, logvar, T_lat, S

    def decode(
        self, z: torch.Tensor, T_lat: int, S: int, T_target: int, Hc: int, Wc: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode latent to offset field.

        Returns:
            (offset_hat, vis_logits) reshaped to (B, T, Hc, Wc, ...)
        """
        offsets, vis_logits = self.decoder(z, T_lat, S, T_target)
        B = z.shape[0]
        offsets = offsets.reshape(B, T_target, S, 2).reshape(B, T_target, Hc, Wc, 2)
        vis_logits = vis_logits.reshape(B, T_target, S, 1).reshape(B, T_target, Hc, Wc)
        return offsets, vis_logits

    def forward(
        self, offset_field: torch.Tensor, vis_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Full VAE forward pass.

        Args:
            offset_field: (B, T, Hc, Wc, 2)
            vis_mask: (B, T, Hc, Wc)

        Returns:
            Dict with offset_hat, vis_logits, mean, logvar
        """
        B, T, Hc, Wc, _ = offset_field.shape
        z, mean, logvar, T_lat, S = self.encode(offset_field, vis_mask)
        offset_hat, vis_logits = self.decode(z, T_lat, S, T, Hc, Wc)

        return {
            "offset_hat": offset_hat,
            "vis_logits": vis_logits,
            "mean": mean,
            "logvar": logvar,
            "z": z,
            "T_lat": T_lat,
        }
