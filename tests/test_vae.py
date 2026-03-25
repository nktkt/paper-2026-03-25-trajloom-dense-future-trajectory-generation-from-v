"""Tests for TrajLoom-VAE."""

import pytest
import torch

from trajloom.vae import TrajLoomVAE


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_vae(device):
    return TrajLoomVAE(
        hidden_dim=64, latent_channels=8, num_heads=4, num_layers=2, temporal_stride=4,
    ).to(device)


class TestTrajLoomVAE:
    def test_forward_shape(self, small_vae, device):
        B, T, Hc, Wc = 1, 8, 3, 4
        offsets = torch.randn(B, T, Hc, Wc, 2, device=device)
        vis = torch.ones(B, T, Hc, Wc, device=device)

        out = small_vae(offsets, vis)

        assert out["offset_hat"].shape == (B, T, Hc, Wc, 2)
        assert out["vis_logits"].shape == (B, T, Hc, Wc)

    def test_latent_T(self, small_vae):
        assert small_vae.compute_latent_T(8) == 2
        assert small_vae.compute_latent_T(16) == 4
        assert small_vae.compute_latent_T(81) == 21

    def test_encode_decode(self, small_vae, device):
        B, T, Hc, Wc = 1, 8, 3, 4
        offsets = torch.randn(B, T, Hc, Wc, 2, device=device)
        vis = torch.ones(B, T, Hc, Wc, device=device)

        z, mean, logvar, T_lat, S = small_vae.encode(offsets, vis)
        assert z.shape[-1] == 8  # latent_channels
        assert S == Hc * Wc

        offset_hat, vis_logits = small_vae.decode(z, T_lat, S, T, Hc, Wc)
        assert offset_hat.shape == (B, T, Hc, Wc, 2)
