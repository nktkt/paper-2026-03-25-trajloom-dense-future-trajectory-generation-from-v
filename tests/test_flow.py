"""Tests for TrajLoom-Flow."""

import pytest
import torch

from trajloom.flow import TrajLoomFlow


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_flow(device):
    return TrajLoomFlow(
        latent_channels=8, hidden_dim=64, num_heads=4, num_layers=2, K=4,
    ).to(device)


class TestTrajLoomFlow:
    def test_velocity_shape(self, small_flow, device):
        B, T_lat, S, C = 1, 2, 12, 8
        z_t = torch.randn(B, T_lat * S, C, device=device)
        t = torch.tensor([0.5], device=device)
        v = small_flow.velocity_net(z_t, t, T_lat=T_lat, S=S)
        assert v.shape == (B, T_lat * S, C)

    def test_boundary_init(self, small_flow, device):
        z_last = torch.randn(2, 12, 8, device=device)
        z_0 = small_flow.boundary_init(z_last)
        assert z_0.shape == (2, 12, 8)

    def test_flow_loss(self, small_flow, device):
        B, TS, C = 1, 24, 8
        z_0 = torch.randn(B, TS, C, device=device)
        z_1 = torch.randn(B, TS, C, device=device)
        losses = small_flow.compute_flow_loss(z_0, z_1, T_lat=2, S=12)
        assert "fm_loss" in losses
        assert losses["fm_loss"].item() > 0

    def test_sample(self, small_flow, device):
        B, TS, C = 1, 24, 8
        z_0 = torch.randn(B, TS, C, device=device)
        z_out = small_flow.sample(z_0, num_steps=5, T_lat=2, S=12)
        assert z_out.shape == (B, TS, C)

    def test_kstep_rollout(self, small_flow, device):
        B, TS, C = 1, 24, 8
        z_0 = torch.randn(B, TS, C, device=device)
        z_1 = torch.randn(B, TS, C, device=device)
        losses = small_flow.kstep_rollout(z_0, z_1, T_lat=2, S=12)
        assert "kstep_loss" in losses
        assert "consistency_loss" in losses
