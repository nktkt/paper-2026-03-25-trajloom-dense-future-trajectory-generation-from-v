"""Tests for loss functions."""

import pytest
import torch

from trajloom.losses import (
    flow_matching_loss,
    kl_divergence,
    reconstruction_loss,
    spatial_neighbor_loss,
    temporal_velocity_loss,
    vae_loss,
)


@pytest.fixture
def device():
    return torch.device("cpu")


class TestReconstructionLoss:
    def test_zero(self, device):
        x = torch.randn(1, 4, 3, 3, 2, device=device)
        vis = torch.ones(1, 4, 3, 3, device=device)
        loss = reconstruction_loss(x, x, vis)
        assert loss.item() < 1e-6

    def test_positive(self, device):
        pred = torch.zeros(1, 4, 3, 3, 2, device=device)
        gt = torch.ones(1, 4, 3, 3, 2, device=device)
        vis = torch.ones(1, 4, 3, 3, device=device)
        loss = reconstruction_loss(pred, gt, vis)
        assert loss.item() > 0


class TestTemporalLoss:
    def test_static(self, device):
        """Static trajectories should have zero temporal loss."""
        x = torch.ones(1, 4, 3, 3, 2, device=device)
        vis = torch.ones(1, 4, 3, 3, device=device)
        loss = temporal_velocity_loss(x, x, vis)
        assert loss.item() < 1e-6


class TestSpatialLoss:
    def test_uniform(self, device):
        """Uniform field should have zero spatial loss."""
        x = torch.ones(1, 4, 3, 5, 2, device=device) * 0.5
        vis = torch.ones(1, 4, 3, 5, device=device)
        loss = spatial_neighbor_loss(x, x, vis)
        assert loss.item() < 1e-6


class TestKLDivergence:
    def test_standard_normal(self, device):
        mean = torch.zeros(2, 10, device=device)
        logvar = torch.zeros(2, 10, device=device)
        kl = kl_divergence(mean, logvar)
        assert kl.item() < 1e-6


class TestFlowMatchingLoss:
    def test_zero(self, device):
        v = torch.randn(2, 24, 8, device=device)
        loss = flow_matching_loss(v, v)
        assert loss.item() < 1e-6


class TestVAELoss:
    def test_returns_all_keys(self, device):
        x = torch.randn(1, 4, 3, 3, 2, device=device)
        vis = torch.ones(1, 4, 3, 3, device=device)
        mean = torch.zeros(1, 10, device=device)
        logvar = torch.zeros(1, 10, device=device)
        losses = vae_loss(x, x, vis, mean, logvar)
        assert set(losses.keys()) == {"total", "reconstruction", "temporal", "spatial", "kl"}
