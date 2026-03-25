"""Tests for evaluation metrics."""

import pytest
import torch

from trajloom.metrics import div_curl_energy, flow_smooth_tv, vepe


@pytest.fixture
def device():
    return torch.device("cpu")


class TestVEPE:
    def test_zero(self, device):
        traj = torch.randn(1, 4, 3, 3, 2, device=device)
        vis = torch.ones(1, 4, 3, 3, device=device)
        assert vepe(traj, traj, vis).item() < 1e-6

    def test_positive(self, device):
        pred = torch.zeros(1, 4, 3, 3, 2, device=device)
        gt = torch.ones(1, 4, 3, 3, 2, device=device)
        vis = torch.ones(1, 4, 3, 3, device=device)
        assert vepe(pred, gt, vis).item() > 0


class TestFlowTV:
    def test_static(self, device):
        """Static trajectories: zero flow, zero TV."""
        traj = torch.ones(1, 5, 4, 4, 2, device=device)
        assert flow_smooth_tv(traj).item() < 1e-6

    def test_positive(self, device):
        traj = torch.randn(1, 5, 4, 4, 2, device=device)
        assert flow_smooth_tv(traj).item() >= 0


class TestDivCurlEnergy:
    def test_static(self, device):
        traj = torch.ones(1, 5, 4, 4, 2, device=device)
        assert div_curl_energy(traj).item() < 1e-6

    def test_nonnegative(self, device):
        traj = torch.randn(1, 5, 4, 4, 2, device=device)
        assert div_curl_energy(traj).item() >= 0
