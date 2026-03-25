"""Tests for grid-anchor offset encoding."""

import pytest
import torch

from trajloom.encoding import compute_grid_anchors, decode_offsets, encode_offsets


@pytest.fixture
def device():
    return torch.device("cpu")


class TestGridAnchors:
    def test_shape(self, device):
        anchors = compute_grid_anchors(4, 6, device)
        assert anchors.shape == (4, 6, 2)

    def test_range(self, device):
        anchors = compute_grid_anchors(8, 8, device)
        assert anchors.min() >= -1.0
        assert anchors.max() <= 1.0

    def test_center(self, device):
        anchors = compute_grid_anchors(2, 2, device)
        # For 2x2 grid, centers should be at +/-0.5 normalized
        assert anchors[0, 0, 0] < 0  # left
        assert anchors[0, 1, 0] > 0  # right


class TestOffsetEncoding:
    def test_roundtrip(self, device):
        Hc, Wc = 4, 6
        anchors = compute_grid_anchors(Hc, Wc, device)
        traj = torch.rand(2, 10, Hc, Wc, 2, device=device) * 2 - 1

        offsets = encode_offsets(traj, anchors)
        recovered = decode_offsets(offsets, anchors)

        assert torch.allclose(recovered, traj, atol=1e-6)

    def test_offset_reduces_variance(self, device):
        Hc, Wc = 8, 8
        anchors = compute_grid_anchors(Hc, Wc, device)
        # Trajectories close to their anchors
        traj = anchors.unsqueeze(0).unsqueeze(0).expand(1, 5, -1, -1, -1)
        traj = traj + torch.randn_like(traj) * 0.01

        offsets = encode_offsets(traj, anchors)
        assert offsets.var() < traj.var()
