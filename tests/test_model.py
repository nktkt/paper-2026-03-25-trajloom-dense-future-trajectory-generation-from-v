"""Integration tests for the full TrajLoom model."""

import pytest
import torch

from trajloom.model import TrajLoom
from trajloom.utils import generate_synthetic_trajectories


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_model(device):
    return TrajLoom(
        hidden_dim=64, latent_channels=8, num_heads=4,
        vae_layers=2, flow_layers=2, K=4,
    ).to(device)


class TestTrajLoomForward:
    def test_training_output(self, small_model, device):
        Hc, Wc, Tp = 3, 4, 4
        T = 8
        traj, vis = generate_synthetic_trajectories(1, T, Hc * 32, Wc * 32, 32, device)
        out = small_model(traj, vis, Tp=Tp, Hc=Hc, Wc=Wc)

        assert "offset_hat" in out
        assert "fm_loss" in out
        assert "z" in out
        assert out["offset_hat"].shape == (1, T, Hc, Wc, 2)

    def test_gradient_flow(self, small_model, device):
        Hc, Wc = 3, 4
        traj, vis = generate_synthetic_trajectories(1, 8, Hc * 32, Wc * 32, 32, device)
        small_model.train()
        out = small_model(traj, vis, Tp=4, Hc=Hc, Wc=Wc)
        loss = out["fm_loss"]
        loss.backward()

        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in small_model.flow.parameters()
        )
        assert has_grad


class TestTrajLoomPredict:
    def test_prediction_shape(self, small_model, device):
        Hc, Wc = 3, 4
        Tp, Tx = 8, 4
        traj, vis = generate_synthetic_trajectories(1, Tp, Hc * 32, Wc * 32, 32, device)

        pred_traj, pred_vis = small_model.predict(traj, vis, Tx, Hc, Wc, num_sample_steps=5)

        assert pred_traj.shape == (1, Tx, Hc, Wc, 2)
        assert pred_vis.shape == (1, Tx, Hc, Wc)
        assert pred_vis.min() >= 0.0
        assert pred_vis.max() <= 1.0
