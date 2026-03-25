"""Tests for Latte transformer blocks."""

import pytest
import torch

from trajloom.latte import LatteBlock, LatteStack


@pytest.fixture
def device():
    return torch.device("cpu")


class TestLatteBlock:
    def test_output_shape(self, device):
        block = LatteBlock(dim=64, num_heads=4).to(device)
        T, S = 4, 6
        x = torch.randn(2, T * S, 64, device=device)
        out = block(x, T, S)
        assert out.shape == (2, T * S, 64)


class TestLatteStack:
    def test_output_shape(self, device):
        stack = LatteStack(dim=64, num_heads=4, num_layers=2).to(device)
        T, S = 4, 6
        x = torch.randn(1, T * S, 64, device=device)
        out = stack(x, T, S)
        assert out.shape == (1, T * S, 64)
