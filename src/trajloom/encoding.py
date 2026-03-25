"""Grid-Anchor Offset Encoding (Section 3.1).

Reduces location-dependent bias by representing each trajectory point as an
offset from its pixel-center anchor G(p).

For pixel p = (h, w):
    G(p) = [2*(w+0.5)/W - 1, 2*(h+0.5)/H - 1]
    X(t,p) = D(t,p) - G(p)

where D(t,p) is the absolute normalized coordinate at time t.
"""

from __future__ import annotations

import torch


def compute_grid_anchors(Hc: int, Wc: int, device: torch.device | None = None) -> torch.Tensor:
    """Compute normalized pixel-center anchors for a grid.

    Args:
        Hc: Number of grid rows (H / stride)
        Wc: Number of grid columns (W / stride)
        device: Target device

    Returns:
        (Hc, Wc, 2) tensor of anchor coordinates in [-1, 1]
    """
    # Anchor coordinates at pixel centers
    h_coords = torch.arange(Hc, device=device, dtype=torch.float32)
    w_coords = torch.arange(Wc, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(h_coords, w_coords, indexing="ij")

    # Normalized to [-1, 1]
    anchor_x = 2 * (gx + 0.5) / Wc - 1
    anchor_y = 2 * (gy + 0.5) / Hc - 1

    return torch.stack([anchor_x, anchor_y], dim=-1)


def encode_offsets(
    traj_field: torch.Tensor, anchors: torch.Tensor
) -> torch.Tensor:
    """Convert absolute coordinates to offset representation.

    X(t,p) = D(t,p) - G(p)

    Args:
        traj_field: (B, T, Hc, Wc, 2) absolute coordinate field in [-1, 1]
        anchors: (Hc, Wc, 2) grid anchors

    Returns:
        (B, T, Hc, Wc, 2) offset field
    """
    return traj_field - anchors.unsqueeze(0).unsqueeze(0)


def decode_offsets(
    offset_field: torch.Tensor, anchors: torch.Tensor
) -> torch.Tensor:
    """Convert offset representation back to absolute coordinates.

    D(t,p) = X(t,p) + G(p)

    Args:
        offset_field: (B, T, Hc, Wc, 2) offset field
        anchors: (Hc, Wc, 2) grid anchors

    Returns:
        (B, T, Hc, Wc, 2) absolute coordinate field
    """
    return offset_field + anchors.unsqueeze(0).unsqueeze(0)
