"""Training script for TrajLoom-VAE."""

from __future__ import annotations

import argparse
import logging

import torch

from trajloom.encoding import compute_grid_anchors, encode_offsets
from trajloom.losses import vae_loss
from trajloom.utils import generate_synthetic_trajectories
from trajloom.vae import TrajLoomVAE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TrajLoom-VAE")
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--grid-h", type=int, default=4)
    parser.add_argument("--grid-w", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-path", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    Hc, Wc = args.grid_h, args.grid_w
    stride = 32

    model = TrajLoomVAE(
        hidden_dim=args.hidden_dim,
        latent_channels=args.latent_channels,
        num_heads=4,
        num_layers=args.num_layers,
        temporal_stride=4,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    logger.info("Parameters: %d (%.2fM)", params, params / 1e6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    anchors = compute_grid_anchors(Hc, Wc, device)

    model.train()
    for step in range(1, args.num_steps + 1):
        traj, vis = generate_synthetic_trajectories(
            args.batch_size, args.num_frames, Hc * stride, Wc * stride, stride, device
        )
        offsets = encode_offsets(traj, anchors)

        out = model(offsets, vis)
        losses = vae_loss(out["offset_hat"], offsets, vis, out["mean"], out["logvar"])

        optimizer.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.log_interval == 0:
            logger.info(
                "Step %d | Total: %.4f | Rec: %.4f | KL: %.4f",
                step, losses["total"].item(), losses["reconstruction"].item(),
                losses["kl"].item(),
            )

    if args.save_path:
        torch.save(model.state_dict(), args.save_path)
    logger.info("Done.")


if __name__ == "__main__":
    main()
