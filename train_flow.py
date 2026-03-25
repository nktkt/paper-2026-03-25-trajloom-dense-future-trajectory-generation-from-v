"""Training script for TrajLoom-Flow."""

from __future__ import annotations

import argparse
import logging

import torch

from trajloom.model import TrajLoom
from trajloom.utils import generate_synthetic_trajectories

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TrajLoom-Flow")
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--past-frames", type=int, default=8)
    parser.add_argument("--grid-h", type=int, default=4)
    parser.add_argument("--grid-w", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-path", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    Hc, Wc = args.grid_h, args.grid_w
    stride = 32

    model = TrajLoom(
        hidden_dim=args.hidden_dim,
        latent_channels=args.latent_channels,
        num_heads=4,
        vae_layers=args.num_layers,
        flow_layers=args.num_layers,
        temporal_stride=4,
        K=4,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    logger.info("Parameters: %d (%.2fM)", params, params / 1e6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for step in range(1, args.num_steps + 1):
        traj, vis = generate_synthetic_trajectories(
            args.batch_size, args.num_frames, Hc * stride, Wc * stride, stride, device
        )

        out = model(traj, vis, Tp=args.past_frames, Hc=Hc, Wc=Wc)

        from trajloom.losses import vae_loss
        vae_losses = vae_loss(
            out["offset_hat"], out["offset_field"], vis, out["mean"], out["logvar"]
        )
        total_loss = vae_losses["total"] + out["fm_loss"]

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.log_interval == 0:
            logger.info(
                "Step %d | Total: %.4f | VAE: %.4f | FM: %.4f",
                step, total_loss.item(), vae_losses["total"].item(),
                out["fm_loss"].item(),
            )

    if args.save_path:
        torch.save(model.state_dict(), args.save_path)
    logger.info("Done.")


if __name__ == "__main__":
    main()
