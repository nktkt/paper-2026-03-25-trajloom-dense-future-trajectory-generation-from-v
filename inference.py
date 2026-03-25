"""Inference script for TrajLoom."""

from __future__ import annotations

import argparse
import logging

import torch

from trajloom.metrics import div_curl_energy, flow_smooth_tv, vepe
from trajloom.model import TrajLoom
from trajloom.utils import generate_synthetic_trajectories

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="TrajLoom Inference")
    parser.add_argument("--grid-h", type=int, default=4)
    parser.add_argument("--grid-w", type=int, default=6)
    parser.add_argument("--past-frames", type=int, default=8)
    parser.add_argument("--future-frames", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--sample-steps", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Hc, Wc = args.grid_h, args.grid_w
    stride = 32

    model = TrajLoom(
        hidden_dim=args.hidden_dim,
        latent_channels=args.latent_channels,
        num_heads=4,
        vae_layers=args.num_layers,
        flow_layers=args.num_layers,
        K=4,
    ).to(device)
    model.eval()

    T_total = args.past_frames + args.future_frames
    traj, vis = generate_synthetic_trajectories(
        1, T_total, Hc * stride, Wc * stride, stride, device
    )

    past_traj = traj[:, : args.past_frames]
    past_vis = vis[:, : args.past_frames]
    future_traj_gt = traj[:, args.past_frames :]
    future_vis_gt = vis[:, args.past_frames :]

    pred_traj, pred_vis = model.predict(
        past_traj, past_vis, args.future_frames, Hc, Wc, args.sample_steps
    )

    logger.info("Past: %s, Future GT: %s, Predicted: %s",
                list(past_traj.shape), list(future_traj_gt.shape), list(pred_traj.shape))

    v = vepe(pred_traj, future_traj_gt, future_vis_gt)
    tv = flow_smooth_tv(pred_traj)
    dc = div_curl_energy(pred_traj)

    logger.info("VEPE: %.4f | FlowTV: %.4f | DivCurlE: %.6f", v.item(), tv.item(), dc.item())
    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
