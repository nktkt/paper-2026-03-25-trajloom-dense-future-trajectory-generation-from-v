"""Demo: TrajLoom end-to-end with synthetic data."""

from __future__ import annotations

import torch

from trajloom.metrics import div_curl_energy, flow_smooth_tv, vepe
from trajloom.model import TrajLoom
from trajloom.utils import generate_synthetic_trajectories


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = TrajLoom(
        hidden_dim=64, latent_channels=8, num_heads=4,
        vae_layers=2, flow_layers=2, K=4,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,} ({params / 1e6:.2f}M)")

    Hc, Wc = 4, 6
    Tp, Tx = 8, 8
    stride = 32

    traj, vis = generate_synthetic_trajectories(
        1, Tp + Tx, Hc * stride, Wc * stride, stride, device
    )
    print(f"Trajectory field: {list(traj.shape)}")
    print(f"Visibility mask: {list(vis.shape)}")

    # Training forward pass
    model.train()
    out = model(traj, vis, Tp=Tp, Hc=Hc, Wc=Wc)
    print(f"\nTraining output keys: {list(out.keys())}")
    print(f"Latent z: {list(out['z'].shape)}")
    print(f"FM loss: {out['fm_loss'].item():.4f}")

    # Inference
    model.eval()
    with torch.no_grad():
        pred_traj, pred_vis = model.predict(
            traj[:, :Tp], vis[:, :Tp], Tx, Hc, Wc, num_sample_steps=10
        )

    gt_future = traj[:, Tp:]
    gt_vis = vis[:, Tp:]
    print(f"\nPredicted trajectory: {list(pred_traj.shape)}")
    print(f"Predicted visibility: {list(pred_vis.shape)}")
    print(f"VEPE: {vepe(pred_traj, gt_future, gt_vis).item():.4f}")
    print(f"FlowTV: {flow_smooth_tv(pred_traj).item():.4f}")
    print(f"DivCurlE: {div_curl_energy(pred_traj).item():.6f}")

    print("\nDemo complete. Without pretrained weights, predictions are not meaningful.")


if __name__ == "__main__":
    main()
