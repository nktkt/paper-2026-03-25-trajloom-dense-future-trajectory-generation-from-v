# TrajLoom: Dense Future Trajectory Generation from Video

Unofficial implementation of **TrajLoom** ([arXiv 2603.22606](https://arxiv.org/abs/2603.22606)), a framework for predicting dense future point trajectories from video observations using a VAE for trajectory compression and flow matching for future generation.

> **Disclaimer**: This is an independent reimplementation for educational and research purposes. It is **not** the official code from the authors.

## What This Project Implements

All three core components of TrajLoom:

### 1. Grid-Anchor Offset Encoding (Sec 3.1)
- Normalized pixel-center anchors `G(p)`
- Offset representation `X(t,p) = D(t,p) - G(p)` reducing location bias
- Roundtrip encode/decode

### 2. TrajLoom-VAE (Sec 3.2)
- **Latte-style transformer blocks** with alternating temporal/spatial attention
- **Temporal compression** via stride-4 convolution (81 frames -> 21 latent steps)
- **Visibility-masked Huber reconstruction loss** `L_rec`
- **Temporal velocity matching** `L_temporal`
- **Multiscale spatial neighbor consistency** `L_spatial` with hops {1,2,4}
- **KL divergence** regularization (beta=5e-5)

### 3. TrajLoom-Flow (Sec 3.3)
- **Boundary-anchored initialization** from last past latent (sigma_0=0.1)
- **Token-aligned history fusion** module
- **Linear interpolation flow matching** with tube noise (sigma=0.05)
- **Visibility-weighted flow-matching loss** `L_fm`
- **On-policy K-step fine-tuning** with logit-spaced schedule
- **Endpoint-consistent velocity targets** and consistency loss
- **ODE sampling** for inference

### Evaluation Metrics (Sec 4.1.6)
- **VEPE**: Visibility-masked Endpoint Error
- **FlowSmoothTV**: Flow Total Variation
- **DivCurlEnergy**: Divergence + Curl energy
- **FVMD**: Placeholder (requires pretrained feature extractor)

## What Is Intentionally Omitted

- Pretrained weights (DA3, AllTracker, CLIP, DINOv2, T5)
- MagicData dataset and TrajLoomBench benchmark
- Video feature conditioning
- Full-scale model (16 Latte blocks, 512/768 dim)
- FVMD with pretrained motion features

## Project Structure

```
src/trajloom/
  encoding.py         Grid-anchor offset encoding
  latte.py            Latte transformer blocks (temporal + spatial attention)
  vae.py              TrajLoom-VAE encoder/decoder
  flow.py             TrajLoom-Flow (flow matching + K-step)
  losses.py           All loss functions
  metrics.py          VEPE, FlowTV, DivCurlE, FVMD
  model.py            Full TrajLoom pipeline
  utils.py            Utilities and synthetic data

train_vae.py          VAE training script
train_flow.py         Flow model training script
inference.py          Inference script
examples/demo.py      End-to-end demo
tests/                31 unit and integration tests
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Usage

```bash
# Demo
python examples/demo.py

# Train VAE
python train_vae.py --num-steps 100 --batch-size 2

# Train Flow (end-to-end)
python train_flow.py --num-steps 100 --past-frames 8

# Inference
python inference.py --past-frames 8 --future-frames 8
```

## Testing

```bash
pytest tests/ -v
```

## Limitations

1. No pretrained weights - predictions are not meaningful without training
2. Reduced model capacity for CPU feasibility
3. No video feature conditioning (CLIP/DINOv2/T5)
4. FVMD metric is a placeholder
5. Cannot reproduce paper's quantitative results

## Citation

```bibtex
@article{zhang2026trajloom,
  title={TrajLoom: Dense Future Trajectory Generation from Video},
  author={Zhang, Zewei and Xian, Jia Jun Cheng and Liu, Kaiwen and Liang, Ming and Chu, Hang and Chen, Jun and Liao, Renjie},
  journal={arXiv preprint arXiv:2603.22606},
  year={2026}
}
```

## License

MIT
