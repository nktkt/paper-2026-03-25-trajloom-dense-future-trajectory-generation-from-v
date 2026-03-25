# TrajLoom: Implementation Plan

## Summary

TrajLoom predicts dense future point trajectories from video. Given past
trajectory observations over T_p frames, it generates future trajectories
over T_x frames (up to 81 total). The framework has three components:

1. **Grid-Anchor Offset Encoding** (Sec 3.1): Represents each trajectory as
   an offset from its pixel-center anchor, reducing location-dependent bias.

2. **TrajLoom-VAE** (Sec 3.2): A VAE with Latte-style transformer blocks
   that learns a compact spatiotemporal latent space for dense trajectories.
   Uses visibility-masked reconstruction and spatiotemporal consistency
   regularization.

3. **TrajLoom-Flow** (Sec 3.3): A conditional flow-matching model that
   generates future trajectory latents from past observations. Uses
   boundary-anchored initialization, token-aligned history fusion, and
   on-policy K-step fine-tuning.

## MVP Scope

### Included

1. **Grid-Anchor Offset Encoding** - full implementation
2. **Latte-style transformer blocks** - simplified (reduced layers/dim)
3. **TrajLoom-VAE** - encoder, decoder, all losses (L_rec, L_temporal,
   L_spatial, KL divergence)
4. **TrajLoom-Flow** - flow matching with boundary-anchored init, visibility
   weighting, on-policy K-step fine-tuning
5. **All evaluation metrics** - FVMD, FlowTV, DivCurlE, VEPE
6. **Training & inference scripts** with synthetic data
7. **Unit and integration tests**

### Intentionally Omitted (Non-Goals)

1. **Pretrained weights** / large-scale training
2. **MagicData dataset** / AllTracker trajectory extraction
3. **Video feature conditioning** (CLIP/DINOv2 features)
4. **Full-scale model** (16 Latte blocks, 512/768 dim)
5. **TrajLoomBench** evaluation

## Architecture

```
Input: Past trajectories T_p frames + visibility masks
         |
   [Grid-Anchor Offset Encoding]
   D(t,p) -> X(t,p) = D(t,p) - G(p)
         |
   [TrajLoom-VAE Encoder]
   Latte blocks + temporal stride-4 conv
   81 frames -> 21 latent steps, C=16 channels
         |
   z_past (latent of past trajectories)
         |
   [TrajLoom-Flow]
   Boundary-anchored init: z_0 = z(-1) + sigma * eta
   Flow matching: z_t = (1-t)*z_0 + t*z_1 + sigma*eps
   Velocity network v_theta(z_t, t, c) -> u_t
         |
   z_future (sampled latent)
         |
   [TrajLoom-VAE Decoder]
         |
   Predicted future trajectories + visibility
```

## File Plan

```
src/trajloom/
  __init__.py
  encoding.py           Grid-anchor offset encoding
  latte.py              Latte transformer blocks
  vae.py                TrajLoom-VAE (encoder + decoder)
  flow.py               TrajLoom-Flow (flow matching + K-step)
  losses.py             All losses (reconstruction, spatiotemporal, KL, flow)
  metrics.py            FVMD, FlowTV, DivCurlE, VEPE
  model.py              Full TrajLoom pipeline
  utils.py              Utilities

train_vae.py            VAE training script
train_flow.py           Flow model training script
inference.py            Inference script
examples/demo.py        Demo with synthetic data
tests/                  Tests for each module
```

## Test Plan

1. Encoding: offset computation, inverse, shapes
2. Latte blocks: forward pass shapes
3. VAE: encode/decode roundtrip, loss computation
4. Flow: velocity prediction, sampling, K-step rollout
5. Metrics: known inputs produce expected values
6. Integration: full pipeline forward pass

## Risks

1. Latte block details may differ from actual implementation
2. Flow matching numerical stability during K-step rollout

## Explicit Non-Goals

- Reproducing paper's quantitative results
- Video feature extraction / CLIP conditioning
- Large-scale distributed training
