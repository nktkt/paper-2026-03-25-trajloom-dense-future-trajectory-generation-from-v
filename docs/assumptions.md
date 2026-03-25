# TrajLoom: Assumptions and Limitations

## Assumptions

1. **Latte blocks**: We implement DiT-style transformer blocks with temporal
   and spatial attention following the Latte design. Exact architecture details
   may differ from the paper's implementation.

2. **Temporal compression**: Stride-4 1D convolution along time axis maps
   81 frames to 21 latent steps (floor((81-1)/4)+1 = 21).

3. **Patch size**: The paper uses patch_size=32 on 480x832 images yielding
   15x26=390 spatial tokens. Our MVP uses smaller resolutions with the same
   encoding logic.

4. **Latent channels**: C=16 channels in the VAE latent space.

5. **Flow matching**: Linear interpolation path z_t = (1-t)*z_0 + t*z_1 with
   tube noise sigma=0.05.

6. **K-step fine-tuning**: K=8 steps on logit-spaced grid with stop-gradient
   rollout.

## Limitations

1. **No pretrained weights**: Both VAE and flow models are randomly initialized.
2. **Reduced model size**: MVP uses fewer layers and smaller dimensions.
3. **No video features**: The paper conditions on CLIP/DINOv2 video features;
   our MVP uses trajectory-only conditioning.
4. **No real data evaluation**: No MagicData or TrajLoomBench.
5. **Simplified text conditioning**: Paper uses T5 text embeddings; omitted.

## What This IS / IS NOT

**IS**: Faithful structural reproduction of TrajLoom's three-component
architecture with all loss functions and evaluation metrics.

**IS NOT**: A reproduction of quantitative results or production system.
