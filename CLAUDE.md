# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Motion vector (MV) prediction system for video compression applications. Predicts block-level motion vectors from previous frames to enable error concealment and frame recovery in video codecs. Built on PyTorch with custom neural network architectures.

## Key Commands

### Training

```bash
# Single-GPU training for LightMVPredictor
python train.py

# DDP multi-GPU training for MVRefineNet_DCN refinement model
torchrun --nproc_per_node=<num_gpus> ddp_train.py
```

### Evaluation

```bash
# Evaluate prediction quality (SSIM, MS-SSIM, LPIPS metrics)
python eval.py
```

### Environment Setup

```bash
source run_env.sh  # Activates conda env 'grace-test' and sets library paths
```

## Architecture

### Core Pipeline

1. **LightMVPredictor** (`models/block_predictor_lite.py`): Lightweight encoder + boundary-aware head for coarse MV prediction
   - Input: Previous frame's backward MV `[B,2,H,W]` (pixel units)
   - Output: Predicted forward MV for current frame `[B,2,H,W]`

2. **MVRefineNet_DCN** (`models/mv_refine_dcn.py`): Deformable convolution refinement network
   - Input: Concatenated `[partial_mv, mask]` where mask indicates lost regions
   - Output: Refined MV with residual correction

3. **Frame Warping** (`frame.py`): Warp previous frame using predicted MV to recover current frame

### Model Components

- **MVEncoderLite**: 2-level UNet-style encoder with stride-4 output
- **LocalShiftAligner_Q2P**: Block-level feature alignment using motion compensation
- **BoundaryAwareHead**: Depthwise-separable convs with Sobel edge gating
- **DCNBlock/DCNResBlock**: Deformable convolution blocks with GroupNorm

## Data Pipeline

### Dataset Classes (`dataset/mv_dataset.py`)

- `MVDataset_Vimeo`: Main training dataset, loads:
  - Dense MVs from `.mv` files (int16, H×W×2 format)
  - Pre-predicted MVs from `pred_mv/` folder
  - Raw frames as PNG tensors

- `VimeoValDataset`, `DavisValDataset` (`dataset/val_dataset.py`): Validation datasets

### MV File Format

Custom binary format: int16 array shaped `[H, W, 2]` where:
- Channel 0: dx (horizontal displacement)
- Channel 1: dy (vertical displacement)
- Resolution extracted from filename: `frame_xxx_WIDTHxHEIGHT.mv`
- Special value `999` indicates invalid/missing MV

### Training Data Location

- Main dataset: `/home/jinxirun/MV_DATASET/`
- Vimeo images: `/home/jinxirun/vimeo_septuplet/sequences/`
- Checkpoints saved to `./checkpoints_params/` or `./checkpoints_Lite/`

## Loss Functions (`utils/mv_loss.py`)

- `mv_loss`: Smooth L1 loss for MV prediction
- `edge_aware_mv_loss`: Charbonnier + gradient loss for boundary preservation
- `masked_ssim_loss`, `masked_l1_loss`: Image-space losses for refinement training

## Checkpoints

Key model checkpoints:
- `Vimeo_Blcok_prediction_200.pth`: LightMVPredictor (200 epochs)
- `Vimeo_ec_mv_comp_epoch_50.pth`: MVRefineNet_DCN refinement

## Dependencies

- PyTorch with CUDA support
- `pytorch_msssim` for SSIM/MS-SSIM computation
- `lpips` for perceptual quality metrics
- `torchvision.ops.DeformConv2d` for DCN blocks

## Coordinate Convention

MV direction: "from previous frame to current frame"
- Forward MV: p_t = p_{t-1} + mv
- Backward MV (encoder input): p_{t-1} = p_t - mv
- Block size: 4 pixels (luma plane)