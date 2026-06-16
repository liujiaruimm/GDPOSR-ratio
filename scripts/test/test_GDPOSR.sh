#!/bin/bash

# Test GDPOSR model on validation set
# Usage: bash scripts/test/test_GDPOSR.sh [checkpoint_step]

# Default to the latest checkpoint if not specified
CHECKPOINT_STEP=${1:-3001}

echo "=========================================="
echo "Testing GDPOSR Model"
echo "Checkpoint: model_${CHECKPOINT_STEP}.pkl"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python GDPOSR/inferences/test.py \
    --input_path AncientPaintingVal/test_LR \
    --output_path experiment/GDPOSR/test_results_step_${CHECKPOINT_STEP} \
    --pretrained_path ckp/GDPOSR \
    --pretrained_model_name_or_path stable-diffusion-2-1-base \
    --ram_ft_path ckp/DAPE.pth \
    --negprompt 'painting, oil painting, illustration, drawing, art, sketch, cartoon, CG Style, 3D render, unreal engine, blurring, dirty, messy, worst quality, low quality, frames, watermark, signature, jpeg artifacts, deformed, lowres, over-smooth' \
    --prompt 'clean, high-resolution, 8k, best quality' \
    --upscale 1 \
    --time_step 100 \
    --time_step_noise 250 \
    --align_method adain \
    --checkpoint_path experiment/GDPOSR/checkpoints/model_${CHECKPOINT_STEP}.pkl

echo ""
echo "=========================================="
echo "Testing completed!"
echo "Results saved to: experiment/GDPOSR/test_results_step_${CHECKPOINT_STEP}"
echo "=========================================="
