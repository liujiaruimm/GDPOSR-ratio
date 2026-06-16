#!/bin/bash

# Test NAOSD model
# Usage: bash test_NAOSD.sh [checkpoint_step]
# Example: bash test_NAOSD.sh 6000

CHECKPOINT_STEP=${1:-6000}

echo "=========================================="
echo "Testing NAOSD Model"
echo "Checkpoint: model_${CHECKPOINT_STEP}.pkl"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python GDPOSR/inferences/test.py \
    --input_path AncientPaintingVal/test_LR \
    --output_path experiment/NAOSD/test_results_step_${CHECKPOINT_STEP} \
    --pretrained_path ckp/GDPOSR \
    --pretrained_model_name_or_path stable-diffusion-2-1-base \
    --checkpoint_path experiment/NAOSD/checkpoints/model_${CHECKPOINT_STEP}.pkl \
    --ram_ft_path ckp/DAPE.pth \
    --negprompt 'painting, oil painting, illustration, drawing, art, sketch, cartoon, CG Style, 3D render, unreal engine, blurring, dirty, messy, worst quality, low quality, frames, watermark, signature, jpeg artifacts, deformed, lowres, over-smooth' \
    --prompt 'clean, high-resolution, 8k, best quality' \
    --upscale 1 \
    --time_step 100 \
    --time_step_noise 250 \
    --align_method adain

echo ""
echo "=========================================="
echo "Testing completed!"
echo "Results saved to: experiment/NAOSD/test_results_step_${CHECKPOINT_STEP}"
echo "=========================================="
