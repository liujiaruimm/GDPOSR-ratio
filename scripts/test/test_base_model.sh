#!/bin/bash

# Test with base model only (no LoRA)
# This will use the pretrained GDPOSR model without any fine-tuned LoRA weights

echo "=========================================="
echo "Testing Base Model (No LoRA)"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python GDPOSR/inferences/test.py \
    --input_path AncientPaintingVal/test_LR \
    --output_path experiment/GDPOSR/test_results_base_model \
    --pretrained_path ckp/GDPOSR \
    --pretrained_model_name_or_path stable-diffusion-2-1-base \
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
echo "Results saved to: experiment/GDPOSR/test_results_base_model"
echo "=========================================="
