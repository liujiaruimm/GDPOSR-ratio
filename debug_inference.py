import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as F
import sys
sys.path.append("GDPOSR")
from modelfile.GDPOSR import GDPOSRTest
import argparse

# Setup args
parser = argparse.ArgumentParser()
parser.add_argument("--pretrained_path", type=str, default="ckp/GDPOSR")
parser.add_argument("--pretrained_model_name_or_path", type=str, default="stable-diffusion-2-1-base")
parser.add_argument("--time_step", type=int, default=100)
parser.add_argument("--time_step_noise", type=int, default=250)
parser.add_argument("--checkpoint_path", type=str, default="experiment/GDPOSR/checkpoints/model_3001.pkl")
args = parser.parse_args()

# Load model
print("Loading model...")
model = GDPOSRTest(args)
model.set_eval()

# Load test image
print("Loading test image...")
input_image = Image.open("AncientPaintingVal/test_LR/000000.png").convert('RGB')
print(f"Input image size: {input_image.size}")

# Prepare input
c_t = F.to_tensor(input_image).unsqueeze(0).cuda() * 2 - 1
print(f"Input tensor shape: {c_t.shape}, min: {c_t.min():.4f}, max: {c_t.max():.4f}")

# Forward pass with debugging
with torch.no_grad():
    # Encode
    encoded_control = model.vae.encode(c_t).latent_dist.sample() * model.vae.config.scaling_factor
    print(f"Encoded latent shape: {encoded_control.shape}, min: {encoded_control.min():.4f}, max: {encoded_control.max():.4f}")
    
    # Get prompt embedding
    caption_enc = model.encode_prompt(["test image"])
    print(f"Caption encoding shape: {caption_enc.shape}")
    
    # UNet prediction
    model_pred = model.unet(encoded_control, model.timesteps, encoder_hidden_states=caption_enc.to(torch.float32)).sample
    print(f"Model prediction shape: {model_pred.shape}, min: {model_pred.min():.4f}, max: {model_pred.max():.4f}")
    
    # Scheduler step
    x_denoised = model.sched.step(model_pred, model.timesteps, encoded_control, return_dict=True).prev_sample
    print(f"Denoised latent shape: {x_denoised.shape}, min: {x_denoised.min():.4f}, max: {x_denoised.max():.4f}")
    
    # Decode
    output_image = model.vae.decode(x_denoised / model.vae.config.scaling_factor).sample
    print(f"Decoded image shape: {output_image.shape}, min: {output_image.min():.4f}, max: {output_image.max():.4f}")
    
    output_image = output_image.clamp(-1, 1)
    print(f"Clamped image min: {output_image.min():.4f}, max: {output_image.max():.4f}")
    
    # Convert to PIL
    output_np = (output_image[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
    print(f"Output numpy - min: {output_np.min():.2f}, max: {output_np.max():.2f}, mean: {output_np.mean():.2f}")
    print(f"Unique values in output: {len(np.unique(output_np.astype(np.uint8)))}")
    
    output_pil = Image.fromarray(output_np.astype(np.uint8))
    output_pil.save("debug_output.png")
    print("Saved debug_output.png")
