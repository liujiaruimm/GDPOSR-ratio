import torch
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

# Check UNet adapters
print("\n=== Checking UNet ===")
print(f"UNet has adapters: {hasattr(model.unet, 'peft_config')}")
if hasattr(model.unet, 'peft_config'):
    print(f"PEFT config: {model.unet.peft_config}")
if hasattr(model.unet, 'active_adapters'):
    print(f"Active adapters: {model.unet.active_adapters}")
if hasattr(model.unet, 'active_adapter'):
    print(f"Active adapter (single): {model.unet.active_adapter}")

# Check for LoRA parameters
lora_params = []
all_params = []
for name, param in model.unet.named_parameters():
    all_params.append(name)
    if 'lora' in name:
        lora_params.append(name)
        has_nan = torch.isnan(param).any()
        has_inf = torch.isinf(param).any()
        print(f"  {name}: shape={param.shape}, has_nan={has_nan}, has_inf={has_inf}, mean={param.mean():.6f}")

print(f"\nTotal parameters: {len(all_params)}")
print(f"LoRA parameters: {len(lora_params)}")

if len(lora_params) == 0:
    print("\n!!! WARNING: No LoRA parameters found! LoRA might not be loaded correctly.")
