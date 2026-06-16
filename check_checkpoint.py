import torch
import sys
sys.path.append("GDPOSR")

# Load checkpoint and check for nan/inf
sd = torch.load('experiment/GDPOSR/checkpoints/model_3001.pkl', map_location='cpu')

print("Checking checkpoint for NaN/Inf values...")
has_issue = False

for key, param in sd['state_dict_unet'].items():
    if 'lora' in key or 'conv_in' in key:
        has_nan = torch.isnan(param).any().item()
        has_inf = torch.isinf(param).any().item()
        if has_nan or has_inf:
            print(f"  ❌ {key}: has_nan={has_nan}, has_inf={has_inf}")
            has_issue = True

if not has_issue:
    print("✅ No NaN/Inf found in checkpoint weights")
else:
    print("\n⚠️  Checkpoint contains NaN or Inf values!")
    
# Check some statistics
print("\nSample LoRA weight statistics:")
count = 0
for key, param in sd['state_dict_unet'].items():
    if 'lora' in key and count < 5:
        print(f"  {key}: min={param.min():.6f}, max={param.max():.6f}, mean={param.mean():.6f}, std={param.std():.6f}")
        count += 1
