import os
import gc
import lpips
import clip
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.utils import set_seed
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
import copy
import json
from datetime import datetime

import diffusers
from diffusers.utils.import_utils import is_xformers_available
from diffusers.optimization import get_scheduler

import wandb
from cleanfid.fid import get_folder_features, build_feature_extractor, fid_from_feats
import sys
sys.path.append("GDPOSR")
from modelfile.GDPOSR import GDPOSR as GDPOSRModel
from my_utils.training_utils_realsr import parse_args_realsr_training, PairedSROnlineDataset  

from pathlib import Path
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate import DistributedDataParallelKwargs

sys.path.append('GDPOSR')
from GDPOSR.my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix
from diffusers.training_utils import compute_snr
from diffusers import DDPMScheduler, AutoencoderKL
from GDPOSR.losses.grpo import AdaptiveReward as RewardFunction

from ram.models.ram_lora import ram
from ram import inference_ram as inference


def main(args):
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs],
    )

    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "eval"), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "training_data"), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "training_data", "images"), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "training_data", "metrics"), exist_ok=True)
        
        # Save training configuration
        config_path = os.path.join(args.output_dir, "training_data", "config.json")
        with open(config_path, 'w') as f:
            json.dump(vars(args), f, indent=4, default=str)
        
        # Initialize metrics log
        metrics_log = {
            "training_start_time": datetime.now().isoformat(),
            "steps": []
        }

    net_pix2pix = GDPOSRModel(args)
    net_pix2pix.set_train()

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            net_pix2pix.unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available, please install it by running `pip install xformers`")

    if args.gradient_checkpointing:
        net_pix2pix.unet.enable_gradient_checkpointing()

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    net_lpips = lpips.LPIPS(net='vgg').cuda()
    net_lpips.requires_grad_(False)
    net_ARF = RewardFunction()
    net_ARF.requires_grad_(False)

    # # set adapter
    net_pix2pix.unet.set_adapter(['default_encoder', 'default_decoder', 'default_others'])

    # make the optimizer
    layers_to_opt = []
    for n, _p in net_pix2pix.unet.named_parameters():
        if "lora" in n:
            assert _p.requires_grad
            layers_to_opt.append(_p)

    optimizer = torch.optim.AdamW(layers_to_opt, lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,)
    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles, power=args.lr_power,)

    # make the dataloader
    dataset_train = PairedSROnlineDataset(dataset_folder=args.dataset_folder, image_prep=args.train_image_prep, split="train", deg_file_path=args.deg_file_path, args=args)
    dataset_val = PairedSROnlineDataset(dataset_folder=args.dataset_folder, image_prep=args.test_image_prep, split="test", deg_file_path=args.deg_file_path, args=args)
    dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=args.train_batch_size, shuffle=True, num_workers=args.dataloader_num_workers)
    dl_val = torch.utils.data.DataLoader(dataset_val, batch_size=1, shuffle=False, num_workers=0)

    # init RAM
    ram_transforms = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    RAM = ram(pretrained='./ckp/ram_swin_large_14m.pth',
            pretrained_condition=None,
            image_size=384,
            vit='swin_l')
    RAM.eval()
    RAM.to("cuda", dtype=torch.float16)

    # Prepare everything with our `accelerator`.
    net_pix2pix, optimizer, dl_train, lr_scheduler = accelerator.prepare(
        net_pix2pix, optimizer, dl_train, lr_scheduler
    )
    net_lpips, net_ARF = accelerator.prepare(net_lpips, net_ARF)
    # renorm with image net statistics
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

    progress_bar = tqdm(range(0, args.max_train_steps), initial=0, desc="Steps",
        disable=not accelerator.is_local_main_process,)

    # start the training loop
    global_step = 0
    for epoch in range(0, args.num_training_epochs):
        for step, batch in enumerate(dl_train):
            with accelerator.accumulate(net_pix2pix):
                x_src = batch["LR"]
                x_tgt = batch["HR"]
                fedilty_ratio = batch["fedilty_ratio"]
                detail_ratio = batch["detail_ratio"]

                B, C, H, W = x_src.shape
                # image description
                x_tgt_ram = ram_transforms(x_tgt*0.5+0.5)
                caption_r = inference(x_tgt_ram.to(dtype=torch.float16), RAM)
                with torch.no_grad():
                    positive_prompt = []
                    negative_prompt = []
                    for i in range(B):
                        ram_image = x_tgt[i,:,:,:].unsqueeze(0)
                        x_tgt_ram = ram_transforms(ram_image*0.5+0.5)
                        caption = inference(x_tgt_ram.to(dtype=torch.float16), RAM)
                        positive_prompt.append(f'{caption[0]}, {args.positive_prompt}')
                        negative_prompt.append(args.negative_prompt)
                # generate some samples
                net_pix2pix_unwrapped = accelerator.unwrap_model(net_pix2pix)
                sample_images, _, _ = net_pix2pix_unwrapped.GDPOReference(x_src, positive_prompt=positive_prompt, negative_prompt=negative_prompt, args=args, groupsize=args.groupsize)
                # select winning and losing samples:
                x_tgt_re = x_tgt.unsqueeze(1).repeat(1,args.groupsize,1,1,1)
                rewards = net_ARF(sample_images, x_tgt_re, fedilty_ratio, detail_ratio)
                rewards = rewards.cuda()
                b_sample, g_sample, c_sample, h_sample, w_sample = sample_images.shape
                x_src_wl = sample_images.view(b_sample*g_sample, c_sample, h_sample, w_sample)
                ps_wl = []
                nps_wl = []
                for i in range(args.groupsize):
                    ps_wl += positive_prompt
                    nps_wl += negative_prompt
                
                # Forward pass - process all candidates together for consistent noise
                x_tgt_pred, latents_pred, model_pred, prompt_embeds, neg_prompt_embeds, noise, ref_output_image, ref_x_denoised, ref_model_pred = net_pix2pix(
                    x_src_wl, 
                    positive_prompt=ps_wl, 
                    negative_prompt=nps_wl, 
                    args=args,
                    return_image=False,
                )
                
                # GDPO / reference-ratio SAPO-GDPO loss calculation
                model_losses_raw = (model_pred - noise).pow(2).mean(dim=[1,2,3]).view(b_sample, g_sample)
                ref_losses_raw = (ref_model_pred - noise).pow(2).mean(dim=[1,2,3]).view(b_sample, g_sample)
                
                scale_term = -0.5 * 5000
                
                if args.use_reference_ratio_gdpo:
                    # Reference-ratio SAPO-GDPO branch
                    eta_ref = scale_term * (model_losses_raw - ref_losses_raw)
                    eta_ref = torch.clamp(
                        eta_ref,
                        min=-args.sapo_ratio_clip,
                        max=args.sapo_ratio_clip,
                    )
                    ratio_ref = torch.exp(eta_ref)
                    
                    tau = torch.where(
                        rewards >= 0,
                        torch.full_like(rewards, args.sapo_tau_pos),
                        torch.full_like(rewards, args.sapo_tau_neg),
                    )
                    
                    gated_eta = torch.log(
                        2.0 * torch.sigmoid(tau * (ratio_ref - 1.0)) + args.sapo_eps
                    )
                    
                    inside_term = (rewards * gated_eta).sum(dim=1)
                    model_diff = (rewards * model_losses_raw).sum(dim=1)
                    ref_diff = (rewards * ref_losses_raw).sum(dim=1)
                else:
                    # Original GDPO branch
                    ratio_ref = None
                    gated_eta = None
                    model_diff = (rewards * model_losses_raw).sum(dim=1)
                    ref_diff = (rewards * ref_losses_raw).sum(dim=1)
                    inside_term = scale_term * (model_diff - ref_diff)
                
                implicit_acc = (inside_term > 0).sum().float() / inside_term.size(0)
                gdpo_loss = -F.logsigmoid(inside_term).mean()
                loss = gdpo_loss
                
                # Check for NaN in loss
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"Warning: NaN or Inf detected in loss at step {global_step}")
                    print(f"  model_diff: {model_diff}")
                    print(f"  ref_diff: {ref_diff}")
                    print(f"  rewards: {rewards}")
                    print(f"  Skipping this step...")
                    optimizer.zero_grad(set_to_none=args.set_grads_to_none)
                    continue

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(layers_to_opt, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)


            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    logs = {}
                    # log all the losses and metrics
                    logs["loss"] = gdpo_loss.detach().item()
                    logs["implicit_acc"] = implicit_acc.detach().item()
                    logs["model_diff_mean"] = model_diff.mean().detach().item()
                    logs["ref_diff_mean"] = ref_diff.mean().detach().item()
                    logs["rewards_mean"] = rewards.mean().detach().item()
                    logs["rewards_std"] = rewards.std().detach().item()
                    logs["learning_rate"] = lr_scheduler.get_last_lr()[0]
                    logs["epoch"] = epoch
                    
                    # log reference-ratio SAPO-GDPO specific metrics
                    if args.use_reference_ratio_gdpo:
                        logs["sapo_ratio_mean"] = ratio_ref.detach().mean().item()
                        logs["sapo_ratio_std"] = ratio_ref.detach().std().item()
                        logs["sapo_ratio_min"] = ratio_ref.detach().min().item()
                        logs["sapo_ratio_max"] = ratio_ref.detach().max().item()
                        logs["sapo_gated_eta_mean"] = gated_eta.detach().mean().item()
                        logs["sapo_gated_eta_std"] = gated_eta.detach().std().item()
                        logs["sapo_gated_eta_min"] = gated_eta.detach().min().item()
                        logs["sapo_gated_eta_max"] = gated_eta.detach().max().item()
                    else:
                        logs["sapo_ratio_mean"] = float("nan")
                        logs["sapo_ratio_std"] = float("nan")
                        logs["sapo_ratio_min"] = float("nan")
                        logs["sapo_ratio_max"] = float("nan")
                        logs["sapo_gated_eta_mean"] = float("nan")
                        logs["sapo_gated_eta_std"] = float("nan")
                        logs["sapo_gated_eta_min"] = float("nan")
                        logs["sapo_gated_eta_max"] = float("nan")
                    
                    # Record detailed step data
                    step_data = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": logs["loss"],
                        "implicit_acc": logs["implicit_acc"],
                        "model_diff_mean": logs["model_diff_mean"],
                        "ref_diff_mean": logs["ref_diff_mean"],
                        "rewards_mean": logs["rewards_mean"],
                        "rewards_std": logs["rewards_std"],
                        "learning_rate": logs["learning_rate"],
                        "timestamp": datetime.now().isoformat()
                    }
                    metrics_log["steps"].append(step_data)
                    
                    progress_bar.set_postfix(**logs)

                    # Save sample images periodically
                    if global_step % args.eval_freq == 0 or global_step == 1:
                        # Save input, output and reference images
                        save_dir = os.path.join(args.output_dir, "training_data", "images", f"step_{global_step}")
                        os.makedirs(save_dir, exist_ok=True)
                        
                        # Generate images for visualization (with return_image=True)
                        with torch.no_grad():
                            vis_x_tgt_pred, _, _, _, _, _, vis_ref_output, _, _ = net_pix2pix(
                                x_src[:1],
                                positive_prompt=positive_prompt[:1],
                                negative_prompt=negative_prompt[:1],
                                args=args,
                                return_image=True,
                            )
                        
                        # Save a few samples
                        num_samples_to_save = min(1, B)
                        for i in range(num_samples_to_save):
                            # Save LR input
                            lr_img = (x_src[i].detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
                            lr_img = np.clip(lr_img, 0, 255).astype(np.uint8)
                            Image.fromarray(lr_img).save(os.path.join(save_dir, f"sample_{i}_input_LR.png"))
                            
                            # Save HR ground truth
                            hr_img = (x_tgt[i].detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
                            hr_img = np.clip(hr_img, 0, 255).astype(np.uint8)
                            Image.fromarray(hr_img).save(os.path.join(save_dir, f"sample_{i}_gt_HR.png"))
                            
                            # Save predicted output
                            pred_img = (vis_x_tgt_pred[i].detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
                            pred_img = np.clip(pred_img, 0, 255).astype(np.uint8)
                            Image.fromarray(pred_img).save(os.path.join(save_dir, f"sample_{i}_output_pred.png"))
                            
                            # Save reference output
                            ref_img = (vis_ref_output[i].detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
                            ref_img = np.clip(ref_img, 0, 255).astype(np.uint8)
                            Image.fromarray(ref_img).save(os.path.join(save_dir, f"sample_{i}_reference.png"))
                        
                        # Save generated candidate samples
                        for i in range(min(args.groupsize, sample_images.shape[1])):
                            cand_img = (sample_images[0, i].detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
                            cand_img = np.clip(cand_img, 0, 255).astype(np.uint8)
                            Image.fromarray(cand_img).save(os.path.join(save_dir, f"candidate_{i}.png"))
                        
                        # Save sample-wise rewards
                        rewards_data = {
                            "step": global_step,
                            "rewards": rewards.detach().cpu().numpy().tolist(),
                            "model_losses": model_losses.detach().cpu().numpy().tolist(),
                            "ref_losses": ref_losses.detach().cpu().numpy().tolist(),
                        }
                        with open(os.path.join(save_dir, "rewards_data.json"), 'w') as f:
                            json.dump(rewards_data, f, indent=2)
                        
                        # Save prompts used
                        with open(os.path.join(save_dir, "prompts.txt"), 'w') as f:
                            f.write("Positive prompts:\n")
                            for p in positive_prompt[:num_samples_to_save]:
                                f.write(f"  - {p}\n")
                            f.write(f"\nNegative prompt:\n  - {negative_prompt[0]}\n")

                    # checkpoint the model
                    if global_step % 500 == 0 and global_step > 0:
                        outf = os.path.join(args.output_dir, "checkpoints", f"model_{global_step}.pkl")
                        accelerator.unwrap_model(net_pix2pix).save_model(outf)
                        print(f"Saved checkpoint at step {global_step}")
                        
                        # Save metrics log at checkpoints
                        metrics_path = os.path.join(args.output_dir, "training_data", "metrics", f"metrics_up_to_step_{global_step}.json")
                        with open(metrics_path, 'w') as f:
                            json.dump(metrics_log, f, indent=2)

                    accelerator.log(logs, step=global_step)


if __name__ == "__main__":
    args = parse_args_realsr_training()
    try:
        main(args)
    except Exception as e:
        # Save any collected data even if training fails
        print(f"Training interrupted: {e}")
        raise
