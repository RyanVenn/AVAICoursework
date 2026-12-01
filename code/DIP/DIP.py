import numpy as np
from models import *

import torch
import torch.nn.functional as F

from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
from utils.denoising_utils import *
import matplotlib.pyplot as plt 

import lpips
import argparse
import os
import time
import csv
import itertools
import copy

parser = argparse.ArgumentParser(
    description="Train a Deep Image Prior model on DIV2k",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--img-id", default="0801")
parser.add_argument("--scale", default=8, type=int, choices=[8, 16])
parser.add_argument("--crop", default=512, type=int)
parser.add_argument("--iters", default=2000, type=int)
parser.add_argument("--learning-rate", default=0.003, type=float)
parser.add_argument("--reg-noise-std", default=1./30, type=float)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--noise-sigma", default=0.0, type=float)
parser.add_argument("--tune-hyperparams", action="store_true")
parser.add_argument("--tune-images", nargs="+", default=["0801", "0806", "0840"], help="Images used for hyperparameter tuning")
parser.add_argument("--eval", action="store_true", help="Run evaluation")
parser.add_argument("--out", default="results/dip_x8.csv", help="Where the ouput results will be stored")
parser.add_argument("--eval-step", default=1, type=int, choices=[1, 5])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.cuda.FloatTensor

HR_DIR = '../../data/DIV2K_valid_HR'
LR_DIR = '../../data/DIV2K_valid_LR_x8'

# Crop images so that the HR and LR pairs align with their scaling
def cropImagePair(hr_img, lr_img, scale, crop):
    # d=4 ensires hr is a multiple of 32 for skip (4*8)
    lr_crop = crop_image(lr_img, d=4)
    
    # get corner crop coorinates
    x0 = (lr_img.size[0] - lr_crop.size[0]) // 2
    y0 = (lr_img.size[1] - lr_crop.size[1]) // 2
    w, h = lr_crop.size
    
    if crop:
        # Gets the lr width and height of the crop based on crop and scale
        # // 4 * 4 ensures it remains divisible by 4
        cw = min(w, crop // scale) // 4 * 4
        ch = min(h, crop // scale) // 4 * 4
        x0 += (w - cw) // 2
        y0 += (h - ch) // 2
        w, h = cw, ch
    
    # Crop the images
    lr_crop = lr_img.crop((x0, y0, x0 + w, y0 + h))
    hr_crop = hr_img.crop((x0*scale, y0*scale, (x0+w)*scale, (y0+h)*scale))
    return hr_crop, lr_crop

# Define the bicubic downscaling operator
def downsampler(x, factor):
    return F.interpolate(x, scale_factor=1/factor, mode='bicubic',
                         antialias=True, align_corners=False)

# Plots the HR, bicubic and reconstructed image at iteration i
def plotIteration(i, lr, hr, recon):
    recon_display = np.clip(torch_to_np(recon), 0, 1)
    recon_display = np.transpose(recon_display, (1, 2, 0))
    
    hr_display = np.transpose(hr, (1, 2, 0))
    
    bicubic_display = F.interpolate(
        lr,
        size=(hr.shape[1], hr.shape[2]),
        mode='bicubic',
        align_corners=False,
    )
    bicubic_display = np.transpose(torch_to_np(bicubic_display), (1, 2, 0))
    bicubic_display = np.clip(bicubic_display, 0, 1)
    
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    
    ax[0].imshow(hr_display)
    ax[0].set_title("High Resolution (Ground Truth)")
    ax[0].axis('off')
    
    ax[1].imshow(bicubic_display)
    ax[1].set_title("Bicubic")
    ax[1].axis('off')
    
    ax[2].imshow(recon_display)
    ax[2].set_title("Reconstruction")
    ax[2].axis('off')
    
    fig.suptitle(f"Iteration {i}")
    plt.tight_layout()
    plt.savefig(
        f"results/iteration_{i}.png"
    )
    plt.close(fig)

# Run the DIP image fitting
def runDIP(args, lpips_fn, cps=(), log=True):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Open high-res and low-res images
    hr_pil = get_image(f'{HR_DIR}/{args.img_id}.png')[0]
    lr_pil = get_image(f'{LR_DIR}/{args.img_id}x8.png')[0]
    hr_pil, lr_pil = cropImagePair(hr_pil, lr_pil, 8, args.crop)
    img_np, lr_np = pil_to_np(hr_pil), pil_to_np(lr_pil)
    lr_torch = np_to_torch(lr_np).type(dtype) 
    img_torch = np_to_torch(img_np).type(dtype)
    
    # Task 2.2: add Gaussian noise to the LR image
    if args.noise_sigma > 0:
        # Seed noise to be different for every image
        np.random.seed(args.seed + int(args.img_id))
        _, lr_np = get_noisy_image(lr_np, args.noise_sigma)
        lr_torch = np_to_torch(lr_np).type(dtype)
        
    # Task 2.3: downscale x8 image to x16
    if args.scale == 16:
        # Downscale x8 image by factor of 2
        lr_torch = downsampler(lr_torch, 2).clamp(0, 1)
        lr_np = torch_to_np(lr_torch)
    
    # Network structure
    net = get_net(32, 'skip', 'reflection',
                    skip_n33d=128, skip_n33u=128, skip_n11=4,
                    num_scales=5, upsample_mode='bilinear').type(dtype)
    
    # Get input for network
    net_input = get_noise(32, 'noise', (img_np.shape[1], img_np.shape[2])).type(dtype).detach()
    net_input_saved, noise = net_input.detach().clone(), net_input.detach().clone()
    
    # Print the number of model parameters
    if log:
        s  = sum([np.prod(list(p.size())) for p in net.parameters()])
        print ('Number of params: %d' % s)
    
    # Define MSE loss
    mse = torch.nn.MSELoss().type(dtype)
    
    i = 0
    os.makedirs("results", exist_ok=True)
    
    # Calculate performance metrics
    def evaluate(evalImg):
            evalImg = evalImg.clamp(0, 1)
            a = torch_to_np(evalImg)
            with torch.no_grad():
                # * 2 - 1 takes image from [0, 1] to [-1, 1] as required for LPIPS
                l = lpips_fn(evalImg * 2 - 1, img_torch * 2 - 1).item()
            return psnr_fn(img_np, a, data_range=1), ssim_fn(img_np, a, channel_axis=0, data_range=1), l
    
    results = []
    def closure():
        nonlocal i, net_input
        
        # Save checkpoint results
        if i in cps:
            with torch.no_grad():
                results.append((i,) + evaluate(net(net_input_saved)))
        
        if args.reg_noise_std > 0:
            net_input = net_input_saved + (noise.normal_() * args.reg_noise_std)
            
        out = net(net_input)  
        loss = mse(downsampler(out, args.scale), lr_torch)
        loss.backward()
        
        if log:
            if i % 10 == 0:
                p = psnr_fn(img_np, np.clip(torch_to_np(out), 0, 1), data_range=1)
                print('Iteration: ', i, ' Loss: ', loss.item(), ' PSNR_gt: ', p)
            if i % 100 == 0:
                plotIteration(i, lr_torch, img_np, out)
            
        i += 1
        return loss
    
    start = time.time()
    params = get_params('net', net, net_input)
    optimize('adam', params, closure, args.learning_rate, args.iters)
    
    if log:
        print(f"time elapsed: {time.time() - start:.2f}s")  

    bicubic = F.interpolate(lr_torch, size=img_torch.shape[-2:], mode='bicubic', align_corners=False)

    if log:
        # Print output results
        with torch.no_grad():
                recon = net(net_input_saved)
        for name, img in [('bicubic', bicubic), ('DIP', recon)]:
            p, s, l = evaluate(img)
            print(f"{name} PSNR {p:.4f} SSIM {s:.4f} LPIPS {l:.4f}")

    return results, evaluate(bicubic)

# Performs a search over selected hyperparameters
def searchParams(args, lpips_fn):
    cps = [500, 1000, 1500, 2000]
    os.makedirs("results", exist_ok=True)
    results = {}
    
    # Write results of hyperparameter tuning to a csv file
    with open("results/dipTuning.csv", "a", newline="") as f:
        w = csv.writer(f)
        for lr, reg in itertools.product([0.003, 0.01, 0.03], [0.0, 1./30, 0.1]):
            for img_id in args.tune_images:
                a = copy.copy(args)
                a.img_id, a.learning_rate, a.reg_noise_std = img_id, lr, reg
                a.iters = max(cps) + 1
                start = time.time()
                res, _ = runDIP(a, lpips_fn, cps, log=False)
                for iteration, p, s, l in res:
                    results.setdefault((lr, reg, iteration), []).append((p, s, l))
                    w.writerow([img_id, lr, reg, iteration, f"PSNR {p:.4f} SSIM {s:.4f} LPIPS {l:.4f}"])
                
                # Print results of configuration
                print(f"{img_id} lr: {lr} reg: {reg} PSNR: {p:.4f} SSIM: {s:.4f} LPIPS: {l:.4f} "
                      f"time elapsed: {time.time() - start:.2f}s")
        
        # Print top 10 hyperparameter results (ranked by PSNR)
        sortedRes = sorted(((np.mean([r[0] for r in v]), np.mean([r[1] for r in v]),
                            np.mean([r[2] for r in v]), k) for k, v in results.items()), reverse=True)
        for p, s, l, (lr, reg, iteration) in sortedRes[:10]:
            print(f"lr: {lr} reg: {reg} iter: {iteration} PSNR: {p:.4f} SSIM: {s:.4f} LPIPS: {l:.4f}")

# Evaluate DIP on a set of images 
def runEvalSet(args, lpips_fn):
    # Get validation images for evaluation
    imgIDs = [f"0{i}" for i in range(801, 901, args.eval_step) if f"0{i}" not in args.tune_images]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
                
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["img_id", "scale", "noise_sigma", "seed", "iters", "dip_psnr",
                        "dip_ssim", "dip_lpips", "bic_psnr", "bic_ssim", "bic_lpips", "time"])
        
        # Evaluate on each of the images and save the results
        for i, imgId in enumerate(imgIDs, 1):
            a = copy.copy(args)
            a.img_id = imgId
            a.iters = args.iters + 1
            start = time.time()
            res, bic = runDIP(a, lpips_fn, [args.iters], log=False)
            _, p, s, l = res[0]
            w.writerow([imgId, args.scale, args.noise_sigma, args.seed, args.iters,
                        p, s, l, bic[0], bic[1], bic[2], time.time() - start])

            print(f"[{i}/{len(imgIDs)}] {imgId} DIP_PSNR {p} BIC_PSNR {bic[0]} elapsed {time.time() - start}s")
            
def main(args):  
    lpips_fn = lpips.LPIPS(net="alex").to(DEVICE)
    if args.tune_hyperparams:
        searchParams(args, lpips_fn)
    elif args.eval:
        runEvalSet(args, lpips_fn)
    else:
        runDIP(args, lpips_fn)
    
if __name__ == "__main__":
    main(parser.parse_args())
