import numpy as np

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
import torchvision.transforms.functional as TF

from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
from utils.denoising_utils import *

from models.siren import Siren

import lpips

import argparse
import os
import time
import csv
import itertools
import copy

parser = argparse.ArgumentParser(
    description="Train a SIREN (INR) on DIV2k",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--img-id", default="0801")
parser.add_argument("--scale", default=8, type=int, choices=[8, 16])
parser.add_argument("--crop", default=512, type=int)
parser.add_argument("--iters", default=2000, type=int)
parser.add_argument("--learning-rate", default=1e-4, type=float)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--noise-sigma", default=0.0, type=float)
parser.add_argument("--omega", default=30, type=int)
parser.add_argument("--hidden-features", default=256, type=int)
parser.add_argument("--hidden-layers", default=3, type=int)
parser.add_argument("--tune-hyperparams", action="store_true")
parser.add_argument("--tune-images", nargs="+", default=["0801", "0806", "0840"], help="Images used for hyperparameter tuning")
parser.add_argument("--eval", action="store_true", help="Run evaluation")
parser.add_argument("--out", default="results/inr_x8.csv", help="Where the output results will be stored")
parser.add_argument("--eval-step", default=1, type=int, choices=[1, 5])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.cuda.FloatTensor

HR_DIR = '../../data/DIV2K_valid_HR'
LR_DIR = '../../data/DIV2K_valid_LR_x8'
    
# Crop images so that the HR and LR pairs align with their scaling
def crop_image_pair(hr_img, lr_img, scale, crop):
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

# Get (y, x) grid of pixel coordinate centres in [-1, 1]
def get_mgrid(h, w):
    ys = (torch.arange(h) + 0.5) / h * 2 - 1
    xs = (torch.arange(w) + 0.5) / w * 2 - 1
    
    # Flatten into list of coordinates
    return torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).reshape(-1, 2)

# Calculate performance metrics
def evaluate(sr, hr, lpips_fn):
    sr, hr = sr.clamp(0, 1), hr.clamp(0, 1)
    s = sr[0].permute(1, 2, 0).cpu().numpy()
    h = hr[0].permute(1, 2, 0).cpu().numpy()
    with torch.no_grad():
        lp = lpips_fn(sr * 2 - 1, hr * 2 - 1).item()
    return psnr_fn(h, s, data_range=1), ssim_fn(h, s, channel_axis=2, data_range=1), lp

# Query SIREN on the HR coordinate grid
@torch.no_grad()
def render(siren, coords, H, W):
    # 65536 = 262144 / 4 where 262144 is 512*512 (no. of HR coords)
    # Splitting the coordinates makes it a lighter computational task
    out = torch.cat([siren(c)[0] for c in coords.split(65536)])
    
    # Map back to [0, 1] and turn into a (1, 3, H, W) image tensor
    return ((out + 1) / 2).reshape(H, W, 3).permute(2, 0, 1)[None]

# Run the SIREN image fitting
def runINR(args, lpips_fn, cps=(), log=True):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Open high-res and low-res images
    hr_pil = get_image(f'{HR_DIR}/{args.img_id}.png')[0]
    lr_pil = get_image(f'{LR_DIR}/{args.img_id}x8.png')[0]
    hr_pil, lr_pil = crop_image_pair(hr_pil, lr_pil, 8, args.crop)
    hr_img = TF.to_tensor(hr_pil)[None].to(DEVICE)
    lr_img = TF.to_tensor(lr_pil)[None].to(DEVICE)
    
    # task 2.2: add Gaussian noise to the LR image
    if args.noise_sigma > 0:
        # Seed noise to be different for every image
        np.random.seed(args.seed + int(args.img_id))
        _, lr_img = get_noisy_image(lr_img[0].cpu().numpy(), args.noise_sigma)
        lr_img = np_to_torch(lr_img).type(dtype)
        
    # task 2.3: downscale x8 image to x16
    if args.scale == 16:
        # Downscale x8 image by factor of 2
        lr_img = downsampler(lr_img, 2).clamp(0, 1)

    # Initialise SIREN model and coordinate grids
    siren = Siren(in_features=2, out_features=3, hidden_features=args.hidden_features,
                    hidden_layers=args.hidden_layers, outermost_linear=True, first_omega_0=args.omega).to(DEVICE)
    H, W = hr_img.shape[-2:]
    h, w = lr_img.shape[-2:]
    hr_coords = get_mgrid(H, W).to(DEVICE)
    lr_coords = get_mgrid(h, w).to(DEVICE)
    
    # Print the number of model parameters
    if log:
        s  = sum([np.prod(list(p.size())) for p in siren.parameters()])
        print ('Number of params: %d' % s)
    
    # Initialise optimiser and evaluation metrics
    optim = torch.optim.Adam(lr=args.learning_rate, params=siren.parameters())
    bicubic = F.interpolate(lr_img, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
    mse = torch.nn.MSELoss().type(dtype)
    lr_pixels = (lr_img * 2 - 1)[0].permute(1, 2, 0).reshape(-1, 3)
    
    os.makedirs("results", exist_ok=True)
    start = time.time()
    results = []
    
    for i in range(1, args.iters + 1):
        out, _ = siren(lr_coords)
        loss = mse(out, lr_pixels)
        optim.zero_grad()
        loss.backward()
        optim.step()
        
        # Save checkpoint results
        if i in cps:
            sr = render(siren, hr_coords, H, W)
            results.append((i,) + evaluate(sr, hr_img, lpips_fn))
        
        if (i % 100 == 0 or i == args.iters) and log:
            sr = render(siren, hr_coords, H, W)
            p = psnr_fn(hr_img[0].cpu().numpy(), sr.clamp(0, 1)[0].cpu().numpy(), data_range=1)
            print ('Iteration: ', i, ' Loss: ', loss.item(), ' PSNR_gt: ', p)  
            save_image(torch.cat([sr.clamp(0, 1), hr_img]), f"results/inr_{args.img_id}_{i}.png", nrow=2) 

    elapsed = time.time() - start

    if log:
        print(f"time elapsed: {elapsed:.2f}s")  
        
        # Print output results
        for name, img in [("bicubic", bicubic), ("siren", sr)]:
            p, s, l = evaluate(img, hr_img, lpips_fn)
            print (f"{name} PSNR {p:.4f} SSIM {s:.4f} LPIPS {l:.4f}")   
        
        save_image(torch.cat([bicubic, sr.clamp(0, 1), hr_img]), f"results/inr_{args.img_id}.png", nrow=3)
    
    return results, evaluate(bicubic, hr_img, lpips_fn)
    
# Performs a search over selected hyperparameters
# Also tested: omega - [10, 20, 30, 45, 60], lr - [1e-4, 3e-4, 1e-3]
def searchParams(args, lpips_fn):
    cps = [250, 500, 1000, 2000, 4000]
    os.makedirs("results", exist_ok=True)
    results = {}
    
    # Write results of hyperparameter tuning to a csv file
    with open("results/inrTuning.csv", "a", newline="") as f:
        w = csv.writer(f)
        for hiddenFeatures, hiddenLayers in itertools.product([128, 256, 512], [2, 3, 4]):
            for img_id in args.tune_images:
                a = copy.copy(args)
                a.img_id, a.hidden_features, a.hidden_layers, a.iters = img_id, hiddenFeatures, hiddenLayers, max(cps)
                start = time.time()
                res, _ = runINR(a, lpips_fn, cps, log=False)
                for iteration, p, s, l in res:
                    results.setdefault((hiddenFeatures, hiddenLayers, iteration), []).append((p, s, l))
                    w.writerow([img_id, hiddenFeatures, hiddenLayers, iteration, f"PSNR {p:.4f} SSIM {s:.4f} LPIPS {l:.4f}"])

                # Print results of configuration
                print(f"{img_id} hiddenFeatures: {hiddenFeatures} hiddenLayers: {hiddenLayers} PSNR: {p:.4f} SSIM: {s:.4f} LPIPS: {l:.4f} "
                      f"time elapsed: {time.time() - start:.2f}s")
        
        # Print top 10 hyperparameter results (ranked by PSNR)
        sortedRes = sorted(((np.mean([r[0] for r in v]), np.mean([r[1] for r in v]),
                            np.mean([r[2] for r in v]), k) for k, v in results.items()), reverse=True)
        for p, s, l, (hiddenFeatures, hiddenLayers, iteration) in sortedRes[:10]:
            print(f"hiddenFeatures: {hiddenFeatures} hiddenLayers: {hiddenLayers} iter: {iteration} PSNR: {p:.4f} SSIM: {s:.4f} LPIPS: {l:.4f}")

# Evaluate INR on a set of images
def runEvalSet(args, lpips_fn):
    # Get validation images for evaluation
    imgIDs = [f"0{i}" for i in range(801, 901, args.eval_step) if f"0{i}" not in args.tune_images]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
                
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["img_id", "scale", "noise_sigma", "seed", "iters", "inr_psnr",
                        "inr_ssim", "inr_lpips", "bic_psnr", "bic_ssim", "bic_lpips", "time"])
        
        # Evaluate on each of the images and save the results
        for i, imgId in enumerate(imgIDs, 1):
            a = copy.copy(args)
            a.img_id = imgId
            start = time.time()
            res, bic = runINR(a, lpips_fn, [args.iters], log=False)
            _, p, s, l = res[0]
            w.writerow([imgId, args.scale, args.noise_sigma, args.seed, args.iters,
                        p, s, l, bic[0], bic[1], bic[2], time.time() - start])
            print(f"[{i}/{len(imgIDs)}] {imgId} INR_PSNR {p} BIC_PSNR {bic[0]} elapsed {time.time() - start}s")

def main(args):
    lpips_fn = lpips.LPIPS(net="alex").to(DEVICE)
    if args.tune_hyperparams:
        searchParams(args, lpips_fn)
    elif args.eval:
        runEvalSet(args, lpips_fn)
    else:
        runINR(args, lpips_fn)
            
if __name__ == "__main__":
    main(parser.parse_args())
    