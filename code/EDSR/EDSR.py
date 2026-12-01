import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.utils import save_image
from torch.utils.data import Dataset, DataLoader

from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
from utils.denoising_utils import *

from PIL import Image

import lpips

import argparse
import math
import glob
import os
import random
import time
import csv

# Model adapted from the Enhanced Deep Super-Resolution Network (Lim et al. https://arxiv.org/abs/1707.02921)

parser = argparse.ArgumentParser(
    description="Train an Enhanced Deep Residual Network on DIV2k",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--img-id", default=None)
parser.add_argument("--scale", default=8, type=int, choices=[8, 16])
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--noise-sigma", default=0.0, type=float)
parser.add_argument("--patch-size", default=48, type=int)
parser.add_argument("--batch-size", default=16, type=int)
parser.add_argument("--crop", default=512, type=int)
parser.add_argument("--learning-rate", default=1e-4, type=float)
parser.add_argument("--epochs", default=20, type=int)
parser.add_argument("--repeats", default=16, type=int)
parser.add_argument("--num-workers", default=4, type=int)
parser.add_argument("--tune-images", nargs="+", default=["0801", "0806", "0840"], help="Images used for hyperparameter tuning")
parser.add_argument("--eval", action="store_true", help="Run evaluation")
parser.add_argument("--out", default="results/edsr_x8.csv", help="Where the output results will be stored")
parser.add_argument("--pre-trained", default=None, help="Location of a pre-trained model")
parser.add_argument("--eval-step", default=1, type=int, choices=[1, 5])
parser.add_argument("--save", action="store_true", help="Whether the evaluation result should be saved")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.cuda.FloatTensor

HR_TRAIN_DIR = '../../data/DIV2K_train_HR'
LR_TRAIN_DIR = '../../data/DIV2K_train_LR_x8'
HR_VALID_DIR = '../../data/DIV2K_valid_HR'
LR_VALID_DIR = '../../data/DIV2K_valid_LR_x8'

# RGB MEAN of the DIV2K training set
RGB_MEAN = [0.44882890582084656, 0.4371379613876343, 0.4040371775627136]

# Crop images so that the HR and LR pairs align with their scaling
def crop_image_pair(hr_img, lr_img, scale, crop):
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

# Adds and subtracts the dataset RGB mean
class MeanShift(nn.Module):
    def __init__(self, rgbMean, sign):
        super().__init__()
        self.register_buffer("mean", torch.tensor(rgbMean).view(1, 3, 1, 1) * sign)
    
    def forward(self, x):
        return x + self.mean   

# Residual block as defined in paper
class ResBlock(nn.Module):
    def __init__(self, nFeatures=64):
        super().__init__()
        self.cn1 = nn.Conv2d(nFeatures, nFeatures, 3, padding=1)
        self.relu = nn.ReLU()
        self.cn2 = nn.Conv2d(nFeatures, nFeatures, 3, padding=1)
        
    def forward(self, x):
        res = self.cn2(self.relu(self.cn1(x)))
        return x + res

# Upsample block as defined in paper
class UpBlock(nn.Module):
    def __init__(self, nFeatures=64, scale=8):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(int(math.log2(scale))):
            self.layers.append(nn.Sequential(
                nn.Conv2d(nFeatures, nFeatures * 4, 3, padding=1),
                nn.PixelShuffle(2),
            ))
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
# EDSR model containing the full architecture as designed in the paper
class EDSR(nn.Module):
    def __init__(self, rgbMean, nFeatures=64, nBlocks=16, scale=8):
        super().__init__()
        self.nFeatures = nFeatures
        self.nBlocks = nBlocks
        self.scale = scale
        self.subMean = MeanShift(rgbMean, -1)
        self.head = nn.Conv2d(3, nFeatures, 3, padding=1)
        body = [ResBlock(nFeatures) for _ in range(nBlocks)]
        body.append(nn.Conv2d(nFeatures, nFeatures, 3, padding=1))
        self.body = nn.Sequential(*body)
        self.upsample = UpBlock(nFeatures, scale)
        self.tail = nn.Conv2d(nFeatures, 3, 3, padding=1)
        self.addMean = MeanShift(rgbMean, 1)
    
    def forward(self, x):
        x = self.subMean(x)
        x = self.head(x)
        x = self.body(x) + x
        x = self.tail(self.upsample(x))
        return self.addMean(x)

# Used to calculate RGB_MEAN values
def calculateMeanRGB(hrDir):
    total, count = torch.zeros(3), 0
    for file in sorted(glob.glob(os.path.join(hrDir, "*.png"))):
        img = TF.to_tensor(Image.open(file).convert("RGB"))
        
        # (1, 2) adds up over height and width
        total += img.sum(dim=(1, 2))
        count += img.shape[1] * img.shape[2]
    return (total / count).tolist()

# Define the bicubic downscaling operator
def downsampler(x, factor):
    return F.interpolate(x, scale_factor=1/factor, mode='bicubic',
                         antialias=True, align_corners=False)

# DIV2K dataset loader
# repeats sets how many random patches of each image are used each epoch
class DIV2KData(Dataset): 
    def __init__(self, hrDir, lrDir, scale, patchSize, repeats):
        super().__init__()
        self.hrFiles = sorted(glob.glob(os.path.join(hrDir, "*.png")))
        self.lrDir, self.scale, self.patchSize, self.repeats = lrDir, scale, patchSize, repeats
    
    def __len__(self):
        return len(self.hrFiles) * self.repeats
    
    def __getitem__(self, index):
        # Open high-res and low-res images
        hrFile = self.hrFiles[index % len(self.hrFiles)]
        path = os.path.splitext(os.path.basename(hrFile))[0]
        hr = Image.open(hrFile).convert("RGB")
        lr = Image.open(os.path.join(self.lrDir, f"{path}x8.png")).convert("RGB")
        
        # Generate image patches
        x0 = random.randint(0, min(lr.size[0], hr.size[0] // 8) - self.patchSize) // 2 * 2
        y0 = random.randint(0, min(lr.size[1], hr.size[1] // 8) - self.patchSize) // 2 * 2
        lrPatch = TF.to_tensor(lr.crop((x0, y0, x0 + self.patchSize, y0 + self.patchSize)))
        hrPatch = TF.to_tensor(hr.crop((x0*8, y0*8, (x0 + self.patchSize)*8, (y0 + self.patchSize)*8)))
        
        # task 2.3: downscale x8 image to x16
        if self.scale == 16:
            # Downscale x8 image by factor of 2
            lrPatch = downsampler(lrPatch[None], 2).clamp(0, 1)[0]
        
        # Random flips and rotations
        if random.random() < 0.5:
            lrPatch, hrPatch = lrPatch.flip(-1), hrPatch.flip(-1)
            
        k = random.randint(0, 3)
        return torch.rot90(hrPatch, k, (1, 2)), torch.rot90(lrPatch, k, (1, 2))

# Train EDSR model
def trainEDSR(args):
    # Load the DIV2K training data and initialise model
    loader = DataLoader(DIV2KData(HR_TRAIN_DIR, LR_TRAIN_DIR, args.scale, args.patch_size, args.repeats),
                        batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
                        pin_memory=DEVICE.type == "cuda")
    edsr = EDSR(RGB_MEAN, scale=args.scale).to(DEVICE)
    if args.pre_trained:
        edsr.load_state_dict(torch.load(args.pre_trained, map_location=DEVICE), strict=False)
        
      # Print the number of model parameters
    print("Number of params: ", sum([np.prod(list(p.size())) for p in edsr.parameters()]))    
    
    # Initialise optimiser using paper parameters 
    optim = torch.optim.Adam(lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8, params=edsr.parameters())    
    savedModel = f"edsr_x{args.scale}.pt"
    
    start = time.time()
    for epoch in range(args.epochs):
        totalLoss = 0.0
        for hr, lr in loader:
            hr, lr = hr.to(DEVICE), lr.to(DEVICE)
            loss = F.l1_loss(edsr(lr), hr)
            optim.zero_grad()
            loss.backward()
            optim.step()
            totalLoss += loss.item()
        
        # Print loss and save model at each epoch
        print(f"epoch {epoch+1}/{args.epochs} mean L1 {totalLoss / len(loader)} "
              f"elapsed {time.time() - start}")
        torch.save(edsr.state_dict(), savedModel)

# Calculate performance metrics
def metrics(sr, hr, lpips_fn):
    sr, hr = sr.clamp(0,1), hr.clamp(0, 1)
    srNP = sr[0].permute(1, 2, 0).cpu().numpy()
    hrNP = hr[0].permute(1, 2, 0).cpu().numpy()
    with torch.no_grad():
        l = lpips_fn(sr * 2 - 1, hr * 2 - 1).item()
    return psnr_fn(hrNP, srNP, data_range=1), ssim_fn(hrNP, srNP, channel_axis=2, data_range=1), l

# Evaluate performance on imgId
@torch.no_grad()
def evaluate(edsr, imgId, lpips_fn, crop, scale, noise_sigma, seed, save):
    # Open high-res and low-res images
    hr = Image.open(f"{HR_VALID_DIR}/{imgId}.png").convert("RGB")
    lr = Image.open(f"{LR_VALID_DIR}/{imgId}x8.png").convert("RGB")
    hr, lr = crop_image_pair(hr, lr, 8, crop)
    hr = TF.to_tensor(hr)[None].to(DEVICE)
    lr = TF.to_tensor(lr)[None].to(DEVICE)
    
    # task 2.2: add Gaussian noise to the LR image
    if noise_sigma > 0:
        # Seed noise to be different for every image
        np.random.seed(seed + int(imgId))
        _, lr = get_noisy_image(lr[0].cpu().numpy(), noise_sigma)
        lr = np_to_torch(lr).type(dtype)

    # task 2.3 downscale x8 images to x16
    if scale == 16:
        lr = downsampler(lr, 2).clamp(0, 1)
    
    # Save results and return performance metrics
    sr = edsr(lr)
    bicubic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
    
    if save:
        save_image(torch.cat([bicubic, sr.clamp(0, 1), hr.clamp(0, 1)]), f"results/EDSR_{imgId}.png", nrow=3)
    
    return metrics(sr, hr, lpips_fn), metrics(bicubic, hr, lpips_fn)

# Evaluate performance on a set of images
def runEvalSet(args, lpips_fn):
    # Get validation images for evaluation
    imgIDs = [f"0{i}" for i in range(801, 901, args.eval_step) if f"0{i}" not in args.tune_images]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    
    # Load trained model
    edsr = EDSR(RGB_MEAN,  scale=args.scale).to(DEVICE)
    edsr.load_state_dict(torch.load(f"edsr_x{args.scale}.pt", map_location=DEVICE))
    edsr.eval()
    
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["img_id", "scale", "noise_sigma", "seed", "edsr_psnr",
                        "edsr_ssim", "edsr_lpips", "bic_psnr", "bic_ssim", "bic_lpips", "time"])
        # Evaluate on each of the images and save the results
        for i, imgId in enumerate(imgIDs, 1):
            start = time.time()
            res, bic = evaluate(edsr, imgId, lpips_fn, args.crop, args.scale, args.noise_sigma, args.seed, args.save)
            p, s, l = res
            w.writerow([imgId, args.scale, args.noise_sigma, args.seed,
                        p, s, l, bic[0], bic[1], bic[2], time.time() - start])
            print(f"[{i}/{len(imgIDs)}] {imgId} EDSR_PSNR {p} BIC_PSNR {bic[0]} elapsed {time.time() - start}s")

def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.save:
        edsr = EDSR(RGB_MEAN,  scale=args.scale).to(DEVICE)
        edsr.load_state_dict(torch.load(f"edsr_x{args.scale}.pt", map_location=DEVICE))
        edsr.eval()
        evaluate(edsr, args.img_id, lpips.LPIPS(net="alex").to(DEVICE), args.crop, args.scale, args.noise_sigma, args.seed, args.save)
        return
    if args.eval:
        runEvalSet(args, lpips.LPIPS(net="alex").to(DEVICE))
        return
    trainEDSR(args)

if __name__ == "__main__":
    main(parser.parse_args())