"""
train.py - Self-Contained U-Net Training for Road Surface Crack Detection.
Run:
    python train.py
"""

import os
import csv
import json
import time
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Configuration and hyperparameters
ENV = os.environ.get("RUN_ENV", "local").lower()
ROOT = Path("/content/drive/MyDrive/Road_Damage_Project") if ENV == "colab" else Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
CRACK_SPLIT_DIR = DATA_DIR / "crack" / "splits"
EXP_DIR = ROOT / "experiments" / "crack_stage2_unet_finetuned"
EXP_DIR.mkdir(parents=True, exist_ok=True)

IMG_HEIGHT = 256
IMG_WIDTH = 256
BATCH_SIZE = 8
EPOCHS = 40
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()


# Dataset and augmentation
def get_train_transforms():
    return A.Compose([
        A.Resize(IMG_HEIGHT, IMG_WIDTH),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def get_val_transforms():
    return A.Compose([
        A.Resize(IMG_HEIGHT, IMG_WIDTH),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.exists():
        return p
    parts = p.parts
    if "data" in parts:
        candidate = ROOT / Path(*parts[parts.index("data"):])
        if candidate.exists():
            return candidate
    return p

class SegmentationDataset(Dataset):
    def __init__(self, manifest_csv: Path, transform=None):
        self.transform = transform
        self.pairs = []
        with open(manifest_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.pairs.append((row["image_path"], row["mask_path"]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_raw, mask_raw = self.pairs[idx]
        img_p, mask_p = resolve_path(img_raw), resolve_path(mask_raw)

        image = cv2.imread(str(img_p))
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_p}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_p}")
        mask = (mask > 127).astype(np.uint8)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].float()
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
        else:
            image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
            mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).unsqueeze(0).float()

        return image, mask


# U-Net architecture
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        if dh > 0 or dw > 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_features=32):
        super().__init__()
        f = base_features
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = Down(f, f * 2)
        self.enc3 = Down(f * 2, f * 4)
        self.enc4 = Down(f * 4, f * 8)
        self.bottleneck = Down(f * 8, f * 16)
        self.dec4 = Up(f * 16 + f * 8, f * 8)
        self.dec3 = Up(f * 8 + f * 4, f * 4)
        self.dec2 = Up(f * 4 + f * 2, f * 2)
        self.dec1 = Up(f * 2 + f, f)
        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b  = self.bottleneck(e4)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return torch.sigmoid(self.out_conv(d1))


# Loss functions and metrics
def dice_loss(pred, target, smooth=1e-6):
    pred, target = pred.float(), target.float()
    dim = tuple(range(1, pred.ndim))
    inter = (pred * target).sum(dim=dim)
    union = pred.sum(dim=dim) + target.sum(dim=dim)
    return (1.0 - (2.0 * inter + smooth) / (union + smooth)).mean()

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_w = bce_weight
        self.dice_w = dice_weight
        self.bce_fn = nn.BCELoss()

    def forward(self, pred, target):
        p = pred.float().clamp(1e-7, 1.0 - 1e-7)
        t = target.float()
        return self.bce_w * self.bce_fn(p, t) + self.dice_w * dice_loss(p, t)

def compute_iou_dice(pred, target, threshold=0.5, smooth=1e-6):
    with torch.no_grad():
        p_bin = (pred > threshold).float()
        inter = (p_bin * target).sum(dim=(1, 2, 3))
        union = (p_bin + target).clamp(0, 1).sum(dim=(1, 2, 3))
        denom = p_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        iou = ((inter + smooth) / (union + smooth)).mean().item()
        dice = ((2.0 * inter + smooth) / (denom + smooth)).mean().item()
    return iou, dice


# Training loop
def main():
    print(f"--- Training Road Crack Detection U-Net on {DEVICE} ---")

    train_csv = CRACK_SPLIT_DIR / "train.csv"
    val_csv = CRACK_SPLIT_DIR / "val.csv"
    if not train_csv.exists():
        train_csv = CRACK_SPLIT_DIR / "stage1_train.csv"
        val_csv = CRACK_SPLIT_DIR / "stage1_val.csv"

    train_loader = DataLoader(
        SegmentationDataset(train_csv, transform=get_train_transforms()),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        SegmentationDataset(val_csv, transform=get_val_transforms()),
        batch_size=BATCH_SIZE, shuffle=False, pin_memory=torch.cuda.is_available()
    )
    print(f"Dataset Loaded: {len(train_loader.dataset)} train samples, {len(val_loader.dataset)} val samples.")

    model = UNet(in_channels=3, out_channels=1, base_features=32).to(DEVICE)
    loss_fn = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_val_iou = 0.0
    patience = 8
    epochs_no_improve = 0
    best_model_path = EXP_DIR / "best_model.pth"
    log_csv = EXP_DIR / "train_log.csv"

    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_iou", "val_loss", "val_iou", "val_dice", "time_s"])

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()

        # Training Step
        model.train()
        t_loss, t_iou = 0.0, 0.0
        loop = tqdm(train_loader, desc=f"Epoch {ep:02d}/{EPOCHS:02d} [Train]", leave=False)
        for images, masks in loop:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                preds = model(images)
                loss = loss_fn(preds, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            iou, _ = compute_iou_dice(preds.detach(), masks)
            t_loss += loss.item()
            t_iou += iou
            loop.set_postfix(loss=f"{loss.item():.4f}", iou=f"{iou:.4f}")

        t_loss /= len(train_loader)
        t_iou /= len(train_loader)

        # Validation Step
        model.eval()
        v_loss, v_iou, v_dice = 0.0, 0.0, 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    preds = model(images)
                    loss = loss_fn(preds, masks)

                iou, dice = compute_iou_dice(preds, masks)
                v_loss += loss.item()
                v_iou += iou
                v_dice += dice

        v_loss /= len(val_loader)
        v_iou /= len(val_loader)
        v_dice /= len(val_loader)

        scheduler.step(v_iou)
        elapsed = time.time() - t0

        is_best = v_iou > best_val_iou
        if is_best:
            best_val_iou = v_iou
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            tag = f"--> SAVED BEST (Val IoU: {v_iou:.4f})"
        else:
            epochs_no_improve += 1
            tag = f"(patience: {epochs_no_improve}/{patience})"

        print(f"Epoch {ep:02d}/{EPOCHS:02d} [{elapsed:4.1f}s] Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | Val IoU: {v_iou:.4f} {tag}")

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([ep, t_loss, t_iou, v_loss, v_iou, v_dice, round(elapsed, 1)])

        if epochs_no_improve >= patience:
            print(f"\n[Early Stopping] Stopped at epoch {ep}. Best Val IoU: {best_val_iou:.4f}")
            break

    print(f"\n[Done] Training complete! Best model saved to: {best_model_path}")

if __name__ == "__main__":
    main()
