"""
evaluate.py - Full Test Set Quantitative Evaluation & Single Image Testing.
Usage:
    python evaluate.py                       # Evaluates full test.csv dataset
    python evaluate.py --image sample.jpg    # Runs inference on a single image and displays output
"""

import os
import csv
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Configuration and paths
ENV = os.environ.get("RUN_ENV", "local").lower()
ROOT = Path("/content/drive/MyDrive/Road_Damage_Project") if ENV == "colab" else Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
CRACK_SPLIT_DIR = DATA_DIR / "crack" / "splits"
EXP_DIR = ROOT / "experiments"
IMG_HEIGHT = 256
IMG_WIDTH = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


# Metrics
def compute_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    smooth = 1e-6
    with torch.no_grad():
        p_bin = (pred > threshold).float()
        tp = (p_bin * target).sum(dim=(1, 2, 3))
        fp = (p_bin * (1.0 - target)).sum(dim=(1, 2, 3))
        fn = ((1.0 - p_bin) * target).sum(dim=(1, 2, 3))
        inter = tp
        union = (p_bin + target).clamp(0, 1).sum(dim=(1, 2, 3))

        iou = ((inter + smooth) / (union + smooth)).mean().item()
        dice = ((2.0 * inter + smooth) / (2.0 * tp + fp + fn + smooth)).mean().item()
        precision = ((tp + smooth) / (tp + fp + smooth)).mean().item()
        recall = ((tp + smooth) / (tp + fn + smooth)).mean().item()
        pixel_acc = ((p_bin == target).float().sum() / torch.numel(target)).item()

    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall, "pixel_acc": pixel_acc}


# Model loading
def load_trained_model(ckpt_path=None):
    if ckpt_path is None:
        candidates = [
            EXP_DIR / "crack_stage2_unet_finetuned" / "best_model.pth",
            EXP_DIR / "crack_stage1_unet" / "best_model.pth",
            EXP_DIR / "crack_unet_run1" / "best_model.pth",
        ]
        for c in candidates:
            if c.exists():
                ckpt_path = c
                break

    if ckpt_path is None or not Path(ckpt_path).exists():
        raise FileNotFoundError("Trained model checkpoint not found in experiments/")

    print(f"Loading checkpoint from: {ckpt_path}")
    model = UNet(in_channels=3, out_channels=1, base_features=32).to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


# Evaluation and inference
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

class TestDataset(Dataset):
    def __init__(self, manifest_csv: Path):
        self.pairs = []
        with open(manifest_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.pairs.append((row["image_path"], row["mask_path"]))

        self.transform = A.Compose([
            A.Resize(IMG_HEIGHT, IMG_WIDTH),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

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

        aug = self.transform(image=image, mask=mask)
        mask_t = aug["mask"].float()
        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)
        return aug["image"], mask_t

def evaluate_dataset(model, test_csv_path: Path):
    print(f"\nEvaluating test dataset: {test_csv_path}")
    test_ds = TestDataset(test_csv_path)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
    print(f"Loaded {len(test_ds)} test samples.")

    thresholds = [0.20, 0.30, 0.40, 0.50]
    results = {th: {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0, "pixel_acc": 0.0} for th in thresholds}

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            preds = model(images)

            for th in thresholds:
                m = compute_metrics(preds, masks, threshold=th)
                for k in results[th]:
                    results[th][k] += m[k]

    n_batches = len(test_loader)
    print("\n" + "=" * 68)
    print("  QUANTITATIVE EVALUATION RESULTS ACROSS THRESHOLDS")
    print("=" * 68)
    print(f"{'Threshold':>10} | {'IoU':>8} | {'Dice':>8} | {'Precision':>10} | {'Recall':>8} | {'Accuracy':>8}")
    print("-" * 68)

    for th in thresholds:
        for k in results[th]:
            results[th][k] /= n_batches
        r = results[th]
        print(f"{th:>10.2f} | {r['iou']:>8.4f} | {r['dice']:>8.4f} | {r['precision']:>10.4f} | {r['recall']:>8.4f} | {r['pixel_acc']:>8.4f}")
    print("=" * 68)

def test_single_image(model, image_path: str, output_path: str = "test_output.jpg"):
    print(f"\nRunning test inference on single image: {image_path}")
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise FileNotFoundError(f"Image not found at: {image_path}")

    h_orig, w_orig = orig_bgr.shape[:2]
    rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

    transform = A.Compose([
        A.Resize(IMG_HEIGHT, IMG_WIDTH),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    tensor = transform(image=rgb)["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob = model(tensor).squeeze().cpu().numpy()

    # Resize probability map back to original image resolution
    prob_full = cv2.resize(prob, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    mask_bin = (prob_full > 0.20).astype(np.uint8)

    # Create solid overlay visualization
    overlay = orig_bgr.copy()
    overlay[mask_bin == 1] = [0, 0, 255]  # Red crack highlight
    blended = cv2.addWeighted(orig_bgr, 0.65, overlay, 0.35, 0)

    crack_pct = (np.sum(mask_bin) / (h_orig * w_orig)) * 100.0
    cv2.imwrite(output_path, blended)
    print(f"Result saved to: {output_path} | Detected crack area: {crack_pct:.2f}%")

def main():
    parser = argparse.ArgumentParser(description="U-Net Road Crack Detection Evaluation")
    parser.add_argument("--image", type=str, default=None, help="Path to single image for testing")
    parser.add_argument("--output", type=str, default="test_output.jpg", help="Output annotated image path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pth checkpoint")
    args = parser.parse_args()

    model = load_trained_model(args.checkpoint)

    if args.image:
        test_single_image(model, args.image, args.output)
    else:
        test_csv = CRACK_SPLIT_DIR / "test.csv"
        if not test_csv.exists():
            test_csv = CRACK_SPLIT_DIR / "stage1_test.csv"
        evaluate_dataset(model, test_csv)

if __name__ == "__main__":
    main()
