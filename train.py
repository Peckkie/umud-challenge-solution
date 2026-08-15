"""
UMUD Challenge - Segmentation Model Training (CLI)
====================================================
Trains a U-Net (EfficientNet-B3 backbone) segmentation model for either the
aponeurosis ("apo") or fascicle ("fasc") task, using manifests produced by
the data-preparation step (image_path, mask_path, split columns).

Usage:
    # Train aponeurosis model on GPU
    python train.py --task apo --data_root /media/tohn/HDD2/umud-dataset

    # Train fascicle model, custom batch size / epochs
    python train.py --task fasc --data_root /media/tohn/HDD2/umud-dataset \\
        --batch_size 16 --epochs 150

    # Train both models back-to-back
    python train.py --task both --data_root /media/tohn/HDD2/umud-dataset

    # Force CPU (debugging only)
    python train.py --task apo --data_root /media/tohn/HDD2/umud-dataset --device cpu
"""

import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Preprocessing
# ============================================================
def preprocess_ultrasound(img_gray: np.ndarray) -> np.ndarray:
    """CLAHE contrast enhancement + speckle-noise reduction for B-mode ultrasound."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_gray)
    img_denoised = cv2.fastNlMeansDenoising(
        img_clahe, h=7, templateWindowSize=7, searchWindowSize=21
    )
    return img_denoised


# ============================================================
# Augmentation
# ============================================================
def get_train_augmentation(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Affine(
            scale=(0.9, 1.1), translate_percent=(0.0, 0.05),
            rotate=(-10, 10), p=0.5,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
        A.Normalize(mean=(0.485,), std=(0.229,)),
        ToTensorV2(),
    ])


def get_val_augmentation(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485,), std=(0.229,)),
        ToTensorV2(),
    ])


# ============================================================
# Dataset
# ============================================================
class MuscleSegDataset(Dataset):
    """Loads (image, mask) pairs from a manifest dataframe with
    'image_path' and 'mask_path' columns."""

    def __init__(self, manifest: pd.DataFrame, transform: A.Compose):
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]

        img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {row['image_path']}")
        img = preprocess_ultrasound(img)
        img = img[..., None]  # (H, W, 1)

        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {row['mask_path']}")
        mask = (mask > 0).astype(np.float32)

        # Some image/mask pairs in the raw dataset were exported at slightly
        # different resolutions. Force the mask onto the image's grid before
        # augmentation (albumentations requires matching shapes up front).
        img_h, img_w = img.shape[:2]
        if mask.shape[:2] != (img_h, img_w):
            mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0.5).astype(np.float32)

        augmented = self.transform(image=img, mask=mask)
        image_t = augmented["image"].float()
        mask_t = augmented["mask"].float().unsqueeze(0)  # (1, H, W)

        return image_t, mask_t


# ============================================================
# Model
# ============================================================
def build_model(encoder: str, encoder_weights: str, device: torch.device) -> nn.Module:
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=1,
        classes=1,
        activation=None,  # raw logits
    )
    return model.to(device)


# ============================================================
# Loss & metric
# ============================================================
class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def dice_loss(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        dice = (2 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1 - dice.mean()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice_loss(logits, targets)
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


@torch.no_grad()
def dice_coefficient(logits, targets, threshold: float = 0.5, smooth: float = 1.0) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    dice = (2 * intersection + smooth) / (preds.sum(dim=1) + targets.sum(dim=1) + smooth)
    return dice.mean().item()


# ============================================================
# Train / validate epochs
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    running_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        running_loss += loss.item() * images.size(0)
        running_dice += dice_coefficient(logits, masks) * images.size(0)
    n = len(loader.dataset)
    return running_loss / n, running_dice / n


# ============================================================
# Full training run for one task
# ============================================================
def train_task(task_name: str, manifest_path: Path, args, device: torch.device) -> Path:
    print(f"\n{'='*70}\nTraining '{task_name}' model\n{'='*70}")

    if not manifest_path.exists():
        print(f"ERROR: manifest not found: {manifest_path}")
        sys.exit(1)

    manifest = pd.read_csv(manifest_path)
    if "split" not in manifest.columns:
        print("ERROR: manifest has no 'split' column (expected 'train'/'val').")
        sys.exit(1)

    train_manifest = manifest[manifest["split"] == "train"]
    val_manifest = manifest[manifest["split"] == "val"]
    print(f"train={len(train_manifest)}  val={len(val_manifest)}")

    train_ds = MuscleSegDataset(train_manifest, get_train_augmentation(args.img_size))
    val_ds = MuscleSegDataset(val_manifest, get_val_augmentation(args.img_size))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.encoder, args.encoder_weights, device)
    criterion = DiceBCELoss(bce_weight=args.bce_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_dice = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"[{task_name}] epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_dice={val_dice:.4f} lr={scheduler.get_last_lr()[0]:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[{task_name}] Early stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs)")
                break

    if best_state is None:
        best_state = model.state_dict()

    model.load_state_dict(best_state)

    ckpt_dir = Path(args.data_root) / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    ckpt_path = ckpt_dir / f"{task_name}_unet_{args.encoder}_best.pt"
    torch.save({
        "model_state_dict": best_state,
        "encoder": args.encoder,
        "img_size": args.img_size,
        "best_val_loss": best_val_loss,
        "task": task_name,
    }, ckpt_path)
    print(f"[{task_name}] Saved best checkpoint -> {ckpt_path}  (val_loss={best_val_loss:.4f})")

    return ckpt_path


# ============================================================
# CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train UMUD segmentation models (apo/fasc)")
    p.add_argument("--task", choices=["apo", "fasc", "both"], required=True,
                    help="Which model to train")
    p.add_argument("--data_root", type=str, required=True,
                    help="Path to umud-dataset root (must contain manifests/apo_manifest.csv "
                         "and/or manifests/fasc_manifest.csv)")
    p.add_argument("--manifest_dir", type=str, default=None,
                    help="Override manifest directory (default: <data_root>/manifests)")

    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=12, help="Early stopping patience")
    p.add_argument("--bce_weight", type=float, default=0.5, help="Weight of BCE in DiceBCE loss")

    p.add_argument("--encoder", type=str, default="efficientnet-b3")
    p.add_argument("--encoder_weights", type=str, default="imagenet")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda",
                    choices=["cuda", "cpu"], help="Force device (default: cuda if available)")

    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("WARNING: --device cuda requested but no GPU detected. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")

    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else Path(args.data_root) / "manifests"

    tasks = ["apo", "fasc"] if args.task == "both" else [args.task]

    for task in tasks:
        manifest_path = manifest_dir / f"{task}_manifest.csv"
        train_task(task, manifest_path, args, device)

    print("\nDone.")


if __name__ == "__main__":
    main()