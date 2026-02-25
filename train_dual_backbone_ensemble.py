"""
Training script for B9: Dual-Backbone Feature Ensemble.

Trains an MLP head on concatenated CLIP + DINOv3 features for
AI-generated image detection. Both backbones are frozen; only
the MLP (~460K params) is trained.

The dataset returns two differently-normalized tensors per image:
  (clip_tensor, dino_tensor, label)

Usage:
  # Full training (Scheme 1: train on SD v1.4)
  python train_dual_backbone_ensemble.py --scheme 1

  # Quick smoke test
  python train_dual_backbone_ensemble.py --scheme 1 \
      --max_train_samples 2000 --epochs 2

  # Resume from checkpoint
  python train_dual_backbone_ensemble.py --scheme 1 \
      --resume ~/CSEN342/PROJECT/checkpoints/dual_backbone_b9_scheme1/latest.pt
"""

import os
import sys
import argparse
import time
import json
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score, accuracy_score

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from dual_backbone_ensemble import (
    DualBackboneEnsemble, linear_loss,
    CLIP_MEAN, CLIP_STD, DINOV2_MEAN, DINOV2_STD,
)


# ============================================================
# Dual-Normalization Dataset
# ============================================================

class DualNormDataset(Dataset):
    """
    Binary real/fake dataset that returns two differently-normalized
    tensors per image: one for CLIP, one for DINOv3.

    Both see the same raw image with the same augmentations, but
    different channel normalizations are applied.

    Returns: (clip_tensor, dino_tensor, label)
    """

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, real_dir, fake_dir, split='train', max_samples=None):
        self.split = split
        real_files = self._scan_dir(real_dir)
        fake_files = self._scan_dir(fake_dir)

        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples // 2)

        real_files = real_files[:min_len]
        fake_files = fake_files[:min_len]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

        indices = np.random.permutation(len(self.files))
        self.files = [self.files[i] for i in indices]
        self.labels = [self.labels[i] for i in indices]

        # Shared spatial augmentation (applied before normalization)
        if split == 'train':
            self.spatial_transform = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 3.0))
                ], p=0.5),
                transforms.ToTensor(),
            ])
        else:
            self.spatial_transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        # Per-backbone normalization (applied to the shared tensor)
        self.clip_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.dino_normalize = transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD)

        print(f"  Dataset [{split}]: {len(real_files)} real + {len(fake_files)} fake = {len(self.files)} total")

    def _scan_dir(self, directory):
        files = []
        for root, _, fnames in os.walk(directory):
            for fname in sorted(fnames):
                if Path(fname).suffix.lower() in self.EXTENSIONS:
                    files.append(os.path.join(root, fname))
        return files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')

        # Apply shared spatial transforms + ToTensor (same for both backbones)
        tensor = self.spatial_transform(img)  # [3, 224, 224], range [0, 1]

        # Apply different normalizations
        clip_tensor = self.clip_normalize(tensor)
        dino_tensor = self.dino_normalize(tensor)

        return clip_tensor, dino_tensor, self.labels[idx]


class DualNormForenSynthDataset(Dataset):
    """ForenSynths dataset with dual normalization for CLIP + DINOv3."""

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root_dir, split='train', val_fraction=0.1, max_samples=None):
        real_files, fake_files = [], []

        for root, dirs, files in os.walk(root_dir):
            for f in sorted(files):
                if Path(f).suffix.lower() in self.EXTENSIONS:
                    full_path = os.path.join(root, f)
                    if '/0_real/' in full_path:
                        real_files.append(full_path)
                    elif '/1_fake/' in full_path:
                        fake_files.append(full_path)

        # Deterministic split
        np.random.seed(42)
        real_idx = np.random.permutation(len(real_files))
        fake_idx = np.random.permutation(len(fake_files))

        val_r = int(len(real_files) * val_fraction)
        val_f = int(len(fake_files) * val_fraction)

        if split == 'train':
            real_files = [real_files[i] for i in real_idx[val_r:]]
            fake_files = [fake_files[i] for i in fake_idx[val_f:]]
        else:
            real_files = [real_files[i] for i in real_idx[:val_r]]
            fake_files = [fake_files[i] for i in fake_idx[:val_f]]

        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples // 2)

        real_files = real_files[:min_len]
        fake_files = fake_files[:min_len]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

        indices = np.random.permutation(len(self.files))
        self.files = [self.files[i] for i in indices]
        self.labels = [self.labels[i] for i in indices]

        # Shared spatial augmentation
        if split == 'train':
            self.spatial_transform = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 3.0))
                ], p=0.5),
                transforms.ToTensor(),
            ])
        else:
            self.spatial_transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        self.clip_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.dino_normalize = transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD)

        print(f"  ForenSynth [{split}]: {len(real_files)} real + {len(fake_files)} fake = {len(self.files)}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        tensor = self.spatial_transform(img)
        clip_tensor = self.clip_normalize(tensor)
        dino_tensor = self.dino_normalize(tensor)
        return clip_tensor, dino_tensor, self.labels[idx]


# ============================================================
# Data paths
# ============================================================

def get_data_paths(scheme):
    """Return data directory paths for the given scheme."""
    home = os.path.expanduser('~')
    if scheme == 1:
        base = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage/stable_diffusion_v_1_4')
        return {
            'train_real': os.path.join(base, 'train', 'nature'),
            'train_fake': os.path.join(base, 'train', 'ai'),
            'val_real': os.path.join(base, 'val', 'nature'),
            'val_fake': os.path.join(base, 'val', 'ai'),
        }
    elif scheme == 2:
        return {
            'root': os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth'),
        }


# ============================================================
# Training
# ============================================================

def train_one_epoch(model, loader, optimizer, device, epoch, log_interval=50):
    model.train()
    total_loss = 0
    correct = 0; total = 0

    for batch_idx, (clip_imgs, dino_imgs, labels) in enumerate(loader):
        clip_imgs = clip_imgs.to(device)
        dino_imgs = dino_imgs.to(device)
        labels = labels.to(device)

        logits = model(clip_imgs, dino_imgs)
        loss = linear_loss(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.get_trainable_params(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        preds = (torch.sigmoid(logits.squeeze(-1)) >= 0.5).long()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            acc = 100 * correct / total
            print(f"  Batch {batch_idx+1}/{len(loader)} | "
                  f"Loss: {avg_loss:.4f} | Acc: {acc:.1f}%")

    n_batches = len(loader)
    return {
        'loss': total_loss / n_batches,
        'ce': total_loss / n_batches,
        'kl': 0.0,
        'acc': 100 * correct / total,
    }


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0; n_batches = 0

    for clip_imgs, dino_imgs, labels in loader:
        clip_imgs = clip_imgs.to(device)
        dino_imgs = dino_imgs.to(device)
        labels = labels.to(device)

        logits = model(clip_imgs, dino_imgs)
        loss = linear_loss(logits, labels)

        probs = torch.sigmoid(logits.squeeze(-1))
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        total_loss += loss.item()
        n_batches += 1

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    ap = average_precision_score(all_labels, all_probs) * 100
    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100

    return {
        'loss': total_loss / max(n_batches, 1),
        'ap': ap,
        'acc': acc,
        'mean_prob_real': float(all_probs[all_labels == 0].mean()) if (all_labels == 0).any() else 0,
        'mean_prob_fake': float(all_probs[all_labels == 1].mean()) if (all_labels == 1).any() else 0,
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Train B9: Dual-Backbone Ensemble')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--mlp_hidden', type=int, default=256,
                        help='MLP hidden dimension (default 256)')
    parser.add_argument('--clip_ckpt', type=str, default=None,
                        help='Path to authors CLIP checkpoint')
    parser.add_argument('--max_train_samples', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--ckpt_dir', type=str, default=None)
    parser.add_argument('--wandb', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Checkpoint directory
    if args.ckpt_dir is None:
        args.ckpt_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/checkpoints/dual_backbone_b9_scheme{args.scheme}'
        )
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # Save config
    config = vars(args)
    config['device'] = str(device)
    config['model'] = 'dual_backbone_ensemble'
    config['clip_backbone'] = 'CLIP_ViT-L/14'
    config['dino_backbone'] = 'facebook/dinov3-vitl16-pretrain-lvd1689m'
    config['clip_dim'] = 768
    config['dino_dim'] = 1024
    config['concat_dim'] = 1792
    config['normalization'] = 'dual (CLIP + ImageNet)'
    with open(os.path.join(args.ckpt_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print(f"B9: Dual-Backbone Ensemble Training")
    print(f"=" * 60)
    print(f"Scheme: {args.scheme}")
    print(f"MLP hidden: {args.mlp_hidden}")
    print(f"Config: lr={args.lr}, bs={args.batch_size}")
    print(f"Device: {device}")
    print(f"Checkpoints: {args.ckpt_dir}")

    # wandb
    run_name = f"dual_backbone_b9_scheme{args.scheme}"
    tags = ["dual_backbone", "B9", f"scheme{args.scheme}"]
    if args.wandb and HAS_WANDB:
        wandb.init(
            project="vib-net-detection",
            name=run_name,
            config=config,
            tags=tags,
        )

    # ---- Build model ----
    print(f"\nBuilding Dual-Backbone Ensemble...")
    model = DualBackboneEnsemble(
        clip_ckpt_path=args.clip_ckpt,
        dino_model_name='facebook/dinov3-vitl16-pretrain-lvd1689m',
        mlp_hidden=args.mlp_hidden,
    ).to(device)

    trainable = model.count_trainable_params()
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,}")
    print(f"  Frozen params:    {total - trainable:,}")

    # ---- Data ----
    print("\nLoading datasets...")

    if args.scheme == 1:
        paths = get_data_paths(1)
        train_dataset = DualNormDataset(
            paths['train_real'], paths['train_fake'],
            split='train', max_samples=args.max_train_samples
        )
        val_dataset = DualNormDataset(
            paths['val_real'], paths['val_fake'],
            split='val'
        )
    elif args.scheme == 2:
        paths = get_data_paths(2)
        train_dataset = DualNormForenSynthDataset(
            paths['root'], split='train',
            max_samples=args.max_train_samples
        )
        val_dataset = DualNormForenSynthDataset(
            paths['root'], split='val'
        )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # ---- Optimizer (only MLP head) ----
    optimizer = torch.optim.Adam(model.get_trainable_params(), lr=args.lr)

    # ---- Resume ----
    start_epoch = 0
    best_val_ap = 0.0
    if args.resume:
        print(f"\nResuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        # Load MLP head weights only
        model_dict = model.state_dict()
        for k, v in ckpt['model_state_dict'].items():
            if k in model_dict:
                model_dict[k] = v
        model.load_state_dict(model_dict)
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt.get('epoch', 0)
        best_val_ap = ckpt.get('best_val_ap', 0.0)
        print(f"  Resumed at epoch {start_epoch}, best AP: {best_val_ap:.2f}%")

    # ---- Training loop ----
    print(f"\n{'='*60}")
    print(f"Starting training for {args.epochs} epochs...")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            epoch=epoch, log_interval=args.log_interval
        )

        # Validate
        val_metrics = validate(model, val_loader, device)

        epoch_time = time.time() - epoch_start

        # Print
        print(f"\nEpoch {epoch+1}/{args.epochs} [{epoch_time:.1f}s]")
        print(f"  Train — Loss: {train_metrics['loss']:.4f} | "
              f"Acc: {train_metrics['acc']:.1f}%")
        print(f"  Val   — Loss: {val_metrics['loss']:.4f} | "
              f"AP: {val_metrics['ap']:.2f}% | Acc: {val_metrics['acc']:.2f}%")
        print(f"  Val   — P(fake|real): {val_metrics['mean_prob_real']:.4f} | "
              f"P(fake|fake): {val_metrics['mean_prob_fake']:.4f}")

        # wandb logging
        if args.wandb and HAS_WANDB:
            log_dict = {
                'epoch': epoch + 1,
                'train/loss': train_metrics['loss'],
                'train/ce': train_metrics['ce'],
                'train/acc': train_metrics['acc'],
                'val/loss': val_metrics['loss'],
                'val/ap': val_metrics['ap'],
                'val/acc': val_metrics['acc'],
                'val/mean_prob_real': val_metrics['mean_prob_real'],
                'val/mean_prob_fake': val_metrics['mean_prob_fake'],
                'epoch_time': epoch_time,
            }
            wandb.log(log_dict)

        # Checkpoint — save only MLP head (exclude both backbone prefixes)
        is_best = val_metrics['ap'] > best_val_ap
        if is_best:
            best_val_ap = val_metrics['ap']

        ckpt_state = {
            'epoch': epoch + 1,
            'model_state_dict': {k: v for k, v in model.state_dict().items()
                                  if 'clip_encoder' not in k and 'dino_encoder' not in k},
            'optimizer_state_dict': optimizer.state_dict(),
            'val_metrics': val_metrics,
            'train_metrics': train_metrics,
            'best_val_ap': best_val_ap,
            'config': config,
        }

        # Save latest
        torch.save(ckpt_state, os.path.join(args.ckpt_dir, 'latest.pt'))

        # Save best
        if is_best:
            torch.save(ckpt_state, os.path.join(args.ckpt_dir, 'best.pt'))
            print(f"  ★ New best model saved (AP: {best_val_ap:.2f}%)")

        # Save periodic
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            torch.save(ckpt_state, os.path.join(args.ckpt_dir, f'epoch_{epoch+1}.pt'))

        print()

    print(f"Training complete. Best val AP: {best_val_ap:.2f}%")
    print(f"Checkpoints: {args.ckpt_dir}")

    if args.wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    main()