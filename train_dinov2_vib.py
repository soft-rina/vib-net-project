"""
Training script for DINOv2-VIB with patch token pooling modes.

Experiment B6: DINOv2 patch tokens for AI-generated image detection.
Motivated by arXiv 2511.22471 showing patch tokens carry more discriminative
signal than CLS for real/fake detection.

Usage:
  # B6a: DINOv2 patch mean pooling (primary experiment)
  python train_dinov2_vib.py --scheme 1 --pool_mode patch_mean

  # B6b: DINOv2 top-K patch selection
  python train_dinov2_vib.py --scheme 1 --pool_mode patch_topk --topk 64

  # B6c: CLS + patch concatenation
  python train_dinov2_vib.py --scheme 1 --pool_mode cls_patch

  # Reproduce original B3 (CLS only, for verification)
  python train_dinov2_vib.py --scheme 1 --pool_mode cls

  # Resume from checkpoint
  python train_dinov2_vib.py --scheme 1 --pool_mode patch_mean \
      --resume ~/CSEN342/PROJECT/checkpoints/dinov2_vib_patch_mean_scheme1/latest.pt
"""

import wandb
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

from dinov2_vib import DINOv2VIB, VIBLoss, DINOV2_MEAN, DINOV2_STD


# ============================================================
# Dataset (same as all other experiments)
# ============================================================

class RealFakeDataset(Dataset):
    """Binary real/fake dataset with authors' augmentation strategy."""

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, real_dir, fake_dir, transform=None, max_samples=None):
        self.transform = transform

        real_files = self._scan_dir(real_dir)
        fake_files = self._scan_dir(fake_dir)

        # Balance classes
        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples // 2)

        real_files = real_files[:min_len]
        fake_files = fake_files[:min_len]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

        # Shuffle
        indices = np.random.permutation(len(self.files))
        self.files = [self.files[i] for i in indices]
        self.labels = [self.labels[i] for i in indices]

        print(f"  Dataset: {len(real_files)} real + {len(fake_files)} fake = {len(self.files)} total")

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
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


class ForenSynthDataset(Dataset):
    """Dataset for ForenSynths with 0_real/1_fake subdirectory structure."""

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root_dir, transform=None, split='train',
                 val_fraction=0.1, max_samples=None):
        self.transform = transform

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

        print(f"  ForenSynth [{split}]: {len(real_files)} real + {len(fake_files)} fake = {len(self.files)}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# ============================================================
# Transforms (DINOv2 normalization)
# ============================================================

def get_transforms(split='train'):
    """Get transforms with DINOv2 (ImageNet) normalization.

    Same augmentation strategy as all other experiments:
    Gaussian blur (p=0.5), no JPEG compression.
    """
    if split == 'train':
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 3.0))
            ], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
        ])


# ============================================================
# Training loop
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0
    total_bce = 0
    total_kl = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        logits, kl_div = model(images)
        loss, bce_loss, kl_loss = criterion(logits, labels, kl_div)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_bce += bce_loss.item()
        total_kl += kl_loss.item()

        preds = (torch.sigmoid(logits.squeeze(-1)) > 0.5).long()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} (BCE: {bce_loss.item():.4f}, "
                  f"KL: {kl_loss.item():.4f}) Acc: {correct/total:.4f}",
                  flush=True)

    n = len(loader)
    metrics = {
        'loss': total_loss / n,
        'bce': total_bce / n,
        'kl': total_kl / n,
        'acc': correct / total,
    }

    wandb.log({
        'train/loss': metrics['loss'],
        'train/bce': metrics['bce'],
        'train/kl': metrics['kl'],
        'train/acc': metrics['acc'],
        'epoch': epoch,
    })

    return metrics


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    all_labels = []
    all_probs = []
    total_loss = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits, kl_div = model(images)
        loss, _, _ = criterion(logits, labels, kl_div)
        total_loss += loss.item()

        probs = torch.sigmoid(logits.squeeze(-1))
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    ap = average_precision_score(all_labels, all_probs) * 100
    acc = accuracy_score(all_labels, (all_probs > 0.5).astype(int)) * 100

    return {
        'loss': total_loss / len(loader),
        'ap': ap,
        'acc': acc,
    }


# ============================================================
# Data paths
# ============================================================

def get_data_paths(scheme):
    home = os.path.expanduser('~')
    if scheme == 1:
        base = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage/stable_diffusion_v_1_4')
        return {
            'train_real': os.path.join(base, 'train', 'nature'),
            'train_fake': os.path.join(base, 'train', 'ai'),
            'val_real':   os.path.join(base, 'val', 'nature'),
            'val_fake':   os.path.join(base, 'val', 'ai'),
        }
    elif scheme == 2:
        return {'root': os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')}
    else:
        raise ValueError(f"Unknown scheme: {scheme}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Train DINOv2-VIB with patch pooling')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2])
    parser.add_argument('--pool_mode', type=str, default='patch_mean',
                        choices=['cls', 'patch_mean', 'patch_topk', 'cls_patch'],
                        help='Token pooling strategy')
    parser.add_argument('--topk', type=int, default=64,
                        help='Number of patches for patch_topk mode')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--beta', type=float, default=1e-3,
                        help='VIB KL weight')
    parser.add_argument('--k', type=int, default=256,
                        help='Bottleneck dimension')
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--ckpt_dir', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Cap training samples (for debugging)')
    parser.add_argument('--dinov2_model', type=str, default='dinov2_vitl14',
                        help='DINOv2 model variant from torch hub')
    args = parser.parse_args()

    # Setup checkpoint directory
    if args.ckpt_dir is None:
        mode_tag = args.pool_mode
        if args.pool_mode == 'patch_topk':
            mode_tag = f'patch_topk{args.topk}'
        args.ckpt_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/checkpoints/dinov2_vib_{mode_tag}_scheme{args.scheme}'
        )
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # Save config
    config = vars(args)
    with open(os.path.join(args.ckpt_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Scheme: {args.scheme}")
    print(f"Pool mode: {args.pool_mode}" +
          (f" (top-{args.topk})" if args.pool_mode == 'patch_topk' else ''))
    print(f"Config: lr={args.lr}, beta={args.beta}, k={args.k}, "
          f"dropout={args.dropout}, bs={args.batch_size}")

    wandb.init(
        project="vib-net-detection",
        name=f"dinov2_vib_{args.pool_mode}_scheme{args.scheme}",
        config=config,
        tags=["dinov2_vib", args.pool_mode, f"scheme{args.scheme}", "B6"],
    )

    # ---- Build model ----
    print(f"\nLoading DINOv2 ({args.dinov2_model})...")
    model = DINOv2VIB(
        pool_mode=args.pool_mode,
        k=args.k,
        dropout=args.dropout,
        topk=args.topk,
        dinov2_model=args.dinov2_model,
    ).to(device)

    counts = model.count_parameters()
    print(f"  Pool mode:  {args.pool_mode}")
    print(f"  Trainable:  {counts['trainable']:,}")
    print(f"  Frozen:     {counts['frozen']:,}")
    print(f"  Total:      {counts['total']:,}")

    # ---- Data ----
    print("\nLoading datasets...")
    train_transform = get_transforms('train')
    val_transform = get_transforms('val')

    if args.scheme == 1:
        paths = get_data_paths(1)
        train_dataset = RealFakeDataset(
            paths['train_real'], paths['train_fake'],
            transform=train_transform, max_samples=args.max_train_samples,
        )
        val_dataset = RealFakeDataset(
            paths['val_real'], paths['val_fake'],
            transform=val_transform,
        )
    elif args.scheme == 2:
        paths = get_data_paths(2)
        train_dataset = ForenSynthDataset(
            paths['root'], transform=train_transform, split='train',
            max_samples=args.max_train_samples,
        )
        val_dataset = ForenSynthDataset(
            paths['root'], transform=val_transform, split='val',
        )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # ---- Optimizer + Loss ----
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=args.lr)
    criterion = VIBLoss(beta=args.beta)

    # ---- Resume ----
    start_epoch = 0
    best_ap = 0
    if args.resume:
        print(f"\nResuming from {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt['model_state'], strict=False)
        if 'optimizer_state' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer_state'])
        start_epoch = resume_ckpt.get('epoch', 0) + 1
        best_ap = resume_ckpt.get('best_ap', 0)
        print(f"  Resumed at epoch {start_epoch}, best AP: {best_ap:.2f}")

    # ---- Training ----
    print(f"\n{'='*60}")
    print(f"  Starting training: {args.epochs} epochs")
    print(f"  Pool mode: {args.pool_mode}")
    print(f"{'='*60}\n")

    history = []

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch)
        val_metrics = validate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        wandb.log({
            'val/loss': val_metrics['loss'],
            'val/ap': val_metrics['ap'],
            'val/acc': val_metrics['acc'],
            'time/epoch_seconds': elapsed,
        })

        print(f"\n--- Epoch {epoch} ({elapsed:.0f}s) ---")
        print(f"  Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4f}")
        print(f"  Val:   loss={val_metrics['loss']:.4f}, AP={val_metrics['ap']:.2f}%, "
              f"ACC={val_metrics['acc']:.2f}%\n", flush=True)

        history.append({
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'time': elapsed,
        })

        # Save latest
        save_dict = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'best_ap': best_ap,
            'val_metrics': val_metrics,
            'config': config,
        }
        torch.save(save_dict, os.path.join(args.ckpt_dir, 'latest.pt'))

        # Save best
        if val_metrics['ap'] > best_ap:
            best_ap = val_metrics['ap']
            save_dict['best_ap'] = best_ap
            torch.save(save_dict, os.path.join(args.ckpt_dir, 'best.pt'))
            print(f"  ★ New best AP: {best_ap:.2f}%")

        # Save per-epoch
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'val_metrics': val_metrics,
            'config': config,
        }, os.path.join(args.ckpt_dir, f'epoch_{epoch}.pt'))

        # Save history
        with open(os.path.join(args.ckpt_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best AP: {best_ap:.2f}%")
    print(f"Checkpoints saved to: {args.ckpt_dir}")
    wandb.finish()


if __name__ == '__main__':
    main()