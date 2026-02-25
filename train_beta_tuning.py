"""
Training script for Part A: Subtractive / Regularization Approaches.

Supports all A1-A4 experiments using the baseline VIB-Net architecture:
  A1: β-Tuning       --beta 1e-2 / 5e-2 / 1e-1 / 5e-1
  A2: Bottleneck size --k 32 / 64 / 128
  A3: Dropout         --dropout 0.7 / 0.8
  A4: β-Annealing     --anneal --beta_start 1e-4 --beta_end 1e-1

Usage examples:
  # A1: β sweep (run each separately)
  python train_beta_tuning.py --scheme 1 --beta 1e-2
  python train_beta_tuning.py --scheme 1 --beta 5e-2
  python train_beta_tuning.py --scheme 1 --beta 1e-1
  python train_beta_tuning.py --scheme 1 --beta 5e-1

  # A2: Bottleneck size (with best β from A1)
  python train_beta_tuning.py --scheme 1 --beta 5e-2 --k 64

  # A3: Aggressive dropout (with best β)
  python train_beta_tuning.py --scheme 1 --beta 5e-2 --dropout 0.7

  # A4: β-Annealing
  python train_beta_tuning.py --scheme 1 --anneal --beta_start 1e-4 --beta_end 1e-1

  # Combined: best β + small K + high dropout
  python train_beta_tuning.py --scheme 1 --beta 5e-2 --k 64 --dropout 0.7

  # Resume training
  python train_beta_tuning.py --scheme 1 --beta 1e-2 --resume path/to/latest.pt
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

from baseline_vib import BaselineVIB, VIBLoss, AnnealingVIBLoss


# ============================================================
# Dataset (same augmentation as authors: blur + JPEG compression)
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
        """Recursively find image files."""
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
    
    def __init__(self, root_dir, transform=None, split='train', val_fraction=0.1, max_samples=None):
        self.transform = transform
        
        real_files = []
        fake_files = []
        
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


def get_transforms(split='train'):
    """Get transforms matching authors' augmentation strategy."""
    if split == 'train':
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 3.0))
            ], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
        ])


# ============================================================
# Training loop
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch, use_annealing=False):
    model.train()
    total_loss = 0
    total_bce = 0
    total_kl = 0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)
        
        logits, kl_div, _ = model(images)
        
        if use_annealing:
            loss, bce_loss, kl_loss = criterion(logits, labels, kl_div, epoch=epoch)
        else:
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
            beta_str = f", β={criterion.beta:.5f}" if use_annealing else ""
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} (BCE: {bce_loss.item():.4f}, "
                  f"KL: {kl_loss.item():.4f}) Acc: {correct/total:.4f}{beta_str}",
                  flush=True)
    
    n = len(loader)
    return {
        'loss': total_loss / n,
        'bce': total_bce / n,
        'kl': total_kl / n,
        'acc': correct / total
    }


@torch.no_grad()
def validate(model, loader, criterion, device, epoch=None, use_annealing=False):
    model.eval()
    all_labels = []
    all_probs = []
    total_loss = 0
    
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        
        logits, kl_div, _ = model(images)
        
        if use_annealing:
            loss, _, _ = criterion(logits, labels, kl_div, epoch=epoch)
        else:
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
        'acc': acc
    }


# ============================================================
# Data paths
# ============================================================

def get_data_paths(scheme):
    """Return data paths for each training scheme."""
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
        base = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
        return {
            'train_real': base,
            'train_fake': base,
            'val_real':   base,
            'val_fake':   base,
        }
    else:
        raise ValueError(f"Unknown scheme: {scheme}")


# ============================================================
# Experiment naming
# ============================================================

def get_experiment_name(args):
    """Generate a descriptive experiment name for checkpoints and wandb."""
    parts = [f"baseline_vib"]
    parts.append(f"scheme{args.scheme}")
    parts.append(f"b{args.beta:.0e}".replace("+", ""))
    
    if args.k != 256:
        parts.append(f"k{args.k}")
    if args.dropout != 0.5:
        parts.append(f"d{args.dropout}")
    if args.anneal:
        parts.append(f"anneal_{args.beta_start:.0e}to{args.beta_end:.0e}".replace("+", ""))
    
    return "_".join(parts)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train Baseline VIB-Net (Part A: Subtractive Approaches)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # A1: β sweep
  python train_beta_tuning.py --scheme 1 --beta 1e-2
  python train_beta_tuning.py --scheme 1 --beta 5e-2
  python train_beta_tuning.py --scheme 1 --beta 1e-1

  # A2: Smaller bottleneck
  python train_beta_tuning.py --scheme 1 --beta 5e-2 --k 64

  # A3: Aggressive dropout
  python train_beta_tuning.py --scheme 1 --beta 5e-2 --dropout 0.7

  # A4: β-Annealing
  python train_beta_tuning.py --scheme 1 --anneal --beta_start 1e-4 --beta_end 1e-1
        """
    )
    
    # Core args
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--workers', type=int, default=4)
    
    # VIB hyperparameters (A1-A3)
    parser.add_argument('--beta', type=float, default=1e-3,
                        help='VIB KL weight (A1: try 1e-2, 5e-2, 1e-1, 5e-1)')
    parser.add_argument('--k', type=int, default=256,
                        help='Bottleneck dimension (A2: try 32, 64, 128)')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate (A3: try 0.7, 0.8)')
    
    # β-Annealing (A4)
    parser.add_argument('--anneal', action='store_true',
                        help='Enable β-annealing (A4)')
    parser.add_argument('--beta_start', type=float, default=1e-4,
                        help='Starting β for annealing')
    parser.add_argument('--beta_end', type=float, default=1e-1,
                        help='Final β for annealing')
    parser.add_argument('--anneal_epochs', type=int, default=None,
                        help='Epochs to anneal over (default: all epochs)')
    
    # Checkpointing
    parser.add_argument('--ckpt_dir', type=str, default=None)
    parser.add_argument('--clip_ckpt', type=str,
                        default=os.path.expanduser('~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt'),
                        help='Path to authors checkpoint (for CLIP weights)')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Cap training samples (for debugging)')
    
    args = parser.parse_args()
    
    # Default anneal_epochs to total epochs
    if args.anneal and args.anneal_epochs is None:
        args.anneal_epochs = args.epochs
    
    # Generate experiment name and checkpoint dir
    exp_name = get_experiment_name(args)
    if args.ckpt_dir is None:
        args.ckpt_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/checkpoints/{exp_name}'
        )
    os.makedirs(args.ckpt_dir, exist_ok=True)
    
    # Save config
    config = vars(args)
    config['experiment_name'] = exp_name
    with open(os.path.join(args.ckpt_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"{'='*60}")
    print(f"  Experiment: {exp_name}")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Scheme: {args.scheme}")
    print(f"Config: lr={args.lr}, β={args.beta}, k={args.k}, "
          f"dropout={args.dropout}, bs={args.batch_size}")
    if args.anneal:
        print(f"Annealing: β {args.beta_start} → {args.beta_end} "
              f"over {args.anneal_epochs} epochs")
    
    # ---- W&B ----
    wandb_tags = ["baseline_vib", f"scheme{args.scheme}"]
    if args.beta != 1e-3:
        wandb_tags.append(f"beta_{args.beta}")
    if args.k != 256:
        wandb_tags.append(f"k_{args.k}")
    if args.dropout != 0.5:
        wandb_tags.append(f"dropout_{args.dropout}")
    if args.anneal:
        wandb_tags.append("annealing")
    
    wandb.init(
        project="vib-net-detection",
        name=exp_name,
        config=config,
        tags=wandb_tags
    )
    
    # ---- Build model ----
    print("\nLoading CLIP weights from authors' checkpoint...")
    ckpt = torch.load(args.clip_ckpt, map_location='cpu', weights_only=False)
    clip_state = ckpt['model']
    
    # Extract CLIP visual weights (strip 'model.' prefix from CLIPModel wrapper)
    visual_state = {}
    for key, val in clip_state.items():
        if key.startswith('model.'):
            visual_state[key[6:]] = val
    
    # Build CLIP model from state dict
    sys.path.insert(0, os.path.expanduser('~/CSEN342/PROJECT/VIBAIGCDetect'))
    from models.clip.model import build_model
    clip_model = build_model(visual_state)
    
    model = BaselineVIB(clip_model, k=args.k, dropout=args.dropout).to(device)
    counts = model.count_parameters()
    print(f"  Trainable: {counts['trainable']:,}")
    print(f"  Frozen:    {counts['frozen']:,}")
    
    # ---- Data ----
    print("\nLoading datasets...")
    train_transform = get_transforms('train')
    val_transform = get_transforms('val')
    
    if args.scheme == 1:
        paths = get_data_paths(1)
        train_dataset = RealFakeDataset(
            paths['train_real'], paths['train_fake'],
            transform=train_transform, max_samples=args.max_train_samples
        )
        val_dataset = RealFakeDataset(
            paths['val_real'], paths['val_fake'],
            transform=val_transform
        )
    elif args.scheme == 2:
        root = os.path.expanduser('~/CSEN342/PROJECT/DATA/ForenSynth')
        train_dataset = ForenSynthDataset(root, transform=train_transform, split='train')
        val_dataset = ForenSynthDataset(root, transform=val_transform, split='val')
    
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
    
    # ---- Optimizer + Loss ----
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=args.lr)
    
    use_annealing = args.anneal
    if use_annealing:
        criterion = AnnealingVIBLoss(
            beta_start=args.beta_start,
            beta_end=args.beta_end,
            warmup_epochs=args.anneal_epochs
        )
        print(f"\nUsing β-annealing: {args.beta_start} → {args.beta_end}")
    else:
        criterion = VIBLoss(beta=args.beta)
        print(f"\nUsing fixed β = {args.beta}")
    
    # ---- Resume ----
    start_epoch = 0
    best_ap = 0
    if args.resume:
        print(f"\nResuming from {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt['model_state'], strict=False)
        optimizer.load_state_dict(resume_ckpt['optimizer_state'])
        start_epoch = resume_ckpt['epoch'] + 1
        best_ap = resume_ckpt.get('best_ap', 0)
        print(f"  Resumed at epoch {start_epoch}, best AP: {best_ap:.2f}")
    
    # ---- Training ----
    print(f"\n{'='*60}")
    print(f"  Starting training: {args.epochs} epochs")
    print(f"{'='*60}\n")
    
    history = []
    
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch,
            use_annealing=use_annealing
        )
        val_metrics = validate(
            model, val_loader, criterion, device, epoch=epoch,
            use_annealing=use_annealing
        )
        elapsed = time.time() - t0
        
        # Current beta (for logging)
        current_beta = criterion.beta if use_annealing else args.beta
        
        wandb.log({
            'train/loss': train_metrics['loss'],
            'train/bce': train_metrics['bce'],
            'train/kl': train_metrics['kl'],
            'train/acc': train_metrics['acc'],
            'val/loss': val_metrics['loss'],
            'val/ap': val_metrics['ap'],
            'val/acc': val_metrics['acc'],
            'beta': current_beta,
            'epoch': epoch,
            'time/epoch_seconds': elapsed
        })
        
        print(f"\n--- Epoch {epoch} ({elapsed:.0f}s) ---")
        print(f"  Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4f}")
        print(f"  Val:   loss={val_metrics['loss']:.4f}, AP={val_metrics['ap']:.2f}%, "
              f"ACC={val_metrics['acc']:.2f}%")
        if use_annealing:
            print(f"  β = {current_beta:.6f}")
        print(flush=True)
        
        history.append({
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'beta': current_beta,
            'time': elapsed
        })
        
        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'best_ap': best_ap,
            'val_metrics': val_metrics,
            'config': config,
        }, os.path.join(args.ckpt_dir, 'latest.pt'))
        
        # Save best
        if val_metrics['ap'] > best_ap:
            best_ap = val_metrics['ap']
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_ap': best_ap,
                'val_metrics': val_metrics,
                'config': config,
            }, os.path.join(args.ckpt_dir, 'best.pt'))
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