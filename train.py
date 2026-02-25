"""
Training script for VIB-Net experiments.

Usage:
    # Scheme 1 (train on SD v1.4), baseline model
    python train.py --scheme 1 --model baseline

    # Scheme 1, improved model
    python train.py --scheme 1 --model improved

    # Scheme 2 (train on ProGAN), baseline model
    python train.py --scheme 2 --model baseline

    # Quick test run with limited data
    python train.py --scheme 1 --model baseline --max-samples 1000 --epochs 3
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import random_split, DataLoader
from sklearn.metrics import average_precision_score, accuracy_score

# Optional monitoring
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False

from config import (
    SCHEME1_CONFIG, SCHEME2_CONFIG,
    BASELINE_MODEL_CONFIG, IMPROVED_MODEL_CONFIG,
    get_checkpoint_path, get_log_path,
)
from dataset import create_dataloaders, get_transforms, GenImageDataset, ForenSynthsDataset
from vib_models import VIBNet, MultiScalePatchVIB, vib_loss, beta_schedule


def parse_args():
    parser = argparse.ArgumentParser(description='Train VIB-Net models')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2],
                        help='Experimental scheme: 1=SD v1.4, 2=ProGAN')
    parser.add_argument('--model', type=str, required=True,
                        choices=['baseline', 'improved'],
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--beta', type=float, default=None,
                        help='Override VIB beta (baseline only)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Limit training samples (for quick tests)')
    parser.add_argument('--val-split', type=float, default=0.05,
                        help='Fraction of training data used for validation')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cuda, cuda:0, cpu')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Override dataloader workers')
    parser.add_argument('--save-every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--log-interval', type=int, default=50,
                        help='Print loss every N batches')
    parser.add_argument('--wandb', action='store_true',
                        help='Enable Weights & Biases logging')
    parser.add_argument('--wandb-project', type=str, default='vib-net',
                        help='wandb project name')
    parser.add_argument('--wandb-run-name', type=str, default=None,
                        help='wandb run name (auto-generated if not set)')
    parser.add_argument('--tensorboard', action='store_true',
                        help='Enable TensorBoard logging')
    return parser.parse_args()


def get_device(device_str):
    if device_str == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_str)


def build_model(model_config, device):
    """Instantiate model from config."""
    if model_config['model_type'] == 'baseline':
        model = VIBNet(
            clip_model_name=model_config['clip_model'],
            bottleneck_dim=model_config['bottleneck_dim'],
            hidden_dim=model_config['hidden_dim'],
        )
    elif model_config['model_type'] == 'improved':
        model = MultiScalePatchVIB(
            clip_model_name=model_config['clip_model'],
            patch_bottleneck_dim=model_config['patch_bottleneck_dim'],
            global_bottleneck_dim=model_config['global_bottleneck_dim'],
            hidden_dim=model_config['hidden_dim'],
            num_heads=model_config['num_heads'],
            use_class_conditional_prior=model_config['use_class_conditional_prior'],
        )
    else:
        raise ValueError(f"Unknown model type: {model_config['model_type']}")

    model = model.to(device)
    trainable = model.count_trainable_params()
    total = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_config['name']}")
    print(f"  Trainable params: {trainable:,}")
    print(f"  Total params:     {total:,}")
    print(f"  Frozen params:    {total - trainable:,}")
    return model


def create_val_split(train_dataset, val_fraction=0.05):
    """Split training dataset into train/val."""
    n_val = max(1, int(len(train_dataset) * val_fraction))
    n_train = len(train_dataset) - n_val
    generator = torch.Generator().manual_seed(42)
    return random_split(train_dataset, [n_train, n_val], generator=generator)


@torch.no_grad()
def validate(model, val_loader, device, model_type, beta):
    """Run validation and return metrics."""
    model.eval()
    all_probs = []
    all_labels = []
    total_loss = 0.0
    total_ce = 0.0
    total_kl = 0.0
    n_batches = 0

    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        if model_type == 'baseline':
            logits, mu, logvar = model(images)
            loss, ce, kl = vib_loss(logits, labels, mu, logvar, beta=beta)
        else:
            logits, mu, logvar, prior_params = model(images, labels=labels)
            loss, ce, kl = vib_loss(logits, labels, mu, logvar,
                                    beta=beta, prior_params=prior_params)

        probs = torch.sigmoid(logits.squeeze(-1))
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        total_loss += loss.item()
        total_ce += ce.item()
        total_kl += kl.item()
        n_batches += 1

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    ap = average_precision_score(all_labels, all_probs) * 100
    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100

    return {
        'loss': total_loss / max(n_batches, 1),
        'ce_loss': total_ce / max(n_batches, 1),
        'kl': total_kl / max(n_batches, 1),
        'ap': ap,
        'acc': acc,
        'n_samples': len(all_labels),
    }


def save_checkpoint(model, optimizer, epoch, metrics, path):
    """Save training checkpoint."""
    state = {
        'epoch': epoch,
        'model_state_dict': {k: v for k, v in model.state_dict().items()
                             if 'feature_extractor' not in k},
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    torch.save(state, path)


def load_checkpoint(model, optimizer, path, device):
    """Load checkpoint. Returns start epoch."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # Load only trainable params
    model_dict = model.state_dict()
    for k, v in ckpt['model_state_dict'].items():
        if k in model_dict:
            model_dict[k] = v
    model.load_state_dict(model_dict)
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    print(f"Resumed from epoch {ckpt['epoch']}")
    return ckpt['epoch']


def train():
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {device}")

    # ─── Merge configs with CLI overrides ──────────────────────────
    scheme_config = SCHEME1_CONFIG.copy() if args.scheme == 1 else SCHEME2_CONFIG.copy()
    model_config = (BASELINE_MODEL_CONFIG.copy() if args.model == 'baseline'
                    else IMPROVED_MODEL_CONFIG.copy())

    if args.epochs is not None:
        scheme_config['epochs'] = args.epochs
    if args.batch_size is not None:
        scheme_config['batch_size'] = args.batch_size
    if args.lr is not None:
        scheme_config['lr'] = args.lr
    if args.num_workers is not None:
        scheme_config['num_workers'] = args.num_workers
    if args.max_samples is not None:
        scheme_config['max_train_samples'] = args.max_samples
    if args.beta is not None and args.model == 'baseline':
        model_config['beta'] = args.beta

    epochs = scheme_config['epochs']
    lr = scheme_config['lr']
    batch_size = scheme_config['batch_size']

    # ─── Create output dirs ────────────────────────────────────────
    ckpt_dir = get_checkpoint_path(args.scheme, model_config['name'])
    log_dir = get_log_path(args.scheme, model_config['name'])

    # ─── Create dataloaders ────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Scheme {args.scheme}: {scheme_config['name']}")
    print(f"Model: {model_config['name']}")
    print(f"{'='*60}\n")

    train_loader = create_dataloaders(scheme_config)
    full_dataset = train_loader.dataset

    # Split off validation set
    train_subset, val_subset = create_val_split(full_dataset, args.val_split)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=scheme_config['num_workers'],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=scheme_config['num_workers'],
        pin_memory=True,
    )

    print(f"Train samples: {len(train_subset):,}")
    print(f"Val samples:   {len(val_subset):,}")
    print(f"Batch size:    {batch_size}")
    print(f"Train batches: {len(train_loader)}")

    # ─── Build model ───────────────────────────────────────────────
    model = build_model(model_config, device)

    # Optimizer (only trainable params)
    optimizer = torch.optim.Adam(
        model.get_trainable_params(),
        lr=lr,
        weight_decay=scheme_config['weight_decay'],
    )

    # Resume if requested
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(model, optimizer, args.resume, device)

    # ─── Training log ──────────────────────────────────────────────
    log_file = os.path.join(log_dir, 'training_log.jsonl')
    run_info = {
        'start_time': datetime.now().isoformat(),
        'scheme': args.scheme,
        'model': model_config['name'],
        'model_type': model_config['model_type'],
        'epochs': epochs,
        'lr': lr,
        'batch_size': batch_size,
        'train_samples': len(train_subset),
        'val_samples': len(val_subset),
        'device': str(device),
    }
    with open(log_file, 'a') as f:
        f.write(json.dumps({'type': 'run_info', **run_info}) + '\n')
    print(f"Logging to: {log_file}")

    # ─── Initialize monitoring ────────────────────────────────────
    tb_writer = None
    if args.tensorboard:
        if HAS_TB:
            tb_dir = os.path.join(log_dir, 'tensorboard')
            tb_writer = SummaryWriter(tb_dir)
            print(f"TensorBoard: {tb_dir}")
        else:
            print("Warning: tensorboard not installed, skipping (pip install tensorboard)")

    if args.wandb:
        if HAS_WANDB:
            run_name = args.wandb_run_name or f"scheme{args.scheme}_{model_config['name']}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={**scheme_config, **model_config, 'val_split': args.val_split},
            )
            print(f"wandb: {args.wandb_project}/{run_name}")
        else:
            print("Warning: wandb not installed, skipping (pip install wandb)")

    # ─── Training loop ─────────────────────────────────────────────
    best_val_ap = 0.0

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_start = time.time()

        # Determine beta for this epoch
        if model_config.get('use_beta_annealing', False):
            current_beta = beta_schedule(
                epoch, epochs,
                beta_min=model_config.get('beta_min', 1e-5),
                beta_max=model_config.get('beta_max', 1e-3),
                warmup_fraction=model_config.get('warmup_fraction', 0.2),
            )
        else:
            current_beta = model_config.get('beta', 1e-3)

        running_loss = 0.0
        running_ce = 0.0
        running_kl = 0.0
        n_correct = 0
        n_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            if model_config['model_type'] == 'baseline':
                logits, mu, logvar = model(images)
                loss, ce, kl = vib_loss(logits, labels, mu, logvar,
                                        beta=current_beta)
            else:
                logits, mu, logvar, prior_params = model(images, labels=labels)
                loss, ce, kl = vib_loss(logits, labels, mu, logvar,
                                        beta=current_beta,
                                        prior_params=prior_params)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.get_trainable_params(), 1.0)
            optimizer.step()

            running_loss += loss.item()
            running_ce += ce.item()
            running_kl += kl.item()

            preds = (torch.sigmoid(logits.squeeze(-1)) >= 0.5).long()
            n_correct += (preds == labels).sum().item()
            n_total += labels.size(0)

            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = running_loss / (batch_idx + 1)
                avg_ce = running_ce / (batch_idx + 1)
                avg_kl = running_kl / (batch_idx + 1)
                train_acc = 100 * n_correct / n_total
                print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, KL: {avg_kl:.2f}) | "
                      f"Acc: {train_acc:.1f}% | β: {current_beta:.2e}")

        # Epoch stats
        epoch_loss = running_loss / len(train_loader)
        epoch_ce = running_ce / len(train_loader)
        epoch_kl = running_kl / len(train_loader)
        train_acc = 100 * n_correct / n_total
        epoch_time = time.time() - epoch_start

        # ─── Validation ───────────────────────────────────────────
        val_metrics = validate(model, val_loader, device,
                               model_config['model_type'], current_beta)

        print(f"\nEpoch {epoch+1}/{epochs} [{epoch_time:.1f}s]")
        print(f"  Train — Loss: {epoch_loss:.4f} | CE: {epoch_ce:.4f} | "
              f"KL: {epoch_kl:.2f} | Acc: {train_acc:.1f}%")
        print(f"  Val   — Loss: {val_metrics['loss']:.4f} | "
              f"AP: {val_metrics['ap']:.2f}% | Acc: {val_metrics['acc']:.2f}%")
        print(f"  β = {current_beta:.2e}")

        # Log
        epoch_log = {
            'type': 'epoch',
            'epoch': epoch + 1,
            'train_loss': epoch_loss,
            'train_ce': epoch_ce,
            'train_kl': epoch_kl,
            'train_acc': train_acc,
            'val_loss': val_metrics['loss'],
            'val_ap': val_metrics['ap'],
            'val_acc': val_metrics['acc'],
            'val_kl': val_metrics['kl'],
            'beta': current_beta,
            'time': epoch_time,
        }
        with open(log_file, 'a') as f:
            f.write(json.dumps(epoch_log) + '\n')

        # ─── Monitoring ──────────────────────────────────────────
        step = epoch + 1
        if tb_writer:
            tb_writer.add_scalars('loss', {
                'train': epoch_loss, 'val': val_metrics['loss']
            }, step)
            tb_writer.add_scalar('loss/train_ce', epoch_ce, step)
            tb_writer.add_scalar('loss/train_kl', epoch_kl, step)
            tb_writer.add_scalars('accuracy', {
                'train': train_acc, 'val': val_metrics['acc']
            }, step)
            tb_writer.add_scalar('val/ap', val_metrics['ap'], step)
            tb_writer.add_scalar('hyperparams/beta', current_beta, step)
            tb_writer.add_scalar('hyperparams/lr', lr, step)
            tb_writer.flush()

        if args.wandb and HAS_WANDB:
            wandb.log({
                'epoch': step,
                'train/loss': epoch_loss,
                'train/ce_loss': epoch_ce,
                'train/kl': epoch_kl,
                'train/acc': train_acc,
                'val/loss': val_metrics['loss'],
                'val/ap': val_metrics['ap'],
                'val/acc': val_metrics['acc'],
                'val/kl': val_metrics['kl'],
                'beta': current_beta,
                'epoch_time': epoch_time,
            })

        # ─── Checkpointing ────────────────────────────────────────
        is_best = val_metrics['ap'] > best_val_ap
        if is_best:
            best_val_ap = val_metrics['ap']

        if is_best or (epoch + 1) % args.save_every == 0 or (epoch + 1) == epochs:
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch+1}.pt")
            save_checkpoint(model, optimizer, epoch + 1, val_metrics, ckpt_path)
            if is_best:
                best_path = os.path.join(ckpt_dir, "best.pt")
                save_checkpoint(model, optimizer, epoch + 1, val_metrics, best_path)
                print(f"  ★ New best model saved (AP: {best_val_ap:.2f}%)")

        print()

    print(f"Training complete. Best val AP: {best_val_ap:.2f}%")
    print(f"Checkpoints: {ckpt_dir}")
    print(f"Logs: {log_file}")

    if tb_writer:
        tb_writer.close()
    if args.wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    train()