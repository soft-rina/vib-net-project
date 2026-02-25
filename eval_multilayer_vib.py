"""
Evaluation script for Multi-Layer Feature Fusion VIB.

Tests the trained model across all generators, computing AP and ACC
with detailed per-generator and per-class breakdowns.

Usage:
  # Full evaluation on Scheme 1 (trained on SD v1.4)
  python eval_multilayer_vib.py --scheme 1 --checkpoint path/to/best.pt

  # Quick test on specific generators
  python eval_multilayer_vib.py --scheme 1 --checkpoint best.pt \
      --generators SDv1.4 ADM BigGAN ProGAN --max_test 2000

  # Scheme 2 evaluation (trained on ProGAN)
  python eval_multilayer_vib.py --scheme 2 --checkpoint path/to/best.pt
"""

import os
import sys
import argparse
import json
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score, accuracy_score

from multilayer_vib import MultiLayerVIB


# ============================================================
# Datasets
# ============================================================

class TestDataset(Dataset):
    """Simple dataset loading real and fake images from separate directories."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, real_dir, fake_dir, transform=None, max_samples=None):
        self.transform = transform
        real_files = self._scan_dir(real_dir)
        fake_files = self._scan_dir(fake_dir)

        if max_samples:
            max_per_class = max_samples // 2
            real_files = real_files[:max_per_class]
            fake_files = fake_files[:max_per_class]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)
        print(f"    {len(real_files)} real + {len(fake_files)} fake = {len(self.files)} total")

    def _scan_dir(self, directory):
        files = []
        if not os.path.exists(directory):
            return files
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


class ForenSynthTestDataset(Dataset):
    """ForenSynths val split (0_real/1_fake structure)."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root_dir, transform=None, val_fraction=0.1, max_samples=None):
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

        # Use val split (same seed as training)
        np.random.seed(42)
        real_idx = np.random.permutation(len(real_files))
        fake_idx = np.random.permutation(len(fake_files))

        val_r = int(len(real_files) * val_fraction)
        val_f = int(len(fake_files) * val_fraction)

        real_files = [real_files[i] for i in real_idx[:val_r]]
        fake_files = [fake_files[i] for i in fake_idx[:val_f]]

        if max_samples:
            max_per_class = max_samples // 2
            real_files = real_files[:max_per_class]
            fake_files = fake_files[:max_per_class]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

        print(f"    {len(real_files)} real + {len(fake_files)} fake = {len(self.files)} total")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_test_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])


# ============================================================
# Generator test configs
# ============================================================

def get_scheme1_generators():
    """Scheme 1: Trained on SD v1.4, test on diffusion + GANs."""
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')

    return {
        # In-distribution diffusion
        'SDv1.4': {'real': f'{gi}/stable_diffusion_v_1_4/val/nature',
                   'fake': f'{gi}/stable_diffusion_v_1_4/val/ai', 'type': 'genimage'},
        'SDv1.5': {'real': f'{gi}/stable_diffusion_v_1_5/val/nature',
                   'fake': f'{gi}/stable_diffusion_v_1_5/val/ai', 'type': 'genimage'},
        'ADM':    {'real': f'{gi}/ADM/val/nature',
                   'fake': f'{gi}/ADM/val/ai', 'type': 'genimage'},
        'GLIDE':  {'real': f'{gi}/glide/val/nature',
                   'fake': f'{gi}/glide/val/ai', 'type': 'genimage'},
        'Midjourney': {'real': f'{gi}/Midjourney/val/nature',
                       'fake': f'{gi}/Midjourney/val/ai', 'type': 'genimage'},
        'Wukong': {'real': f'{gi}/wukong/val/nature',
                   'fake': f'{gi}/wukong/val/ai', 'type': 'genimage'},
        'VQDM':   {'real': f'{gi}/VQDM/val/nature',
                   'fake': f'{gi}/VQDM/val/ai', 'type': 'genimage'},
        # Cross-genera: GANs
        'BigGAN': {'real': f'{gi}/BigGAN/val/nature',
                   'fake': f'{gi}/BigGAN/val/ai', 'type': 'genimage'},
        'ProGAN': {'root': fs, 'type': 'forensynths'},
    }


def get_scheme2_generators():
    """Scheme 2: Trained on ProGAN, test on GANs + diffusion."""
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')

    return {
        'ProGAN': {'root': fs, 'type': 'forensynths'},
        'SDv1.4': {'real': f'{gi}/stable_diffusion_v_1_4/val/nature',
                   'fake': f'{gi}/stable_diffusion_v_1_4/val/ai', 'type': 'genimage'},
        'SDv1.5': {'real': f'{gi}/stable_diffusion_v_1_5/val/nature',
                   'fake': f'{gi}/stable_diffusion_v_1_5/val/ai', 'type': 'genimage'},
        'ADM':    {'real': f'{gi}/ADM/val/nature',
                   'fake': f'{gi}/ADM/val/ai', 'type': 'genimage'},
        'GLIDE':  {'real': f'{gi}/glide/val/nature',
                   'fake': f'{gi}/glide/val/ai', 'type': 'genimage'},
        'Midjourney': {'real': f'{gi}/Midjourney/val/nature',
                       'fake': f'{gi}/Midjourney/val/ai', 'type': 'genimage'},
        'Wukong': {'real': f'{gi}/wukong/val/nature',
                   'fake': f'{gi}/wukong/val/ai', 'type': 'genimage'},
        'VQDM':   {'real': f'{gi}/VQDM/val/nature',
                   'fake': f'{gi}/VQDM/val/ai', 'type': 'genimage'},
        'BigGAN': {'real': f'{gi}/BigGAN/val/nature',
                   'fake': f'{gi}/BigGAN/val/ai', 'type': 'genimage'},
    }


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_generator(model, loader, device):
    """Evaluate on a single generator, returning detailed metrics."""
    model.eval()
    all_probs, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        logits, _, _ = model(images)
        probs = torch.sigmoid(logits.squeeze(-1))
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    # Overall metrics
    try:
        ap = average_precision_score(all_labels, all_probs) * 100
    except ValueError:
        ap = 0.0

    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100

    # Per-class accuracy
    real_mask = all_labels == 0
    fake_mask = all_labels == 1
    real_acc = accuracy_score(all_labels[real_mask], preds[real_mask]) * 100 if real_mask.any() else 0
    fake_acc = accuracy_score(all_labels[fake_mask], preds[fake_mask]) * 100 if fake_mask.any() else 0

    return {
        'ap': ap,
        'acc': acc,
        'real_acc': real_acc,
        'fake_acc': fake_acc,
        'n_samples': len(all_labels),
        'n_real': int(real_mask.sum()),
        'n_fake': int(fake_mask.sum()),
        'mean_prob_real': float(all_probs[real_mask].mean()) if real_mask.any() else 0,
        'mean_prob_fake': float(all_probs[fake_mask].mean()) if fake_mask.any() else 0,
    }


def print_results_table(results, scheme):
    """Print nicely formatted results table."""
    print(f"\n{'='*90}")
    print(f"  MultiLayerVIB Results — Scheme {scheme}")
    print(f"{'='*90}")
    print(f"\n{'Generator':<12} {'AP(%)':>8} {'ACC(%)':>8} {'Real Acc':>9} {'Fake Acc':>9} "
          f"{'P(f|real)':>9} {'P(f|fake)':>9} {'Samples':>8}")
    print(f"{'-'*82}")

    aps, accs = [], []
    diffusion_gens = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM'}
    gan_gens = {'ProGAN', 'BigGAN'}

    diff_aps, gan_aps = [], []

    for gen_name, r in results.items():
        if 'error' in r:
            print(f"{gen_name:<12} {'ERROR':>8} {r.get('error', '')}")
            continue

        print(f"{gen_name:<12} {r['ap']:>8.2f} {r['acc']:>8.2f} {r['real_acc']:>9.2f} "
              f"{r['fake_acc']:>9.2f} {r['mean_prob_real']:>9.4f} {r['mean_prob_fake']:>9.4f} "
              f"{r['n_samples']:>8}")
        aps.append(r['ap'])
        accs.append(r['acc'])

        if gen_name in diffusion_gens:
            diff_aps.append(r['ap'])
        elif gen_name in gan_gens:
            gan_aps.append(r['ap'])

    print(f"{'-'*82}")
    if aps:
        print(f"{'Average':<12} {np.mean(aps):>8.2f} {np.mean(accs):>8.2f}")
    if diff_aps:
        print(f"{'Avg Diffusion':<12} {np.mean(diff_aps):>8.2f}")
    if gan_aps:
        print(f"{'Avg GAN':<12} {np.mean(gan_aps):>8.2f}")
    print()


def main():
    parser = argparse.ArgumentParser(description='Evaluate MultiLayerVIB')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2])
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max_test', type=int, default=None)
    parser.add_argument('--generators', nargs='+', default=None)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load checkpoint config to reconstruct model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_config = ckpt.get('config', {})

    # Extract model hyperparams from checkpoint config (with defaults)
    extract_layers = ckpt_config.get('layers', [5, 11, 17, 23])
    bottleneck_dim = ckpt_config.get('bottleneck_dim', 256)
    hidden_dim = ckpt_config.get('hidden_dim', 512)
    fusion_dim = ckpt_config.get('fusion_dim', 768)

    print(f"Model config from checkpoint:")
    print(f"  Extract layers: {extract_layers} (ViT blocks {[l+1 for l in extract_layers]})")
    print(f"  Bottleneck dim: {bottleneck_dim}")
    print(f"  Fusion dim: {fusion_dim}")

    # Build model
    model = MultiLayerVIB(
        clip_model_name='ViT-L/14',
        extract_layers=extract_layers,
        bottleneck_dim=bottleneck_dim,
        hidden_dim=hidden_dim,
        fusion_dim=fusion_dim,
    ).to(device)

    # Load weights
    model_dict = model.state_dict()
    loaded = 0
    for k, v in ckpt['model_state_dict'].items():
        if k in model_dict:
            model_dict[k] = v
            loaded += 1
    model.load_state_dict(model_dict)
    print(f"  Loaded {loaded} parameter tensors from epoch {ckpt.get('epoch', '?')}")
    model.eval()

    # Get test generators
    generators = get_scheme1_generators() if args.scheme == 1 else get_scheme2_generators()

    if args.generators:
        generators = {k: v for k, v in generators.items() if k in args.generators}
        if not generators:
            print(f"ERROR: None of {args.generators} found")
            sys.exit(1)

    transform = get_test_transform()
    results = {}

    for gen_name, gen_info in generators.items():
        print(f"\nEvaluating: {gen_name}")
        try:
            if gen_info['type'] == 'genimage':
                dataset = TestDataset(
                    gen_info['real'], gen_info['fake'],
                    transform=transform, max_samples=args.max_test
                )
            elif gen_info['type'] == 'forensynths':
                dataset = ForenSynthTestDataset(
                    gen_info['root'], transform=transform,
                    max_samples=args.max_test
                )

            loader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=True
            )
            metrics = evaluate_generator(model, loader, device)
            results[gen_name] = metrics
            print(f"  AP: {metrics['ap']:.2f}% | ACC: {metrics['acc']:.2f}% | "
                  f"Real: {metrics['real_acc']:.1f}% | Fake: {metrics['fake_acc']:.1f}%")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()
            results[gen_name] = {'error': str(e)}

    # Print summary
    print_results_table(results, args.scheme)

    # Save results
    output_path = args.output
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(args.checkpoint),
            f'eval_scheme{args.scheme}_results.json'
        )
    with open(output_path, 'w') as f:
        json.dump({
            'scheme': args.scheme,
            'model': 'multilayer_vib',
            'checkpoint': args.checkpoint,
            'config': ckpt_config,
            'results': results,
            'mean_ap': np.mean([r['ap'] for r in results.values() if 'ap' in r]),
            'mean_acc': np.mean([r['acc'] for r in results.values() if 'acc' in r]),
        }, f, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == '__main__':
    main()