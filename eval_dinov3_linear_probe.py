"""
Evaluation script for DINOv3 ViT-H/14 Linear Probe & VIB (B7).

Tests the trained model across all generators, computing AP and ACC
with detailed per-generator and per-class breakdowns.

Evaluates on:
  - GenImage (8 generators): SDv1.4, SDv1.5, ADM, GLIDE, Midjourney, Wukong, VQDM, BigGAN
  - CNN_synth_testset (auto-discovered): biggan, crn, cyclegan, deepfake, gaugan, etc.
  - ForenSynth: ProGAN

Usage:
  # Full evaluation on Scheme 1
  python eval_dinov3_linear_probe.py --scheme 1 --checkpoint path/to/best.pt

  # Quick test on specific generators
  python eval_dinov3_linear_probe.py --scheme 1 --checkpoint best.pt \
      --generators SDv1.4 ADM BigGAN --max_test 2000

  # Scheme 2 evaluation
  python eval_dinov3_linear_probe.py --scheme 2 --checkpoint path/to/best.pt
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

from dinov3_linear_probe import build_model


# ============================================================
# DINOv2/v3 normalization (ImageNet, NOT CLIP)
# ============================================================

DINOV2_MEAN = [0.485, 0.456, 0.406]
DINOV2_STD  = [0.229, 0.224, 0.225]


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


class NestedTestDataset(Dataset):
    """
    Dataset for CNN_synth generators with nested category subdirectories.

    Handles structures like:
      cyclegan/orange/0_real/*.png, cyclegan/orange/1_fake/*.png
      stylegan/car/0_real/*.png,   stylegan/car/1_fake/*.png
      progan/airplane/0_real/*.png, progan/airplane/1_fake/*.png

    Recursively walks root_dir and classifies files by path containing
    '/0_real/' or '/1_fake/'. No val split — this is a test set.
    """
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root_dir, transform=None, max_samples=None):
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
        transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
    ])


# ============================================================
# Generator test configs
# ============================================================

def get_scheme1_generators():
    """
    Scheme 1: Trained on SD v1.4, test on all generators.

    The first 15 generators match the authors' paper Tables 1 & 2 exactly.
    Additional CNN_synth generators are auto-discovered and appended
    (these are NOT in the paper average but useful for analysis).

    Generator types:
      genimage:    flat {nature,ai}/ or {0_real,1_fake}/ dirs
      forensynths: ForenSynth with val split (seed 42, 10%)
      nested:      category subdirs containing {0_real,1_fake}/ each
    """
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
    cs = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')

    # ── 15 paper generators (Tables 1 & 2) ──
    generators = {
        # Diffusion Models (7) — GenImage
        'SDv1.4':     {'real': f'{gi}/stable_diffusion_v_1_4/val/nature',
                       'fake': f'{gi}/stable_diffusion_v_1_4/val/ai',
                       'type': 'genimage', 'paper': True},
        'SDv1.5':     {'real': f'{gi}/stable_diffusion_v_1_5/val/nature',
                       'fake': f'{gi}/stable_diffusion_v_1_5/val/ai',
                       'type': 'genimage', 'paper': True},
        'ADM':        {'real': f'{gi}/ADM/val/nature',
                       'fake': f'{gi}/ADM/val/ai',
                       'type': 'genimage', 'paper': True},
        'GLIDE':      {'real': f'{gi}/glide/val/nature',
                       'fake': f'{gi}/glide/val/ai',
                       'type': 'genimage', 'paper': True},
        'Midjourney': {'real': f'{gi}/Midjourney/val/nature',
                       'fake': f'{gi}/Midjourney/val/ai',
                       'type': 'genimage', 'paper': True},
        'Wukong':     {'real': f'{gi}/wukong/val/nature',
                       'fake': f'{gi}/wukong/val/ai',
                       'type': 'genimage', 'paper': True},
        'VQDM':       {'real': f'{gi}/VQDM/val/nature',
                       'fake': f'{gi}/VQDM/val/ai',
                       'type': 'genimage', 'paper': True},
        # GANs (6) — CNN_synth_testset / ForenSynth
        'ProGAN':     {'root': fs,
                       'type': 'forensynths', 'paper': True},
        'CycleGAN':   {'root': f'{cs}/cyclegan',
                       'type': 'nested', 'paper': True},
        'BigGAN':     {'real': f'{cs}/biggan/0_real',
                       'fake': f'{cs}/biggan/1_fake',
                       'type': 'genimage', 'paper': True},
        'StyleGAN':   {'root': f'{cs}/stylegan',
                       'type': 'nested', 'paper': True},
        'StarGAN':    {'real': f'{cs}/stargan/0_real',
                       'fake': f'{cs}/stargan/1_fake',
                       'type': 'genimage', 'paper': True},
        'GauGAN':     {'real': f'{cs}/gaugan/0_real',
                       'fake': f'{cs}/gaugan/1_fake',
                       'type': 'genimage', 'paper': True},
        # Others (2) — CNN_synth_testset
        'Deepfake':   {'real': f'{cs}/deepfake/0_real',
                       'fake': f'{cs}/deepfake/1_fake',
                       'type': 'genimage', 'paper': True},
        'SAN':        {'real': f'{cs}/san/0_real',
                       'fake': f'{cs}/san/1_fake',
                       'type': 'genimage', 'paper': True},
    }

    # ── Auto-discover remaining CNN_synth generators (not in paper tables) ──
    # Names already covered by explicit entries above
    paper_cnn_dirs = {'biggan', 'cyclegan', 'stylegan', 'stargan', 'gaugan',
                      'deepfake', 'san', 'progan'}
    if os.path.exists(cs):
        for entry in sorted(os.listdir(cs)):
            if entry in paper_cnn_dirs:
                continue  # already listed above
            entry_path = os.path.join(cs, entry)
            if not os.path.isdir(entry_path):
                continue
            real_dir = os.path.join(entry_path, '0_real')
            fake_dir = os.path.join(entry_path, '1_fake')
            if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
                generators[f'CNN_{entry}'] = {
                    'real': real_dir, 'fake': fake_dir,
                    'type': 'genimage', 'paper': False,
                }
            else:
                # Might be nested (like progan in CNN_synth)
                # Check if subdirs contain 0_real/1_fake
                has_nested = False
                for sub in os.listdir(entry_path):
                    sub_path = os.path.join(entry_path, sub)
                    if os.path.isdir(sub_path) and \
                       os.path.isdir(os.path.join(sub_path, '0_real')) and \
                       os.path.isdir(os.path.join(sub_path, '1_fake')):
                        has_nested = True
                        break
                if has_nested:
                    generators[f'CNN_{entry}'] = {
                        'root': entry_path,
                        'type': 'nested', 'paper': False,
                    }

    return generators


def get_scheme2_generators():
    """Scheme 2: Trained on ProGAN, test on GANs + diffusion + CNN_synth."""
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
    cs = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')

    generators = {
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

    # Auto-discover CNN_synth_testset generators
    if os.path.exists(cs):
        for entry in sorted(os.listdir(cs)):
            entry_path = os.path.join(cs, entry)
            if not os.path.isdir(entry_path):
                continue
            real_dir = os.path.join(entry_path, '0_real')
            fake_dir = os.path.join(entry_path, '1_fake')
            if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
                display_name = f'CNN_{entry}'
                generators[display_name] = {
                    'real': real_dir,
                    'fake': fake_dir,
                    'type': 'genimage',
                }

    return generators


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_generator(model, loader, device, model_type):
    """Evaluate on a single generator, returning detailed metrics."""
    model.eval()
    all_probs, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)

        if model_type in ('linear', 'mlp'):
            logits = model(images)
        else:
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


# Authors' Scheme 1 paper numbers (Tables 1 & 2) for comparison
AUTHORS_SCHEME1 = {
    'SDv1.4':    {'ap': 100.00, 'acc': 99.55},
    'SDv1.5':    {'ap':  99.97, 'acc': 99.20},
    'ADM':       {'ap':  95.49, 'acc': 73.85},
    'GLIDE':     {'ap':  97.13, 'acc': 74.25},
    'Midjourney':{'ap':  97.81, 'acc': 88.05},
    'Wukong':    {'ap':  99.93, 'acc': 98.25},
    'VQDM':      {'ap':  97.00, 'acc': 89.35},
    'ProGAN':    {'ap':  96.59, 'acc': 89.70},
    'CycleGAN':  {'ap':  98.44, 'acc': 88.60},
    'BigGAN':    {'ap':  97.17, 'acc': 91.20},
    'StyleGAN':  {'ap':  84.31, 'acc': 74.10},
    'StarGAN':   {'ap':  97.60, 'acc': 80.70},
    'GauGAN':    {'ap':  96.94, 'acc': 87.15},
    'Deepfake':  {'ap':  81.32, 'acc': 72.00},
    'SAN':       {'ap':  93.27, 'acc': 81.50},
}

# Canonical order matching authors' tables
PAPER_GEN_ORDER = [
    'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM',
    'ProGAN', 'CycleGAN', 'BigGAN', 'StyleGAN', 'StarGAN', 'GauGAN',
    'Deepfake', 'SAN',
]


def print_results_table(results, scheme, model_type, pool_mode, generators_info=None):
    """Print results table. When generators_info is available, also prints
    a paper comparison table for the 15 Scheme 1 generators."""

    # ── Full results table (all generators, same as before) ──
    print(f"\n{'='*95}")
    print(f"  DINOv3 {model_type.upper()} ({pool_mode}) Results — Scheme {scheme}")
    print(f"{'='*95}")
    print(f"\n{'Generator':<16} {'AP(%)':>8} {'ACC(%)':>8} {'Real Acc':>9} {'Fake Acc':>9} "
          f"{'P(f|real)':>9} {'P(f|fake)':>9} {'Samples':>8}")
    print(f"{'-'*86}")

    genimage_gens = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM', 'BigGAN'}
    all_aps, all_accs = [], []
    gi_aps, gi_accs = [], []
    extra_aps, extra_accs = [], []

    for gen_name, r in results.items():
        if 'error' in r:
            print(f"{gen_name:<16} {'ERROR':>8} {r.get('error', '')}")
            continue

        print(f"{gen_name:<16} {r['ap']:>8.2f} {r['acc']:>8.2f} {r['real_acc']:>9.2f} "
              f"{r['fake_acc']:>9.2f} {r['mean_prob_real']:>9.4f} {r['mean_prob_fake']:>9.4f} "
              f"{r['n_samples']:>8}")

        all_aps.append(r['ap'])
        all_accs.append(r['acc'])
        if gen_name in genimage_gens:
            gi_aps.append(r['ap'])
            gi_accs.append(r['acc'])
        if gen_name.startswith('CNN_'):
            extra_aps.append(r['ap'])
            extra_accs.append(r['acc'])

    print(f"{'-'*86}")
    if gi_aps:
        print(f"{'GenImage Mean':<16} {np.mean(gi_aps):>8.2f} {np.mean(gi_accs):>8.2f}")
    if extra_aps:
        print(f"{'Extra CNN Mean':<16} {np.mean(extra_aps):>8.2f} {np.mean(extra_accs):>8.2f}")
    if all_aps:
        print(f"{'Overall Mean':<16} {np.mean(all_aps):>8.2f} {np.mean(all_accs):>8.2f}")

    # ── Paper comparison table (15 generators) ──
    paper_results = {g: results[g] for g in PAPER_GEN_ORDER
                     if g in results and 'error' not in results[g]}
    if not paper_results:
        print()
        return

    print(f"\n{'='*95}")
    print(f"  Paper Comparison — 15 Scheme 1 Generators (Tables 1 & 2)")
    print(f"{'='*95}")
    print(f"\n{'Generator':<12} {'Auth AP':>9} {'Ours AP':>9} {'Δ AP':>8} "
          f"{'Auth ACC':>10} {'Ours ACC':>10} {'Δ ACC':>8} {'Fake Acc':>9}")
    print(f"{'-'*82}")

    p_aps, a_aps, p_accs, a_accs = [], [], [], []
    for gen in PAPER_GEN_ORDER:
        if gen not in paper_results:
            auth = AUTHORS_SCHEME1.get(gen, {})
            print(f"{gen:<12} {auth.get('ap', 0):>9.2f} {'SKIP':>9} {'':>8} "
                  f"{auth.get('acc', 0):>10.2f} {'SKIP':>10}")
            continue

        r = paper_results[gen]
        auth = AUTHORS_SCHEME1[gen]
        d_ap = r['ap'] - auth['ap']
        d_acc = r['acc'] - auth['acc']

        print(f"{gen:<12} {auth['ap']:>9.2f} {r['ap']:>9.2f} {d_ap:>+8.2f} "
              f"{auth['acc']:>10.2f} {r['acc']:>10.2f} {d_acc:>+8.2f} {r['fake_acc']:>9.2f}")
        p_aps.append(r['ap']);     a_aps.append(auth['ap'])
        p_accs.append(r['acc']);   a_accs.append(auth['acc'])

    if p_aps:
        print(f"{'-'*82}")
        d_ap = np.mean(p_aps) - np.mean(a_aps)
        d_acc = np.mean(p_accs) - np.mean(a_accs)
        n = len(p_aps)
        label = f"Mean ({n} gen)"
        print(f"{label:<12} {np.mean(a_aps):>9.2f} {np.mean(p_aps):>9.2f} {d_ap:>+8.2f} "
              f"{np.mean(a_accs):>10.2f} {np.mean(p_accs):>10.2f} {d_acc:>+8.2f}")
        if n < 15:
            print(f"  ⚠  Only {n}/15 generators evaluated — {15-n} missing or skipped")
    print()


def main():
    parser = argparse.ArgumentParser(description='Evaluate DINOv3 Linear Probe / VIB (B7)')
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

    # Extract model hyperparams from checkpoint config
    model_type = ckpt_config.get('model_type', 'linear')
    pool_mode = ckpt_config.get('pool_mode', 'patch_mean')
    bottleneck_dim = ckpt_config.get('bottleneck_dim', 256)
    hidden_dim = ckpt_config.get('hidden_dim', 512)
    mlp_hidden = ckpt_config.get('mlp_hidden', 128)

    print(f"Model config from checkpoint:")
    print(f"  Model type: {model_type}")
    print(f"  Pool mode: {pool_mode}")
    print(f"  Backbone: facebook/dinov3-vitl16-pretrain-lvd1689m (1024-d)")
    if model_type == 'vib':
        print(f"  Bottleneck dim: {bottleneck_dim}")

    # Build model
    print(f"\nBuilding DINOv3 {model_type} ({pool_mode})...")
    model = build_model(
        model_type=model_type,
        pool_mode=pool_mode,
        model_name='facebook/dinov3-vitl16-pretrain-lvd1689m',
        bottleneck_dim=bottleneck_dim,
        hidden_dim=hidden_dim,
        mlp_hidden=mlp_hidden,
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
    print(f"  Trainable params: {model.count_trainable_params():,}")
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
            elif gen_info['type'] == 'nested':
                dataset = NestedTestDataset(
                    gen_info['root'], transform=transform,
                    max_samples=args.max_test
                )

            if len(dataset) == 0:
                print(f"  SKIPPED: no samples found")
                continue

            loader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=True
            )
            metrics = evaluate_generator(model, loader, device, model_type)
            results[gen_name] = metrics
            print(f"  AP: {metrics['ap']:.2f}% | ACC: {metrics['acc']:.2f}% | "
                  f"Real: {metrics['real_acc']:.1f}% | Fake: {metrics['fake_acc']:.1f}%")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()
            results[gen_name] = {'error': str(e)}

    # Print summary
    print_results_table(results, args.scheme, model_type, pool_mode, generators)

    # Compute aggregate metrics
    valid_results = {k: v for k, v in results.items() if 'ap' in v}
    gi_names = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM', 'BigGAN'}
    cnn_names = {k for k in valid_results if k.startswith('CNN_')}
    paper_names = set(PAPER_GEN_ORDER)

    gi_results = {k: v for k, v in valid_results.items() if k in gi_names}
    cnn_results = {k: v for k, v in valid_results.items() if k in cnn_names}
    paper_results = {k: v for k, v in valid_results.items() if k in paper_names}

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
            'model': f'dinov3_{model_type}',
            'pool_mode': pool_mode,
            'backbone': 'dinov2_vitl14_reg',
            'checkpoint': args.checkpoint,
            'config': ckpt_config,
            'results': results,
            'mean_ap': float(np.mean([r['ap'] for r in valid_results.values()])) if valid_results else 0,
            'mean_acc': float(np.mean([r['acc'] for r in valid_results.values()])) if valid_results else 0,
            'genimage_mean_ap': float(np.mean([r['ap'] for r in gi_results.values()])) if gi_results else 0,
            'genimage_mean_acc': float(np.mean([r['acc'] for r in gi_results.values()])) if gi_results else 0,
            'paper_15gen_mean_ap': float(np.mean([r['ap'] for r in paper_results.values()])) if paper_results else 0,
            'paper_15gen_mean_acc': float(np.mean([r['acc'] for r in paper_results.values()])) if paper_results else 0,
            'paper_15gen_count': len(paper_results),
            'cnn_synth_mean_ap': float(np.mean([r['ap'] for r in cnn_results.values()])) if cnn_results else 0,
            'cnn_synth_mean_acc': float(np.mean([r['acc'] for r in cnn_results.values()])) if cnn_results else 0,
        }, f, indent=2)
    print(f"Results saved to: {output_path}")

    # Also save summary text files
    ckpt_dir = os.path.dirname(args.checkpoint)
    if ckpt_dir:
        with open(os.path.join(ckpt_dir, f'eval_scheme{args.scheme}_ap.txt'), 'w') as f:
            for gen_name, r in results.items():
                if 'ap' in r:
                    f.write(f"{gen_name}\t{r['ap']:.2f}\n")
            if valid_results:
                f.write(f"Mean\t{np.mean([r['ap'] for r in valid_results.values()]):.2f}\n")

        with open(os.path.join(ckpt_dir, f'eval_scheme{args.scheme}_acc.txt'), 'w') as f:
            for gen_name, r in results.items():
                if 'acc' in r:
                    f.write(f"{gen_name}\t{r['acc']:.2f}\n")
            if valid_results:
                f.write(f"Mean\t{np.mean([r['acc'] for r in valid_results.values()]):.2f}\n")


if __name__ == '__main__':
    main()