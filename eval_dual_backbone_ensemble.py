"""
Evaluation script for B9: Dual-Backbone Feature Ensemble.

Tests the trained dual-backbone model across all 15 paper generators
+ CNN_synth extras, computing AP and ACC with detailed breakdowns.

Evaluates on:
  - GenImage (8 generators): SDv1.4, SDv1.5, ADM, GLIDE, Midjourney, Wukong, VQDM, BigGAN
  - CNN_synth_testset (auto-discovered): biggan, crn, cyclegan, deepfake, gaugan, etc.
  - ForenSynth: ProGAN

Includes comparison tables against authors' baseline and B7d results.

Usage:
  # Full evaluation on Scheme 1
  python eval_dual_backbone_ensemble.py --scheme 1 \
      --checkpoint ~/CSEN342/PROJECT/checkpoints/dual_backbone_b9_scheme1/best.pt

  # Quick test on specific generators
  python eval_dual_backbone_ensemble.py --scheme 1 \
      --checkpoint best.pt --generators SDv1.4 ADM BigGAN --max_test 2000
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

from dual_backbone_ensemble import (
    DualBackboneEnsemble, CLIP_MEAN, CLIP_STD, DINOV2_MEAN, DINOV2_STD,
)


# ============================================================
# Authors' and B7d reference numbers
# ============================================================

AUTHORS_SCHEME1 = {
    'SDv1.4':    {'ap': 100.00, 'acc': 99.55},
    'SDv1.5':    {'ap': 99.97,  'acc': 99.20},
    'ADM':       {'ap': 95.49,  'acc': 73.85},
    'GLIDE':     {'ap': 97.13,  'acc': 74.25},
    'Midjourney': {'ap': 97.81, 'acc': 88.05},
    'Wukong':    {'ap': 99.93,  'acc': 98.25},
    'VQDM':      {'ap': 97.00,  'acc': 89.35},
    'ProGAN':    {'ap': 96.59,  'acc': 89.70},
    'CycleGAN':  {'ap': 98.44,  'acc': 88.60},
    'BigGAN':    {'ap': 97.17,  'acc': 91.20},
    'StyleGAN':  {'ap': 84.31,  'acc': 74.10},
    'StarGAN':   {'ap': 97.60,  'acc': 80.70},
    'GauGAN':    {'ap': 96.94,  'acc': 87.15},
    'Deepfake':  {'ap': 81.32,  'acc': 72.00},
    'SAN':       {'ap': 93.27,  'acc': 81.50},
}

B7D_RESULTS = {
    'SDv1.4':    {'ap': 99.95, 'acc': 99.05},
    'SDv1.5':    {'ap': 99.88, 'acc': 98.62},
    'ADM':       {'ap': 89.40, 'acc': 67.64},
    'GLIDE':     {'ap': 96.32, 'acc': 81.61},
    'Midjourney': {'ap': 88.51, 'acc': 66.26},
    'Wukong':    {'ap': 99.49, 'acc': 95.12},
    'VQDM':      {'ap': 95.57, 'acc': 77.41},
    'ProGAN':    {'ap': 96.65, 'acc': 88.30},
    'CycleGAN':  {'ap': 80.00, 'acc': 66.31},
    'BigGAN':    {'ap': 97.68, 'acc': 86.12},
    'StyleGAN':  {'ap': 88.52, 'acc': 70.70},
    'StarGAN':   {'ap': 78.61, 'acc': 64.91},
    'GauGAN':    {'ap': 97.86, 'acc': 85.25},
    'Deepfake':  {'ap': 70.23, 'acc': 53.30},
    'SAN':       {'ap': 73.14, 'acc': 57.76},
}

PAPER_15_ORDER = [
    'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM',
    'ProGAN', 'CycleGAN', 'BigGAN', 'StyleGAN', 'StarGAN', 'GauGAN',
    'Deepfake', 'SAN',
]


# ============================================================
# Test Datasets (dual normalization)
# ============================================================

class DualNormTestDataset(Dataset):
    """Test dataset returning two differently-normalized tensors."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, real_dir, fake_dir, max_samples=None):
        real_files = self._scan_dir(real_dir)
        fake_files = self._scan_dir(fake_dir)

        if max_samples:
            max_per_class = max_samples // 2
            real_files = real_files[:max_per_class]
            fake_files = fake_files[:max_per_class]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

        self.spatial_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])
        self.clip_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.dino_normalize = transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD)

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
        tensor = self.spatial_transform(img)
        return self.clip_normalize(tensor), self.dino_normalize(tensor), self.labels[idx]


class NestedTestDataset(Dataset):
    """
    For CNN_synth generators with nested subdirectories (CycleGAN, StyleGAN).
    Walks subdirectories and classifies by /0_real/ or /1_fake/ in path.
    Returns dual-normalized tensors.
    """
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root_dir, max_samples=None):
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

        self.spatial_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])
        self.clip_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.dino_normalize = transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD)

        print(f"    {len(real_files)} real + {len(fake_files)} fake = {len(self.files)} total")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        tensor = self.spatial_transform(img)
        return self.clip_normalize(tensor), self.dino_normalize(tensor), self.labels[idx]


class ForenSynthTestDataset(Dataset):
    """ForenSynths val split with dual normalization."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root_dir, val_fraction=0.1, max_samples=None):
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

        self.spatial_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])
        self.clip_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.dino_normalize = transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD)

        print(f"    {len(real_files)} real + {len(fake_files)} fake = {len(self.files)} total")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        tensor = self.spatial_transform(img)
        return self.clip_normalize(tensor), self.dino_normalize(tensor), self.labels[idx]


# ============================================================
# Generator test configs
# ============================================================

def get_scheme1_generators():
    """Scheme 1: Trained on SD v1.4, test on diffusion + GANs + CNN_synth."""
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
    cs = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')

    generators = {
        # GenImage generators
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
        # ForenSynth
        'ProGAN': {'root': fs, 'type': 'forensynths'},
    }

    # Auto-discover CNN_synth_testset generators
    # Nested dirs (subdirectories per category) need special handling
    nested_gens = {'cyclegan', 'stylegan'}

    if os.path.exists(cs):
        for entry in sorted(os.listdir(cs)):
            entry_path = os.path.join(cs, entry)
            if not os.path.isdir(entry_path):
                continue

            if entry in nested_gens:
                # Nested structure: cyclegan/orange/0_real/, stylegan/car/0_real/
                display_name = f'CNN_{entry}'
                generators[display_name] = {
                    'root': entry_path,
                    'type': 'nested',
                }
            else:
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

    nested_gens = {'cyclegan', 'stylegan'}
    if os.path.exists(cs):
        for entry in sorted(os.listdir(cs)):
            entry_path = os.path.join(cs, entry)
            if not os.path.isdir(entry_path):
                continue
            if entry in nested_gens:
                generators[f'CNN_{entry}'] = {'root': entry_path, 'type': 'nested'}
            else:
                real_dir = os.path.join(entry_path, '0_real')
                fake_dir = os.path.join(entry_path, '1_fake')
                if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
                    generators[f'CNN_{entry}'] = {
                        'real': real_dir, 'fake': fake_dir, 'type': 'genimage',
                    }

    return generators


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_generator(model, loader, device):
    """Evaluate on a single generator, returning detailed metrics."""
    model.eval()
    all_probs, all_labels = [], []

    for clip_imgs, dino_imgs, labels in loader:
        clip_imgs = clip_imgs.to(device)
        dino_imgs = dino_imgs.to(device)

        logits = model(clip_imgs, dino_imgs)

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


# ============================================================
# Results display
# ============================================================

def print_results_table(results, scheme):
    """Print formatted results table with per-generator metrics."""
    print(f"\n{'='*95}")
    print(f"  B9: Dual-Backbone Ensemble Results — Scheme {scheme}")
    print(f"{'='*95}")
    print(f"\n{'Generator':<16} {'AP(%)':>8} {'ACC(%)':>8} {'Real Acc':>9} {'Fake Acc':>9} "
          f"{'P(f|real)':>9} {'P(f|fake)':>9} {'Samples':>8}")
    print(f"{'-'*86}")

    genimage_gens = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM', 'BigGAN'}
    diffusion_gens = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM'}
    gan_gens = {'ProGAN', 'BigGAN'}

    all_aps, all_accs = [], []
    gi_aps, gi_accs = [], []
    cnn_aps, cnn_accs = [], []
    diff_aps, gan_aps = [], []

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
            cnn_aps.append(r['ap'])
            cnn_accs.append(r['acc'])
        if gen_name in diffusion_gens:
            diff_aps.append(r['ap'])
        if gen_name in gan_gens:
            gan_aps.append(r['ap'])

    print(f"{'-'*86}")
    if gi_aps:
        print(f"{'GenImage Mean':<16} {np.mean(gi_aps):>8.2f} {np.mean(gi_accs):>8.2f}")
    if cnn_aps:
        print(f"{'CNN_synth Mean':<16} {np.mean(cnn_aps):>8.2f} {np.mean(cnn_accs):>8.2f}")
    if diff_aps:
        print(f"{'Avg Diffusion':<16} {np.mean(diff_aps):>8.2f}")
    if gan_aps:
        print(f"{'Avg GAN':<16} {np.mean(gan_aps):>8.2f}")
    if all_aps:
        print(f"{'Overall Mean':<16} {np.mean(all_aps):>8.2f} {np.mean(all_accs):>8.2f}")
    print()


def print_paper_comparison(results):
    """Print comparison table against authors' baseline and B7d."""
    print(f"\n{'='*100}")
    print(f"  Paper Comparison — 15 Generator Benchmark")
    print(f"{'='*100}")
    print(f"\n{'Generator':<12} {'Authors AP':>10} {'B7d AP':>10} {'B9 AP':>10} "
          f"{'Δ vs Auth':>10} {'Δ vs B7d':>10} "
          f"{'Authors ACC':>11} {'B7d ACC':>10} {'B9 ACC':>10}")
    print(f"{'-'*105}")

    paper_aps_auth, paper_aps_b7d, paper_aps_b9 = [], [], []
    paper_accs_auth, paper_accs_b7d, paper_accs_b9 = [], [], []

    # Map CNN_synth names to paper names for the 15-gen comparison
    cnn_to_paper = {
        'CNN_cyclegan': 'CycleGAN',
        'CNN_biggan': 'BigGAN',
        'CNN_stylegan': 'StyleGAN',
        'CNN_stargan': 'StarGAN',
        'CNN_gaugan': 'GauGAN',
        'CNN_deepfake': 'Deepfake',
        'CNN_san': 'SAN',
    }
    # Build reverse lookup: paper_name -> result key
    paper_to_result = {}
    for result_key in results:
        if result_key in PAPER_15_ORDER:
            paper_to_result[result_key] = result_key
        elif result_key in cnn_to_paper:
            paper_name = cnn_to_paper[result_key]
            if paper_name in PAPER_15_ORDER:
                paper_to_result[paper_name] = result_key

    for gen_name in PAPER_15_ORDER:
        auth = AUTHORS_SCHEME1.get(gen_name, {})
        b7d = B7D_RESULTS.get(gen_name, {})

        result_key = paper_to_result.get(gen_name)
        b9 = results.get(result_key, {}) if result_key else {}

        auth_ap = auth.get('ap', 0)
        auth_acc = auth.get('acc', 0)
        b7d_ap = b7d.get('ap', 0)
        b7d_acc = b7d.get('acc', 0)
        b9_ap = b9.get('ap', 0)
        b9_acc = b9.get('acc', 0)

        delta_auth = b9_ap - auth_ap
        delta_b7d = b9_ap - b7d_ap

        delta_auth_str = f"{delta_auth:+.2f}" if b9_ap > 0 else "—"
        delta_b7d_str = f"{delta_b7d:+.2f}" if b9_ap > 0 else "—"

        b9_ap_str = f"{b9_ap:.2f}" if b9_ap > 0 else "—"
        b9_acc_str = f"{b9_acc:.2f}" if b9_acc > 0 else "—"

        print(f"{gen_name:<12} {auth_ap:>10.2f} {b7d_ap:>10.2f} {b9_ap_str:>10} "
              f"{delta_auth_str:>10} {delta_b7d_str:>10} "
              f"{auth_acc:>11.2f} {b7d_acc:>10.2f} {b9_acc_str:>10}")

        paper_aps_auth.append(auth_ap)
        paper_aps_b7d.append(b7d_ap)
        paper_accs_auth.append(auth_acc)
        paper_accs_b7d.append(b7d_acc)
        if b9_ap > 0:
            paper_aps_b9.append(b9_ap)
            paper_accs_b9.append(b9_acc)

    print(f"{'-'*105}")
    auth_mean_ap = np.mean(paper_aps_auth)
    b7d_mean_ap = np.mean(paper_aps_b7d)
    auth_mean_acc = np.mean(paper_accs_auth)
    b7d_mean_acc = np.mean(paper_accs_b7d)

    if paper_aps_b9:
        b9_mean_ap = np.mean(paper_aps_b9)
        b9_mean_acc = np.mean(paper_accs_b9)
        delta_auth_mean = b9_mean_ap - auth_mean_ap
        delta_b7d_mean = b9_mean_ap - b7d_mean_ap
        print(f"{'15-gen Mean':<12} {auth_mean_ap:>10.2f} {b7d_mean_ap:>10.2f} {b9_mean_ap:>10.2f} "
              f"{delta_auth_mean:>+10.2f} {delta_b7d_mean:>+10.2f} "
              f"{auth_mean_acc:>11.2f} {b7d_mean_acc:>10.2f} {b9_mean_acc:>10.2f}")
    else:
        print(f"{'15-gen Mean':<12} {auth_mean_ap:>10.2f} {b7d_mean_ap:>10.2f} {'—':>10} "
              f"{'—':>10} {'—':>10} "
              f"{auth_mean_acc:>11.2f} {b7d_mean_acc:>10.2f} {'—':>10}")

    print(f"\n  Authors' 15-gen mean: {auth_mean_ap:.2f}% AP, {auth_mean_acc:.2f}% ACC")
    print(f"  B7d 15-gen mean:     {b7d_mean_ap:.2f}% AP, {b7d_mean_acc:.2f}% ACC")
    if paper_aps_b9:
        print(f"  B9 15-gen mean:      {b9_mean_ap:.2f}% AP, {b9_mean_acc:.2f}% ACC")
    print()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Evaluate B9: Dual-Backbone Ensemble')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2])
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max_test', type=int, default=None)
    parser.add_argument('--generators', nargs='+', default=None)
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Results directory (default: ~/CSEN342/PROJECT/results/b9_dual_backbone_scheme{N}/)')
    parser.add_argument('--clip_ckpt', type=str, default=None,
                        help='Path to authors CLIP checkpoint')
    parser.add_argument('--mlp_hidden', type=int, default=256,
                        help='MLP hidden dimension (must match training)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_config = ckpt.get('config', {})

    # Use config from checkpoint if available
    mlp_hidden = ckpt_config.get('mlp_hidden', args.mlp_hidden)

    print(f"Model config:")
    print(f"  Architecture: Dual-Backbone Ensemble (CLIP + DINOv3)")
    print(f"  CLIP: ViT-L/14 → 768-d CLS token")
    print(f"  DINOv3: ViT-L/14-reg → 1024-d patch_mean")
    print(f"  MLP hidden: {mlp_hidden}")
    print(f"  Epoch: {ckpt.get('epoch', '?')}")
    print(f"  Best val AP: {ckpt.get('best_val_ap', '?')}")

    # Build model
    print(f"\nBuilding Dual-Backbone Ensemble...")
    model = DualBackboneEnsemble(
        clip_ckpt_path=args.clip_ckpt,
        dino_model_name='facebook/dinov3-vitl16-pretrain-lvd1689m',
        mlp_hidden=mlp_hidden,
    ).to(device)

    # Load MLP head weights
    model_dict = model.state_dict()
    loaded = 0
    for k, v in ckpt['model_state_dict'].items():
        if k in model_dict:
            model_dict[k] = v
            loaded += 1
    model.load_state_dict(model_dict)
    print(f"  Loaded {loaded} parameter tensors from checkpoint")
    print(f"  Trainable params: {model.count_trainable_params():,}")
    model.eval()

    # Get test generators
    generators = get_scheme1_generators() if args.scheme == 1 else get_scheme2_generators()

    if args.generators:
        generators = {k: v for k, v in generators.items() if k in args.generators}
        if not generators:
            print(f"ERROR: None of {args.generators} found")
            sys.exit(1)

    results = {}

    for gen_name, gen_info in generators.items():
        print(f"\nEvaluating: {gen_name}")
        try:
            if gen_info['type'] == 'genimage':
                dataset = DualNormTestDataset(
                    gen_info['real'], gen_info['fake'],
                    max_samples=args.max_test
                )
            elif gen_info['type'] == 'forensynths':
                dataset = ForenSynthTestDataset(
                    gen_info['root'],
                    max_samples=args.max_test
                )
            elif gen_info['type'] == 'nested':
                dataset = NestedTestDataset(
                    gen_info['root'],
                    max_samples=args.max_test
                )

            if len(dataset) == 0:
                print(f"  SKIPPED: no samples found")
                continue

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

    # Print summary tables
    print_results_table(results, args.scheme)
    print_paper_comparison(results)

    # Compute aggregate metrics
    valid_results = {k: v for k, v in results.items() if 'ap' in v}
    gi_names = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM', 'BigGAN'}
    cnn_names = {k for k in valid_results if k.startswith('CNN_')}

    gi_results = {k: v for k, v in valid_results.items() if k in gi_names}
    cnn_results = {k: v for k, v in valid_results.items() if k in cnn_names}

    # Output directory
    if args.output_dir is None:
        args.output_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/results/b9_dual_backbone_scheme{args.scheme}'
        )
    os.makedirs(args.output_dir, exist_ok=True)

    # Save full results JSON
    output_json = os.path.join(args.output_dir, 'eval_scheme1_results.json')
    with open(output_json, 'w') as f:
        json.dump({
            'scheme': args.scheme,
            'model': 'dual_backbone_ensemble_b9',
            'architecture': 'CLIP_ViT-L/14 (768-d) + DINOv3_ViT-L/14 (1024-d) → MLP(256) → 1',
            'checkpoint': args.checkpoint,
            'config': ckpt_config,
            'results': results,
            'mean_ap': float(np.mean([r['ap'] for r in valid_results.values()])) if valid_results else 0,
            'mean_acc': float(np.mean([r['acc'] for r in valid_results.values()])) if valid_results else 0,
            'genimage_mean_ap': float(np.mean([r['ap'] for r in gi_results.values()])) if gi_results else 0,
            'genimage_mean_acc': float(np.mean([r['acc'] for r in gi_results.values()])) if gi_results else 0,
            'cnn_synth_mean_ap': float(np.mean([r['ap'] for r in cnn_results.values()])) if cnn_results else 0,
            'cnn_synth_mean_acc': float(np.mean([r['acc'] for r in cnn_results.values()])) if cnn_results else 0,
        }, f, indent=2)
    print(f"Results saved to: {output_json}")

    # Save AP summary
    ap_file = os.path.join(args.output_dir, 'eval_scheme1_ap.txt')
    with open(ap_file, 'w') as f:
        for gen_name, r in results.items():
            if 'ap' in r:
                f.write(f"{gen_name}\t{r['ap']:.2f}\n")
        if valid_results:
            f.write(f"Mean\t{np.mean([r['ap'] for r in valid_results.values()]):.2f}\n")

    # Save ACC summary
    acc_file = os.path.join(args.output_dir, 'eval_scheme1_acc.txt')
    with open(acc_file, 'w') as f:
        for gen_name, r in results.items():
            if 'acc' in r:
                f.write(f"{gen_name}\t{r['acc']:.2f}\n")
        if valid_results:
            f.write(f"Mean\t{np.mean([r['acc'] for r in valid_results.values()]):.2f}\n")

    print(f"AP summary: {ap_file}")
    print(f"ACC summary: {acc_file}")


if __name__ == '__main__':
    main()