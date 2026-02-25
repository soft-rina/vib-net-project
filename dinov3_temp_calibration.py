"""
Temperature Calibration for B7d (DINOv3 MLP Head).

B7d achieves 95.76% GenImage Mean AP (beats authors' 95.20%) but only 83.29%
GenImage Mean ACC vs authors' 85.83%. The model's decision boundary is
miscalibrated: mean P(fake|real) ≈ 0.015, so the 0.5 threshold misclassifies
many fakes as real.

This script:
  1. Loads the B7d checkpoint
  2. Collects raw logits on the SD v1.4 validation set (calibration data)
  3. Fits temperature T via scipy (minimize NLL)
  4. Finds optimal decision threshold via grid search on calibration set
  5. Re-evaluates on ALL 15 Scheme 1 generators (matching authors' Tables 1 & 2)
  6. Prints comparison table: original vs temp-scaled vs optimal-threshold
  7. Saves results JSON

Temperature scaling is post-hoc — no retraining needed. It preserves AP exactly
(sigmoid is monotonic, rankings unchanged) and only affects ACC via recalibration.

The 15 generators (matching authors' paper Tables 1 & 2):
  Diffusion (7, from GenImage): SDV1.4, SDV1.5, ADM, GLIDE, Midjourney, Wukong, VQDM
  GANs (6): ProGAN (ForenSynth), CycleGAN, BigGAN, StyleGAN, StarGAN, GauGAN (CNN_synth)
  Others (2): Deepfake, SAN (CNN_synth)

Usage:
  python temperature_calibration.py
  python temperature_calibration.py --batch_size 128 --workers 4
  python temperature_calibration.py --max_test 2000  # quick test
"""

import os
import sys
import json
import argparse
import time
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score, accuracy_score
from scipy.optimize import minimize_scalar

# Import model factory from existing codebase
sys.path.insert(0, os.path.expanduser('~/CSEN342/PROJECT/VIBAIGCDetect'))
from dinov3_linear_probe import build_model


# ============================================================
# Config
# ============================================================

CHECKPOINT_PATH = os.path.expanduser(
    '~/CSEN342/PROJECT/checkpoints/dinov3_mlp_patch_mean_scheme1/best.pt'
)

DINOV2_MEAN = [0.485, 0.456, 0.406]
DINOV2_STD  = [0.229, 0.224, 0.225]

# Authors' Scheme 1 paper numbers (Tables 1 & 2) for comparison
AUTHORS_SCHEME1 = {
    'SDV1.4':    {'ap': 100.00, 'acc': 99.55},
    'SDV1.5':    {'ap':  99.97, 'acc': 99.20},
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


# ============================================================
# Datasets (same as eval_dinov3_linear_probe.py)
# ============================================================

class TestDataset(Dataset):
    """Load real/fake images from separate directories. Supports nested subdirs."""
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
    """ForenSynths val split (0_real/1_fake structure, nested categories)."""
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

        # Val split (same seed as training for reproducibility)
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
        transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
    ])


# ============================================================
# 15 Scheme 1 generators (matching authors' Tables 1 & 2)
# ============================================================

def get_scheme1_15_generators():
    """
    Return exactly the 15 generators from the authors' paper Tables 1 & 2.

    Diffusion (7) — from GenImage:
      SDV1.4, SDV1.5, ADM, GLIDE, Midjourney, Wukong, VQDM
    GANs (6) — from CNN_synth_testset / ForenSynth:
      ProGAN, CycleGAN, BigGAN, StyleGAN, StarGAN, GauGAN
    Others (2) — from CNN_synth_testset:
      Deepfake, SAN

    Note: CycleGAN, StyleGAN, and ProGAN have nested category subdirectories.
    TestDataset._scan_dir uses os.walk, so nested dirs are handled automatically.
    """
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    cs = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')

    generators = {
        # --- Diffusion Models (7) — GenImage ---
        'SDV1.4': {
            'real': f'{gi}/stable_diffusion_v_1_4/val/nature',
            'fake': f'{gi}/stable_diffusion_v_1_4/val/ai',
            'type': 'genimage',
        },
        'SDV1.5': {
            'real': f'{gi}/stable_diffusion_v_1_5/val/nature',
            'fake': f'{gi}/stable_diffusion_v_1_5/val/ai',
            'type': 'genimage',
        },
        'ADM': {
            'real': f'{gi}/ADM/val/nature',
            'fake': f'{gi}/ADM/val/ai',
            'type': 'genimage',
        },
        'GLIDE': {
            'real': f'{gi}/glide/val/nature',
            'fake': f'{gi}/glide/val/ai',
            'type': 'genimage',
        },
        'Midjourney': {
            'real': f'{gi}/Midjourney/val/nature',
            'fake': f'{gi}/Midjourney/val/ai',
            'type': 'genimage',
        },
        'Wukong': {
            'real': f'{gi}/wukong/val/nature',
            'fake': f'{gi}/wukong/val/ai',
            'type': 'genimage',
        },
        'VQDM': {
            'real': f'{gi}/VQDM/val/nature',
            'fake': f'{gi}/VQDM/val/ai',
            'type': 'genimage',
        },

        # --- GANs (6) — CNN_synth_testset / ForenSynth ---
        'ProGAN': {
            'root': fs,
            'type': 'forensynths',
        },
        'CycleGAN': {
            'real': f'{cs}/cyclegan/0_real',
            'fake': f'{cs}/cyclegan/1_fake',
            'type': 'genimage',  # os.walk handles nested categories
        },
        'BigGAN': {
            'real': f'{cs}/biggan/0_real',
            'fake': f'{cs}/biggan/1_fake',
            'type': 'genimage',
        },
        'StyleGAN': {
            'real': f'{cs}/stylegan/0_real',
            'fake': f'{cs}/stylegan/1_fake',
            'type': 'genimage',  # os.walk handles nested categories
        },
        'StarGAN': {
            'real': f'{cs}/stargan/0_real',
            'fake': f'{cs}/stargan/1_fake',
            'type': 'genimage',
        },
        'GauGAN': {
            'real': f'{cs}/gaugan/0_real',
            'fake': f'{cs}/gaugan/1_fake',
            'type': 'genimage',
        },

        # --- Others (2) — CNN_synth_testset ---
        'Deepfake': {
            'real': f'{cs}/deepfake/0_real',
            'fake': f'{cs}/deepfake/1_fake',
            'type': 'genimage',
        },
        'SAN': {
            'real': f'{cs}/san/0_real',
            'fake': f'{cs}/san/1_fake',
            'type': 'genimage',
        },
    }

    return generators


# ============================================================
# Logit collection (raw logits, not probabilities)
# ============================================================

@torch.no_grad()
def collect_logits(model, loader, device):
    """Run inference and collect raw logits + labels."""
    model.eval()
    all_logits, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)  # MLP returns logits only [B, 1]
        all_logits.append(logits.squeeze(-1).cpu())
        all_labels.append(labels)

    all_logits = torch.cat(all_logits)   # [N]
    all_labels = torch.cat(all_labels)   # [N]
    return all_logits, all_labels


# ============================================================
# Temperature calibration
# ============================================================

def fit_temperature(logits, labels):
    """
    Fit temperature T by minimizing NLL on calibration data.

    calibrated_logit = raw_logit / T
    calibrated_prob  = sigmoid(calibrated_logit)

    T > 1: softens predictions (toward 0.5) — overconfident model
    T < 1: sharpens predictions — underconfident model
    """
    logits_t = logits.float()
    labels_t = labels.float()

    def nll_with_temp(T):
        scaled = logits_t / T
        probs = torch.sigmoid(scaled)
        probs = torch.clamp(probs, 1e-7, 1 - 1e-7)
        nll = -torch.mean(
            labels_t * torch.log(probs) + (1 - labels_t) * torch.log(1 - probs)
        )
        return nll.item()

    result = minimize_scalar(
        nll_with_temp, bounds=(0.01, 10.0), method='bounded'
    )
    optimal_T = result.x
    final_nll = result.fun

    print(f"\n  Temperature fitting:")
    print(f"    Optimal T = {optimal_T:.6f}")
    print(f"    Final NLL = {final_nll:.6f}")
    print(f"    T {'> 1 (softening)' if optimal_T > 1 else '< 1 (sharpening)'}")

    return optimal_T


def find_optimal_threshold(logits, labels, use_temperature=False, T=1.0):
    """
    Grid search for the threshold that maximizes accuracy on calibration data.

    Args:
        logits: raw logits
        labels: ground truth (0=real, 1=fake)
        use_temperature: if True, apply temperature scaling before threshold search
        T: temperature value
    """
    if use_temperature:
        probs = torch.sigmoid(logits / T).numpy()
    else:
        probs = torch.sigmoid(logits).numpy()
    labels_np = labels.numpy()

    best_thresh, best_acc = 0.5, 0.0
    for thresh in np.arange(0.001, 0.999, 0.001):
        preds = (probs >= thresh).astype(int)
        acc = (preds == labels_np).mean()
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    print(f"\n  Optimal threshold search (temp_scaled={use_temperature}, T={T:.4f}):")
    print(f"    Best threshold = {best_thresh:.4f}")
    print(f"    Calibration ACC = {best_acc * 100:.2f}%")

    return best_thresh


# ============================================================
# Metrics computation (supports multiple threshold/temperature combos)
# ============================================================

def compute_metrics(logits, labels, threshold=0.5, T=1.0):
    """
    Compute AP, ACC, real_acc, fake_acc, mean_prob_real, mean_prob_fake.

    AP uses raw probabilities (temperature doesn't change AP since sigmoid
    is monotonic and AP is rank-based).
    ACC uses the specified threshold on (optionally temperature-scaled) probs.
    """
    logits_np = logits.numpy()
    labels_np = labels.numpy()

    # Probabilities for AP (always use raw — AP is rank-invariant)
    raw_probs = 1.0 / (1.0 + np.exp(-logits_np))  # sigmoid

    # Probabilities for ACC (temperature-scaled)
    scaled_logits = logits_np / T
    scaled_probs = 1.0 / (1.0 + np.exp(-scaled_logits))

    # AP (threshold-independent, rank-based)
    try:
        ap = average_precision_score(labels_np, raw_probs) * 100
    except ValueError:
        ap = 0.0

    # ACC with specified threshold on scaled probs
    preds = (scaled_probs >= threshold).astype(int)
    acc = accuracy_score(labels_np, preds) * 100

    # Per-class accuracy
    real_mask = labels_np == 0
    fake_mask = labels_np == 1
    real_acc = accuracy_score(labels_np[real_mask], preds[real_mask]) * 100 if real_mask.any() else 0.0
    fake_acc = accuracy_score(labels_np[fake_mask], preds[fake_mask]) * 100 if fake_mask.any() else 0.0

    # Mean probabilities (on scaled probs for interpretability)
    mean_prob_real = float(scaled_probs[real_mask].mean()) if real_mask.any() else 0.0
    mean_prob_fake = float(scaled_probs[fake_mask].mean()) if fake_mask.any() else 0.0

    return {
        'ap': ap,
        'acc': acc,
        'real_acc': real_acc,
        'fake_acc': fake_acc,
        'n_samples': len(labels_np),
        'n_real': int(real_mask.sum()),
        'n_fake': int(fake_mask.sum()),
        'mean_prob_real': mean_prob_real,
        'mean_prob_fake': mean_prob_fake,
    }


# ============================================================
# Printing
# ============================================================

def print_calibration_comparison(all_results, optimal_T, optimal_thresh, optimal_thresh_temped):
    """Print side-by-side comparison: original vs temp-scaled vs optimal-threshold."""

    # Define generator order matching authors' tables
    gen_order = [
        'SDV1.4', 'SDV1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM',
        'ProGAN', 'CycleGAN', 'BigGAN', 'StyleGAN', 'StarGAN', 'GauGAN',
        'Deepfake', 'SAN',
    ]

    # ── AP comparison table ──
    print(f"\n{'='*100}")
    print(f"  B7d Temperature Calibration Results — AP (%) [unchanged by calibration]")
    print(f"{'='*100}")
    print(f"\n{'Generator':<12} {'Authors':>9} {'B7d':>9} {'Δ':>7}")
    print(f"{'-'*40}")

    author_aps, b7d_aps = [], []
    for gen in gen_order:
        if gen not in all_results:
            print(f"{gen:<12} {'—':>9} {'MISSING':>9}")
            continue
        r = all_results[gen]
        if 'error' in r['original']:
            print(f"{gen:<12} {'—':>9} {'ERROR':>9}")
            continue

        a_ap = AUTHORS_SCHEME1[gen]['ap']
        b_ap = r['original']['ap']
        delta = b_ap - a_ap
        print(f"{gen:<12} {a_ap:>9.2f} {b_ap:>9.2f} {delta:>+7.2f}")
        author_aps.append(a_ap)
        b7d_aps.append(b_ap)

    if author_aps:
        print(f"{'-'*40}")
        d = np.mean(b7d_aps) - np.mean(author_aps)
        print(f"{'Mean':<12} {np.mean(author_aps):>9.2f} {np.mean(b7d_aps):>9.2f} {d:>+7.2f}")

    # ── ACC comparison table ──
    print(f"\n{'='*100}")
    print(f"  B7d Temperature Calibration Results — ACC (%)")
    print(f"  T = {optimal_T:.4f} | Optimal thresh = {optimal_thresh:.4f} | "
          f"Optimal thresh (temped) = {optimal_thresh_temped:.4f}")
    print(f"{'='*100}")
    print(f"\n{'Generator':<12} {'Authors':>9} {'Orig':>9} {'TempScl':>9} "
          f"{'OptThr':>9} {'T+Thr':>9} {'Best Δ':>8}")
    print(f"  {'':12} {'':>9} {'(t=0.5)':>9} {'(T,t=0.5)':>9} "
          f"{'(t=opt)':>9} {'(T,t=opt)':>9}")
    print(f"{'-'*70}")

    author_accs = []
    orig_accs, temp_accs, thresh_accs, both_accs = [], [], [], []

    for gen in gen_order:
        if gen not in all_results:
            print(f"{gen:<12} {'—':>9} {'MISSING':>9}")
            continue
        r = all_results[gen]
        if 'error' in r['original']:
            print(f"{gen:<12} {'—':>9} {'ERROR':>9}")
            continue

        a_acc = AUTHORS_SCHEME1[gen]['acc']
        o_acc = r['original']['acc']
        t_acc = r['temp_scaled']['acc']
        th_acc = r['optimal_threshold']['acc']
        b_acc = r['temp_and_threshold']['acc']

        # Best improvement over original
        best = max(t_acc, th_acc, b_acc)
        delta = best - o_acc

        print(f"{gen:<12} {a_acc:>9.2f} {o_acc:>9.2f} {t_acc:>9.2f} "
              f"{th_acc:>9.2f} {b_acc:>9.2f} {delta:>+8.2f}")

        author_accs.append(a_acc)
        orig_accs.append(o_acc)
        temp_accs.append(t_acc)
        thresh_accs.append(th_acc)
        both_accs.append(b_acc)

    if orig_accs:
        print(f"{'-'*70}")
        print(f"{'Mean':<12} {np.mean(author_accs):>9.2f} {np.mean(orig_accs):>9.2f} "
              f"{np.mean(temp_accs):>9.2f} {np.mean(thresh_accs):>9.2f} "
              f"{np.mean(both_accs):>9.2f} "
              f"{np.mean(both_accs) - np.mean(orig_accs):>+8.2f}")

    # ── Fake accuracy comparison ──
    print(f"\n{'='*100}")
    print(f"  B7d Fake Accuracy (%) — Key Recovery Metric")
    print(f"{'='*100}")
    print(f"\n{'Generator':<12} {'Orig':>9} {'TempScl':>9} {'OptThr':>9} {'T+Thr':>9} {'Δ best':>8}")
    print(f"{'-'*58}")

    orig_fakes, best_fakes = [], []
    for gen in gen_order:
        if gen not in all_results:
            continue
        r = all_results[gen]
        if 'error' in r['original']:
            continue

        o_f = r['original']['fake_acc']
        t_f = r['temp_scaled']['fake_acc']
        th_f = r['optimal_threshold']['fake_acc']
        b_f = r['temp_and_threshold']['fake_acc']
        best = max(t_f, th_f, b_f)
        delta = best - o_f

        print(f"{gen:<12} {o_f:>9.2f} {t_f:>9.2f} {th_f:>9.2f} {b_f:>9.2f} {delta:>+8.2f}")
        orig_fakes.append(o_f)
        best_fakes.append(best)

    if orig_fakes:
        print(f"{'-'*58}")
        print(f"{'Mean':<12} {np.mean(orig_fakes):>9.2f} {'':>9} {'':>9} "
              f"{np.mean(best_fakes):>9.2f} {np.mean(best_fakes) - np.mean(orig_fakes):>+8.2f}")

    print()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Temperature calibration for B7d (DINOv3 MLP Head)'
    )
    parser.add_argument('--checkpoint', type=str, default=CHECKPOINT_PATH,
                        help='Path to B7d checkpoint')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max_test', type=int, default=None,
                        help='Max samples per generator (for quick testing)')
    parser.add_argument('--output_dir', type=str,
                        default=os.path.expanduser(
                            '~/CSEN342/PROJECT/results/b7d_temperature_calibration'
                        ))
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    start_time = time.time()

    # ── Step 0: Verify paths ──
    print("\n" + "=" * 60)
    print("  Step 0: Verify dataset paths")
    print("=" * 60)

    home = os.path.expanduser('~')
    cs_dir = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')
    if os.path.exists(cs_dir):
        entries = sorted(os.listdir(cs_dir))
        print(f"  CNN_synth_testset contents: {entries}")
        for needed in ['cyclegan', 'stylegan', 'biggan', 'stargan', 'gaugan', 'deepfake', 'san']:
            path = os.path.join(cs_dir, needed)
            if os.path.isdir(path):
                # Check if flat or nested
                subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
                print(f"    ✓ {needed}/ — subdirs: {subdirs[:6]}{'...' if len(subdirs) > 6 else ''}")
            else:
                print(f"    ✗ {needed}/ — NOT FOUND")
    else:
        print(f"  WARNING: {cs_dir} does not exist!")

    fs_dir = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
    print(f"  ForenSynth exists: {os.path.isdir(fs_dir)}")

    # ── Step 1: Load model ──
    print("\n" + "=" * 60)
    print("  Step 1: Load B7d model")
    print("=" * 60)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_config = ckpt.get('config', {})

    model_type = ckpt_config.get('model_type', 'mlp')
    pool_mode = ckpt_config.get('pool_mode', 'patch_mean')
    mlp_hidden = ckpt_config.get('mlp_hidden', 128)

    print(f"  Model type: {model_type}")
    print(f"  Pool mode: {pool_mode}")
    print(f"  MLP hidden: {mlp_hidden}")

    model = build_model(
        model_type=model_type,
        pool_mode=pool_mode,
        model_name='dinov2_vitl14_reg',
        mlp_hidden=mlp_hidden,
    ).to(device)

    # Load checkpoint weights (trainable only — backbone excluded)
    model_dict = model.state_dict()
    loaded = 0
    for k, v in ckpt['model_state_dict'].items():
        if k in model_dict:
            model_dict[k] = v
            loaded += 1
    model.load_state_dict(model_dict)
    model.eval()

    print(f"  Loaded {loaded} parameter tensors from epoch {ckpt.get('epoch', '?')}")
    print(f"  Trainable params: {model.count_trainable_params():,}")

    transform = get_test_transform()

    # ── Step 2: Collect logits on SD v1.4 val set (calibration data) ──
    print("\n" + "=" * 60)
    print("  Step 2: Collect calibration logits (SD v1.4 val)")
    print("=" * 60)

    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    cal_real = os.path.join(gi, 'stable_diffusion_v_1_4/val/nature')
    cal_fake = os.path.join(gi, 'stable_diffusion_v_1_4/val/ai')

    cal_dataset = TestDataset(cal_real, cal_fake, transform=transform)
    cal_loader = DataLoader(
        cal_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    cal_logits, cal_labels = collect_logits(model, cal_loader, device)
    cal_probs = torch.sigmoid(cal_logits)

    print(f"\n  Calibration set stats:")
    real_mask = cal_labels == 0
    fake_mask = cal_labels == 1
    print(f"    N = {len(cal_labels)} ({real_mask.sum()} real, {fake_mask.sum()} fake)")
    print(f"    Mean logit (real):  {cal_logits[real_mask].mean():.4f}")
    print(f"    Mean logit (fake):  {cal_logits[fake_mask].mean():.4f}")
    print(f"    Mean P(fake|real):  {cal_probs[real_mask].mean():.6f}")
    print(f"    Mean P(fake|fake):  {cal_probs[fake_mask].mean():.6f}")
    print(f"    Std logit (real):   {cal_logits[real_mask].std():.4f}")
    print(f"    Std logit (fake):   {cal_logits[fake_mask].std():.4f}")

    # ── Step 3: Fit temperature T ──
    print("\n" + "=" * 60)
    print("  Step 3: Fit temperature T (minimize NLL)")
    print("=" * 60)

    optimal_T = fit_temperature(cal_logits, cal_labels)

    # Show effect on calibration set
    cal_probs_temped = torch.sigmoid(cal_logits / optimal_T)
    print(f"\n  After temperature scaling (T={optimal_T:.4f}):")
    print(f"    Mean P(fake|real):  {cal_probs_temped[real_mask].mean():.6f} "
          f"(was {cal_probs[real_mask].mean():.6f})")
    print(f"    Mean P(fake|fake):  {cal_probs_temped[fake_mask].mean():.6f} "
          f"(was {cal_probs[fake_mask].mean():.6f})")

    # ── Step 4: Find optimal thresholds ──
    print("\n" + "=" * 60)
    print("  Step 4: Find optimal thresholds")
    print("=" * 60)

    # Threshold on raw probs
    optimal_thresh = find_optimal_threshold(
        cal_logits, cal_labels, use_temperature=False
    )
    # Threshold on temperature-scaled probs
    optimal_thresh_temped = find_optimal_threshold(
        cal_logits, cal_labels, use_temperature=True, T=optimal_T
    )

    # ── Step 5: Evaluate all 15 generators ──
    print("\n" + "=" * 60)
    print("  Step 5: Evaluate all 15 Scheme 1 generators")
    print("=" * 60)

    generators = get_scheme1_15_generators()
    all_results = {}

    for gen_name, gen_info in generators.items():
        print(f"\n  Evaluating: {gen_name}")
        try:
            if gen_info['type'] == 'genimage':
                dataset = TestDataset(
                    gen_info['real'], gen_info['fake'],
                    transform=transform, max_samples=args.max_test,
                )
            elif gen_info['type'] == 'forensynths':
                dataset = ForenSynthTestDataset(
                    gen_info['root'], transform=transform,
                    max_samples=args.max_test,
                )

            if len(dataset) == 0:
                print(f"    SKIPPED: no samples found")
                all_results[gen_name] = {'error': 'no samples found'}
                continue

            loader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=True,
            )

            # Collect logits once, compute metrics multiple ways
            logits, labels = collect_logits(model, loader, device)

            # (a) Original: sigmoid(logit), threshold=0.5
            original = compute_metrics(logits, labels, threshold=0.5, T=1.0)

            # (b) Temperature-scaled: sigmoid(logit/T), threshold=0.5
            temp_scaled = compute_metrics(logits, labels, threshold=0.5, T=optimal_T)

            # (c) Optimal threshold: sigmoid(logit), threshold=best_thresh
            opt_thresh = compute_metrics(logits, labels, threshold=optimal_thresh, T=1.0)

            # (d) Both: sigmoid(logit/T), threshold=best_thresh_temped
            temp_and_thresh = compute_metrics(
                logits, labels, threshold=optimal_thresh_temped, T=optimal_T
            )

            all_results[gen_name] = {
                'original': original,
                'temp_scaled': temp_scaled,
                'optimal_threshold': opt_thresh,
                'temp_and_threshold': temp_and_thresh,
            }

            print(f"    AP: {original['ap']:.2f}%")
            print(f"    ACC: {original['acc']:.2f}% → "
                  f"temp={temp_scaled['acc']:.2f}% | "
                  f"thresh={opt_thresh['acc']:.2f}% | "
                  f"both={temp_and_thresh['acc']:.2f}%")

        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback; traceback.print_exc()
            all_results[gen_name] = {
                'original': {'error': str(e)},
                'temp_scaled': {'error': str(e)},
                'optimal_threshold': {'error': str(e)},
                'temp_and_threshold': {'error': str(e)},
            }

    # ── Step 6: Print comparison tables ──
    print("\n" + "=" * 60)
    print("  Step 6: Comparison Tables")
    print("=" * 60)

    print_calibration_comparison(
        all_results, optimal_T, optimal_thresh, optimal_thresh_temped
    )

    # ── Step 7: Save results ──
    print("=" * 60)
    print("  Step 7: Save results")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect valid results for aggregation
    valid_gens = [g for g in all_results if 'error' not in all_results[g].get('original', {})]

    results_json = {
        'timestamp': datetime.now().isoformat(),
        'model': 'B7d DINOv3 MLP (patch_mean, hidden=128)',
        'checkpoint': args.checkpoint,
        'calibration': {
            'temperature': optimal_T,
            'optimal_threshold_raw': optimal_thresh,
            'optimal_threshold_temped': optimal_thresh_temped,
            'calibration_set': 'SD v1.4 val',
            'calibration_samples': len(cal_labels),
        },
        'per_generator': {},
        'summary': {},
    }

    # Per-generator results
    for gen_name, r in all_results.items():
        results_json['per_generator'][gen_name] = r

    # Summary stats
    if valid_gens:
        for method in ['original', 'temp_scaled', 'optimal_threshold', 'temp_and_threshold']:
            aps = [all_results[g][method]['ap'] for g in valid_gens]
            accs = [all_results[g][method]['acc'] for g in valid_gens]
            results_json['summary'][method] = {
                'mean_ap': float(np.mean(aps)),
                'mean_acc': float(np.mean(accs)),
                'n_generators': len(valid_gens),
            }

    results_json['summary']['authors'] = {
        'mean_ap': float(np.mean([v['ap'] for v in AUTHORS_SCHEME1.values()])),
        'mean_acc': float(np.mean([v['acc'] for v in AUTHORS_SCHEME1.values()])),
    }

    # Save JSON
    json_path = os.path.join(args.output_dir, 'calibration_results.json')
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"  Results JSON: {json_path}")

    # Save comparison text
    txt_path = os.path.join(args.output_dir, 'comparison_table.txt')
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"B7d Temperature Calibration Results")
        print(f"Generated: {datetime.now().isoformat()}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Temperature: {optimal_T:.6f}")
        print(f"Optimal threshold (raw): {optimal_thresh:.4f}")
        print(f"Optimal threshold (temped): {optimal_thresh_temped:.4f}")
        print()
        print_calibration_comparison(
            all_results, optimal_T, optimal_thresh, optimal_thresh_temped
        )

    with open(txt_path, 'w') as f:
        f.write(buf.getvalue())
    print(f"  Comparison table: {txt_path}")

    elapsed = time.time() - start_time
    print(f"\n  Done in {elapsed / 60:.1f} minutes.")

    # Final headline numbers
    if valid_gens:
        orig_mean_acc = np.mean([all_results[g]['original']['acc'] for g in valid_gens])
        best_mean_acc = np.mean([all_results[g]['temp_and_threshold']['acc'] for g in valid_gens])
        orig_mean_ap = np.mean([all_results[g]['original']['ap'] for g in valid_gens])
        auth_mean_acc = np.mean([AUTHORS_SCHEME1[g]['acc'] for g in valid_gens
                                 if g in AUTHORS_SCHEME1])
        auth_mean_ap = np.mean([AUTHORS_SCHEME1[g]['ap'] for g in valid_gens
                                if g in AUTHORS_SCHEME1])
        print(f"\n  ┌─────────────────────────────────────────────┐")
        print(f"  │  HEADLINE (15-gen Scheme 1)                 │")
        print(f"  │  B7d AP:    {orig_mean_ap:6.2f}%  (authors: {auth_mean_ap:.2f}%)  │")
        print(f"  │  B7d ACC:   {orig_mean_acc:6.2f}% → {best_mean_acc:.2f}%           │")
        print(f"  │  Authors:   {auth_mean_acc:6.2f}%                       │")
        print(f"  └─────────────────────────────────────────────┘")


if __name__ == '__main__':
    main()