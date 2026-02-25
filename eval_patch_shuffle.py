"""
Cross-generator evaluation for Patch-Shuffle Classifier.

Evaluates on the same test sets as baseline:
  - GenImage: SD v1.4, SD v1.5, ADM, GLIDE, Midjourney, Wukong, VQDM, BigGAN
  - CNN_synth_testset: ProGAN, CycleGAN, BigGAN, StyleGAN, StarGAN, GauGAN,
                       Deepfake, SAN, CRN, IMLE, StyleGAN2

Usage:
  # Evaluate plain shuffle (MLP head)
  python eval_patch_shuffle.py \
    --ckpt ~/CSEN342/PROJECT/checkpoints/patch_shuffle_scheme1_mlp/best.pt \
    --variant shuffle

  # Evaluate shuffle + VIB
  python eval_patch_shuffle.py \
    --ckpt ~/CSEN342/PROJECT/checkpoints/patch_shuffle_vib_scheme1/best.pt \
    --variant shuffle_vib
"""

import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score, accuracy_score

from patch_shuffle import PatchShuffleClassifier, PatchShuffleVIB

# Add authors' repo for CLIP build_model
sys.path.insert(0, os.path.expanduser('~/CSEN342/PROJECT/VIBAIGCDetect'))
from models.clip.model import build_model


# ============================================================
# Dataset
# ============================================================

class EvalDataset(Dataset):
    """Simple real/fake evaluation dataset."""

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, real_dir, fake_dir, transform=None, max_samples=None):
        self.transform = transform

        real_files = self._scan_dir(real_dir)
        fake_files = self._scan_dir(fake_dir)

        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples)

        real_files = real_files[:min_len]
        fake_files = fake_files[:min_len]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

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
        try:
            img = Image.open(self.files[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, self.labels[idx]
        except Exception as e:
            print(f"Error loading {self.files[idx]}: {e}")
            return torch.zeros(3, 224, 224), self.labels[idx]


class Wang2020Dataset(Dataset):
    """Dataset for multi-category dirs (ProGAN, CycleGAN, StyleGAN).
    
    Recursively scans for 0_real/ and 1_fake/ subdirectories.
    """

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root, transform=None, max_samples=None):
        self.transform = transform

        real_files = []
        fake_files = []
        for dirpath, _, filenames in os.walk(root):
            for f in sorted(filenames):
                full = os.path.join(dirpath, f)
                if Path(f).suffix.lower() in self.EXTENSIONS:
                    if '/0_real/' in full:
                        real_files.append(full)
                    elif '/1_fake/' in full:
                        fake_files.append(full)

        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples)

        real_files = real_files[:min_len]
        fake_files = fake_files[:min_len]

        self.files = real_files + fake_files
        self.labels = [0] * len(real_files) + [1] * len(fake_files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.files[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, self.labels[idx]
        except Exception:
            return torch.zeros(3, 224, 224), self.labels[idx]


# ============================================================
# Test set definitions
# ============================================================

def get_test_sets():
    """Define all test sets matching the paper's evaluation."""
    home = os.path.expanduser('~')
    gi_base = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    cnn_base = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')
    fs_base = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')

    test_sets = {}

    # ---- GenImage generators (val splits) ----
    genimage_generators = [
        'stable_diffusion_v_1_4', 'stable_diffusion_v_1_5',
        'ADM', 'glide', 'Midjourney', 'wukong', 'VQDM', 'BigGAN'
    ]

    for gen in genimage_generators:
        real_dir = os.path.join(gi_base, gen, 'val', 'nature')
        fake_dir = os.path.join(gi_base, gen, 'val', 'ai')
        if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
            test_sets[gen] = {
                'real': real_dir, 'fake': fake_dir, 'mode': 'flat'
            }
        else:
            print(f"  Warning: {gen} not found at {real_dir}")

    # ---- CNN_synth_testset: flat models (single 0_real / 1_fake) ----
    flat_models = ['biggan', 'stargan', 'gaugan', 'deepfake', 'san', 'crn', 'imle']
    for model_name in flat_models:
        real_dir = os.path.join(cnn_base, model_name, '0_real')
        fake_dir = os.path.join(cnn_base, model_name, '1_fake')
        if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
            test_sets[f'CNN_{model_name}'] = {
                'real': real_dir, 'fake': fake_dir, 'mode': 'flat'
            }
        else:
            print(f"  Warning: CNN_{model_name} not found")

    # ---- CNN_synth_testset: multi-category models ----
    multi_models = ['progan', 'cyclegan', 'stylegan', 'stylegan2']
    for model_name in multi_models:
        root = os.path.join(cnn_base, model_name)
        if os.path.isdir(root):
            test_sets[f'CNN_{model_name}'] = {
                'root': root, 'mode': 'wang2020'
            }
        else:
            print(f"  Warning: CNN_{model_name} not found")

    # ---- ForenSynths (ProGAN training data, for reference) ----
    if os.path.isdir(fs_base):
        test_sets['ForenSynths_ProGAN'] = {
            'root': fs_base, 'mode': 'wang2020'
        }

    return test_sets


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_dataset(model, dataset_name, dataset_info, transform, device,
                     variant, batch_size=32, max_samples=5000):
    """Evaluate model on a single test set."""

    if dataset_info['mode'] == 'wang2020':
        dataset = Wang2020Dataset(
            dataset_info['root'], transform=transform, max_samples=max_samples
        )
    else:
        dataset = EvalDataset(
            dataset_info['real'], dataset_info['fake'],
            transform=transform, max_samples=max_samples
        )

    if len(dataset) == 0:
        print(f"  WARNING: {dataset_name} has 0 samples, skipping")
        return None

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    model.eval()
    all_labels = []
    all_probs = []

    for images, labels in loader:
        images = images.to(device)

        if variant == 'shuffle':
            logits = model(images)
        else:  # shuffle_vib
            logits, _ = model(images)

        probs = torch.sigmoid(logits.squeeze(-1))
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    ap = average_precision_score(all_labels, all_probs) * 100
    preds = (all_probs > 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100

    real_mask = all_labels == 0
    fake_mask = all_labels == 1
    real_acc = (preds[real_mask] == 0).mean() * 100 if real_mask.sum() > 0 else 0
    fake_acc = (preds[fake_mask] == 1).mean() * 100 if fake_mask.sum() > 0 else 0

    return {
        'ap': ap,
        'acc': acc,
        'real_acc': real_acc,
        'fake_acc': fake_acc,
        'n_samples': len(all_labels)
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate Patch-Shuffle Classifier')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to trained checkpoint')
    parser.add_argument('--clip_ckpt', type=str,
                        default=os.path.expanduser('~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt'),
                        help='Path to authors checkpoint (for CLIP weights)')
    parser.add_argument('--variant', type=str, default='shuffle',
                        choices=['shuffle', 'shuffle_vib'],
                        help='Model variant to load')
    parser.add_argument('--head', type=str, default='mlp',
                        choices=['linear', 'mlp'],
                        help='Head type (only for shuffle variant)')
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--k', type=int, default=256,
                        help='VIB bottleneck dim (only for shuffle_vib)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_samples', type=int, default=5000)
    parser.add_argument('--result_dir', type=str, default=None)
    args = parser.parse_args()

    # Try to load config from checkpoint directory
    ckpt_dir = os.path.dirname(args.ckpt)
    config_path = os.path.join(ckpt_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path) as f:
            train_config = json.load(f)
        # Override from saved config
        args.variant = train_config.get('variant', args.variant)
        args.head = train_config.get('head', args.head)
        args.hidden_dim = train_config.get('hidden_dim', args.hidden_dim)
        args.k = train_config.get('k', args.k)
        print(f"Loaded config from {config_path}")
        print(f"  variant={args.variant}, head={args.head}, k={args.k}")

    if args.result_dir is None:
        ckpt_name = Path(args.ckpt).parent.name
        args.result_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/VIBAIGCDetect/results_{ckpt_name}'
        )
    os.makedirs(args.result_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Build model ----
    print("Loading CLIP weights...")
    clip_ckpt = torch.load(args.clip_ckpt, map_location="cpu", weights_only=False)
    clip_state = clip_ckpt['model']

    visual_state = {}
    for key, val in clip_state.items():
        if key.startswith('model.'):
            visual_state[key[6:]] = val

    clip_model = build_model(visual_state)

    if args.variant == 'shuffle':
        model = PatchShuffleClassifier(
            clip_model, head=args.head, hidden_dim=args.hidden_dim
        ).to(device)
    else:
        model = PatchShuffleVIB(
            clip_model, k=args.k
        ).to(device)

    # Load trained weights
    print(f"Loading checkpoint from {args.ckpt}...")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model.eval()
    print(f"  Loaded epoch {ckpt.get('epoch', '?')}, best AP: {ckpt.get('best_ap', 'N/A')}")

    counts = model.count_parameters()
    print(f"  Trainable: {counts['trainable']:,}")
    print(f"  Frozen:    {counts['frozen']:,}")

    # ---- Evaluate ----
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])

    test_sets = get_test_sets()
    results = {}

    print(f"\n{'='*70}")
    print(f"  {'Generator':<25} {'AP':>8} {'ACC':>8} {'Real':>8} {'Fake':>8} {'N':>8}")
    print(f"{'='*70}")

    for name, info in test_sets.items():
        print(f"\n  Evaluating: {name}...", flush=True)

        r = evaluate_dataset(model, name, info, transform, device,
                             variant=args.variant,
                             batch_size=args.batch_size,
                             max_samples=args.max_samples)
        if r is None:
            continue

        results[name] = r
        print(f"  {name:<25} {r['ap']:>7.2f}% {r['acc']:>7.2f}% "
              f"{r['real_acc']:>7.2f}% {r['fake_acc']:>7.2f}% {r['n_samples']:>7d}")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")

    # Group by source
    genimage_results = {k: v for k, v in results.items()
                        if not k.startswith('CNN_') and k != 'ForenSynths_ProGAN'}
    cnn_results = {k: v for k, v in results.items() if k.startswith('CNN_')}

    print(f"\n  --- GenImage ---")
    print(f"  {'Generator':<25} {'AP':>8} {'ACC':>8}")
    print(f"  {'-'*45}")
    gi_aps, gi_accs = [], []
    for name, r in genimage_results.items():
        print(f"  {name:<25} {r['ap']:>7.2f}% {r['acc']:>7.2f}%")
        gi_aps.append(r['ap'])
        gi_accs.append(r['acc'])
    if gi_aps:
        print(f"  {'-'*45}")
        print(f"  {'GenImage Mean':<25} {np.mean(gi_aps):>7.2f}% {np.mean(gi_accs):>7.2f}%")

    print(f"\n  --- CNN_synth_testset ---")
    print(f"  {'Generator':<25} {'AP':>8} {'ACC':>8}")
    print(f"  {'-'*45}")
    cnn_aps, cnn_accs = [], []
    for name, r in cnn_results.items():
        print(f"  {name:<25} {r['ap']:>7.2f}% {r['acc']:>7.2f}%")
        cnn_aps.append(r['ap'])
        cnn_accs.append(r['acc'])
    if cnn_aps:
        print(f"  {'-'*45}")
        print(f"  {'CNN Mean':<25} {np.mean(cnn_aps):>7.2f}% {np.mean(cnn_accs):>7.2f}%")

    # Overall
    all_aps = gi_aps + cnn_aps
    all_accs = gi_accs + cnn_accs
    if all_aps:
        print(f"\n  {'='*45}")
        print(f"  {'OVERALL MEAN':<25} {np.mean(all_aps):>7.2f}% {np.mean(all_accs):>7.2f}%")

    # ---- Save ----
    with open(os.path.join(args.result_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    summary = {
        'genimage_mean_ap': float(np.mean(gi_aps)) if gi_aps else None,
        'genimage_mean_acc': float(np.mean(gi_accs)) if gi_accs else None,
        'cnn_mean_ap': float(np.mean(cnn_aps)) if cnn_aps else None,
        'cnn_mean_acc': float(np.mean(cnn_accs)) if cnn_accs else None,
        'overall_mean_ap': float(np.mean(all_aps)) if all_aps else None,
        'overall_mean_acc': float(np.mean(all_accs)) if all_accs else None,
    }
    with open(os.path.join(args.result_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(args.result_dir, 'ap.txt'), 'w') as f:
        for name, r in results.items():
            f.write(f"{name}: {r['ap']:.2f}\n")

    with open(os.path.join(args.result_dir, 'acc.txt'), 'w') as f:
        for name, r in results.items():
            f.write(f"{name}: {r['real_acc']:.2f}  {r['fake_acc']:.2f}  {r['acc']:.2f}\n")

    print(f"\nResults saved to {args.result_dir}")


if __name__ == '__main__':
    main()