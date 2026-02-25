"""
Evaluation script for DINOv2-VIB with patch token pooling.

Evaluates on GenImage (8 generators) + CNN_synth_testset (auto-discovered)
+ ForenSynth ProGAN, matching the established eval pattern.

Usage:
  python eval_dinov2_vib.py \
      --ckpt ~/CSEN342/PROJECT/checkpoints/dinov2_vib_patch_mean_scheme1/best.pt

  # Override pool_mode if not in checkpoint config
  python eval_dinov2_vib.py --ckpt best.pt --pool_mode patch_topk --topk 64
"""

import os
import sys
import argparse
import json
import numpy as np
from pathlib import Path
from collections import OrderedDict

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score, accuracy_score

from dinov2_vib import DINOv2VIB, DINOV2_MEAN, DINOV2_STD


# ============================================================
# Datasets
# ============================================================

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def scan_dir(directory):
    files = []
    for root, _, fnames in os.walk(directory):
        for fname in sorted(fnames):
            if Path(fname).suffix.lower() in EXTENSIONS:
                files.append(os.path.join(root, fname))
    return files


class EvalDataset(Dataset):
    def __init__(self, real_dir, fake_dir, transform=None, max_samples=None):
        self.transform = transform
        real_files = scan_dir(real_dir)
        fake_files = scan_dir(fake_dir)

        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples)

        self.files = real_files[:min_len] + fake_files[:min_len]
        self.labels = [0] * min_len + [1] * min_len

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


class ForenSynthDataset(Dataset):
    def __init__(self, root, transform=None, max_samples=None):
        self.transform = transform
        real_files, fake_files = [], []
        for dirpath, _, filenames in os.walk(root):
            for f in sorted(filenames):
                full = os.path.join(dirpath, f)
                if Path(f).suffix.lower() in EXTENSIONS:
                    if '/0_real/' in full:
                        real_files.append(full)
                    elif '/1_fake/' in full:
                        fake_files.append(full)

        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples)

        self.files = real_files[:min_len] + fake_files[:min_len]
        self.labels = [0] * min_len + [1] * min_len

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
    """GenImage + CNN_synth auto-discovery + ForenSynth."""
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    cnn = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')

    test_sets = OrderedDict()

    # GenImage generators
    gi_gens = {
        'stable_diffusion_v_1_4': 'SDv1.4',
        'stable_diffusion_v_1_5': 'SDv1.5',
        'ADM': 'ADM', 'glide': 'GLIDE', 'Midjourney': 'Midjourney',
        'wukong': 'Wukong', 'VQDM': 'VQDM', 'BigGAN': 'BigGAN',
    }
    for dirname, name in gi_gens.items():
        real = os.path.join(gi, dirname, 'val', 'nature')
        fake = os.path.join(gi, dirname, 'val', 'ai')
        if os.path.isdir(real) and os.path.isdir(fake):
            test_sets[name] = {'type': 'genimage', 'real': real, 'fake': fake}

    # CNN_synth (auto-discover)
    if os.path.isdir(cnn):
        for gen in sorted(os.listdir(cnn)):
            real = os.path.join(cnn, gen, '0_real')
            fake = os.path.join(cnn, gen, '1_fake')
            if os.path.isdir(real) and os.path.isdir(fake):
                test_sets[f'cnn_{gen}'] = {'type': 'cnn_synth', 'real': real, 'fake': fake}

    # ForenSynth ProGAN
    if os.path.isdir(fs):
        test_sets['ForenSynth_ProGAN'] = {'type': 'forensynths', 'root': fs}

    return test_sets


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_dataset(model, loader, device):
    model.eval()
    all_labels, all_probs = [], []

    for images, labels in loader:
        images = images.to(device)
        logits, _ = model(images)
        probs = torch.sigmoid(logits.squeeze(-1))
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    labels = np.array(all_labels)
    probs = np.array(all_probs)
    preds = (probs > 0.5).astype(int)

    try:
        ap = average_precision_score(labels, probs) * 100
    except ValueError:
        ap = 0.0

    acc = accuracy_score(labels, preds) * 100
    real_mask = labels == 0
    fake_mask = labels == 1
    real_acc = (preds[real_mask] == 0).mean() * 100 if real_mask.sum() > 0 else 0
    fake_acc = (preds[fake_mask] == 1).mean() * 100 if fake_mask.sum() > 0 else 0

    return {
        'ap': ap, 'acc': acc,
        'real_acc': real_acc, 'fake_acc': fake_acc,
        'n_samples': len(labels),
        'mean_p_real': float(probs[real_mask].mean()) if real_mask.sum() > 0 else 0,
        'mean_p_fake': float(probs[fake_mask].mean()) if fake_mask.sum() > 0 else 0,
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Evaluate DINOv2-VIB')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--pool_mode', type=str, default=None,
                        help='Override pool_mode from checkpoint config')
    parser.add_argument('--topk', type=int, default=64)
    parser.add_argument('--k', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_samples', type=int, default=5000)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load checkpoint and extract config
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_config = ckpt.get('config', {})

    pool_mode = args.pool_mode or ckpt_config.get('pool_mode', 'cls')
    topk = ckpt_config.get('topk', args.topk)
    k = ckpt_config.get('k', args.k)

    print(f"Pool mode: {pool_mode}" +
          (f" (top-{topk})" if pool_mode == 'patch_topk' else ''))

    # Build model
    model = DINOv2VIB(
        pool_mode=pool_mode, k=k, topk=topk,
    ).to(device)

    # Load weights
    model.load_state_dict(ckpt['model_state'], strict=False)
    model.eval()
    print(f"Loaded from epoch {ckpt.get('epoch', '?')}, "
          f"val AP: {ckpt.get('val_metrics', {}).get('ap', '?')}")

    # Output dir
    if args.output_dir is None:
        ckpt_stem = Path(args.ckpt).parent.name or Path(args.ckpt).stem
        args.output_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/VIBAIGCDetect/results_{ckpt_stem}'
        )
    os.makedirs(args.output_dir, exist_ok=True)

    # Transform
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
    ])

    # Evaluate
    test_sets = get_test_sets()
    results = OrderedDict()

    print(f"\n{'='*80}")
    print(f"  DINOv2-VIB Evaluation — pool_mode={pool_mode}")
    print(f"{'='*80}")
    print(f"  {'Generator':<25} {'AP':>7} {'ACC':>7} {'Real':>7} {'Fake':>7} "
          f"{'P(f|R)':>7} {'P(f|F)':>7} {'N':>7}")
    print(f"  {'─'*80}")

    gi_aps, gi_accs = [], []
    cnn_aps, cnn_accs = [], []

    for name, info in test_sets.items():
        if info['type'] == 'forensynths':
            dataset = ForenSynthDataset(info['root'], transform=transform,
                                        max_samples=args.max_samples)
        else:
            dataset = EvalDataset(info['real'], info['fake'],
                                  transform=transform, max_samples=args.max_samples)

        if len(dataset) == 0:
            print(f"  {name:<25} SKIP (empty)")
            continue

        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

        r = evaluate_dataset(model, loader, device)
        results[name] = r

        print(f"  {name:<25} {r['ap']:>6.2f} {r['acc']:>6.2f} {r['real_acc']:>6.2f} "
              f"{r['fake_acc']:>6.2f} {r['mean_p_real']:>6.3f} {r['mean_p_fake']:>6.3f} "
              f"{r['n_samples']:>6d}")

        if name.startswith('cnn_'):
            cnn_aps.append(r['ap']); cnn_accs.append(r['acc'])
        elif not name.startswith('ForenSynth'):
            gi_aps.append(r['ap']); gi_accs.append(r['acc'])

    # Summary
    all_aps = [r['ap'] for r in results.values()]
    all_accs = [r['acc'] for r in results.values()]

    print(f"  {'─'*80}")
    if gi_aps:
        print(f"  {'GenImage Mean':<25} {np.mean(gi_aps):>6.2f} {np.mean(gi_accs):>6.2f}")
    if cnn_aps:
        print(f"  {'CNN_synth Mean':<25} {np.mean(cnn_aps):>6.2f} {np.mean(cnn_accs):>6.2f}")
    print(f"  {'OVERALL Mean':<25} {np.mean(all_aps):>6.2f} {np.mean(all_accs):>6.2f}")

    # Save
    output = {
        'model': 'dinov2_vib',
        'pool_mode': pool_mode,
        'checkpoint': os.path.abspath(args.ckpt),
        'results': results,
        'summary': {
            'genimage_mean_ap': float(np.mean(gi_aps)) if gi_aps else 0,
            'genimage_mean_acc': float(np.mean(gi_accs)) if gi_accs else 0,
            'cnn_mean_ap': float(np.mean(cnn_aps)) if cnn_aps else 0,
            'cnn_mean_acc': float(np.mean(cnn_accs)) if cnn_accs else 0,
            'overall_mean_ap': float(np.mean(all_aps)),
            'overall_mean_acc': float(np.mean(all_accs)),
        },
    }

    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(output, f, indent=2, default=float)

    with open(os.path.join(args.output_dir, 'ap.txt'), 'w') as f:
        for name, r in results.items():
            f.write(f"{name}: {r['ap']:.2f}\n")

    with open(os.path.join(args.output_dir, 'acc.txt'), 'w') as f:
        for name, r in results.items():
            f.write(f"{name}: {r['real_acc']:.2f}  {r['fake_acc']:.2f}  {r['acc']:.2f}\n")

    print(f"\nResults saved to {args.output_dir}/")


if __name__ == '__main__':
    main()