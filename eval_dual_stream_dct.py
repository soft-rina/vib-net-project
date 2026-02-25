"""
Cross-generator evaluation for DualStreamVIB (B2: CLIP + DCT Frequency).

Evaluates on the full test suite:
  - GenImage: SDv1.4, SDv1.5, ADM, GLIDE, Midjourney, Wukong, VQDM
  - CNN_synth_testset: ProGAN, CycleGAN, BigGAN, StyleGAN, StarGAN,
    GauGAN, Deepfake, SAN, etc.

Usage:
  python eval_dual_stream_dct.py \
    --ckpt ~/CSEN342/PROJECT/checkpoints/dual_stream_dct_scheme1/best.pt

  # Quick test with fewer samples
  python eval_dual_stream_dct.py \
    --ckpt ~/CSEN342/PROJECT/checkpoints/dual_stream_dct_scheme1/best.pt \
    --max_samples 500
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

# Add authors' repo for build_model
sys.path.insert(0, os.path.expanduser('~/CSEN342/PROJECT/VIBAIGCDetect'))

from dual_stream_dct import DualStreamVIB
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


# ============================================================
# Test set definitions
# ============================================================

def get_test_sets():
    """Define all test sets: GenImage + CNN_synth_testset.
    
    Includes:
      - GenImage (7 generators): SDv1.4, SDv1.5, ADM, GLIDE, Midjourney, Wukong, VQDM
      - CNN_synth_testset (7+ generators): ProGAN, CycleGAN, BigGAN, StyleGAN,
        StarGAN, GauGAN, Deepfake, SAN, etc.
    
    Note: BigGAN appears in both GenImage and CNN_synth_testset. We include
    only the CNN_synth version to avoid double-counting.
    """
    home = os.path.expanduser('~')
    gi_base = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    cnn_base = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')
    
    test_sets = {}
    
    # --- GenImage generators (val/nature + val/ai structure) ---
    genimage_generators = {
        'SDv1.4': 'stable_diffusion_v_1_4',
        'SDv1.5': 'stable_diffusion_v_1_5',
        'ADM': 'ADM',
        'GLIDE': 'glide',
        'Midjourney': 'Midjourney',
        'Wukong': 'wukong',
        'VQDM': 'VQDM',
    }
    
    for display_name, dir_name in genimage_generators.items():
        real_dir = os.path.join(gi_base, dir_name, 'val', 'nature')
        fake_dir = os.path.join(gi_base, dir_name, 'val', 'ai')
        if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
            test_sets[display_name] = {'real': real_dir, 'fake': fake_dir}
        else:
            print(f"  Warning: {display_name} not found at {real_dir}")
    
    # --- CNN_synth_testset (0_real + 1_fake structure) ---
    if os.path.isdir(cnn_base):
        cnn_generators = sorted([
            d for d in os.listdir(cnn_base)
            if os.path.isdir(os.path.join(cnn_base, d))
        ])
        for gen in cnn_generators:
            real_dir = os.path.join(cnn_base, gen, '0_real')
            fake_dir = os.path.join(cnn_base, gen, '1_fake')
            if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
                test_sets[gen] = {'real': real_dir, 'fake': fake_dir}
    else:
        print(f"  Warning: CNN_synth_testset not found at {cnn_base}")
    
    return test_sets


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_dataset(model, dataset_name, dataset_info, transform, device,
                     batch_size=32, max_samples=5000):
    """Evaluate model on a single test set."""
    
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
        logits, _ = model(images)  # DualStreamVIB returns (logits, kl_div)
        probs = torch.sigmoid(logits.squeeze(-1))
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    ap = average_precision_score(all_labels, all_probs) * 100
    preds = (all_probs > 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100
    
    # Per-class accuracy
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
    parser = argparse.ArgumentParser(description='Evaluate DualStreamVIB (B2)')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to DualStreamVIB checkpoint')
    parser.add_argument('--clip_ckpt', type=str,
                        default=os.path.expanduser('~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt'),
                        help='Path to authors checkpoint (for CLIP weights)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_samples', type=int, default=5000,
                        help='Max samples per class per generator')
    parser.add_argument('--k', type=int, default=256,
                        help='VIB bottleneck dimension')
    parser.add_argument('--dct_dim', type=int, default=256,
                        help='DCT branch output dimension')
    parser.add_argument('--result_dir', type=str, default=None)
    args = parser.parse_args()
    
    if args.result_dir is None:
        ckpt_name = Path(args.ckpt).stem
        args.result_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/VIBAIGCDetect/results_dual_stream_dct_{ckpt_name}'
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
    
    # Load DualStreamVIB
    print(f"Loading DualStreamVIB from {args.ckpt}...")
    model = DualStreamVIB(clip_model, dct_dim=args.dct_dim, k=args.k).to(device)
    
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    
    print(f"  Loaded epoch {ckpt['epoch']}, best AP: {ckpt.get('best_ap', 'N/A')}")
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
                             batch_size=args.batch_size,
                             max_samples=args.max_samples)
        
        if r is None:
            continue
        
        results[name] = r
        print(f"  {name:<25} {r['ap']:>7.2f}% {r['acc']:>7.2f}% "
              f"{r['real_acc']:>7.2f}% {r['fake_acc']:>7.2f}% {r['n_samples']:>7d}")
    
    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"  SUMMARY — DualStreamVIB (B2: CLIP + DCT Frequency)")
    print(f"{'='*70}")
    print(f"  {'Generator':<25} {'AP':>8} {'ACC':>8}")
    print(f"  {'-'*45}")
    
    aps = []
    accs = []
    for name, r in results.items():
        print(f"  {name:<25} {r['ap']:>7.2f}% {r['acc']:>7.2f}%")
        aps.append(r['ap'])
        accs.append(r['acc'])
    
    print(f"  {'-'*45}")
    print(f"  {'AVERAGE':<25} {np.mean(aps):>7.2f}% {np.mean(accs):>7.2f}%")
    
    # GenImage vs CNN_synth breakdown
    gi_names = {'SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM'}
    gi_aps = [r['ap'] for n, r in results.items() if n in gi_names]
    cnn_aps = [r['ap'] for n, r in results.items() if n not in gi_names]
    
    if gi_aps:
        print(f"  {'GenImage avg':<25} {np.mean(gi_aps):>7.2f}%")
    if cnn_aps:
        print(f"  {'CNN_synth avg':<25} {np.mean(cnn_aps):>7.2f}%")
    
    # ---- Save ----
    results['_summary'] = {
        'mean_ap': float(np.mean(aps)),
        'mean_acc': float(np.mean(accs)),
        'genimage_mean_ap': float(np.mean(gi_aps)) if gi_aps else None,
        'cnn_synth_mean_ap': float(np.mean(cnn_aps)) if cnn_aps else None,
    }
    
    with open(os.path.join(args.result_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(os.path.join(args.result_dir, 'ap.txt'), 'w') as f:
        for name, r in results.items():
            if name.startswith('_'):
                continue
            f.write(f"{name}: {r['ap']:.2f}\n")
    
    with open(os.path.join(args.result_dir, 'acc.txt'), 'w') as f:
        for name, r in results.items():
            if name.startswith('_'):
                continue
            f.write(f"{name}: {r['real_acc']:.2f}  {r['fake_acc']:.2f}  {r['acc']:.2f}\n")
    
    print(f"\nResults saved to {args.result_dir}")


if __name__ == '__main__':
    main()