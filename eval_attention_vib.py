"""
Cross-generator evaluation for AttentionVIB.

Evaluates on the same test sets as the authors' baseline:
  - GenImage: SD v1.4, SD v1.5, ADM, GLIDE, Midjourney, Wukong, VQDM, BigGAN
  - ForenSynths: ProGAN (all 20 categories combined)

Usage:
  python eval_attention_vib.py --ckpt checkpoints/attention_vib_scheme1/best.pt
"""

import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score, accuracy_score

from attention_vib import AttentionVIB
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
            # Return a black image as fallback
            img = torch.zeros(3, 224, 224)
            return img, self.labels[idx]


# ============================================================
# Test set definitions
# ============================================================

def get_test_sets():
    """Define all test sets matching the paper's evaluation."""
    home = os.path.expanduser('~')
    gi_base = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    fs_base = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
    
    test_sets = {}
    
    # GenImage generators
    genimage_generators = [
        'stable_diffusion_v_1_4', 'stable_diffusion_v_1_5',
        'ADM', 'glide', 'Midjourney', 'wukong', 'VQDM', 'BigGAN'
    ]
    
    for gen in genimage_generators:
        real_dir = os.path.join(gi_base, gen, 'val', 'nature')
        fake_dir = os.path.join(gi_base, gen, 'val', 'ai')
        if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
            test_sets[gen] = {'real': real_dir, 'fake': fake_dir}
        else:
            print(f"  Warning: {gen} not found at {real_dir}")
    
    # ForenSynths (ProGAN - all categories combined)
    test_sets['ForenSynths_ProGAN'] = {
        'real': fs_base,
        'fake': fs_base,
        'forensynths': True  # flag for special handling
    }
    
    return test_sets


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_dataset(model, dataset_name, dataset_info, transform, device, 
                     batch_size=32, max_samples=5000):
    """Evaluate model on a single test set."""
    
    if dataset_info.get('forensynths'):
        # ForenSynths: scan for 0_real and 1_fake recursively
        real_files = []
        fake_files = []
        root = dataset_info['real']
        for dirpath, _, filenames in os.walk(root):
            for f in sorted(filenames):
                full = os.path.join(dirpath, f)
                if Path(f).suffix.lower() in EvalDataset.EXTENSIONS:
                    if '/0_real/' in full:
                        real_files.append(full)
                    elif '/1_fake/' in full:
                        fake_files.append(full)
        
        min_len = min(len(real_files), len(fake_files))
        if max_samples:
            min_len = min(min_len, max_samples)
        real_files = real_files[:min_len]
        fake_files = fake_files[:min_len]
        
        # Build simple dataset
        all_files = real_files + fake_files
        all_labels = [0] * len(real_files) + [1] * len(fake_files)
        
        class SimpleDataset(Dataset):
            def __init__(self, files, labels, transform):
                self.files = files
                self.labels = labels
                self.transform = transform
            def __len__(self):
                return len(self.files)
            def __getitem__(self, idx):
                try:
                    img = Image.open(self.files[idx]).convert('RGB')
                    if self.transform:
                        img = self.transform(img)
                    return img, self.labels[idx]
                except:
                    return torch.zeros(3, 224, 224), self.labels[idx]
        
        dataset = SimpleDataset(all_files, all_labels, transform)
    else:
        dataset = EvalDataset(
            dataset_info['real'], dataset_info['fake'],
            transform=transform, max_samples=max_samples
        )
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    
    model.eval()
    all_labels = []
    all_probs = []
    
    for images, labels in loader:
        images = images.to(device)
        logits, _, _ = model(images)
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
    parser = argparse.ArgumentParser(description='Evaluate AttentionVIB')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to AttentionVIB checkpoint')
    parser.add_argument('--clip_ckpt', type=str,
                        default=os.path.expanduser('~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt'),
                        help='Path to authors checkpoint (for CLIP weights)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_samples', type=int, default=5000,
                        help='Max samples per class per generator')
    parser.add_argument('--result_dir', type=str, default=None)
    args = parser.parse_args()
    
    if args.result_dir is None:
        ckpt_name = Path(args.ckpt).stem
        args.result_dir = os.path.expanduser(
            f'~/CSEN342/PROJECT/VIBAIGCDetect/results_attention_vib_{ckpt_name}'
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
    
    # Load AttentionVIB
    print(f"Loading AttentionVIB from {args.ckpt}...")
    model = AttentionVIB(clip_model, k=256).to(device)
    
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    
    print(f"  Loaded epoch {ckpt['epoch']}, best AP: {ckpt.get('best_ap', 'N/A')}")
    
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
        results[name] = r
        
        print(f"  {name:<25} {r['ap']:>7.2f}% {r['acc']:>7.2f}% "
              f"{r['real_acc']:>7.2f}% {r['fake_acc']:>7.2f}% {r['n_samples']:>7d}")
    
    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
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
    
    # ---- Save ----
    with open(os.path.join(args.result_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save in same format as authors
    with open(os.path.join(args.result_dir, 'ap.txt'), 'w') as f:
        for name, r in results.items():
            f.write(f"{name}: {r['ap']:.2f}\n")
    
    with open(os.path.join(args.result_dir, 'acc.txt'), 'w') as f:
        for name, r in results.items():
            f.write(f"{name}: {r['real_acc']:.2f}  {r['fake_acc']:.2f}  {r['acc']:.2f}\n")
    
    print(f"\nResults saved to {args.result_dir}")


if __name__ == '__main__':
    main()