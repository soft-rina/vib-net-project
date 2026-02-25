"""
Evaluation script for Contrastive VIB model.
Tests across all generators from GenImage and ForenSynths.

Usage:
  python eval_contrastive_vib.py \
    --ckpt ~/CSEN342/PROJECT/checkpoints/contrastive_vib_scheme1/best.pt \
    --clip_ckpt ~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt \
    --output_dir results_contrastive_vib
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

from contrastive_vib import ContrastiveVIB


# ============================================================
# Dataset
# ============================================================

class EvalDataset(Dataset):
    """Simple real/fake eval dataset."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    def __init__(self, real_dir, fake_dir, transform, max_per_class=5000):
        self.transform = transform
        
        real_files = self._scan(real_dir)[:max_per_class]
        fake_files = self._scan(fake_dir)[:max_per_class]
        
        self.files = real_files + fake_files
        self.labels = [0]*len(real_files) + [1]*len(fake_files)
        print(f"    {len(real_files)} real + {len(fake_files)} fake")
    
    def _scan(self, d):
        files = []
        for root, _, fnames in os.walk(d):
            for f in sorted(fnames):
                if Path(f).suffix.lower() in self.EXTENSIONS:
                    files.append(os.path.join(root, f))
        return files
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])


# ============================================================
# Eval
# ============================================================

@torch.no_grad()
def evaluate_generator(model, loader, device):
    model.eval()
    all_labels, all_probs = [], []
    
    for images, labels in loader:
        images = images.to(device)
        logits, _, _, _ = model(images)
        probs = torch.sigmoid(logits.squeeze(-1))
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    
    labels = np.array(all_labels)
    probs = np.array(all_probs)
    preds = (probs > 0.5).astype(int)
    
    ap = average_precision_score(labels, probs) * 100
    acc = accuracy_score(labels, preds) * 100
    
    # Per-class accuracy
    real_mask = labels == 0
    fake_mask = labels == 1
    real_acc = (preds[real_mask] == 0).mean() * 100 if real_mask.sum() > 0 else 0
    fake_acc = (preds[fake_mask] == 1).mean() * 100 if fake_mask.sum() > 0 else 0
    
    return {'ap': ap, 'acc': acc, 'real_acc': real_acc, 'fake_acc': fake_acc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True, help='ContrastiveVIB checkpoint')
    parser.add_argument('--clip_ckpt', required=True, help='Authors checkpoint (CLIP weights)')
    parser.add_argument('--output_dir', default='results_contrastive_vib')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_per_class', type=int, default=5000)
    parser.add_argument('--k', type=int, default=256)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # ---- Build model ----
    sys.path.insert(0, os.path.expanduser('~/CSEN342/PROJECT/VIBAIGCDetect'))
    from models.clip.model import build_model
    
    # Load CLIP
    clip_ckpt = torch.load(args.clip_ckpt, map_location="cpu", weights_only=False)
    clip_state = clip_ckpt['model']
    visual_state = {}
    for key, val in clip_state.items():
        if key.startswith('model.'):
            visual_state[key[6:]] = val
    clip_model = build_model(visual_state)
    
    # Load ContrastiveVIB
    model = ContrastiveVIB(clip_model, k=args.k).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    print(f"  Val AP at save: {ckpt.get('val_metrics', {}).get('ap', '?')}")
    
    # ---- Test sets ----
    home = os.path.expanduser('~')
    genimage_base = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    
    generators = {
        'stable_diffusion_v_1_4': (f'{genimage_base}/stable_diffusion_v_1_4/val/nature',
                                    f'{genimage_base}/stable_diffusion_v_1_4/val/ai'),
        'stable_diffusion_v_1_5': (f'{genimage_base}/stable_diffusion_v_1_5/val/nature',
                                    f'{genimage_base}/stable_diffusion_v_1_5/val/ai'),
        'ADM':       (f'{genimage_base}/ADM/val/nature',      f'{genimage_base}/ADM/val/ai'),
        'glide':     (f'{genimage_base}/glide/val/nature',     f'{genimage_base}/glide/val/ai'),
        'Midjourney':(f'{genimage_base}/Midjourney/val/nature', f'{genimage_base}/Midjourney/val/ai'),
        'wukong':    (f'{genimage_base}/wukong/val/nature',    f'{genimage_base}/wukong/val/ai'),
        'VQDM':      (f'{genimage_base}/VQDM/val/nature',      f'{genimage_base}/VQDM/val/ai'),
        'BigGAN':    (f'{genimage_base}/BigGAN/val/nature',    f'{genimage_base}/BigGAN/val/ai'),
    }
    
    # Also test ProGAN from ForenSynths
    forensynth_base = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')
    # Gather all 0_real and 1_fake across categories
    progan_real = []
    progan_fake = []
    for cat in os.listdir(forensynth_base):
        cat_path = os.path.join(forensynth_base, cat)
        if os.path.isdir(cat_path):
            real_dir = os.path.join(cat_path, '0_real')
            fake_dir = os.path.join(cat_path, '1_fake')
            if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
                # Use last 1000 per category as test (simple split)
                for d, lst in [(real_dir, progan_real), (fake_dir, progan_fake)]:
                    files = sorted([os.path.join(d, f) for f in os.listdir(d) 
                                   if Path(f).suffix.lower() in EvalDataset.EXTENSIONS])
                    lst.extend(files[-500:])  # last 500 per category as test
    
    # ---- Evaluate ----
    transform = get_eval_transform()
    os.makedirs(args.output_dir, exist_ok=True)
    results = {}
    
    for gen_name, (real_dir, fake_dir) in generators.items():
        if not os.path.isdir(real_dir) or not os.path.isdir(fake_dir):
            print(f"  SKIP {gen_name}: directories not found")
            continue
        
        print(f"\n  Evaluating {gen_name}...")
        dataset = EvalDataset(real_dir, fake_dir, transform, max_per_class=args.max_per_class)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4, pin_memory=True)
        
        metrics = evaluate_generator(model, loader, device)
        results[gen_name] = metrics
        print(f"    AP: {metrics['ap']:.2f}  ACC: {metrics['acc']:.2f}  "
              f"(Real: {metrics['real_acc']:.1f}%, Fake: {metrics['fake_acc']:.1f}%)")
    
    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"{'Generator':<30} {'AP':>8} {'ACC':>8} {'RealAcc':>8} {'FakeAcc':>8}")
    print(f"{'-'*70}")
    
    aps, accs = [], []
    for gen, m in results.items():
        print(f"{gen:<30} {m['ap']:>8.2f} {m['acc']:>8.2f} {m['real_acc']:>8.1f} {m['fake_acc']:>8.1f}")
        aps.append(m['ap'])
        accs.append(m['acc'])
    
    print(f"{'-'*70}")
    print(f"{'AVERAGE':<30} {np.mean(aps):>8.2f} {np.mean(accs):>8.2f}")
    print(f"{'='*70}")
    
    # Save
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(os.path.join(args.output_dir, 'summary.txt'), 'w') as f:
        f.write(f"{'Generator':<30} {'AP':>8} {'ACC':>8} {'RealAcc':>8} {'FakeAcc':>8}\n")
        for gen, m in results.items():
            f.write(f"{gen:<30} {m['ap']:>8.2f} {m['acc']:>8.2f} {m['real_acc']:>8.1f} {m['fake_acc']:>8.1f}\n")
        f.write(f"\nAverage AP: {np.mean(aps):.2f}  Average ACC: {np.mean(accs):.2f}\n")
    
    print(f"\nResults saved to {args.output_dir}/")


if __name__ == '__main__':
    main()