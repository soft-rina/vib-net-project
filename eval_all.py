"""
Universal evaluation script for VIB-Net project.
Evaluates any model checkpoint across all test generators for a given scheme.

Supports:
  - Authors' original checkpoints (authors_sd_v14.pt, authors_progan.pt)
  - Our baseline VIB-Net reproduction
  - Attention-Guided VIB
  - Contrastive VIB
  - Multi-Layer VIB

Usage:
  # Evaluate authors' SD v1.4 checkpoint on Scheme 1 test sets
  python eval_all.py --scheme 1 --model authors \
      --checkpoint ~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt

  # Evaluate our attention VIB on Scheme 1
  python eval_all.py --scheme 1 --model attention_vib \
      --checkpoint ~/CSEN342/PROJECT/checkpoints/attention_vib_scheme1/best.pt

  # Evaluate specific generators only
  python eval_all.py --scheme 1 --model baseline \
      --checkpoint path/to/best.pt --generators ProGAN CycleGAN BigGAN
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SCHEME1_TEST_GENERATORS,
    SCHEME2_TEST_GENERATORS,
    GENIMAGE_ROOT,
    CNN_SYNTH_ROOT,
    FORENSYNTHS_ROOT,
    FORENSYNTHS_CATEGORIES,
    RESULTS_DIR,
    resolve_test_paths,
)


# ─── Dataset ──────────────────────────────────────────────────────────

class EvalDataset(Dataset):
    """Simple dataset that loads images from real/fake directory pairs."""

    EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, real_fake_pairs, transform, max_per_class=None):
        """
        Args:
            real_fake_pairs: list of (real_dir, fake_dir) tuples
            transform: torchvision transform
            max_per_class: cap per class (for quick testing)
        """
        self.transform = transform
        self.samples = []  # (path, label)  label: 0=real, 1=fake

        real_paths = []
        fake_paths = []


        for real_dir, fake_dir in real_fake_pairs:
            if os.path.isdir(real_dir):
                real_paths.extend(self._scan_dir(real_dir))
            if os.path.isdir(fake_dir):
                fake_paths.extend(self._scan_dir(fake_dir))

        if max_per_class:
            real_paths = real_paths[:max_per_class]
            fake_paths = fake_paths[:max_per_class]


        min_len = min(len(real_paths), len(fake_paths))
        real_paths = real_paths[:min_len]
        fake_paths = fake_paths[:min_len]

        self.samples = [(p, 0) for p in real_paths] + [(p, 1) for p in fake_paths]
        self.n_real = len(real_paths)
        self.n_fake = len(fake_paths)

    def _scan_dir(self, d):
        paths = []
        for f in sorted(os.listdir(d)):
            if Path(f).suffix.lower() in self.EXTS:
                paths.append(os.path.join(d, f))
        return paths

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
            img = self.transform(img)
            return img, label
        except Exception:
            # Return a blank image on error
            img = torch.zeros(3, 224, 224)
            return img, label


# ─── Model Loading ────────────────────────────────────────────────────

def load_model(model_type, checkpoint_path, device):
    """
    Load model based on type. Returns (model, model_name).

    model_type: 'authors' | 'baseline' | 'attention_vib' | 'contrastive_vib' | 'multilayer_vib'
    """

    if model_type == 'authors':
        return load_authors_model(checkpoint_path, device)
    elif model_type == 'baseline':
        return load_our_model(checkpoint_path, device, 'baseline')
    elif model_type == 'attention_vib':
        return load_our_model(checkpoint_path, device, 'attention_vib')
    elif model_type == 'contrastive_vib':
        return load_our_model(checkpoint_path, device, 'contrastive_vib')
    elif model_type == 'multilayer_vib':
        return load_our_model(checkpoint_path, device, 'multilayer_vib')
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def load_authors_model(checkpoint_path, device):
    """Load the authors' original VIB-Net checkpoint."""
    from models import get_model

    # Build their CLIPModel (this internally calls clip.load)
    model = get_model("CLIP:ViT-L/14")

    # Load checkpoint — authors store weights under 'model' key
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_weights = state_dict['model'] if 'model' in state_dict else state_dict
    model.load_state_dict(model_weights)
    model = model.to(device).eval()

    return model, 'authors_vibnet'


def load_our_model(checkpoint_path, device, variant):
    """Load one of our model variants."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Our checkpoints use 'model_state_dict' key (from train.py)
    model_state = (ckpt.get('model_state_dict')
                   or ckpt.get('model_state')
                   or ckpt.get('state_dict'))

    if variant == 'baseline':
        from vib_models import VIBNet
        model = VIBNet(
            clip_model_name='ViT-L/14',
            bottleneck_dim=256,
            hidden_dim=512,
        )
    elif variant in ('attention_vib', 'contrastive_vib'):
        import clip
        clip_state = clip.load("ViT-L/14", device='cpu')[0].state_dict()
        from models.clip.model import build_model
        clip_model = build_model(clip_state).to(device).eval()
        if variant == 'attention_vib':
            from attention_vib import AttentionVIB
            model = AttentionVIB(clip_model=clip_model, k=256)
        else:
            from contrastive_vib import ContrastiveVIB
            model = ContrastiveVIB(clip_model=clip_model, k=256)
    elif variant == 'multilayer_vib':
        from multilayer_vib import MultiLayerVIB
        model = MultiLayerVIB(
            clip_model_name='ViT-L/14',
            extract_layers=[5, 11, 17, 23],
            bottleneck_dim=256,
            hidden_dim=512,
            fusion_dim=768,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

    model.load_state_dict(model_state, strict=False)
    model = model.to(device).eval()

    epoch = ckpt.get('epoch', '?')
    print(f"  Loaded epoch {epoch}")
    return model, variant


# ─── Inference ────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_generator(model, model_type, dataset, device, batch_size=64):
    """
    Run inference on a dataset, return dict with AP, ACC, real_acc, fake_acc.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    all_probs = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)

        if model_type == 'authors':
            # Authors' CLIPModel returns ((mu, std), logit)
            (mu, std), logit = model(images)
            probs = torch.sigmoid(logit.squeeze())
        else:
            # Our models: forward returns dict with 'logits' key
            output = model(images)
            if isinstance(output, dict):
                logits = output['logits']
            elif isinstance(output, tuple):
                # Some of our models return (logits, mu, std, ...)
                logits = output[0]
            else:
                logits = output

            if logits.dim() == 1 or logits.shape[-1] == 1:
                probs = torch.sigmoid(logits.squeeze())
            else:
                probs = F.softmax(logits, dim=-1)[:, 1]

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    # AP (threshold-independent)
    ap = average_precision_score(all_labels, all_probs) * 100

    # ACC at threshold 0.5
    preds = (all_probs >= 0.5).astype(int)
    acc = (preds == all_labels).mean() * 100

    # Per-class accuracy
    real_mask = all_labels == 0
    fake_mask = all_labels == 1
    real_acc = (preds[real_mask] == 0).mean() * 100 if real_mask.sum() > 0 else 0
    fake_acc = (preds[fake_mask] == 1).mean() * 100 if fake_mask.sum() > 0 else 0

    return {
        'ap': round(ap, 2),
        'acc': round(acc, 2),
        'real_acc': round(real_acc, 2),
        'fake_acc': round(fake_acc, 2),
        'n_real': int(real_mask.sum()),
        'n_fake': int(fake_mask.sum()),
        'n_total': len(all_labels),
    }


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Evaluate VIB-Net models')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2],
                        help='Evaluation scheme (1=train on SD v1.4, 2=train on ProGAN)')
    parser.add_argument('--model', type=str, required=True,
                        choices=['authors', 'baseline', 'attention_vib',
                                 'contrastive_vib', 'multilayer_vib'],
                        help='Model type to evaluate')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--generators', nargs='*', default=None,
                        help='Specific generators to test (default: all for scheme)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_per_class', type=int, default=None,
                        help='Max samples per class for quick testing')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path (default: auto)')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print(f"\nLoading {args.model} from {args.checkpoint}...")
    model, model_name = load_model(args.model, args.checkpoint, device)
    print(f"  Model loaded: {model_name}")

    # Select test generators
    test_gens = SCHEME1_TEST_GENERATORS if args.scheme == 1 else SCHEME2_TEST_GENERATORS
    if args.generators:
        test_gens = {k: v for k, v in test_gens.items() if k in args.generators}
        if not test_gens:
            print(f"ERROR: None of {args.generators} found in scheme {args.scheme} test sets.")
            print(f"Available: {list((SCHEME1_TEST_GENERATORS if args.scheme == 1 else SCHEME2_TEST_GENERATORS).keys())}")
            sys.exit(1)

    # Image transform (standard CLIP preprocessing)
    transform = transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])

    # Evaluate each generator
    results = {}
    print(f"\n{'='*75}")
    print(f"  Scheme {args.scheme} | Model: {args.model}")
    print(f"  Testing on {len(test_gens)} generators")
    print(f"{'='*75}")
    print(f"  {'Generator':<15} {'AP':>7} {'ACC':>7} {'Real':>7} {'Fake':>7} {'N':>7}  Time")
    print(f"  {'-'*70}")

    for gen_name, source_info in test_gens.items():
        t0 = time.time()

        # Resolve paths
        pairs = resolve_test_paths(gen_name, source_info)
        if not pairs:
            print(f"  {gen_name:<15} SKIPPED — no data found")
            continue

        # Check paths exist
        valid_pairs = [(r, f) for r, f in pairs if os.path.isdir(r) and os.path.isdir(f)]
        if not valid_pairs:
            print(f"  {gen_name:<15} SKIPPED — directories not found")
            continue

        # Build dataset
        dataset = EvalDataset(valid_pairs, transform, max_per_class=args.max_per_class)
        if len(dataset) == 0:
            print(f"  {gen_name:<15} SKIPPED — 0 images found")
            continue

        # Evaluate
        r = evaluate_generator(model, args.model, dataset, device, args.batch_size)
        results[gen_name] = r

        elapsed = time.time() - t0
        print(f"  {gen_name:<15} {r['ap']:>6.2f}% {r['acc']:>6.2f}% "
              f"{r['real_acc']:>6.2f}% {r['fake_acc']:>6.2f}% "
              f"{r['n_total']:>6d}  {elapsed:.1f}s")

    # Summary
    if results:
        aps = [r['ap'] for r in results.values()]
        accs = [r['acc'] for r in results.values()]

        print(f"\n{'='*75}")
        print(f"  SUMMARY — Scheme {args.scheme} | {args.model}")
        print(f"{'='*75}")
        print(f"  Average AP:  {np.mean(aps):.2f}%")
        print(f"  Average ACC: {np.mean(accs):.2f}%")

        # Grouped averages for Scheme 1
        if args.scheme == 1:
            diffusion_names = ['SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM']
            gan_names = ['ProGAN', 'CycleGAN', 'BigGAN', 'StyleGAN', 'StarGAN', 'GauGAN']
            other_names = ['Deepfake', 'SAN']

            for group_label, names in [('Diffusion', diffusion_names),
                                        ('GANs (cross-genera)', gan_names),
                                        ('Others', other_names)]:
                group_results = {k: results[k] for k in names if k in results}
                if group_results:
                    g_ap = np.mean([r['ap'] for r in group_results.values()])
                    g_acc = np.mean([r['acc'] for r in group_results.values()])
                    print(f"  {group_label}: AP={g_ap:.2f}%, ACC={g_acc:.2f}%")

        # Grouped averages for Scheme 2
        if args.scheme == 2:
            gan_names = ['ProGAN', 'CycleGAN', 'BigGAN', 'StyleGAN', 'StarGAN', 'GauGAN']
            perceptual_names = ['CRN', 'IMLE']
            other_names = ['Deepfake', 'SAN']
            diffusion_names = ['SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM']

            for group_label, names in [('GANs (in-dist)', gan_names),
                                        ('Perceptual loss', perceptual_names),
                                        ('Others', other_names),
                                        ('Diffusion (cross-genera)', diffusion_names)]:
                group_results = {k: results[k] for k in names if k in results}
                if group_results:
                    g_ap = np.mean([r['ap'] for r in group_results.values()])
                    g_acc = np.mean([r['acc'] for r in group_results.values()])
                    print(f"  {group_label}: AP={g_ap:.2f}%, ACC={g_acc:.2f}%")

    # Save results
    if args.output:
        out_path = args.output
    else:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_path = os.path.join(RESULTS_DIR,
                                f"scheme{args.scheme}_{args.model}_results.json")

    with open(out_path, 'w') as f:
        json.dump({
            'scheme': args.scheme,
            'model': args.model,
            'checkpoint': args.checkpoint,
            'results': results,
            'summary': {
                'mean_ap': round(np.mean(aps), 2) if results else 0,
                'mean_acc': round(np.mean(accs), 2) if results else 0,
            }
        }, f, indent=2)

    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()