"""
EDA: Diagnose cross-generator failure modes for B7d.

Produces:
  1. Per-generator image stats (resolution, aspect ratio, file size)
  2. Confidence histograms (P(fake) for real vs fake images)
  3. Domain analysis: what are the real images in each generator?
  4. Comparison: GenImage real vs CNN_synth real — are they from different domains?

Usage:
  python eda_generator_diagnosis.py
  python eda_generator_diagnosis.py --sample 500  # faster, fewer images
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score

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

RESULTS_PATH = os.path.expanduser(
    '~/CSEN342/PROJECT/results/b7d_eda'
)


# ============================================================
# Datasets (image-level metadata + inference)
# ============================================================

class DiagnosticDataset(Dataset):
    """Dataset that also returns image metadata (path, original size)."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, file_list, labels, transform=None):
        self.files = file_list
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert('RGB')
        w, h = img.size
        if self.transform:
            img_t = self.transform(img)
        else:
            img_t = img
        return img_t, self.labels[idx], w, h, idx


def scan_dir(directory):
    """Recursively scan for images."""
    files = []
    if not os.path.exists(directory):
        return files
    for root, _, fnames in os.walk(directory):
        for fname in sorted(fnames):
            if Path(fname).suffix.lower() in DiagnosticDataset.EXTENSIONS:
                files.append(os.path.join(root, fname))
    return files


def scan_nested(root_dir):
    """Scan nested category dirs for 0_real/1_fake images."""
    real_files, fake_files = [], []
    for root, dirs, files in os.walk(root_dir):
        for f in sorted(files):
            if Path(f).suffix.lower() in DiagnosticDataset.EXTENSIONS:
                full_path = os.path.join(root, f)
                if '/0_real/' in full_path:
                    real_files.append(full_path)
                elif '/1_fake/' in full_path:
                    fake_files.append(full_path)
    return real_files, fake_files


# ============================================================
# Generator definitions (same 15 as eval script)
# ============================================================

def get_generators():
    home = os.path.expanduser('~')
    gi = os.path.join(home, 'CSEN342/PROJECT/DATA/GenImage/GenImage')
    cs = os.path.join(home, 'CSEN342/PROJECT/DATA/CNN_synth_testset')
    fs = os.path.join(home, 'CSEN342/PROJECT/DATA/ForenSynth')

    return {
        # GenImage — nature photos for real
        'SDv1.4':   {'real': f'{gi}/stable_diffusion_v_1_4/val/nature',
                     'fake': f'{gi}/stable_diffusion_v_1_4/val/ai', 'src': 'genimage'},
        'ADM':      {'real': f'{gi}/ADM/val/nature',
                     'fake': f'{gi}/ADM/val/ai', 'src': 'genimage'},
        'Midjourney':{'real': f'{gi}/Midjourney/val/nature',
                     'fake': f'{gi}/Midjourney/val/ai', 'src': 'genimage'},
        # CNN_synth — domain varies
        'CycleGAN': {'root': f'{cs}/cyclegan', 'src': 'cnn_nested'},
        'BigGAN':   {'real': f'{cs}/biggan/0_real',
                     'fake': f'{cs}/biggan/1_fake', 'src': 'cnn_flat'},
        'StyleGAN': {'root': f'{cs}/stylegan', 'src': 'cnn_nested'},
        'StarGAN':  {'real': f'{cs}/stargan/0_real',
                     'fake': f'{cs}/stargan/1_fake', 'src': 'cnn_flat'},
        'GauGAN':   {'real': f'{cs}/gaugan/0_real',
                     'fake': f'{cs}/gaugan/1_fake', 'src': 'cnn_flat'},
        'Deepfake': {'real': f'{cs}/deepfake/0_real',
                     'fake': f'{cs}/deepfake/1_fake', 'src': 'cnn_flat'},
        'SAN':      {'real': f'{cs}/san/0_real',
                     'fake': f'{cs}/san/1_fake', 'src': 'cnn_flat'},
        # ForenSynth
        'ProGAN':   {'root': fs, 'src': 'forensynth'},
    }


def load_generator_files(gen_name, gen_info, max_samples=None):
    """Load file lists for a generator. Returns (real_files, fake_files)."""
    if gen_info['src'] in ('cnn_nested', 'forensynth'):
        real_files, fake_files = scan_nested(gen_info['root'])
    else:
        real_files = scan_dir(gen_info['real'])
        fake_files = scan_dir(gen_info['fake'])

    if max_samples:
        n = max_samples // 2
        real_files = real_files[:n]
        fake_files = fake_files[:n]

    return real_files, fake_files


# ============================================================
# Analysis functions
# ============================================================

def analyze_image_stats(file_list, label):
    """Get resolution, aspect ratio, file size stats without loading tensors."""
    widths, heights, sizes = [], [], []
    format_counts = Counter()
    sample_paths = file_list[:5]  # first 5 for domain inspection

    for path in file_list:
        try:
            img = Image.open(path)
            w, h = img.size
            widths.append(w)
            heights.append(h)
            sizes.append(os.path.getsize(path))
            format_counts[img.format or Path(path).suffix] += 1
            img.close()
        except Exception:
            continue

    if not widths:
        return None

    return {
        'count': len(widths),
        'width': {'mean': np.mean(widths), 'std': np.std(widths),
                  'min': int(np.min(widths)), 'max': int(np.max(widths))},
        'height': {'mean': np.mean(heights), 'std': np.std(heights),
                   'min': int(np.min(heights)), 'max': int(np.max(heights))},
        'aspect_ratio': {'mean': np.mean([w/h for w,h in zip(widths, heights)]),
                         'std': np.std([w/h for w,h in zip(widths, heights)])},
        'file_size_kb': {'mean': np.mean(sizes)/1024, 'std': np.std(sizes)/1024,
                         'min': np.min(sizes)/1024, 'max': np.max(sizes)/1024},
        'formats': dict(format_counts),
        'sample_paths': sample_paths,
        'label': label,
    }


def analyze_domain_from_paths(file_list):
    """Infer domain from file paths (faces, nature, objects, etc.)."""
    # Look at parent directory names for clues
    parent_dirs = Counter()
    for path in file_list[:200]:
        parts = Path(path).parts
        # Get meaningful parent dirs (skip 0_real, 1_fake, val, etc.)
        for part in parts:
            if part not in ('0_real', '1_fake', 'val', 'nature', 'ai', 'train',
                            'DATA', 'GenImage', 'CNN_synth_testset', 'ForenSynth',
                            'CSEN342', 'PROJECT', 'home'):
                parent_dirs[part] += 1

    # Check for face-related keywords
    face_keywords = {'face', 'celeb', 'ffhq', 'celebahq', 'lfw', 'deepfake',
                     'stargan', 'stylegan', 'progan', 'whichfaceisreal'}
    nature_keywords = {'nature', 'imagenet', 'lsun', 'coco', 'places'}
    object_keywords = {'car', 'cat', 'horse', 'zebra', 'orange', 'apple',
                       'bedroom', 'church', 'tower', 'bridge'}

    path_text = ' '.join(file_list[:50]).lower()
    domain_hints = []
    if any(kw in path_text for kw in face_keywords):
        domain_hints.append('faces')
    if any(kw in path_text for kw in nature_keywords):
        domain_hints.append('nature/scenes')
    if any(kw in path_text for kw in object_keywords):
        domain_hints.append('objects/scenes')

    return {
        'top_parent_dirs': dict(parent_dirs.most_common(8)),
        'inferred_domain': domain_hints or ['unknown'],
    }


@torch.no_grad()
def collect_logits_with_metadata(model, file_list, labels, transform, device,
                                  batch_size=128, workers=4):
    """Run inference and collect logits + image dimensions."""
    dataset = DiagnosticDataset(file_list, labels, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)

    all_logits = []
    all_labels = []
    all_widths = []
    all_heights = []

    for images, labs, ws, hs, idxs in loader:
        images = images.to(device)
        logits = model(images)
        all_logits.append(logits.squeeze(-1).cpu())
        all_labels.append(labs)
        all_widths.extend(ws.tolist())
        all_heights.extend(hs.tolist())

    return (torch.cat(all_logits), torch.cat(all_labels),
            np.array(all_widths), np.array(all_heights))


def compute_confidence_stats(logits, labels):
    """Detailed confidence distribution analysis."""
    probs = torch.sigmoid(logits).numpy()
    labels = labels.numpy()

    real_mask = labels == 0
    fake_mask = labels == 1

    real_probs = probs[real_mask]
    fake_probs = probs[fake_mask]

    # Histogram bins
    bins = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]

    real_hist = np.histogram(real_probs, bins=bins)[0] if len(real_probs) > 0 else []
    fake_hist = np.histogram(fake_probs, bins=bins)[0] if len(fake_probs) > 0 else []

    return {
        'real': {
            'mean': float(real_probs.mean()) if len(real_probs) > 0 else 0,
            'std': float(real_probs.std()) if len(real_probs) > 0 else 0,
            'median': float(np.median(real_probs)) if len(real_probs) > 0 else 0,
            'pct_above_05': float((real_probs >= 0.5).mean()) if len(real_probs) > 0 else 0,
            'pct_above_03': float((real_probs >= 0.3).mean()) if len(real_probs) > 0 else 0,
            'histogram': real_hist.tolist() if len(real_hist) > 0 else [],
        },
        'fake': {
            'mean': float(fake_probs.mean()) if len(fake_probs) > 0 else 0,
            'std': float(fake_probs.std()) if len(fake_probs) > 0 else 0,
            'median': float(np.median(fake_probs)) if len(fake_probs) > 0 else 0,
            'pct_below_05': float((fake_probs < 0.5).mean()) if len(fake_probs) > 0 else 0,
            'pct_below_03': float((fake_probs < 0.3).mean()) if len(fake_probs) > 0 else 0,
            'histogram': fake_hist.tolist() if len(fake_hist) > 0 else [],
        },
        'histogram_bins': [str(b) for b in bins],
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='EDA: Generator failure mode diagnosis')
    parser.add_argument('--sample', type=int, default=None,
                        help='Max images per generator (for speed)')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip_inference', action='store_true',
                        help='Skip model inference, only analyze image stats')
    args = parser.parse_args()

    print("=" * 70)
    print("  B7d EDA: Generator Failure Mode Diagnosis")
    print("=" * 70)

    generators = get_generators()
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
    ])

    # Load model if doing inference
    model = None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not args.skip_inference:
        print(f"\nLoading B7d model...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        cfg = ckpt.get('config', {})
        model = build_model(
            model_type=cfg.get('model_type', 'mlp'),
            pool_mode=cfg.get('pool_mode', 'patch_mean'),
            model_name='dinov2_vitl14_reg',
            mlp_hidden=cfg.get('mlp_hidden', 128),
        ).to(device)
        model_dict = model.state_dict()
        for k, v in ckpt['model_state_dict'].items():
            if k in model_dict:
                model_dict[k] = v
        model.load_state_dict(model_dict)
        model.eval()
        print("  Model loaded.")

    all_eda = {}

    for gen_name, gen_info in generators.items():
        print(f"\n{'─'*60}")
        print(f"  {gen_name} (source: {gen_info['src']})")
        print(f"{'─'*60}")

        real_files, fake_files = load_generator_files(gen_name, gen_info, args.sample)
        print(f"  Files: {len(real_files)} real, {len(fake_files)} fake")

        if len(real_files) == 0 and len(fake_files) == 0:
            print(f"  SKIPPED: no files found")
            continue

        eda = {'generator': gen_name, 'source': gen_info['src']}

        # ── 1. Image stats ──
        print(f"  Analyzing image properties...")
        real_stats = analyze_image_stats(real_files, 'real')
        fake_stats = analyze_image_stats(fake_files, 'fake')
        eda['image_stats'] = {'real': real_stats, 'fake': fake_stats}

        if real_stats:
            print(f"    Real: {real_stats['count']} imgs, "
                  f"{real_stats['width']['mean']:.0f}×{real_stats['height']['mean']:.0f} avg, "
                  f"{real_stats['file_size_kb']['mean']:.0f} KB avg")
        if fake_stats:
            print(f"    Fake: {fake_stats['count']} imgs, "
                  f"{fake_stats['width']['mean']:.0f}×{fake_stats['height']['mean']:.0f} avg, "
                  f"{fake_stats['file_size_kb']['mean']:.0f} KB avg")

        # ── 2. Domain analysis ──
        print(f"  Analyzing domain from paths...")
        real_domain = analyze_domain_from_paths(real_files) if real_files else {}
        fake_domain = analyze_domain_from_paths(fake_files) if fake_files else {}
        eda['domain'] = {'real': real_domain, 'fake': fake_domain}

        if real_domain:
            print(f"    Real domain hints: {real_domain.get('inferred_domain', '?')}")
            top_dirs = list(real_domain.get('top_parent_dirs', {}).keys())[:5]
            print(f"    Real path clues: {top_dirs}")
        if fake_domain:
            print(f"    Fake domain hints: {fake_domain.get('inferred_domain', '?')}")

        # ── 3. Model confidence analysis (if inference enabled) ──
        if model is not None and (real_files or fake_files):
            print(f"  Running inference...")
            file_list = real_files + fake_files
            labels = [0] * len(real_files) + [1] * len(fake_files)

            logits, labs, widths, heights = collect_logits_with_metadata(
                model, file_list, labels, transform, device,
                args.batch_size, args.workers
            )

            conf_stats = compute_confidence_stats(logits, labs)
            eda['confidence'] = conf_stats

            # Key diagnostic: overlap between real and fake probability distributions
            real_probs = torch.sigmoid(logits[labs == 0]).numpy()
            fake_probs = torch.sigmoid(logits[labs == 1]).numpy()

            # What fraction of real images have P(fake) > 0.1? (domain confusion)
            real_confused = (real_probs >= 0.1).mean() if len(real_probs) > 0 else 0
            # What fraction of fake images have P(fake) < 0.3? (undetectable fakes)
            fake_missed = (fake_probs < 0.3).mean() if len(fake_probs) > 0 else 0

            eda['diagnosis'] = {
                'real_confused_pct': float(real_confused) * 100,
                'fake_missed_pct': float(fake_missed) * 100,
                'separation': float(fake_probs.mean() - real_probs.mean())
                    if len(fake_probs) > 0 and len(real_probs) > 0 else 0,
            }

            print(f"    P(fake|real): mean={conf_stats['real']['mean']:.4f}, "
                  f"median={conf_stats['real']['median']:.4f}")
            print(f"    P(fake|fake): mean={conf_stats['fake']['mean']:.4f}, "
                  f"median={conf_stats['fake']['median']:.4f}")
            print(f"    Real confused (P>0.1): {real_confused*100:.1f}%")
            print(f"    Fakes missed (P<0.3):  {fake_missed*100:.1f}%")
            print(f"    Separation (gap):      {eda['diagnosis']['separation']:.4f}")

            # Resolution vs confidence correlation
            real_idx = (labs == 0).nonzero(as_tuple=True)[0].numpy()
            if len(real_idx) > 10:
                real_widths = widths[real_idx]
                real_sizes = real_widths * heights[real_idx]
                corr = np.corrcoef(real_sizes, real_probs)[0, 1]
                eda['diagnosis']['resolution_confidence_corr_real'] = float(corr)
                print(f"    Resolution↔P(fake) corr (real): {corr:.4f}")

        all_eda[gen_name] = eda

    # ── Summary comparison ──
    print(f"\n{'='*70}")
    print(f"  SUMMARY: Domain Shift Diagnosis")
    print(f"{'='*70}")
    print(f"\n{'Generator':<12} {'Source':<12} {'Real WxH':>14} {'Fake WxH':>14} "
          f"{'P(f|r)':>8} {'P(f|f)':>8} {'Sep':>7} {'Domain':>20}")
    print(f"{'-'*105}")

    for gen_name, eda in all_eda.items():
        rs = eda.get('image_stats', {}).get('real')
        fs = eda.get('image_stats', {}).get('fake')
        conf = eda.get('confidence', {})
        diag = eda.get('diagnosis', {})
        dom = eda.get('domain', {}).get('real', {}).get('inferred_domain', ['?'])

        r_wh = f"{rs['width']['mean']:.0f}×{rs['height']['mean']:.0f}" if rs else '—'
        f_wh = f"{fs['width']['mean']:.0f}×{fs['height']['mean']:.0f}" if fs else '—'
        pfr = f"{conf.get('real', {}).get('mean', 0):.4f}" if conf else '—'
        pff = f"{conf.get('fake', {}).get('mean', 0):.4f}" if conf else '—'
        sep = f"{diag.get('separation', 0):.4f}" if diag else '—'

        print(f"{gen_name:<12} {eda['source']:<12} {r_wh:>14} {f_wh:>14} "
              f"{pfr:>8} {pff:>8} {sep:>7} {', '.join(dom):>20}")

    # ── Save ──
    os.makedirs(RESULTS_PATH, exist_ok=True)
    out_path = os.path.join(RESULTS_PATH, 'eda_diagnosis.json')
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(out_path, 'w') as f:
        json.dump(all_eda, f, indent=2, default=convert)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()