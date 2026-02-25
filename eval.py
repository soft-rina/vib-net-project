"""
Evaluation script for VIB-Net models.
Tests trained models across multiple generators, computing AP and ACC.

Usage:
    # Evaluate baseline model trained on Scheme 1
    python eval.py --scheme 1 --model baseline --checkpoint path/to/best.pt

    # Evaluate improved model trained on Scheme 2, limit test samples
    python eval.py --scheme 2 --model improved --checkpoint path/to/best.pt --max-test 2000

    # Quick eval on specific generators
    python eval.py --scheme 1 --model baseline --checkpoint best.pt --generators SDv1.4 ADM ProGAN
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, accuracy_score

from config import (
    SCHEME1_CONFIG, SCHEME2_CONFIG, SCHEME1_TEST_GENERATORS, SCHEME2_TEST_GENERATORS,
    BASELINE_MODEL_CONFIG, IMPROVED_MODEL_CONFIG,
    GENIMAGE_ROOT, FORENSYNTHS_ROOT,
)
from dataset import (
    get_transforms, GenImageDataset, ForenSynthsDataset, GeneratorTestDataset,
)
from vib_models import VIBNet, MultiScalePatchVIB


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate VIB-Net models')
    parser.add_argument('--scheme', type=int, required=True, choices=[1, 2])
    parser.add_argument('--model', type=str, required=True,
                        choices=['baseline', 'improved'])
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-test', type=int, default=None,
                        help='Max test samples per generator')
    parser.add_argument('--generators', nargs='+', default=None,
                        help='Specific generators to test (default: all)')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results JSON to this path')
    return parser.parse_args()


def get_device(device_str):
    if device_str == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')
    return torch.device(device_str)


def build_model(model_config, device):
    """Build model from config (same as train.py)."""
    if model_config['model_type'] == 'baseline':
        model = VIBNet(
            clip_model_name=model_config['clip_model'],
            bottleneck_dim=model_config['bottleneck_dim'],
            hidden_dim=model_config['hidden_dim'],
        )
    else:
        model = MultiScalePatchVIB(
            clip_model_name=model_config['clip_model'],
            patch_bottleneck_dim=model_config['patch_bottleneck_dim'],
            global_bottleneck_dim=model_config['global_bottleneck_dim'],
            hidden_dim=model_config['hidden_dim'],
            num_heads=model_config['num_heads'],
            use_class_conditional_prior=model_config['use_class_conditional_prior'],
        )
    model = model.to(device)
    return model


def load_model(model, checkpoint_path, device):
    """Load trained weights into model."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_dict = model.state_dict()
    loaded = 0
    for k, v in ckpt['model_state_dict'].items():
        if k in model_dict:
            model_dict[k] = v
            loaded += 1
    model.load_state_dict(model_dict)
    epoch = ckpt.get('epoch', '?')
    print(f"Loaded checkpoint from epoch {epoch} ({loaded} parameter tensors)")
    return model


def create_test_loader(generator_name, source, generator_folder,
                       batch_size, num_workers, max_samples):
    """Create a DataLoader for a single test generator."""
    transform = get_transforms('test')

    if source == 'genimage':
        dataset = GenImageDataset(
            root=GENIMAGE_ROOT,
            generator=generator_folder,
            split='val',
            transform=transform,
            max_samples=max_samples,
        )
    elif source == 'forensynths':
        dataset = ForenSynthsDataset(
            root=FORENSYNTHS_ROOT,
            split='val',
            transform=transform,
        )
        # If max_samples is set, randomly subsample
        if max_samples and len(dataset) > max_samples:
            indices = torch.randperm(len(dataset))[:max_samples]
            dataset = torch.utils.data.Subset(dataset, indices)
    else:
        raise ValueError(f"Unknown source: {source}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader, len(dataset) if not isinstance(dataset, torch.utils.data.Subset) else max_samples


@torch.no_grad()
def evaluate_generator(model, loader, device, model_type):
    """Evaluate model on a single generator's test set."""
    model.eval()
    all_probs = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)

        if model_type == 'baseline':
            logits, _, _ = model(images)
        else:
            logits, _, _, _ = model(images)

        probs = torch.sigmoid(logits.squeeze(-1))
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    # AP (threshold-independent)
    try:
        ap = average_precision_score(all_labels, all_probs) * 100
    except ValueError:
        ap = 0.0  # edge case: all same label

    # ACC (threshold=0.5, per paper)
    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100

    return {
        'ap': ap,
        'acc': acc,
        'n_samples': len(all_labels),
        'n_real': int((all_labels == 0).sum()),
        'n_fake': int((all_labels == 1).sum()),
        'mean_prob': float(all_probs.mean()),
    }


def print_results_table(results, scheme):
    """Print results in a formatted table matching the paper layout."""
    # Categorize generators
    if scheme == 1:
        diffusion = ['SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM']
        gans = ['ProGAN']
    else:
        gans = ['ProGAN']
        diffusion = ['SDv1.4', 'SDv1.5', 'ADM', 'GLIDE', 'Midjourney', 'Wukong', 'VQDM', 'BigGAN']

    all_gens = [g for g in list(results.keys())]

    # Header
    print(f"\n{'='*80}")
    print(f"  Results — Scheme {scheme}")
    print(f"{'='*80}")

    # AP Table
    print(f"\n{'Generator':<15} {'AP (%)':>10} {'ACC (%)':>10} {'Samples':>10}")
    print(f"{'-'*45}")

    aps = []
    accs = []
    gen_aps = {'diffusion': [], 'gan': []}

    for gen_name in all_gens:
        r = results[gen_name]
        print(f"{gen_name:<15} {r['ap']:>10.2f} {r['acc']:>10.2f} {r['n_samples']:>10,}")
        aps.append(r['ap'])
        accs.append(r['acc'])

        if gen_name in diffusion:
            gen_aps['diffusion'].append(r['ap'])
        elif gen_name in gans:
            gen_aps['gan'].append(r['ap'])

    print(f"{'-'*45}")
    print(f"{'Average':<15} {np.mean(aps):>10.2f} {np.mean(accs):>10.2f}")

    if gen_aps['diffusion']:
        print(f"{'Avg Diffusion':<15} {np.mean(gen_aps['diffusion']):>10.2f}")
    if gen_aps['gan']:
        print(f"{'Avg GAN':<15} {np.mean(gen_aps['gan']):>10.2f}")

    print()


def main():
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {device}")

    # Model config
    model_config = (BASELINE_MODEL_CONFIG.copy() if args.model == 'baseline'
                    else IMPROVED_MODEL_CONFIG.copy())

    # Test generators
    test_gens = SCHEME1_TEST_GENERATORS if args.scheme == 1 else SCHEME2_TEST_GENERATORS

    # Filter if specific generators requested
    if args.generators:
        test_gens = {k: v for k, v in test_gens.items() if k in args.generators}
        if not test_gens:
            print(f"ERROR: None of {args.generators} found in scheme {args.scheme} test set.")
            print(f"Available: {list(SCHEME1_TEST_GENERATORS.keys() if args.scheme == 1 else SCHEME2_TEST_GENERATORS.keys())}")
            sys.exit(1)

    # Build and load model
    print(f"Building model: {model_config['name']}")
    model = build_model(model_config, device)
    model = load_model(model, args.checkpoint, device)
    model.eval()

    # Evaluate each generator
    results = {}
    for gen_name, (source, gen_folder) in test_gens.items():
        print(f"\nEvaluating: {gen_name} (source={source})")

        try:
            loader, n_samples = create_test_loader(
                gen_name, source, gen_folder,
                args.batch_size, args.num_workers, args.max_test,
            )
            metrics = evaluate_generator(model, loader, device,
                                         model_config['model_type'])
            results[gen_name] = metrics
            print(f"  AP: {metrics['ap']:.2f}% | ACC: {metrics['acc']:.2f}% | "
                  f"Samples: {metrics['n_samples']:,}")
        except Exception as e:
            print(f"  ERROR: {e}")
            results[gen_name] = {'ap': 0.0, 'acc': 0.0, 'n_samples': 0, 'error': str(e)}

    # Print summary table
    print_results_table(results, args.scheme)

    # Save results
    output_path = args.output
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(args.checkpoint),
            f"eval_scheme{args.scheme}_results.json"
        )
    with open(output_path, 'w') as f:
        json.dump({
            'scheme': args.scheme,
            'model': model_config['name'],
            'checkpoint': args.checkpoint,
            'results': results,
            'mean_ap': np.mean([r['ap'] for r in results.values()]),
            'mean_acc': np.mean([r['acc'] for r in results.values()]),
        }, f, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == '__main__':
    main()