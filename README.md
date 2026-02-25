# VIB-Net: AI-Generated Image Detection

Implementation of the VIB-Net baseline (Zhang et al., CVPR 2025) and an improved Multi-Scale Patch VIB variant for the COEN 342 Deep Learning group project.

## Project Structure

```
vib-net-project/
├── config.py       # Dataset paths, hyperparameters, test generator mappings
├── dataset.py      # Dataset loaders for GenImage and ForenSynths
├── models.py       # VIBNet baseline + MultiScalePatchVIB improved model
├── train.py        # Training script with validation, logging, checkpointing
├── eval.py         # Cross-generator evaluation with AP/ACC metrics
└── README.md       # This file
```

## Setup

### 1. Install dependencies

```bash
pip install torch torchvision numpy scikit-learn Pillow
pip install git+https://github.com/openai/CLIP.git   # OpenAI CLIP
```

### 2. Configure dataset paths

Edit `config.py` and set:
```python
GENIMAGE_ROOT = "/path/to/GenImage/GenImage"
FORENSYNTHS_ROOT = "/path/to/ForenSynth"
```

Expected structure:
```
GenImage/stable_diffusion_v_1_4/train/{ai,nature}/
ForenSynth/{category}/{0_real,1_fake}/
```

## Training

### Scheme 1: Train on Stable Diffusion v1.4

```bash
# Baseline VIB-Net (replicates paper)
python train.py --scheme 1 --model baseline

# Improved Multi-Scale Patch VIB
python train.py --scheme 1 --model improved
```

### Scheme 2: Train on ProGAN (ForenSynths)

```bash
python train.py --scheme 2 --model baseline
python train.py --scheme 2 --model improved
```

### Quick test run (small subset)

```bash
python train.py --scheme 1 --model baseline --max-samples 1000 --epochs 3
```

### Training options

| Flag | Description | Default |
|------|-------------|---------|
| `--scheme` | 1 = SD v1.4, 2 = ProGAN | required |
| `--model` | `baseline` or `improved` | required |
| `--epochs` | Number of training epochs | 20 |
| `--batch-size` | Batch size | 256 |
| `--lr` | Learning rate | 2e-4 |
| `--beta` | VIB β (baseline only) | 1e-3 |
| `--max-samples` | Cap training samples | all |
| `--resume` | Resume from checkpoint | - |
| `--device` | `auto`, `cuda`, `cpu` | auto |

## Evaluation

```bash
# Evaluate best checkpoint across all test generators
python eval.py --scheme 1 --model baseline --checkpoint path/to/best.pt

# Test specific generators only
python eval.py --scheme 1 --model baseline --checkpoint best.pt --generators SDv1.4 ADM ProGAN
```

Output: prints AP/ACC table and saves JSON results file.

## Models

### Baseline: VIBNet
Replicates Zhang et al. CVPR 2025.
- Frozen CLIP ViT-L/14 → 768-dim CLS token
- 3-layer MLP encoder → μ, σ (K=256 bottleneck)
- Reparameterization trick → z ~ N(μ, σ²)
- Linear classifier → real/fake
- Loss: BCE + β · KL(q(z|x) || N(0,I))
- ~2.3M trainable parameters

### Improved: MultiScalePatchVIB
Key improvements:
1. **Patch-level VIB**: operates on 256 spatial tokens (not just CLS), preserving local artifact information
2. **Pre-projection features**: uses 1024-dim features before CLIP's final projection (richer than 768-dim)
3. **Attention aggregation**: learnable multi-head attention to weight patch contributions
4. **Dual-stream**: local patches + global CLS, concatenated before classification
5. **Class-conditional prior**: learned N(μ_y, σ²_y) per class instead of fixed N(0,I)
6. **β-annealing**: ramps β from 1e-5 → 1e-3 over warmup period

## Metrics

Following the paper:
- **AP (Average Precision)**: threshold-independent, evaluates ranking quality
- **ACC (Accuracy)**: with decision threshold fixed at 0.5

## Baseline Targets (from paper)

| Scheme | Metric | VIB-Net (paper) |
|--------|--------|-----------------|
| 1 (SD v1.4) | mAP | 95.53% |
| 1 (SD v1.4) | ACC | 85.83% |
| 2 (ProGAN) | mAP | 93.14% |
| 2 (ProGAN) | ACC | 82.50% |

## Reference

Zhang et al., "Towards Universal AI-Generated Image Detection by Variational Information Bottleneck Network", CVPR 2025.
- Paper: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2025/)
- Code: https://github.com/oceanzhf/VIBAIGCDetect