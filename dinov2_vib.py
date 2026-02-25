"""
DINOv2-VIB with Patch Token Pooling Modes.

Motivated by findings from "DINOv3 as Zero-Shot AI-Generated Image Detector"
(arXiv 2511.22471): patch tokens carry more discriminative signal for real/fake
detection than the CLS token alone. DINOv3/DINOv2 capture structural consistency
of real images via global, low-frequency cues spread across spatial tokens.

The original B3 experiment (DINOv2-VIB with CLS only) eliminated the catastrophic
fake accuracy collapse seen in all CLIP-based models, but had lower overall AP
(78.83% vs 95.20% baseline). This may be because CLS discards spatial signal.

Pool modes:
  cls:        CLS token only (1024-d) — original B3 behavior
  patch_mean: Average-pool all 256 patch tokens → 1024-d
  patch_topk: Score patches, keep top-K, average → 1024-d
              (simplified Fisher-Guided Token Selection from arXiv 2511.22471)
  cls_patch:  Concatenate [CLS ‖ patch_mean] → 2048-d → project → 1024-d

All modes feed into the same VIB module → classifier.

Architecture:
  DINOv2 ViT-L/14 (frozen)
    → pool_mode selection → feature (1024-d)
    → VIB module: dropout → fc1(1024→1024) → relu → fc2(1024→1024) → relu
                  → fc3(1024→2k) → μ,σ → z(k) → classifier(k→1)

Usage:
  model = DINOv2VIB(pool_mode='patch_mean')  # default patch_mean

Backward-compatible: pool_mode='cls' matches existing B3 checkpoints.
"""

import os
import sys
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Constants
# ============================================================

DINOV2_MEAN = [0.485, 0.456, 0.406]
DINOV2_STD = [0.229, 0.224, 0.225]


# ============================================================
# DINOv2 loading with Python 3.9 compatibility fix
# ============================================================

def patch_dinov2_for_python39():
    """Patch DINOv2 hub files for Python 3.9 compatibility.

    DINOv2 uses PEP 604 type unions (X | Y) which require Python 3.10+.
    This patches all .py files in the cached hub directory with
    `from __future__ import annotations` to enable deferred evaluation.
    """
    hub_dir = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
    if not os.path.isdir(hub_dir):
        return  # not yet downloaded

    for py_file in glob.glob(os.path.join(hub_dir, '**', '*.py'), recursive=True):
        try:
            with open(py_file, 'r') as f:
                content = f.read()
            if 'from __future__ import annotations' not in content:
                with open(py_file, 'w') as f:
                    f.write('from __future__ import annotations\n' + content)
        except Exception:
            pass


def load_dinov2(model_name='dinov2_vitl14', device='cpu'):
    """Load DINOv2 model from torch hub with Python 3.9 fix."""
    # First attempt — may trigger download
    try:
        model = torch.hub.load('facebookresearch/dinov2', model_name)
    except (SyntaxError, TypeError):
        # Python 3.9 compatibility issue — patch and retry
        patch_dinov2_for_python39()
        model = torch.hub.load('facebookresearch/dinov2', model_name)

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    return model


# ============================================================
# Patch Token Selection
# ============================================================

class PatchScorer(nn.Module):
    """Lightweight MLP that scores each patch token for selection.

    Used in 'patch_topk' mode to identify the most informative
    spatial locations for real/fake discrimination.

    Inspired by Fisher-Guided Token Selection (FGTS) from
    arXiv 2511.22471, but uses a learnable scorer instead of
    Fisher information (which requires label access at test time).
    """

    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patch_tokens, k=64):
        """Score patches and return top-K averaged.

        Args:
            patch_tokens: [B, N, D] where N=256, D=1024
            k: number of top patches to keep
        Returns:
            pooled: [B, D] average of top-K scoring patches
            scores: [B, N] raw scores (for logging/visualization)
        """
        scores = self.scorer(patch_tokens).squeeze(-1)      # [B, N]
        _, topk_idx = scores.topk(k, dim=1)                  # [B, k]

        # Gather top-K tokens
        topk_idx_expand = topk_idx.unsqueeze(-1).expand(-1, -1, patch_tokens.shape[-1])
        topk_tokens = torch.gather(patch_tokens, 1, topk_idx_expand)  # [B, k, D]

        pooled = topk_tokens.mean(dim=1)  # [B, D]
        return pooled, scores


# ============================================================
# DINOv2-VIB Model
# ============================================================

class DINOv2VIB(nn.Module):
    """DINOv2 backbone + VIB bottleneck with configurable token pooling.

    Args:
        pool_mode: How to aggregate DINOv2 tokens.
            'cls':        CLS token only (original B3)
            'patch_mean': Average all patch tokens
            'patch_topk': Learnable top-K patch selection
            'cls_patch':  Concatenate CLS + patch_mean, project down
        k:          Bottleneck dimension (default 256)
        dropout:    Dropout rate before VIB (default 0.5)
        topk:       Number of patches for 'patch_topk' mode (default 64)
        dinov2_model: Model name for torch.hub (default 'dinov2_vitl14')
    """

    def __init__(self, pool_mode='patch_mean', k=256, dropout=0.5,
                 topk=64, dinov2_model='dinov2_vitl14'):
        super().__init__()

        self.pool_mode = pool_mode
        self.k = k
        self.topk = topk
        self.dinov2_model_name = dinov2_model

        # DINOv2 ViT-L/14: embed_dim=1024, 256 patches from 224/14=16 grid
        self.embed_dim = 1024  # ViT-L/14

        # Load DINOv2 (frozen)
        self.backbone = load_dinov2(dinov2_model)

        # Pool-mode specific layers
        if pool_mode == 'patch_topk':
            self.patch_scorer = PatchScorer(self.embed_dim, hidden_dim=256)
        elif pool_mode == 'cls_patch':
            # Project [CLS ‖ patch_mean] (2048-d) → 1024-d
            self.cls_patch_proj = nn.Sequential(
                nn.Linear(self.embed_dim * 2, self.embed_dim),
                nn.ReLU(inplace=True),
            )

        # VIB module — takes 1024-d input (DINOv2 native dim, no projection needed)
        self.dropout = nn.Dropout(dropout)
        self.fc_1 = nn.Linear(self.embed_dim, 1024)
        self.fc_2 = nn.Linear(1024, 1024)
        self.fc_3 = nn.Linear(1024, k * 2)  # → μ(k) + σ(k)

        # Classifier
        self.decode = nn.Linear(k, 1)

    def extract_features(self, x):
        """Extract CLS and patch tokens from DINOv2.

        Uses forward_features() to get both CLS and spatial tokens.

        Args:
            x: [B, 3, 224, 224] input images (ImageNet-normalized)
        Returns:
            cls_token:    [B, 1024]
            patch_tokens: [B, 256, 1024]
        """
        with torch.no_grad():
            out = self.backbone.forward_features(x)
            cls_token = out['x_norm_clstoken']        # [B, 1024]
            patch_tokens = out['x_norm_patchtokens']   # [B, 256, 1024]

        return cls_token.float(), patch_tokens.float()

    def pool_features(self, cls_token, patch_tokens):
        """Apply pool_mode to get a single feature vector.

        Args:
            cls_token:    [B, 1024]
            patch_tokens: [B, 256, 1024]
        Returns:
            features: [B, 1024]
            aux:      dict with mode-specific extras (scores, etc.)
        """
        aux = {}

        if self.pool_mode == 'cls':
            features = cls_token

        elif self.pool_mode == 'patch_mean':
            features = patch_tokens.mean(dim=1)  # [B, 1024]

        elif self.pool_mode == 'patch_topk':
            features, scores = self.patch_scorer(patch_tokens, k=self.topk)
            aux['patch_scores'] = scores

        elif self.pool_mode == 'cls_patch':
            patch_mean = patch_tokens.mean(dim=1)
            combined = torch.cat([cls_token, patch_mean], dim=-1)  # [B, 2048]
            features = self.cls_patch_proj(combined)                # [B, 1024]

        else:
            raise ValueError(f"Unknown pool_mode: {self.pool_mode}")

        return features, aux

    def forward(self, x):
        """Forward pass.

        Args:
            x: [B, 3, 224, 224]
        Returns:
            logits: [B, 1]
            kl_div: scalar KL divergence
        """
        cls_token, patch_tokens = self.extract_features(x)
        features, aux = self.pool_features(cls_token, patch_tokens)

        # VIB module
        features = self.dropout(features)
        features = F.relu(self.fc_1(features))
        features = F.relu(self.fc_2(features))
        statistics = self.fc_3(features)

        mu = statistics[:, :self.k]
        std = F.softplus(statistics[:, self.k:] - 5, beta=1)

        # Reparameterization
        if self.training:
            z = mu + std * torch.randn_like(std)
        else:
            z = mu

        logits = self.decode(z)

        # KL divergence: KL(N(μ,σ²) || N(0,1))
        kl_div = 0.5 * (mu.pow(2) + std.pow(2)
                        - 2 * torch.log(std + 1e-8) - 1).sum(dim=1).mean()

        return logits, kl_div

    def trainable_parameters(self):
        """Return only trainable parameters (everything except DINOv2)."""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {
            'trainable': trainable,
            'frozen': total - trainable,
            'total': total,
        }


# ============================================================
# Loss
# ============================================================

class VIBLoss(nn.Module):
    """BCE + β·KL loss for VIB training."""

    def __init__(self, beta=1e-3):
        super().__init__()
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, labels, kl_div):
        bce_loss = self.bce(logits.squeeze(-1), labels.float())
        total = bce_loss + self.beta * kl_div
        return total, bce_loss, kl_div


# ============================================================
# Quick architecture test
# ============================================================

if __name__ == '__main__':
    print("DINOv2-VIB Architecture Test")
    print("=" * 50)

    for mode in ['cls', 'patch_mean', 'patch_topk', 'cls_patch']:
        print(f"\npool_mode = '{mode}'")
        try:
            model = DINOv2VIB(pool_mode=mode, k=256, topk=64)
            counts = model.count_parameters()
            print(f"  Trainable: {counts['trainable']:,}")
            print(f"  Frozen:    {counts['frozen']:,}")

            # Test forward pass
            dummy = torch.randn(2, 3, 224, 224)
            model.eval()
            with torch.no_grad():
                logits, kl = model(dummy)
            print(f"  Logits: {logits.shape}, KL: {kl.item():.4f}")
            print(f"  ✓ OK")
        except Exception as e:
            print(f"  ✗ Error: {e}")

    # List trainable modules for patch_topk
    print("\n\nTrainable modules (patch_topk):")
    model = DINOv2VIB(pool_mode='patch_topk', k=256)
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {list(param.shape)}")