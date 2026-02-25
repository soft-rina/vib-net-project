"""
B9: Dual-Backbone Feature Ensemble for AI-Generated Image Detection.

Combines two frozen backbones with complementary strengths:
  - CLIP ViT-L/14 (768-d CLS token) — strong on CNN_synth generators
  - DINOv3 ViT-L/16 (1024-d patch_mean) — strong on GenImage/diffusion

Architecture:
  Input image (224×224)
    ├── CLIP ViT-L/14 (frozen) → CLS token → 768-d
    └── DINOv3 ViT-L/16 (frozen) → patch_mean → 1024-d
    → Concatenate → 1792-d
    → MLP(1792, 256) → ReLU → Linear(256, 1) → logit

Only the MLP head trains (~460K params). Both backbones are frozen.

CLIP uses its own normalization, DINOv3 uses ImageNet normalization.
The dataset returns two differently-normalized tensors; the model's
forward() takes (x_clip, x_dino) directly.

No VIB module — VIB helps CLIP but hurts DINOv3, and the goal is to
test backbone complementarity cleanly with a simple shared head.

DINOv3 (Siméoni et al., arXiv 2508.10104, Aug 2025) is Meta's official
successor to DINOv2. Loaded via HuggingFace Transformers from
facebook/dinov3-vitl16-pretrain-lvd1689m, embed_dim=1024, patch_size=16.

Requires: pip install transformers>=4.56.0
Requires: HuggingFace login + accepted gated access for facebook/dinov3-vitl16-pretrain-lvd1689m
"""

from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Normalization constants
# ============================================================

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

DINOV2_MEAN = [0.485, 0.456, 0.406]
DINOV2_STD  = [0.229, 0.224, 0.225]

# Default HuggingFace model ID for DINOv3 ViT-L/16
DINOV3_MODEL_ID = 'facebook/dinov3-vitl16-pretrain-lvd1689m'


# ============================================================
# CLIP Feature Extractor
# ============================================================

class CLIPExtractor(nn.Module):
    """
    Frozen CLIP ViT-L/14 visual encoder.

    Loads from authors' checkpoint (which bundles CLIP + VIB weights).
    Strips the VIB/classifier keys, builds the CLIP model from state dict,
    and returns the 768-d projected CLS token.

    The CLIP model internally converts inputs to fp16.
    Output is cast back to fp32 for concatenation with DINOv3 features.

    Args:
        clip_ckpt_path: Path to authors' checkpoint (.pt file)
    """
    def __init__(self, clip_ckpt_path=None):
        super().__init__()
        if clip_ckpt_path is None:
            clip_ckpt_path = os.path.expanduser(
                '~/CSEN342/PROJECT/checkpoints/authors_sd_v14.pt'
            )

        print(f"  Loading CLIP ViT-L/14 from {clip_ckpt_path}...")

        # Load checkpoint and extract CLIP visual weights
        ckpt = torch.load(clip_ckpt_path, map_location='cpu', weights_only=False)
        clip_state = ckpt['model']

        # Strip 'model.' prefix from CLIPModel wrapper,
        # exclude VIB/classifier keys (fc_, decode, dropout)
        visual_state = {}
        for key, val in clip_state.items():
            if key.startswith('model.'):
                visual_state[key[6:]] = val
            elif not key.startswith(('fc_', 'decode', 'dropout')):
                visual_state[key] = val

        # Build CLIP model from state dict
        sys.path.insert(0, os.path.expanduser('~/CSEN342/PROJECT/VIBAIGCDetect'))
        from models.clip.model import build_model as build_clip
        self.clip_model = build_clip(visual_state)

        # Freeze all parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        self.output_dim = 768  # CLIP ViT-L/14 projects CLS to 768-d

    @torch.no_grad()
    def forward(self, x):
        """
        Extract CLIP visual features.

        Args:
            x: [B, 3, 224, 224] CLIP-normalized input images

        Returns:
            features: [B, 768] projected CLS token (fp32)
        """
        # CLIP weights are fp16; encode_image() casts input via image.type(self.dtype)
        # but we call .visual() directly, so we must cast manually
        features = self.clip_model.visual(x.half())  # [B, 768] fp16
        return features.float()  # Cast to fp32


# ============================================================
# DINOv3 Feature Extractor (HuggingFace Transformers)
# ============================================================

class DINOv3Extractor(nn.Module):
    """
    Frozen DINOv3 ViT-L/16 feature extractor.

    Loaded via HuggingFace Transformers from the official Meta release.
    ViT-L/16: embed_dim=1024, patch_size=16, 196 patch tokens for 224×224,
    4 register tokens, MLP FFN, RoPE.

    Token layout in last_hidden_state: [CLS, reg1, reg2, reg3, reg4, patch1, ..., patch196]

    Args:
        model_name: HuggingFace model ID
    """
    def __init__(self, model_name=DINOV3_MODEL_ID):
        super().__init__()
        from transformers import AutoModel

        print(f"  Loading DINOv3 from HuggingFace: {model_name}...")
        self.backbone = AutoModel.from_pretrained(model_name)

        # Freeze all backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.embed_dim = self.backbone.config.hidden_size  # 1024
        self.num_register_tokens = self.backbone.config.num_register_tokens  # 4
        print(f"  DINOv3 loaded: embed_dim={self.embed_dim}, "
              f"patch_size=16, register_tokens={self.num_register_tokens}")

    @torch.no_grad()
    def forward(self, x):
        """
        Extract features from DINOv3.

        Args:
            x: [B, 3, 224, 224] ImageNet-normalized input images

        Returns:
            cls_token:    [B, 1024] CLS token
            patch_tokens: [B, 196, 1024] patch tokens (no CLS, no registers)
        """
        outputs = self.backbone(pixel_values=x)
        last_hidden = outputs.last_hidden_state  # [B, 201, 1024]
        # Token layout: [CLS, reg1, reg2, reg3, reg4, patch1, ..., patch196]
        cls_token = last_hidden[:, 0]  # [B, 1024]
        patch_tokens = last_hidden[:, 1 + self.num_register_tokens:]  # [B, 196, 1024]
        return cls_token, patch_tokens


# ============================================================
# Dual-Backbone Ensemble
# ============================================================

class DualBackboneEnsemble(nn.Module):
    """
    B9: Dual-backbone ensemble combining CLIP + DINOv3 features.

    Architecture:
      CLIP ViT-L/14 (frozen) → 768-d CLS token
      DINOv3 ViT-L/16 (frozen) → 1024-d patch_mean
      Concatenate → 1792-d
      MLP(1792, 256) → ReLU → Linear(256, 1) → logit

    forward() takes TWO differently-normalized tensors:
      x_clip: CLIP-normalized [B, 3, 224, 224]
      x_dino: ImageNet-normalized [B, 3, 224, 224]

    Only the MLP head is trainable (~460K params).

    Args:
        clip_ckpt_path: Path to authors' CLIP checkpoint
        dino_model_name: HuggingFace model ID for DINOv3
        mlp_hidden: MLP hidden dimension (default 256)
    """
    def __init__(self, clip_ckpt_path=None, dino_model_name=DINOV3_MODEL_ID,
                 mlp_hidden=256):
        super().__init__()

        # CLIP branch: 768-d output
        self.clip_encoder = CLIPExtractor(clip_ckpt_path=clip_ckpt_path)
        self.clip_dim = self.clip_encoder.output_dim  # 768

        # DINOv3 branch: 1024-d output (patch_mean pooling)
        self.dino_encoder = DINOv3Extractor(model_name=dino_model_name)
        self.dino_dim = self.dino_encoder.embed_dim  # 1024

        # Concatenated dimension
        self.concat_dim = self.clip_dim + self.dino_dim  # 1792

        # MLP head: 1792 → 256 → 1
        self.head = nn.Sequential(
            nn.Linear(self.concat_dim, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, 1),
        )

        trainable = self.count_trainable_params()
        print(f"\n  DualBackboneEnsemble built:")
        print(f"    CLIP output:  {self.clip_dim}-d (CLS token)")
        print(f"    DINOv3 output: {self.dino_dim}-d (patch_mean)")
        print(f"    Concat dim:   {self.concat_dim}-d")
        print(f"    MLP hidden:   {mlp_hidden}")
        print(f"    Trainable params: {trainable:,}")

    def forward(self, x_clip, x_dino):
        """
        Forward pass with two differently-normalized inputs.

        Args:
            x_clip: [B, 3, 224, 224] CLIP-normalized images
            x_dino: [B, 3, 224, 224] ImageNet-normalized images

        Returns:
            logits: [B, 1]
        """
        # CLIP branch: 768-d CLS token (already fp32 from CLIPExtractor)
        clip_features = self.clip_encoder(x_clip)  # [B, 768]

        # DINOv3 branch: 1024-d patch mean
        cls_token, patch_tokens = self.dino_encoder(x_dino)
        dino_features = patch_tokens.mean(dim=1)  # [B, 1024]

        # Concatenate and classify
        combined = torch.cat([clip_features, dino_features], dim=1)  # [B, 1792]
        logits = self.head(combined)  # [B, 1]

        return logits

    def get_trainable_params(self):
        """Return only MLP head parameters (both backbones frozen)."""
        params = []
        for name, param in self.named_parameters():
            if 'clip_encoder' not in name and 'dino_encoder' not in name:
                params.append(param)
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())


# ============================================================
# Loss function
# ============================================================

def linear_loss(logits, labels):
    """BCE loss (no VIB, no KL term)."""
    return F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels.float())


# ============================================================
# Quick test
# ============================================================

if __name__ == '__main__':
    print("B9: Dual-Backbone Ensemble Architecture Test")
    print("=" * 60)

    model = DualBackboneEnsemble()

    trainable = model.count_trainable_params()
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    print(f"\n  Trainable: {trainable:,}")
    print(f"  Frozen:    {frozen:,}")
    print(f"  Total:     {total:,}")

    # Test forward pass
    model.eval()
    dummy_clip = torch.randn(2, 3, 224, 224)
    dummy_dino = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(dummy_clip, dummy_dino)
    print(f"  Output logits: {logits.shape}")
    print("  OK")