"""
DINOv3 ViT-L/16 Linear Probe & VIB for AI-Generated Image Detection (B7).

Hypothesis: The VIB module's ~4M trainable parameters are a liability under
single-source training. A minimal linear probe on DINOv3 ViT-L features should
generalize better because it physically cannot memorize generator-specific patterns.

Two model types:
  B7a (linear): DINOv3 ViT-L/16 (frozen) → pool → Linear(1024, 1)
      ~1,025 trainable params. Cannot overfit.
  B7b (vib):    DINOv3 ViT-L/16 (frozen) → pool → VIB(1024→1024→256) → Linear(256, 1)
      ~3.6M trainable params. Same VIB as all other experiments.

Pool modes:
  patch_mean: Average all 196 patch tokens (primary — zero extra params)
  cls:        CLS token only (comparison with B3)
  patch_topk: Learnable scorer picks top-K most discriminative tokens

DINOv3 (Siméoni et al., arXiv 2508.10104, Aug 2025) is Meta's official successor
to DINOv2. Trained at 6x model scale and 12x data scale vs DINOv2.
Uses dinov3_vitl16 via HuggingFace Transformers, embed_dim=1024, patch_size=16.

For a 224×224 image: 1 CLS + 4 register + 196 patch = 201 tokens.
(DINOv2 used patch_size=14 → 256 patches; DINOv3 uses patch_size=16 → 196 patches.)

Requires: pip install transformers>=4.56.0
Requires: HuggingFace login + accepted gated access for facebook/dinov3-vitl16-pretrain-lvd1689m
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default HuggingFace model ID for DINOv3 ViT-L/16
DINOV3_MODEL_ID = 'facebook/dinov3-vitl16-pretrain-lvd1689m'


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
# Pooling modules
# ============================================================

class PatchMeanPool(nn.Module):
    """Average all patch tokens. Zero extra params."""
    def forward(self, cls_token, patch_tokens):
        return patch_tokens.mean(dim=1)  # [B, D]


class CLSPool(nn.Module):
    """Use CLS token only (comparison with B3)."""
    def forward(self, cls_token, patch_tokens):
        return cls_token  # [B, D]


class PatchTopKPool(nn.Module):
    """
    Learnable scorer picks top-K most discriminative patch tokens,
    then averages them. Adds minimal extra params (one linear scorer).

    Args:
        embed_dim: Feature dimension (1024 for ViT-L)
        top_k: Number of top patches to select (default 49 = 25% of 196)
    """
    def __init__(self, embed_dim, top_k=49):
        super().__init__()
        self.top_k = top_k
        self.scorer = nn.Linear(embed_dim, 1)

    def forward(self, cls_token, patch_tokens):
        # Score each patch token
        scores = self.scorer(patch_tokens).squeeze(-1)  # [B, N]

        if self.training:
            # Soft top-k via Gumbel-softmax-like weighting for differentiability
            weights = F.softmax(scores, dim=-1)  # [B, N]
            # Zero out all but top-k
            _, top_idx = scores.topk(self.top_k, dim=-1)  # [B, K]
            mask = torch.zeros_like(scores)
            mask.scatter_(1, top_idx, 1.0)
            weights = weights * mask
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
            pooled = (patch_tokens * weights.unsqueeze(-1)).sum(dim=1)  # [B, D]
        else:
            # Hard top-k at inference
            _, top_idx = scores.topk(self.top_k, dim=-1)  # [B, K]
            top_idx_expanded = top_idx.unsqueeze(-1).expand(-1, -1, patch_tokens.size(-1))
            selected = torch.gather(patch_tokens, 1, top_idx_expanded)  # [B, K, D]
            pooled = selected.mean(dim=1)  # [B, D]

        return pooled


def get_pool_module(pool_mode, embed_dim):
    """Factory for pooling modules."""
    if pool_mode == 'patch_mean':
        return PatchMeanPool()
    elif pool_mode == 'cls':
        return CLSPool()
    elif pool_mode == 'patch_topk':
        return PatchTopKPool(embed_dim)
    else:
        raise ValueError(f"Unknown pool_mode: {pool_mode}")


# ============================================================
# DINOv3 Linear Probe (B7a)
# ============================================================

class DINOv3LinearProbe(nn.Module):
    """
    B7a: DINOv3 ViT-L/16 (frozen) -> pool -> Linear(1024, 1).
    ~1,025 trainable parameters. Cannot overfit.
    forward() returns logits only (no KL term — pure BCE training).

    Args:
        model_name: HuggingFace model ID
        pool_mode: 'patch_mean', 'cls', or 'patch_topk'
    """
    def __init__(self, model_name=DINOV3_MODEL_ID, pool_mode='patch_mean'):
        super().__init__()
        self.feature_extractor = DINOv3Extractor(model_name=model_name)
        self.embed_dim = self.feature_extractor.embed_dim
        self.pool_mode = pool_mode

        self.pool = get_pool_module(pool_mode, self.embed_dim)
        self.classifier = nn.Linear(self.embed_dim, 1)

    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224]
        Returns:
            logits: [B, 1]
        """
        cls_token, patch_tokens = self.feature_extractor(x)
        pooled = self.pool(cls_token, patch_tokens)  # [B, 1024]
        logits = self.classifier(pooled)              # [B, 1]
        return logits

    def get_trainable_params(self):
        """Return only parameters that should be trained (everything except backbone)."""
        params = []
        for name, param in self.named_parameters():
            if 'feature_extractor' not in name:
                params.append(param)
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())

# ============================================================
# DINOv3 MLP Head (B7d — middle ground)
# ============================================================

class DINOv3MLP(nn.Module):
    """
    B7d: DINOv3 ViT-L/16 (frozen) -> pool -> MLP -> classifier.

    Middle ground between linear probe (1K params, underfits some generators)
    and VIB (3.6M params, overfits to training generator).

    Architecture: pool(1024) -> Linear(1024, hidden) -> ReLU -> Linear(hidden, 1)
    Default hidden=128 -> ~131K trainable params (128x linear, 27x less than VIB).

    forward() returns logits only (no KL term — pure BCE training, same as linear).

    Args:
        model_name: HuggingFace model ID
        pool_mode: 'patch_mean', 'cls', or 'patch_topk'
        mlp_hidden: Hidden layer dimension (default 128)
    """
    def __init__(self, model_name=DINOV3_MODEL_ID, pool_mode='patch_mean',
                 mlp_hidden=128):
        super().__init__()
        self.feature_extractor = DINOv3Extractor(model_name=model_name)
        self.embed_dim = self.feature_extractor.embed_dim
        self.pool_mode = pool_mode

        self.pool = get_pool_module(pool_mode, self.embed_dim)
        self.head = nn.Sequential(
            nn.Linear(self.embed_dim, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, x):
        cls_token, patch_tokens = self.feature_extractor(x)
        pooled = self.pool(cls_token, patch_tokens)
        logits = self.head(pooled)
        return logits

    def get_trainable_params(self):
        params = []
        for name, param in self.named_parameters():
            if 'feature_extractor' not in name:
                params.append(param)
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())
    

# ============================================================
# DINOv3 VIB (comparison model)
# ============================================================

class DINOv3VIB(nn.Module):
    """
    B7b: DINOv3 ViT-L/16 (frozen) -> pool -> VIB -> classifier.

    Same VIB architecture as all other experiments (and identical to B3):
      pool(1024) -> dropout -> fc1(1024->1024) -> relu -> fc2(1024->1024) -> relu
                 -> fc3(1024->512) -> mu,sigma -> z(256) -> Linear(256,1)
    ~3.6M trainable parameters.

    forward() returns (logits, mu, logvar) to match existing VIB pattern.

    Args:
        model_name: HuggingFace model ID
        pool_mode: 'patch_mean', 'cls', or 'patch_topk'
        bottleneck_dim: VIB latent dimension (default 256)
        hidden_dim: VIB encoder hidden dimension (default 512)
    """
    def __init__(self, model_name=DINOV3_MODEL_ID, pool_mode='patch_mean',
                 bottleneck_dim=256, hidden_dim=512):
        super().__init__()
        self.feature_extractor = DINOv3Extractor(model_name=model_name)
        self.embed_dim = self.feature_extractor.embed_dim  # 1024
        self.pool_mode = pool_mode
        self.bottleneck_dim = bottleneck_dim

        self.pool = get_pool_module(pool_mode, self.embed_dim)

        # VIB encoder: 1024 -> 1024 -> 1024 -> 512 (mu+sigma)
        self.vib_encoder = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.embed_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
        )
        self.mu_layer = nn.Linear(1024, bottleneck_dim)
        self.logvar_layer = nn.Linear(1024, bottleneck_dim)

        # Classifier
        self.classifier = nn.Linear(bottleneck_dim, 1)

    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224]
        Returns:
            logits: [B, 1]
            mu:     [B, K]
            logvar: [B, K]
        """
        cls_token, patch_tokens = self.feature_extractor(x)
        pooled = self.pool(cls_token, patch_tokens)  # [B, 1024]

        # VIB bottleneck
        h = self.vib_encoder(pooled)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        logits = self.classifier(z)
        return logits, mu, logvar

    def get_trainable_params(self):
        """Return only parameters that should be trained (everything except backbone)."""
        params = []
        for name, param in self.named_parameters():
            if 'feature_extractor' not in name:
                params.append(param)
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())


# ============================================================
# Factory
# ============================================================

def build_model(model_type='linear', pool_mode='patch_mean',
                model_name=DINOV3_MODEL_ID, **kwargs):
    if model_type == 'linear':
        return DINOv3LinearProbe(model_name=model_name, pool_mode=pool_mode)
    elif model_type == 'mlp':
        return DINOv3MLP(
            model_name=model_name, pool_mode=pool_mode,
            mlp_hidden=kwargs.get('mlp_hidden', 128),
        )
    elif model_type == 'vib':
        return DINOv3VIB(
            model_name=model_name, pool_mode=pool_mode,
            bottleneck_dim=kwargs.get('bottleneck_dim', 256),
            hidden_dim=kwargs.get('hidden_dim', 512),
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


# ============================================================
# Loss functions
# ============================================================

def linear_loss(logits, labels):
    """BCE loss for linear probe (no KL term)."""
    return F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels.float())


def vib_loss(logits, labels, mu, logvar, beta=1e-3):
    """Standard VIB loss: L = BCE + beta * KL(q(z|x) || N(0,I)). Identical to baseline."""
    ce_loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels.float())
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
    total_loss = ce_loss + beta * kl
    return total_loss, ce_loss, kl


# ============================================================
# Quick test
# ============================================================

if __name__ == '__main__':
    print("DINOv3 Linear Probe / VIB Architecture Test")
    print("=" * 60)

    for model_type in ['linear', 'vib']:
        for pool_mode in ['patch_mean', 'cls', 'patch_topk']:
            print(f"\n--- {model_type} / {pool_mode} ---")
            model = build_model(model_type=model_type, pool_mode=pool_mode)

            trainable = model.count_trainable_params()
            total = sum(p.numel() for p in model.parameters())
            frozen = total - trainable
            print(f"  Trainable: {trainable:,}")
            print(f"  Frozen:    {frozen:,}")
            print(f"  Total:     {total:,}")

            # Test forward pass
            model.eval()
            dummy = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                out = model(dummy)
            if model_type == 'linear':
                print(f"  Output logits: {out.shape}")
            else:
                logits, mu, logvar = out
                print(f"  Output logits: {logits.shape}, mu: {mu.shape}, logvar: {logvar.shape}")
            print("  OK")