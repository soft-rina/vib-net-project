"""
VIB-Net models for AI-generated image detection.

Contains:
1. VIBNet — Baseline replication of Zhang et al. (CVPR 2025)
2. MultiScalePatchVIB — Improved model using patch-level bottlenecks
   with multi-scale feature fusion and learned class-conditional prior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ═══════════════════════════════════════════════════════════════════════
# CLIP Feature Extractor (shared by all models)
# ═══════════════════════════════════════════════════════════════════════

class CLIPFeatureExtractor(nn.Module):
    """
    Wraps a frozen CLIP ViT to extract features.
    Can return CLS token only (768-dim) or all patch tokens (257 x 1024).
    """
    def __init__(self, clip_model_name='ViT-L/14', return_patches=False):
        super().__init__()
        try:
            # Try the vendored CLIP in the authors' repo first
            from models.clip import clip as clip_module
        except ImportError:
            # Fall back to pip-installed clip
            import clip as clip_module

        self.clip_model, self.preprocess = clip_module.load(
            clip_model_name, device='cpu', jit=False
        )
        self.clip_model = self.clip_model.float()  # ensure float32

        # Freeze all CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        self.return_patches = return_patches
        self.clip_model_name = clip_model_name

        # Determine dimensions
        if 'ViT-L/14' in clip_model_name:
            self.hidden_dim = 1024   # ViT-L/14 width
            self.output_dim = 768    # after projection
            self.num_patches = 256   # (224/14)^2
        elif 'ViT-B/16' in clip_model_name:
            self.hidden_dim = 768
            self.output_dim = 512
            self.num_patches = 196
        elif 'ViT-B/32' in clip_model_name:
            self.hidden_dim = 768
            self.output_dim = 512
            self.num_patches = 49
        else:
            # Fallback: try to infer from model
            self.hidden_dim = 768
            self.output_dim = 512
            self.num_patches = 196

    @torch.no_grad()
    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224] input images (already normalized)
        Returns:
            If return_patches=False: [B, output_dim] CLS token features
            If return_patches=True: dict with 'cls' [B, output_dim],
                'patches' [B, num_patches, hidden_dim],
                'cls_pre_proj' [B, hidden_dim]
        """
        visual = self.clip_model.visual

        # Patch embedding
        x = visual.conv1(x.type(visual.conv1.weight.dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, width, grid**2]
        x = x.permute(0, 2, 1)  # [B, grid**2, width]

        # Prepend CLS token
        cls_tok = visual.class_embedding.to(x.dtype) + \
                  torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_tok, x], dim=1)  # [B, grid**2+1, width]
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)

        # Transformer
        x = x.permute(1, 0, 2)  # [L, B, D] for transformer
        for block in visual.transformer.resblocks:
            x = block(x)
        x = x.permute(1, 0, 2)  # [B, L, D]

        # Extract CLS token
        cls_pre_proj = visual.ln_post(x[:, 0, :])

        if not self.return_patches:
            # Standard path: project CLS to CLIP embedding dim
            if visual.proj is not None:
                cls_feat = cls_pre_proj @ visual.proj
            else:
                cls_feat = cls_pre_proj
            return cls_feat.float()
        else:
            # Return everything for multi-scale models
            cls_projected = cls_pre_proj @ visual.proj if visual.proj is not None else cls_pre_proj
            patch_tokens = x[:, 1:, :]  # [B, num_patches, hidden_dim]
            return {
                'cls': cls_projected.float(),          # [B, 768]
                'cls_pre_proj': cls_pre_proj.float(),   # [B, 1024]
                'patches': patch_tokens.float(),        # [B, 256, 1024]
            }


# ═══════════════════════════════════════════════════════════════════════
# Model 1: VIBNet Baseline (replicating the paper)
# ═══════════════════════════════════════════════════════════════════════

class VIBModule(nn.Module):
    """
    Variational Information Bottleneck module.
    Maps input features to a stochastic latent z via reparameterization.
    """
    def __init__(self, input_dim, bottleneck_dim=256, hidden_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.mu_layer = nn.Linear(hidden_dim, bottleneck_dim)
        self.logvar_layer = nn.Linear(hidden_dim, bottleneck_dim)
        # Note: paper says they use softplus on sigma, so we output logvar
        # and convert. Using log-variance is numerically more stable.

    def forward(self, x):
        """
        Returns: z, mu, logvar
        """
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu  # deterministic at test time

        return z, mu, logvar


class VIBNet(nn.Module):
    """
    VIB-Net baseline: Frozen CLIP → VIB → Linear classifier.
    Replicates Zhang et al. CVPR 2025.
    """
    def __init__(self, clip_model_name='ViT-L/14', bottleneck_dim=256,
                 hidden_dim=512, num_classes=1):
        super().__init__()
        self.feature_extractor = CLIPFeatureExtractor(
            clip_model_name=clip_model_name, return_patches=False
        )
        input_dim = self.feature_extractor.output_dim  # 768 for ViT-L/14

        self.vib = VIBModule(input_dim, bottleneck_dim, hidden_dim)
        self.classifier = nn.Linear(bottleneck_dim, num_classes)

    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224]
        Returns:
            logits: [B, 1], mu: [B, K], logvar: [B, K]
        """
        features = self.feature_extractor(x)     # [B, 768]
        z, mu, logvar = self.vib(features)        # [B, K]
        logits = self.classifier(z)               # [B, 1]
        return logits, mu, logvar

    def get_trainable_params(self):
        """Return only the parameters that should be trained."""
        params = list(self.vib.parameters()) + list(self.classifier.parameters())
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())


# ═══════════════════════════════════════════════════════════════════════
# Model 2: Multi-Scale Patch VIB (Improved Architecture)
# ═══════════════════════════════════════════════════════════════════════
#
# Key improvements over baseline VIB-Net:
# 1. Operates on patch tokens (local features) not just CLS (global)
# 2. Uses pre-projection 1024-dim features (richer than 768-dim)
# 3. Attention-weighted aggregation of patch-level bottleneck outputs
# 4. Class-conditional prior instead of standard N(0,I)
# 5. β-annealing during training for better convergence
#

class PatchVIBModule(nn.Module):
    """
    Per-patch VIB: applies information bottleneck to each spatial token.
    This preserves local artifact information that global CLS discards.
    """
    def __init__(self, input_dim, bottleneck_dim=128, hidden_dim=256):
        super().__init__()
        # Shared encoder across patches (parameter efficient)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_layer = nn.Linear(hidden_dim, bottleneck_dim)
        self.logvar_layer = nn.Linear(hidden_dim, bottleneck_dim)

    def forward(self, patches):
        """
        Args:
            patches: [B, N, D] patch tokens
        Returns:
            z: [B, N, K], mu: [B, N, K], logvar: [B, N, K]
        """
        h = self.encoder(patches)  # [B, N, hidden]
        mu = self.mu_layer(h)       # [B, N, K]
        logvar = self.logvar_layer(h)  # [B, N, K]

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        return z, mu, logvar


class AttentionAggregator(nn.Module):
    """
    Learns to weight and aggregate patch-level bottleneck features.
    Uses multi-head self-attention followed by a weighted sum.
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

        # Learnable query for aggregation (like a CLS token)
        self.aggregate_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x):
        """
        Args:
            x: [B, N, D] patch features
        Returns:
            [B, D] aggregated feature
        """
        B = x.shape[0]
        query = self.aggregate_query.expand(B, -1, -1)  # [B, 1, D]

        # Cross-attention: query attends to all patches
        out, _ = self.attention(query, x, x)  # [B, 1, D]
        out = self.norm(out)
        return out.squeeze(1)  # [B, D]


class ClassConditionalPrior(nn.Module):
    """
    Learned class-conditional prior p(z|y) instead of fixed N(0,I).
    Allows different latent distributions for real vs fake images.
    """
    def __init__(self, bottleneck_dim, num_classes=2):
        super().__init__()
        self.mu_prior = nn.Parameter(torch.zeros(num_classes, bottleneck_dim))
        self.logvar_prior = nn.Parameter(torch.zeros(num_classes, bottleneck_dim))
        nn.init.normal_(self.mu_prior, std=0.01)

    def forward(self, labels=None):
        """
        Args:
            labels: [B] integer class labels (0=real, 1=fake), or None
        Returns:
            mu_prior: [B, K] or [num_classes, K]
            logvar_prior: [B, K] or [num_classes, K]
        """
        if labels is not None:
            return self.mu_prior[labels], self.logvar_prior[labels]
        else:
            return self.mu_prior, self.logvar_prior


class MultiScalePatchVIB(nn.Module):
    """
    Improved VIB-Net with:
    - Patch-level bottleneck (local artifact preservation)
    - Pre-projection features (1024-dim, richer representation)
    - Attention-weighted aggregation
    - Class-conditional prior
    - Dual-stream: global CLS + local patch features

    Architecture:
        Image → CLIP ViT-L/14 (frozen) → {CLS 1024-dim, Patches 256×1024}
        Patches → PatchVIB → [B, 256, K_patch]
        PatchVIB output → AttentionAggregator → [B, K_patch]
        CLS → GlobalVIB → [B, K_global]
        Concat [K_patch, K_global] → Classifier → real/fake
    """
    def __init__(self, clip_model_name='ViT-L/14',
                 patch_bottleneck_dim=128,
                 global_bottleneck_dim=128,
                 hidden_dim=256,
                 num_heads=8,
                 use_class_conditional_prior=True):
        super().__init__()

        self.feature_extractor = CLIPFeatureExtractor(
            clip_model_name=clip_model_name, return_patches=True
        )
        feat_dim = self.feature_extractor.hidden_dim  # 1024 for ViT-L/14

        # Patch-level VIB (local features)
        self.patch_vib = PatchVIBModule(
            input_dim=feat_dim,
            bottleneck_dim=patch_bottleneck_dim,
            hidden_dim=hidden_dim,
        )

        # Attention aggregation of patch bottleneck outputs
        self.patch_aggregator = AttentionAggregator(
            dim=patch_bottleneck_dim,
            num_heads=num_heads,
        )

        # Global CLS VIB (semantic features)
        self.global_vib = VIBModule(
            input_dim=feat_dim,  # use pre-projection 1024-dim
            bottleneck_dim=global_bottleneck_dim,
            hidden_dim=hidden_dim,
        )

        # Class-conditional prior
        self.use_ccp = use_class_conditional_prior
        if use_class_conditional_prior:
            total_dim = patch_bottleneck_dim + global_bottleneck_dim
            self.prior = ClassConditionalPrior(total_dim, num_classes=2)

        # Classifier on concatenated features
        combined_dim = patch_bottleneck_dim + global_bottleneck_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, combined_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(combined_dim // 2, 1),
        )

        self.patch_bottleneck_dim = patch_bottleneck_dim
        self.global_bottleneck_dim = global_bottleneck_dim

    def forward(self, x, labels=None):
        """
        Args:
            x: [B, 3, 224, 224]
            labels: [B] optional, for class-conditional prior during training
        Returns:
            logits: [B, 1]
            mu: [B, K_total] concatenated means
            logvar: [B, K_total] concatenated logvars
            prior_params: (mu_prior, logvar_prior) or None
        """
        feats = self.feature_extractor(x)

        # Patch stream
        patches = feats['patches']                     # [B, 256, 1024]
        z_patch, mu_patch, logvar_patch = self.patch_vib(patches)  # [B, 256, K_p]
        z_patch_agg = self.patch_aggregator(z_patch)   # [B, K_p]
        mu_patch_agg = self.patch_aggregator(mu_patch)
        logvar_patch_agg = self.patch_aggregator(logvar_patch)

        # Global CLS stream (use pre-projection for richer features)
        cls_feat = feats['cls_pre_proj']               # [B, 1024]
        z_global, mu_global, logvar_global = self.global_vib(cls_feat)  # [B, K_g]

        # Concatenate streams
        z = torch.cat([z_patch_agg, z_global], dim=-1)          # [B, K_p + K_g]
        mu = torch.cat([mu_patch_agg, mu_global], dim=-1)
        logvar = torch.cat([logvar_patch_agg, logvar_global], dim=-1)

        # Classify
        logits = self.classifier(z)  # [B, 1]

        # Prior
        prior_params = None
        if self.use_ccp and labels is not None:
            prior_params = self.prior(labels)

        return logits, mu, logvar, prior_params

    def get_trainable_params(self):
        """Return only trainable parameters (everything except CLIP)."""
        params = []
        for name, param in self.named_parameters():
            if 'feature_extractor' not in name:
                params.append(param)
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())


# ═══════════════════════════════════════════════════════════════════════
# Loss Functions
# ═══════════════════════════════════════════════════════════════════════

def vib_loss(logits, labels, mu, logvar, beta=1e-3, prior_params=None):
    """
    VIB objective: L = CE(y, ŷ) + β · KL(q(z|x) || r(z))

    Args:
        logits: [B, 1] predicted logits
        labels: [B] binary labels (0=real, 1=fake)
        mu: [B, K] encoder mean
        logvar: [B, K] encoder log-variance
        beta: tradeoff parameter
        prior_params: optional (mu_prior, logvar_prior) for class-conditional prior
    """
    # Classification loss
    ce_loss = F.binary_cross_entropy_with_logits(
        logits.squeeze(-1), labels.float()
    )

    # KL divergence
    if prior_params is not None:
        # KL against class-conditional prior
        mu_prior, logvar_prior = prior_params
        kl = 0.5 * (
            logvar_prior - logvar
            + (logvar.exp() + (mu - mu_prior).pow(2)) / logvar_prior.exp()
            - 1
        ).sum(dim=-1).mean()
    else:
        # KL against standard N(0, I)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()

    total_loss = ce_loss + beta * kl

    return total_loss, ce_loss, kl


def beta_schedule(epoch, total_epochs, beta_min=1e-5, beta_max=1e-3,
                  warmup_fraction=0.2):
    """
    β-annealing: start low, ramp up linearly.
    Helps model learn good features before compression kicks in.
    """
    warmup_epochs = int(total_epochs * warmup_fraction)
    if epoch < warmup_epochs:
        return beta_min + (beta_max - beta_min) * (epoch / warmup_epochs)
    else:
        return beta_max