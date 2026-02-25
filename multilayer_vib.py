"""
Multi-Layer Feature Fusion VIB (MultiLayerVIB)
for AI-Generated Image Detection.

Improvement over baseline VIB-Net:
  - Baseline uses only the final CLS token (768-d post-projection),
    which is heavily dominated by semantic information (object categories,
    scene types). This semantic information is task-IRRELEVANT for real/fake
    detection and causes the VIB to waste capacity on content features.

  - MultiLayerVIB extracts CLS tokens from multiple intermediate CLIP
    transformer layers (e.g., layers 6, 12, 18, 24 of ViT-L/14's 24 blocks).
    Earlier layers capture lower-level patterns:
      * Layer 6:  edges, textures, local frequency patterns
      * Layer 12: mid-level visual patterns, texture coherence
      * Layer 18: compositional features, structural consistency
      * Layer 24: high-level semantics (same as baseline)

  - These multi-scale CLS features are concatenated and projected down
    to the same input dimension as baseline, then fed through an IDENTICAL
    VIB module. This changes WHAT the bottleneck sees, not how it processes.

  - The hypothesis is that texture/frequency artifacts from AI generators
    are more visible in earlier layers and more universal across different
    generators, while final-layer semantics are generator-specific noise.

Architecture:
  CLIP ViT-L/14 (frozen)
    → Extract CLS token at layers [6, 12, 18, 24] (each 1024-d)
    → LayerNorm each independently (different scales per layer)
    → Concatenate → 4096-d
    → Fusion projection: 4096 → 768 (match baseline VIB input dim)
    → VIB module (IDENTICAL to baseline: 768 → 512 → 512 → μ,σ → z(256))
    → Binary classifier: z → real/fake

Key design principles (lessons from AttentionVIB and ContrastiveVIB failures):
  1. NO learnable spatial selection (overfitted to WHERE SD v1.4 places artifacts)
  2. NO extra loss terms (contrastive loss created tighter generator-specific clusters)
  3. Only change: richer input representation from multiple abstraction levels
  4. VIB module is identical → fair comparison, bottleneck does the filtering
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiLayerCLIPExtractor(nn.Module):
    """
    Extracts CLS tokens from multiple intermediate CLIP ViT layers.

    ViT-L/14 has 24 transformer blocks. Standard CLIP only returns the
    CLS token from the final block (after ln_post + projection). We hook
    into intermediate blocks to get CLS at multiple depths.

    Args:
        clip_model_name: CLIP model variant (default 'ViT-L/14')
        extract_layers: Which transformer block indices to extract from.
            Default [5, 11, 17, 23] = layers 6, 12, 18, 24 (0-indexed).
    """
    def __init__(self, clip_model_name='ViT-L/14', extract_layers=None):
        super().__init__()
        try:
            from models.clip import clip as clip_module
        except ImportError:
            import clip as clip_module

        self.clip_model, self.preprocess = clip_module.load(
            clip_model_name, device='cpu', jit=False
        )
        self.clip_model = self.clip_model.float()

        # Freeze all CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        # ViT-L/14: 24 blocks, width=1024, output_dim=768
        if 'ViT-L/14' in clip_model_name:
            self.hidden_dim = 1024
            self.output_dim = 768
            self.n_layers = 24
        elif 'ViT-B/16' in clip_model_name:
            self.hidden_dim = 768
            self.output_dim = 512
            self.n_layers = 12
        else:
            self.hidden_dim = 768
            self.output_dim = 512
            self.n_layers = 12

        # Default: extract from evenly-spaced layers
        if extract_layers is None:
            if self.n_layers == 24:
                self.extract_layers = [5, 11, 17, 23]  # layers 6, 12, 18, 24
            else:
                self.extract_layers = [2, 5, 8, 11]    # layers 3, 6, 9, 12
        else:
            self.extract_layers = extract_layers

        self.num_extracted = len(self.extract_layers)
        self.total_dim = self.hidden_dim * self.num_extracted

    @torch.no_grad()
    def forward(self, x):
        """
        Extract CLS tokens from multiple CLIP transformer layers.

        Args:
            x: [B, 3, 224, 224] input images

        Returns:
            multi_cls: list of [B, hidden_dim] tensors, one per extracted layer
            final_cls: [B, output_dim] standard CLIP CLS (for reference/logging)
        """
        visual = self.clip_model.visual

        # Patch embedding
        x = visual.conv1(x.type(visual.conv1.weight.dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)

        # Prepend CLS token
        cls_tok = visual.class_embedding.to(x.dtype) + \
                  torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_tok, x], dim=1)
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)

        # Run transformer blocks, extracting CLS at specified layers
        x = x.permute(1, 0, 2)  # [L, B, D] for transformer
        extracted_cls = []

        for idx, block in enumerate(visual.transformer.resblocks):
            x = block(x)
            if idx in self.extract_layers:
                # x[0] is the CLS token (first position in sequence)
                cls_at_layer = x[0].clone()  # [B, hidden_dim]
                extracted_cls.append(cls_at_layer.float())

        x = x.permute(1, 0, 2)  # [B, L, D]

        # Also compute the standard CLIP CLS for reference
        final_cls = visual.ln_post(x[:, 0, :])
        if visual.proj is not None:
            final_cls = final_cls @ visual.proj

        return extracted_cls, final_cls.float()


class MultiLayerVIB(nn.Module):
    """
    Multi-Layer Feature Fusion VIB for AI-generated image detection.

    Extracts CLS tokens from multiple CLIP ViT layers, fuses them via
    concatenation + projection, then feeds through the standard VIB
    bottleneck and classifier (identical to baseline).

    Args:
        clip_model_name: CLIP model variant
        extract_layers: Which layers to extract from (0-indexed)
        bottleneck_dim: VIB bottleneck dimension (default 256, matching baseline)
        hidden_dim: VIB encoder hidden dimension (default 512, matching baseline)
        fusion_dim: Output dimension of fusion projection (default 768, matching
                    baseline VIB input dim for fair comparison)
        num_classes: Number of output classes (1 for binary)
    """
    def __init__(self, clip_model_name='ViT-L/14', extract_layers=None,
                 bottleneck_dim=256, hidden_dim=512, fusion_dim=768,
                 num_classes=1):
        super().__init__()

        # Multi-layer CLIP feature extractor
        self.feature_extractor = MultiLayerCLIPExtractor(
            clip_model_name=clip_model_name,
            extract_layers=extract_layers,
        )

        n_layers = self.feature_extractor.num_extracted
        layer_dim = self.feature_extractor.hidden_dim  # 1024 for ViT-L/14
        concat_dim = n_layers * layer_dim               # 4 * 1024 = 4096

        # Per-layer normalization (each layer has different activation scales)
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(layer_dim) for _ in range(n_layers)
        ])

        # Fusion: concatenated multi-layer CLS → compressed representation
        # This is the ONLY new learnable component vs baseline
        self.fusion = nn.Sequential(
            nn.Linear(concat_dim, fusion_dim),
            nn.ReLU(inplace=True),
        )

        # VIB module — IDENTICAL to baseline VIBNet
        self.vib_encoder = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.mu_layer = nn.Linear(hidden_dim, bottleneck_dim)
        self.logvar_layer = nn.Linear(hidden_dim, bottleneck_dim)

        # Classifier — IDENTICAL to baseline
        self.classifier = nn.Linear(bottleneck_dim, num_classes)

        # Store config
        self.bottleneck_dim = bottleneck_dim
        self.fusion_dim = fusion_dim
        self.extract_layers = self.feature_extractor.extract_layers

    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224]
        Returns:
            logits: [B, 1]
            mu: [B, K]
            logvar: [B, K]
        """
        # Extract CLS from multiple layers
        multi_cls, _ = self.feature_extractor(x)

        # Normalize each layer's CLS independently
        normalized = []
        for i, cls_feat in enumerate(multi_cls):
            normalized.append(self.layer_norms[i](cls_feat))

        # Concatenate and fuse
        concat = torch.cat(normalized, dim=-1)  # [B, 4096]
        fused = self.fusion(concat)              # [B, 768]

        # VIB bottleneck (identical to baseline)
        h = self.vib_encoder(fused)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        # Classify
        logits = self.classifier(z)

        return logits, mu, logvar

    def get_trainable_params(self):
        """Return only parameters that should be trained (everything except CLIP)."""
        params = []
        for name, param in self.named_parameters():
            if 'feature_extractor' not in name:
                params.append(param)
        return params

    def count_trainable_params(self):
        return sum(p.numel() for p in self.get_trainable_params())


# ═══════════════════════════════════════════════════════════════════════
# Loss (identical to baseline — reuse from vib_models.py or define here)
# ═══════════════════════════════════════════════════════════════════════

def vib_loss(logits, labels, mu, logvar, beta=1e-3):
    """
    Standard VIB loss: L = BCE + β · KL(q(z|x) || N(0,I))
    Identical to baseline — no modifications.
    """
    ce_loss = F.binary_cross_entropy_with_logits(
        logits.squeeze(-1), labels.float()
    )
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
    total_loss = ce_loss + beta * kl
    return total_loss, ce_loss, kl


if __name__ == '__main__':
    # Quick architecture test
    print("MultiLayerVIB Architecture Test")
    print("=" * 50)

    model = MultiLayerVIB(
        clip_model_name='ViT-L/14',
        extract_layers=[5, 11, 17, 23],
        bottleneck_dim=256,
        hidden_dim=512,
        fusion_dim=768,
    )

    trainable = model.count_trainable_params()
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable

    print(f"Extract layers: {model.extract_layers} (0-indexed)")
    print(f"  = CLIP ViT layers {[l+1 for l in model.extract_layers]}")
    print(f"Input dim per layer: {model.feature_extractor.hidden_dim}")
    print(f"Concat dim: {model.feature_extractor.total_dim}")
    print(f"Fusion output: {model.fusion_dim}")
    print(f"Bottleneck dim: {model.bottleneck_dim}")
    print()
    print(f"Trainable params: {trainable:,}")
    print(f"Frozen params:    {frozen:,}")
    print(f"Total params:     {total:,}")
    print()

    # Compare with baseline
    from vib_models import VIBNet
    baseline = VIBNet(clip_model_name='ViT-L/14', bottleneck_dim=256, hidden_dim=512)
    baseline_trainable = baseline.count_trainable_params()
    print(f"Baseline trainable: {baseline_trainable:,}")
    print(f"New params added:   {trainable - baseline_trainable:,}")
    print(f"  (fusion layer: {model.feature_extractor.total_dim} → {model.fusion_dim})")

    # Test forward pass
    print("\nForward pass test...")
    dummy = torch.randn(2, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        logits, mu, logvar = model(dummy)
    print(f"  Input:  {dummy.shape}")
    print(f"  Logits: {logits.shape}")
    print(f"  Mu:     {mu.shape}")
    print(f"  Logvar: {logvar.shape}")
    print("  ✓ Forward pass successful")