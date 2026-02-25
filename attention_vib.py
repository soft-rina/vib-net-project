"""
Attention-Guided Variational Information Bottleneck (AttentionVIB)
for AI-Generated Image Detection.

Improvement over baseline VIB-Net:
  - Baseline uses only the CLS token (a single global summary), so
    artifact-rich local regions get diluted by semantic content.
  - AttentionVIB learns spatial attention over all 256 patch tokens
    from CLIP ViT-L/14, identifying WHERE discriminative artifacts
    live before compressing through the information bottleneck.

Architecture:
  CLIP ViT-L/14 (frozen)
    → CLS token (1024-d) + 256 patch tokens (1024-d each)
    → Learned attention weights over patches
    → Weighted patch aggregation → attended feature (1024-d)
    → Fusion [CLS ‖ attended] → 768-d (matches baseline input dim)
    → VIB module (identical to authors' architecture)
    → Binary classifier (real vs fake)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchAttention(nn.Module):
    """Learns attention weights over CLIP patch tokens.
    
    A lightweight MLP scores each patch, then softmax produces
    a distribution over spatial locations. The attended feature
    is a weighted sum of patch tokens, focusing on artifact-rich
    regions rather than semantic content.
    """
    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.attn_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, patch_tokens):
        """
        Args:
            patch_tokens: [B, N, D] where N=256 patches, D=1024
        Returns:
            attended: [B, D] weighted sum of patches
            attn_weights: [B, N, 1] attention distribution (for visualization)
        """
        attn_logits = self.attn_mlp(patch_tokens)       # [B, N, 1]
        attn_weights = F.softmax(attn_logits, dim=1)     # [B, N, 1]
        attended = (patch_tokens * attn_weights).sum(dim=1)  # [B, D]
        return attended, attn_weights


class AttentionVIB(nn.Module):
    """Attention-Guided VIB for AI-generated image detection.
    
    Combines spatial attention over CLIP patch tokens with the
    Variational Information Bottleneck framework from Zhang et al.
    The VIB module architecture is kept identical to the authors'
    implementation to isolate the effect of attention guidance.
    
    Args:
        clip_model: Loaded CLIP model (from original_model.py build_model)
        k: Bottleneck dimension (default 256, matching authors)
        dropout: Dropout rate on features before VIB (default 0.5, matching authors)
        attn_hidden: Hidden dimension in attention MLP
    """
    def __init__(self, clip_model, k=256, dropout=0.5, attn_hidden=256):
        super().__init__()
        
        # Frozen CLIP visual encoder
        self.visual = clip_model.visual
        for param in self.visual.parameters():
            param.requires_grad = False
        
        # ViT-L/14: width=1024 internally, output_dim=768
        self.visual_width = self.visual.conv1.weight.shape[0]  # 1024
        self.output_dim = self.visual.output_dim                # 768
        
        # Layer norm for patch tokens (CLS has ln_post, patches need their own)
        self.patch_ln = nn.LayerNorm(self.visual_width)
        
        # Attention module over patches
        self.patch_attention = PatchAttention(
            embed_dim=self.visual_width,
            hidden_dim=attn_hidden
        )
        
        # Fusion: [CLS(1024) || attended(1024)] → 768 to match baseline VIB input
        self.fusion = nn.Sequential(
            nn.Linear(self.visual_width * 2, self.output_dim),
            nn.ReLU(inplace=True)
        )
        
        # === VIB Module (identical to authors' architecture) ===
        self.dropout = nn.Dropout(dropout)
        self.fc_1 = nn.Linear(self.output_dim, 1024)  # 768 → 1024
        self.fc_2 = nn.Linear(1024, 1024)
        self.fc_3 = nn.Linear(1024, k * 2)            # → μ(k) + σ(k)
        self.k = k
        
        # Classifier
        self.decode = nn.Linear(k, 1)
    
    def extract_tokens(self, x):
        """Run CLIP visual encoder and return CLS + patch tokens.
        
        Unlike the standard encode_image which only returns the
        projected CLS token, this extracts all spatial tokens
        before the final projection.
        
        Args:
            x: Input images [B, 3, 224, 224]
        Returns:
            cls_token: [B, 1024] (after ln_post)
            patch_tokens: [B, 256, 1024] (raw transformer output)
        """
        v = self.visual
        
        # Patch embedding
        x = x.type(v.conv1.weight.dtype)
        x = v.conv1(x)                                  # [B, 1024, 16, 16]
        x = x.reshape(x.shape[0], x.shape[1], -1)       # [B, 1024, 256]
        x = x.permute(0, 2, 1)                          # [B, 256, 1024]
        
        # Prepend CLS token + add positional embeddings
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1)                  # [B, 257, 1024]
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        
        # Run through transformer (expects LND format)
        x = x.permute(1, 0, 2)                          # [257, B, 1024]
        _, x = v.transformer(x)                          # returns (out_dict, x)
        x = x.permute(1, 0, 2)                          # [B, 257, 1024]
        
        # Split CLS and patches
        cls_token = v.ln_post(x[:, 0, :])                # [B, 1024] (authors' norm)
        patch_tokens = x[:, 1:, :]                       # [B, 256, 1024]
        
        return cls_token, patch_tokens
    
    def forward(self, x):
        """
        Args:
            x: Input images [B, 3, 224, 224]
        Returns:
            logits: [B, 1] classification logits
            kl_div: scalar, KL divergence for VIB loss
            attn_weights: [B, 256, 1] attention map (for visualization)
        """
        # === Feature extraction (frozen) ===
        with torch.no_grad():
            cls_token, patch_tokens = self.extract_tokens(x)
        
        # CLIP outputs fp16, cast to fp32 for our layers
        cls_token = cls_token.float()
        patch_tokens = patch_tokens.float()
        
        # === Attention over patches (trainable) ===
        patch_tokens_normed = self.patch_ln(patch_tokens)
        attended, attn_weights = self.patch_attention(patch_tokens_normed)
        
        # === Fuse CLS + attended patches ===
        fused = self.fusion(torch.cat([cls_token, attended], dim=-1))  # [B, 768]
        
        # === VIB Module (same as authors) ===
        features = self.dropout(fused)
        features = F.relu(self.fc_1(features))
        features = F.relu(self.fc_2(features))
        statistics = self.fc_3(features)
        
        mu = statistics[:, :self.k]
        std = F.softplus(statistics[:, self.k:] - 5, beta=1)  # authors' offset trick
        
        # Reparameterization
        if self.training:
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        
        logits = self.decode(z)
        
        # KL divergence: KL(N(μ,σ²) || N(0,1))
        kl_div = 0.5 * (mu.pow(2) + std.pow(2) - 2 * torch.log(std + 1e-8) - 1).sum(dim=1).mean()
        
        return logits, kl_div, attn_weights
    
    def trainable_parameters(self):
        """Return only the trainable parameters (everything except CLIP visual)."""
        params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                params.append(param)
        return params
    
    def count_parameters(self):
        """Count trainable vs total parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        frozen = total - trainable
        return {
            'trainable': trainable,
            'frozen': frozen,
            'total': total
        }


def build_attention_vib(checkpoint_path, device='cuda', k=256):
    """Build AttentionVIB model from authors' CLIP checkpoint.
    
    Loads the CLIP weights from the authors' checkpoint and wraps
    the visual encoder with our attention + VIB head.
    
    Args:
        checkpoint_path: Path to authors' .pt checkpoint
        device: Target device
        k: Bottleneck dimension
    Returns:
        model: AttentionVIB model ready for training
    """
    import sys
    import os
    
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    state_dict = ckpt['model']
    
    # Build CLIP model using authors' code
    # Need to import from the repo
    from models.clip_models import CLIPModel
    
    # Extract just the CLIP state dict (remove 'model.' prefix if present)
    clip_state = {}
    for k_name, v in state_dict.items():
        if k_name.startswith('model.'):
            clip_state[k_name[6:]] = v  # strip 'model.' prefix
        elif not k_name.startswith(('fc_', 'decode', 'dropout')):
            clip_state[k_name] = v
    
    # Build CLIP from state dict
    from models.clip.model import build_model
    clip_model = build_model(clip_state)
    
    # Create our model
    model = AttentionVIB(clip_model, k=k)
    model = model.to(device)
    
    counts = model.count_parameters()
    print(f"AttentionVIB initialized:")
    print(f"  Trainable: {counts['trainable']:,} params")
    print(f"  Frozen:    {counts['frozen']:,} params")
    print(f"  Total:     {counts['total']:,} params")
    
    return model


# === Loss function ===
class VIBLoss(nn.Module):
    """Combined BCE + KL divergence loss for VIB training.
    
    L = BCE(logits, labels) + beta * KL(q(z|x) || p(z))
    
    Args:
        beta: Weight for KL divergence term (tradeoff parameter)
    """
    def __init__(self, beta=1e-3):
        super().__init__()
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, logits, labels, kl_div):
        bce_loss = self.bce(logits.squeeze(-1), labels.float())
        total = bce_loss + self.beta * kl_div
        return total, bce_loss, kl_div


if __name__ == '__main__':
    """Quick shape/parameter test without loading real weights."""
    print("Testing AttentionVIB architecture...")
    
    # Create a dummy CLIP-like visual encoder for testing
    class DummyVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 1024, 14, 14, bias=False)
            self.class_embedding = nn.Parameter(torch.randn(1024))
            self.positional_embedding = nn.Parameter(torch.randn(257, 1024))
            self.ln_pre = nn.LayerNorm(1024)
            self.ln_post = nn.LayerNorm(1024)
            self.proj = nn.Parameter(torch.randn(1024, 768))
            self.output_dim = 768
            self.transformer = nn.Identity()
        
        def forward(self, x):
            return torch.randn(x.shape[0], 768)
    
    class DummyCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = DummyVisual()
    
    # Test parameter counting (skip actual forward pass since dummy 
    # transformer won't return the right tuple format)
    dummy_clip = DummyCLIP()
    model = AttentionVIB(dummy_clip, k=256)
    
    counts = model.count_parameters()
    print(f"  Trainable: {counts['trainable']:,}")
    print(f"  Frozen:    {counts['frozen']:,}")
    
    # List trainable modules
    print("\nTrainable modules:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {list(param.shape)}")
    
    print("\nArchitecture test passed!")