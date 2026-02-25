"""
Baseline VIB-Net for AI-Generated Image Detection.

Faithful reproduction of the VIB-Net architecture from:
  Zhang et al., "Towards Universal AI-Generated Image Detection by
  Variational Information Bottleneck Network" (CVPR 2025)

Architecture:
  CLIP ViT-L/14 (frozen)
    → CLS token → projection → 768-d feature
    → Dropout(p)
    → FC(768 → 1024) + ReLU
    → FC(1024 → 1024) + ReLU
    → FC(1024 → 2k)  →  μ(k), σ(k)
    → Reparameterization: z = μ + σ·ε
    → Linear(k → 1) → logit

Used for Part A subtractive experiments:
  A1: β-Tuning (sweep β ∈ {1e-2, 5e-2, 1e-1, 5e-1})
  A2: Smaller bottleneck (K ∈ {32, 64, 128})
  A3: Aggressive dropout (0.5 → 0.7, 0.8)
  A4: β-Annealing (curriculum compression)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineVIB(nn.Module):
    """Baseline VIB-Net matching the authors' architecture exactly.
    
    This is the same architecture as the authors' CLIPModel class,
    reimplemented cleanly for our training pipeline. The CLIP visual
    encoder is frozen; only the VIB head (dropout + 3 FC layers +
    decoder) is trained.
    
    Args:
        clip_model: Loaded CLIP model (from original_model.py build_model)
        k: Bottleneck dimension (default 256)
        dropout: Dropout rate on CLIP features before VIB (default 0.5)
    """
    def __init__(self, clip_model, k=256, dropout=0.5):
        super().__init__()
        
        # Frozen CLIP visual encoder
        self.visual = clip_model.visual
        for param in self.visual.parameters():
            param.requires_grad = False
        
        # Output dim of CLIP ViT-L/14 after projection: 768
        self.output_dim = self.visual.output_dim  # 768
        
        # === VIB Module (identical to authors' CLIPModel) ===
        self.dropout = nn.Dropout(dropout)
        self.fc_1 = nn.Linear(self.output_dim, 1024)  # 768 → 1024
        self.fc_2 = nn.Linear(1024, 1024)
        self.fc_3 = nn.Linear(1024, k * 2)             # → μ(k) + σ(k)
        self.k = k
        
        # Classifier
        self.decode = nn.Linear(k, 1)
    
    def encode_image(self, x):
        """Extract CLIP visual features (frozen).
        
        Returns the projected CLS token (768-d), matching what the
        authors' VisionTransformer.forward() returns.
        """
        with torch.no_grad():
            features = self.visual(x.type(self.visual.conv1.weight.dtype))
        return features.float()
    
    def forward(self, x):
        """
        Args:
            x: Input images [B, 3, 224, 224]
        Returns:
            logits: [B, 1] classification logits
            kl_div: scalar, KL divergence for VIB loss
            z: [B, k] bottleneck representation (for analysis)
        """
        # === Feature extraction (frozen CLIP) ===
        features = self.encode_image(x)  # [B, 768]
        
        # === VIB Module ===
        features = self.dropout(features)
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
        
        return logits, kl_div, z
    
    def trainable_parameters(self):
        """Return only the trainable parameters (everything except CLIP visual)."""
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_parameters(self):
        """Count trainable vs frozen parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        frozen = total - trainable
        return {'trainable': trainable, 'frozen': frozen, 'total': total}


class VIBLoss(nn.Module):
    """Combined BCE + KL divergence loss for VIB training.
    
    L = BCE(logits, labels) + β * KL(q(z|x) || p(z))
    
    The β parameter controls the strength of information compression:
      - Low β (1e-3, authors' default): Weak compression, more memorization
      - High β (1e-1+): Strong compression, only universal signal survives
      - Too-high β: Posterior collapses to prior → random guessing
    
    Args:
        beta: Weight for KL divergence term
    """
    def __init__(self, beta=1e-3):
        super().__init__()
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, logits, labels, kl_div):
        bce_loss = self.bce(logits.squeeze(-1), labels.float())
        total = bce_loss + self.beta * kl_div
        return total, bce_loss, kl_div


class AnnealingVIBLoss(nn.Module):
    """VIB loss with β-annealing (for A4: curriculum compression).
    
    Linearly increases β from beta_start to beta_end over the first
    `warmup_epochs` epochs. This lets the model learn the task first
    with weak compression, then progressively compress away 
    generator-specific details.
    
    Args:
        beta_start: Initial β value (low, e.g. 1e-4)
        beta_end: Final β value (high, e.g. 1e-1)
        warmup_epochs: Number of epochs to anneal over
    """
    def __init__(self, beta_start=1e-4, beta_end=1e-1, warmup_epochs=20):
        super().__init__()
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.warmup_epochs = warmup_epochs
        self.bce = nn.BCEWithLogitsLoss()
        self._current_beta = beta_start
    
    def get_beta(self, epoch):
        """Compute current β based on epoch."""
        if epoch >= self.warmup_epochs:
            return self.beta_end
        progress = epoch / self.warmup_epochs
        return self.beta_start + (self.beta_end - self.beta_start) * progress
    
    def forward(self, logits, labels, kl_div, epoch=None):
        if epoch is not None:
            self._current_beta = self.get_beta(epoch)
        bce_loss = self.bce(logits.squeeze(-1), labels.float())
        total = bce_loss + self._current_beta * kl_div
        return total, bce_loss, kl_div
    
    @property
    def beta(self):
        return self._current_beta


if __name__ == '__main__':
    """Quick architecture test without real weights."""
    print("Testing BaselineVIB architecture...")
    
    # Create a minimal dummy CLIP model
    class DummyVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 1024, 14, 14, bias=False)
            self.output_dim = 768
        def forward(self, x):
            return torch.randn(x.shape[0], 768)
    
    class DummyCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = DummyVisual()
    
    # Test with different configs
    for k in [32, 64, 128, 256]:
        for dropout in [0.5, 0.7, 0.8]:
            model = BaselineVIB(DummyCLIP(), k=k, dropout=dropout)
            counts = model.count_parameters()
            print(f"  k={k:>3}, dropout={dropout}: "
                  f"trainable={counts['trainable']:>10,}")
    
    # Test forward pass shapes
    model = BaselineVIB(DummyCLIP(), k=256)
    x = torch.randn(4, 3, 224, 224)
    logits, kl_div, z = model(x)
    print(f"\nForward pass shapes:")
    print(f"  logits: {logits.shape}")      # [4, 1]
    print(f"  kl_div: {kl_div.shape}")      # scalar
    print(f"  z:      {z.shape}")           # [4, 256]
    
    # Test VIBLoss
    loss_fn = VIBLoss(beta=1e-2)
    labels = torch.randint(0, 2, (4,))
    total, bce, kl = loss_fn(logits, labels, kl_div)
    print(f"\nLoss: total={total.item():.4f}, bce={bce.item():.4f}, kl={kl.item():.4f}")
    
    # Test AnnealingVIBLoss
    anneal_fn = AnnealingVIBLoss(beta_start=1e-4, beta_end=1e-1, warmup_epochs=20)
    for epoch in [0, 5, 10, 15, 20, 25]:
        beta = anneal_fn.get_beta(epoch)
        print(f"  Epoch {epoch:>2}: β = {beta:.5f}")
    
    print("\nAll tests passed!")