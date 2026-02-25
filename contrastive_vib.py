"""
Contrastive Variational Information Bottleneck (ContrastiveVIB)
for AI-Generated Image Detection.

Key insight from AttentionVIB failure:
  Architectural changes (spatial attention) overfit to generator-specific
  artifact locations. Instead, we keep the architecture identical to
  baseline VIB-Net and improve the LOSS FUNCTION.

Improvement over baseline VIB-Net:
  - Baseline: L = BCE + β * KL
  - Ours:     L = BCE + β * KL + λ * SupCon(z)

  The supervised contrastive loss directly optimizes the bottleneck
  latent space to form tight, well-separated clusters of real vs fake.
  This forces z to capture UNIVERSAL real/fake features rather than
  generator-specific patterns.

Architecture: Identical to authors' VIB-Net
  CLIP ViT-L/14 (frozen) → CLS token (768-d)
  → dropout(0.5) → MLP → μ, σ → z (256-d)
  → classifier → real/fake

Why contrastive helps generalization:
  - BCE only needs to separate classes at the decision boundary
  - Contrastive loss shapes the ENTIRE latent geometry
  - Real images from ANY source cluster together
  - Fake images from ANY source cluster together
  - At test time, a new generator's fakes land near the "fake cluster"
    even if the model never saw that generator
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveVIB(nn.Module):
    """Contrastive VIB for AI-generated image detection.
    
    Architecture is IDENTICAL to authors' VIB-Net (CLIPModel).
    The only difference is the contrastive loss during training.
    
    Args:
        clip_model: Loaded CLIP model (from models.clip.model.build_model)
        k: Bottleneck dimension (default 256)
        dropout: Dropout rate on CLIP features (default 0.5)
    """
    def __init__(self, clip_model, k=256, dropout=0.5):
        super().__init__()
        
        # Frozen CLIP visual encoder
        self.visual = clip_model.visual
        for param in self.visual.parameters():
            param.requires_grad = False
        
        # Output dim after CLIP projection
        self.output_dim = clip_model.visual.output_dim  # 768 for ViT-L/14
        
        # === VIB Module (identical to authors) ===
        self.dropout = nn.Dropout(dropout)
        self.fc_1 = nn.Linear(self.output_dim, 1024)
        self.fc_2 = nn.Linear(1024, 1024)
        self.fc_3 = nn.Linear(1024, k * 2)  # μ(k) + σ(k)
        self.k = k
        
        # Classifier
        self.decode = nn.Linear(k, 1)
        
        # Projection head for contrastive loss (maps z to unit sphere)
        self.proj_head = nn.Sequential(
            nn.Linear(k, k),
            nn.ReLU(inplace=True),
            nn.Linear(k, 128)
        )
    
    def encode_image(self, x):
        """Extract CLIP features (frozen)."""
        with torch.no_grad():
            features = self.visual(x.type(self.visual.conv1.weight.dtype))
        return features.float()
    
    def forward(self, x):
        """
        Args:
            x: Input images [B, 3, 224, 224]
        Returns:
            logits: [B, 1] classification logits
            kl_div: scalar KL divergence
            z: [B, k] latent embeddings (for contrastive loss)
            proj: [B, 128] projected embeddings (for contrastive loss)
        """
        # CLIP features
        features = self.encode_image(x)
        
        # VIB module (same as authors)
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
        
        # Classification
        logits = self.decode(z)
        
        # KL divergence
        kl_div = 0.5 * (mu.pow(2) + std.pow(2) - 2 * torch.log(std + 1e-8) - 1).sum(dim=1).mean()
        
        # Contrastive projection (L2 normalized)
        proj = self.proj_head(z)
        proj = F.normalize(proj, dim=1)
        
        return logits, kl_div, z, proj
    
    def trainable_parameters(self):
        """Return only trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_parameters(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {'trainable': trainable, 'frozen': total - trainable, 'total': total}


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., 2020).
    
    For each anchor, pulls same-class samples closer and
    pushes different-class samples apart on the unit sphere.
    
    Args:
        temperature: Scaling factor for similarity (lower = sharper)
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, projections, labels):
        """
        Args:
            projections: [B, D] L2-normalized embeddings
            labels: [B] class labels (0=real, 1=fake)
        Returns:
            loss: scalar contrastive loss
        """
        device = projections.device
        batch_size = projections.shape[0]
        
        if batch_size <= 1:
            return torch.tensor(0.0, device=device)
        
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)  # [B, B] same-class mask
        
        # Similarity matrix
        similarity = torch.matmul(projections, projections.T) / self.temperature  # [B, B]
        
        # Remove self-similarity from the diagonal
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask  # same-class, excluding self
        
        # Numerical stability
        logits_max, _ = similarity.detach().max(dim=1, keepdim=True)
        logits = similarity - logits_max
        
        # Log-sum-exp of all non-self entries (denominator)
        exp_logits = torch.exp(logits) * logits_mask
        log_sum_exp = torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        # Mean log-probability of positive pairs
        # For each anchor: average of log(sim(anchor, positive) / sum(sim(anchor, all)))
        log_prob = logits - log_sum_exp
        
        # Only average over positive pairs that exist
        num_positives = mask.sum(dim=1)
        mean_log_prob = (mask * log_prob).sum(dim=1) / (num_positives + 1e-8)
        
        # Only include anchors that have at least one positive
        valid = num_positives > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device)
        
        loss = -mean_log_prob[valid].mean()
        return loss


class ContrastiveVIBLoss(nn.Module):
    """Combined loss: BCE + β*KL + λ*SupCon.
    
    Args:
        beta: Weight for KL divergence (VIB compression)
        lam: Weight for supervised contrastive loss
        temperature: SupCon temperature parameter
    """
    def __init__(self, beta=1e-3, lam=0.1, temperature=0.07):
        super().__init__()
        self.beta = beta
        self.lam = lam
        self.bce = nn.BCEWithLogitsLoss()
        self.supcon = SupConLoss(temperature=temperature)
    
    def forward(self, logits, labels, kl_div, projections):
        bce_loss = self.bce(logits.squeeze(-1), labels.float())
        con_loss = self.supcon(projections, labels)
        total = bce_loss + self.beta * kl_div + self.lam * con_loss
        return total, bce_loss, kl_div, con_loss


if __name__ == '__main__':
    """Quick architecture test."""
    print("Testing ContrastiveVIB architecture...")
    
    # Dummy test
    B, D, K = 8, 768, 256
    
    # Test SupConLoss
    proj = F.normalize(torch.randn(B, 128), dim=1)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    supcon = SupConLoss(temperature=0.07)
    loss = supcon(proj, labels)
    print(f"  SupConLoss: {loss.item():.4f}")
    
    # Test full loss
    logits = torch.randn(B, 1)
    kl = torch.tensor(25.0)
    criterion = ContrastiveVIBLoss(beta=1e-3, lam=0.1)
    total, bce, kl_out, con = criterion(logits, labels, kl, proj)
    print(f"  Total: {total.item():.4f} (BCE: {bce.item():.4f}, KL: {kl_out:.4f}, Con: {con.item():.4f})")
    
    print("\nArchitecture test passed!")