"""
Patch-Shuffle Classifier for AI-Generated Image Detection.

Inspired by: "Breaking Semantic Artifacts for Generalized AI-Generated
Image Detection" (NeurIPS 2024)

Core idea: AI detectors overfit to semantic shortcuts ("images with trees
tend to be fake because SD v1.4 training data has lots of trees"). Patch
shuffling destroys semantic content while preserving low-level texture
and artifact patterns within each patch.

Architecture:
  Input image (224×224)
    → CLIP ViT-L/14 patch embedding (conv1: 14×14 stride → 256 patches)
    → Randomly shuffle patch positions (before positional embeddings)
    → Add positional embeddings (now mismatched — no spatial coherence)
    → CLIP ViT-L/14 transformer (frozen)
    → CLS token (768-d after projection)
    → Classifier head → real/fake

Why it works:
  After shuffling, the transformer sees patches in random positions with
  wrong positional embeddings. It cannot reconstruct a coherent scene or
  use "this looks like a dog photo" as a shortcut. But within each 14×14
  patch, texture artifacts (noise patterns, frequency signatures,
  upsampling artifacts) are fully preserved.

Comparison to VIB-Net:
  - VIB-Net: compresses CLIP features via information bottleneck
  - Patch-Shuffle: prevents CLIP from forming semantic features in the
    first place by destroying spatial structure at the input
  - Both target generalization, but from opposite ends: VIB compresses
    after the fact, shuffle prevents overfitting at the source
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchShuffleClassifier(nn.Module):
    """Patch-Shuffle Classifier using frozen CLIP ViT-L/14.

    Shuffles patch embeddings before the transformer to force the model
    to detect based on local texture artifacts rather than global semantics.

    Args:
        clip_model: Loaded CLIP model (from original_model.py build_model)
        head: Type of classifier head ('linear' or 'mlp')
        hidden_dim: Hidden dimension for MLP head (ignored if head='linear')
        dropout: Dropout rate before classifier
        shuffle_during_eval: Whether to shuffle during evaluation.
            True = always shuffle (consistent with training).
            False = no shuffle at eval (ablation: measures shuffle effect).
    """
    def __init__(self, clip_model, head='mlp', hidden_dim=256,
                 dropout=0.1, shuffle_during_eval=True):
        super().__init__()

        # Frozen CLIP visual encoder
        self.visual = clip_model.visual
        for param in self.visual.parameters():
            param.requires_grad = False

        # ViT-L/14: width=1024 internally, output_dim=768 after projection
        self.visual_width = self.visual.conv1.weight.shape[0]  # 1024
        self.output_dim = self.visual.output_dim                # 768
        self.n_patches = (self.visual.input_resolution //
                          self.visual.conv1.weight.shape[-1]) ** 2  # 256

        self.shuffle_during_eval = shuffle_during_eval

        # Classifier head on CLS token (768-d)
        self.dropout = nn.Dropout(dropout)
        if head == 'linear':
            self.classifier = nn.Linear(self.output_dim, 1)
        elif head == 'mlp':
            self.classifier = nn.Sequential(
                nn.Linear(self.output_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )
        else:
            raise ValueError(f"Unknown head type: {head}")

        self.head_type = head

    def forward_visual_shuffled(self, x):
        """Run CLIP visual encoder with patch shuffling.

        The key modification: after conv1 creates patch embeddings,
        we randomly permute patch positions BEFORE adding positional
        embeddings and running through the transformer.

        Args:
            x: Input images [B, 3, 224, 224]
        Returns:
            cls_feature: [B, 768] CLS token after projection
        """
        v = self.visual
        x = x.type(v.conv1.weight.dtype)

        # Step 1: Patch embedding via conv1
        # conv1: [B, 3, 224, 224] → [B, 1024, 16, 16]
        x = v.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, 1024, 256]
        x = x.permute(0, 2, 1)                       # [B, 256, 1024]

        # Step 2: SHUFFLE patch positions
        # Each image in the batch gets its own random permutation
        if self.training or self.shuffle_during_eval:
            B, N, D = x.shape
            for i in range(B):
                perm = torch.randperm(N, device=x.device)
                x[i] = x[i][perm]

        # Step 3: Prepend CLS token
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1)  # [B, 257, 1024]

        # Step 4: Add positional embeddings (now mismatched for patches!)
        # CLS position (index 0) is still correct.
        # Patch positions are "wrong" — patch that was at position 5 now
        # gets position 200's embedding. This further destroys spatial info.
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)

        # Step 5: Transformer
        x = x.permute(1, 0, 2)           # [257, B, 1024] (LND format)
        _, x = v.transformer(x)           # returns (out_dict, x)
        x = x.permute(1, 0, 2)           # [B, 257, 1024]

        # Step 6: Extract CLS and project
        x = v.ln_post(x[:, 0, :])        # [B, 1024]
        if v.proj is not None:
            x = x @ v.proj                # [B, 768]

        return x

    def forward(self, x):
        """
        Args:
            x: Input images [B, 3, 224, 224]
        Returns:
            logits: [B, 1] classification logits
        """
        # Extract features with shuffled patches (frozen)
        with torch.no_grad():
            features = self.forward_visual_shuffled(x)

        # Cast to float32 for classifier head
        features = features.float()

        # Classify
        features = self.dropout(features)
        logits = self.classifier(features)

        return logits

    def trainable_parameters(self):
        """Return only the trainable parameters (classifier head)."""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        """Count trainable vs total parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        frozen = total - trainable
        return {'trainable': trainable, 'frozen': frozen, 'total': total}


class PatchShuffleVIB(nn.Module):
    """Patch-Shuffle + VIB: combines shuffle with information bottleneck.

    Variant that applies patch shuffling AND the VIB compression module.
    Tests whether shuffle + bottleneck together are stronger than either alone.

    Architecture:
      Shuffled CLIP features (768-d)
        → VIB encoder: FC(768→1024) → FC(1024→1024) → FC(1024→2K)
        → Reparameterize z ~ N(μ, σ²)
        → FC(K→1) → real/fake

    Args:
        clip_model: Loaded CLIP model
        k: Bottleneck dimension (default 256)
        dropout: Dropout rate (default 0.5, matching baseline VIB)
    """
    def __init__(self, clip_model, k=256, dropout=0.5, shuffle_during_eval=True):
        super().__init__()

        # Reuse the shuffle mechanism
        self.shuffle_encoder = PatchShuffleClassifier(
            clip_model, head='linear',  # head won't be used
            shuffle_during_eval=shuffle_during_eval
        )
        # We only use its forward_visual_shuffled, not its classifier

        output_dim = self.shuffle_encoder.output_dim  # 768

        # VIB Module (identical to authors' architecture)
        self.dropout = nn.Dropout(dropout)
        self.fc_1 = nn.Linear(output_dim, 1024)
        self.fc_2 = nn.Linear(1024, 1024)
        self.fc_3 = nn.Linear(1024, k * 2)  # → μ(k) + σ(k)
        self.k = k

        # Classifier
        self.decode = nn.Linear(k, 1)

    def forward(self, x):
        """
        Returns:
            logits: [B, 1]
            kl_div: scalar KL divergence
        """
        with torch.no_grad():
            features = self.shuffle_encoder.forward_visual_shuffled(x)

        features = features.float()

        # VIB module
        features = self.dropout(features)
        features = F.relu(self.fc_1(features))
        features = F.relu(self.fc_2(features))
        statistics = self.fc_3(features)

        mu = statistics[:, :self.k]
        std = F.softplus(statistics[:, self.k:] - 5, beta=1)

        if self.training:
            z = mu + std * torch.randn_like(std)
        else:
            z = mu

        logits = self.decode(z)

        kl_div = 0.5 * (mu.pow(2) + std.pow(2) - 2 * torch.log(std + 1e-8) - 1
                         ).sum(dim=1).mean()

        return logits, kl_div

    def trainable_parameters(self):
        """Return trainable parameters (VIB module + classifier)."""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        frozen = total - trainable
        return {'trainable': trainable, 'frozen': frozen, 'total': total}


# === Loss functions ===

class BCELoss(nn.Module):
    """Simple BCE loss for the plain patch-shuffle classifier."""
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, labels):
        return self.bce(logits.squeeze(-1), labels.float())


class VIBLoss(nn.Module):
    """BCE + KL loss for the PatchShuffleVIB variant."""
    def __init__(self, beta=1e-3):
        super().__init__()
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, labels, kl_div):
        bce_loss = self.bce(logits.squeeze(-1), labels.float())
        total = bce_loss + self.beta * kl_div
        return total, bce_loss, kl_div


if __name__ == '__main__':
    """Quick architecture test without real CLIP weights."""
    print("Testing PatchShuffleClassifier architecture...")

    class DummyTransformer(nn.Module):
        def forward(self, x):
            return {}, x  # (out_dict, x)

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
            self.input_resolution = 224
            self.transformer = DummyTransformer()

    class DummyCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = DummyVisual()

    dummy_clip = DummyCLIP()

    # Test plain classifier
    print("\n--- PatchShuffleClassifier (MLP head) ---")
    model = PatchShuffleClassifier(dummy_clip, head='mlp', hidden_dim=256)
    counts = model.count_parameters()
    print(f"  Trainable: {counts['trainable']:,}")
    print(f"  Frozen:    {counts['frozen']:,}")

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    print(f"  Input:  {x.shape}")
    print(f"  Output: {logits.shape}")

    # Test linear head
    print("\n--- PatchShuffleClassifier (linear head) ---")
    model_lin = PatchShuffleClassifier(dummy_clip, head='linear')
    counts_lin = model_lin.count_parameters()
    print(f"  Trainable: {counts_lin['trainable']:,} (just {768}+1 = 769!)")

    # Test VIB variant
    print("\n--- PatchShuffleVIB ---")
    model_vib = PatchShuffleVIB(dummy_clip, k=256)
    counts_vib = model_vib.count_parameters()
    print(f"  Trainable: {counts_vib['trainable']:,}")

    logits_vib, kl = model_vib(x)
    print(f"  Output: logits={logits_vib.shape}, kl={kl.item():.4f}")

    print("\nTrainable parameter listing (MLP head):")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {list(param.shape)}")

    print("\nAll tests passed!")