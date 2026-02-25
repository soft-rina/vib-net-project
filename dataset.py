"""
Dataset loading for VIB-Net experiments.
Supports ForenSynths (GAN-based) and GenImage (Diffusion-based) datasets.
"""

import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter
import io
import numpy as np


# ─── Data Augmentation (matches paper: Gaussian blur + JPEG compression) ───

class GaussianBlur:
    """Random Gaussian blur augmentation."""
    def __init__(self, p=0.1, radius_range=(0.5, 1.0)):
        self.p = p
        self.radius_range = radius_range

    def __call__(self, img):
        if random.random() < self.p:
            radius = random.uniform(*self.radius_range)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img


class JPEGCompression:
    """Random JPEG compression augmentation."""
    def __init__(self, p=0.1, quality_range=(75, 100)):
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img):
        if random.random() < self.p:
            quality = random.randint(*self.quality_range)
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=quality)
            buffer.seek(0)
            img = Image.open(buffer).copy()
            buffer.close()
        return img


def get_transforms(split='train', image_size=224):
    """Get data transforms matching the paper's augmentation strategy."""
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            GaussianBlur(p=0.1),
            JPEGCompression(p=0.1, quality_range=(75, 100)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],   # CLIP normalization
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])


# ─── GenImage Dataset ───

class GenImageDataset(Dataset):
    """
    GenImage dataset loader.
    Structure: GenImage/{generator}/{train,val}/{ai,nature}/
    Labels: nature=0 (real), ai=1 (fake)
    """
    def __init__(self, root, generator='stable_diffusion_v_1_4', split='train',
                 transform=None, max_samples=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []

        gen_dir = self.root / generator / split
        if not gen_dir.exists():
            raise FileNotFoundError(f"GenImage directory not found: {gen_dir}")

        # Load real images (nature)
        nature_dir = gen_dir / 'nature'
        if nature_dir.exists():
            for img_path in sorted(nature_dir.rglob('*')):
                if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                    self.samples.append((str(img_path), 0))

        # Load AI-generated images
        ai_dir = gen_dir / 'ai'
        if ai_dir.exists():
            for img_path in sorted(ai_dir.rglob('*')):
                if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                    self.samples.append((str(img_path), 1))

        if max_samples and len(self.samples) > max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

        print(f"[GenImage] {generator}/{split}: {len(self.samples)} images "
              f"({sum(1 for _, l in self.samples if l == 0)} real, "
              f"{sum(1 for _, l in self.samples if l == 1)} fake)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a random other sample
            return self.__getitem__(random.randint(0, len(self.samples) - 1))
        if self.transform:
            img = self.transform(img)
        return img, label


# ─── ForenSynths Dataset ───

class ForenSynthsDataset(Dataset):
    """
    ForenSynths dataset loader (CNNDetection).
    Structure: ForenSynth/{category}/{0_real, 1_fake}/
    Labels: 0_real=0, 1_fake=1
    """
    def __init__(self, root, split='train', transform=None,
                 categories=None, max_samples_per_category=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []

        all_categories = [
            'airplane', 'bicycle', 'bird', 'boat', 'bottle',
            'bus', 'car', 'cat', 'chair', 'cow',
            'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
        categories = categories or all_categories

        for cat in categories:
            cat_dir = self.root / cat

            # Real images
            real_dir = cat_dir / '0_real'
            if real_dir.exists():
                real_imgs = sorted([
                    str(p) for p in real_dir.rglob('*')
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
                ])
                if split == 'train':
                    real_imgs = real_imgs[:int(len(real_imgs) * 0.9)]
                else:
                    real_imgs = real_imgs[int(len(real_imgs) * 0.9):]

                if max_samples_per_category:
                    real_imgs = real_imgs[:max_samples_per_category]
                self.samples.extend([(p, 0) for p in real_imgs])

            # Fake images
            fake_dir = cat_dir / '1_fake'
            if fake_dir.exists():
                fake_imgs = sorted([
                    str(p) for p in fake_dir.rglob('*')
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
                ])
                if split == 'train':
                    fake_imgs = fake_imgs[:int(len(fake_imgs) * 0.9)]
                else:
                    fake_imgs = fake_imgs[int(len(fake_imgs) * 0.9):]

                if max_samples_per_category:
                    fake_imgs = fake_imgs[:max_samples_per_category]
                self.samples.extend([(p, 1) for p in fake_imgs])

        print(f"[ForenSynths] {split}: {len(self.samples)} images "
              f"({sum(1 for _, l in self.samples if l == 0)} real, "
              f"{sum(1 for _, l in self.samples if l == 1)} fake)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return self.__getitem__(random.randint(0, len(self.samples) - 1))
        if self.transform:
            img = self.transform(img)
        return img, label


# ─── Generic test dataset for evaluating on specific generators ───

class GeneratorTestDataset(Dataset):
    """Load test images from a specific generator for evaluation."""
    def __init__(self, real_dir, fake_dir, transform=None, max_samples=None):
        self.transform = transform
        self.samples = []

        for img_path in sorted(Path(real_dir).rglob('*')):
            if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                self.samples.append((str(img_path), 0))

        for img_path in sorted(Path(fake_dir).rglob('*')):
            if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                self.samples.append((str(img_path), 1))

        if max_samples and len(self.samples) > max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

        n_real = sum(1 for _, l in self.samples if l == 0)
        n_fake = sum(1 for _, l in self.samples if l == 1)
        print(f"  Test set: {len(self.samples)} images ({n_real} real, {n_fake} fake)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception:
            return self.__getitem__(random.randint(0, len(self.samples) - 1))
        if self.transform:
            img = self.transform(img)
        return img, label


# ─── Dataloader factory ───

def create_dataloaders(config):
    """
    Create train and test dataloaders based on the experimental scheme.

    config should have:
        - scheme: 1 (train on SD v1.4) or 2 (train on ProGAN)
        - genimage_root: path to GenImage dataset
        - forensynths_root: path to ForenSynths dataset
        - batch_size: int
        - num_workers: int
        - max_train_samples: optional cap on training data
    """
    train_transform = get_transforms('train')
    test_transform = get_transforms('test')

    if config['scheme'] == 1:
        # Scheme 1: Train on Stable Diffusion v1.4 from GenImage
        train_dataset = GenImageDataset(
            root=config['genimage_root'],
            generator='stable_diffusion_v_1_4',
            split='train',
            transform=train_transform,
            max_samples=config.get('max_train_samples'),
        )
    elif config['scheme'] == 2:
        # Scheme 2: Train on ProGAN from ForenSynths
        train_dataset = ForenSynthsDataset(
            root=config['forensynths_root'],
            split='train',
            transform=train_transform,
        )
    else:
        raise ValueError(f"Unknown scheme: {config['scheme']}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get('batch_size', 256),
        shuffle=True,
        num_workers=config.get('num_workers', 4),
        pin_memory=True,
        drop_last=True,
    )

    return train_loader