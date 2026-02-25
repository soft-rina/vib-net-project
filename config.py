"""
Configuration for VIB-Net training and evaluation.
Updated to include all test sets from CNN_synth_testset and progan_val.
"""

import os
from pathlib import Path

# ─── Dataset Paths ────────────────────────────────────────────────────
HOME = os.path.expanduser("~")

GENIMAGE_ROOT = os.path.join(HOME, "CSEN342/PROJECT/DATA/GenImage/GenImage")
FORENSYNTHS_ROOT = os.path.join(HOME, "CSEN342/PROJECT/DATA/ForenSynth")
PROGAN_VAL_ROOT = os.path.join(HOME, "CSEN342/PROJECT/DATA/progan_val")
CNN_SYNTH_ROOT = os.path.join(HOME, "CSEN342/PROJECT/DATA/CNN_synth_testset")

# ─── GenImage Generator Names ─────────────────────────────────────────
GENIMAGE_GENERATORS = [
    'stable_diffusion_v_1_4',
    'stable_diffusion_v_1_5',
    'ADM',
    'glide',
    'Midjourney',
    'wukong',
    'VQDM',
    'BigGAN',
]

GENIMAGE_DIFFUSION = [
    'stable_diffusion_v_1_4',
    'stable_diffusion_v_1_5',
    'ADM',
    'glide',
    'Midjourney',
    'wukong',
    'VQDM',
]

# ─── ForenSynths Categories (20 LSUN categories) ─────────────────────
FORENSYNTHS_CATEGORIES = [
    'airplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor',
]

# ─── CNN_synth_testset GAN models ─────────────────────────────────────
# These have subcategories (multiple folders with 0_real/1_fake)
CNN_SYNTH_MULTI = {
    'progan': FORENSYNTHS_CATEGORIES,      # 20 LSUN categories
    'cyclegan': ['orange', 'zebra', 'summer', 'apple', 'horse', 'winter'],
    'stylegan': ['car', 'cat', 'bedroom'],
    'stylegan2': ['car', 'church', 'cat', 'horse'],
}

# These are flat (single 0_real/1_fake)
CNN_SYNTH_FLAT = [
    'biggan', 'stargan', 'gaugan', 'deepfake', 'san',
    'crn', 'imle', 'seeingdark', 'whichfaceisreal',
]

# ─── Training Configs ─────────────────────────────────────────────────

SCHEME1_CONFIG = {
    'name': 'scheme1_diffusion',
    'scheme': 1,
    'description': 'Train on SD v1.4, test on diffusion + GANs',
    'train_source': 'genimage',
    'train_generator': 'stable_diffusion_v_1_4',
    'genimage_root': GENIMAGE_ROOT,
    'forensynths_root': FORENSYNTHS_ROOT,
    'progan_val_root': PROGAN_VAL_ROOT,
    'cnn_synth_root': CNN_SYNTH_ROOT,
    'batch_size': 256,
    'num_workers': 4,
    'lr': 2e-4,
    'epochs': 20,
    'optimizer': 'adam',
    'weight_decay': 0.0,
    'max_train_samples': None,
}

SCHEME2_CONFIG = {
    'name': 'scheme2_gan',
    'scheme': 2,
    'description': 'Train on ProGAN (ForenSynths), test on GANs + diffusion',
    'train_source': 'forensynths',
    'genimage_root': GENIMAGE_ROOT,
    'forensynths_root': FORENSYNTHS_ROOT,
    'progan_val_root': PROGAN_VAL_ROOT,
    'cnn_synth_root': CNN_SYNTH_ROOT,
    'batch_size': 256,
    'num_workers': 4,
    'lr': 2e-4,
    'epochs': 20,
    'optimizer': 'adam',
    'weight_decay': 0.0,
    'max_train_samples': None,
}

# ─── Model Configs ────────────────────────────────────────────────────

BASELINE_MODEL_CONFIG = {
    'name': 'vib_net_baseline',
    'model_type': 'baseline',
    'clip_model': 'ViT-L/14',
    'bottleneck_dim': 256,
    'hidden_dim': 512,
    'beta': 1e-3,
    'use_beta_annealing': False,
}

IMPROVED_MODEL_CONFIG = {
    'name': 'multiscale_patch_vib',
    'model_type': 'improved',
    'clip_model': 'ViT-L/14',
    'patch_bottleneck_dim': 128,
    'global_bottleneck_dim': 128,
    'hidden_dim': 256,
    'num_heads': 8,
    'use_class_conditional_prior': True,
    'beta_min': 1e-5,
    'beta_max': 1e-3,
    'use_beta_annealing': True,
    'warmup_fraction': 0.2,
}

# ─── Evaluation Test Sets ─────────────────────────────────────────────
# Each entry: (source_type, path_info)
#   source_type = 'genimage' | 'cnn_synth_flat' | 'cnn_synth_multi'
#   For genimage: path_info = generator folder name
#   For cnn_synth_flat: path_info = subfolder name in CNN_synth_testset
#   For cnn_synth_multi: path_info = (subfolder, list_of_categories)

# Scheme 1: Train on SD v1.4 → test on everything
# Matches paper Tables 1 & 2
SCHEME1_TEST_GENERATORS = {
    # --- Diffusion Models (in-distribution family) ---
    'SDv1.4':     ('genimage', 'stable_diffusion_v_1_4'),
    'SDv1.5':     ('genimage', 'stable_diffusion_v_1_5'),
    'ADM':        ('genimage', 'ADM'),
    'GLIDE':      ('genimage', 'glide'),
    'Midjourney': ('genimage', 'Midjourney'),
    'Wukong':     ('genimage', 'wukong'),
    'VQDM':       ('genimage', 'VQDM'),
    # --- GANs (cross-genera, from CNN_synth_testset) ---
    'ProGAN':     ('cnn_synth_multi', ('progan', FORENSYNTHS_CATEGORIES)),
    'CycleGAN':   ('cnn_synth_multi', ('cyclegan', ['orange', 'zebra', 'summer', 'apple', 'horse', 'winter'])),
    'BigGAN':     ('cnn_synth_flat', 'biggan'),
    'StyleGAN':   ('cnn_synth_multi', ('stylegan', ['car', 'cat', 'bedroom'])),
    'StarGAN':    ('cnn_synth_flat', 'stargan'),
    'GauGAN':     ('cnn_synth_flat', 'gaugan'),
    # --- Others ---
    'Deepfake':   ('cnn_synth_flat', 'deepfake'),
    'SAN':        ('cnn_synth_flat', 'san'),
}

# Scheme 2: Train on ProGAN → test on everything
# Matches paper Tables 3 & 4
SCHEME2_TEST_GENERATORS = {
    # --- GANs (in-distribution family) ---
    'ProGAN':     ('cnn_synth_multi', ('progan', FORENSYNTHS_CATEGORIES)),
    'CycleGAN':   ('cnn_synth_multi', ('cyclegan', ['orange', 'zebra', 'summer', 'apple', 'horse', 'winter'])),
    'BigGAN':     ('cnn_synth_flat', 'biggan'),
    'StyleGAN':   ('cnn_synth_multi', ('stylegan', ['car', 'cat', 'bedroom'])),
    'StarGAN':    ('cnn_synth_flat', 'stargan'),
    'GauGAN':     ('cnn_synth_flat', 'gaugan'),
    # --- Perceptual loss ---
    'CRN':        ('cnn_synth_flat', 'crn'),
    'IMLE':       ('cnn_synth_flat', 'imle'),
    # --- Others ---
    'Deepfake':   ('cnn_synth_flat', 'deepfake'),
    'SAN':        ('cnn_synth_flat', 'san'),
    # --- Diffusion Models (cross-genera) ---
    'SDv1.4':     ('genimage', 'stable_diffusion_v_1_4'),
    'SDv1.5':     ('genimage', 'stable_diffusion_v_1_5'),
    'ADM':        ('genimage', 'ADM'),
    'GLIDE':      ('genimage', 'glide'),
    'Midjourney': ('genimage', 'Midjourney'),
    'Wukong':     ('genimage', 'wukong'),
    'VQDM':       ('genimage', 'VQDM'),
}

# ─── Output Paths ─────────────────────────────────────────────────────
CHECKPOINT_DIR = os.path.join(HOME, "CSEN342/PROJECT/checkpoints")
LOG_DIR = os.path.join(HOME, "CSEN342/PROJECT/logs")
RESULTS_DIR = os.path.join(HOME, "CSEN342/PROJECT/results")


def get_checkpoint_path(scheme, model_name):
    d = os.path.join(CHECKPOINT_DIR, f"scheme{scheme}_{model_name}")
    os.makedirs(d, exist_ok=True)
    return d

def get_log_path(scheme, model_name):
    d = os.path.join(LOG_DIR, f"scheme{scheme}_{model_name}")
    os.makedirs(d, exist_ok=True)
    return d

def get_results_path(scheme, model_name):
    d = os.path.join(RESULTS_DIR, f"scheme{scheme}_{model_name}")
    os.makedirs(d, exist_ok=True)
    return d


# ─── Helper: resolve test set paths ──────────────────────────────────

def resolve_test_paths(generator_name, source_info):
    """
    Given a test generator entry, return list of (real_dir, fake_dir) tuples.

    Returns:
        list of (real_path, fake_path) tuples
    """
    source_type = source_info[0]
    path_info = source_info[1]

    pairs = []

    if source_type == 'genimage':
        # Single val folder: val/nature + val/ai
        gen_folder = path_info
        real = os.path.join(GENIMAGE_ROOT, gen_folder, 'val', 'nature')
        fake = os.path.join(GENIMAGE_ROOT, gen_folder, 'val', 'ai')
        pairs.append((real, fake))

    elif source_type == 'cnn_synth_flat':
        # Single 0_real + 1_fake folder
        subfolder = path_info
        real = os.path.join(CNN_SYNTH_ROOT, subfolder, '0_real')
        fake = os.path.join(CNN_SYNTH_ROOT, subfolder, '1_fake')
        pairs.append((real, fake))

    elif source_type == 'cnn_synth_multi':
        # Multiple subcategories, each with 0_real/1_fake
        subfolder, categories = path_info
        for cat in categories:
            real = os.path.join(CNN_SYNTH_ROOT, subfolder, cat, '0_real')
            fake = os.path.join(CNN_SYNTH_ROOT, subfolder, cat, '1_fake')
            if os.path.isdir(real) and os.path.isdir(fake):
                pairs.append((real, fake))

    return pairs