"""
Dataset paths for the authors' main.py inference script.
Updated to include all test sets from CNN_synth_testset.
"""
import os

GENIMAGE_ROOT = os.path.expanduser("~/CSEN342/PROJECT/DATA/GenImage/GenImage")
FORENSYNTH_ROOT = os.path.expanduser("~/CSEN342/PROJECT/DATA/ForenSynth")
CNN_SYNTH_ROOT = os.path.expanduser("~/CSEN342/PROJECT/DATA/CNN_synth_testset")

# ─── GenImage generators (val splits) ─────────────────────────────────
GENIMAGE_GENERATORS = [
    "stable_diffusion_v_1_4", "stable_diffusion_v_1_5",
    "ADM", "glide", "Midjourney", "wukong", "VQDM", "BigGAN"
]

# ─── Build DATASET_PATHS ──────────────────────────────────────────────
DATASET_PATHS = []

# GenImage val sets
for gen in GENIMAGE_GENERATORS:
    DATASET_PATHS.append(dict(
        real_path=os.path.join(GENIMAGE_ROOT, gen, "val", "nature"),
        fake_path=os.path.join(GENIMAGE_ROOT, gen, "val", "ai"),
        data_mode="ours",
        key=gen
    ))

# CNN_synth_testset: flat models (single 0_real/1_fake)
for model_name in ["biggan", "stargan", "gaugan", "deepfake", "san", "crn", "imle"]:
    DATASET_PATHS.append(dict(
        real_path=os.path.join(CNN_SYNTH_ROOT, model_name, "0_real"),
        fake_path=os.path.join(CNN_SYNTH_ROOT, model_name, "1_fake"),
        data_mode="ours",
        key=f"CNN_{model_name}"
    ))

# CNN_synth_testset: multi-category models
# ProGAN (20 categories) — uses wang2020 mode to recursively find 0_real/1_fake
DATASET_PATHS.append(dict(
    real_path=os.path.join(CNN_SYNTH_ROOT, "progan"),
    fake_path=os.path.join(CNN_SYNTH_ROOT, "progan"),
    data_mode="wang2020",
    key="CNN_progan"
))

# CycleGAN (multiple domains)
DATASET_PATHS.append(dict(
    real_path=os.path.join(CNN_SYNTH_ROOT, "cyclegan"),
    fake_path=os.path.join(CNN_SYNTH_ROOT, "cyclegan"),
    data_mode="wang2020",
    key="CNN_cyclegan"
))

# StyleGAN (multiple domains)
DATASET_PATHS.append(dict(
    real_path=os.path.join(CNN_SYNTH_ROOT, "stylegan"),
    fake_path=os.path.join(CNN_SYNTH_ROOT, "stylegan"),
    data_mode="wang2020",
    key="CNN_stylegan"
))

# StyleGAN2 (multiple domains) — not in paper tables but available
DATASET_PATHS.append(dict(
    real_path=os.path.join(CNN_SYNTH_ROOT, "stylegan2"),
    fake_path=os.path.join(CNN_SYNTH_ROOT, "stylegan2"),
    data_mode="wang2020",
    key="CNN_stylegan2"
))