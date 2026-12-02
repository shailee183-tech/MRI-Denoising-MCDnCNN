
from pathlib import Path
import csv
import re

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "image"
LABEL_DIR = ROOT / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "label"

SPLIT_FILE = ROOT / "data" / "processed" / "ixi" / "ixi_subject_split.csv"

OUTPUT_DIR = ROOT / "data" / "processed" / "ixi" / "rician_demo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NOISE_PERCENT = 5
RANDOM_SEED = 42


# --------------------------------------------------
# 2. GET ONE TRAINING SUBJECT FROM THE SPLIT FILE
# --------------------------------------------------

selected_subject = None

with open(SPLIT_FILE, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        row_text = " ".join(str(value) for value in row.values()).lower()

        subject_match = re.search(
            r"IXI\d+-(?:HH|Guys|IOP)-\d+",
            " ".join(str(value) for value in row.values()),
            re.IGNORECASE
        )

        if subject_match and "train" in row_text:
            selected_subject = subject_match.group(0)
            break

if selected_subject is None:
    raise ValueError(
        "Could not identify a training subject in the split CSV. "
        "Please share the CSV header and first few rows."
    )

print("Selected training subject:", selected_subject)


# --------------------------------------------------
# 3. FIND MRI IMAGE AND BRAIN MASK
# --------------------------------------------------

image_files = list(IMAGE_DIR.glob(f"{selected_subject}*image.nii.gz"))
label_files = list(LABEL_DIR.glob(f"{selected_subject}*label.nii.gz"))

if not image_files:
    raise FileNotFoundError(f"MRI image not found for {selected_subject}")

if not label_files:
    raise FileNotFoundError(f"Brain mask not found for {selected_subject}")

image_path = image_files[0]
label_path = label_files[0]

print("MRI file:", image_path.name)
print("Mask file:", label_path.name)


# --------------------------------------------------
# 4. LOAD MRI AND MASK
# --------------------------------------------------

clean_original = nib.load(str(image_path)).get_fdata().astype(np.float32)
mask = nib.load(str(label_path)).get_fdata() > 0.5

if clean_original.shape != mask.shape:
    raise ValueError("MRI and mask dimensions do not match.")

# Use the brain mask to calculate the normalization scale.
brain_values = clean_original[mask]
brain_values = brain_values[np.isfinite(brain_values)]

if brain_values.size == 0:
    raise ValueError("The brain mask contains no valid MRI values.")

intensity_scale = np.percentile(brain_values, 99.5)

if intensity_scale <= 0:
    raise ValueError("Invalid MRI intensity normalization scale.")

clean = np.clip(clean_original / intensity_scale, 0, 1)
clean[~mask] = 0

print("MRI dimensions:", clean.shape)
print("Normalization scale:", round(float(intensity_scale), 4))


# --------------------------------------------------
# 5. GENERATE RICIAN NOISE
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

mean_brain_intensity = float(clean[mask].mean())
sigma = (NOISE_PERCENT / 100) * mean_brain_intensity

noise_real = rng.normal(0, sigma, clean.shape).astype(np.float32)
noise_imag = rng.normal(0, sigma, clean.shape).astype(np.float32)

noisy = np.sqrt(
    (clean + noise_real) ** 2 + noise_imag ** 2
).astype(np.float32)

# Focus this first experiment on the brain region.
noisy[~mask] = 0

# Residual is the noise component the network will learn to predict.
noise_residual = noisy - clean


# --------------------------------------------------
# 6. SAVE THE CLEAN AND NOISY MRI PAIR
# --------------------------------------------------

sample_path = OUTPUT_DIR / f"{selected_subject}_rician_{NOISE_PERCENT}percent.npz"

np.savez_compressed(
    sample_path,
    clean=clean.astype(np.float32),
    noisy=noisy.astype(np.float32),
    noise_residual=noise_residual.astype(np.float32),
    mask=mask.astype(np.uint8),
    sigma=np.float32(sigma)
)

print("\nSaved MRI sample:", sample_path)
print("Noise level:", NOISE_PERCENT, "%")
print("Sigma:", round(sigma, 6))


# --------------------------------------------------
# 7. DISPLAY A CENTRAL SLICE
# --------------------------------------------------

# Volume dimensions are (83, 44, 55).
# Display a 2D slice with dimensions 83 x 55.
middle_slice = clean.shape[1] // 2

clean_slice = clean[:, middle_slice, :]
noisy_slice = noisy[:, middle_slice, :]
residual_slice = noise_residual[:, middle_slice, :]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

axes[0].imshow(clean_slice.T, cmap="gray", origin="lower")
axes[0].set_title("Clean MRI")

axes[1].imshow(noisy_slice.T, cmap="gray", origin="lower")
axes[1].set_title("Rician Noisy MRI (5%)")

im = axes[2].imshow(residual_slice.T, cmap="gray", origin="lower")
axes[2].set_title("Noise Residual")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plot_path = OUTPUT_DIR / f"{selected_subject}_rician_comparison.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()

print("Saved comparison image:", plot_path)
print("\nRICIAN NOISE GENERATION COMPLETED.")
