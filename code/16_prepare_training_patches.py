
from pathlib import Path
import csv
import re

import nibabel as nib
import numpy as np


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data/raw/ixi_tiny/ixi_tiny/image"
LABEL_DIR = ROOT / "data/raw/ixi_tiny/ixi_tiny/label"
SPLIT_FILE = ROOT / "data/processed/ixi/ixi_subject_split.csv"

OUTPUT_DIR = ROOT / "data/processed/ixi/training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATCH_SIZE = 40
PATCHES_PER_SLICE = 5
NOISE_PERCENT = 5
SEED = 42


# --------------------------------------------------
# 1. READ TRAINING SUBJECTS
# --------------------------------------------------

training_subjects = []

with open(SPLIT_FILE, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        row_text = " ".join(str(v) for v in row.values()).lower()

        match = re.search(
            r"IXI\d+-(?:HH|Guys|IOP)-\d+",
            " ".join(str(v) for v in row.values()),
            re.IGNORECASE
        )

        if match and "train" in row_text:
            subject = match.group(0)

            if subject not in training_subjects:
                training_subjects.append(subject)

if len(training_subjects) != 20:
    raise ValueError(
        f"Expected 20 training subjects, found {len(training_subjects)}. "
        "Check the subject split CSV."
    )

print("Training subjects found:", len(training_subjects))


# --------------------------------------------------
# 2. PREPARE STORAGE
# --------------------------------------------------

rng = np.random.default_rng(SEED)

all_inputs = []
all_targets = []

total_patches = 0


# --------------------------------------------------
# 3. PROCESS EACH TRAINING MRI
# --------------------------------------------------

for subject_number, subject in enumerate(training_subjects, start=1):

    image_files = list(IMAGE_DIR.glob(f"{subject}*image.nii.gz"))
    label_files = list(LABEL_DIR.glob(f"{subject}*label.nii.gz"))

    if not image_files or not label_files:
        print("Skipping missing subject:", subject)
        continue

    image = nib.load(str(image_files[0])).get_fdata().astype(np.float32)
    mask = nib.load(str(label_files[0])).get_fdata() > 0.5

    if image.shape != mask.shape:
        print("Skipping shape mismatch:", subject)
        continue

    # Normalize MRI using the brain mask.
    brain_values = image[mask]
    brain_values = brain_values[np.isfinite(brain_values)]

    if brain_values.size == 0:
        print("Skipping empty brain:", subject)
        continue

    scale = np.percentile(brain_values, 99.5)

    if scale <= 0:
        print("Skipping invalid intensity:", subject)
        continue

    clean = np.clip(image / scale, 0, 1)
    clean[~mask] = 0

    # Generate Rician noise.
    sigma = (NOISE_PERCENT / 100) * float(clean[mask].mean())

    noise_real = rng.normal(0, sigma, clean.shape).astype(np.float32)
    noise_imag = rng.normal(0, sigma, clean.shape).astype(np.float32)

    noisy = np.sqrt(
        (clean + noise_real) ** 2 + noise_imag ** 2
    ).astype(np.float32)

    noisy[~mask] = 0

    residual = noisy - clean

    # Our volume shape is (83, 44, 55).
    # We use axis 1 as the slice direction.
    # Each 2D slice is therefore 83 x 55.

    subject_patches = 0

    for center in range(2, clean.shape[1] - 2):

        # Five adjacent noisy slices -> five input channels.
        five_slices = noisy[:, center-2:center+3, :]
        five_slices = np.transpose(five_slices, (1, 0, 2))

        # Noise residual for the centre slice.
        target_slice = residual[:, center, :]

        center_mask = mask[:, center, :]

        for _ in range(PATCHES_PER_SLICE):

            # Find a crop containing a reasonable amount of brain.
            selected = False

            for attempt in range(300):

                x = rng.integers(0, clean.shape[0] - PATCH_SIZE + 1)
                y = rng.integers(0, clean.shape[2] - PATCH_SIZE + 1)

                mask_patch = center_mask[
                    x:x+PATCH_SIZE,
                    y:y+PATCH_SIZE
                ]

                if mask_patch.mean() >= 0.15:
                    selected = True
                    break

            if not selected:
                continue

            input_patch = five_slices[
                :,
                x:x+PATCH_SIZE,
                y:y+PATCH_SIZE
            ]

            target_patch = target_slice[
                x:x+PATCH_SIZE,
                y:y+PATCH_SIZE
            ]

            all_inputs.append(input_patch)
            all_targets.append(target_patch[np.newaxis, :, :])

            subject_patches += 1

    total_patches += subject_patches

    print(
        f"[{subject_number}/20] {subject}: "
        f"{subject_patches} patches generated"
    )


# --------------------------------------------------
# 4. CONVERT TO NUMPY ARRAYS
# --------------------------------------------------

if not all_inputs:
    raise RuntimeError("No training patches were generated.")

X = np.stack(all_inputs).astype(np.float32)
Y = np.stack(all_targets).astype(np.float32)

print("\n========== TRAINING DATA SUMMARY ==========")
print("Input shape:", X.shape)
print("Target shape:", Y.shape)
print("Total patches:", total_patches)


# --------------------------------------------------
# 5. SAVE TRAINING DATA
# --------------------------------------------------

output_file = OUTPUT_DIR / "ixi_rician_5percent_training.npz"

np.savez_compressed(
    output_file,
    X=X,
    Y=Y,
    noise_percent=NOISE_PERCENT,
    patch_size=PATCH_SIZE
)

print("\nTraining patches saved successfully:")
print(output_file)
print("\nNEXT: MCDnCNN MODEL TRAINING")
