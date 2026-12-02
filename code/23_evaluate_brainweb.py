
from pathlib import Path
import csv
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity


# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models/mcdncnn_rician_5percent.pth"

CLEAN_PATH = ROOT / "data/processed/brainweb/brainweb_clean.mnc"

NOISY_FILES = {
    "3%": ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn3_rf0.mnc",
    "5%": ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn5_rf0.mnc",
    "7%": ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn7_rf0.mnc",
    "9%": ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn9_rf0.mnc",
}

OUTPUT_DIR = ROOT / "data/processed/brainweb/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
DEVICE = torch.device("cpu")


# ==========================================
# 2. MCDnCNN MODEL
# ==========================================

class MCDnCNN(nn.Module):

    def __init__(self):
        super().__init__()

        layers = []

        layers.append(
            nn.Conv2d(5, 64, kernel_size=3, padding=1, bias=True)
        )
        layers.append(nn.ReLU(inplace=True))

        for _ in range(8):
            layers.append(
                nn.Conv2d(64, 64, kernel_size=3,
                          padding=1, bias=False)
            )
            layers.append(nn.BatchNorm2d(64))
            layers.append(nn.ReLU(inplace=True))

        layers.append(
            nn.Conv2d(64, 1, kernel_size=3, padding=1, bias=True)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("\n====================================")
print("   BRAINWEB RESTORATION EXPERIMENT")
print("====================================")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = MCDnCNN().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.eval()

print("Trained IXI model loaded successfully.")
print("Device:", DEVICE)


# ==========================================
# 4. LOAD CLEAN REFERENCE
# ==========================================

clean_img = nib.load(str(CLEAN_PATH))
clean_original = clean_img.get_fdata(dtype=np.float32)

# Create a foreground mask from the clean reference.
# This is an approximate mask, not a manually labelled
# brain-only segmentation.

initial_threshold = 0.05 * np.max(clean_original)
mask = clean_original > initial_threshold

if np.count_nonzero(mask) == 0:
    raise ValueError("Foreground mask is empty.")

# Use the clean reference to determine one common scale.
scale = np.percentile(clean_original[mask], 99.5)

if scale <= 0:
    raise ValueError("Invalid intensity normalization scale.")

clean = np.clip(clean_original / scale, 0, 1)

print("\nClean reference loaded.")
print("Volume shape:", clean.shape)
print("Normalization scale:", scale)
print("Foreground voxels:", np.count_nonzero(mask))


# ==========================================
# 5. RESTORE ONE COMPLETE VOLUME
# ==========================================

def restore_volume(noisy_volume):

    # Five neighbouring slices are required.
    # Axis 1 is the slice direction used in our IXI pipeline.

    padded = np.pad(
        noisy_volume,
        ((0, 0), (2, 2), (0, 0)),
        mode="edge"
    )

    restored = np.zeros_like(noisy_volume, dtype=np.float32)

    with torch.inference_mode():

        for slice_index in range(noisy_volume.shape[1]):

            # Shape before transpose: (181, 5, 181)
            five_slices = padded[
                :, slice_index:slice_index + 5, :
            ]

            # Model input: (1, 5, height, width)
            model_input = np.transpose(
                five_slices, (1, 0, 2)
            ).copy()

            input_tensor = torch.from_numpy(
                model_input
            ).unsqueeze(0).to(DEVICE)

            predicted_noise = model(input_tensor)

            predicted_noise = predicted_noise.squeeze(
                0
            ).squeeze(0).cpu().numpy()

            # Center slice is at position 2.
            center_noisy = noisy_volume[:, slice_index, :]

            # Residual learning:
            # restored = noisy image - predicted noise
            restored[:, slice_index, :] = (
                center_noisy - predicted_noise
            )

            if (slice_index + 1) % 25 == 0:
                print(
                    f"  Processed {slice_index + 1}/"
                    f"{noisy_volume.shape[1]} slices"
                )

    return np.clip(restored, 0, 1)


# ==========================================
# 6. CALCULATE METRICS
# ==========================================

def calculate_metrics(reference, test_image, evaluation_mask):

    # MSE and PSNR over foreground voxels.
    ref_values = reference[evaluation_mask]
    test_values = test_image[evaluation_mask]

    mse = np.mean((ref_values - test_values) ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(1.0 / mse)

    # Calculate SSIM slice by slice along axis 1.
    ssim_values = []

    for i in range(reference.shape[1]):

        ref_slice = reference[:, i, :]
        test_slice = test_image[:, i, :]
        mask_slice = evaluation_mask[:, i, :]

        if np.count_nonzero(mask_slice) == 0:
            continue

        _, ssim_map = structural_similarity(
            ref_slice,
            test_slice,
            data_range=1.0,
            full=True
        )

        ssim_values.append(
            np.mean(ssim_map[mask_slice])
        )

    average_ssim = np.mean(ssim_values)

    return float(mse), float(psnr), float(average_ssim)


# ==========================================
# 7. PROCESS ALL FOUR NOISE LEVELS
# ==========================================

results = []

for noise_level, noisy_path in NOISY_FILES.items():

    print("\n====================================")
    print("Processing BrainWeb noise:", noise_level)
    print("====================================")

    if not noisy_path.exists():
        raise FileNotFoundError(f"Missing file: {noisy_path}")

    noisy_img = nib.load(str(noisy_path))
    noisy_original = noisy_img.get_fdata(dtype=np.float32)

    if noisy_original.shape != clean_original.shape:
        raise ValueError("Clean and noisy volume shapes do not match.")

    if not np.allclose(noisy_img.affine, clean_img.affine):
        raise ValueError("Clean and noisy affine matrices do not match.")

    # Apply the SAME clean-reference normalization scale.
    # Do not normalize noisy data independently.
    noisy = noisy_original / scale

    print("Noisy volume loaded.")
    print("Restoring volume...")

    restored = restore_volume(noisy)

    # Metrics are calculated against the clean reference.
    noisy_metrics = calculate_metrics(clean, noisy, mask)
    restored_metrics = calculate_metrics(clean, restored, mask)

    noisy_mse, noisy_psnr, noisy_ssim = noisy_metrics
    restored_mse, restored_psnr, restored_ssim = restored_metrics

    print("\nRESULTS:", noise_level)

    print(
        f"MSE:  {noisy_mse:.6f} -> {restored_mse:.6f}"
    )
    print(
        f"PSNR: {noisy_psnr:.4f} -> {restored_psnr:.4f} dB"
    )
    print(
        f"SSIM: {noisy_ssim:.6f} -> {restored_ssim:.6f}"
    )

    results.append({
        "Noise_Level": noise_level,
        "Noisy_MSE": noisy_mse,
        "Restored_MSE": restored_mse,
        "Noisy_PSNR": noisy_psnr,
        "Restored_PSNR": restored_psnr,
        "Noisy_SSIM": noisy_ssim,
        "Restored_SSIM": restored_ssim,
    })

    # Save restored volume as NIfTI.
    # Original BrainWeb files remain unchanged.
    output_nii = OUTPUT_DIR / f"brainweb_restored_{noise_level}.nii.gz"

    restored_img = nib.Nifti1Image(
        restored.astype(np.float32),
        noisy_img.affine
    )

    nib.save(restored_img, str(output_nii))

    # Save comparison image at the middle slice.
    middle_slice = clean.shape[1] // 2

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    axes[0].imshow(
        clean[:, middle_slice, :],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0].set_title("Clean Reference")

    axes[1].imshow(
        np.clip(noisy[:, middle_slice, :], 0, 1),
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title(f"Noisy MRI ({noise_level})")

    axes[2].imshow(
        restored[:, middle_slice, :],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[2].set_title("MCDnCNN Restored")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    image_path = OUTPUT_DIR / f"brainweb_comparison_{noise_level}.png"
    plt.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved:", output_nii.name)
    print("Saved:", image_path.name)


# ==========================================
# 8. SAVE FINAL RESULTS
# ==========================================

csv_path = OUTPUT_DIR / "brainweb_evaluation_metrics.csv"

fieldnames = list(results[0].keys())

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


print("\n====================================")
print("    BRAINWEB EVALUATION COMPLETED")
print("====================================")

print("\nFinal Summary:")

for row in results:
    print(
        f"{row['Noise_Level']:>3} | "
        f"MSE {row['Noisy_MSE']:.6f} -> "
        f"{row['Restored_MSE']:.6f} | "
        f"PSNR {row['Noisy_PSNR']:.3f} -> "
        f"{row['Restored_PSNR']:.3f} | "
        f"SSIM {row['Noisy_SSIM']:.5f} -> "
        f"{row['Restored_SSIM']:.5f}"
    )

print("\nResults saved to:", csv_path)
print("Output folder:", OUTPUT_DIR)
