
import os
import csv
import re
import glob
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.getcwd()

IMAGE_DIR = os.path.join(
    BASE_DIR, "data", "raw", "ixi_tiny",
    "ixi_tiny", "image"
)

LABEL_DIR = os.path.join(
    BASE_DIR, "data", "raw", "ixi_tiny",
    "ixi_tiny", "label"
)

SPLIT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "ixi",
    "ixi_subject_split.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models",
    "mcdncnn_rician_5percent.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed",
    "ixi", "testing"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cpu")
NOISE_LEVEL = 0.05
RANDOM_SEED = 123

torch.set_num_threads(2)


# ==========================================
# MCDnCNN ARCHITECTURE
# ==========================================


class MCDnCNN(nn.Module):

    def __init__(self):
        super().__init__()

        layers = []

        # First convolution: 5 input channels -> 64 filters
        layers.append(
            nn.Conv2d(
                5, 64,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        layers.append(nn.ReLU(inplace=True))

        # Eight middle convolution layers
        for _ in range(8):

            layers.append(
                nn.Conv2d(
                    64, 64,
                    kernel_size=3,
                    padding=1,
                    bias=False
                )
            )

            layers.append(nn.BatchNorm2d(64))
            layers.append(nn.ReLU(inplace=True))

        # Final convolution: 64 filters -> 1 noise channel
        layers.append(
            nn.Conv2d(
                64, 1,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)



# ==========================================
# FIND AN UNSEEN HH TEST SUBJECT
# ==========================================


def get_test_subjects():

    test_subjects = []

    with open(SPLIT_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:

            values = [str(v).strip() for v in row.values()]
            row_text = " ".join(values).lower()

            subject_match = None

            for value in values:
                match = re.search(
                    r"IXI\d+-[A-Za-z]+-\d+",
                    value
                )

                if match:
                    subject_match = match.group(0)
                    break

            is_test = (
                "test" in row_text
                and "train" not in row_text
            )

            is_hh = (
                subject_match is not None
                and "-HH-" in subject_match
            )

            if is_test and is_hh:
                test_subjects.append(subject_match)

    return sorted(set(test_subjects))



# ==========================================
# FIND SUBJECT IMAGE AND LABEL
# ==========================================

def find_subject_file(folder, subject_id):

    matches = glob.glob(
        os.path.join(folder, "**", subject_id + "*.nii*"),
        recursive=True
    )

    if not matches:
        raise FileNotFoundError(
            f"File not found for {subject_id} in {folder}"
        )

    return matches[0]


# ==========================================
# LOAD AND NORMALIZE MRI
# ==========================================

def load_mri(subject_id):

    image_path = find_subject_file(
        IMAGE_DIR, subject_id
    )

    label_path = find_subject_file(
        LABEL_DIR, subject_id
    )

    image_nii = nib.load(image_path)
    label_nii = nib.load(label_path)

    image = image_nii.get_fdata().astype(np.float32)
    mask = label_nii.get_fdata() > 0

    if image.shape != mask.shape:
        raise ValueError("Image and mask dimensions differ.")

    brain_values = image[mask]

    if brain_values.size == 0:
        raise ValueError("Empty brain mask.")

    scale = np.percentile(brain_values, 99.5)

    clean = np.clip(image / scale, 0, 1)
    clean[~mask] = 0

    return clean.astype(np.float32), mask, image_nii


# ==========================================
# GENERATE 5% RICIAN NOISE
# ==========================================

def add_rician_noise(clean, mask):

    rng = np.random.default_rng(RANDOM_SEED)

    sigma = NOISE_LEVEL * np.mean(clean[mask])

    noise_real = rng.normal(
        0, sigma, clean.shape
    )

    noise_imag = rng.normal(
        0, sigma, clean.shape
    )

    noisy = np.sqrt(
        (clean + noise_real) ** 2
        + noise_imag ** 2
    )

    noisy[~mask] = 0

    return noisy.astype(np.float32), sigma


# ==========================================
# RESTORE MRI USING MCDnCNN
# ==========================================


def restore_mri(model, noisy, mask):

    restored = np.zeros_like(noisy)

    total_slices = noisy.shape[1]

    # Replicate edge slices so every slice has
    # five input channels, including boundaries.
    padded = np.pad(
        noisy,
        ((0, 0), (2, 2), (0, 0)),
        mode="edge"
    )

    for center in range(total_slices):

        # Five neighbouring slices
        five_slices = padded[
            :, center:center + 5, :
        ]

        # (83, 5, 55) -> (5, 83, 55)
        five_slices = np.transpose(
            five_slices, (1, 0, 2)
        )

        input_tensor = torch.from_numpy(
            five_slices.copy()
        ).unsqueeze(0).float()

        with torch.no_grad():
            predicted_noise = model(input_tensor)

        predicted_noise = (
            predicted_noise.squeeze().numpy()
        )

        noisy_center = noisy[:, center, :]

        restored_center = (
            noisy_center - predicted_noise
        )

        restored[:, center, :] = np.clip(
            restored_center, 0, 1
        )

    restored[~mask] = 0

    return restored

# ==========================================
# CALCULATE EVALUATION METRICS
# ==========================================


def evaluate(clean, noisy, restored, mask):

    clean_pixels = clean[mask]
    noisy_pixels = noisy[mask]
    restored_pixels = restored[mask]

    # MSE
    noisy_mse = np.mean(
        (clean_pixels - noisy_pixels) ** 2
    )

    restored_mse = np.mean(
        (clean_pixels - restored_pixels) ** 2
    )

    # PSNR
    noisy_psnr = peak_signal_noise_ratio(
        clean_pixels, noisy_pixels, data_range=1
    )

    restored_psnr = peak_signal_noise_ratio(
        clean_pixels, restored_pixels, data_range=1
    )

    # SSIM map, averaged only inside the brain mask
    ssim_noisy = []
    ssim_restored = []

    for index in range(clean.shape[1]):

        clean_slice = clean[:, index, :]
        noisy_slice = noisy[:, index, :]
        restored_slice = restored[:, index, :]
        mask_slice = mask[:, index, :]

        if np.sum(mask_slice) == 0:
            continue

        _, noisy_map = structural_similarity(
            clean_slice,
            noisy_slice,
            data_range=1,
            full=True,
            win_size=7
        )

        _, restored_map = structural_similarity(
            clean_slice,
            restored_slice,
            data_range=1,
            full=True,
            win_size=7
        )

        ssim_noisy.append(
            np.mean(noisy_map[mask_slice])
        )

        ssim_restored.append(
            np.mean(restored_map[mask_slice])
        )

    return {
        "Noisy MSE": noisy_mse,
        "Restored MSE": restored_mse,
        "Noisy PSNR": noisy_psnr,
        "Restored PSNR": restored_psnr,
        "Noisy SSIM": np.mean(ssim_noisy),
        "Restored SSIM": np.mean(ssim_restored)
    }



# ==========================================
# SAVE VISUAL COMPARISON
# ==========================================

def save_comparison(clean, noisy, restored, subject_id):

    # Choose the middle slice containing brain tissue
    slice_index = clean.shape[1] // 2

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    images = [
        (clean[:, slice_index, :], "Clean MRI"),
        (noisy[:, slice_index, :], "Noisy MRI (5%)"),
        (restored[:, slice_index, :], "Restored MRI")
    ]

    for ax, (image, title) in zip(axes, images):

        ax.imshow(
            image.T,
            cmap="gray",
            origin="lower",
            vmin=0,
            vmax=1
        )

        ax.set_title(title)
        ax.axis("off")

    plt.suptitle(
        f"MCDnCNN 5% Rician Denoising - {subject_id}"
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{subject_id}_comparison.png"
    )

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("Comparison image saved:", output_path)


# ==========================================
# MAIN
# ==========================================


def main():

    print("\n====================================")
    print("    ALL HH TEST SUBJECT EVALUATION")
    print("====================================")

    test_subjects = get_test_subjects()

    print("\nTotal HH test subjects:", len(test_subjects))
    print("Subjects:", test_subjects)

    if not test_subjects:
        raise ValueError("No HH test subjects found.")

    # Load trained model only once
    model = MCDnCNN().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    print("\nTrained model loaded successfully.")

    all_results = []

    for number, subject_id in enumerate(test_subjects, 1):

        print("\n------------------------------------")
        print(f"Subject {number}/{len(test_subjects)}")
        print("Subject ID:", subject_id)
        print("------------------------------------")

        try:

            clean, mask, image_nii = load_mri(subject_id)

            noisy, sigma = add_rician_noise(
                clean, mask
            )

            restored = restore_mri(
                model, noisy, mask
            )

            results = evaluate(
                clean, noisy, restored, mask
            )

            print("\nEvaluation results:")

            for name, value in results.items():
                print(f"{name}: {value:.6f}")

            # Save comparison image
            save_comparison(
                clean, noisy, restored, subject_id
            )

            # Save restored MRI volume
            output_nii = nib.Nifti1Image(
                restored.astype(np.float32),
                image_nii.affine,
                image_nii.header
            )

            output_path = os.path.join(
                OUTPUT_DIR,
                f"{subject_id}_restored_5percent.nii.gz"
            )

            nib.save(output_nii, output_path)

            row = {
                "Subject": subject_id,
                **results
            }

            all_results.append(row)

        except Exception as error:

            print("ERROR processing", subject_id)
            print(error)

    if not all_results:
        raise RuntimeError("No test subjects were evaluated.")

    # Save individual subject results and averages
    metric_names = [
        "Noisy MSE",
        "Restored MSE",
        "Noisy PSNR",
        "Restored PSNR",
        "Noisy SSIM",
        "Restored SSIM"
    ]

    summary_path = os.path.join(
        OUTPUT_DIR,
        "all_hh_test_metrics.csv"
    )

    with open(summary_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["Subject"] + metric_names
        )

        writer.writeheader()
        writer.writerows(all_results)

        averages = {
            "Subject": "AVERAGE",
        }

        for metric in metric_names:
            averages[metric] = np.mean(
                [row[metric] for row in all_results]
            )

        writer.writerow(averages)

    print("\n====================================")
    print("       FINAL HH TEST SUMMARY")
    print("====================================")

    print(
        "Successfully evaluated:",
        len(all_results),
        "out of",
        len(test_subjects)
    )

    for metric in metric_names:
        print(
            f"Average {metric}: "
            f"{averages[metric]:.6f}"
        )

    print("\nSummary saved:", summary_path)

    print("\n========== EVALUATION FINISHED ==========")


if __name__ == "__main__":
    main()
