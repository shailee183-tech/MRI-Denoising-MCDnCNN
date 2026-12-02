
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
    "ixi", "noise_level_testing"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cpu")

NOISE_LEVELS = [
    0.01, 0.03, 0.05, 0.07,
    0.09, 0.11, 0.13, 0.15
]

RANDOM_SEED = 123

torch.set_num_threads(2)


# ==========================================
# MCDnCNN ARCHITECTURE
# ==========================================

class MCDnCNN(nn.Module):

    def __init__(self):
        super().__init__()

        layers = []

        layers.append(
            nn.Conv2d(
                5, 64,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        layers.append(nn.ReLU(inplace=True))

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
# GET 10 UNSEEN HH TEST SUBJECTS
# ==========================================

def get_test_subjects():

    test_subjects = []

    with open(SPLIT_FILE, "r", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            values = [str(v).strip() for v in row.values()]
            row_text = " ".join(values).lower()

            subject_id = None

            for value in values:

                match = re.search(
                    r"IXI\d+-[A-Za-z]+-\d+",
                    value
                )

                if match:
                    subject_id = match.group(0)
                    break

            is_test = (
                "test" in row_text
                and "train" not in row_text
            )

            is_hh = (
                subject_id is not None
                and "-hh-" in subject_id.lower()
            )

            if is_test and is_hh:
                test_subjects.append(subject_id)

    test_subjects = sorted(set(test_subjects))

    if len(test_subjects) != 10:
        raise ValueError(
            f"Expected 10 HH test subjects, "
            f"but found {len(test_subjects)}. "
            "Check the split CSV."
        )

    return test_subjects


# ==========================================
# FIND IMAGE OR LABEL FILE
# ==========================================

def find_subject_file(folder, subject_id):

    matches = glob.glob(
        os.path.join(
            folder, "**", subject_id + "*.nii*"
        ),
        recursive=True
    )

    if not matches:
        raise FileNotFoundError(
            f"File not found for {subject_id}"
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
        raise ValueError(
            f"Image and mask dimensions differ: {subject_id}"
        )

    brain_values = image[mask]

    if brain_values.size == 0:
        raise ValueError("Empty brain mask.")

    scale = np.percentile(brain_values, 99.5)

    clean = np.clip(image / scale, 0, 1)
    clean[~mask] = 0

    return clean.astype(np.float32), mask, image_nii


# ==========================================
# GENERATE RICIAN NOISE
# ==========================================

def add_rician_noise(clean, mask, noise_level, subject_id):

    # Reproducible but different random noise
    # for each subject and noise level.
    seed = (
        RANDOM_SEED
        + sum(ord(c) for c in subject_id)
        + int(noise_level * 10000)
    )

    rng = np.random.default_rng(seed)

    sigma = noise_level * np.mean(clean[mask])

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

    padded = np.pad(
        noisy,
        ((0, 0), (2, 2), (0, 0)),
        mode="edge"
    )

    for center in range(total_slices):

        five_slices = padded[
            :, center:center + 5, :
        ]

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
# CALCULATE METRICS
# ==========================================

def evaluate(clean, noisy, restored, mask):

    clean_pixels = clean[mask]
    noisy_pixels = noisy[mask]
    restored_pixels = restored[mask]

    noisy_mse = np.mean(
        (clean_pixels - noisy_pixels) ** 2
    )

    restored_mse = np.mean(
        (clean_pixels - restored_pixels) ** 2
    )

    noisy_psnr = peak_signal_noise_ratio(
        clean_pixels,
        noisy_pixels,
        data_range=1
    )

    restored_psnr = peak_signal_noise_ratio(
        clean_pixels,
        restored_pixels,
        data_range=1
    )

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
# SAVE COMPARISON IMAGE
# ==========================================

def save_comparison(
    clean, noisy, restored,
    subject_id, noise_level
):

    slice_index = clean.shape[1] // 2

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5)
    )

    images = [
        (clean[:, slice_index, :], "Clean MRI"),
        (
            noisy[:, slice_index, :],
            f"Noisy MRI ({noise_level * 100:.0f}%)"
        ),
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
        f"MCDnCNN Noise Robustness - "
        f"{noise_level * 100:.0f}% Rician"
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{subject_id}_{int(noise_level * 100)}percent.png"
    )

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("Comparison saved:", output_path)


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    print("\n====================================")
    print(" MCDnCNN NOISE LEVEL ROBUSTNESS TEST")
    print("====================================")

    subjects = get_test_subjects()

    print("\nTotal HH test subjects:", len(subjects))
    print("Subjects:", subjects)

    # Load the existing trained model only once.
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

    print("\nExisting 5% trained model loaded.")
    print("No retraining will be performed.")

    results_path = os.path.join(
        OUTPUT_DIR,
        "noise_level_robustness_results.csv"
    )

    all_results = []

    # Load each subject once.
    for subject_number, subject_id in enumerate(
        subjects, start=1
    ):

        print("\n====================================")
        print(
            f"SUBJECT {subject_number}/{len(subjects)}: "
            f"{subject_id}"
        )
        print("====================================")

        clean, mask, image_nii = load_mri(subject_id)

        print("MRI shape:", clean.shape)

        # Test all eight noise levels.
        for noise_level in NOISE_LEVELS:

            percentage = int(noise_level * 100)

            print("\n------------------------------------")
            print(f"Testing noise level: {percentage}%")
            print("------------------------------------")

            noisy, sigma = add_rician_noise(
                clean,
                mask,
                noise_level,
                subject_id
            )

            print("Noise sigma:", sigma)

            restored = restore_mri(
                model, noisy, mask
            )

            metrics = evaluate(
                clean, noisy, restored, mask
            )

            row = {
                "Subject": subject_id,
                "Noise Level (%)": percentage,
                "Sigma": sigma,
                **metrics
            }

            all_results.append(row)

            print("\nEvaluation results:")

            for name, value in metrics.items():
                print(f"{name}: {value:.6f}")

            # Save visual comparisons for the first
            # subject at each noise level.
            if subject_number == 1:

                save_comparison(
                    clean,
                    noisy,
                    restored,
                    subject_id,
                    noise_level
                )

    # ======================================
    # SAVE SUBJECT-WISE RESULTS
    # ======================================

    fieldnames = [
        "Subject",
        "Noise Level (%)",
        "Sigma",
        "Noisy MSE",
        "Restored MSE",
        "Noisy PSNR",
        "Restored PSNR",
        "Noisy SSIM",
        "Restored SSIM"
    ]

    with open(
        results_path, "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)

    # ======================================
    # CALCULATE AVERAGE FOR EACH NOISE LEVEL
    # ======================================

    print("\n====================================")
    print(" FINAL NOISE LEVEL SUMMARY")
    print("====================================")

    summary_path = os.path.join(
        OUTPUT_DIR,
        "noise_level_average_summary.csv"
    )

    summary_rows = []

    for noise_level in NOISE_LEVELS:

        percentage = int(noise_level * 100)

        selected = [
            row for row in all_results
            if row["Noise Level (%)"] == percentage
        ]

        summary = {
            "Noise Level (%)": percentage,
            "Subjects Evaluated": len(selected)
        }

        metric_names = [
            "Noisy MSE",
            "Restored MSE",
            "Noisy PSNR",
            "Restored PSNR",
            "Noisy SSIM",
            "Restored SSIM"
        ]

        for metric in metric_names:

            summary[metric] = np.mean([
                row[metric] for row in selected
            ])

        summary_rows.append(summary)

        print(f"\nNoise level: {percentage}%")

        for metric in metric_names:
            print(
                f"{metric}: {summary[metric]:.6f}"
            )

    summary_fields = [
        "Noise Level (%)",
        "Subjects Evaluated",
        "Noisy MSE",
        "Restored MSE",
        "Noisy PSNR",
        "Restored PSNR",
        "Noisy SSIM",
        "Restored SSIM"
    ]

    with open(
        summary_path, "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=summary_fields
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n====================================")
    print(" NOISE ROBUSTNESS TEST COMPLETED")
    print("====================================")

    print("\nSubject-wise results:", results_path)
    print("Average summary:", summary_path)
    print("Comparison images:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
