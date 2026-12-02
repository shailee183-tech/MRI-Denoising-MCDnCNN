
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

HH_FILE = ROOT / "data/processed/ixi/testing/all_hh_test_metrics.csv"
GUYS_FILE = ROOT / "data/processed/ixi/generalization/all_guys_generalization_metrics.csv"
NOISE_FILE = ROOT / "data/processed/ixi/noise_level_testing/noise_level_average_summary.csv"
BRAINWEB_FILE = ROOT / "data/processed/brainweb/evaluation/brainweb_evaluation_metrics.csv"
LOSS_FILE = ROOT / "models/training_loss_5percent.csv"

OUT = ROOT / "results/final_experiment1"
OUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD EXISTING RESULTS
# ==========================================

print("\n======================================")
print(" FINAL EXPERIMENT 1 RESULTS SUMMARY")
print("======================================")

hh = pd.read_csv(HH_FILE)
guys = pd.read_csv(GUYS_FILE)

# Remove summary rows; calculate averages from actual subjects only.
hh = hh[hh["Subject"] != "AVERAGE"].copy()
guys = guys[guys["Subject"] != "AVERAGE"].copy()
noise = pd.read_csv(NOISE_FILE)
brainweb = pd.read_csv(BRAINWEB_FILE)
loss = pd.read_csv(LOSS_FILE)

print("All five result files loaded successfully.")


# ==========================================
# 3. COMMON METRIC CALCULATIONS
# ==========================================

def add_improvements(df):

    df = df.copy()

    df["MSE_Reduction_Percent"] = (
        (df["Noisy_MSE"] - df["Restored_MSE"])
        / df["Noisy_MSE"] * 100
    )

    df["PSNR_Improvement_dB"] = (
        df["Restored_PSNR"] - df["Noisy_PSNR"]
    )

    df["SSIM_Improvement"] = (
        df["Restored_SSIM"] - df["Noisy_SSIM"]
    )

    return df


# ==========================================
# 4. IXI-HH AND IXI-GUYS AVERAGES
# ==========================================

def summarize_subjects(df, dataset_name):

    summary = {
        "Dataset": dataset_name,
        "Subjects_Evaluated": len(df),
        "Noisy_MSE": df["Noisy MSE"].mean(),
        "Restored_MSE": df["Restored MSE"].mean(),
        "Noisy_PSNR": df["Noisy PSNR"].mean(),
        "Restored_PSNR": df["Restored PSNR"].mean(),
        "Noisy_SSIM": df["Noisy SSIM"].mean(),
        "Restored_SSIM": df["Restored SSIM"].mean(),
    }

    return summary


hh_summary = summarize_subjects(hh, "IXI-HH")
guys_summary = summarize_subjects(guys, "IXI-Guys")

evaluation_rows = [hh_summary, guys_summary]


# ==========================================
# 5. ADD BRAINWEB RESULTS
# ==========================================

for _, row in brainweb.iterrows():

    evaluation_rows.append({
        "Dataset": f"BrainWeb {row['Noise_Level']}",
        "Subjects_Evaluated": 1,
        "Noisy_MSE": row["Noisy_MSE"],
        "Restored_MSE": row["Restored_MSE"],
        "Noisy_PSNR": row["Noisy_PSNR"],
        "Restored_PSNR": row["Restored_PSNR"],
        "Noisy_SSIM": row["Noisy_SSIM"],
        "Restored_SSIM": row["Restored_SSIM"],
    })


evaluation = pd.DataFrame(evaluation_rows)


# Add percentage and absolute improvements.
evaluation = add_improvements(evaluation)

evaluation.to_csv(
    OUT / "final_evaluation_comparison.csv",
    index=False
)

print("\nFinal evaluation comparison:")
print(evaluation.round(6).to_string(index=False))


# ==========================================
# 6. IXI NOISE ROBUSTNESS TABLE
# ==========================================

noise = noise.copy()

noise = noise.rename(columns={
    "Noise Level (%)": "Noise_Level",
    "Subjects Evaluated": "Subjects_Evaluated",
    "Noisy MSE": "Noisy_MSE",
    "Restored MSE": "Restored_MSE",
    "Noisy PSNR": "Noisy_PSNR",
    "Restored PSNR": "Restored_PSNR",
    "Noisy SSIM": "Noisy_SSIM",
    "Restored SSIM": "Restored_SSIM",
})

noise = add_improvements(noise)

noise.to_csv(
    OUT / "final_ixi_noise_robustness.csv",
    index=False
)

print("\nIXI noise robustness:")
print(noise.round(6).to_string(index=False))


# ==========================================
# 7. SAVE TRAINING LOSS TABLE
# ==========================================

loss.to_csv(
    OUT / "final_training_loss.csv",
    index=False
)


# ==========================================
# 8. GRAPH 1: MSE COMPARISON
# ==========================================

labels = evaluation["Dataset"].tolist()
x = np.arange(len(labels))
width = 0.36

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width / 2,
    evaluation["Noisy_MSE"],
    width,
    label="Before Restoration"
)

ax.bar(
    x + width / 2,
    evaluation["Restored_MSE"],
    width,
    label="After Restoration"
)

ax.set_title("MSE Comparison Across Evaluation Datasets")
ax.set_ylabel("Mean Squared Error")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(OUT / "01_mse_comparison.png", dpi=200)
plt.close()


# ==========================================
# 9. GRAPH 2: PSNR COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width / 2,
    evaluation["Noisy_PSNR"],
    width,
    label="Before Restoration"
)

ax.bar(
    x + width / 2,
    evaluation["Restored_PSNR"],
    width,
    label="After Restoration"
)

ax.set_title("PSNR Comparison Across Evaluation Datasets")
ax.set_ylabel("PSNR (dB)")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(OUT / "02_psnr_comparison.png", dpi=200)
plt.close()


# ==========================================
# 10. GRAPH 3: SSIM COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width / 2,
    evaluation["Noisy_SSIM"],
    width,
    label="Before Restoration"
)

ax.bar(
    x + width / 2,
    evaluation["Restored_SSIM"],
    width,
    label="After Restoration"
)

ax.set_title("SSIM Comparison Across Evaluation Datasets")
ax.set_ylabel("SSIM")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(OUT / "03_ssim_comparison.png", dpi=200)
plt.close()


# ==========================================
# 11. GRAPH 4: IXI NOISE-LEVEL MSE
# ==========================================

noise_levels = noise["Noise_Level"].astype(float)

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    noise_levels,
    noise["Noisy_MSE"],
    marker="o",
    label="Before Restoration"
)

ax.plot(
    noise_levels,
    noise["Restored_MSE"],
    marker="o",
    label="After Restoration"
)

ax.set_title("IXI Noise Robustness - MSE")
ax.set_xlabel("Rician Noise Level (%)")
ax.set_ylabel("MSE")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "04_ixi_noise_mse.png", dpi=200)
plt.close()


# ==========================================
# 12. GRAPH 5: IXI NOISE-LEVEL PSNR
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    noise_levels,
    noise["Noisy_PSNR"],
    marker="o",
    label="Before Restoration"
)

ax.plot(
    noise_levels,
    noise["Restored_PSNR"],
    marker="o",
    label="After Restoration"
)

ax.set_title("IXI Noise Robustness - PSNR")
ax.set_xlabel("Rician Noise Level (%)")
ax.set_ylabel("PSNR (dB)")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "05_ixi_noise_psnr.png", dpi=200)
plt.close()


# ==========================================
# 13. GRAPH 6: IXI NOISE-LEVEL SSIM
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    noise_levels,
    noise["Noisy_SSIM"],
    marker="o",
    label="Before Restoration"
)

ax.plot(
    noise_levels,
    noise["Restored_SSIM"],
    marker="o",
    label="After Restoration"
)

ax.set_title("IXI Noise Robustness - SSIM")
ax.set_xlabel("Rician Noise Level (%)")
ax.set_ylabel("SSIM")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "06_ixi_noise_ssim.png", dpi=200)
plt.close()


# ==========================================
# 14. GRAPH 7: TRAINING LOSS
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    loss["Epoch"],
    loss["Training Loss"],
    marker="o"
)

ax.set_title("MCDnCNN Training Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Training Loss")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "07_training_loss.png", dpi=200)
plt.close()


# ==========================================
# 15. FINAL FINDINGS
# ==========================================

hh_mse = hh_summary["Noisy_MSE"]
hh_restored_mse = hh_summary["Restored_MSE"]

guys_mse = guys_summary["Noisy_MSE"]
guys_restored_mse = guys_summary["Restored_MSE"]

findings = []

findings.append("EXPERIMENT 1 - FINAL FINDINGS")
findings.append("=" * 45)

findings.append(
    f"IXI-HH: MSE {hh_mse:.6f} -> {hh_restored_mse:.6f}"
)

findings.append(
    f"IXI-Guys: MSE {guys_mse:.6f} -> {guys_restored_mse:.6f}"
)

findings.append("")

for _, row in noise.iterrows():

    findings.append(
        f"IXI noise {row['Noise_Level']}%: "
        f"MSE reduction {row['MSE_Reduction_Percent']:.2f}%, "
        f"PSNR change {row['PSNR_Improvement_dB']:.3f} dB, "
        f"SSIM change {row['SSIM_Improvement']:.5f}"
    )

findings.append("")

for _, row in brainweb.iterrows():

    mse_reduction = (
        (row["Noisy_MSE"] - row["Restored_MSE"])
        / row["Noisy_MSE"] * 100
    )

    findings.append(
        f"BrainWeb {row['Noise_Level']}: "
        f"MSE reduction {mse_reduction:.2f}%, "
        f"PSNR improvement "
        f"{row['Restored_PSNR'] - row['Noisy_PSNR']:.3f} dB, "
        f"SSIM improvement "
        f"{row['Restored_SSIM'] - row['Noisy_SSIM']:.5f}"
    )

findings.append("")
findings.append(
    "Important limitation: The model showed over-denoising "
    "at the 1% IXI noise level. Results at other noise levels "
    "should be interpreted separately."
)

findings.append(
    "BrainWeb is an independent simulated dataset, not "
    "real patient-data validation."
)

with open(OUT / "final_findings.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(findings))


# ==========================================
# 16. COMPLETION
# ==========================================

print("\n======================================")
print(" FINAL CONSOLIDATION COMPLETED")
print("======================================")

print("Output folder:")
print(OUT)

print("\nGenerated files:")
for path in sorted(OUT.iterdir()):
    print(" -", path.name)

print("\nNo training or testing was repeated.")
