
from pathlib import Path
import nibabel as nib
import numpy as np

project_folder = Path(__file__).resolve().parent.parent
image_folder = project_folder / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "image"

files = sorted(image_folder.glob("*_image.nii.gz"))

print("Total MRI files:", len(files))

small_files = []
large_files = []

for file in files:
    size_mb = file.stat().st_size / (1024 * 1024)

    if size_mb < 0.5:
        small_files.append(file)
    else:
        large_files.append(file)

print("Small files:", len(small_files))
print("Large files:", len(large_files))

print("\n========== SAMPLE INTENSITY ANALYSIS ==========")

for category, selected_files in [
    ("SMALL FILES", small_files[:5]),
    ("LARGE FILES", large_files[:5])
]:
    print(f"\n{category}")

    for file in selected_files:
        image = nib.load(str(file))
        data = image.get_fdata()

        print("\nFile:", file.name)
        print("Shape:", data.shape)
        print("Min:", np.min(data))
        print("Max:", np.max(data))
        print("Mean:", np.mean(data))
        print("Std:", np.std(data))
        print("Non-zero percentage:",
              np.count_nonzero(data) / data.size * 100)
