
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Define the processed data folder
data_folder = project_folder / "data" / "processed" / "brainweb"

# 3. Define all five MRI files
image_files = {
    "Clean (0%)": data_folder / "brainweb_clean.mnc",
    "Noise (3%)": data_folder / "noisy" / "t1_icbm_normal_1mm_pn3_rf0.mnc",
    "Noise (5%)": data_folder / "noisy" / "t1_icbm_normal_1mm_pn5_rf0.mnc",
    "Noise (7%)": data_folder / "noisy" / "t1_icbm_normal_1mm_pn7_rf0.mnc",
    "Noise (9%)": data_folder / "noisy" / "t1_icbm_normal_1mm_pn9_rf0.mnc"
}

# 4. Load all MRI volumes
volumes = {}

for name, path in image_files.items():

    print("Loading:", name)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    image = nib.load(str(path))
    array = image.get_fdata(dtype=np.float32)

    volumes[name] = array

    print("Dimensions:", array.shape)
    print("Minimum intensity:", np.min(array))
    print("Maximum intensity:", np.max(array))
    print("-" * 40)

# 5. Check whether all volumes have matching dimensions
shapes = [array.shape for array in volumes.values()]

if len(set(shapes)) != 1:
    raise ValueError("MRI volumes have different dimensions!")

print("All five MRI volumes have matching dimensions.")

# 6. Select the same slice from every volume
middle_index = volumes["Clean (0%)"].shape[2] // 2

# Use one common display range for fair visual comparison
vmin = 0
vmax = np.percentile(volumes["Clean (0%)"], 99.5)

# 7. Display all five images
fig, axes = plt.subplots(1, 5, figsize=(18, 5))

for ax, (name, array) in zip(axes, volumes.items()):

    slice_image = array[:, :, middle_index]

    ax.imshow(
        slice_image.T,
        cmap="gray",
        origin="lower",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(name)
    ax.axis("off")

plt.suptitle("BrainWeb MRI at Different Noise Levels", fontsize=15)
plt.tight_layout()
plt.show()
