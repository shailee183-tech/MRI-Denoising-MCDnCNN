
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate IXI folders
project_folder = Path(__file__).resolve().parent.parent

ixi_folder = (
    project_folder
    / "data"
    / "raw"
    / "ixi_tiny"
    / "ixi_tiny"
)

image_folder = ixi_folder / "image"
label_folder = ixi_folder / "label"

# 2. Find all MRI image files
image_files = sorted(image_folder.glob("*_image.nii.gz"))

if not image_files:
    raise FileNotFoundError("No IXI MRI images found.")

# 3. Select the largest image file for inspection
image_file = max(image_files, key=lambda f: f.stat().st_size)

# Find its matching label file
label_name = image_file.name.replace("_image.nii.gz", "_label.nii.gz")
label_file = label_folder / label_name

print("Selected MRI:", image_file.name)
print("File size:", round(image_file.stat().st_size / (1024 * 1024), 3), "MB")

# 4. Load MRI
image = nib.load(str(image_file))
image_array = image.get_fdata(dtype=np.float32)

print("\n========== MRI INFORMATION ==========")
print("Dimensions:", image_array.shape)
print("Voxel spacing:", image.header.get_zooms())
print("Minimum intensity:", np.min(image_array))
print("Maximum intensity:", np.max(image_array))
print("Data type:", image_array.dtype)

# 5. Display MRI
middle_x = image_array.shape[0] // 2
middle_y = image_array.shape[1] // 2
middle_z = image_array.shape[2] // 2

fig, axes = plt.subplots(1, 3, figsize=(13, 5))

axes[0].imshow(image_array[middle_x, :, :].T, cmap="gray", origin="lower")
axes[0].set_title("View along X")

axes[1].imshow(image_array[:, middle_y, :].T, cmap="gray", origin="lower")
axes[1].set_title("View along Y")

axes[2].imshow(image_array[:, :, middle_z].T, cmap="gray", origin="lower")
axes[2].set_title("View along Z")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

# 6. Inspect matching label file
print("\n========== LABEL INFORMATION ==========")
print("Matching label:", label_file.name)
print("Label exists:", label_file.exists())

if label_file.exists():
    label_image = nib.load(str(label_file))
    label_array = label_image.get_fdata()

    print("Label dimensions:", label_array.shape)
    print("Unique label values:", np.unique(label_array)[:30])
    print("Number of unique values:", len(np.unique(label_array)))


# Inspect the matching label file

label_file = label_folder / label_name

print("\n========== LABEL INSPECTION ==========")
print("Label path:", label_file)
print("Label exists:", label_file.exists())

if label_file.exists():

    label_image = nib.load(str(label_file))
    label_array = label_image.get_fdata()

    print("Label dimensions:", label_array.shape)
    print("Label data type:", label_array.dtype)
    print("Minimum label value:", np.min(label_array))
    print("Maximum label value:", np.max(label_array))

    unique_values = np.unique(label_array)

    print("Number of unique values:", len(unique_values))
    print("First 30 unique values:", unique_values[:30])

    print("Image and label dimensions match:",
          image_array.shape == label_array.shape)

