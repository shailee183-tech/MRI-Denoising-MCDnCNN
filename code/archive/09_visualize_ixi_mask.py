
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Locate dataset
project_folder = Path(__file__).resolve().parent.parent

ixi_folder = (
    project_folder / "data" / "raw"
    / "ixi_tiny" / "ixi_tiny"
)

image_path = (
    ixi_folder / "image" / "IXI052-HH-1343_image.nii.gz"
)

label_path = (
    ixi_folder / "label" / "IXI052-HH-1343_label.nii.gz"
)

# Load MRI and label
image = nib.load(str(image_path))
label = nib.load(str(label_path))

image_array = image.get_fdata()
label_array = label.get_fdata()

# Check dimensions and alignment information
print("Image shape:", image_array.shape)
print("Label shape:", label_array.shape)

print("Image affine:\n", image.affine)
print("Label affine:\n", label.affine)

print(
    "Foreground voxel percentage:",
    round(np.mean(label_array == 1) * 100, 2), "%"
)

# Select middle slice
middle_slice = image_array.shape[2] // 2

mri_slice = image_array[:, :, middle_slice]
mask_slice = label_array[:, :, middle_slice]

# Display MRI and mask overlay
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(mri_slice.T, cmap="gray", origin="lower")
plt.title("Original IXI MRI")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mri_slice.T, cmap="gray", origin="lower")
plt.imshow(
    np.ma.masked_where(mask_slice.T == 0, mask_slice.T),
    cmap="autumn",
    alpha=0.4,
    origin="lower"
)
plt.title("MRI with Binary Label Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()
