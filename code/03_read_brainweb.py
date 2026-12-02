
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate the main project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Locate the decompressed clean MRI file
image_path = (
    project_folder
    / "data"
    / "processed"
    / "brainweb"
    / "brainweb_clean.mnc"
)

# 3. Check whether the file exists
if not image_path.exists():
    raise FileNotFoundError(f"File not found: {image_path}")

# 4. Load the MRI file
print("Loading MRI volume...")
image = nib.load(str(image_path))

# 5. Convert image data into a NumPy array
image_array = image.get_fdata(dtype=np.float32)

# 6. Display MRI information
print("\nMRI successfully loaded!")
print("Image dimensions:", image_array.shape)
print("Voxel spacing:", image.header.get_zooms())
print("Minimum intensity:", np.min(image_array))
print("Maximum intensity:", np.max(image_array))
print("Data type:", image_array.dtype)

# 7. Select the middle slice along the third axis
middle_index = image_array.shape[2] // 2
middle_slice = image_array[:, :, middle_index]

# 8. Display the MRI slice
plt.figure(figsize=(7, 7))
plt.imshow(middle_slice.T, cmap="gray", origin="lower")
plt.title("BrainWeb Clean MRI - 0% Noise")
plt.axis("off")
plt.show()
