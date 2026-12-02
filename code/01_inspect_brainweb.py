
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Step 1: Find the project folder
project_folder = Path(__file__).resolve().parent.parent

# Step 2: Give the path of the clean BrainWeb MRI
image_path = (
    project_folder
    / "data"
    / "raw"
    / "brainweb"
    / "clean"
    / "t1_icbm_normal_1mm_pn0_rf0.mnc.gz"
)

# Step 3: Check whether the file exists
if not image_path.exists():
    raise FileNotFoundError(f"MRI file not found: {image_path}")

# Step 4: Read the MRI volume
image = sitk.ReadImage(str(image_path))

# Step 5: Convert MRI into a NumPy array
image_array = sitk.GetArrayFromImage(image)

# Step 6: Display basic information
print("MRI successfully loaded!")
print("Image dimensions:", image_array.shape)
print("Image size:", image.GetSize())
print("Pixel spacing:", image.GetSpacing())
print("Minimum intensity:", np.min(image_array))
print("Maximum intensity:", np.max(image_array))

# Step 7: Select the middle slice
middle_index = image_array.shape[0] // 2
middle_slice = image_array[middle_index]

# Step 8: Display the MRI slice
plt.figure(figsize=(6, 6))
plt.imshow(middle_slice, cmap="gray")
plt.title("Clean Brain MRI - 0% Noise")
plt.axis("off")
plt.show()