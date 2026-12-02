
import nibabel as nib
import numpy as np
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

ixi_folder = (
    project_folder / "data" / "raw"
    / "ixi_tiny" / "ixi_tiny"
)

label_folder = ixi_folder / "label"

label_file = label_folder / "IXI052-HH-1343_label.nii.gz"

print("Label file exists:", label_file.exists())

if label_file.exists():

    label_image = nib.load(str(label_file))
    label_array = label_image.get_fdata()

    print("Dimensions:", label_array.shape)
    print("Minimum:", np.min(label_array))
    print("Maximum:", np.max(label_array))

    unique_values = np.unique(label_array)

    print("Number of unique values:", len(unique_values))
    print("Unique values:", unique_values[:30])
