
from pathlib import Path
import nibabel as nib
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "image"
LABEL_DIR = PROJECT / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "label"

image_files = sorted(IMAGE_DIR.glob("*_image.nii.gz"))

matched = 0
missing_labels = []
shape_mismatches = []
empty_images = []
empty_masks = []
small_images = []
valid_shapes = set()

print("========== IXI DATASET VALIDATION ==========")
print("Total MRI files:", len(image_files))

for image_path in image_files:

    subject = image_path.name.replace("_image.nii.gz", "")
    label_path = LABEL_DIR / f"{subject}_label.nii.gz"

    if not label_path.exists():
        missing_labels.append(subject)
        continue

    try:
        image = nib.load(str(image_path))
        label = nib.load(str(label_path))

        img = np.asarray(image.dataobj)
        mask = np.asarray(label.dataobj)

        matched += 1
        valid_shapes.add(img.shape)

        if img.shape != mask.shape:
            shape_mismatches.append(subject)

        if not np.isfinite(img).all() or np.max(np.abs(img)) == 0:
            empty_images.append(subject)

        if np.count_nonzero(mask) == 0:
            empty_masks.append(subject)

        if image_path.stat().st_size < 0.5 * 1024 * 1024:
            small_images.append(subject)

    except Exception as error:
        print("Error:", subject, error)

print("\n========== VALIDATION SUMMARY ==========")
print("Matched MRI-label pairs:", matched)
print("Missing labels:", len(missing_labels))
print("Shape mismatches:", len(shape_mismatches))
print("Empty/invalid MRI files:", len(empty_images))
print("Empty masks:", len(empty_masks))
print("Small MRI files (<0.5 MB):", len(small_images))
print("Unique MRI shapes:", valid_shapes)

if missing_labels:
    print("\nMissing label examples:", missing_labels[:10])

if shape_mismatches:
    print("\nShape mismatch examples:", shape_mismatches[:10])

if empty_images:
    print("\nInvalid MRI examples:", empty_images[:10])

if empty_masks:
    print("\nEmpty mask examples:", empty_masks[:10])

print("\nValidation completed.")
