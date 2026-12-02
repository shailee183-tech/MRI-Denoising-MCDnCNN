
import nibabel as nib
from pathlib import Path
from collections import Counter, defaultdict

project_folder = Path(__file__).resolve().parent.parent

image_folder = (
    project_folder / "data" / "raw"
    / "ixi_tiny" / "ixi_tiny" / "image"
)

image_files = sorted(image_folder.glob("*_image.nii.gz"))

site_counts = Counter()
site_files = defaultdict(list)
small_files = []

print("Total MRI files:", len(image_files))

for file in image_files:

    # Extract hospital/site from filename
    parts = file.name.split("-")

    site = parts[1] if len(parts) > 1 else "Unknown"

    site_counts[site] += 1
    site_files[site].append(file.name)

    size_mb = file.stat().st_size / (1024 * 1024)

    if size_mb < 0.5:
        small_files.append((file.name, round(size_mb, 3)))

print("\n========== SUBJECTS BY SITE ==========")

for site, count in site_counts.items():
    print(site, ":", count)

print("\n========== SMALL MRI FILES (<0.5 MB) ==========")

for name, size in small_files:
    print(name, "|", size, "MB")

print("\n========== SAMPLE HAMMERSMITH SCANS ==========")

for name in site_files.get("HH", [])[:5]:
    print(name)

print("\n========== CHECK MRI DIMENSIONS ==========")

for site in ["HH", "Guys", "IOP"]:

    files = site_files.get(site, [])

    if not files:
        continue

    file = image_folder / files[0]

    image = nib.load(str(file))

    print("\nSite:", site)
    print("Sample:", file.name)
    print("Dimensions:", image.shape)
    print("Voxel spacing:", image.header.get_zooms())
