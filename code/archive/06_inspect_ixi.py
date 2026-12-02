
from pathlib import Path

# Main project folder
project_folder = Path(__file__).resolve().parent.parent

# Actual IXI dataset location
ixi_folder = (
    project_folder
    / "data"
    / "raw"
    / "ixi_tiny"
    / "ixi_tiny"
)

image_folder = ixi_folder / "image"
label_folder = ixi_folder / "label"

# Inspect image folder
print("\n========== IXI IMAGE DATA ==========")

image_files = [f for f in image_folder.rglob("*") if f.is_file()]

print("Total files:", len(image_files))

for file in image_files[:30]:
    print(file.name, "|", round(file.stat().st_size / (1024 * 1024), 2), "MB")

# Inspect label folder
print("\n========== IXI LABEL DATA ==========")

label_files = [f for f in label_folder.rglob("*") if f.is_file()]

print("Total files:", len(label_files))

for file in label_files[:30]:
    print(file.name, "|", round(file.stat().st_size / (1024 * 1024), 2), "MB")
