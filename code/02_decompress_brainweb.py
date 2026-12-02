
import gzip
import shutil
from pathlib import Path

# Find the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Original compressed MRI file
input_file = (
    project_folder
    / "data"
    / "raw"
    / "brainweb"
    / "clean"
    / "t1_icbm_normal_1mm_pn0_rf0.mnc.gz"
)

# Destination for decompressed file
output_folder = project_folder / "data" / "processed" / "brainweb"

output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "brainweb_clean.mnc"

# Decompress the file
print("Starting decompression...")

with gzip.open(input_file, "rb") as compressed_file:
    with open(output_file, "wb") as decompressed_file:
        shutil.copyfileobj(compressed_file, decompressed_file)

print("Decompression completed!")
print("New file:", output_file)
print("File exists:", output_file.exists())
print("File size:", round(output_file.stat().st_size / (1024 * 1024), 2), "MB")
