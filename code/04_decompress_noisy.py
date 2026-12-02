
import gzip
import shutil
from pathlib import Path

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Original noisy BrainWeb folder
noisy_folder = (
    project_folder
    / "data"
    / "raw"
    / "brainweb"
    / "noisy"
)

# Destination folder
output_folder = (
    project_folder
    / "data"
    / "processed"
    / "brainweb"
    / "noisy"
)

output_folder.mkdir(parents=True, exist_ok=True)

# Find all compressed MRI files
files = list(noisy_folder.glob("*.mnc.gz"))

if not files:
    raise FileNotFoundError(
        f"No .mnc.gz files found in {noisy_folder}"
    )

# Decompress each file
for input_file in files:

    output_name = input_file.name.replace(".mnc.gz", ".mnc")
    output_file = output_folder / output_name

    print("Processing:", input_file.name)

    with gzip.open(input_file, "rb") as source:
        with open(output_file, "wb") as destination:
            shutil.copyfileobj(source, destination)

    print("Saved:", output_file.name)

print("\nAll noisy MRI files decompressed successfully!")
