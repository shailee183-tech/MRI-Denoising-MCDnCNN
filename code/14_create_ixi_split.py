
from pathlib import Path
import random
import csv

PROJECT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "image"
LABEL_DIR = PROJECT / "data" / "raw" / "ixi_tiny" / "ixi_tiny" / "label"

OUTPUT_DIR = PROJECT / "data" / "processed" / "ixi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

def get_subjects(site):
    subjects = []

    for image_path in IMAGE_DIR.glob("*_image.nii.gz"):
        parts = image_path.name.split("-")

        if len(parts) < 3 or parts[1] != site:
            continue

        subject = image_path.name.replace("_image.nii.gz", "")
        label_path = LABEL_DIR / f"{subject}_label.nii.gz"

        if label_path.exists():
            subjects.append(subject)

    return sorted(subjects)

hh_subjects = get_subjects("HH")
guys_subjects = get_subjects("Guys")

random.shuffle(hh_subjects)
random.shuffle(guys_subjects)

# Paper-inspired subject split
train_hh = hh_subjects[:20]
test_hh = hh_subjects[20:30]
test_guys = guys_subjects[:10]

splits = []

for subject in train_hh:
    splits.append([subject, "HH", "train"])

for subject in test_hh:
    splits.append([subject, "HH", "test"])

for subject in test_guys:
    splits.append([subject, "Guys", "generalization_test"])

csv_path = OUTPUT_DIR / "ixi_subject_split.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["subject", "site", "split"])
    writer.writerows(splits)

print("========== SUBJECT SPLIT ==========")
print("HH training subjects:", len(train_hh))
print("HH testing subjects:", len(test_hh))
print("Guys generalization subjects:", len(test_guys))

print("\nSaved split file:", csv_path)

print("\nTraining subjects:")
for subject in train_hh:
    print(subject)

print("\nTesting subjects:")
for subject in test_hh:
    print(subject)

print("\nGuys subjects:")
for subject in test_guys:
    print(subject)
