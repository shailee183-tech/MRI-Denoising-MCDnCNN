
from pathlib import Path
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

clean_path = ROOT / "data/processed/brainweb/brainweb_clean.mnc"

noisy_paths = [
    ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn3_rf0.mnc",
    ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn5_rf0.mnc",
    ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn7_rf0.mnc",
    ROOT / "data/processed/brainweb/noisy/t1_icbm_normal_1mm_pn9_rf0.mnc",
]

print("\n====================================")
print("       BRAINWEB DATA CHECK")
print("====================================")

try:
    clean_img = nib.load(str(clean_path))
    clean = clean_img.get_fdata(dtype=np.float32)

    print("\nCLEAN REFERENCE")
    print("Shape:", clean.shape)
    print("Data type:", clean.dtype)
    print("Minimum:", np.min(clean))
    print("Maximum:", np.max(clean))
    print("Mean:", np.mean(clean))
    print("Affine:\n", clean_img.affine)

    for path in noisy_paths:
        noisy_img = nib.load(str(path))
        noisy = noisy_img.get_fdata(dtype=np.float32)

        print("\n------------------------------------")
        print("File:", path.name)
        print("Shape:", noisy.shape)
        print("Minimum:", np.min(noisy))
        print("Maximum:", np.max(noisy))
        print("Mean:", np.mean(noisy))
        print("Same shape as clean:", noisy.shape == clean.shape)
        print("Same affine as clean:",
              np.allclose(noisy_img.affine, clean_img.affine))

        if noisy.shape == clean.shape:
            difference = noisy - clean
            print("Difference MSE:", np.mean(difference ** 2))
        else:
            print("WARNING: Shape mismatch. Cannot compare directly.")

    print("\n====================================")
    print("       DATA CHECK COMPLETED")
    print("====================================")

except Exception as e:
    print("\nERROR:", repr(e))
    print("\nIf MINC loading fails, send me the complete error.")
