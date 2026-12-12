from pathlib import Path

import h5py
import numpy as np


DATA_DIR = Path("data/raw")
SAMPLE_FILE = DATA_DIR / "1.mat"


with h5py.File(SAMPLE_FILE, "r") as f:

    cjdata = f["cjdata"]

    image = cjdata["image"][:]
    mask = cjdata["tumorMask"][:]
    border = cjdata["tumorBorder"][:].flatten()


# =========================================================
# Mask bounding box
# =========================================================

rows, cols = np.where(mask > 0)

print("=" * 60)
print("MASK BOUNDING BOX")
print("=" * 60)

print("Original HDF5 mask:")
print("  row min:", rows.min())
print("  row max:", rows.max())
print("  col min:", cols.min())
print("  col max:", cols.max())


# =========================================================
# Transposed mask bounding box
# =========================================================

mask_T = mask.T

rows_T, cols_T = np.where(mask_T > 0)

print("\nTransposed mask:")
print("  row min:", rows_T.min())
print("  row max:", rows_T.max())
print("  col min:", cols_T.min())
print("  col max:", cols_T.max())


# =========================================================
# Tumor border
# =========================================================

bx = border[0::2]
by = border[1::2]


print("\n" + "=" * 60)
print("TUMOR BORDER")
print("=" * 60)

print("Border X:")
print("  min:", bx.min())
print("  max:", bx.max())

print("Border Y:")
print("  min:", by.min())
print("  max:", by.max())


# =========================================================
# Possible coordinate transformations
# =========================================================

transformations = {

    "Original (x,y)": (bx, by),

    "Swap (y,x)": (by, bx),

    "Flip X": (511 - bx, by),

    "Flip Y": (bx, 511 - by),

    "Flip X + Y": (511 - bx, 511 - by),

    "Swap + Flip X": (511 - by, bx),

    "Swap + Flip Y": (by, 511 - bx),

    "Swap + Flip X + Y": (511 - by, 511 - bx),
}


print("\n" + "=" * 60)
print("POSSIBLE BORDER BOUNDING BOXES")
print("=" * 60)


for name, (x, y) in transformations.items():

    print(f"\n{name}")

    print(
        f"  x: {x.min():.2f} → {x.max():.2f}"
    )

    print(
        f"  y: {y.min():.2f} → {y.max():.2f}"
    )