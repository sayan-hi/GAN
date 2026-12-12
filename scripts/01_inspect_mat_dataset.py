from pathlib import Path
import h5py


# ==========================================
# 1. Dataset location
# ==========================================

DATA_DIR = Path("data/raw")


print("=" * 60)
print("AGGrGAN - Brain Tumor Dataset Inspection")
print("=" * 60)


# ==========================================
# 2. Find all .mat files
# ==========================================

mat_files = sorted(DATA_DIR.rglob("*.mat"))

print(f"\nDataset directory : {DATA_DIR.resolve()}")
print(f"Total .mat files  : {len(mat_files)}")


# ==========================================
# 3. Separate cvind.mat
# ==========================================

mri_files = [
    f for f in mat_files
    if f.name.lower() != "cvind.mat"
]

print(f"MRI .mat files    : {len(mri_files)}")
print(f"CV index file     : {len(mat_files) - len(mri_files)}")


# ==========================================
# 4. Show first 10 MRI files
# ==========================================

print("\nFirst 10 MRI files:")

for file in mri_files[:10]:
    print(" ", file)


# ==========================================
# 5. Open first MRI file using HDF5
# ==========================================

sample_file = mri_files[0]

print("\n" + "=" * 60)
print("Inspecting:")
print(sample_file)
print("=" * 60)


with h5py.File(sample_file, "r") as f:

    print("\nTop-level HDF5 objects:")

    def show_structure(name, obj):
        if isinstance(obj, h5py.Group):
            print(f"  [GROUP]   {name}")
        elif isinstance(obj, h5py.Dataset):
            print(
                f"  [DATASET] {name}"
                f" | shape={obj.shape}"
                f" | dtype={obj.dtype}"
            )

    f.visititems(show_structure)


print("\nInspection complete.")

# ==========================================
# 6. Inspect actual values
# ==========================================

print("\n" + "=" * 60)
print("Actual sample values")
print("=" * 60)

with h5py.File(sample_file, "r") as f:

    cjdata = f["cjdata"]

    # ------------------------------
    # Image
    # ------------------------------

    image = cjdata["image"][:]

    print("\nIMAGE")
    print("Shape :", image.shape)
    print("Dtype :", image.dtype)
    print("Min   :", image.min())
    print("Max   :", image.max())
    print("Mean  :", image.mean())
    print("Std   :", image.std())

    # ------------------------------
    # Tumor mask
    # ------------------------------

    mask = cjdata["tumorMask"][:]

    print("\nTUMOR MASK")
    print("Shape :", mask.shape)
    print("Dtype :", mask.dtype)
    print("Min   :", mask.min())
    print("Max   :", mask.max())
    print("Unique values:", sorted(set(mask.flatten().tolist())))

    # ------------------------------
    # Label
    # ------------------------------

    label = cjdata["label"][:]

    print("\nLABEL")
    print("Raw value :", label)
    print("Scalar    :", float(label[0][0]))

    # ------------------------------
    # PID
    # ------------------------------

    pid_raw = cjdata["PID"][:]

    print("\nPID")
    print("Raw value :", pid_raw.flatten())

    # MATLAB stores character data as uint16.
    pid = "".join(chr(int(x)) for x in pid_raw.flatten())

    print("Decoded PID:", pid)

    # ------------------------------
    # Tumor border
    # ------------------------------

    border = cjdata["tumorBorder"][:]

    print("\nTUMOR BORDER")
    print("Shape :", border.shape)
    print("Values:", border.flatten())