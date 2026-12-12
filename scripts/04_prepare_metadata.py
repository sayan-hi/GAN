import os
import h5py
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

RAW_DIR = "data/raw"
OUTPUT_FILE = "data/processed/metadata.csv"


# --------------------------------------------------
# Class mapping
# --------------------------------------------------

CLASS_NAMES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary"
}


# --------------------------------------------------
# Read all .mat files
# --------------------------------------------------

records = []

mat_files = sorted(
    [
        f for f in os.listdir(RAW_DIR)
        if f.endswith(".mat") and f != "cvind.mat"
    ],
    key=lambda x: int(x.split(".")[0])
)


print("=" * 60)
print("Preparing metadata")
print("=" * 60)

print("Total MRI files:", len(mat_files))


for i, filename in enumerate(mat_files, start=1):

    filepath = os.path.join(RAW_DIR, filename)

    with h5py.File(filepath, "r") as f:

        cjdata = f["cjdata"]

        # Label
        label = int(cjdata["label"][0, 0])

        # Patient ID
        pid_raw = cjdata["PID"][:].flatten()
        pid = "".join(chr(int(x)) for x in pid_raw)

        # Image shape
        image_shape = tuple(cjdata["image"].shape)

        # Mask shape
        mask_shape = tuple(cjdata["tumorMask"].shape)

        records.append({
            "file": filename,
            "pid": pid,
            "label": label,
            "class_name": CLASS_NAMES[label],
            "image_height": image_shape[0],
            "image_width": image_shape[1],
            "mask_height": mask_shape[0],
            "mask_width": mask_shape[1],
        })

    if i % 500 == 0:
        print(f"Processed: {i}/{len(mat_files)}")


# --------------------------------------------------
# Create DataFrame
# --------------------------------------------------

df = pd.DataFrame(records)


# --------------------------------------------------
# Save CSV
# --------------------------------------------------

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print("Total images :", len(df))
print("Unique PIDs  :", df["pid"].nunique())

print()
print("Class distribution:")
print(df["class_name"].value_counts())

print()
print("Label distribution:")
print(df["label"].value_counts().sort_index())

print()
print("Image shapes:")
print(df[["image_height", "image_width"]].drop_duplicates())

print()
print("Mask shapes:")
print(df[["mask_height", "mask_width"]].drop_duplicates())

print()
print("=" * 60)
print("Metadata saved to:")
print(OUTPUT_FILE)
print("=" * 60)