import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAT_FILE = "data/raw/1.mat"

TARGET_SIZE = 128

OUTPUT_DIR = "data/processed/test_preprocessing"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sample_1.png")


# --------------------------------------------------
# Load MRI
# --------------------------------------------------

with h5py.File(MAT_FILE, "r") as f:

    cjdata = f["cjdata"]

    # IMPORTANT:
    # Dataset orientation already verified
    image = cjdata["image"][:].T

    label = int(cjdata["label"][0, 0])

    pid_raw = cjdata["PID"][:].flatten()
    pid = "".join(chr(int(x)) for x in pid_raw)


# --------------------------------------------------
# Original statistics
# --------------------------------------------------

print("=" * 60)
print("ORIGINAL IMAGE")
print("=" * 60)

print("PID        :", pid)
print("Label      :", label)
print("Shape      :", image.shape)
print("Dtype      :", image.dtype)
print("Min        :", image.min())
print("Max        :", image.max())
print("Mean       :", image.mean())
print("Std        :", image.std())


# --------------------------------------------------
# Convert to float32
# --------------------------------------------------

image = image.astype(np.float32)


# --------------------------------------------------
# Intensity normalization
# --------------------------------------------------

image_min = image.min()
image_max = image.max()

image_01 = (image - image_min) / (
    image_max - image_min + 1e-8
)


print()
print("=" * 60)
print("AFTER [0, 1] NORMALIZATION")
print("=" * 60)

print("Min  :", image_01.min())
print("Max  :", image_01.max())
print("Mean :", image_01.mean())
print("Std  :", image_01.std())


# --------------------------------------------------
# Resize to 64 × 64
# --------------------------------------------------

image_pil = Image.fromarray(
    image_01,
    mode="F"
)

image_resized = image_pil.resize(
    (TARGET_SIZE, TARGET_SIZE),
    Image.Resampling.BILINEAR
)

image_01_resized = np.array(
    image_resized,
    dtype=np.float32
)


# --------------------------------------------------
# Convert [0, 1] → [-1, 1]
# --------------------------------------------------

image_normalized = (
    image_01_resized * 2.0
) - 1.0


print()
print("=" * 60)
print("FINAL GAN IMAGE")
print("=" * 60)

print("Shape :", image_normalized.shape)
print("Dtype :", image_normalized.dtype)
print("Min   :", image_normalized.min())
print("Max   :", image_normalized.max())
print("Mean  :", image_normalized.mean())
print("Std   :", image_normalized.std())


# --------------------------------------------------
# Save preview PNG
# --------------------------------------------------

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# Convert [-1, 1] → [0, 255] for visualization
preview = (
    (image_normalized + 1.0) / 2.0 * 255.0
)

preview = np.clip(
    preview,
    0,
    255
).astype(np.uint8)

Image.fromarray(
    preview,
    mode="L"
).save(OUTPUT_FILE)


# --------------------------------------------------
# Visual comparison
# --------------------------------------------------

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.imshow(
    image,
    cmap="gray"
)

plt.title(
    f"Original MRI\nPID: {pid}"
)

plt.axis("off")


plt.subplot(1, 2, 2)

plt.imshow(
    image_normalized,
    cmap="gray",
    vmin=-1,
    vmax=1
)

plt.title(
    "Preprocessed MRI\n128 × 128"
)

plt.axis("off")

plt.tight_layout()
plt.show()


print()
print("=" * 60)
print("PREPROCESSING TEST COMPLETE")
print("=" * 60)

print("Saved:")
print(OUTPUT_FILE)