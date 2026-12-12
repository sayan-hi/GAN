import h5py
import numpy as np
import matplotlib.pyplot as plt

MAT_FILE = "data/raw/1.mat"

with h5py.File(MAT_FILE, "r") as f:

    cjdata = f["cjdata"]

    # Transpose image and mask
    image = cjdata["image"][:].T
    mask = cjdata["tumorMask"][:].T

    label = float(cjdata["label"][0, 0])

    pid_raw = cjdata["PID"][:].flatten()
    pid = "".join(chr(x) for x in pid_raw)

    # Tumor border
    border = cjdata["tumorBorder"][:].flatten()

    border_x = border[0::2]
    border_y = border[1::2]


print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Label:", label)
print("PID:", pid)

# --------------------------------------------------
# 1. MRI
# --------------------------------------------------

plt.figure(figsize=(6, 6))
plt.imshow(image, cmap="gray")
plt.title("MRI")
plt.axis("off")
plt.show()


# --------------------------------------------------
# 2. Tumor Mask
# --------------------------------------------------

plt.figure(figsize=(6, 6))
plt.imshow(mask, cmap="gray")
plt.title("Tumor Mask")
plt.axis("off")
plt.show()


# --------------------------------------------------
# 3. MRI + Tumor Boundary
# --------------------------------------------------

plt.figure(figsize=(6, 6))

plt.imshow(image, cmap="gray")

plt.plot(
    border_x,
    border_y,
    linewidth=2
)

plt.title("MRI + Tumor Boundary")
plt.axis("off")
plt.show()


# --------------------------------------------------
# 4. MRI + Tumor Mask
# --------------------------------------------------

plt.figure(figsize=(6, 6))

plt.imshow(image, cmap="gray")
plt.imshow(mask, alpha=0.4)

plt.title("MRI + Tumor Mask")
plt.axis("off")
plt.show()