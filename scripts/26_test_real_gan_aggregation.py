import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt


import sys
import os
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)
from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
    rank_generated_images,
)

from aggregation.edge_fusion import (
    aggregate_images,
)



# ============================================================
# CONFIGURATION
# ============================================================

# একটি real MRI
REAL_IMAGE_PATH = r"data\processed\images\test\718.png"

DCGAN1_IMAGE_PATH = (
    r"outputs\aggregation_inputs\glioma\dcgan1.png"
)

DCGAN2_IMAGE_PATH = (
    r"outputs\aggregation_inputs\glioma\dcgan2.png"
)

WGAN_IMAGE_PATH = (
    r"outputs\aggregation_inputs\glioma\wgan.png"
)

OUTPUT_DIR = "outputs/real_aggregation_test"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# IMAGE LOADER
# ============================================================

def load_image(path):
    """
    Load grayscale image and normalize to [0, 1].
    """

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Image not found:\n{path}"
        )

    image = Image.open(path).convert("L")

    image = np.asarray(
        image,
        dtype=np.float32
    )

    image = image / 255.0

    return image


# ============================================================
# LOAD IMAGES
# ============================================================

print("=" * 60)
print("REAL GAN AGGREGATION TEST")
print("=" * 60)

print("\nLoading images...")

real_image = load_image(
    REAL_IMAGE_PATH
)

dcgan1_image = load_image(
    DCGAN1_IMAGE_PATH
)

dcgan2_image = load_image(
    DCGAN2_IMAGE_PATH
)

wgan_image = load_image(
    WGAN_IMAGE_PATH
)


# ============================================================
# SHAPE CHECK
# ============================================================

print("\nImage shapes:")

print("Real   :", real_image.shape)
print("DCGAN1 :", dcgan1_image.shape)
print("DCGAN2 :", dcgan2_image.shape)
print("WGAN   :", wgan_image.shape)


if not (
    real_image.shape
    == dcgan1_image.shape
    == dcgan2_image.shape
    == wgan_image.shape
):
    raise ValueError(
        "All four images must have the same shape."
    )


# ============================================================
# GENERATED IMAGE LIST
# ============================================================

generated_images = [
    dcgan1_image,
    dcgan2_image,
    wgan_image,
]

generated_names = [
    "DCGAN-1",
    "DCGAN-2",
    "WGAN",
]


# ============================================================
# INDIVIDUAL METRICS
# ============================================================

print("\n" + "-" * 60)
print("INDIVIDUAL METRICS")
print("-" * 60)

metric_rows = []

for name, image in zip(
    generated_names,
    generated_images
):

    ssim = calculate_ssim(
        real_image,
        image
    )

    psnr = calculate_psnr(
        real_image,
        image
    )

    metric_rows.append({
        "model": name,
        "ssim": ssim,
        "psnr": psnr,
    })

    print(
        f"{name:8s} | "
        f"SSIM = {ssim:.6f} | "
        f"PSNR = {psnr:.4f} dB"
    )


metrics_df = pd.DataFrame(
    metric_rows
)

metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "metrics.csv"
    ),
    index=False
)


# ============================================================
# SSIM SELECTION
# ============================================================

print("\n" + "-" * 60)
print("SSIM SELECTION")
print("-" * 60)

ssim_ranking = rank_generated_images(
    real_image,
    generated_images,
    metric="ssim"
)

for index, score in ssim_ranking:

    print(
        f"{generated_names[index]:8s} "
        f"SSIM = {score:.6f}"
    )


ssim_indices = [
    index
    for index, score in ssim_ranking[:2]
]

ssim_image1 = generated_images[
    ssim_indices[0]
]

ssim_image2 = generated_images[
    ssim_indices[1]
]

ssim_name1 = generated_names[
    ssim_indices[0]
]

ssim_name2 = generated_names[
    ssim_indices[1]
]


# ============================================================
# SSIM AGGREGATION
# ============================================================

aggregated_ssim = aggregate_images(
    ssim_image1,
    ssim_image2
)


# ============================================================
# PSNR SELECTION
# ============================================================

print("\n" + "-" * 60)
print("PSNR SELECTION")
print("-" * 60)

psnr_ranking = rank_generated_images(
    real_image,
    generated_images,
    metric="psnr"
)

for index, score in psnr_ranking:

    print(
        f"{generated_names[index]:8s} "
        f"PSNR = {score:.4f} dB"
    )


psnr_indices = [
    index
    for index, score in psnr_ranking[:2]
]

psnr_image1 = generated_images[
    psnr_indices[0]
]

psnr_image2 = generated_images[
    psnr_indices[1]
]

psnr_name1 = generated_names[
    psnr_indices[0]
]

psnr_name2 = generated_names[
    psnr_indices[1]
]


# ============================================================
# PSNR AGGREGATION
# ============================================================

aggregated_psnr = aggregate_images(
    psnr_image1,
    psnr_image2
)


# ============================================================
# SAVE AGGREGATED IMAGES
# ============================================================

def save_image(image, path):

    image = np.clip(
        image,
        0.0,
        1.0
    )

    image_uint8 = (
        image * 255
    ).astype(np.uint8)

    Image.fromarray(
        image_uint8
    ).save(path)


ssim_output = os.path.join(
    OUTPUT_DIR,
    "aggregated_ssim.png"
)

psnr_output = os.path.join(
    OUTPUT_DIR,
    "aggregated_psnr.png"
)

save_image(
    aggregated_ssim,
    ssim_output
)

save_image(
    aggregated_psnr,
    psnr_output
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("AGGREGATION RESULTS")
print("=" * 60)

print(
    f"\nSSIM top-2: "
    f"{ssim_name1} + {ssim_name2}"
)

print(
    f"Saved: {ssim_output}"
)

print(
    f"\nPSNR top-2: "
    f"{psnr_name1} + {psnr_name2}"
)

print(
    f"Saved: {psnr_output}"
)


# ============================================================
# CONTACT SHEET
# ============================================================

fig, axes = plt.subplots(
    2,
    4,
    figsize=(12, 6)
)

images_to_show = [
    real_image,
    dcgan1_image,
    dcgan2_image,
    wgan_image,
    aggregated_ssim,
    aggregated_psnr,
    ssim_image1,
    ssim_image2,
]

titles = [
    "Real MRI",
    "DCGAN-1",
    "DCGAN-2",
    "WGAN",
    "AGGrGAN (SSIM)",
    "AGGrGAN (PSNR)",
    ssim_name1 + " - selected",
    ssim_name2 + " - selected",
]

for ax, image, title in zip(
    axes.flat,
    images_to_show,
    titles
):

    ax.imshow(
        image,
        cmap="gray"
    )

    ax.set_title(title)
    ax.axis("off")


plt.tight_layout()

contact_path = os.path.join(
    OUTPUT_DIR,
    "aggregation_contact_sheet.png"
)

plt.savefig(
    contact_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()


print(
    f"\nContact sheet: {contact_path}"
)

print("\n" + "=" * 60)
print("REAL GAN AGGREGATION TEST COMPLETE")
print("=" * 60)