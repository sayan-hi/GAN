from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


# ==================================================
# 1. Project configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
    select_top_two
)

from aggregation.edge_fusion import (
    aggregate_images,
    calculate_edge_weights
)


CLASS_NAME = "glioma"

REFERENCE_FILENAME = "1879.png"

REFERENCE_PATH = (
    ROOT
    / "data/reference_images"
    / REFERENCE_FILENAME
)

GENERATED_DIR = (
    ROOT
    / "outputs/aggregation_inputs"
    / CLASS_NAME
)

OUTPUT_DIR = (
    ROOT
    / "outputs/fresh_aggregation_test"
    / CLASS_NAME
    / Path(REFERENCE_FILENAME).stem
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_NAMES = [
    "dcgan1",
    "dcgan2",
    "wgan"
]


# ==================================================
# 2. Image loading and saving
# ==================================================

def load_image(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        image.load()

        if image.mode != "L":

            raise ValueError(
                f"Expected grayscale image: {path}"
            )

        array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    if array.shape != (128, 128):

        raise ValueError(
            f"Invalid shape: {array.shape}"
        )

    if not np.isfinite(array).all():

        raise ValueError(
            f"Invalid pixel values: {path}"
        )

    return array


def save_image(array, path):

    array = np.clip(
        array,
        0.0,
        1.0
    )

    array = np.rint(
        array * 255.0
    ).astype(np.uint8)

    Image.fromarray(array).save(path)


# ==================================================
# 3. Verify reference metadata
# ==================================================

train_df = pd.read_csv(
    ROOT / "data/splits/train.csv",
    dtype={"pid": str}
)

reference_mat = (
    Path(REFERENCE_FILENAME).stem + ".mat"
)

reference_rows = train_df[
    train_df["file"] == reference_mat
]

assert len(reference_rows) == 1

reference_row = reference_rows.iloc[0]

assert reference_row["split"] == "train"

assert reference_row["class_name"] == CLASS_NAME

assert int(reference_row["label"]) == 2


print("=" * 65)
print("FRESH GAN IMAGE AGGREGATION")
print("=" * 65)

print("Class          :", CLASS_NAME)
print("Reference      :", REFERENCE_FILENAME)
print("Reference split: train")


# ==================================================
# 4. Load reference and GAN-generated images
# ==================================================

real_image = load_image(
    REFERENCE_PATH
)

generated_images = []

for model_name in MODEL_NAMES:

    path = (
        GENERATED_DIR
        / f"{model_name}.png"
    )

    image = load_image(path)

    generated_images.append(image)

    print(
        f"[PASS] {model_name:10s} | "
        f"Shape: {image.shape}"
    )


# ==================================================
# 5. Calculate similarity metrics
# ==================================================

metrics = []

print("\n" + "=" * 65)
print("GENERATED IMAGE METRICS")
print("=" * 65)

for model_name, image in zip(
    MODEL_NAMES,
    generated_images
):

    ssim_score = calculate_ssim(
        real_image,
        image
    )

    psnr_score = calculate_psnr(
        real_image,
        image
    )

    metrics.append({
        "model": model_name,
        "ssim": float(ssim_score),
        "psnr": float(psnr_score)
    })

    print(
        f"{model_name:10s} | "
        f"SSIM: {ssim_score:.6f} | "
        f"PSNR: {psnr_score:.6f}"
    )


# ==================================================
# 6. Select top two GAN images
# ==================================================

ssim_top_two = select_top_two(
    real_image,
    generated_images,
    metric="ssim"
)

psnr_top_two = select_top_two(
    real_image,
    generated_images,
    metric="psnr"
)

ssim_indices = [
    index for index, score in ssim_top_two
]

psnr_indices = [
    index for index, score in psnr_top_two
]

ssim_models = [
    MODEL_NAMES[index]
    for index in ssim_indices
]

psnr_models = [
    MODEL_NAMES[index]
    for index in psnr_indices
]

print("\n" + "=" * 65)
print("TOP TWO GAN SELECTION")
print("=" * 65)

print("SSIM selection:", ssim_models)

print("PSNR selection:", psnr_models)


# ==================================================
# 7. Edge-weighted aggregation
# ==================================================

ssim_image1 = generated_images[
    ssim_indices[0]
]

ssim_image2 = generated_images[
    ssim_indices[1]
]

psnr_image1 = generated_images[
    psnr_indices[0]
]

psnr_image2 = generated_images[
    psnr_indices[1]
]

aggregated_ssim = aggregate_images(
    ssim_image1,
    ssim_image2
)

aggregated_psnr = aggregate_images(
    psnr_image1,
    psnr_image2
)

weight1, weight2 = calculate_edge_weights(
    ssim_image1,
    ssim_image2
)


# ==================================================
# 8. Aggregation verification
# ==================================================

for image in [
    aggregated_ssim,
    aggregated_psnr
]:

    assert image.shape == (128, 128)

    assert np.isfinite(image).all()

    assert image.min() >= 0.0

    assert image.max() <= 1.0

assert np.allclose(
    weight1 + weight2,
    1.0,
    atol=1e-6
)

same_selected_models = (
    set(ssim_indices) == set(psnr_indices)
)

same_aggregated_images = np.allclose(
    aggregated_ssim,
    aggregated_psnr,
    atol=1e-6
)

if same_selected_models:

    assert same_aggregated_images, (
        "Fusion symmetry test failed"
    )

print("\n" + "=" * 65)
print("AGGREGATION VERIFICATION")
print("=" * 65)

print("Output shape       : PASS")
print("Finite values      : PASS")
print("Pixel range        : PASS")
print("Weight sum         : PASS")

print(
    "Same selected models:",
    same_selected_models
)

print(
    "Same aggregated images:",
    same_aggregated_images
)


# ==================================================
# 9. Evaluate aggregated images
# ==================================================

for name, image in [
    ("aggregated_ssim", aggregated_ssim),
    ("aggregated_psnr", aggregated_psnr)
]:

    ssim_score = calculate_ssim(
        real_image,
        image
    )

    psnr_score = calculate_psnr(
        real_image,
        image
    )

    metrics.append({
        "model": name,
        "ssim": float(ssim_score),
        "psnr": float(psnr_score)
    })

    print(
        f"{name:18s} | "
        f"SSIM: {ssim_score:.6f} | "
        f"PSNR: {psnr_score:.6f}"
    )


# ==================================================
# 10. Save experiment outputs
# ==================================================

save_image(
    aggregated_ssim,
    OUTPUT_DIR / "aggregated_ssim.png"
)

save_image(
    aggregated_psnr,
    OUTPUT_DIR / "aggregated_psnr.png"
)

save_image(
    weight1,
    OUTPUT_DIR / "weight_map_1.png"
)

save_image(
    weight2,
    OUTPUT_DIR / "weight_map_2.png"
)

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    OUTPUT_DIR / "metrics.csv",
    index=False
)


# ==================================================
# 11. Visualization
# ==================================================

display_images = [
    real_image,
    generated_images[0],
    generated_images[1],
    generated_images[2],
    aggregated_ssim,
    aggregated_psnr
]

titles = [
    "Real Training MRI",
    "DCGAN-1",
    "DCGAN-2",
    "WGAN-GP",
    "SSIM Aggregation",
    "PSNR Aggregation"
]

fig, axes = plt.subplots(
    2,
    3,
    figsize=(12, 8)
)

for ax, image, title in zip(
    axes.ravel(),
    display_images,
    titles
):

    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(title)

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "contact_sheet.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 12. Experiment report
# ==================================================

report = {
    "class_name": CLASS_NAME,
    "reference_filename": REFERENCE_FILENAME,
    "reference_split": "train",
    "reference_selection": "first_pilot_reference",
    "candidate_models": MODEL_NAMES,
    "ssim_selected_models": ssim_models,
    "psnr_selected_models": psnr_models,
    "same_selected_models": same_selected_models,
    "same_aggregated_images": bool(
        same_aggregated_images
    ),
    "image_shape": [128, 128],
    "metrics": metrics,
    "verification_passed": True
}

with open(
    OUTPUT_DIR / "experiment_report.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print("Output directory:", OUTPUT_DIR)

print("\nALL AGGREGATION TESTS PASSED")