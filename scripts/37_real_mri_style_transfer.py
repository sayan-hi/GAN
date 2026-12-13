from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image


# ==================================================
# 1. Project configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine
)

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr
)


torch.manual_seed(42)
torch.set_num_threads(2)

CLASS_NAME = "glioma"

REFERENCE_FILENAME = "1879.png"

CONTENT_PATH = (
    ROOT
    / "outputs/fresh_aggregation_test"
    / CLASS_NAME
    / "1879"
    / "aggregated_ssim.png"
)

STYLE_PATH = (
    ROOT
    / "data/reference_images"
    / REFERENCE_FILENAME
)

OUTPUT_DIR = (
    ROOT
    / "outputs/real_mri_nst_baseline"
    / CLASS_NAME
    / "1879"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NUM_STEPS = 20


# ==================================================
# 2. Image loading
# ==================================================

def load_image(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        image.load()

        assert image.mode == "L"

        array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

    assert array.shape == (128, 128)

    assert np.isfinite(array).all()

    tensor = (
        torch.from_numpy(array)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    return tensor


def to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )


def save_image(tensor, path):

    array = to_numpy(tensor)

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
# 3. Load experiment inputs
# ==================================================

print("=" * 65)
print("REAL MRI NEURAL STYLE TRANSFER")
print("=" * 65)

content_image = load_image(
    CONTENT_PATH
)

style_image = load_image(
    STYLE_PATH
)

original_content = content_image.clone()

original_style = style_image.clone()

print("Content shape:", content_image.shape)

print("Style shape  :", style_image.shape)

print("Reference    :", REFERENCE_FILENAME)

print("Class        :", CLASS_NAME)


# ==================================================
# 4. Initialize NST engine
# ==================================================

engine = NeuralStyleTransferEngine(
    device="cpu",
    content_weight=5.0,
    style_weight=100.0,
    tv_weight=0.001,
    learning_rate=1.0,
    max_iter=5,
    history_size=20
)

assert all(
    not parameter.requires_grad
    for parameter in engine.extractor.parameters()
)

print("\nVGG-19 frozen: PASS")


# ==================================================
# 5. Execute style transfer
# ==================================================

result = engine.transfer(
    content_image=content_image,
    style_image=style_image,
    num_steps=NUM_STEPS,
    log_every=5,
    verbose=True
)

refined_image = result["image"]

last_image = result["last_image"]

history = result["history"]


# ==================================================
# 6. Verify refined image
# ==================================================

assert refined_image.shape == (
    1, 1, 128, 128
)

assert torch.isfinite(
    refined_image
).all()

assert refined_image.min().item() >= 0.0

assert refined_image.max().item() <= 1.0

assert torch.equal(
    content_image,
    original_content
)

assert torch.equal(
    style_image,
    original_style
)

assert len(history) == NUM_STEPS + 1

initial_loss = result[
    "initial_losses"
]["total_loss"]

final_loss = result[
    "final_losses"
]["total_loss"]

assert final_loss <= initial_loss + 1e-7

print("\n" + "=" * 65)
print("OUTPUT VERIFICATION")
print("=" * 65)

print("Output shape       : PASS")
print("Finite values      : PASS")
print("Pixel range        : PASS")
print("Original inputs    : PASS")
print("Optimization history: PASS")
print("Best loss check    : PASS")


# ==================================================
# 7. Loss analysis
# ==================================================

initial_losses = result[
    "initial_losses"
]

final_losses = result[
    "final_losses"
]

print("\n" + "=" * 65)
print("LOSS COMPARISON")
print("=" * 65)

loss_names = [
    "total_loss",
    "content_loss",
    "style_loss",
    "tv_loss",
    "weighted_content",
    "weighted_style",
    "weighted_tv"
]

for name in loss_names:

    before = initial_losses[name]

    after = final_losses[name]

    print(
        f"{name:20s} | "
        f"Before: {before:.10f} | "
        f"After: {after:.10f}"
    )

loss_reduction = (
    100.0
    * (initial_loss - final_loss)
    / max(abs(initial_loss), 1e-12)
)

print(
    "\nTotal loss reduction:",
    f"{loss_reduction:.6f}%"
)


# ==================================================
# 8. Image-level evaluation
# ==================================================

content_array = to_numpy(
    content_image
)

style_array = to_numpy(
    style_image
)

refined_array = to_numpy(
    refined_image
)

difference = np.abs(
    refined_array - content_array
)

metrics = {

    "content_vs_reference_ssim": float(
        calculate_ssim(
            style_array,
            content_array
        )
    ),

    "content_vs_reference_psnr": float(
        calculate_psnr(
            style_array,
            content_array
        )
    ),

    "refined_vs_reference_ssim": float(
        calculate_ssim(
            style_array,
            refined_array
        )
    ),

    "refined_vs_reference_psnr": float(
        calculate_psnr(
            style_array,
            refined_array
        )
    ),

    "content_vs_refined_ssim": float(
        calculate_ssim(
            content_array,
            refined_array
        )
    ),

    "content_vs_refined_psnr": float(
        calculate_psnr(
            content_array,
            refined_array
        )
    ),

    "mean_absolute_pixel_change": float(
        difference.mean()
    ),

    "max_absolute_pixel_change": float(
        difference.max()
    )
}

print("\n" + "=" * 65)
print("IMAGE METRICS")
print("=" * 65)

for name, value in metrics.items():

    print(
        f"{name:32s}: {value:.10f}"
    )


# ==================================================
# 9. Save images
# ==================================================

save_image(
    content_image,
    OUTPUT_DIR / "content.png"
)

save_image(
    style_image,
    OUTPUT_DIR / "style.png"
)

save_image(
    refined_image,
    OUTPUT_DIR / "refined.png"
)

save_image(
    last_image,
    OUTPUT_DIR / "last_image.png"
)


# ==================================================
# 10. Save contact sheet
# ==================================================

fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 4)
)

images = [
    content_array,
    style_array,
    refined_array
]

titles = [
    "Aggregated Content",
    "Real MRI Style",
    "Refined MRI"
]

for ax, image, title in zip(
    axes[:3],
    images,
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


heatmap = axes[3].imshow(
    difference,
    cmap="hot",
    vmin=0,
    vmax=1
)

axes[3].set_title(
    "Absolute Difference"
)

axes[3].axis("off")

fig.colorbar(
    heatmap,
    ax=axes[3],
    fraction=0.046
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "contact_sheet.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 11. Save loss curves
# ==================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8)
)

curve_names = [
    "total_loss",
    "content_loss",
    "style_loss",
    "tv_loss"
]

steps = [
    row["step"]
    for row in history
]

for ax, name in zip(
    axes.ravel(),
    curve_names
):

    values = [
        row[name]
        for row in history
    ]

    ax.plot(
        steps,
        values,
        marker="o",
        markersize=3
    )

    ax.set_title(
        name.replace("_", " ").title()
    )

    ax.set_xlabel(
        "Outer optimization step"
    )

    ax.set_ylabel("Loss")

    ax.grid(
        alpha=0.3
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "loss_curves.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 12. Save history
# ==================================================

history_df = pd.DataFrame([
    {
        "step": row["step"],
        "closure_evaluations": row[
            "closure_evaluations"
        ],
        **{
            name: row[name]
            for name in loss_names
        }
    }
    for row in history
])

history_df.to_csv(
    OUTPUT_DIR / "loss_history.csv",
    index=False
)


# ==================================================
# 13. Save experiment report
# ==================================================

report = {

    "class_name": CLASS_NAME,

    "reference_filename": REFERENCE_FILENAME,

    "reference_split": "train",

    "experiment_type": "baseline_nst",

    "config": result["config"],

    "initial_losses": initial_losses,

    "final_losses": final_losses,

    "loss_reduction_percent": loss_reduction,

    "image_metrics": metrics,

    "best_step": result["best_step"],

    "optimizer_steps": result[
        "optimizer_steps"
    ],

    "closure_evaluations": result[
        "closure_evaluations"
    ],

    "execution_time_seconds": result[
        "execution_time_seconds"
    ],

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


# ==================================================
# 14. Final summary
# ==================================================

print("\n" + "=" * 65)
print("EXPERIMENT SUMMARY")
print("=" * 65)

print("Best step:", result["best_step"])

print(
    "Optimizer steps:",
    result["optimizer_steps"]
)

print(
    "Closure evaluations:",
    result["closure_evaluations"]
)

print(
    "Execution time:",
    result["execution_time_seconds"],
    "seconds"
)

print("Output directory:", OUTPUT_DIR)

print("\nALL REAL MRI NST TESTS PASSED")