import os
import sys
import json
import math

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import torch
import numpy as np

from PIL import Image

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine
)


torch.manual_seed(42)
torch.set_num_threads(2)


OUTPUT_DIR = "outputs/nst_engine_test"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


print("=" * 60)
print("NEURAL STYLE TRANSFER ENGINE TEST")
print("=" * 60)


# ============================================================
# TEST 1: ENGINE INITIALIZATION
# ============================================================

engine = NeuralStyleTransferEngine(
    device="cpu",
    content_weight=5.0,
    style_weight=100.0,
    tv_weight=0.001,
    learning_rate=1.0,
    max_iter=5,
    history_size=10
)

assert all(
    not parameter.requires_grad
    for parameter
    in engine.extractor.parameters()
)

print("\n[PASS] Engine initialization")
print("[PASS] Frozen VGG19")


# ============================================================
# CREATE SYNTHETIC TEST IMAGES
# ============================================================

SIZE = 64

coordinates = torch.linspace(
    -1.0,
    1.0,
    SIZE
)

yy, xx = torch.meshgrid(
    coordinates,
    coordinates,
    indexing="ij"
)


# Create an artificial elliptical structure.

brain = (
    (xx / 0.75).square()
    +
    (yy / 0.9).square()
    <= 1.0
).float()


# Create artificial internal structure.

structure = torch.exp(
    -(
        (xx + 0.2).square()
        +
        (yy - 0.1).square()
    ) / 0.08
)


# Artificial content image.

content_image = (
    0.25 * brain
    +
    0.4 * structure * brain
    +
    0.08 * torch.rand(SIZE, SIZE) * brain
).clamp(0.0, 1.0)

content_image = content_image.view(
    1, 1, SIZE, SIZE
)


# Artificial style image.

texture = (
    torch.sin(18 * xx)
    *
    torch.cos(14 * yy)
)

style_image = (
    0.4 * brain
    +
    0.3 * structure * brain
    +
    0.12 * texture * brain
).clamp(0.0, 1.0)

style_image = style_image.view(
    1, 1, SIZE, SIZE
)


# Preserve original inputs.

original_content = content_image.clone()

original_style = style_image.clone()


# ============================================================
# TEST 2: COMPLETE STYLE TRANSFER
# ============================================================

result = engine.transfer(
    content_image=content_image,
    style_image=style_image,
    num_steps=10,
    log_every=1,
    verbose=True
)

final_image = result["image"]

print("\n[PASS] Complete style transfer")


# ============================================================
# TEST 3: OUTPUT VALIDATION
# ============================================================

assert final_image.shape == content_image.shape

assert torch.isfinite(final_image).all()

assert final_image.min().item() >= 0.0

assert final_image.max().item() <= 1.0

assert not final_image.requires_grad

assert final_image.device.type == "cpu"

print("[PASS] Output validation")


# ============================================================
# TEST 4: INPUT PRESERVATION
# ============================================================

assert torch.equal(
    content_image,
    original_content
)

assert torch.equal(
    style_image,
    original_style
)

print("[PASS] Original inputs preserved")


# ============================================================
# TEST 5: LOSS VALIDATION
# ============================================================

initial_loss = (
    result["initial_losses"]["total_loss"]
)

final_loss = (
    result["final_losses"]["total_loss"]
)

assert math.isfinite(initial_loss)

assert math.isfinite(final_loss)

assert final_loss <= initial_loss + 1e-7

assert len(result["history"]) == 11

assert result["optimizer_steps"] == 10

assert result["closure_evaluations"] >= 10

print("[PASS] Loss validation")
print("[PASS] Optimization history")


# ============================================================
# TEST 6: BEST IMAGE VALIDATION
# ============================================================

expected_best = min(
    record["total_loss"]
    for record in result["history"]
)

assert abs(
    final_loss - expected_best
) < 1e-6

assert 0 <= result["best_step"] <= 10

print("[PASS] Best image tracking")


# ============================================================
# TEST 7: FROZEN VGG19
# ============================================================

assert all(
    parameter.grad is None
    for parameter
    in engine.extractor.parameters()
)

print("[PASS] VGG19 remains frozen")


# ============================================================
# TEST 8: INVALID INPUT VALIDATION
# ============================================================

invalid_images = [

    torch.rand(64, 64),

    torch.rand(2, 1, 64, 64),

    torch.rand(1, 3, 64, 64),

    torch.rand(1, 1, 8, 8),

    torch.full(
        (1, 1, 64, 64),
        1.5
    ),

    torch.full(
        (1, 1, 64, 64),
        float("nan")
    ),
]

for invalid_image in invalid_images:

    try:

        engine.transfer(
            invalid_image,
            style_image,
            num_steps=1,
            verbose=False
        )

    except (TypeError, ValueError):

        pass

    else:

        raise AssertionError(
            "Invalid input was not rejected."
        )

print("[PASS] Invalid input validation")


# ============================================================
# TEST 9: SAVE OUTPUT IMAGES
# ============================================================

def save_image(tensor, filename):

    array = (
        tensor.detach()
        .cpu()
        .squeeze()
        .numpy()
    )

    array = np.clip(
        array,
        0.0,
        1.0
    )

    array = np.rint(
        array * 255
    ).astype(np.uint8)

    Image.fromarray(array).save(
        os.path.join(
            OUTPUT_DIR,
            filename
        )
    )


save_image(
    content_image,
    "content.png"
)

save_image(
    style_image,
    "style.png"
)

save_image(
    final_image,
    "refined.png"
)

save_image(
    result["last_image"],
    "last_image.png"
)

print("[PASS] Image saving")


# ============================================================
# SAVE CONTACT SHEET
# ============================================================

fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 4)
)

difference = (
    final_image - content_image
).abs()

images = [
    content_image,
    style_image,
    final_image,
    difference
]

titles = [
    "Content Image",
    "Style Image",
    "Refined Image",
    "Absolute Difference"
]

for ax, image, title in zip(
    axes,
    images,
    titles
):

    array = (
        image.detach()
        .cpu()
        .squeeze()
        .numpy()
    )

    if title == "Absolute Difference":

        ax.imshow(
            array,
            cmap="hot",
            vmin=0,
            vmax=max(
                float(array.max()),
                1e-8
            )
        )

    else:

        ax.imshow(
            array,
            cmap="gray",
            vmin=0,
            vmax=1
        )

    ax.set_title(title)

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "contact_sheet.png"
    ),
    dpi=150
)

plt.close()


# ============================================================
# SAVE LOSS CURVES
# ============================================================

history = result["history"]

steps = [
    record["step"]
    for record in history
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8)
)

loss_names = [
    "total_loss",
    "content_loss",
    "style_loss",
    "tv_loss"
]

for ax, name in zip(
    axes.flat,
    loss_names
):

    values = [
        record[name]
        for record in history
    ]

    ax.plot(
        steps,
        values,
        marker="o"
    )

    ax.set_title(name)

    ax.set_xlabel("Outer optimizer step")

    ax.set_ylabel("Loss")

    ax.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "loss_curves.png"
    ),
    dpi=150
)

plt.close()


# ============================================================
# SAVE EXPERIMENT REPORT
# ============================================================

report = {

    key: value

    for key, value in result.items()

    if not isinstance(
        value,
        torch.Tensor
    )
}

report["mean_absolute_pixel_change"] = (
    difference.mean().item()
)

report["maximum_absolute_pixel_change"] = (
    difference.max().item()
)

with open(
    os.path.join(
        OUTPUT_DIR,
        "experiment_report.json"
    ),
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\nFINAL RESULT")
print("-" * 60)

print(
    "Initial combined loss:",
    initial_loss
)

print(
    "Final combined loss:",
    final_loss
)

print(
    "Best step:",
    result["best_step"]
)

print(
    "Optimizer steps:",
    result["optimizer_steps"]
)

print(
    "Closure evaluations:",
    result["closure_evaluations"]
)

print(
    "Mean absolute pixel change:",
    difference.mean().item()
)

print(
    "Maximum absolute pixel change:",
    difference.max().item()
)

print(
    "Execution time:",
    result["execution_time_seconds"]
)

print(
    "Output directory:",
    OUTPUT_DIR
)

print("\n" + "=" * 60)
print("ALL NST ENGINE TESTS PASSED")
print("=" * 60)