
from pathlib import Path
import sys
import json
import time

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine
)

torch.manual_seed(42)
torch.set_num_threads(2)

CLASS_NAME = "glioma"
REFERENCE_FILENAME = "1879.png"

NUM_STEPS = 20
MAX_ITER = 5
HISTORY_SIZE = 20

CONTENT_PATH = (
    ROOT
    / "outputs/fresh_aggregation_test"
    / "glioma/1879/aggregated_ssim.png"
)

STYLE_PATH = (
    ROOT
    / "data/reference_images/1879.png"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/loss_weight_calibration"
    / "glioma/1879"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPERIMENTS = {

    "E0_baseline": {
        "content": 5.0,
        "style": 100.0,
        "tv": 0.001
    },

    "E1_reduced_content": {
        "content": 0.3,
        "style": 100.0,
        "tv": 0.001
    },

    "E2_style_balance": {
        "content": 0.03,
        "style": 100.0,
        "tv": 0.001
    },

    "E3_tv_regularization": {
        "content": 5.0,
        "style": 100.0,
        "tv": 10.0
    },

    "E4_balanced_refinement": {
        "content": 0.3,
        "style": 100.0,
        "tv": 10.0
    },

    "E5_style_focused": {
        "content": 0.03,
        "style": 100.0,
        "tv": 10.0
    }
}


# ==================================================
# 2. IMAGE UTILITIES
# ==================================================

def load_image(path):

    with Image.open(path) as image:

        assert image.mode == "L"

        array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    assert array.shape == (128, 128)
    assert np.isfinite(array).all()

    return (
        torch.from_numpy(array.copy())
        .unsqueeze(0)
        .unsqueeze(0)
    )


def to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .squeeze()
        .numpy()
    )


def save_image(tensor, path):

    array = to_numpy(tensor)

    array = np.rint(
        np.clip(array, 0.0, 1.0) * 255.0
    ).astype(np.uint8)

    Image.fromarray(array).save(path)


def calculate_ssim(image1, image2):

    return float(
        structural_similarity(
            image1,
            image2,
            data_range=1.0
        )
    )


def calculate_psnr(image1, image2):

    if np.array_equal(image1, image2):
        return float("inf")

    return float(
        peak_signal_noise_ratio(
            image1,
            image2,
            data_range=1.0
        )
    )


def percentage_reduction(before, after):

    if abs(before) < 1e-12:
        return float("nan")

    return (
        100.0 * (before - after) / before
    )


# ==================================================
# 3. LOAD FIXED EXPERIMENT INPUTS
# ==================================================

content_image = load_image(CONTENT_PATH)
style_image = load_image(STYLE_PATH)

original_content = content_image.clone()
original_style = style_image.clone()

content_array = to_numpy(content_image)
style_array = to_numpy(style_image)

save_image(
    content_image,
    OUTPUT_DIR / "content.png"
)

save_image(
    style_image,
    OUTPUT_DIR / "style.png"
)

print("=" * 70)
print("GRADIENT-GUIDED LOSS WEIGHT CALIBRATION")
print("=" * 70)

print("Class:", CLASS_NAME)
print("Reference:", REFERENCE_FILENAME)
print("Device: CPU")
print("Experiments:", len(EXPERIMENTS))
print("Steps per experiment:", NUM_STEPS)

print(
    "Content-reference SSIM:",
    calculate_ssim(content_array, style_array)
)

print(
    "Content-reference PSNR:",
    calculate_psnr(content_array, style_array)
)


# ==================================================
# 4. RUN CONTROLLED EXPERIMENTS
# ==================================================

all_results = []
all_images = {}
all_histories = []

start_time = time.perf_counter()

for experiment_name, weights in EXPERIMENTS.items():

    print("\n" + "=" * 70)
    print("EXPERIMENT:", experiment_name)
    print("=" * 70)

    print("Content weight:", weights["content"])
    print("Style weight:", weights["style"])
    print("TV weight:", weights["tv"])

    experiment_dir = (
        OUTPUT_DIR / experiment_name
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(42)

    engine = NeuralStyleTransferEngine(
        device="cpu",
        content_weight=weights["content"],
        style_weight=weights["style"],
        tv_weight=weights["tv"],
        learning_rate=1.0,
        max_iter=MAX_ITER,
        history_size=HISTORY_SIZE
    )

    assert all(
        not p.requires_grad
        for p in engine.extractor.parameters()
    )

    result = engine.transfer(
        content_image=content_image.clone(),
        style_image=style_image.clone(),
        num_steps=NUM_STEPS,
        log_every=5,
        verbose=True
    )

    refined_image = result["image"]

    initial_losses = result["initial_losses"]
    final_losses = result["final_losses"]

    refined_array = to_numpy(refined_image)

    # ----------------------------------------------
    # Output verification
    # ----------------------------------------------

    assert refined_image.shape == (
        1, 1, 128, 128
    )

    assert torch.isfinite(
        refined_image
    ).all()

    assert refined_image.min().item() >= 0.0
    assert refined_image.max().item() <= 1.0

    assert (
        final_losses["total_loss"]
        <= initial_losses["total_loss"] + 1e-7
    )

    assert torch.equal(
        content_image,
        original_content
    )

    assert torch.equal(
        style_image,
        original_style
    )

    # ----------------------------------------------
    # Preserve full-precision results
    # ----------------------------------------------

    np.save(
        experiment_dir / "refined_float32.npy",
        refined_array.astype(np.float32)
    )

    save_image(
        refined_image,
        experiment_dir / "refined.png"
    )

    reloaded_array = np.load(
        experiment_dir / "refined_float32.npy"
    )

    assert np.array_equal(
        refined_array,
        reloaded_array
    )

    # ----------------------------------------------
    # Image metrics
    # ----------------------------------------------

    difference = np.abs(
        refined_array - content_array
    )

    row = {

        "experiment": experiment_name,

        "content_weight": weights["content"],
        "style_weight": weights["style"],
        "tv_weight": weights["tv"],

        "initial_total_loss": (
            initial_losses["total_loss"]
        ),

        "final_total_loss": (
            final_losses["total_loss"]
        ),

        "initial_content_loss": (
            initial_losses["content_loss"]
        ),

        "final_content_loss": (
            final_losses["content_loss"]
        ),

        "initial_style_loss": (
            initial_losses["style_loss"]
        ),

        "final_style_loss": (
            final_losses["style_loss"]
        ),

        "initial_tv_loss": (
            initial_losses["tv_loss"]
        ),

        "final_tv_loss": (
            final_losses["tv_loss"]
        ),

        "style_loss_reduction_percent": (
            percentage_reduction(
                initial_losses["style_loss"],
                final_losses["style_loss"]
            )
        ),

        "tv_loss_reduction_percent": (
            percentage_reduction(
                initial_losses["tv_loss"],
                final_losses["tv_loss"]
            )
        ),

        "content_preservation_ssim": (
            calculate_ssim(
                content_array,
                refined_array
            )
        ),

        "content_preservation_psnr": (
            calculate_psnr(
                content_array,
                refined_array
            )
        ),

        "reference_ssim": (
            calculate_ssim(
                style_array,
                refined_array
            )
        ),

        "reference_psnr": (
            calculate_psnr(
                style_array,
                refined_array
            )
        ),

        "mean_absolute_pixel_change": (
            float(difference.mean())
        ),

        "max_absolute_pixel_change": (
            float(difference.max())
        ),

        "mean_change_8bit": (
            float(difference.mean() * 255.0)
        ),

        "best_step": result["best_step"],

        "optimizer_steps": (
            result["optimizer_steps"]
        ),

        "closure_evaluations": (
            result["closure_evaluations"]
        ),

        "execution_time_seconds": (
            result["execution_time_seconds"]
        )
    }

    all_results.append(row)

    all_images[experiment_name] = (
        refined_array.copy()
    )

    # ----------------------------------------------
    # Save optimization history
    # ----------------------------------------------

    history_df = pd.DataFrame(
        result["history"]
    )

    history_df.insert(
        0,
        "experiment",
        experiment_name
    )

    history_df.to_csv(
        experiment_dir / "loss_history.csv",
        index=False
    )

    all_histories.append(history_df)

    # Save intermediate results after each run.

    pd.DataFrame(all_results).to_csv(
        OUTPUT_DIR / "calibration_results.csv",
        index=False
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        "Style loss reduction (%):",
        row["style_loss_reduction_percent"]
    )

    print(
        "TV loss reduction (%):",
        row["tv_loss_reduction_percent"]
    )

    print(
        "Content preservation SSIM:",
        row["content_preservation_ssim"]
    )

    print(
        "Reference SSIM:",
        row["reference_ssim"]
    )

    print(
        "Mean pixel change:",
        row["mean_absolute_pixel_change"]
    )

    print(
        "Execution time:",
        row["execution_time_seconds"]
    )

    print("Experiment verification: PASS")

    del engine
    del result


# ==================================================
# 5. COMBINE RESULTS
# ==================================================

df = pd.DataFrame(all_results)

df.to_csv(
    OUTPUT_DIR / "calibration_results.csv",
    index=False
)

pd.concat(
    all_histories,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / "combined_loss_history.csv",
    index=False
)


# ==================================================
# 6. VISUAL COMPARISON
# ==================================================

fig, axes = plt.subplots(
    2,
    4,
    figsize=(16, 8)
)

axes = axes.flatten()

axes[0].imshow(
    content_array,
    cmap="gray",
    vmin=0,
    vmax=1
)

axes[0].set_title("Aggregated Content")

axes[1].imshow(
    style_array,
    cmap="gray",
    vmin=0,
    vmax=1
)

axes[1].set_title("Real MRI Style")

for ax, (name, image) in zip(
    axes[2:],
    all_images.items()
):

    row = df[
        df["experiment"] == name
    ].iloc[0]

    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        f"{name}\n"
        f"Style reduction: "
        f"{row['style_loss_reduction_percent']:.2f}%\n"
        f"Content SSIM: "
        f"{row['content_preservation_ssim']:.4f}",
        fontsize=9
    )

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "calibration_contact_sheet.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 7. ABSOLUTE DIFFERENCE COMPARISON
# ==================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(13, 8)
)

differences = {

    name: np.abs(image - content_array)

    for name, image in all_images.items()
}

# Common scale for all difference maps.

common_max = max(
    float(diff.max())
    for diff in differences.values()
)

common_max = max(common_max, 1e-8)

for ax, (name, difference) in zip(
    axes.flatten(),
    differences.items()
):

    plot = ax.imshow(
        difference,
        cmap="hot",
        vmin=0.0,
        vmax=common_max
    )

    ax.set_title(name, fontsize=10)
    ax.axis("off")

fig.colorbar(
    plot,
    ax=axes.ravel().tolist(),
    label="Absolute pixel difference"
)

plt.savefig(
    OUTPUT_DIR / "difference_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 8. QUANTITATIVE METRIC COMPARISON
# ==================================================

metrics = {

    "style_loss_reduction_percent":
        "Style Loss Reduction (%)",

    "tv_loss_reduction_percent":
        "TV Loss Reduction (%)",

    "content_preservation_ssim":
        "Content Preservation SSIM",

    "reference_ssim":
        "Reference SSIM",

    "reference_psnr":
        "Reference PSNR (dB)",

    "mean_change_8bit":
        "Mean Pixel Change (8-bit)"
}

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 9)
)

labels = [
    name.split("_")[0]
    for name in df["experiment"]
]

for ax, (column, title) in zip(
    axes.flatten(),
    metrics.items()
):

    ax.bar(
        labels,
        df[column]
    )

    ax.set_title(title)

    ax.grid(
        axis="y",
        alpha=0.3
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "metric_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 9. STYLE-CONTENT TRADE-OFF
# ==================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for _, row in df.iterrows():

    x = row["content_preservation_ssim"]

    y = row["style_loss_reduction_percent"]

    ax.scatter(
        x,
        y,
        s=90
    )

    ax.annotate(
        row["experiment"].split("_")[0],
        (x, y),
        xytext=(5, 5),
        textcoords="offset points"
    )

ax.set_xlabel(
    "Content Preservation SSIM"
)

ax.set_ylabel(
    "Style Loss Reduction (%)"
)

ax.set_title(
    "Style Transfer vs Content Preservation"
)

ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "style_content_tradeoff.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 10. PARETO FRONT ANALYSIS
# ==================================================

# Maximize style loss reduction.
# Maximize content preservation SSIM.
# Maximize TV loss reduction.
#
# A configuration is dominated if another
# configuration is at least as good in every
# objective and strictly better in one.

objective_columns = [

    "style_loss_reduction_percent",

    "content_preservation_ssim",

    "tv_loss_reduction_percent"
]

objective_values = df[
    objective_columns
].to_numpy(dtype=np.float64)

assert np.isfinite(
    objective_values
).all()

pareto_flags = []

for i in range(len(df)):

    dominated = False

    for j in range(len(df)):

        if i == j:
            continue

        at_least_as_good = np.all(
            objective_values[j]
            >= objective_values[i]
        )

        strictly_better = np.any(
            objective_values[j]
            > objective_values[i]
        )

        if at_least_as_good and strictly_better:

            dominated = True
            break

    pareto_flags.append(
        not dominated
    )

df["pareto_optimal"] = pareto_flags

df.to_csv(
    OUTPUT_DIR / "calibration_results.csv",
    index=False
)

pareto_df = df[
    df["pareto_optimal"]
]

pareto_df.to_csv(
    OUTPUT_DIR / "pareto_candidates.csv",
    index=False
)


# ==================================================
# 11. FINAL VERIFICATION
# ==================================================

assert len(df) == len(EXPERIMENTS)

assert len(all_images) == len(EXPERIMENTS)

assert df["experiment"].is_unique

assert len(pareto_df) >= 1

assert torch.equal(
    content_image,
    original_content
)

assert torch.equal(
    style_image,
    original_style
)

for name in EXPERIMENTS:

    experiment_dir = OUTPUT_DIR / name

    assert (
        experiment_dir / "refined.png"
    ).is_file()

    assert (
        experiment_dir / "refined_float32.npy"
    ).is_file()

    assert (
        experiment_dir / "loss_history.csv"
    ).is_file()


# ==================================================
# 12. EXPERIMENT REPORT
# ==================================================

elapsed_time = (
    time.perf_counter() - start_time
)

report = {

    "class_name": CLASS_NAME,

    "reference_filename": (
        REFERENCE_FILENAME
    ),

    "reference_split": "train",

    "device": "cpu",

    "num_steps_per_experiment": NUM_STEPS,

    "max_iter": MAX_ITER,

    "history_size": HISTORY_SIZE,

    "experiments": EXPERIMENTS,

    "completed_experiments": len(df),

    "pareto_candidates": (
        pareto_df["experiment"].tolist()
    ),

    "execution_time_seconds": elapsed_time,

    "limitations": [

        "Single training reference MRI.",

        "Pilot experiment using early GAN outputs.",

        "Equal outer steps do not guarantee "
        "equal closure evaluations.",

        "Weighted total losses across different "
        "configurations are not directly comparable.",

        "SSIM and PSNR against an unpaired reference "
        "do not establish anatomical accuracy.",

        "Pareto candidates require validation "
        "on additional images.",

        "No clinical validity is established."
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
        indent=4,
        allow_nan=False
    )


# ==================================================
# 13. FINAL SUMMARY
# ==================================================

summary_columns = [

    "experiment",

    "style_loss_reduction_percent",

    "tv_loss_reduction_percent",

    "content_preservation_ssim",

    "reference_ssim",

    "mean_change_8bit",

    "pareto_optimal"
]

print("\n" + "=" * 70)
print("FINAL CALIBRATION SUMMARY")
print("=" * 70)

print(
    df[summary_columns].to_string(
        index=False
    )
)

print("\n" + "=" * 70)
print("PARETO-OPTIMAL CANDIDATES")
print("=" * 70)

print(
    pareto_df[summary_columns].to_string(
        index=False
    )
)

print("\nCompleted experiments:", len(df))

print(
    "Total execution time:",
    f"{elapsed_time:.2f} seconds"
)

print("Output directory:", OUTPUT_DIR)

print("\nALL LOSS CALIBRATION TESTS PASSED")
