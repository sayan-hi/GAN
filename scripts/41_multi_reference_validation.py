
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


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
    rank_generated_images
)

from aggregation.edge_fusion import (
    aggregate_images,
    calculate_edge_weights
)

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine
)


CLASS_NAME = "glioma"

REFERENCE_FILENAMES = [
    "1879.png",
    "209.png",
    "1999.png",
    "740.png",
    "1997.png"
]

CALIBRATION_REFERENCE = "1879.png"

MODEL_NAMES = [
    "dcgan1",
    "dcgan2",
    "wgan"
]

REFERENCE_DIR = (
    ROOT / "data/reference_images"
)

GENERATED_DIR = (
    ROOT / "outputs/aggregation_inputs"
    / CLASS_NAME
)

OUTPUT_DIR = (
    ROOT / "outputs/multi_reference_validation"
    / CLASS_NAME
)

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
TEST_CSV = ROOT / "data/splits/test.csv"

DEVICE = "cpu"

NUM_STEPS = 20
MAX_ITER = 5
HISTORY_SIZE = 20

torch.set_num_threads(2)

torch.manual_seed(42)
np.random.seed(42)


EXPERIMENTS = {

    "E0_baseline": {
        "content": 5.0,
        "style": 100.0,
        "tv": 0.001
    },

    "F2_style_oriented": {
        "content": 0.075,
        "style": 100.0,
        "tv": 10.0
    },

    "F3_moderate": {
        "content": 0.10,
        "style": 100.0,
        "tv": 10.0
    },

    "N1_intermediate": {
        "content": 0.125,
        "style": 100.0,
        "tv": 10.0
    },

    "F4_content_oriented": {
        "content": 0.15,
        "style": 100.0,
        "tv": 10.0
    }
}


TARGETS = {
    "content_ssim": 0.95,
    "style_reduction": 20.0,
    "tv_reduction": 20.0
}


# ============================================================
# 2. IMAGE UTILITIES
# ============================================================

def load_image(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as image:

        if image.mode != "L":
            raise ValueError(
                f"Expected grayscale image: {path}"
            )

        array = (
            np.asarray(image, dtype=np.float32)
            / 255.0
        )

    assert array.shape == (128, 128)
    assert np.isfinite(array).all()
    assert array.min() >= 0.0
    assert array.max() <= 1.0

    return array.copy()


def to_tensor(array):

    return (
        torch.from_numpy(
            array.copy()
        )
        .float()
        .unsqueeze(0)
        .unsqueeze(0)
    )


def to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .squeeze(0)
        .squeeze(0)
        .numpy()
        .copy()
    )


def save_image(array, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    array = np.clip(
        array,
        0.0,
        1.0
    )

    array = np.rint(
        array * 255.0
    ).astype(np.uint8)

    Image.fromarray(array).save(path)


def percentage_reduction(before, after):

    if abs(before) < 1e-12:
        raise ValueError(
            "Initial loss is too small."
        )

    return (
        (before - after)
        / before
        * 100.0
    )


def verify_array(array):

    assert array.shape == (128, 128)
    assert np.isfinite(array).all()
    assert array.min() >= 0.0
    assert array.max() <= 1.0


# ============================================================
# 3. REFERENCE DATA VERIFICATION
# ============================================================

def verify_references():

    train_df = pd.read_csv(
        TRAIN_CSV,
        dtype={"pid": str}
    )

    val_df = pd.read_csv(
        VAL_CSV,
        dtype={"pid": str}
    )

    test_df = pd.read_csv(
        TEST_CSV,
        dtype={"pid": str}
    )

    val_patients = set(val_df["pid"])
    test_patients = set(test_df["pid"])

    patient_ids = {}

    for filename in REFERENCE_FILENAMES:

        mat_filename = (
            Path(filename).stem + ".mat"
        )

        rows = train_df[
            train_df["file"] == mat_filename
        ]

        assert len(rows) == 1, filename

        row = rows.iloc[0]

        assert row["class_name"] == CLASS_NAME
        assert int(row["label"]) == 2
        assert row["split"] == "train"

        pid = str(row["pid"])

        assert pid not in val_patients
        assert pid not in test_patients

        image = load_image(
            REFERENCE_DIR / filename
        )

        verify_array(image)

        patient_ids[filename] = pid

        print(
            f"[PASS] {filename:12s} | "
            f"Patient: {pid}"
        )

    assert len(set(patient_ids.values())) == 5

    print("\nUnique reference patients: PASS")
    print("Validation patient overlap: 0")
    print("Test patient overlap: 0")

    return patient_ids


# ============================================================
# 4. GAN IMAGE AGGREGATION
# ============================================================

def create_aggregation(
    reference,
    generated_images
):

    ranking = rank_generated_images(
        reference,
        generated_images,
        metric="ssim"
    )

    assert len(ranking) == len(MODEL_NAMES)

    first_index = int(ranking[0][0])
    second_index = int(ranking[1][0])

    assert first_index != second_index

    image1 = generated_images[first_index]
    image2 = generated_images[second_index]

    weight1, weight2 = calculate_edge_weights(
        image1,
        image2
    )

    assert np.isfinite(weight1).all()
    assert np.isfinite(weight2).all()

    assert np.allclose(
        weight1 + weight2,
        1.0,
        atol=1e-6
    )

    aggregated = aggregate_images(
        image1,
        image2
    )

    verify_array(aggregated)

    selected_models = [
        MODEL_NAMES[first_index],
        MODEL_NAMES[second_index]
    ]

    ranking_records = [
        {
            "model": MODEL_NAMES[int(index)],
            "ssim": float(score)
        }
        for index, score in ranking
    ]

    return (
        aggregated,
        selected_models,
        ranking_records
    )


# ============================================================
# 5. INDIVIDUAL NST EXPERIMENT
# ============================================================

def run_experiment(
    engine,
    reference_filename,
    content,
    reference,
    selected_models,
    experiment_name,
    config,
    reference_output
):

    content_tensor = to_tensor(content)
    reference_tensor = to_tensor(reference)

    original_content = content_tensor.clone()
    original_reference = reference_tensor.clone()

    result = engine.transfer(
        content_image=content_tensor,
        style_image=reference_tensor,
        num_steps=NUM_STEPS,
        log_every=5,
        verbose=False
    )

    refined = to_numpy(result["image"])

    verify_array(refined)

    assert torch.equal(
        content_tensor,
        original_content
    )

    assert torch.equal(
        reference_tensor,
        original_reference
    )

    initial = result["initial_losses"]
    final = result["final_losses"]

    assert (
        final["total_loss"]
        <= initial["total_loss"] + 1e-7
    )

    style_reduction = percentage_reduction(
        initial["style_loss"],
        final["style_loss"]
    )

    tv_reduction = percentage_reduction(
        initial["tv_loss"],
        final["tv_loss"]
    )

    content_ssim = calculate_ssim(
        content,
        refined
    )

    reference_ssim = calculate_ssim(
        reference,
        refined
    )

    reference_psnr = calculate_psnr(
        reference,
        refined
    )

    content_reference_ssim = calculate_ssim(
        reference,
        content
    )

    content_reference_psnr = calculate_psnr(
        reference,
        content
    )

    mean_change = float(
        np.abs(content - refined).mean()
    )

    max_change = float(
        np.abs(content - refined).max()
    )

    content_pass = (
        content_ssim
        >= TARGETS["content_ssim"]
    )

    style_pass = (
        style_reduction
        >= TARGETS["style_reduction"]
    )

    tv_pass = (
        tv_reduction
        >= TARGETS["tv_reduction"]
    )

    target_pass = bool(
        content_pass
        and style_pass
        and tv_pass
    )

    record = {

        "reference": reference_filename,

        "reference_role": (
            "calibration"
            if reference_filename
            == CALIBRATION_REFERENCE
            else "new_training_reference"
        ),

        "experiment": experiment_name,

        "content_weight": config["content"],
        "style_weight": config["style"],
        "tv_weight": config["tv"],

        "selected_models": "+".join(
            selected_models
        ),

        "initial_content_loss": (
            initial["content_loss"]
        ),

        "final_content_loss": (
            final["content_loss"]
        ),

        "initial_style_loss": (
            initial["style_loss"]
        ),

        "final_style_loss": (
            final["style_loss"]
        ),

        "initial_tv_loss": (
            initial["tv_loss"]
        ),

        "final_tv_loss": (
            final["tv_loss"]
        ),

        "style_loss_reduction_percent": (
            float(style_reduction)
        ),

        "tv_loss_reduction_percent": (
            float(tv_reduction)
        ),

        "content_preservation_ssim": (
            float(content_ssim)
        ),

        "content_reference_ssim": (
            float(content_reference_ssim)
        ),

        "refined_reference_ssim": (
            float(reference_ssim)
        ),

        "reference_ssim_change": (
            float(
                reference_ssim
                - content_reference_ssim
            )
        ),

        "content_reference_psnr": (
            float(content_reference_psnr)
        ),

        "refined_reference_psnr": (
            float(reference_psnr)
        ),

        "mean_pixel_change": mean_change,

        "mean_change_8bit": (
            mean_change * 255.0
        ),

        "max_pixel_change": max_change,

        "content_target_pass": bool(
            content_pass
        ),

        "style_target_pass": bool(
            style_pass
        ),

        "tv_target_pass": bool(
            tv_pass
        ),

        "all_targets_pass": target_pass,

        "best_step": result["best_step"],

        "closure_evaluations": (
            result["closure_evaluations"]
        ),

        "execution_time_seconds": (
            result["execution_time_seconds"]
        )
    }

    experiment_dir = (
        reference_output
        / experiment_name
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_image(
        refined,
        experiment_dir / "refined.png"
    )

    # Preserve the actual float32 result.
    # PNG is only for visualization.

    np.save(
        experiment_dir / "refined_float32.npy",
        refined
    )

    with open(
        experiment_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            record,
            file,
            indent=4,
            allow_nan=False
        )

    with open(
        experiment_dir / "history.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result["history"],
            file,
            indent=4,
            allow_nan=False
        )

    return record, refined


# ============================================================
# 6. REFERENCE CONTACT SHEET
# ============================================================

def create_contact_sheet(
    reference_filename,
    reference,
    content,
    refined_images,
    records,
    output_path
):

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 8)
    )

    axes = axes.ravel()

    images = [
        reference,
        content
    ] + refined_images

    titles = [
        "Real Training Reference",
        "Aggregated Content"
    ]

    for record in records:

        name = record["experiment"]

        style = record[
            "style_loss_reduction_percent"
        ]

        ssim = record[
            "content_preservation_ssim"
        ]

        titles.append(
            f"{name}\n"
            f"Style reduction: {style:.2f}%\n"
            f"Content SSIM: {ssim:.4f}"
        )

    for ax, image, title in zip(
        axes,
        images,
        titles
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        ax.set_title(
            title,
            fontsize=10
        )

        ax.axis("off")

    for ax in axes[len(images):]:
        ax.axis("off")

    fig.suptitle(
        f"Reference: {reference_filename}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 7. STATISTICAL ANALYSIS
# ============================================================

def summarize_results(df):

    rows = []

    for name, group in df.groupby(
        "experiment",
        sort=False
    ):

        row = {
            "experiment": name,
            "reference_count": len(group)
        }

        metrics = [

            "style_loss_reduction_percent",

            "tv_loss_reduction_percent",

            "content_preservation_ssim",

            "refined_reference_ssim",

            "reference_ssim_change",

            "refined_reference_psnr",

            "mean_change_8bit"
        ]

        for metric in metrics:

            values = group[metric]

            row[f"{metric}_mean"] = (
                float(values.mean())
            )

            row[f"{metric}_std"] = (
                float(values.std(ddof=1))
            )

            row[f"{metric}_min"] = (
                float(values.min())
            )

            row[f"{metric}_max"] = (
                float(values.max())
            )

        row["target_pass_count"] = int(
            group["all_targets_pass"].sum()
        )

        row["target_pass_rate_percent"] = (
            float(
                group["all_targets_pass"].mean()
                * 100.0
            )
        )

        rows.append(row)

    return pd.DataFrame(rows)


def mark_pareto_optimal(summary):

    objectives = [

        "style_loss_reduction_percent_mean",

        "tv_loss_reduction_percent_mean",

        "content_preservation_ssim_mean"
    ]

    values = summary[
        objectives
    ].to_numpy()

    flags = []

    for i, candidate in enumerate(values):

        dominated = False

        for j, competitor in enumerate(values):

            if i == j:
                continue

            if (
                np.all(competitor >= candidate)
                and np.any(competitor > candidate)
            ):

                dominated = True
                break

        flags.append(not dominated)

    summary = summary.copy()

    summary["pareto_optimal"] = flags

    return summary


# ============================================================
# 8. PAIRED BASELINE COMPARISON
# ============================================================

def compare_with_baseline(df):

    baseline = df[
        df["experiment"] == "E0_baseline"
    ].set_index("reference")

    rows = []

    metrics = [

        "style_loss_reduction_percent",

        "tv_loss_reduction_percent",

        "content_preservation_ssim",

        "refined_reference_ssim"
    ]

    for _, record in df.iterrows():

        if record["experiment"] == "E0_baseline":
            continue

        reference = record["reference"]

        base = baseline.loc[reference]

        row = {
            "reference": reference,
            "experiment": record["experiment"]
        }

        for metric in metrics:

            row[f"{metric}_delta"] = float(
                record[metric] - base[metric]
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 9. STATISTICAL VISUALIZATION
# ============================================================

def create_summary_plot(summary, output_path):

    metrics = [

        (
            "style_loss_reduction_percent",
            "Style Loss Reduction (%)"
        ),

        (
            "tv_loss_reduction_percent",
            "TV Loss Reduction (%)"
        ),

        (
            "content_preservation_ssim",
            "Content Preservation SSIM"
        ),

        (
            "refined_reference_ssim",
            "Reference SSIM"
        ),

        (
            "refined_reference_psnr",
            "Reference PSNR (dB)"
        ),

        (
            "mean_change_8bit",
            "Mean Pixel Change (8-bit)"
        )
    ]

    labels = [
        name.split("_")[0]
        for name in summary["experiment"]
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9)
    )

    for ax, (metric, title) in zip(
        axes.ravel(),
        metrics
    ):

        means = summary[f"{metric}_mean"]
        stds = summary[f"{metric}_std"]

        ax.bar(
            labels,
            means,
            yerr=stds,
            capsize=5
        )

        ax.set_title(title)

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "New Training References: Mean ± SD"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_tradeoff_plot(
    summary,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for _, row in summary.iterrows():

        x = row[
            "content_preservation_ssim_mean"
        ]

        y = row[
            "style_loss_reduction_percent_mean"
        ]

        xerr = row[
            "content_preservation_ssim_std"
        ]

        yerr = row[
            "style_loss_reduction_percent_std"
        ]

        name = row[
            "experiment"
        ].split("_")[0]

        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="o",
            capsize=4
        )

        ax.annotate(
            name,
            (x, y),
            xytext=(6, 6),
            textcoords="offset points"
        )

    ax.axvline(
        TARGETS["content_ssim"],
        linestyle="--",
        label="Content target"
    )

    ax.axhline(
        TARGETS["style_reduction"],
        linestyle=":",
        label="Style target"
    )

    ax.set_xlabel(
        "Mean Content Preservation SSIM"
    )

    ax.set_ylabel(
        "Mean Style Loss Reduction (%)"
    )

    ax.set_title(
        "Multi-Reference Style–Content Trade-off"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_target_heatmap(df, output_path):

    matrix = df.pivot(
        index="reference",
        columns="experiment",
        values="all_targets_pass"
    )

    matrix = matrix.reindex(
        index=REFERENCE_FILENAMES,
        columns=list(EXPERIMENTS)
    )

    values = matrix.astype(int).to_numpy()

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.imshow(
        values,
        cmap="RdYlGn",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(len(matrix.columns)),
        [
            name.split("_")[0]
            for name in matrix.columns
        ]
    )

    ax.set_yticks(
        range(len(matrix.index)),
        matrix.index
    )

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            ax.text(
                j,
                i,
                "PASS" if values[i, j] else "FAIL",
                ha="center",
                va="center"
            )

    ax.set_title(
        "All Three Exploratory Targets"
    )

    ax.set_xlabel("Configuration")
    ax.set_ylabel("Training Reference")

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():

    start_time = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("MULTI-REFERENCE ROBUSTNESS VALIDATION")
    print("=" * 70)

    print("Class:", CLASS_NAME)
    print("Device:", DEVICE)
    print("References:", len(REFERENCE_FILENAMES))
    print("Configurations:", len(EXPERIMENTS))

    total_experiments = (
        len(REFERENCE_FILENAMES)
        * len(EXPERIMENTS)
    )

    print("Total experiments:", total_experiments)

    print("\nREFERENCE VERIFICATION")

    patient_ids = verify_references()

    print("\nGAN IMAGE VERIFICATION")

    generated_images = []

    for name in MODEL_NAMES:

        image = load_image(
            GENERATED_DIR / f"{name}.png"
        )

        generated_images.append(image)

        print(
            f"[PASS] {name} | "
            f"Shape: {image.shape}"
        )

    # Initialize one frozen VGG-based engine
    # for each weight configuration.

    engines = {}

    print("\nINITIALIZING NST ENGINES")

    for name, config in EXPERIMENTS.items():

        engine = NeuralStyleTransferEngine(
            device=DEVICE,
            content_weight=config["content"],
            style_weight=config["style"],
            tv_weight=config["tv"],
            learning_rate=1.0,
            max_iter=MAX_ITER,
            history_size=HISTORY_SIZE
        )

        assert all(
            not parameter.requires_grad
            for parameter
            in engine.extractor.parameters()
        )

        engines[name] = engine

        print(f"[PASS] {name}")

    all_records = []
    aggregation_records = []

    completed = 0

    for reference_filename in REFERENCE_FILENAMES:

        print("\n" + "=" * 70)
        print("REFERENCE:", reference_filename)
        print("=" * 70)

        reference = load_image(
            REFERENCE_DIR / reference_filename
        )

        reference_output = (
            OUTPUT_DIR
            / Path(reference_filename).stem
        )

        reference_output.mkdir(
            parents=True,
            exist_ok=True
        )

        (
            aggregated,
            selected_models,
            ranking
        ) = create_aggregation(
            reference,
            generated_images
        )

        print("Selected models:", selected_models)

        for item in ranking:

            print(
                f"{item['model']:10s} | "
                f"SSIM: {item['ssim']:.6f}"
            )

        aggregation_path = (
            reference_output
            / "aggregated.png"
        )

        save_image(
            aggregated,
            aggregation_path
        )

        np.save(
            reference_output
            / "aggregated_float32.npy",
            aggregated
        )

        # Reload the 8-bit content image to match
        # the previous calibration workflow.

        content = load_image(
            aggregation_path
        )

        aggregation_record = {
            "reference": reference_filename,
            "selected_models": selected_models,
            "ranking": ranking
        }

        aggregation_records.append(
            aggregation_record
        )

        reference_records = []
        refined_images = []

        for name, config in EXPERIMENTS.items():

            print("\n" + "-" * 70)

            print(
                f"Experiment {completed + 1}"
                f"/{total_experiments}: {name}"
            )

            record, refined = run_experiment(
                engine=engines[name],
                reference_filename=reference_filename,
                content=content,
                reference=reference,
                selected_models=selected_models,
                experiment_name=name,
                config=config,
                reference_output=reference_output
            )

            all_records.append(record)
            reference_records.append(record)
            refined_images.append(refined)

            completed += 1

            print(
                "Style reduction:",
                f"{record['style_loss_reduction_percent']:.4f}%"
            )

            print(
                "TV reduction:",
                f"{record['tv_loss_reduction_percent']:.4f}%"
            )

            print(
                "Content SSIM:",
                f"{record['content_preservation_ssim']:.6f}"
            )

            print(
                "Reference SSIM:",
                f"{record['refined_reference_ssim']:.6f}"
            )

            print(
                "All targets:",
                record["all_targets_pass"]
            )

            print(
                "Execution time:",
                f"{record['execution_time_seconds']:.2f}s"
            )

            print("Experiment verification: PASS")

            # Save progress after every experiment.

            pd.DataFrame(
                all_records
            ).to_csv(
                OUTPUT_DIR / "partial_results.csv",
                index=False
            )

        create_contact_sheet(
            reference_filename,
            reference,
            content,
            refined_images,
            reference_records,
            reference_output / "contact_sheet.png"
        )

    # ========================================================
    # 11. FINAL RESULTS
    # ========================================================

    df = pd.DataFrame(all_records)

    assert len(df) == total_experiments

    assert not df.duplicated(
        subset=["reference", "experiment"]
    ).any()

    assert (
        df.groupby("experiment").size()
        == len(REFERENCE_FILENAMES)
    ).all()

    numeric = df.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()

    df.to_csv(
        OUTPUT_DIR / "all_results.csv",
        index=False
    )

    # Report all references separately from the
    # four references not used in earlier tuning.

    new_df = df[
        df["reference"]
        != CALIBRATION_REFERENCE
    ].copy()

    assert len(new_df) == 20

    summary_all = mark_pareto_optimal(
        summarize_results(df)
    )

    summary_new = mark_pareto_optimal(
        summarize_results(new_df)
    )

    summary_all.to_csv(
        OUTPUT_DIR / "summary_all_references.csv",
        index=False
    )

    summary_new.to_csv(
        OUTPUT_DIR / "summary_new_references.csv",
        index=False
    )

    paired = compare_with_baseline(df)

    assert len(paired) == 20

    paired.to_csv(
        OUTPUT_DIR / "paired_baseline_comparison.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "aggregation_records.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            aggregation_records,
            file,
            indent=4
        )

    create_summary_plot(
        summary_new,
        OUTPUT_DIR / "statistical_comparison.png"
    )

    create_tradeoff_plot(
        summary_new,
        OUTPUT_DIR / "style_content_tradeoff.png"
    )

    create_target_heatmap(
        df,
        OUTPUT_DIR / "target_satisfaction_heatmap.png"
    )

    columns = [

        "experiment",

        "style_loss_reduction_percent_mean",

        "tv_loss_reduction_percent_mean",

        "content_preservation_ssim_mean",

        "target_pass_rate_percent",

        "pareto_optimal"
    ]

    print("\n" + "=" * 70)
    print("SUMMARY: ALL FIVE REFERENCES")
    print("=" * 70)

    print(
        summary_all[columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("SUMMARY: FOUR NEW TRAINING REFERENCES")
    print("=" * 70)

    print(
        summary_new[columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("PARETO-OPTIMAL CANDIDATES")
    print("=" * 70)

    print(
        summary_new[
            summary_new["pareto_optimal"]
        ][columns].to_string(index=False)
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    report = {

        "class": CLASS_NAME,

        "reference_count": 5,

        "unique_patient_count": len(
            set(patient_ids.values())
        ),

        "new_reference_count": 4,

        "completed_experiments": completed,

        "calibration_reference": (
            CALIBRATION_REFERENCE
        ),

        "configurations": EXPERIMENTS,

        "targets": TARGETS,

        "optimizer_steps": NUM_STEPS,

        "max_iter": MAX_ITER,

        "history_size": HISTORY_SIZE,

        "execution_time_seconds": elapsed,

        "validation_type": (
            "training_reference_robustness"
        ),

        "validation_patient_overlap": 0,

        "test_patient_overlap": 0,

        "limitations": [

            "Single existing GAN sample per model.",

            "Early-epoch GAN outputs.",

            "Training references only.",

            "Not independent test-set validation.",

            "Exploratory thresholds, not clinical standards."
        ]
    }

    with open(
        OUTPUT_DIR / "experiment_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("FINAL VERIFICATION")
    print("=" * 70)

    print("Reference verification: PASS")
    print("Patient uniqueness: PASS")
    print("Aggregation verification: PASS")
    print("Experiment count: PASS")
    print("Finite metrics: PASS")
    print("Statistical analysis: PASS")
    print("Paired comparison: PASS")
    print("Visualization: PASS")

    print("\nCompleted experiments:", completed)

    print(
        "Total execution time:",
        f"{elapsed:.2f} seconds"
    )

    print("Output directory:", OUTPUT_DIR)

    print(
        "\nALL MULTI-REFERENCE "
        "VALIDATION TESTS PASSED"
    )


if __name__ == "__main__":

    main()
