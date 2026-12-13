
"""
Real MRI integration test for the AggrGAN
refinement pipeline.

Uses actual GAN-generated images and a verified
training-split MRI reference.

Research use only.
"""

from pathlib import Path
from time import perf_counter

import sys
import json

import numpy as np
import pandas as pd
import torch

from PIL import Image

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from pipeline import (
    RefinementConfig,
    AggrGANRefinementPipeline,
)

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
)

from aggregation.edge_fusion import (
    aggregate_images,
)


CLASS_NAME = "glioma"

REFERENCE_FILENAME = "1879.png"

MODEL_NAMES = [
    "dcgan1",
    "dcgan2",
    "wgan",
]

DEVICE = "cpu"

IMAGE_SIZE = 128

REFERENCE_PATH = (
    ROOT
    / "data"
    / "reference_images"
    / REFERENCE_FILENAME
)

GENERATED_DIR = (
    ROOT
    / "outputs"
    / "aggregation_inputs"
    / CLASS_NAME
)

SPLIT_DIR = (
    ROOT
    / "data"
    / "splits"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "real_mri_pipeline_test"
    / CLASS_NAME
    / Path(REFERENCE_FILENAME).stem
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

torch.set_num_threads(2)
torch.manual_seed(42)

TEST_RESULTS = []


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def passed(name):

    TEST_RESULTS.append(name)

    print(f"[PASS] {name}")


def load_image(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        if image.mode != "L":

            raise ValueError(
                f"Expected grayscale image: {path}"
            )

        array = (
            np.asarray(
                image,
                dtype=np.float32,
            )
            / 255.0
        )

    assert array.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    assert np.isfinite(array).all()

    assert array.min() >= 0
    assert array.max() <= 1

    return array


def save_image(image, path):

    array = np.rint(
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    Image.fromarray(array).save(path)


def verify_image(image):

    assert isinstance(image, np.ndarray)

    assert image.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    assert image.dtype == np.float32

    assert np.isfinite(image).all()

    assert image.min() >= 0
    assert image.max() <= 1


def json_safe(value):

    if isinstance(value, dict):

        return {
            key: json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if np.isnan(value):

            raise ValueError(
                "Unexpected NaN"
            )

        if np.isposinf(value):

            return "Infinity"

        if np.isneginf(value):

            raise ValueError(
                "Unexpected negative infinity"
            )

    return value


# ============================================================
# 3. TRAINING REFERENCE VERIFICATION
# ============================================================

def verify_reference():

    section("TRAINING REFERENCE VERIFICATION")

    train = pd.read_csv(
        SPLIT_DIR / "train.csv",
        dtype={"pid": str},
    )

    val = pd.read_csv(
        SPLIT_DIR / "val.csv",
        dtype={"pid": str},
    )

    test = pd.read_csv(
        SPLIT_DIR / "test.csv",
        dtype={"pid": str},
    )

    mat_filename = (
        Path(REFERENCE_FILENAME).stem
        + ".mat"
    )

    matched = train[
        train["file"] == mat_filename
    ]

    assert len(matched) == 1

    row = matched.iloc[0]

    assert row["class_name"] == CLASS_NAME

    assert row["split"] == "train"

    pid = str(row["pid"])

    assert pid not in set(val["pid"])

    assert pid not in set(test["pid"])

    assert mat_filename not in set(
        val["file"]
    )

    assert mat_filename not in set(
        test["file"]
    )

    passed("Reference belongs to training split")

    passed("Reference class verification")

    passed("No validation patient overlap")

    passed("No test patient overlap")

    print("Reference:", REFERENCE_FILENAME)

    print("Class:", CLASS_NAME)

    print("Split: train")

    return {
        "filename": REFERENCE_FILENAME,
        "class_name": CLASS_NAME,
        "split": "train",
        "validation_overlap": False,
        "test_overlap": False,
    }


# ============================================================
# 4. LOAD REAL AND GENERATED IMAGES
# ============================================================

def load_inputs():

    section("MRI INPUT LOADING")

    reference = load_image(
        REFERENCE_PATH
    )

    verify_image(reference)

    passed("Real reference image validity")

    generated = {}

    for name in MODEL_NAMES:

        path = (
            GENERATED_DIR
            / f"{name}.png"
        )

        image = load_image(path)

        verify_image(image)

        generated[name] = image

        passed(
            f"{name} generated image validity"
        )

    print("Image shape:", reference.shape)

    print("Generated candidates:", len(generated))

    return generated, reference


# ============================================================
# 5. RUN INTEGRATED PIPELINE
# ============================================================

def run_pipeline(generated, reference):

    section("REAL MRI PIPELINE EXECUTION")

    config = RefinementConfig(
        selection_metric="ssim",
        content_weight=0.125,
        style_weight=100.0,
        tv_weight=10.0,
        learning_rate=1.0,
        max_iter=5,
        history_size=20,
        num_steps=20,
        log_every=5,
        device=DEVICE,
    )

    pipeline = AggrGANRefinementPipeline(
        config=config
    )

    assert pipeline._nst_engine is None

    passed("Lazy engine initialization")

    result = pipeline.run(
        generated_images=generated,
        reference_image=reference,
        verbose=True,
    )

    assert pipeline._nst_engine is not None

    passed("Integrated pipeline execution")

    assert all(
        not parameter.requires_grad
        for parameter
        in pipeline.get_nst_engine()
        .extractor.parameters()
    )

    passed("Frozen VGG-19 verification")

    return pipeline, result


# ============================================================
# 6. NUMERICAL AND FUNCTIONAL VERIFICATION
# ============================================================

def verify_results(
    pipeline,
    result,
    generated,
    reference,
    original_generated,
    original_reference,
):

    section("INTEGRATED OUTPUT VERIFICATION")

    aggregated = result["aggregated_image"]

    refined = result["refined_image"]

    difference = result["absolute_difference"]

    for image in [
        aggregated,
        refined,
        difference,
    ]:

        verify_image(image)

    passed("Output shape, dtype and pixel range")

    for name in generated:

        np.testing.assert_array_equal(
            generated[name],
            original_generated[name],
        )

    np.testing.assert_array_equal(
        reference,
        original_reference,
    )

    passed("Original input preservation")

    expected_ranking = sorted(
        generated,
        key=lambda name: calculate_ssim(
            reference,
            generated[name],
        ),
        reverse=True,
    )

    actual_ranking = [
        item["model"]
        for item in result["ranking"]
    ]

    assert actual_ranking == expected_ranking

    passed("Independent SSIM ranking verification")

    selected = result["selected_models"]

    assert selected == expected_ranking[:2]

    passed("Top-two selection verification")

    expected_aggregation = aggregate_images(
        generated[selected[0]],
        generated[selected[1]],
    )

    np.testing.assert_allclose(
        aggregated,
        expected_aggregation,
        atol=1e-6,
        rtol=0,
    )

    passed("Standalone aggregation equivalence")

    weights = result["aggregation_weights"]

    assert set(weights) == set(selected)

    for weight in weights.values():

        verify_image(weight)

    np.testing.assert_allclose(
        weights[selected[0]]
        + weights[selected[1]],
        1.0,
        atol=1e-6,
        rtol=0,
    )

    passed("Aggregation weight verification")

    manual_fusion = (
        weights[selected[0]]
        * generated[selected[0]]
        +
        weights[selected[1]]
        * generated[selected[1]]
    )

    np.testing.assert_allclose(
        aggregated,
        manual_fusion,
        atol=1e-6,
        rtol=0,
    )

    passed("Manual weighted fusion equivalence")

    np.testing.assert_allclose(
        difference,
        np.abs(refined - aggregated),
        atol=1e-7,
        rtol=0,
    )

    passed("Absolute difference verification")

    initial = result["initial_losses"]

    final = result["final_losses"]

    assert np.isfinite(
        initial["total_loss"]
    )

    assert np.isfinite(
        final["total_loss"]
    )

    assert (
        final["total_loss"]
        <= initial["total_loss"] + 1e-7
    )

    passed("Optimization objective non-increase")

    history = result["optimization_history"]

    assert len(history) == (
        pipeline.config.num_steps + 1
    )

    assert result["optimizer_steps"] == (
        pipeline.config.num_steps
    )

    assert (
        result["closure_evaluations"]
        >= pipeline.config.num_steps
    )

    assert (
        0 <= result["best_step"]
        <= pipeline.config.num_steps
    )

    passed("Optimization history verification")

    assert np.isclose(
        final["total_loss"],
        min(
            item["total_loss"]
            for item in history
        ),
        atol=1e-7,
        rtol=1e-5,
    )

    passed("Best observed objective verification")

    metrics = result["metrics"]

    comparisons = {
        "aggregation_vs_reference": (
            reference,
            aggregated,
        ),
        "refined_vs_reference": (
            reference,
            refined,
        ),
        "content_preservation": (
            aggregated,
            refined,
        ),
    }

    for name, (image1, image2) in comparisons.items():

        assert np.isclose(
            metrics[name]["ssim"],
            calculate_ssim(
                image1,
                image2,
            ),
        )

        assert np.isclose(
            metrics[name]["psnr"],
            calculate_psnr(
                image1,
                image2,
            ),
        )

        passed(
            f"{name} metric verification"
        )

    assert result["research_use_only"] is True

    assert result["reference_used_as_style"] is True

    passed("Pipeline metadata verification")


# ============================================================
# 7. EXPORT IMAGES AND NUMERICAL OUTPUTS
# ============================================================

def export_results(
    result,
    generated,
    reference,
    reference_metadata,
):

    section("RESULT EXPORT")

    aggregated = result["aggregated_image"]

    refined = result["refined_image"]

    difference = result["absolute_difference"]

    save_image(
        aggregated,
        OUTPUT_DIR / "aggregated.png",
    )

    save_image(
        refined,
        OUTPUT_DIR / "refined.png",
    )

    np.save(
        OUTPUT_DIR / "aggregated_float32.npy",
        aggregated,
    )

    np.save(
        OUTPUT_DIR / "refined_float32.npy",
        refined,
    )

    np.save(
        OUTPUT_DIR / "absolute_difference.npy",
        difference,
    )

    for name, weight in (
        result["aggregation_weights"].items()
    ):

        np.save(
            OUTPUT_DIR / f"{name}_weight.npy",
            weight,
        )

    np.testing.assert_array_equal(
        np.load(
            OUTPUT_DIR / "aggregated_float32.npy"
        ),
        aggregated,
    )

    np.testing.assert_array_equal(
        np.load(
            OUTPUT_DIR / "refined_float32.npy"
        ),
        refined,
    )

    passed("Lossless Float32 output round-trip")

    report = {
        "reference": reference_metadata,
        "config": result["config"],
        "device": result["device"],
        "selected_models": result["selected_models"],
        "ranking": result["ranking"],
        "metrics": result["metrics"],
        "initial_losses": result["initial_losses"],
        "final_losses": result["final_losses"],
        "best_step": result["best_step"],
        "optimizer_steps": result["optimizer_steps"],
        "closure_evaluations":
            result["closure_evaluations"],
        "execution_time_seconds":
            result["execution_time_seconds"],
        "nst_execution_time_seconds":
            result["nst_execution_time_seconds"],
        "intermediate_precision": "float32",
        "research_use_only": True,
        "configuration_status":
            "provisional_exploratory",
    }

    with open(
        OUTPUT_DIR / "experiment_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(report),
            file,
            indent=4,
            allow_nan=False,
        )

    with open(
        OUTPUT_DIR / "optimization_history.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(
                result["optimization_history"]
            ),
            file,
            indent=4,
            allow_nan=False,
        )

    passed("Strict JSON export")

    pd.DataFrame(
        result["ranking"]
    ).to_csv(
        OUTPUT_DIR / "gan_ranking.csv",
        index=False,
    )

    pd.DataFrame(
        result["optimization_history"]
    ).to_csv(
        OUTPUT_DIR / "optimization_history.csv",
        index=False,
    )

    passed("CSV export")


# ============================================================
# 8. VISUALIZATION
# ============================================================

def create_visualizations(
    result,
    generated,
    reference,
):

    section("VISUALIZATION EXPORT")

    aggregated = result["aggregated_image"]

    refined = result["refined_image"]

    difference = result["absolute_difference"]

    # --------------------------------------------------------
    # Contact sheet
    # --------------------------------------------------------

    images = {
        "Real Training MRI": reference,
        "DCGAN-1": generated["dcgan1"],
        "DCGAN-2": generated["dcgan2"],
        "WGAN-GP": generated["wgan"],
        "Aggregated MRI": aggregated,
        "Refined MRI": refined,
    }

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 8),
    )

    for ax, (name, image) in zip(
        axes.ravel(),
        images.items(),
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        ax.set_title(name)

        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "contact_sheet.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Refinement comparison
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 4,
        figsize=(16, 4),
    )

    for ax, name, image in zip(
        axes[:3],
        [
            "Aggregated Content",
            "Real MRI Style",
            "Refined MRI",
        ],
        [
            aggregated,
            reference,
            refined,
        ],
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        ax.set_title(name)

        ax.axis("off")

    heatmap = axes[3].imshow(
        difference,
        cmap="hot",
        vmin=0,
        vmax=1,
    )

    axes[3].set_title(
        "Absolute Difference"
    )

    axes[3].axis("off")

    fig.colorbar(
        heatmap,
        ax=axes[3],
        fraction=0.046,
        pad=0.04,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "refinement_comparison.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Aggregation weights
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
    )

    for ax, (name, weight) in zip(
        axes[:2],
        result["aggregation_weights"].items(),
    ):

        weight_plot = ax.imshow(
            weight,
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        ax.set_title(
            f"{name} weight"
        )

        ax.axis("off")

        fig.colorbar(
            weight_plot,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

    axes[2].imshow(
        aggregated,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[2].set_title(
        "Aggregated MRI"
    )

    axes[2].axis("off")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "aggregation_weights.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Optimization loss curves
    # --------------------------------------------------------

    history = result["optimization_history"]

    steps = [
        item["step"]
        for item in history
    ]

    loss_names = [
        "total_loss",
        "content_loss",
        "style_loss",
        "tv_loss",
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
    )

    for ax, name in zip(
        axes.ravel(),
        loss_names,
    ):

        values = [
            item[name]
            for item in history
        ]

        ax.plot(
            steps,
            values,
            marker="o",
        )

        ax.set_title(
            name.replace("_", " ").title()
        )

        ax.set_xlabel(
            "Outer optimization step"
        )

        ax.set_ylabel("Loss")

        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "loss_curves.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Reference similarity comparison
    # --------------------------------------------------------

    comparison_images = {
        **generated,
        "aggregated": aggregated,
        "refined": refined,
    }

    names = list(
        comparison_images.keys()
    )

    ssim_values = [
        calculate_ssim(
            reference,
            image,
        )
        for image
        in comparison_images.values()
    ]

    psnr_values = [
        calculate_psnr(
            reference,
            image,
        )
        for image
        in comparison_images.values()
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
    )

    axes[0].bar(
        names,
        ssim_values,
    )

    axes[0].set_title(
        "Reference SSIM"
    )

    axes[0].set_ylim(-1, 1)

    axes[1].bar(
        names,
        psnr_values,
    )

    axes[1].set_title(
        "Reference PSNR"
    )

    axes[1].set_ylabel("dB")

    for ax in axes:

        ax.tick_params(
            axis="x",
            rotation=30,
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "quality_comparison.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    passed("All visualizations exported")


# ============================================================
# 9. FINAL FILE VERIFICATION
# ============================================================

def verify_files():

    required = [
        "aggregated.png",
        "refined.png",
        "aggregated_float32.npy",
        "refined_float32.npy",
        "absolute_difference.npy",
        "experiment_report.json",
        "optimization_history.json",
        "optimization_history.csv",
        "gan_ranking.csv",
        "contact_sheet.png",
        "refinement_comparison.png",
        "aggregation_weights.png",
        "loss_curves.png",
        "quality_comparison.png",
    ]

    for filename in required:

        path = OUTPUT_DIR / filename

        assert path.is_file(), filename

        assert path.stat().st_size > 0

    passed("Required output file verification")


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():

    start = perf_counter()

    section(
        "AGGRGAN REAL MRI INTEGRATION TEST"
    )

    reference_metadata = verify_reference()

    generated, reference = load_inputs()

    original_generated = {
        name: image.copy()
        for name, image in generated.items()
    }

    original_reference = reference.copy()

    pipeline, result = run_pipeline(
        generated,
        reference,
    )

    verify_results(
        pipeline,
        result,
        generated,
        reference,
        original_generated,
        original_reference,
    )

    export_results(
        result,
        generated,
        reference,
        reference_metadata,
    )

    create_visualizations(
        result,
        generated,
        reference,
    )

    verify_files()

    section("FINAL QUALITY COMPARISON")

    print(
        f"{'Image':15s} "
        f"{'SSIM':>12s} "
        f"{'PSNR (dB)':>12s}"
    )

    print("-" * 45)

    comparison_images = {
        **generated,
        "aggregated":
            result["aggregated_image"],
        "refined":
            result["refined_image"],
    }

    for name, image in comparison_images.items():

        ssim = calculate_ssim(
            reference,
            image,
        )

        psnr = calculate_psnr(
            reference,
            image,
        )

        print(
            f"{name:15s} "
            f"{ssim:12.6f} "
            f"{psnr:12.6f}"
        )

    section("FINAL REFINEMENT METRICS")

    for name, value in result["metrics"].items():

        print(f"{name}: {value}")

    section("EXPLORATORY QUALITY TARGETS")

    metrics = result["metrics"]

    style_target = (
        metrics["style_loss_reduction_percent"]
        is not None
        and
        metrics["style_loss_reduction_percent"]
        >= 20.0
    )

    content_target = (
        metrics["content_preservation"]["ssim"]
        >= 0.95
    )

    tv_target = (
        metrics["tv_loss_reduction_percent"]
        is not None
        and
        metrics["tv_loss_reduction_percent"]
        >= 0.0
    )

    print(
        "Style reduction >= 20%:",
        "MET" if style_target else "NOT MET",
    )

    print(
        "Content SSIM >= 0.95:",
        "MET" if content_target else "NOT MET",
    )

    print(
        "Non-negative TV reduction:",
        "MET" if tv_target else "NOT MET",
    )

    print(
        "All exploratory targets:",
        "MET"
        if all([
            style_target,
            content_target,
            tv_target,
        ])
        else "NOT MET",
    )

    print(
        "Note: Exploratory targets are not "
        "functional assertions or clinical criteria."
    )

    elapsed = perf_counter() - start

    section("FINAL INTEGRATION TEST SUMMARY")

    summary = {
        "passed_checks": len(TEST_RESULTS),
        "failed_checks": 0,
        "tests": TEST_RESULTS,
        "execution_time_seconds": elapsed,
        "exploratory_targets": {
            "style_reduction_at_least_20_percent":
                bool(style_target),
            "content_ssim_at_least_095":
                bool(content_target),
            "non_negative_tv_reduction":
                bool(tv_target),
            "all_targets_met":
                bool(
                    style_target
                    and content_target
                    and tv_target
                ),
        },
    }

    with open(
        OUTPUT_DIR / "test_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    print(
        "Passed checks:",
        len(TEST_RESULTS),
    )

    print("Failed checks: 0")

    print(
        "Execution time:",
        f"{elapsed:.2f} seconds",
    )

    print(
        "Output directory:",
        OUTPUT_DIR,
    )

    print(
        "\nALL REAL MRI INTEGRATION "
        "TESTS PASSED"
    )


if __name__ == "__main__":

    main()
