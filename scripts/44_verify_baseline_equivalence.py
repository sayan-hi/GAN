
"""
Baseline equivalence verification.

Compares standalone AggrGAN refinement
with the integrated refinement pipeline.

Both implementations use identical inputs,
loss weights and Float32 precision.

Research use only.
"""

from pathlib import Path
from time import perf_counter

import sys
import json

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
    rank_generated_images,
)

from aggregation.edge_fusion import (
    aggregate_images,
    calculate_edge_weights,
)

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine,
)

from pipeline import (
    RefinementConfig,
    AggrGANRefinementPipeline,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

CLASS_NAME = "glioma"
REFERENCE_FILENAME = "1879.png"

MODEL_NAMES = [
    "dcgan1",
    "dcgan2",
    "wgan",
]

DEVICE = "cpu"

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
    / "outputs/baseline_equivalence_test"
    / CLASS_NAME
    / Path(REFERENCE_FILENAME).stem
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

from aggregation.edge_fusion import configure_reproducible_opencv

configure_reproducible_opencv()

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.mkldnn.enabled = True
torch.manual_seed(42)

CONFIG = RefinementConfig(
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

TEST_RESULTS = []
COMPARISONS = {}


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
                f"Expected grayscale: {path}"
            )

        array = (
            np.asarray(
                image,
                dtype=np.float32,
            ) / 255.0
        )

    assert array.shape == (128, 128)
    assert np.isfinite(array).all()
    assert array.min() >= 0
    assert array.max() <= 1

    return array


def to_tensor(image):

    return (
        torch.from_numpy(image.copy())
        .unsqueeze(0)
        .unsqueeze(0)
        .float()
    )


def to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .numpy()[0, 0]
        .astype(np.float32)
    )


def compare_arrays(
    name,
    first,
    second,
    atol=1e-6,
    rtol=1e-5,
):

    first = np.asarray(first)
    second = np.asarray(second)

    assert first.shape == second.shape

    difference = np.abs(first - second)

    max_error = float(difference.max())
    mean_error = float(difference.mean())

    rmse = float(
        np.sqrt(
            np.mean(
                difference.astype(np.float64) ** 2
            )
        )
    )

    print(f"\n{name}")
    print(f"Maximum error: {max_error:.10e}")
    print(f"Mean error   : {mean_error:.10e}")
    print(f"RMSE         : {rmse:.10e}")

    np.testing.assert_allclose(
        first,
        second,
        atol=atol,
        rtol=rtol,
        err_msg=name,
    )

    COMPARISONS[name] = {
        "maximum_absolute_error": max_error,
        "mean_absolute_error": mean_error,
        "rmse": rmse,
        "atol": atol,
        "rtol": rtol,
        "passed": True,
    }

    passed(name)


# ============================================================
# 3. INPUT LOADING
# ============================================================

def load_inputs():

    section("INPUT LOADING")

    reference = load_image(
        REFERENCE_PATH
    )

    generated = {
        name: load_image(
            GENERATED_DIR / f"{name}.png"
        )
        for name in MODEL_NAMES
    }

    passed("Reference image loading")
    passed("Generated image loading")

    print("Reference:", REFERENCE_FILENAME)
    print("Class:", CLASS_NAME)
    print("Image shape:", reference.shape)

    return generated, reference


# ============================================================
# 4. STANDALONE IMPLEMENTATION
# ============================================================

def run_standalone(
    generated,
    reference,
):

    section("STANDALONE IMPLEMENTATION")

    names = list(generated.keys())

    images = [
        generated[name]
        for name in names
    ]

    ranked = rank_generated_images(
        reference,
        images,
        metric=CONFIG.selection_metric,
    )

    selected = [
        names[index]
        for index, score in ranked[:2]
    ]

    print("Selected models:", selected)

    image1 = generated[selected[0]]
    image2 = generated[selected[1]]

    weight1, weight2 = (
        calculate_edge_weights(
            image1,
            image2,
        )
    )

    aggregated = aggregate_images(
        image1,
        image2,
    )

    engine = NeuralStyleTransferEngine(
        device=DEVICE,
        content_weight=CONFIG.content_weight,
        style_weight=CONFIG.style_weight,
        tv_weight=CONFIG.tv_weight,
        learning_rate=CONFIG.learning_rate,
        max_iter=CONFIG.max_iter,
        history_size=CONFIG.history_size,
    )

    nst_result = engine.transfer(
        content_image=to_tensor(aggregated),
        style_image=to_tensor(reference),
        num_steps=CONFIG.num_steps,
        log_every=CONFIG.log_every,
        verbose=True,
    )

    refined = to_numpy(
        nst_result["image"]
    )

    result = {
        "selected_models": selected,
        "aggregated_image": aggregated,
        "refined_image": refined,
        "aggregation_weights": {
            selected[0]: weight1,
            selected[1]: weight2,
        },
        "initial_losses":
            nst_result["initial_losses"],
        "final_losses":
            nst_result["final_losses"],
        "optimization_history":
            nst_result["history"],
        "best_step":
            nst_result["best_step"],
        "optimizer_steps":
            nst_result["optimizer_steps"],
        "closure_evaluations":
            nst_result["closure_evaluations"],
    }

    passed("Standalone execution")

    return result


# ============================================================
# 5. INTEGRATED IMPLEMENTATION
# ============================================================

def run_integrated(
    generated,
    reference,
):

    section("INTEGRATED IMPLEMENTATION")

    pipeline = AggrGANRefinementPipeline(
        config=CONFIG
    )

    result = pipeline.run(
        generated_images=generated,
        reference_image=reference,
        verbose=True,
    )

    passed("Integrated execution")

    return result


# ============================================================
# 6. SELECTION AND AGGREGATION EQUIVALENCE
# ============================================================

def verify_aggregation(
    standalone,
    integrated,
):

    section("AGGREGATION EQUIVALENCE")

    assert (
        standalone["selected_models"]
        ==
        integrated["selected_models"]
    )

    passed("Selected model equivalence")

    compare_arrays(
        "Aggregated image equivalence",
        standalone["aggregated_image"],
        integrated["aggregated_image"],
    )

    for name in standalone["selected_models"]:

        compare_arrays(
            f"{name} weight equivalence",
            standalone["aggregation_weights"][name],
            integrated["aggregation_weights"][name],
        )


# ============================================================
# 7. STYLE TRANSFER EQUIVALENCE
# ============================================================

def verify_refinement(
    standalone,
    integrated,
):

    section("STYLE TRANSFER EQUIVALENCE")

    compare_arrays(
        "Refined image equivalence",
        standalone["refined_image"],
        integrated["refined_image"],
        atol=1e-5,
        rtol=1e-5,
    )

    loss_names = [
        "total_loss",
        "content_loss",
        "style_loss",
        "tv_loss",
        "weighted_content",
        "weighted_style",
        "weighted_tv",
    ]

    for stage in [
        "initial_losses",
        "final_losses",
    ]:

        for name in loss_names:

            compare_arrays(
                f"{stage}: {name}",
                standalone[stage][name],
                integrated[stage][name],
                atol=1e-6,
                rtol=1e-4,
            )

    first_history = (
        standalone["optimization_history"]
    )

    second_history = (
        integrated["optimization_history"]
    )

    assert len(first_history) == (
        CONFIG.num_steps + 1
    )

    assert len(first_history) == len(
        second_history
    )

    passed("History length equivalence")

    assert [
        row["step"]
        for row in first_history
    ] == [
        row["step"]
        for row in second_history
    ]

    passed("Optimization step equivalence")

    for name in loss_names:

        first = [
            row[name]
            for row in first_history
        ]

        second = [
            row[name]
            for row in second_history
        ]

        compare_arrays(
            f"History: {name}",
            first,
            second,
            atol=1e-6,
            rtol=1e-4,
        )

    assert (
        standalone["best_step"]
        ==
        integrated["best_step"]
    )

    passed("Best step equivalence")

    assert (
        standalone["optimizer_steps"]
        ==
        integrated["optimizer_steps"]
    )

    passed("Optimizer step count equivalence")

    assert (
        standalone["closure_evaluations"]
        ==
        integrated["closure_evaluations"]
    )

    passed("Closure count equivalence")


# ============================================================
# 8. METRIC EQUIVALENCE
# ============================================================

def verify_metrics(
    standalone,
    integrated,
    reference,
):

    section("IMAGE METRIC EQUIVALENCE")

    for name in [
        "aggregated_image",
        "refined_image",
    ]:

        first = standalone[name]
        second = integrated[name]

        compare_arrays(
            f"{name}: reference SSIM",
            calculate_ssim(reference, first),
            calculate_ssim(reference, second),
        )

        compare_arrays(
            f"{name}: reference PSNR",
            calculate_psnr(reference, first),
            calculate_psnr(reference, second),
        )

    compare_arrays(
        "Content preservation SSIM",
        calculate_ssim(
            standalone["aggregated_image"],
            standalone["refined_image"],
        ),
        calculate_ssim(
            integrated["aggregated_image"],
            integrated["refined_image"],
        ),
    )

    compare_arrays(
        "Content preservation PSNR",
        calculate_psnr(
            standalone["aggregated_image"],
            standalone["refined_image"],
        ),
        calculate_psnr(
            integrated["aggregated_image"],
            integrated["refined_image"],
        ),
    )


# ============================================================
# 9. REPORT EXPORT
# ============================================================

def export_results(
    standalone,
    integrated,
    elapsed,
):

    section("REPORT EXPORT")

    first = standalone["refined_image"]
    second = integrated["refined_image"]

    difference = np.abs(first - second)

    np.save(
        OUTPUT_DIR / "standalone_refined.npy",
        first,
    )

    np.save(
        OUTPUT_DIR / "integrated_refined.npy",
        second,
    )

    np.save(
        OUTPUT_DIR / "absolute_difference.npy",
        difference,
    )

    report = {
        "class_name": CLASS_NAME,
        "reference": REFERENCE_FILENAME,
        "device": DEVICE,
        "precision": "float32",
        "configuration": {
            "selection_metric":
                CONFIG.selection_metric,
            "content_weight":
                CONFIG.content_weight,
            "style_weight":
                CONFIG.style_weight,
            "tv_weight":
                CONFIG.tv_weight,
            "num_steps":
                CONFIG.num_steps,
            "max_iter":
                CONFIG.max_iter,
        },
        "selected_models":
            integrated["selected_models"],
        "maximum_refined_difference":
            float(difference.max()),
        "mean_refined_difference":
            float(difference.mean()),
        "comparisons": COMPARISONS,
        "passed_checks": len(TEST_RESULTS),
        "failed_checks": 0,
        "execution_time_seconds": elapsed,
        "research_use_only": True,
    }

    with open(
        OUTPUT_DIR / "equivalence_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("Report exported successfully")


# ============================================================
# 10. MAIN
# ============================================================

def main():

    start = perf_counter()

    section(
        "AGGRGAN BASELINE EQUIVALENCE VERIFICATION"
    )

    generated, reference = load_inputs()

    original_generated = {
        name: image.copy()
        for name, image in generated.items()
    }

    original_reference = reference.copy()

    standalone = run_standalone(
        generated,
        reference,
    )

    integrated = run_integrated(
        generated,
        reference,
    )

    verify_aggregation(
        standalone,
        integrated,
    )

    verify_refinement(
        standalone,
        integrated,
    )

    verify_metrics(
        standalone,
        integrated,
        reference,
    )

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

    elapsed = perf_counter() - start

    export_results(
        standalone,
        integrated,
        elapsed,
    )

    section("FINAL EQUIVALENCE SUMMARY")

    difference = np.abs(
        standalone["refined_image"]
        -
        integrated["refined_image"]
    )

    print(
        "Selected models:",
        integrated["selected_models"],
    )

    print(
        "Maximum refined difference:",
        float(difference.max()),
    )

    print(
        "Mean refined difference:",
        float(difference.mean()),
    )

    print("Passed checks:", len(TEST_RESULTS))
    print("Failed checks: 0")

    print(
        "Execution time:",
        f"{elapsed:.2f} seconds",
    )

    print("Output directory:", OUTPUT_DIR)

    print(
        "\nALL BASELINE EQUIVALENCE TESTS PASSED"
    )


if __name__ == "__main__":

    main()
