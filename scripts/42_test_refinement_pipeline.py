
"""
Comprehensive tests for the AggrGAN
integrated refinement pipeline.

Artificial images are used for controlled
functional and numerical verification.
"""

from pathlib import Path
from dataclasses import asdict

import sys
import json
import time

import numpy as np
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


OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "integrated_refinement_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = "cpu"

IMAGE_SIZE = 64

torch.set_num_threads(2)
torch.manual_seed(42)

rng = np.random.default_rng(42)

TEST_RESULTS = []


# ============================================================
# 2. TEST UTILITIES
# ============================================================

def section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def passed(name):

    TEST_RESULTS.append({
        "test": name,
        "status": "PASS",
    })

    print(f"[PASS] {name}")


def expect_error(name, function, error_type):

    try:

        function()

    except error_type:

        passed(name)

    else:

        raise AssertionError(
            f"{name}: Expected {error_type}"
        )


def verify_image(image, shape):

    assert isinstance(image, np.ndarray)
    assert image.shape == shape
    assert image.dtype == np.float32

    assert np.isfinite(image).all()

    assert image.min() >= 0.0
    assert image.max() <= 1.0


def save_image(image, path):

    array = np.rint(
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    Image.fromarray(array).save(path)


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
            raise ValueError("Unexpected NaN")

        if np.isposinf(value):
            return "Infinity"

        if np.isneginf(value):
            raise ValueError("Unexpected -Infinity")

    return value


# ============================================================
# 3. CREATE CONTROLLED TEST IMAGES
# ============================================================

def create_test_images():

    y, x = np.mgrid[
        -1:1:complex(IMAGE_SIZE),
        -1:1:complex(IMAGE_SIZE)
    ]

    radius = (
        (x / 0.72) ** 2
        + (y / 0.88) ** 2
    )

    brain_mask = radius <= 1.0

    reference = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32,
    )

    reference[brain_mask] = 0.40

    boundary = (
        (radius >= 0.84)
        & (radius <= 1.0)
    )

    reference[boundary] = 0.75

    region = (
        ((x - 0.20) / 0.18) ** 2
        + ((y + 0.10) / 0.22) ** 2
        <= 1.0
    )

    reference[region] = 0.80

    # Three artificial GAN-like candidates.

    image1 = np.clip(
        reference
        + rng.normal(
            0, 0.025, reference.shape
        ),
        0,
        1,
    ).astype(np.float32)

    image2 = np.clip(
        reference
        + rng.normal(
            0, 0.065, reference.shape
        ),
        0,
        1,
    ).astype(np.float32)

    image3 = np.clip(
        reference
        + rng.normal(
            0, 0.20, reference.shape
        ),
        0,
        1,
    ).astype(np.float32)

    texture = (
        0.05
        * np.sin(20 * x)
        * np.cos(18 * y)
    )

    style = np.clip(
        reference + texture * brain_mask,
        0,
        1,
    ).astype(np.float32)

    generated = {
        "dcgan1": image1,
        "dcgan2": image2,
        "wgan": image3,
    }

    return generated, reference, style


# ============================================================
# 4. CONFIGURATION TESTS
# ============================================================

def test_configuration():

    section("TEST 1: CONFIGURATION VALIDATION")

    config = RefinementConfig(
        device=DEVICE,
    )

    assert config.content_weight == 0.125
    assert config.style_weight == 100.0
    assert config.tv_weight == 10.0

    passed("Default configuration")

    expect_error(
        "Invalid selection metric",
        lambda: RefinementConfig(
            selection_metric="invalid"
        ),
        ValueError,
    )

    expect_error(
        "Negative loss weight",
        lambda: RefinementConfig(
            content_weight=-1
        ),
        ValueError,
    )

    expect_error(
        "Non-finite loss weight",
        lambda: RefinementConfig(
            style_weight=float("nan")
        ),
        ValueError,
    )

    expect_error(
        "Infinite loss weight",
        lambda: RefinementConfig(
            tv_weight=float("inf")
        ),
        ValueError,
    )

    expect_error(
        "All-zero loss weights",
        lambda: RefinementConfig(
            content_weight=0,
            style_weight=0,
            tv_weight=0,
        ),
        ValueError,
    )

    expect_error(
        "Invalid learning rate",
        lambda: RefinementConfig(
            learning_rate=0
        ),
        ValueError,
    )

    expect_error(
        "Invalid optimization steps",
        lambda: RefinementConfig(
            num_steps=0
        ),
        ValueError,
    )

    expect_error(
        "Non-integer optimization steps",
        lambda: RefinementConfig(
            num_steps=2.5
        ),
        ValueError,
    )

    expect_error(
        "Boolean optimization steps",
        lambda: RefinementConfig(
            num_steps=True
        ),
        ValueError,
    )

    expect_error(
        "Invalid pipeline configuration type",
        lambda: AggrGANRefinementPipeline(
            config={}
        ),
        TypeError,
    )


# ============================================================
# 5. INPUT VALIDATION TESTS
# ============================================================

def test_input_validation(
    pipeline,
    generated,
    reference,
):

    section("TEST 2: INPUT VALIDATION")

    validated, validated_reference = (
        pipeline.validate_inputs(
            generated,
            reference,
        )
    )

    assert len(validated) == 3

    verify_image(
        validated_reference,
        reference.shape,
    )

    passed("Valid input acceptance")

    assert not np.shares_memory(
        validated_reference,
        reference,
    )

    for name in generated:

        assert not np.shares_memory(
            validated[name],
            generated[name],
        )

    passed("Independent input copies")

    expect_error(
        "Non-mapping GAN input",
        lambda: pipeline.validate_inputs(
            list(generated.values()),
            reference,
        ),
        TypeError,
    )

    expect_error(
        "Insufficient generated images",
        lambda: pipeline.validate_inputs(
            {"dcgan1": generated["dcgan1"]},
            reference,
        ),
        ValueError,
    )

    expect_error(
        "Invalid model name",
        lambda: pipeline.validate_inputs(
            {
                "": reference,
                "model2": reference,
            },
            reference,
        ),
        ValueError,
    )

    expect_error(
        "Non-NumPy image",
        lambda: pipeline.validate_image(
            [[0.5]]
        ),
        TypeError,
    )

    expect_error(
        "Invalid image dimensions",
        lambda: pipeline.validate_image(
            np.zeros(
                (64, 64, 3),
                dtype=np.float32,
            )
        ),
        ValueError,
    )

    expect_error(
        "Image too small",
        lambda: pipeline.validate_image(
            np.zeros(
                (8, 8),
                dtype=np.float32,
            )
        ),
        ValueError,
    )

    expect_error(
        "Integer image dtype",
        lambda: pipeline.validate_image(
            np.zeros(
                (64, 64),
                dtype=np.uint8,
            )
        ),
        TypeError,
    )

    expect_error(
        "NaN image rejection",
        lambda: pipeline.validate_image(
            np.full(
                (64, 64),
                np.nan,
                dtype=np.float32,
            )
        ),
        ValueError,
    )

    expect_error(
        "Infinity image rejection",
        lambda: pipeline.validate_image(
            np.full(
                (64, 64),
                np.inf,
                dtype=np.float32,
            )
        ),
        ValueError,
    )

    expect_error(
        "Negative pixel rejection",
        lambda: pipeline.validate_image(
            np.full(
                (64, 64),
                -0.1,
                dtype=np.float32,
            )
        ),
        ValueError,
    )

    expect_error(
        "Pixel above one rejection",
        lambda: pipeline.validate_image(
            np.full(
                (64, 64),
                1.1,
                dtype=np.float32,
            )
        ),
        ValueError,
    )

    expect_error(
        "Generated image shape mismatch",
        lambda: pipeline.validate_inputs(
            {
                "model1": reference,
                "model2": np.zeros(
                    (32, 32),
                    dtype=np.float32,
                ),
            },
            reference,
        ),
        ValueError,
    )

    expect_error(
        "Style image shape mismatch",
        lambda: pipeline.run(
            generated,
            reference,
            style_image=np.zeros(
                (32, 32),
                dtype=np.float32,
            ),
            verbose=False,
        ),
        ValueError,
    )

    assert pipeline._nst_engine is None

    passed(
        "Invalid inputs do not initialize VGG"
    )


# ============================================================
# 6. IMAGE RANKING TESTS
# ============================================================

def test_ranking(
    pipeline,
    generated,
    reference,
):

    section("TEST 3: GAN IMAGE RANKING")

    ranking = pipeline.rank_images(
        generated,
        reference,
    )

    expected = sorted(
        generated,
        key=lambda name: calculate_ssim(
            reference,
            generated[name],
        ),
        reverse=True,
    )

    actual = [
        item["model"]
        for item in ranking
    ]

    assert actual == expected

    assert len(ranking) == len(generated)

    passed("SSIM ranking correctness")

    for item in ranking:

        print(
            f"{item['model']:10s} | "
            f"SSIM: {item['ssim']:.6f} | "
            f"PSNR: {item['psnr']:.6f}"
        )

    scores = [
        item["selection_score"]
        for item in ranking
    ]

    assert all(
        scores[i] >= scores[i + 1]
        for i in range(len(scores) - 1)
    )

    passed("Descending SSIM order")

    psnr_pipeline = (
        AggrGANRefinementPipeline(
            RefinementConfig(
                selection_metric="psnr",
                device=DEVICE,
            )
        )
    )

    psnr_ranking = psnr_pipeline.rank_images(
        generated,
        reference,
    )

    expected_psnr = sorted(
        generated,
        key=lambda name: calculate_psnr(
            reference,
            generated[name],
        ),
        reverse=True,
    )

    assert [
        item["model"]
        for item in psnr_ranking
    ] == expected_psnr

    passed("PSNR ranking correctness")

    identical_metrics = (
        pipeline.calculate_metrics(
            reference,
            reference,
        )
    )

    assert np.isclose(
        identical_metrics["ssim"],
        1.0,
    )

    assert np.isposinf(
        identical_metrics["psnr"]
    )

    passed("Identical image metric handling")

    assert json_safe(
        identical_metrics
    )["psnr"] == "Infinity"

    passed("Infinity-safe JSON conversion")

    assert psnr_pipeline._nst_engine is None

    passed("Ranking does not load VGG")

    return ranking


# ============================================================
# 7. EDGE AGGREGATION TESTS
# ============================================================

def test_aggregation(
    pipeline,
    generated,
    reference,
    ranking,
):

    section("TEST 4: EDGE AGGREGATION")

    selected = [
        ranking[0]["model"],
        ranking[1]["model"],
    ]

    assert len(set(selected)) == 2

    passed("Top-two model selection")

    aggregated, w1, w2 = pipeline.aggregate(
        generated,
        selected,
    )

    verify_image(
        aggregated,
        reference.shape,
    )

    passed("Aggregated image validity")

    assert w1.shape == reference.shape
    assert w2.shape == reference.shape

    assert np.isfinite(w1).all()
    assert np.isfinite(w2).all()

    assert w1.min() >= 0
    assert w1.max() <= 1

    assert w2.min() >= 0
    assert w2.max() <= 1

    passed("Aggregation weight validity")

    np.testing.assert_allclose(
        w1 + w2,
        1.0,
        atol=1e-6,
        rtol=0,
    )

    passed("Weight sum equals one")

    manual = (
        w1 * generated[selected[0]]
        + w2 * generated[selected[1]]
    )

    np.testing.assert_allclose(
        aggregated,
        manual,
        atol=1e-6,
        rtol=0,
    )

    passed("Manual weighted fusion equivalence")

    direct = aggregate_images(
        generated[selected[0]],
        generated[selected[1]],
    )

    np.testing.assert_allclose(
        aggregated,
        direct,
        atol=1e-6,
        rtol=0,
    )

    passed("Existing aggregation module equivalence")

    reversed_image, _, _ = pipeline.aggregate(
        generated,
        selected[::-1],
    )

    np.testing.assert_allclose(
        aggregated,
        reversed_image,
        atol=1e-6,
        rtol=0,
    )

    passed("Aggregation symmetry")

    print("Selected models:", selected)

    print(
        "Aggregated SSIM:",
        calculate_ssim(
            reference,
            aggregated,
        ),
    )

    return aggregated, selected


# ============================================================
# 8. COMPLETE PIPELINE TEST
# ============================================================

def test_full_pipeline(
    pipeline,
    generated,
    reference,
    expected_aggregation,
    expected_selection,
):

    section("TEST 5: COMPLETE PIPELINE EXECUTION")

    original_generated = {
        name: image.copy()
        for name, image in generated.items()
    }

    original_reference = reference.copy()

    assert pipeline._nst_engine is None

    result = pipeline.run(
        generated_images=generated,
        reference_image=reference,
        verbose=True,
    )

    assert pipeline._nst_engine is not None

    passed("Lazy NST engine initialization")

    engine = pipeline.get_nst_engine()

    assert all(
        not parameter.requires_grad
        for parameter
        in engine.extractor.parameters()
    )

    passed("Frozen VGG-19 parameters")

    assert not engine.extractor.training

    passed("VGG-19 evaluation mode")

    required_keys = {
        "aggregated_image",
        "refined_image",
        "absolute_difference",
        "aggregation_weights",
        "selected_models",
        "ranking",
        "metrics",
        "initial_losses",
        "final_losses",
        "optimization_history",
        "best_step",
        "optimizer_steps",
        "closure_evaluations",
        "execution_time_seconds",
        "nst_execution_time_seconds",
        "config",
        "device",
        "reference_used_as_style",
        "research_use_only",
    }

    assert required_keys.issubset(
        result.keys()
    )

    passed("Structured result completeness")

    assert (
        result["selected_models"]
        == expected_selection
    )

    passed("Integrated selection consistency")

    np.testing.assert_allclose(
        result["aggregated_image"],
        expected_aggregation,
        atol=1e-6,
        rtol=0,
    )

    passed("Integrated aggregation consistency")

    for name in [
        "aggregated_image",
        "refined_image",
        "absolute_difference",
    ]:

        verify_image(
            result[name],
            reference.shape,
        )

    passed("Output shape, dtype and range")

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

    expected_difference = np.abs(
        result["refined_image"]
        - result["aggregated_image"]
    )

    np.testing.assert_allclose(
        result["absolute_difference"],
        expected_difference,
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

    passed("Best objective non-increase")

    history = result["optimization_history"]

    assert len(history) == (
        pipeline.config.num_steps + 1
    )

    assert result["optimizer_steps"] == (
        pipeline.config.num_steps
    )

    assert (
        0
        <= result["best_step"]
        <= pipeline.config.num_steps
    )

    assert (
        result["closure_evaluations"]
        >= pipeline.config.num_steps
    )

    passed("Optimization history consistency")

    history_losses = [
        record["total_loss"]
        for record in history
    ]

    assert np.isclose(
        final["total_loss"],
        min(history_losses),
        atol=1e-7,
        rtol=1e-5,
    )

    passed("Best observed loss verification")

    metrics = result["metrics"]

    expected_ssim = calculate_ssim(
        result["aggregated_image"],
        result["refined_image"],
    )

    assert np.isclose(
        metrics["content_preservation"]["ssim"],
        expected_ssim,
    )

    passed("Content preservation metric")

    expected_reference_ssim = calculate_ssim(
        reference,
        result["refined_image"],
    )

    assert np.isclose(
        metrics["refined_vs_reference"]["ssim"],
        expected_reference_ssim,
    )

    passed("Reference similarity metric")

    assert np.isclose(
        metrics["mean_absolute_pixel_change"],
        expected_difference.mean(),
    )

    passed("Pixel change metric")

    assert result["reference_used_as_style"] is True

    passed("Default style reference handling")

    assert result["research_use_only"] is True

    passed("Research-use metadata")

    assert result["config"] == asdict(
        pipeline.config
    )

    passed("Configuration metadata")

    assert pipeline.get_nst_engine() is engine

    passed("NST engine caching")

    return result


# ============================================================
# 9. SEPARATE STYLE AND ENGINE REUSE
# ============================================================

def test_separate_style(
    pipeline,
    generated,
    reference,
    style,
    first_result,
):

    section("TEST 6: SEPARATE STYLE AND ENGINE REUSE")

    original_style = style.copy()

    original_engine = (
        pipeline.get_nst_engine()
    )

    second_result = pipeline.run(
        generated_images=generated,
        reference_image=reference,
        style_image=style,
        verbose=False,
    )

    assert (
        second_result["reference_used_as_style"]
        is False
    )

    passed("Independent style input")

    np.testing.assert_array_equal(
        style,
        original_style,
    )

    passed("Original style preservation")

    assert (
        pipeline.get_nst_engine()
        is original_engine
    )

    passed("VGG engine reuse across executions")

    assert (
        second_result["selected_models"]
        == first_result["selected_models"]
    )

    passed("Style-independent GAN selection")

    np.testing.assert_allclose(
        second_result["aggregated_image"],
        first_result["aggregated_image"],
        atol=1e-6,
        rtol=0,
    )

    passed("Style-independent aggregation")

    verify_image(
        second_result["refined_image"],
        reference.shape,
    )

    passed("Independent style output validity")

    assert (
        second_result["final_losses"]["total_loss"]
        <=
        second_result["initial_losses"]["total_loss"]
        + 1e-7
    )

    passed("Second optimization objective")

    print(
        "Default style initial loss:",
        first_result["initial_losses"]["style_loss"],
    )

    print(
        "Separate style initial loss:",
        second_result["initial_losses"]["style_loss"],
    )

    return second_result


# ============================================================
# 10. SAVE RESULTS
# ============================================================

def save_results(
    generated,
    reference,
    style,
    result,
    separate_result,
):

    section("TEST 7: RESULT EXPORT")

    images = {
        "reference": reference,
        "separate_style": style,
        **generated,
        "aggregated": result["aggregated_image"],
        "refined": result["refined_image"],
        "refined_separate_style":
            separate_result["refined_image"],
    }

    for name, image in images.items():

        save_image(
            image,
            OUTPUT_DIR / f"{name}.png",
        )

    np.save(
        OUTPUT_DIR / "aggregated_float32.npy",
        result["aggregated_image"],
    )

    np.save(
        OUTPUT_DIR / "refined_float32.npy",
        result["refined_image"],
    )

    np.save(
        OUTPUT_DIR / "refined_separate_style_float32.npy",
        separate_result["refined_image"],
    )

    np.testing.assert_array_equal(
        np.load(
            OUTPUT_DIR / "refined_float32.npy"
        ),
        result["refined_image"],
    )

    passed("Float32 output round-trip")

    report = {
        "config": result["config"],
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
        "separate_style_metrics":
            separate_result["metrics"],
        "research_use_only": True,
        "test_data": "artificial_images",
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

    passed("Strict JSON report export")

    # Contact sheet

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 8),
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

        ax.set_title(
            name.replace("_", " ").title()
        )

        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "contact_sheet.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Aggregation weights

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
    )

    for ax, (name, weight) in zip(
        axes[:2],
        result["aggregation_weights"].items(),
    ):

        ax.imshow(
            weight,
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        ax.set_title(
            f"{name} weight"
        )

        ax.axis("off")

    axes[2].imshow(
        result["aggregated_image"],
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[2].set_title("Aggregated image")
    axes[2].axis("off")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "aggregation_weights.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Optimization history

    history = result["optimization_history"]

    steps = [
        record["step"]
        for record in history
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

    for ax, loss_name in zip(
        axes.ravel(),
        loss_names,
    ):

        values = [
            record[loss_name]
            for record in history
        ]

        ax.plot(
            steps,
            values,
            marker="o",
        )

        ax.set_title(
            loss_name.replace("_", " ").title()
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

    passed("Visualization export")

    required_files = [
        "experiment_report.json",
        "optimization_history.json",
        "contact_sheet.png",
        "aggregation_weights.png",
        "loss_curves.png",
        "aggregated_float32.npy",
        "refined_float32.npy",
        "refined_separate_style_float32.npy",
    ]

    for filename in required_files:

        path = OUTPUT_DIR / filename

        assert path.is_file()
        assert path.stat().st_size > 0

    passed("Generated file verification")


# ============================================================
# 11. MAIN TEST EXECUTION
# ============================================================

def main():

    start = time.perf_counter()

    section(
        "AGGRGAN COMPREHENSIVE PIPELINE TEST"
    )

    generated, reference, style = (
        create_test_images()
    )

    print("Device:", DEVICE)
    print("Image size:", reference.shape)
    print("Generated images:", len(generated))

    test_configuration()

    config = RefinementConfig(
        selection_metric="ssim",
        content_weight=0.125,
        style_weight=100.0,
        tv_weight=10.0,
        num_steps=5,
        max_iter=5,
        history_size=10,
        log_every=1,
        device=DEVICE,
    )

    pipeline = AggrGANRefinementPipeline(
        config=config,
    )

    test_input_validation(
        pipeline,
        generated,
        reference,
    )

    ranking = test_ranking(
        pipeline,
        generated,
        reference,
    )

    aggregated, selected = test_aggregation(
        pipeline,
        generated,
        reference,
        ranking,
    )

    result = test_full_pipeline(
        pipeline,
        generated,
        reference,
        aggregated,
        selected,
    )

    separate_result = test_separate_style(
        pipeline,
        generated,
        reference,
        style,
        result,
    )

    save_results(
        generated,
        reference,
        style,
        result,
        separate_result,
    )

    elapsed = time.perf_counter() - start

    section("FINAL PIPELINE METRICS")

    for name, value in result["metrics"].items():

        print(f"{name}: {value}")

    section("FINAL TEST SUMMARY")

    total = len(TEST_RESULTS)

    passed_count = sum(
        record["status"] == "PASS"
        for record in TEST_RESULTS
    )

    print("Total checks:", total)
    print("Passed checks:", passed_count)
    print("Failed checks:", total - passed_count)

    print(
        "Execution time:",
        f"{elapsed:.2f} seconds",
    )

    print(
        "Output directory:",
        OUTPUT_DIR,
    )

    summary = {
        "total_checks": total,
        "passed_checks": passed_count,
        "failed_checks": total - passed_count,
        "execution_time_seconds": elapsed,
        "tests": TEST_RESULTS,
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
        )

    assert total == passed_count

    print(
        "\nALL COMPREHENSIVE "
        "PIPELINE TESTS PASSED"
    )


if __name__ == "__main__":

    main()
