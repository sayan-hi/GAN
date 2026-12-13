
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from aggregation.edge_fusion import (
    sobel_edge_map,
    gaussian_edge_intensity,
    calculate_edge_weights,
    aggregate_images,
)

from pipeline import (
    RefinementConfig,
    AggrGANRefinementPipeline,
)


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAME = "glioma"

GENERATED_DIR = (
    ROOT
    / "outputs"
    / "aggregation_inputs"
    / CLASS_NAME
)

REPETITIONS = 10


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):

    with Image.open(path) as image:

        array = np.asarray(
            image.convert("L"),
            dtype=np.float32
        ) / np.float32(255.0)

    return np.ascontiguousarray(array)


# ============================================================
# NUMERICAL COMPARISON
# ============================================================

def compare_arrays(name, first, second):

    difference = np.abs(
        first.astype(np.float64)
        -
        second.astype(np.float64)
    )

    exact = np.array_equal(first, second)

    print(f"\n{name}")

    print(
        "Bitwise identical:",
        np.array_equal(
            first.view(np.uint32),
            second.view(np.uint32)
        )
    )

    print("Exactly equal:", exact)

    print(
        f"Maximum error: "
        f"{difference.max():.10e}"
    )

    print(
        f"Mean error: "
        f"{difference.mean():.10e}"
    )

    print(
        "Different pixels:",
        np.count_nonzero(first != second)
    )

    return exact


# ============================================================
# REPEATED AGGREGATION
# ============================================================

def test_repeated_aggregation(image1, image2):

    print("\n" + "=" * 65)
    print("TEST 1: REPEATED AGGREGATION")
    print("=" * 65)

    baseline = aggregate_images(
        image1,
        image2
    )

    passed = 0

    for index in range(REPETITIONS):

        result = aggregate_images(
            image1,
            image2
        )

        if np.array_equal(baseline, result):

            passed += 1

        else:

            compare_arrays(
                f"Repetition {index + 1}",
                baseline,
                result
            )

    print(
        f"\nExact repetitions: "
        f"{passed}/{REPETITIONS}"
    )

    return passed == REPETITIONS


# ============================================================
# MEMORY ALLOCATION TEST
# ============================================================

def test_memory_allocation(image1, image2):

    print("\n" + "=" * 65)
    print("TEST 2: MEMORY ALLOCATION")
    print("=" * 65)

    baseline = aggregate_images(
        image1,
        image2
    )

    passed = 0

    for index in range(REPETITIONS):

        copy1 = image1.copy()
        copy2 = image2.copy()

        assert np.array_equal(image1, copy1)
        assert np.array_equal(image2, copy2)

        result = aggregate_images(
            copy1,
            copy2
        )

        if np.array_equal(baseline, result):

            passed += 1

        else:

            compare_arrays(
                f"Independent copies {index + 1}",
                baseline,
                result
            )

    print(
        f"\nExact copy repetitions: "
        f"{passed}/{REPETITIONS}"
    )

    return passed == REPETITIONS


# ============================================================
# INDIVIDUAL OPERATION TEST
# ============================================================

def test_individual_operations(image1, image2):

    print("\n" + "=" * 65)
    print("TEST 3: INDIVIDUAL OPERATIONS")
    print("=" * 65)

    edge1 = sobel_edge_map(image1)

    edge2 = sobel_edge_map(
        image1.copy()
    )

    sobel_equal = compare_arrays(
        "Sobel reproducibility",
        edge1,
        edge2
    )

    gaussian1 = gaussian_edge_intensity(
        edge1
    )

    gaussian2 = gaussian_edge_intensity(
        edge1.copy()
    )

    gaussian_equal = compare_arrays(
        "Gaussian reproducibility",
        gaussian1,
        gaussian2
    )

    w1, w2 = calculate_edge_weights(
        image1,
        image2
    )

    w1_copy, w2_copy = calculate_edge_weights(
        image1.copy(),
        image2.copy()
    )

    weight1_equal = compare_arrays(
        "WGAN weight reproducibility",
        w1,
        w1_copy
    )

    weight2_equal = compare_arrays(
        "DCGAN-1 weight reproducibility",
        w2,
        w2_copy
    )

    return all([
        sobel_equal,
        gaussian_equal,
        weight1_equal,
        weight2_equal,
    ])


# ============================================================
# PIPELINE COMPARISON
# ============================================================

def test_pipeline_aggregation(image1, image2):

    print("\n" + "=" * 65)
    print("TEST 4: STANDALONE VS PIPELINE")
    print("=" * 65)

    pipeline = AggrGANRefinementPipeline(
        RefinementConfig(device="cpu")
    )

    generated = {
        "wgan": image1.copy(),
        "dcgan1": image2.copy(),
    }

    standalone = aggregate_images(
        image1,
        image2
    )

    integrated, weight1, weight2 = (
        pipeline.aggregate(
            generated,
            ["wgan", "dcgan1"]
        )
    )

    manual = np.clip(
        generated["wgan"] * weight1
        +
        generated["dcgan1"] * weight2,
        0.0,
        1.0
    ).astype(np.float32)

    standalone_equal = compare_arrays(
        "Standalone vs integrated",
        standalone,
        integrated
    )

    manual_equal = compare_arrays(
        "Returned weights vs integrated",
        manual,
        integrated
    )

    return standalone_equal and manual_equal


# ============================================================
# RUN ALL TESTS
# ============================================================

def run_tests(image1, image2):

    return {
        "Repeated aggregation":
            test_repeated_aggregation(
                image1,
                image2
            ),

        "Independent memory allocation":
            test_memory_allocation(
                image1,
                image2
            ),

        "Individual operations":
            test_individual_operations(
                image1,
                image2
            ),

        "Pipeline aggregation":
            test_pipeline_aggregation(
                image1,
                image2
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("AGGREGATION NUMERICAL REPRODUCIBILITY")
    print("=" * 65)

    image1 = load_image(
        GENERATED_DIR / "wgan.png"
    )

    image2 = load_image(
        GENERATED_DIR / "dcgan1.png"
    )

    print("Image shape:", image1.shape)
    print("Image dtype:", image1.dtype)

    original_threads = cv2.getNumThreads()
    original_optimized = cv2.useOptimized()

    configurations = [
        (
            "CURRENT ENVIRONMENT",
            original_threads,
            original_optimized
        ),
        (
            "SINGLE THREAD",
            1,
            original_optimized
        ),
        (
            "SINGLE THREAD WITHOUT OPTIMIZED DISPATCH",
            1,
            False
        ),
    ]

    summary = {}

    try:

        for name, threads, optimized in configurations:

            cv2.setNumThreads(threads)
            cv2.setUseOptimized(optimized)

            print("\n" + "#" * 65)
            print(name)
            print("#" * 65)

            print(
                "OpenCV threads:",
                cv2.getNumThreads()
            )

            print(
                "OpenCV optimized:",
                cv2.useOptimized()
            )

            summary[name] = run_tests(
                image1,
                image2
            )

    finally:

        cv2.setNumThreads(original_threads)
        cv2.setUseOptimized(original_optimized)

    print("\n" + "=" * 65)
    print("FINAL REPRODUCIBILITY SUMMARY")
    print("=" * 65)

    for name, results in summary.items():

        print(f"\n{name}")
        print("-" * 65)

        for test_name, passed in results.items():

            status = (
                "EXACT"
                if passed
                else "DIFFERENT"
            )

            print(
                f"{test_name:35s}: {status}"
            )

    print("\n" + "=" * 65)
    print("DIAGNOSTIC EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()
