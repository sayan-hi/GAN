
import sys
import gc
import time
import random
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from aggregation.edge_fusion import aggregate_images

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

DEVICE = "cpu"

CLASS_NAME = "glioma"

REFERENCE_FILENAME = "1879.png"

CONTENT_WEIGHT = 0.125
STYLE_WEIGHT = 100.0
TV_WEIGHT = 10.0

LEARNING_RATE = 1.0
MAX_ITER = 5
HISTORY_SIZE = 20

NUM_STEPS = 20

GENERATED_DIR = (
    ROOT
    / "outputs"
    / "aggregation_inputs"
    / CLASS_NAME
)

REFERENCE_PATH = (
    ROOT
    / "data"
    / "reference_images"
    / REFERENCE_FILENAME
)


# ============================================================
# RANDOM SEED
# ============================================================

def reset_seed():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)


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


def to_tensor(image):

    return (
        torch.from_numpy(
            image.copy()
        )
        .unsqueeze(0)
        .unsqueeze(0)
        .float()
    )


# ============================================================
# PREPARE FIXED INPUTS
# ============================================================

def prepare_inputs():

    wgan = load_image(
        GENERATED_DIR / "wgan.png"
    )

    dcgan1 = load_image(
        GENERATED_DIR / "dcgan1.png"
    )

    reference = load_image(
        REFERENCE_PATH
    )

    aggregated1 = aggregate_images(
        wgan,
        dcgan1
    )

    aggregated2 = aggregate_images(
        wgan.copy(),
        dcgan1.copy()
    )

    assert np.array_equal(
        aggregated1,
        aggregated2
    ), "Aggregation inputs are not reproducible"

    content = to_tensor(aggregated1)

    style = to_tensor(reference)

    print("[PASS] Bitwise-identical aggregation")

    print("Content shape:", tuple(content.shape))

    print("Style shape:", tuple(style.shape))

    return content, style


# ============================================================
# CREATE NST ENGINE
# ============================================================

def create_engine():

    reset_seed()

    return NeuralStyleTransferEngine(
        device=DEVICE,
        content_weight=CONTENT_WEIGHT,
        style_weight=STYLE_WEIGHT,
        tv_weight=TV_WEIGHT,
        learning_rate=LEARNING_RATE,
        max_iter=MAX_ITER,
        history_size=HISTORY_SIZE
    )


# ============================================================
# RUN NST
# ============================================================

def run_transfer(engine, content, style):

    reset_seed()

    start = time.perf_counter()

    result = engine.transfer(
        content_image=content.clone(),
        style_image=style.clone(),
        num_steps=NUM_STEPS,
        log_every=5,
        verbose=False
    )

    print(
        "Initial loss:",
        result["initial_losses"]["total_loss"]
    )

    print(
        "Final loss:",
        result["final_losses"]["total_loss"]
    )

    print("Best step:", result["best_step"])

    print(
        "Closure evaluations:",
        result["closure_evaluations"]
    )

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    return result


# ============================================================
# COMPARE ARRAYS
# ============================================================

def compare_images(name, first, second):

    first = first.detach().cpu().numpy()

    second = second.detach().cpu().numpy()

    difference = (
        first.astype(np.float64)
        -
        second.astype(np.float64)
    )

    absolute_difference = np.abs(difference)

    exact = np.array_equal(
        first.view(np.uint32),
        second.view(np.uint32)
    )

    print(f"\n{name}")

    print("Bitwise identical:", exact)

    print(
        f"Maximum error: "
        f"{absolute_difference.max():.10e}"
    )

    print(
        f"Mean error: "
        f"{absolute_difference.mean():.10e}"
    )

    print(
        f"RMSE: "
        f"{np.sqrt(np.mean(difference ** 2)):.10e}"
    )

    print(
        "Different pixels:",
        np.count_nonzero(first != second)
    )

    return exact


# ============================================================
# COMPARE OPTIMIZATION HISTORY
# ============================================================

def compare_histories(first, second):

    history1 = first["history"]

    history2 = second["history"]

    if len(history1) != len(history2):

        print("History length mismatch")

        return False

    losses1 = np.array([
        row["total_loss"]
        for row in history1
    ], dtype=np.float64)

    losses2 = np.array([
        row["total_loss"]
        for row in history2
    ], dtype=np.float64)

    differences = np.abs(
        losses1 - losses2
    )

    print(
        "\nMaximum history loss difference:",
        f"{differences.max():.10e}"
    )

    different_steps = np.flatnonzero(
        losses1 != losses2
    )

    if different_steps.size:

        index = different_steps[0]

        print(
            "First different optimization step:",
            history1[index]["step"]
        )

    else:

        print("All total-loss values identical")

    return history1 == history2


# ============================================================
# COMPARE COMPLETE RESULTS
# ============================================================

def compare_results(first, second):

    initial_equal = compare_images(
        "Initial image comparison",
        first["initial_image"],
        second["initial_image"]
    )

    refined_equal = compare_images(
        "Best refined image comparison",
        first["image"],
        second["image"]
    )

    last_equal = compare_images(
        "Last image comparison",
        first["last_image"],
        second["last_image"]
    )

    history_equal = compare_histories(
        first,
        second
    )

    final_loss_difference = abs(
        first["final_losses"]["total_loss"]
        -
        second["final_losses"]["total_loss"]
    )

    print(
        "\nFinal objective difference:",
        f"{final_loss_difference:.10e}"
    )

    return {
        "Initial image": initial_equal,
        "Refined image": refined_equal,
        "Last image": last_equal,
        "Optimization history": history_equal
    }


# ============================================================
# REPRODUCIBILITY EXPERIMENT
# ============================================================

def run_experiment(
    name,
    content,
    style,
    independent_engines,
    deterministic,
    mkldnn_enabled
):

    print("\n" + "=" * 70)

    print(name)

    print("=" * 70)

    torch.use_deterministic_algorithms(
        deterministic
    )

    torch.backends.mkldnn.enabled = (
        mkldnn_enabled
    )

    print(
        "Deterministic algorithms:",
        torch.are_deterministic_algorithms_enabled()
    )

    print(
        "MKLDNN:",
        torch.backends.mkldnn.enabled
    )

    print(
        "Independent engines:",
        independent_engines
    )

    original_content = content.clone()

    original_style = style.clone()

    engine = create_engine()

    print("\nRUN A")

    first = run_transfer(
        engine,
        content,
        style
    )

    if independent_engines:

        del engine

        gc.collect()

        engine = create_engine()

    print("\nRUN B")

    second = run_transfer(
        engine,
        content,
        style
    )

    assert torch.equal(
        content,
        original_content
    )

    assert torch.equal(
        style,
        original_style
    )

    print("\n[PASS] Original inputs preserved")

    results = compare_results(
        first,
        second
    )

    del engine

    gc.collect()

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print("NST NUMERICAL REPRODUCIBILITY DIAGNOSIS")

    print("=" * 70)

    original_cv_threads = cv2.getNumThreads()

    original_cv_optimized = cv2.useOptimized()

    original_torch_threads = torch.get_num_threads()

    original_deterministic = (
        torch.are_deterministic_algorithms_enabled()
    )

    original_warn_only = (
        torch.is_deterministic_algorithms_warn_only_enabled()
    )

    original_mkldnn = torch.backends.mkldnn.enabled

    summary = {}

    try:

        reset_seed()

        cv2.setNumThreads(1)

        cv2.setUseOptimized(False)

        torch.set_num_threads(1)

        content, style = prepare_inputs()

        experiments = [

            (
                "R1: SAME ENGINE",
                False,
                False,
                original_mkldnn
            ),

            (
                "R2: INDEPENDENT ENGINES",
                True,
                False,
                original_mkldnn
            ),

            (
                "R3: DETERMINISTIC EXECUTION",
                True,
                True,
                original_mkldnn
            ),

            (
                "R4: DETERMINISTIC WITHOUT MKLDNN",
                True,
                True,
                False
            )
        ]

        for (
            name,
            independent,
            deterministic,
            mkldnn
        ) in experiments:

            summary[name] = run_experiment(
                name,
                content,
                style,
                independent,
                deterministic,
                mkldnn
            )

    finally:

        cv2.setNumThreads(
            original_cv_threads
        )

        cv2.setUseOptimized(
            original_cv_optimized
        )

        torch.set_num_threads(
            original_torch_threads
        )

        torch.use_deterministic_algorithms(
            original_deterministic,
            warn_only=original_warn_only
        )

        torch.backends.mkldnn.enabled = (
            original_mkldnn
        )

    print("\n" + "=" * 70)

    print("FINAL NST REPRODUCIBILITY SUMMARY")

    print("=" * 70)

    for name, results in summary.items():

        print(f"\n{name}")

        print("-" * 70)

        for test, passed in results.items():

            status = (
                "EXACT"
                if passed
                else "DIFFERENT"
            )

            print(f"{test:30s}: {status}")

    print("\n" + "=" * 70)

    print("NST DIAGNOSTIC EXPERIMENT COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    main()
