
import sys
import json
import math
import platform
import py_compile
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone

import cv2
import torch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from aggregation.edge_fusion import (
    configure_reproducible_opencv,
    aggregate_images,
    aggregate_images_with_weights,
)

from pipeline import (
    RefinementConfig,
    AggrGANRefinementPipeline,
)


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "pipeline_completion_verification"
)

EQUIVALENCE_DIR = (
    ROOT
    / "outputs"
    / "baseline_equivalence_test"
    / "glioma"
    / "1879"
)

REQUIRED_FILES = [

    "models/dcgan1.py",
    "models/dcgan2.py",
    "models/wgan.py",

    "aggregation/selector.py",
    "aggregation/edge_fusion.py",

    "style_transfer/vgg19_features.py",
    "style_transfer/content_loss.py",
    "style_transfer/gram_matrix.py",
    "style_transfer/style_loss.py",
    "style_transfer/tv_loss.py",
    "style_transfer/combined_loss.py",
    "style_transfer/lbfgs_optimizer.py",
    "style_transfer/nst_engine.py",

    "pipeline/__init__.py",
    "pipeline/refinement_pipeline.py",

    "scripts/42_test_refinement_pipeline.py",
    "scripts/43_test_real_mri_pipeline.py",
    "scripts/44_verify_baseline_equivalence.py",
    "scripts/45_debug_aggregation_reproducibility.py",
    "scripts/46_debug_nst_reproducibility.py",
    "scripts/47_verify_pipeline_completion.py",
]

RESULTS = []


# ============================================================
# CHECK REGISTRATION
# ============================================================

def check(name, condition):

    passed = bool(condition)

    RESULTS.append({
        "check": name,
        "passed": passed,
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")


# ============================================================
# SOURCE FILE VERIFICATION
# ============================================================

def verify_source_files():

    print("\nSOURCE FILE VERIFICATION")
    print("-" * 65)

    for filename in REQUIRED_FILES:

        path = ROOT / filename

        check(
            f"File exists: {filename}",
            path.is_file()
        )

        if path.is_file():

            try:

                py_compile.compile(
                    str(path),
                    doraise=True
                )

                check(
                    f"Syntax: {filename}",
                    True
                )

            except py_compile.PyCompileError as error:

                print(error)

                check(
                    f"Syntax: {filename}",
                    False
                )


# ============================================================
# DEPENDENCY VERIFICATION
# ============================================================

def verify_dependencies():

    print("\nDEPENDENCY VERIFICATION")
    print("-" * 65)

    import torchvision
    import scipy
    import pandas
    import skimage
    import sklearn
    import PIL
    import h5py
    import matplotlib

    versions = {

        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "scikit_image": skimage.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "h5py": h5py.__version__,
        "matplotlib": matplotlib.__version__,
    }

    for name, version in versions.items():

        print(f"{name:20s}: {version}")

    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True
    )

    print(result.stdout.strip())

    check(
        "Dependency consistency",
        result.returncode == 0
    )

    return versions


# ============================================================
# REPRODUCIBILITY CONFIGURATION
# ============================================================

def configure_environment():

    configure_reproducible_opencv()

    torch.set_num_threads(1)

    torch.use_deterministic_algorithms(True)

    torch.backends.mkldnn.enabled = True

    check(
        "OpenCV single thread",
        cv2.getNumThreads() == 1
    )

    check(
        "OpenCV optimized dispatch disabled",
        not cv2.useOptimized()
    )

    check(
        "PyTorch single thread",
        torch.get_num_threads() == 1
    )

    check(
        "PyTorch deterministic algorithms",
        torch.are_deterministic_algorithms_enabled()
    )

    check(
        "MKLDNN enabled",
        torch.backends.mkldnn.enabled
    )


# ============================================================
# AGGREGATION VERIFICATION
# ============================================================

def verify_aggregation():

    print("\nAGGREGATION VERIFICATION")
    print("-" * 65)

    rng = np.random.default_rng(42)

    image1 = rng.random(
        (128, 128),
        dtype=np.float32
    )

    image2 = rng.random(
        (128, 128),
        dtype=np.float32
    )

    original1 = image1.copy()
    original2 = image2.copy()

    aggregated, w1, w2 = (
        aggregate_images_with_weights(
            image1,
            image2
        )
    )

    check(
        "Aggregation output shape",
        aggregated.shape == (128, 128)
    )

    check(
        "Aggregation float32 output",
        aggregated.dtype == np.float32
    )

    check(
        "Aggregation finite values",
        np.isfinite(aggregated).all()
    )

    check(
        "Aggregation valid pixel range",
        aggregated.min() >= 0
        and aggregated.max() <= 1
    )

    check(
        "Weight normalization",
        np.allclose(
            w1 + w2,
            1.0,
            atol=1e-6,
            rtol=0
        )
    )

    check(
        "Nonnegative weights",
        np.all(w1 >= 0)
        and np.all(w2 >= 0)
    )

    manual = np.clip(
        image1 * w1 + image2 * w2,
        0.0,
        1.0
    ).astype(np.float32)

    check(
        "Returned weights match actual aggregation",
        np.array_equal(aggregated, manual)
    )

    check(
        "Backward-compatible API",
        np.array_equal(
            aggregated,
            aggregate_images(image1, image2)
        )
    )

    exact_count = 0

    for _ in range(20):

        repeated = aggregate_images(
            image1.copy(),
            image2.copy()
        )

        if np.array_equal(
            aggregated,
            repeated
        ):

            exact_count += 1

    check(
        "Repeated aggregation: 20/20",
        exact_count == 20
    )

    check(
        "Original input preservation",
        np.array_equal(image1, original1)
        and np.array_equal(image2, original2)
    )

    pipeline = AggrGANRefinementPipeline(
        RefinementConfig(device="cpu")
    )

    integrated, iw1, iw2 = pipeline.aggregate(
        {
            "model1": image1.copy(),
            "model2": image2.copy(),
        },
        ["model1", "model2"]
    )

    check(
        "Integrated aggregation equivalence",
        np.array_equal(aggregated, integrated)
    )

    check(
        "Integrated first weight equivalence",
        np.array_equal(w1, iw1)
    )

    check(
        "Integrated second weight equivalence",
        np.array_equal(w2, iw2)
    )

    check(
        "Lazy NST initialization",
        pipeline._nst_engine is None
    )


# ============================================================
# EQUIVALENCE ARTIFACT VERIFICATION
# ============================================================

def verify_equivalence_artifacts():

    print("\nEQUIVALENCE ARTIFACT VERIFICATION")
    print("-" * 65)

    required_artifacts = [

        "standalone_refined.npy",
        "integrated_refined.npy",
        "absolute_difference.npy",
        "equivalence_report.json",
    ]

    for filename in required_artifacts:

        check(
            f"Artifact exists: {filename}",
            (EQUIVALENCE_DIR / filename).is_file()
        )

    if not all(
        (EQUIVALENCE_DIR / filename).is_file()
        for filename in required_artifacts
    ):

        return

    standalone = np.load(
        EQUIVALENCE_DIR
        / "standalone_refined.npy",
        allow_pickle=False
    )

    integrated = np.load(
        EQUIVALENCE_DIR
        / "integrated_refined.npy",
        allow_pickle=False
    )

    difference = np.load(
        EQUIVALENCE_DIR
        / "absolute_difference.npy",
        allow_pickle=False
    )

    check(
        "Saved refined image shape equivalence",
        standalone.shape == integrated.shape
    )

    check(
        "Saved refined image finite values",
        np.isfinite(standalone).all()
        and np.isfinite(integrated).all()
    )

    check(
        "Saved refined images exactly equal",
        np.array_equal(
            standalone,
            integrated
        )
    )

    check(
        "Saved absolute difference is zero",
        np.all(difference == 0)
    )

    with open(
        EQUIVALENCE_DIR / "equivalence_report.json",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    check(
        "Equivalence report is valid JSON object",
        isinstance(report, dict)
        and len(report) > 0
    )

    print(
        "Maximum saved refined difference:",
        float(
            np.max(
                np.abs(
                    standalone - integrated
                )
            )
        )
    )


# ============================================================
# CONFIGURATION VERIFICATION
# ============================================================

def verify_pipeline_config():

    print("\nPIPELINE CONFIGURATION VERIFICATION")
    print("-" * 65)

    config = RefinementConfig(
        device="cpu"
    )

    check(
        "Default selection metric",
        config.selection_metric == "ssim"
    )

    check(
        "Provisional content weight",
        math.isclose(
            config.content_weight,
            0.125
        )
    )

    check(
        "Provisional style weight",
        math.isclose(
            config.style_weight,
            100.0
        )
    )

    check(
        "Provisional TV weight",
        math.isclose(
            config.tv_weight,
            10.0
        )
    )

    check(
        "Default optimization steps",
        config.num_steps == 20
    )

    check(
        "Default L-BFGS maximum iterations",
        config.max_iter == 5
    )

    return {

        "selection_metric": config.selection_metric,
        "content_weight": config.content_weight,
        "style_weight": config.style_weight,
        "tv_weight": config.tv_weight,
        "num_steps": config.num_steps,
        "max_iter": config.max_iter,
        "configuration_status": "provisional",
    }


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("AGGRGAN PIPELINE COMPLETION VERIFICATION")
    print("=" * 65)

    verify_source_files()

    versions = verify_dependencies()

    configure_environment()

    verify_aggregation()

    verify_equivalence_artifacts()

    config = verify_pipeline_config()

    passed = sum(
        item["passed"]
        for item in RESULTS
    )

    failed = len(RESULTS) - passed

    report = {

        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "stage": "36.8.6",

        "total_checks": len(RESULTS),

        "passed_checks": passed,

        "failed_checks": failed,

        "status": (
            "PASS"
            if failed == 0
            else "FAIL"
        ),

        "dependency_versions": versions,

        "pipeline_configuration": config,

        "checks": RESULTS,

        "research_use_only": True,

        "limitations": [

            "Loss weights are provisional.",

            "Equivalence does not establish clinical validity.",

            "Full GAN training remains incomplete.",

            "Multi-class and multi-seed validation remains pending.",

            "Reproducibility is environment-specific.",

            "Saved artifact verification does not rerun NST.",
        ],

        "next_stage": (
            "Advanced Adaptive Multi-Image Aggregation"
        ),

        "execution_time_seconds": (
            time.perf_counter() - start
        ),
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        OUTPUT_DIR
        / "completion_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)
    print("FINAL COMPLETION SUMMARY")
    print("=" * 65)

    print("Total checks:", len(RESULTS))
    print("Passed checks:", passed)
    print("Failed checks:", failed)

    print(
        "Execution time:",
        f"{report['execution_time_seconds']:.2f}s"
    )

    print("Report:", report_path)

    if failed:

        print("PIPELINE COMPLETION VERIFICATION FAILED")

        sys.exit(1)

    print("ALL PIPELINE COMPLETION CHECKS PASSED")

    print("BASELINE REFINEMENT PIPELINE VERIFIED")

    print("=" * 65)


if __name__ == "__main__":

    main()
