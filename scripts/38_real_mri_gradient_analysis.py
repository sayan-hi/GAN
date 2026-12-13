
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
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine
)

from style_transfer.lbfgs_optimizer import (
    OptimizableImage
)


torch.manual_seed(42)
torch.set_num_threads(2)


CLASS_NAME = "glioma"

REFERENCE_FILENAME = "1879.png"


CONTENT_PATH = (
    ROOT
    / "outputs/fresh_aggregation_test"
    / "glioma/1879/aggregated_ssim.png"
)

STYLE_PATH = (
    ROOT
    / "data/reference_images/1879.png"
)

REFINED_PATH = (
    ROOT
    / "outputs/real_mri_nst_baseline"
    / "glioma/1879/refined.png"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/real_mri_gradient_analysis"
    / "glioma/1879"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


WEIGHTS = {
    "content": 5.0,
    "style": 100.0,
    "tv": 0.001
}


# Numerical verification tolerances.

RELATIVE_TOLERANCE = 1e-4

ABSOLUTE_TOLERANCE = 2e-6

L2_RELATIVE_TOLERANCE = 1e-5

L2_ABSOLUTE_TOLERANCE = 1e-7


# ==================================================
# 2. IMAGE LOADING
# ==================================================

def load_image(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        image.load()

        assert image.mode == "L", (
            f"Expected grayscale image: {path}"
        )

        array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

    assert array.shape == (128, 128), (
        f"Invalid image shape: {array.shape}"
    )

    assert np.isfinite(array).all()

    assert array.min() >= 0.0

    assert array.max() <= 1.0

    tensor = (
        torch.from_numpy(array)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    return tensor


print("=" * 70)
print("REAL MRI GRADIENT MAGNITUDE ANALYSIS")
print("=" * 70)

print("Class:", CLASS_NAME)

print("Reference:", REFERENCE_FILENAME)


content_image = load_image(
    CONTENT_PATH
)

style_image = load_image(
    STYLE_PATH
)

refined_image = load_image(
    REFINED_PATH
)


print("\nContent shape:", content_image.shape)

print("Style shape  :", style_image.shape)

print("Refined shape:", refined_image.shape)

print("Image loading: PASS")


# Preserve original input tensors.

original_content = content_image.clone()

original_style = style_image.clone()

original_refined = refined_image.clone()


# ==================================================
# 3. INITIALIZE NST ENGINE
# ==================================================

engine = NeuralStyleTransferEngine(
    device="cpu",
    content_weight=WEIGHTS["content"],
    style_weight=WEIGHTS["style"],
    tv_weight=WEIGHTS["tv"]
)

extractor = engine.extractor

criterion = engine.criterion


assert all(
    not parameter.requires_grad
    for parameter in extractor.parameters()
)

print("VGG-19 frozen: PASS")


# ==================================================
# 4. PREPARE FIXED TARGETS
# ==================================================

with torch.no_grad():

    content_features = extractor(
        content_image
    )

    style_features = extractor(
        style_image
    )

    targets = criterion.prepare_targets(
        content_features,
        style_features
    )


print("Fixed targets prepared: PASS")


# ==================================================
# 5. GRADIENT STATISTICS
# ==================================================

def gradient_statistics(gradient):

    gradient = gradient.detach()

    assert torch.isfinite(gradient).all(), (
        "Non-finite gradient detected"
    )

    return {

        "l2_norm": (
            torch.linalg.vector_norm(
                gradient
            ).item()
        ),

        "mean_absolute": (
            gradient.abs().mean().item()
        ),

        "max_absolute": (
            gradient.abs().max().item()
        ),

        "rms": (
            gradient.square()
            .mean()
            .sqrt()
            .item()
        )
    }


# ==================================================
# 6. NUMERICAL GRADIENT VERIFICATION
# ==================================================

def verify_gradient_equality(
    actual,
    expected,
    name
):

    assert actual.shape == expected.shape

    assert torch.isfinite(actual).all()

    assert torch.isfinite(expected).all()

    difference = actual - expected

    max_absolute_error = (
        difference.abs().max().item()
    )

    absolute_l2_error = (
        torch.linalg.vector_norm(
            difference
        ).item()
    )

    reference_norm = max(

        torch.linalg.vector_norm(
            actual
        ).item(),

        torch.linalg.vector_norm(
            expected
        ).item(),

        1e-12
    )

    relative_l2_error = (
        absolute_l2_error
        / reference_norm
    )

    print(f"\n{name}")

    print(
        "Maximum absolute error:",
        f"{max_absolute_error:.10e}"
    )

    print(
        "Absolute L2 error:",
        f"{absolute_l2_error:.10e}"
    )

    print(
        "Relative L2 error:",
        f"{relative_l2_error:.10e}"
    )

    # Element-wise numerical verification.

    torch.testing.assert_close(
        actual,
        expected,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE
    )

    # Global gradient error verification.

    allowed_l2_error = (

        L2_ABSOLUTE_TOLERANCE

        + L2_RELATIVE_TOLERANCE
        * reference_norm
    )

    assert (
        absolute_l2_error
        <= allowed_l2_error
    ), f"{name}: Excessive gradient error"

    print(f"{name}: PASS")

    return {

        "test_name": name,

        "max_absolute_error": (
            max_absolute_error
        ),

        "absolute_l2_error": (
            absolute_l2_error
        ),

        "relative_l2_error": (
            relative_l2_error
        ),

        "allowed_l2_error": (
            allowed_l2_error
        ),

        "passed": True
    }


# ==================================================
# 7. GRADIENT COSINE SIMILARITY
# ==================================================

def calculate_cosine_similarity(
    gradient1,
    gradient2
):

    g1 = (
        gradient1.detach()
        .flatten()
        .double()
    )

    g2 = (
        gradient2.detach()
        .flatten()
        .double()
    )

    denominator = (
        g1.norm() * g2.norm()
    ).item()

    if denominator <= 1e-20:

        return float("nan")

    cosine = (
        torch.dot(g1, g2).item()
        / denominator
    )

    return float(
        np.clip(cosine, -1.0, 1.0)
    )


# ==================================================
# 8. ANALYZE INDIVIDUAL GRADIENTS
# ==================================================

def analyze_gradients(image, stage):

    image_model = OptimizableImage(
        image
    )

    logits = image_model.logits

    current_image = image_model()

    features = extractor(
        current_image
    )

    total_loss, details = criterion(
        current_image,
        features,
        targets,
        return_details=True
    )

    losses = {

        "content": details[
            "content_loss"
        ],

        "style": details[
            "style_loss"
        ],

        "tv": details[
            "tv_loss"
        ]
    }

    rows = []

    cosine_rows = []

    verification_rows = []

    pixel_gradients = {}

    logit_gradients = {}


    print("\n" + "=" * 70)

    print("GRADIENT ANALYSIS:", stage)

    print("=" * 70)


    # ----------------------------------------------
    # Individual loss gradients
    # ----------------------------------------------

    for name, raw_loss in losses.items():

        weighted_loss = (
            WEIGHTS[name] * raw_loss
        )

        pixel_gradient, logit_gradient = (
            torch.autograd.grad(
                weighted_loss,
                [current_image, logits],
                retain_graph=True
            )
        )

        pixel_gradients[name] = (
            pixel_gradient.detach()
        )

        logit_gradients[name] = (
            logit_gradient.detach()
        )

        pixel_stats = gradient_statistics(
            pixel_gradient
        )

        logit_stats = gradient_statistics(
            logit_gradient
        )

        raw_pixel_l2 = (
            pixel_stats["l2_norm"]
            / WEIGHTS[name]
        )

        raw_logit_l2 = (
            logit_stats["l2_norm"]
            / WEIGHTS[name]
        )

        row = {

            "stage": stage,

            "loss_name": name,

            "weight": WEIGHTS[name],

            "raw_loss": raw_loss.item(),

            "weighted_loss": (
                weighted_loss.item()
            ),

            "raw_pixel_l2_norm": (
                raw_pixel_l2
            ),

            "raw_logit_l2_norm": (
                raw_logit_l2
            ),

            **{
                f"pixel_{key}": value

                for key, value
                in pixel_stats.items()
            },

            **{
                f"logit_{key}": value

                for key, value
                in logit_stats.items()
            }
        }

        rows.append(row)

        print(f"\n{name.upper()} LOSS")

        print(
            "Raw loss:",
            f"{raw_loss.item():.10e}"
        )

        print(
            "Weighted loss:",
            f"{weighted_loss.item():.10e}"
        )

        print(
            "Pixel gradient L2:",
            f"{pixel_stats['l2_norm']:.10e}"
        )

        print(
            "Logit gradient L2:",
            f"{logit_stats['l2_norm']:.10e}"
        )

        print(
            "Unweighted pixel gradient L2:",
            f"{raw_pixel_l2:.10e}"
        )

        print(
            "Unweighted logit gradient L2:",
            f"{raw_logit_l2:.10e}"
        )


    # ----------------------------------------------
    # Gradient additivity verification
    # ----------------------------------------------

    total_pixel_gradient, total_logit_gradient = (
        torch.autograd.grad(
            total_loss,
            [current_image, logits]
        )
    )

    summed_pixel_gradient = sum(
        pixel_gradients.values()
    )

    summed_logit_gradient = sum(
        logit_gradients.values()
    )


    pixel_verification = (
        verify_gradient_equality(

            total_pixel_gradient,

            summed_pixel_gradient,

            "Pixel gradient additivity"
        )
    )

    logit_verification = (
        verify_gradient_equality(

            total_logit_gradient,

            summed_logit_gradient,

            "Logit gradient additivity"
        )
    )

    verification_rows.append({

        "stage": stage,

        **pixel_verification
    })

    verification_rows.append({

        "stage": stage,

        **logit_verification
    })

    print("\nGradient additivity: PASS")


    # ----------------------------------------------
    # Sigmoid chain rule verification
    # ----------------------------------------------

    sigmoid_multiplier = (

        current_image.detach()

        * (1.0 - current_image.detach())
    )

    expected_logit_gradient = (

        total_pixel_gradient

        * sigmoid_multiplier
    )

    chain_rule_verification = (
        verify_gradient_equality(

            total_logit_gradient,

            expected_logit_gradient,

            "Sigmoid chain rule"
        )
    )

    verification_rows.append({

        "stage": stage,

        **chain_rule_verification
    })


    # ----------------------------------------------
    # Sigmoid saturation analysis
    # ----------------------------------------------

    near_saturated_mask = (
        sigmoid_multiplier < 0.01
    )

    saturated_pixels = int(
        near_saturated_mask.sum().item()
    )

    total_pixels = (
        current_image.numel()
    )

    saturation_percent = (

        100.0

        * saturated_pixels

        / total_pixels
    )

    saturation_stats = {

        "stage": stage,

        "total_pixels": total_pixels,

        "near_saturated_pixels": (
            saturated_pixels
        ),

        "near_saturated_percent": (
            saturation_percent
        ),

        "mean_sigmoid_multiplier": (
            sigmoid_multiplier.mean().item()
        ),

        "min_sigmoid_multiplier": (
            sigmoid_multiplier.min().item()
        ),

        "max_sigmoid_multiplier": (
            sigmoid_multiplier.max().item()
        )
    }

    print("\nSIGMOID SATURATION")

    print(
        "Mean sigmoid multiplier:",
        saturation_stats[
            "mean_sigmoid_multiplier"
        ]
    )

    print(
        "Near-saturated pixels:",
        saturated_pixels
    )

    print(
        "Total pixels:",
        total_pixels
    )

    print(
        "Near-saturated pixels (%):",
        f"{saturation_percent:.6f}"
    )


    # ----------------------------------------------
    # Gradient direction analysis
    # ----------------------------------------------

    names = list(logit_gradients)

    print("\nGRADIENT COSINE SIMILARITY")

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            name1 = names[i]

            name2 = names[j]

            pixel_cosine = (
                calculate_cosine_similarity(

                    pixel_gradients[name1],

                    pixel_gradients[name2]
                )
            )

            logit_cosine = (
                calculate_cosine_similarity(

                    logit_gradients[name1],

                    logit_gradients[name2]
                )
            )

            cosine_rows.append({

                "stage": stage,

                "loss_1": name1,

                "loss_2": name2,

                "pixel_cosine_similarity": (
                    pixel_cosine
                ),

                "logit_cosine_similarity": (
                    logit_cosine
                )
            })

            print(
                f"{name1} vs {name2} | "
                f"Pixel: {pixel_cosine:.6f} | "
                f"Logit: {logit_cosine:.6f}"
            )


    # ----------------------------------------------
    # Gradient magnitude ratios
    # ----------------------------------------------

    content_norm = (
        logit_gradients["content"]
        .norm()
        .item()
    )

    style_norm = (
        logit_gradients["style"]
        .norm()
        .item()
    )

    tv_norm = (
        logit_gradients["tv"]
        .norm()
        .item()
    )

    ratio_stats = {

        "stage": stage,

        "content_to_style": (
            content_norm / style_norm
            if style_norm > 1e-20
            else float("nan")
        ),

        "style_to_content": (
            style_norm / content_norm
            if content_norm > 1e-20
            else float("nan")
        ),

        "style_to_tv": (
            style_norm / tv_norm
            if tv_norm > 1e-20
            else float("nan")
        ),

        "content_to_tv": (
            content_norm / tv_norm
            if tv_norm > 1e-20
            else float("nan")
        )
    }

    print("\nWEIGHTED LOGIT GRADIENT RATIOS")

    print(
        "Content / Style:",
        f"{ratio_stats['content_to_style']:.6f}"
    )

    print(
        "Style / Content:",
        f"{ratio_stats['style_to_content']:.6f}"
    )

    print(
        "Style / TV:",
        f"{ratio_stats['style_to_tv']:.6f}"
    )

    print(
        "Content / TV:",
        f"{ratio_stats['content_to_tv']:.6f}"
    )

    return (

        rows,

        cosine_rows,

        verification_rows,

        saturation_stats,

        ratio_stats
    )


# ==================================================
# 9. PREPARE OPTIMIZATION STATES
# ==================================================

all_rows = []

all_cosine_rows = []

all_verification_rows = []

all_saturation_rows = []

all_ratio_rows = []


# Controlled random perturbation.

perturbed_image = torch.clamp(

    content_image

    + 0.01 * torch.randn_like(
        content_image
    ),

    0.0,

    1.0
)


stages = {

    "initial_content": content_image,

    "perturbed_content": perturbed_image,

    "saved_baseline_refined": refined_image
}


# ==================================================
# 10. EXECUTE GRADIENT ANALYSIS
# ==================================================

for stage, image in stages.items():

    (
        rows,

        cosine_rows,

        verification_rows,

        saturation_stats,

        ratio_stats

    ) = analyze_gradients(
        image,
        stage
    )

    all_rows.extend(
        rows
    )

    all_cosine_rows.extend(
        cosine_rows
    )

    all_verification_rows.extend(
        verification_rows
    )

    all_saturation_rows.append(
        saturation_stats
    )

    all_ratio_rows.append(
        ratio_stats
    )


# ==================================================
# 11. CREATE RESULT DATAFRAMES
# ==================================================

gradient_df = pd.DataFrame(
    all_rows
)

cosine_df = pd.DataFrame(
    all_cosine_rows
)

verification_df = pd.DataFrame(
    all_verification_rows
)

saturation_df = pd.DataFrame(
    all_saturation_rows
)

ratio_df = pd.DataFrame(
    all_ratio_rows
)


# ==================================================
# 12. SAVE CSV RESULTS
# ==================================================

gradient_df.to_csv(

    OUTPUT_DIR
    / "gradient_statistics.csv",

    index=False
)

cosine_df.to_csv(

    OUTPUT_DIR
    / "gradient_cosine_similarity.csv",

    index=False
)

verification_df.to_csv(

    OUTPUT_DIR
    / "numerical_verification.csv",

    index=False
)

saturation_df.to_csv(

    OUTPUT_DIR
    / "sigmoid_saturation.csv",

    index=False
)

ratio_df.to_csv(

    OUTPUT_DIR
    / "gradient_ratios.csv",

    index=False
)


# ==================================================
# 13. GRADIENT MAGNITUDE VISUALIZATION
# ==================================================

fig, axes = plt.subplots(

    1,

    3,

    figsize=(16, 5)
)


for ax, stage in zip(
    axes,
    stages
):

    subset = gradient_df[
        gradient_df["stage"] == stage
    ]

    x = np.arange(
        len(subset)
    )

    width = 0.35

    pixel_values = np.maximum(

        subset["pixel_l2_norm"]
        .to_numpy(),

        1e-20
    )

    logit_values = np.maximum(

        subset["logit_l2_norm"]
        .to_numpy(),

        1e-20
    )

    ax.bar(

        x - width / 2,

        pixel_values,

        width,

        label="Pixel gradient"
    )

    ax.bar(

        x + width / 2,

        logit_values,

        width,

        label="Logit gradient"
    )

    ax.set_yscale("log")

    ax.set_xticks(x)

    ax.set_xticklabels(
        subset["loss_name"]
    )

    ax.set_title(
        stage.replace("_", " ").title()
    )

    ax.set_ylabel(
        "Weighted Gradient L2 Norm"
    )

    ax.legend()

    ax.grid(

        alpha=0.3,

        axis="y"
    )


# Use identical y-axis limits for fair comparison.

all_gradient_values = np.concatenate([

    gradient_df["pixel_l2_norm"]
    .to_numpy(),

    gradient_df["logit_l2_norm"]
    .to_numpy()
])

positive_values = all_gradient_values[
    all_gradient_values > 0
]

if positive_values.size > 0:

    lower_limit = (
        positive_values.min() / 10.0
    )

    upper_limit = (
        positive_values.max() * 10.0
    )

    for ax in axes:

        ax.set_ylim(
            lower_limit,
            upper_limit
        )


plt.tight_layout()

plt.savefig(

    OUTPUT_DIR
    / "gradient_comparison.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 14. SIGMOID SATURATION VISUALIZATION
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)

stage_labels = [

    stage.replace("_", " ").title()

    for stage in saturation_df["stage"]
]

bars = ax.bar(

    stage_labels,

    saturation_df[
        "near_saturated_percent"
    ]
)

ax.set_ylim(
    0,
    100
)

ax.set_ylabel(
    "Near-Saturated Pixels (%)"
)

ax.set_title(
    "Sigmoid Saturation Across Optimization States"
)

ax.bar_label(

    bars,

    fmt="%.2f%%",

    padding=3
)

ax.grid(

    alpha=0.3,

    axis="y"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR
    / "sigmoid_saturation.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 15. FINAL VERIFICATION
# ==================================================

assert len(gradient_df) == 9

assert len(cosine_df) == 9

assert len(verification_df) == 9

assert len(saturation_df) == 3

assert len(ratio_df) == 3


assert np.isfinite(

    gradient_df["pixel_l2_norm"]

).all()

assert np.isfinite(

    gradient_df["logit_l2_norm"]

).all()

assert np.isfinite(

    gradient_df["raw_pixel_l2_norm"]

).all()

assert np.isfinite(

    gradient_df["raw_logit_l2_norm"]

).all()


assert verification_df[
    "passed"
].all()


# Verify that original inputs remain unchanged.

assert torch.equal(

    content_image,

    original_content
)

assert torch.equal(

    style_image,

    original_style
)

assert torch.equal(

    refined_image,

    original_refined
)


print("\n" + "=" * 70)

print("FINAL VERIFICATION")

print("=" * 70)

print("Gradient records      : PASS")

print("Cosine records        : PASS")

print("Numerical verification: PASS")

print("Saturation records    : PASS")

print("Gradient ratio records: PASS")

print("Finite gradients      : PASS")

print("Original inputs       : PASS")


# ==================================================
# 16. SAVE EXPERIMENT REPORT
# ==================================================

report = {

    "class_name": CLASS_NAME,

    "reference_filename": (
        REFERENCE_FILENAME
    ),

    "reference_split": "train",

    "device": "cpu",

    "image_shape": [1, 1, 128, 128],

    "weights": WEIGHTS,

    "perturbation_std": 0.01,

    "random_seed": 42,

    "stages": list(stages.keys()),

    "numerical_tolerances": {

        "relative_tolerance": (
            RELATIVE_TOLERANCE
        ),

        "absolute_tolerance": (
            ABSOLUTE_TOLERANCE
        ),

        "l2_relative_tolerance": (
            L2_RELATIVE_TOLERANCE
        ),

        "l2_absolute_tolerance": (
            L2_ABSOLUTE_TOLERANCE
        )
    },

    "gradient_records": len(
        gradient_df
    ),

    "cosine_records": len(
        cosine_df
    ),

    "verification_records": len(
        verification_df
    ),

    "saturation_statistics": (
        all_saturation_rows
    ),

    "gradient_ratios": (
        all_ratio_rows
    ),

    "limitations": [

        "Single training reference MRI.",

        "Perturbed content is a diagnostic state, "
        "not an actual optimizer trajectory.",

        "Saved refined image is quantized to 8-bit PNG.",

        "Gradient magnitude does not directly determine "
        "the L-BFGS update magnitude."
    ],

    "verification_passed": True
}


def sanitize_json(value):

    if isinstance(value, dict):

        return {
            key: sanitize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            sanitize_json(item)
            for item in value
        ]

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

    return value


with open(

    OUTPUT_DIR
    / "experiment_report.json",

    "w"

) as file:

    json.dump(

        sanitize_json(report),

        file,

        indent=4,

        allow_nan=False
    )


# ==================================================
# 17. FINAL GRADIENT SUMMARY
# ==================================================

print("\n" + "=" * 70)

print("FINAL GRADIENT SUMMARY")

print("=" * 70)

print(

    gradient_df[

        [

            "stage",

            "loss_name",

            "pixel_l2_norm",

            "logit_l2_norm"
        ]

    ].to_string(index=False)
)


print("\n" + "=" * 70)

print("GRADIENT RATIO SUMMARY")

print("=" * 70)

print(
    ratio_df.to_string(index=False)
)


print("\n" + "=" * 70)

print("SIGMOID SATURATION SUMMARY")

print("=" * 70)

print(

    saturation_df[

        [

            "stage",

            "near_saturated_pixels",

            "near_saturated_percent",

            "mean_sigmoid_multiplier"
        ]

    ].to_string(index=False)
)


print("\n" + "=" * 70)

print("EXPERIMENT COMPLETED")

print("=" * 70)

print("Output directory:", OUTPUT_DIR)

print("\nALL GRADIENT ANALYSIS TESTS PASSED")
