import numpy as np

from skimage.metrics import (
    structural_similarity,
    peak_signal_noise_ratio,
)


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_images(real_image, generated_image):

    real_image = np.asarray(
        real_image,
        dtype=np.float32
    )

    generated_image = np.asarray(
        generated_image,
        dtype=np.float32
    )

    if real_image.ndim != 2 or generated_image.ndim != 2:
        raise ValueError(
            "Images must be 2D grayscale images."
        )

    if real_image.shape != generated_image.shape:
        raise ValueError(
            "Images must have the same shape."
        )

    if min(real_image.shape) < 7:
        raise ValueError(
            "Image dimensions must be at least 7x7."
        )

    for image in (real_image, generated_image):

        if not np.isfinite(image).all():
            raise ValueError(
                "Images contain NaN or Inf values."
            )

        if image.min() < 0.0 or image.max() > 1.0:
            raise ValueError(
                "Image values must be in [0, 1]."
            )

    return real_image, generated_image


# ============================================================
# STRUCTURAL SIMILARITY INDEX
# ============================================================

def calculate_ssim(real_image, generated_image):

    real_image, generated_image = validate_images(
        real_image,
        generated_image
    )

    score = structural_similarity(
        real_image,
        generated_image,
        data_range=1.0
    )

    return float(score)


# ============================================================
# PEAK SIGNAL-TO-NOISE RATIO
# ============================================================

def calculate_psnr(real_image, generated_image):

    real_image, generated_image = validate_images(
        real_image,
        generated_image
    )

    if np.array_equal(real_image, generated_image):
        return float("inf")

    score = peak_signal_noise_ratio(
        real_image,
        generated_image,
        data_range=1.0
    )

    return float(score)


# ============================================================
# RANK GENERATED IMAGES
# ============================================================

def rank_generated_images(
    real_image,
    generated_images,
    metric="ssim"
):

    metric = metric.lower()

    metric_functions = {
        "ssim": calculate_ssim,
        "psnr": calculate_psnr,
    }

    if metric not in metric_functions:
        raise ValueError(
            "Metric must be 'ssim' or 'psnr'."
        )

    if len(generated_images) == 0:
        raise ValueError(
            "No generated images provided."
        )

    metric_function = metric_functions[metric]

    ranking = []

    for index, generated_image in enumerate(
        generated_images
    ):

        score = metric_function(
            real_image,
            generated_image
        )

        ranking.append(
            (index, score)
        )

    ranking.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return ranking


# ============================================================
# SELECT TOP TWO IMAGES
# ============================================================

def select_top_two(
    real_image,
    generated_images,
    metric="ssim"
):

    if len(generated_images) < 2:
        raise ValueError(
            "At least two generated images are required."
        )

    ranking = rank_generated_images(
        real_image,
        generated_images,
        metric=metric
    )

    return ranking[:2]