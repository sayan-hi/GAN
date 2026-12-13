import numpy as np
import cv2


# ============================================================
# REPRODUCIBLE OPENCV CONFIGURATION
# ============================================================

def configure_reproducible_opencv():

    cv2.setNumThreads(1)

    cv2.setUseOptimized(False)


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_image(image):

    image = np.asarray(
        image,
        dtype=np.float32
    )

    if image.ndim != 2:
        raise ValueError(
            "Image must be a 2D grayscale image."
        )

    if image.size == 0:
        raise ValueError(
            "Image cannot be empty."
        )

    if not np.isfinite(image).all():
        raise ValueError(
            "Image contains NaN or Inf values."
        )

    if image.min() < 0.0 or image.max() > 1.0:
        raise ValueError(
            "Image values must be in [0, 1]."
        )

    return image


# ============================================================
# SOBEL EDGE MAP
# ============================================================

def sobel_edge_map(image):

    image = validate_image(image)

    gradient_x = cv2.Sobel(
        image,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        image,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    edge_map = cv2.magnitude(
        gradient_x,
        gradient_y
    )

    max_value = edge_map.max()

    if max_value > 0:

        edge_map = edge_map / max_value

    return edge_map.astype(np.float32)


# ============================================================
# GAUSSIAN EDGE INTENSITY
# ============================================================

def gaussian_edge_intensity(
    edge_map,
    kernel_size=5,
    sigma=1.0
):

    edge_map = validate_image(edge_map)

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be a positive odd integer."
        )

    if sigma <= 0:
        raise ValueError(
            "Sigma must be positive."
        )

    gaussian_map = cv2.GaussianBlur(
        edge_map,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma
    )

    return gaussian_map.astype(np.float32)


# ============================================================
# CALCULATE PIXEL-LEVEL EDGE WEIGHTS
# ============================================================

def calculate_edge_weights(
    image1,
    image2
):

    image1 = validate_image(image1)
    image2 = validate_image(image2)

    if image1.shape != image2.shape:
        raise ValueError(
            "Both images must have the same shape."
        )

    edge1 = sobel_edge_map(image1)
    edge2 = sobel_edge_map(image2)

    g1 = gaussian_edge_intensity(edge1)
    g2 = gaussian_edge_intensity(edge2)

    denominator = g1 + g2

    w1 = np.full_like(
        denominator,
        0.5,
        dtype=np.float32
    )

    w2 = np.full_like(
        denominator,
        0.5,
        dtype=np.float32
    )

    valid_mask = denominator > 1e-8

    np.divide(
        g1,
        denominator,
        out=w1,
        where=valid_mask
    )

    np.divide(
        g2,
        denominator,
        out=w2,
        where=valid_mask
    )

    return w1, w2


# ============================================================
# AGGREGATE TWO IMAGES
# ============================================================


# ============================================================
# AGGREGATE TWO IMAGES WITH WEIGHT MAPS
# ============================================================

def aggregate_images_with_weights(
    image1,
    image2
):

    image1 = validate_image(image1)

    image2 = validate_image(image2)

    if image1.shape != image2.shape:

        raise ValueError(
            "Both images must have the same shape."
        )

    # Calculate edge weights only once.

    w1, w2 = calculate_edge_weights(
        image1,
        image2
    )

    # Use the same weights for aggregation.

    aggregated_image = (
        image1 * w1
        +
        image2 * w2
    )

    aggregated_image = np.clip(
        aggregated_image,
        0.0,
        1.0
    ).astype(np.float32)

    return aggregated_image, w1, w2


# ============================================================
# BACKWARD-COMPATIBLE AGGREGATION
# ============================================================

def aggregate_images(
    image1,
    image2
):

    aggregated_image, _, _ = (
        aggregate_images_with_weights(
            image1,
            image2
        )
    )

    return aggregated_image
