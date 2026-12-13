import torch


# ============================================================
# NORMALIZED GRAM MATRIX
# ============================================================

def gram_matrix(features):

    # Validate tensor type.

    if not isinstance(features, torch.Tensor):

        raise TypeError(
            "Features must be a torch.Tensor."
        )


    # Validate tensor dimensions.

    if features.ndim != 4:

        raise ValueError(
            "Features must have shape [B, C, H, W]."
        )


    # Validate empty tensors.

    if features.numel() == 0:

        raise ValueError(
            "Feature tensor cannot be empty."
        )


    # Validate floating-point datatype.

    if not torch.is_floating_point(features):

        raise TypeError(
            "Features must be floating-point tensors."
        )


    # Validate numerical values.

    if not torch.isfinite(features).all():

        raise ValueError(
            "Features contain NaN or Inf values."
        )


    # Extract tensor dimensions.

    batch_size, channels, height, width = features.shape


    # Flatten spatial dimensions.

    flattened = features.reshape(
        batch_size,
        channels,
        height * width
    )


    # Transpose the last two dimensions.

    transposed = flattened.transpose(
        1, 2
    )


    # Batch matrix multiplication.

    gram = torch.bmm(
        flattened,
        transposed
    )


    # Normalize Gram Matrix.

    gram = gram / (
        channels * height * width
    )


    return gram