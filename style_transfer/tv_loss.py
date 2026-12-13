import torch
import torch.nn as nn


# ============================================================
# TOTAL VARIATION LOSS
# ============================================================

class TotalVariationLoss(nn.Module):

    def __init__(self):

        super().__init__()


    def forward(
        self,
        image,
        return_details=False
    ):

        # Validate tensor type.

        if not isinstance(image, torch.Tensor):

            raise TypeError(
                "Image must be a torch.Tensor."
            )


        # Validate tensor dimensions.

        if image.ndim != 4:

            raise ValueError(
                "Image must have shape [B, C, H, W]."
            )


        # Validate empty tensors.

        if image.numel() == 0:

            raise ValueError(
                "Image tensor cannot be empty."
            )


        # Validate spatial dimensions.

        if image.shape[2] < 2 or image.shape[3] < 2:

            raise ValueError(
                "Image dimensions must be at least 2x2."
            )


        # Validate datatype.

        if not torch.is_floating_point(image):

            raise TypeError(
                "Image must be a floating-point tensor."
            )


        # Validate numerical values.

        if not torch.isfinite(image).all():

            raise ValueError(
                "Image contains NaN or Inf values."
            )


        # Validate image intensity range.

        if image.min() < 0.0 or image.max() > 1.0:

            raise ValueError(
                "Image values must be in [0, 1]."
            )


        # ====================================================
        # HORIZONTAL DIFFERENCES
        # ====================================================

        horizontal_diff = (
            image[:, :, :, 1:]
            -
            image[:, :, :, :-1]
        )


        # ====================================================
        # VERTICAL DIFFERENCES
        # ====================================================

        vertical_diff = (
            image[:, :, 1:, :]
            -
            image[:, :, :-1, :]
        )


        # ====================================================
        # INDIVIDUAL LOSSES
        # ====================================================

        horizontal_loss = (
            horizontal_diff.square().mean()
        )

        vertical_loss = (
            vertical_diff.square().mean()
        )


        # ====================================================
        # TOTAL VARIATION LOSS
        # ====================================================

        total_loss = (
            horizontal_loss
            +
            vertical_loss
        )


        if return_details:

            return total_loss, {
                "horizontal": horizontal_loss,
                "vertical": vertical_loss,
            }


        return total_loss