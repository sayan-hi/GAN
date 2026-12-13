import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONTENT LOSS
# ============================================================

class ContentLoss(nn.Module):

    def __init__(self):

        super().__init__()


    def forward(
        self,
        generated_features,
        target_features
    ):

        # Validate input tensors.

        if not isinstance(
            generated_features,
            torch.Tensor
        ):

            raise TypeError(
                "Generated features must be a tensor."
            )

        if not isinstance(
            target_features,
            torch.Tensor
        ):

            raise TypeError(
                "Target features must be a tensor."
            )


        # Validate feature dimensions.

        if generated_features.ndim != 4:

            raise ValueError(
                "Generated features must have shape "
                "[B, C, H, W]."
            )

        if generated_features.shape != target_features.shape:

            raise ValueError(
                "Generated and target features "
                "must have identical shapes."
            )

        if generated_features.numel() == 0:

            raise ValueError(
                "Feature tensors cannot be empty."
            )


        # Validate floating-point data type.

        if not torch.is_floating_point(
            generated_features
        ) or not torch.is_floating_point(
            target_features
        ):

            raise TypeError(
                "Features must be floating-point tensors."
            )


        # Validate numerical stability.

        if not torch.isfinite(
            generated_features
        ).all():

            raise ValueError(
                "Generated features contain NaN or Inf."
            )

        if not torch.isfinite(
            target_features
        ).all():

            raise ValueError(
                "Target features contain NaN or Inf."
            )


        # Validate device and dtype.

        if generated_features.device != target_features.device:

            raise ValueError(
                "Both feature tensors must be "
                "on the same device."
            )

        if generated_features.dtype != target_features.dtype:

            raise ValueError(
                "Both feature tensors must have "
                "the same dtype."
            )


        # Keep target features fixed.

        target_features = target_features.detach()


        # Calculate mean squared error.

        loss = F.mse_loss(
            generated_features,
            target_features,
            reduction="mean"
        )

        return loss