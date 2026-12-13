import math
import torch
import torch.nn as nn

from style_transfer.content_loss import ContentLoss
from style_transfer.style_loss import StyleLoss
from style_transfer.tv_loss import TotalVariationLoss


# ============================================================
# COMBINED STYLE TRANSFER LOSS
# ============================================================

class CombinedLoss(nn.Module):

    def __init__(
        self,
        content_weight=5.0,
        style_weight=100.0,
        tv_weight=0.001,
        layer_weights=None
    ):

        super().__init__()

        self.content_weight = float(content_weight)
        self.style_weight = float(style_weight)
        self.tv_weight = float(tv_weight)

        weights = (
            self.content_weight,
            self.style_weight,
            self.tv_weight
        )

        for weight in weights:

            if not math.isfinite(weight):

                raise ValueError(
                    "Loss weights must be finite."
                )

            if weight < 0:

                raise ValueError(
                    "Loss weights cannot be negative."
                )

        if sum(weights) == 0:

            raise ValueError(
                "At least one loss weight must be positive."
            )


        # Initialize individual loss functions.

        self.content_criterion = ContentLoss()

        self.style_criterion = StyleLoss(
            layer_weights=layer_weights
        )

        self.tv_criterion = TotalVariationLoss()


    # ========================================================
    # PREPARE FIXED TARGETS
    # ========================================================

    @torch.no_grad()
    def prepare_targets(
        self,
        content_features,
        style_features
    ):

        if "conv4_2" not in content_features:

            raise KeyError(
                "Missing content layer: conv4_2"
            )

        content_target = (
            content_features["conv4_2"]
            .detach()
            .clone()
        )

        style_targets = (
            self.style_criterion.prepare_targets(
                style_features
            )
        )

        return {
            "content": content_target,
            "style": style_targets,
        }


    # ========================================================
    # COMBINED LOSS CALCULATION
    # ========================================================

    def forward(
        self,
        generated_image,
        generated_features,
        targets,
        return_details=False
    ):

        # Content loss.

        content_loss = self.content_criterion(
            generated_features["conv4_2"],
            targets["content"]
        )


        # Style loss.

        style_loss, style_details = (
            self.style_criterion(
                generated_features,
                targets["style"],
                return_details=True
            )
        )


        # Total variation loss.

        tv_loss = self.tv_criterion(
            generated_image
        )


        # Weighted individual losses.

        weighted_content = (
            self.content_weight * content_loss
        )

        weighted_style = (
            self.style_weight * style_loss
        )

        weighted_tv = (
            self.tv_weight * tv_loss
        )


        # Final combined loss.

        total_loss = (
            weighted_content
            +
            weighted_style
            +
            weighted_tv
        )


        if not torch.isfinite(total_loss):

            raise ValueError(
                "Combined loss is not finite."
            )


        if return_details:

            details = {

                "content_loss": content_loss,

                "style_loss": style_loss,

                "tv_loss": tv_loss,

                "weighted_content": weighted_content,

                "weighted_style": weighted_style,

                "weighted_tv": weighted_tv,

                "style_layer_losses": style_details,
            }

            return total_loss, details


        return total_loss