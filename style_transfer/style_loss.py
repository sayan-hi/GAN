import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from style_transfer.gram_matrix import (
    gram_matrix
)


# ============================================================
# STYLE LOSS
# ============================================================

class StyleLoss(nn.Module):

    DEFAULT_LAYER_WEIGHTS = {
        "conv1_1": 0.2,
        "conv2_1": 0.2,
        "conv3_1": 0.2,
        "conv4_1": 0.2,
        "conv5_1": 0.2,
    }


    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(self, layer_weights=None):

        super().__init__()

        if layer_weights is None:

            layer_weights = (
                self.DEFAULT_LAYER_WEIGHTS.copy()
            )

        if not isinstance(layer_weights, dict):

            raise TypeError(
                "Layer weights must be a dictionary."
            )

        if len(layer_weights) == 0:

            raise ValueError(
                "Layer weights cannot be empty."
            )

        self.layer_weights = {
            name: float(weight)
            for name, weight in layer_weights.items()
        }

        for weight in self.layer_weights.values():

            if not math.isfinite(weight):

                raise ValueError(
                    "Layer weights must be finite."
                )

            if weight < 0:

                raise ValueError(
                    "Layer weights cannot be negative."
                )

        if not math.isclose(
            sum(self.layer_weights.values()),
            1.0,
            abs_tol=1e-6
        ):

            raise ValueError(
                "Layer weights must sum to 1."
            )


    # ========================================================
    # PRECOMPUTE FIXED STYLE TARGETS
    # ========================================================

    @torch.no_grad()
    def prepare_targets(self, style_features):

        target_grams = {}

        for name in self.layer_weights:

            if name not in style_features:

                raise KeyError(
                    f"Missing style layer: {name}"
                )

            target_grams[name] = gram_matrix(
                style_features[name]
            ).detach()

        return target_grams


    # ========================================================
    # CALCULATE STYLE LOSS
    # ========================================================

    def forward(
        self,
        generated_features,
        target_grams,
        return_details=False
    ):

        layer_losses = {}

        total_loss = None

        for name, weight in self.layer_weights.items():

            if name not in generated_features:

                raise KeyError(
                    f"Missing generated layer: {name}"
                )

            if name not in target_grams:

                raise KeyError(
                    f"Missing target Gram Matrix: {name}"
                )


            # Calculate generated Gram Matrix.

            generated_gram = gram_matrix(
                generated_features[name]
            )


            # Keep style targets fixed.

            target_gram = target_grams[name].detach()


            # Validate dimensions.

            if generated_gram.shape != target_gram.shape:

                raise ValueError(
                    f"Gram shape mismatch at {name}"
                )


            # Validate device.

            if generated_gram.device != target_gram.device:

                raise ValueError(
                    f"Device mismatch at {name}"
                )


            # Validate datatype.

            if generated_gram.dtype != target_gram.dtype:

                raise ValueError(
                    f"Datatype mismatch at {name}"
                )


            # Validate numerical values.

            if not torch.isfinite(generated_gram).all():

                raise ValueError(
                    f"Invalid generated Gram Matrix at {name}"
                )

            if not torch.isfinite(target_gram).all():

                raise ValueError(
                    f"Invalid target Gram Matrix at {name}"
                )


            # Individual layer loss.

            layer_loss = F.mse_loss(
                generated_gram,
                target_gram,
                reduction="mean"
            )

            layer_losses[name] = layer_loss


            # Weighted layer contribution.

            weighted_loss = weight * layer_loss

            if total_loss is None:

                total_loss = weighted_loss

            else:

                total_loss = (
                    total_loss + weighted_loss
                )


        if not torch.isfinite(total_loss):

            raise ValueError(
                "Style loss is not finite."
            )


        if return_details:

            return total_loss, layer_losses

        return total_loss