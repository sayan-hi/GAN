import torch
import torch.nn as nn

from torchvision.models import (
    vgg19,
    VGG19_Weights,
)


# ============================================================
# VGG19 FEATURE EXTRACTOR
# ============================================================

class VGG19FeatureExtractor(nn.Module):

    STYLE_LAYERS = (
        "conv1_1",
        "conv2_1",
        "conv3_1",
        "conv4_1",
        "conv5_1",
    )

    CONTENT_LAYERS = (
        "conv4_2",
    )

    LAYER_MAPPING = {
        0: "conv1_1",
        5: "conv2_1",
        10: "conv3_1",
        19: "conv4_1",
        21: "conv4_2",
        28: "conv5_1",
    }


    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(self):

        super().__init__()

        weights = VGG19_Weights.IMAGENET1K_V1

        model = vgg19(weights=weights)

        self.features = model.features[:29]

        del model


        # Disable in-place ReLU to preserve
        # pre-ReLU convolution features.

        for index, layer in enumerate(self.features):

            if isinstance(layer, nn.ReLU):

                self.features[index] = nn.ReLU(
                    inplace=False
                )


        # Freeze all VGG19 parameters.

        for parameter in self.features.parameters():

            parameter.requires_grad_(False)

        self.features.eval()


        # ImageNet normalization statistics.

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32
            ).view(1, 3, 1, 1)
        )

        self.eval()


    # ========================================================
    # INPUT PREPROCESSING
    # ========================================================

    def preprocess(self, image):

        if image.ndim != 4:

            raise ValueError(
                "Input must have shape [B, C, H, W]."
            )

        if image.shape[1] not in (1, 3):

            raise ValueError(
                "Input must have 1 or 3 channels."
            )

        if image.shape[0] == 0:

            raise ValueError(
                "Input batch cannot be empty."
            )

        if min(image.shape[2:]) < 16:

            raise ValueError(
                "Image dimensions must be at least 16x16."
            )

        if not torch.is_floating_point(image):

            raise TypeError(
                "Input must be a floating-point tensor."
            )

        if not torch.isfinite(image).all():

            raise ValueError(
                "Input contains NaN or Inf values."
            )

        if image.min() < 0.0 or image.max() > 1.0:

            raise ValueError(
                "Input values must be in [0, 1]."
            )

        image = image.to(
            dtype=self.mean.dtype
        )


        # Convert grayscale MRI to 3 channels.

        if image.shape[1] == 1:

            image = image.repeat(
                1, 3, 1, 1
            )


        # Apply ImageNet normalization.

        image = (
            image - self.mean
        ) / self.std

        return image


    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    def forward(self, image):

        x = self.preprocess(image)

        extracted_features = {}

        for index, layer in enumerate(self.features):

            x = layer(x)

            if index in self.LAYER_MAPPING:

                layer_name = self.LAYER_MAPPING[index]

                extracted_features[layer_name] = x

        return extracted_features


    # ========================================================
    # STYLE FEATURE EXTRACTION
    # ========================================================

    def get_style_features(self, image):

        features = self.forward(image)

        return {
            name: features[name]
            for name in self.STYLE_LAYERS
        }


    # ========================================================
    # CONTENT FEATURE EXTRACTION
    # ========================================================

    def get_content_features(self, image):

        features = self.forward(image)

        return {
            name: features[name]
            for name in self.CONTENT_LAYERS
        }