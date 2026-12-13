import os
import sys

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import torch

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)


torch.manual_seed(42)
torch.set_num_threads(2)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")


print("=" * 60)
print("VGG19 FEATURE EXTRACTOR TEST")
print("=" * 60)


# ============================================================
# LOAD FEATURE EXTRACTOR
# ============================================================

extractor = VGG19FeatureExtractor().to(DEVICE)

print("\nFeature extractor loaded.")

trainable_parameters = sum(
    p.numel()
    for p in extractor.parameters()
    if p.requires_grad
)

print(
    "Trainable parameters:",
    trainable_parameters
)

assert trainable_parameters == 0


# ============================================================
# CREATE SYNTHETIC MRI INPUT
# ============================================================

image = torch.rand(
    1, 1, 128, 128,
    device=DEVICE
)

print("\nOriginal input shape:", image.shape)

print(
    "Original range:",
    image.min().item(),
    image.max().item()
)


# ============================================================
# PREPROCESSING TEST
# ============================================================

normalized = extractor.preprocess(image)

print(
    "\nNormalized shape:",
    normalized.shape
)

print(
    "Normalized range:",
    normalized.min().item(),
    normalized.max().item()
)

assert normalized.shape == (1, 3, 128, 128)

assert torch.isfinite(normalized).all()


# ============================================================
# EXTRACT FEATURES
# ============================================================

with torch.no_grad():

    features = extractor(image)


expected_shapes = {
    "conv1_1": (1, 64, 128, 128),
    "conv2_1": (1, 128, 64, 64),
    "conv3_1": (1, 256, 32, 32),
    "conv4_1": (1, 512, 16, 16),
    "conv4_2": (1, 512, 16, 16),
    "conv5_1": (1, 512, 8, 8),
}


print("\nEXTRACTED FEATURES")
print("-" * 60)

assert set(features) == set(expected_shapes)

for name, feature in features.items():

    print(
        f"{name:10s} | "
        f"Shape: {str(tuple(feature.shape)):25s} | "
        f"Mean: {feature.mean().item():.6f}"
    )

    assert tuple(feature.shape) == expected_shapes[name]

    assert torch.isfinite(feature).all()


# ============================================================
# STYLE AND CONTENT FEATURE TEST
# ============================================================

with torch.no_grad():

    style_features = extractor.get_style_features(image)

    content_features = extractor.get_content_features(image)


print("\nStyle layers:")

for name in style_features:

    print(name)


print("\nContent layers:")

for name in content_features:

    print(name)


assert len(style_features) == 5
assert len(content_features) == 1


# ============================================================
# GRADIENT FLOW TEST
# ============================================================

print("\nTesting gradient flow...")

generated_image = image.clone().detach()

generated_image.requires_grad_(True)

generated_features = extractor(generated_image)

loss = generated_features["conv4_2"].square().mean()

loss.backward()

assert generated_image.grad is not None

assert torch.isfinite(
    generated_image.grad
).all()

assert generated_image.grad.abs().sum().item() > 0

assert all(
    p.grad is None
    for p in extractor.parameters()
)

print(
    "Input gradient shape:",
    generated_image.grad.shape
)

print(
    "Input gradient mean:",
    generated_image.grad.abs().mean().item()
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n[PASS] Input preprocessing")
print("[PASS] Feature shape validation")
print("[PASS] Numerical validity")
print("[PASS] Style feature extraction")
print("[PASS] Content feature extraction")
print("[PASS] Frozen VGG19 parameters")
print("[PASS] Input gradient propagation")

print("\n" + "=" * 60)
print("ALL VGG19 FEATURE TESTS PASSED")
print("=" * 60)